"""Executor persistente da fila de tarefas (um por job Slurm, em qualquer nó com /raid/$USER).

A fila mora em shared/queue (home, NFS, vista por todos os nós):
  tasks/<id>.json      definição da tarefa (escrita pelo planejador, memgen.robust.plan)
  claims/<id>/         quem está rodando (mkdir é atômico, então dois executores nunca pegam a mesma)
  done/<id>.json       terminou bem (nó, job, GPU, minutos)
  failed/<id>.json     falhou além do número de tentativas (com o fim do log)
  attempts/<id>        tentativas já feitas

Uma tarefa fica elegível quando: não terminou nem falhou, ninguém a pegou, as dependências estão
em done/, a trava (gate) foi aberta e, se tiver afinidade, este é o nó onde a tarefa de referência
rodou (o /raid é local: um ramo do Exp. B precisa do estado salvo pela tarefa de origem).

Cada tarefa roda num subprocesso com uma GPU (CUDA_VISIBLE_DEVICES), com cwd no /raid do nó. Várias
tarefas pequenas dividem uma GPU (até MAX_PER_GPU, respeitando a memória declarada). Ao terminar,
os arquivos pequenos do run (run.json, eval.parquet, per_example.npz, logs) são copiados para
shared/results/<run_dir>, onde a análise junta os runs de todos os nós.

Controle (arquivos em shared/control):
  pause            nenhum executor lança tarefa nova
  pause_<nó>       idem, só neste nó
  restart_<job>    espera as tarefas deste job e sai (o worker.sh reinicia com o código novo)
  preempt_<job>    manda SIGUSR1 às tarefas (salvam o estado e saem), devolve-as à fila e sai
SIGUSR1 (aviso do Slurm antes do fim do job) faz o mesmo que preempt.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(os.environ["REPO"])
SHARED = Path(os.environ["SHARED"])
NODE_ROOT = Path(os.environ["NODE_ROOT"])
PY = os.environ["PY"]
Q = SHARED / "queue"
TASKS, CLAIMS, DONE, FAILED, ATTEMPTS = (Q / d for d in ("tasks", "claims", "done", "failed", "attempts"))
RESULTS, LOGS, CONTROL = SHARED / "results", SHARED / "logs", SHARED / "control"
NODE = socket.gethostname()
JOB = os.environ.get("SLURM_JOB_ID", "local")
GPUS = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g != ""]
GPU_GB = 180 if "B200" in NODE else 80
MAX_PER_GPU = int(os.environ.get("MG_MAX_PER_GPU", 3))
MAX_CPU_TASKS = 2
GATES = {"prereg": REPO / "prereg" / "OSF_URL", "prereg_D": REPO / "prereg" / "OSF_URL_D"}
PREEMPTED = 99  # código de saída de uma tarefa que salvou o estado e saiu (volta para a fila)
HEAVY = {".pt", ".safetensors", ".bin"}

for d in (TASKS, CLAIMS, DONE, FAILED, ATTEMPTS, RESULTS, LOGS / "tasks", CONTROL):
    d.mkdir(parents=True, exist_ok=True)
_logf = open(LOGS / f"executor_{NODE}.log", "a")


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [{NODE} job {JOB}] {msg}"
    print(line, flush=True)
    _logf.write(line + "\n"); _logf.flush()


def read_json(p: Path, default=None):
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return default


def write_json(p: Path, obj) -> None:
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    tmp.rename(p)


# ----------------------------------------------------------------------------- estado da fila
def job_alive(job: str) -> bool:
    if job == JOB:
        return True
    try:
        out = subprocess.run(["squeue", "-h", "-j", job, "-o", "%T"], capture_output=True, text=True, timeout=30)
        return out.stdout.strip() in ("RUNNING", "COMPLETING")
    except Exception:
        return True  # na dúvida, não mexe


def release_stale_claims(startup: bool) -> None:
    """Devolve à fila as tarefas pegas por um executor que não existe mais (job morto ou reiniciado)."""
    for c in CLAIMS.iterdir():
        info = read_json(c / "info.json", {})
        if not info:
            if time.time() - c.stat().st_mtime > 300:
                shutil.rmtree(c, ignore_errors=True)
            continue
        mine = info.get("node") == NODE and info.get("job") == JOB and info.get("pid") != os.getpid()
        if (startup and mine) or not job_alive(str(info.get("job"))):
            child = info.get("child")
            if info.get("node") == NODE and child and pid_alive(child):
                # executor anterior caiu com a tarefa rodando: pede para salvar o estado e espera
                log(f"tarefa {c.name} ainda roda (pid {child}); pedindo para salvar o estado")
                try:
                    os.kill(child, signal.SIGUSR1)
                except ProcessLookupError:
                    pass
                t0 = time.time()
                while pid_alive(child) and time.time() - t0 < 240:
                    time.sleep(2)
            log(f"liberando tarefa órfã {c.name} (pega por {info.get('node')} job {info.get('job')})")
            shutil.rmtree(c, ignore_errors=True)


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def load_tasks() -> list[dict]:
    out = []
    for p in TASKS.glob("*.json"):
        t = read_json(p)
        if t:
            out.append(t)
    out.sort(key=lambda t: (-t.get("priority", 0), t.get("order", 0), t["id"]))
    return out


def gate_open(g: str | None) -> bool:
    if not g:
        return True
    p = GATES.get(g)
    return bool(p and p.exists() and p.read_text().strip())


def eligible(t: dict, done: set[str], failed: set[str], claimed: set[str]) -> bool:
    tid = t["id"]
    if tid in done or tid in failed or tid in claimed:
        return False
    if not all(d in done for d in t.get("deps", [])):
        return False
    if not gate_open(t.get("gate")):
        return False
    if t.get("node") and t["node"] != NODE:
        return False
    aff = t.get("affinity")
    if aff:
        info = read_json(DONE / f"{aff}.json", {})
        if info.get("node") != NODE:
            return False
    if t.get("only_kind") and t["only_kind"] not in NODE:
        return False
    return True


def claim(t: dict, gpu: str | None) -> bool:
    c = CLAIMS / t["id"]
    try:
        os.mkdir(c)
    except FileExistsError:
        return False
    write_json(c / "info.json", {"node": NODE, "job": JOB, "pid": os.getpid(), "gpu": gpu,
                                 "start": time.strftime("%Y-%m-%d %H:%M:%S")})
    return True


# ----------------------------------------------------------------------------- memória real das GPUs
def gpu_foreign_gb(mine: set[int]) -> dict[str, float]:
    """Memória usada por processos que não são deste executor, por GPU (índice do nvidia-smi).

    No H100-02 o isolamento de GPUs por job não é garantido: já vimos processos de outro job na GPU
    que o Slurm deu a este. Então a capacidade de cada GPU é a memória total menos a de terceiros.
    Os índices do CUDA_VISIBLE_DEVICES seguem a ordem PCI (CUDA_DEVICE_ORDER=PCI_BUS_ID), a mesma do
    nvidia-smi e do Slurm.
    """
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,pci.bus_id,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30).stdout
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid,used_memory",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return {}
    bus = {}
    for line in q.strip().splitlines():
        idx, b, _ = [x.strip() for x in line.split(",")]
        bus[b] = idx
    out = {g: 0.0 for g in GPUS}
    for line in apps.strip().splitlines():
        try:
            b, pid, used = [x.strip() for x in line.split(",")]
            idx = bus.get(b)
            if idx in out and int(pid) not in mine:
                out[idx] += float(used) / 1024
        except ValueError:
            continue
    return out


def raid_used_gb() -> float:
    """Uso da cota do /raid neste nó (a escrita falha acima de 500G)."""
    try:
        out = subprocess.run(["quota", "-w"], capture_output=True, text=True, timeout=30).stdout.splitlines()
        return float(out[-1].split()[1].rstrip("*")) / 1024 / 1024
    except Exception:
        return 0.0


RAID_LIMIT_GB = float(os.environ.get("MG_RAID_LIMIT_GB", 470))


# ----------------------------------------------------------------------------- execução
class Running:
    def __init__(self, t: dict, gpu: str | None):
        self.t, self.gpu, self.t0 = t, gpu, time.time()
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = gpu if gpu is not None else ""
        env["OMP_NUM_THREADS"] = str(t.get("threads", 4))
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["PYTHONPYCACHEPREFIX"] = str(NODE_ROOT / ".pycache")
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env["MG_TASK_ID"] = t["id"]
        env.update({k: str(v) for k, v in t.get("env", {}).items()})
        self.logp = LOGS / "tasks" / f"{t['id']}.log"
        self.logf = open(self.logp, "a")
        self.logf.write(f"\n===== {time.strftime('%F %T')} {NODE} job {JOB} gpu {gpu} =====\n"); self.logf.flush()
        cmd = [PY, "-m", t["module"], *map(str, t.get("args", []))]
        self.proc = subprocess.Popen(cmd, cwd=NODE_ROOT, env=env, stdout=self.logf, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        info = read_json(CLAIMS / t["id"] / "info.json", {})
        write_json(CLAIMS / t["id"] / "info.json", {**info, "child": self.proc.pid})
        log(f"início {t['id']} (gpu {gpu}, {t.get('mem_gb', 0)} GB): {' '.join(cmd[2:])}")

    def finish(self, rc: int) -> None:
        self.logf.close()
        t, mins = self.t, (time.time() - self.t0) / 60
        tid = t["id"]
        if rc == 0:
            sync_results(t)
            write_json(DONE / f"{tid}.json", {"node": NODE, "job": JOB, "gpu": self.gpu, "minutes": round(mins, 2),
                                              "end": time.strftime("%Y-%m-%d %H:%M:%S"), "run_dir": t.get("run_dir")})
            log(f"fim {tid} ({mins:.1f} min)")
        elif rc == PREEMPTED:
            log(f"{tid} salvou o estado e saiu; volta para a fila")
        else:
            n = int((ATTEMPTS / tid).read_text()) + 1 if (ATTEMPTS / tid).exists() else 1
            (ATTEMPTS / tid).write_text(str(n))
            if n > t.get("retries", 1):
                tail = self.logp.read_text(errors="replace").splitlines()[-40:]
                write_json(FAILED / f"{tid}.json", {"node": NODE, "job": JOB, "rc": rc, "attempts": n,
                                                    "end": time.strftime("%Y-%m-%d %H:%M:%S"), "tail": tail})
                log(f"FALHOU {tid} (código {rc}, tentativa {n}); ver {self.logp}")
            else:
                log(f"{tid} falhou (código {rc}, tentativa {n}); volta para a fila")
        shutil.rmtree(CLAIMS / tid, ignore_errors=True)


def sync_results(t: dict) -> None:
    """Copia os arquivos pequenos do run (nível de cima da pasta) para shared/results."""
    for rd in [t.get("run_dir")] + t.get("extra_dirs", []):
        if not rd:
            continue
        src = NODE_ROOT / rd
        if not src.is_dir():
            continue
        dst = RESULTS / rd
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.iterdir():
            if f.is_file() and f.suffix not in HEAVY and f.stat().st_size < 64 << 20:
                shutil.copy2(f, dst / f.name)


# ----------------------------------------------------------------------------- laço principal
_signal = {"preempt": False}
_warned: dict = {}


def choose_gpu(t: dict, load: dict[str, list[dict]], foreign: dict[str, float],
               reserved: set[str]) -> tuple[str | None, str | None]:
    """Onde lançar a tarefa t: (GPU, None) se ela cabe numa GPU sem reserva; senão (None, GPU a reservar).

    Cabe: a memória declarada, somada à das tarefas da GPU e à de terceiros, fica até GPU_GB - 4; há menos
    de MAX_PER_GPU tarefas (1 se t é exclusiva); e nenhuma exclusiva roda ali. Entre as que cabem, a de
    menos memória em uso. Sem reserva, uma tarefa grande (exclusiva ou de muita memória) quase nunca
    acharia espaço, porque as pequenas de prioridade menor ocupam cada vaga que abre. A GPU a reservar é,
    entre as que um dia podem recebê-la, a de menos tarefas (depois, menos memória): o executor não lança
    nada novo nela, e ela esvazia. As tarefas de prioridade maior continuam podendo usá-la, porque a
    reserva é refeita a cada passada, na ordem de prioridade."""
    mem = t.get("mem_gb", 16)
    cap = {g: GPU_GB - 4 - foreign.get(g, 0.0) for g in load}
    used = {g: sum(x.get("mem_gb", 16) for x in load[g]) for g in load}
    free = [g for g in load if g not in reserved]
    fits = [g for g in free if used[g] + mem <= cap[g]
            and len(load[g]) < (1 if t.get("exclusive") else MAX_PER_GPU)
            and not any(x.get("exclusive") for x in load[g])]
    if fits:
        return min(fits, key=lambda g: (used[g], len(load[g]))), None
    can = [g for g in free if mem <= cap[g]]
    return None, (min(can, key=lambda g: (len(load[g]), used[g])) if can else None)


def on_usr1(signum, frame):
    _signal["preempt"] = True


def main() -> None:
    signal.signal(signal.SIGUSR1, on_usr1)
    signal.signal(signal.SIGTERM, on_usr1)
    log(f"executor no ar: GPUs {GPUS} ({GPU_GB} GB, até {MAX_PER_GPU} tarefas por GPU), cwd {NODE_ROOT}")
    release_stale_claims(startup=True)
    running: list[Running] = []
    last_stale = 0.0
    while True:
        # 1. recolhe as tarefas que terminaram
        for r in list(running):
            rc = r.proc.poll()
            if rc is not None:
                running.remove(r)
                r.finish(rc)

        # 2. controle
        preempt = _signal["preempt"] or (CONTROL / f"preempt_{JOB}").exists()
        if preempt:
            log(f"preempção: avisando {len(running)} tarefas para salvar o estado")
            for r in running:
                try:
                    os.kill(r.proc.pid, signal.SIGUSR1)
                except ProcessLookupError:
                    pass
            t0 = time.time()
            while running and time.time() - t0 < 240:
                for r in list(running):
                    rc = r.proc.poll()
                    if rc is not None:
                        running.remove(r); r.finish(rc)
                time.sleep(2)
            for r in running:  # não salvaram a tempo: encerra e devolve (retomam do último estado salvo)
                try:
                    os.killpg(r.proc.pid, signal.SIGKILL)
                    r.proc.wait(timeout=30)
                except Exception:
                    pass
                log(f"{r.t['id']} não salvou a tempo; encerrada e devolvida à fila")
                shutil.rmtree(CLAIMS / r.t["id"], ignore_errors=True)
            (CONTROL / f"preempt_{JOB}").unlink(missing_ok=True)
            log("executor saindo após preempção")
            return
        restart = (CONTROL / f"restart_{JOB}").exists()
        paused = restart or (CONTROL / "pause").exists() or (CONTROL / f"pause_{NODE}").exists() or _warned.get("disk", False)
        if restart and not running:
            (CONTROL / f"restart_{JOB}").unlink(missing_ok=True)
            log("reiniciando o executor (código novo)")
            return
        if time.time() - last_stale > 600:
            release_stale_claims(startup=False)
            last_stale = time.time()
            used = raid_used_gb()
            _warned["disk"] = used > RAID_LIMIT_GB
            if _warned["disk"]:
                log(f"/raid com {used:.0f} GB (limite {RAID_LIMIT_GB:.0f}): sem tarefas novas até liberar espaço")

        # 3. lança o que couber
        if not paused:
            foreign = gpu_foreign_gb({r.proc.pid for r in running})
            tasks = load_tasks()
            done = {p.stem for p in DONE.glob("*.json")}
            failed = {p.stem for p in FAILED.glob("*.json")}
            claimed = {p.name for p in CLAIMS.iterdir()}
            reserved: set[str] = set()  # refeita a cada passada, sempre na ordem de prioridade
            for t in tasks:
                if not eligible(t, done, failed, claimed):
                    continue
                mem = t.get("mem_gb", 16)
                if mem == 0:  # tarefa só de CPU (planejador, análise)
                    if sum(r.gpu is None for r in running) >= MAX_CPU_TASKS:
                        continue
                    gpu = None
                else:
                    load = {g: [r.t for r in running if r.gpu == g] for g in GPUS}
                    gpu, hold = choose_gpu(t, load, foreign, reserved)
                    if gpu is None:
                        if hold is not None and not reserved:
                            reserved.add(hold)
                            if _warned.get("hold") != (t["id"], hold):
                                log(f"GPU {hold} reservada para {t['id']}: nenhuma tarefa nova nela até essa caber")
                                _warned["hold"] = (t["id"], hold)
                        continue
                if claim(t, gpu):
                    claimed.add(t["id"])
                    running.append(Running(t, gpu))
                    time.sleep(3)
            if foreign and any(v > 1 for v in foreign.values()) and time.time() - _warned.get("t", 0) > 1800:
                log("memória de terceiros nas GPUs deste job (GB): " + str({g: round(v, 1) for g, v in foreign.items()}))
                _warned["t"] = time.time()
        time.sleep(10)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        log("executor caiu:\n" + traceback.format_exc())
        sys.exit(1)
