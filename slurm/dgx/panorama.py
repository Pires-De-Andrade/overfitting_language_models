"""Panorama da fila da v2: etapas, tarefas rodando, falhas, erros recentes, GPUs, disco, Pythia e paper.

Roda no nó, num passo sem GPU de um job mg-worker (ver panorama.sh):
    python slurm/dgx/panorama.py [--janela 60]
"""
import argparse
import json
import os
import re
import socket
import subprocess
import time
from collections import Counter
from pathlib import Path

REPO = Path(os.environ.get("REPO", Path.home() / "overfitting_language_models"))
NODE = Path(os.environ.get("NODE_ROOT", f"/raid/{os.environ['USER']}/memgen"))
Q, LOGS = REPO / "shared" / "queue", REPO / "shared" / "logs"
ERR = re.compile(r"Traceback|out of memory|OutOfMemory|Error|falhou|erro|Killed|quota", re.I)
STAMP = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\]")


def sh(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def tail_lines(p: Path, nbytes: int = 6000) -> list[str]:
    """Últimas linhas do log, com as barras de progresso (\\r) separadas e sem avisos."""
    try:
        with open(p, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - nbytes))
            txt = f.read().decode(errors="replace")
    except FileNotFoundError:
        return []
    return [x.strip() for x in re.split(r"[\r\n]", txt) if x.strip() and "Warning" not in x]


def etapas() -> None:
    from memgen.plan_v2 import status
    df = status()
    tot = df.sum()
    ativas = df[df.drop(columns=[c for c in ("feita",) if c in df.columns]).sum(axis=1) > 0]
    print(f"== etapas: {int(tot.get('feita', 0))} de {int(tot.sum())} tarefas feitas; abertas:")
    print(ativas.to_string() if len(ativas) else "   nenhuma")


def rodando(agora: float) -> set:
    print("== rodando")
    gpus, host = set(), socket.gethostname()
    for d in sorted((Q / "claims").iterdir()):
        try:
            info = json.loads((d / "info.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            print(f"   {d.name}: claim sem info.json")
            continue
        gpus.add(str(info.get("gpu")))
        mins = (agora - time.mktime(time.strptime(info["start"], "%Y-%m-%d %H:%M:%S"))) / 60
        vivo = ""
        if info.get("node") == host and info.get("child"):
            vivo = "" if Path(f"/proc/{info['child']}").exists() else "  PROCESSO MORTO"
        ult = tail_lines(LOGS / "tasks" / f"{d.name}.log")
        print(f"   {d.name} (gpu {info.get('gpu')}, job {info.get('job')}, {mins:.0f} min){vivo}")
        if ult:
            print(f"      {ult[-1][:150]}")
    return gpus


def falhas() -> None:
    f = sorted(p.stem for p in (Q / "failed").glob("*.json"))
    print(f"== falhas na fila: {len(f)}")
    for t in f:
        err = [x for x in tail_lines(LOGS / "tasks" / f"{t}.log", 20000) if ERR.search(x)]
        print(f"   {t}: {err[-1][:150] if err else '(sem erro no log)'}")


def logs_recentes(agora: float, janela: int) -> None:
    fins, erros = set(), []
    for p in sorted(LOGS.glob("*.log")):
        if agora - p.stat().st_mtime > 86400:
            continue
        for x in tail_lines(p, 200000):
            m = STAMP.match(x)
            if not m or agora - time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")) > janela * 60:
                continue
            if " fim " in x:
                fins.add(x.split(" fim ")[1].split()[0])
            elif ERR.search(x) and "reservada" not in x:
                erros.append(f"{p.name}: {x[:160]}")
    por_etapa = dict(Counter(t.split("_")[0] for t in fins))
    print(f"== últimos {janela} min: terminadas {por_etapa or 0}; erros nos logs: {len(erros)}")
    for e in erros[-5:]:
        print(f"   {e}")


def gpus_e_disco(nossas: set) -> None:
    jobs = sh(f"squeue -u {os.environ['USER']} -h -t R -n mg-worker -o %i").split()
    idx = set()
    for j in jobs:
        for grupo in re.findall(r"IDX:([\d,\-]+)", sh(f"scontrol show job -d {j}")):
            for parte in grupo.split(","):
                a, _, b = parte.partition("-")
                idx |= {str(i) for i in range(int(a), int(b or a) + 1)}
    print(f"== GPUs dos jobs {', '.join(jobs) or '(nenhum job rodando)'}")
    for row in sh("nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits").splitlines():
        i, mem, util = [x.strip() for x in row.split(",")]
        if i in idx:
            alerta = "  OCIOSA" if i not in nossas else ("  sem uso" if int(util) == 0 else "")
            print(f"   gpu {i}: {int(mem) / 1024:.0f} GB, {util}%{alerta}")
    q = sh("quota -s 2>/dev/null | tail -1").split()
    if len(q) >= 4:
        print(f"== disco /raid deste nó: {q[1]} usados (cota {q[2]}, limite {q[3]})")


def pythia() -> None:
    for rj in sorted((NODE / "runs" / "v2" / "F").glob("pythia_*/run.json")):
        info = json.loads(rj.read_text())
        ck = info.get("checkpoints", {})
        vistos, iguais = {}, []
        for s, c in ck.items():
            k = (round(c.get("em", -1), 12), round(c.get("loss", -1), 9))
            if k in vistos:
                iguais.append(f"{s}={vistos[k]}")
            vistos.setdefault(k, s)
        pronto = "pronto" if (rj.parent / "DONE").exists() else f"{len(ck)} de {len(info.get('steps', []))} checkpoints"
        extra = f"; trocas {info['substituicoes']}" if info.get("substituicoes") else ""
        alerta = f"; CHECKPOINTS IGUAIS: {', '.join(iguais)}" if iguais else ""
        print(f"== {rj.parent.name}: {pronto}{extra}{alerta}")


def paper() -> None:
    d = REPO / "paper"
    if not d.exists():
        print("== paper/: ainda não existe")
        return
    fs = [p for p in d.rglob("*") if p.is_file()]
    tex = [p for p in fs if p.suffix in (".tex", ".bib", ".md")]
    todo = sum(p.read_text(errors="replace").count("\\todo") for p in tex if p.suffix == ".tex")
    ult = max(fs, key=lambda p: p.stat().st_mtime) if fs else None
    quando = time.strftime("%H:%M", time.localtime(ult.stat().st_mtime)) if ult else "-"
    pdf = [p.name for p in fs if p.suffix == ".pdf"]
    print(f"== paper/: {len(fs)} arquivos, último {ult.relative_to(d) if ult else '-'} às {quando}; "
          f"\\todo: {todo}; pdf: {', '.join(pdf) or 'não'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--janela", type=int, default=60, help="minutos de log considerados")
    a = ap.parse_args()
    agora = time.time()
    print(time.strftime("== %d/%m %H:%M", time.localtime(agora)))
    etapas()
    nossas = rodando(agora)
    falhas()
    logs_recentes(agora, a.janela)
    gpus_e_disco(nossas)
    pythia()
    paper()


if __name__ == "__main__":
    main()
