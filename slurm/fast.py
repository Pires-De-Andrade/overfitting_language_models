"""Piloto + grade + análise num único job com N GPUs, rodando em paralelo o que é independente.

Não muda nenhuma regra nem nenhum run:
  - cada etapa paralela chama as MESMAS funções do memgen.pipeline/grid que o código original;
  - as decisões do piloto são tomadas pelo próprio memgen.pilot.main(), que roda no fim da fase
    do piloto e encontra os runs prontos (pula tudo que tem DONE);
  - a grade termina com memgen.grid.main() (que também faz a H2c/K_final) e memgen.analysis.main().
O único ajuste: cada subprocesso recebe uma GPU própria (CUDA_VISIBLE_DEVICES) entre as do job, e
a espera de GPU livre é desligada, porque o job tem as GPUs só para ele.

Uso (dentro do job):  python slurm/fast.py [all|pilot|grid]
"""
from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from memgen import grid
from memgen import pilot as P
from memgen import pipeline as pl

# ----------------------------------------------------------------------------- log
_lock = threading.Lock()
_tls = threading.local()
os.makedirs("runs", exist_ok=True)
_logf = open("runs/fast.log", "a")


def log(msg: str) -> None:
    gpu = getattr(_tls, "gpu", "-")
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [gpu {gpu}] {msg}"
    with _lock:
        print(line, flush=True)
        _logf.write(line + "\n"); _logf.flush()


# ----------------------------------------------------------------------------- uma GPU por tarefa
GPUS = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",") if g != ""]
_free: "queue.Queue[str]" = queue.Queue()
for g in GPUS:
    _free.put(g)


def _env() -> dict:
    e = dict(os.environ)
    e["CUDA_VISIBLE_DEVICES"] = getattr(_tls, "gpu", GPUS[0])
    return e


class _Sub:
    """Igual ao módulo subprocess, mas cada processo filho vê só a GPU da tarefa atual."""
    def __getattr__(self, k):
        return getattr(subprocess, k)

    def run(self, cmd, **kw):
        kw.setdefault("env", _env())
        return subprocess.run(cmd, **kw)

    def Popen(self, cmd, **kw):
        kw.setdefault("env", _env())
        return subprocess.Popen(cmd, **kw)


pl.subprocess = _Sub()
pl.wait_gpu = lambda *a, **k: None   # o job tem as GPUs com exclusividade


def parallel(tasks: list[tuple[str, callable]]) -> None:
    """Roda as tarefas com no máximo len(GPUS) ao mesmo tempo, cada uma na sua GPU."""
    def work(name, fn):
        g = _free.get()
        _tls.gpu = g
        try:
            log(f"início: {name}")
            t0 = time.time()
            fn()
            log(f"fim: {name} ({(time.time() - t0) / 60:.1f} min)")
        finally:
            _tls.gpu = "-"
            _free.put(g)

    errors = []
    with ThreadPoolExecutor(max_workers=len(GPUS)) as ex:
        futs = {ex.submit(work, n, f): n for n, f in tasks}
        for f, n in futs.items():
            try:
                f.result()
            except BaseException:
                errors.append(n)
                log(f"ERRO em {n}:\n{traceback.format_exc()}")
    if errors:
        raise SystemExit(f"tarefas com erro: {errors}")


# ----------------------------------------------------------------------------- piloto
def pilot_phase() -> None:
    S, R, s0, s1 = P.SUBSET, P.REG, P.SEED, P.SEED_B
    log(f"PILOTO em paralelo com {len(GPUS)} GPUs: {GPUS}")

    # Etapa 1: tudo que não depende de decisão — P0 (cadeia), P1 (3 LRs), P6 (grokking)
    def p0():
        d = pl.pretrain(S, R, P.E_P1, 4e-4, s0, epochs=10, tag="p0", log=log)
        pl.sft(d, "last", 0.5, P.SFT_LR, epochs=2, tag="p0", log=log)
        pl.grok(1.0, 0.3, P.GROK_SEEDS[0], epochs=1000, log=log)

    def p6():
        specs = [dict(wd=wd, frac=0.3, seed=sd) for wd in P.GROK_WDS for sd in P.GROK_SEEDS]
        pl.grok_many(specs + [dict(wd=1.0, frac=0.3, seed=P.GROK_SEEDS[0], noise=0.1)], log=log)

    t1 = [(f"P1 lr={lr:g}", (lambda lr=lr: pl.pretrain(S, R, P.E_P1, lr, s0, log=log))) for lr in P.LRS]
    parallel(t1 + [("P6 grokking", p6), ("P0 fumaça", p0)])

    # Etapa 2: P2 (depende do LR, pela mesma regra do piloto)
    lr, _ = P.rule_lr({x: pl.summarize_pretrain(pl.pretrain_dir(S, R, P.E_P1, x, s0)) for x in P.LRS})
    if lr is None:
        log("LR falhou no Portão 1; o piloto original registra e para")
        return P.main()
    parallel([(f"P2 E={e}", (lambda e=e: pl.pretrain(S, R, e, lr, s0, log=log))) for e in P.ES_P2])

    # Etapa 3: P3 (depende do E)
    sE = {e: pl.summarize_pretrain(pl.pretrain_dir(S, R, e, lr, s0)) for e in (P.E_P1, *P.ES_P2)}
    E, _ = P.rule_E({e: s["k_extraivel_last"] for e, s in sE.items()})
    if E is None:
        log("E falhou no Portão 1; o piloto original registra e para")
        return P.main()
    parallel([("P3 20M", lambda: pl.pretrain(20_000_000, R, E, lr, s0, log=log)),
              ("P3 sem canários", lambda: pl.pretrain(S, R, E, lr, s0, canaries=False, log=log)),
              ("P3 seed 1", lambda: pl.pretrain(S, R, E, lr, s1, log=log))])

    # Etapa 4: P5 (os dois SFTs do piloto); se o LR do SFT precisar mudar, o piloto faz o terceiro
    main_run = pl.pretrain_dir(S, R, E, lr, s0)
    parallel([(f"P5 SFT {f:g}", (lambda f=f: pl.sft(main_run, "last", f, P.SFT_LR, log=log))) for f in (0.0, 0.5)])

    # Decisões: o executor original, que acha tudo pronto e aplica as regras pré-registradas
    _tls.gpu = GPUS[0]
    log("rodando memgen.pilot.main() para registrar as decisões")
    P.main()
    _tls.gpu = "-"


# ----------------------------------------------------------------------------- grade
def grid_phase() -> None:
    c = grid.load_choices()          # aborta se o Portão 1 falhou
    L = grid.plan(c)
    log(f"GRADE em paralelo com {len(GPUS)} GPUs; escolhas do piloto: {c}")

    # Etapa G1: 18 pré-treinos + 3 blocos de grokking (os mais longos primeiro)
    pts = [(f"{e} {grid.target(c, k, x).name}", (lambda k=k, x=x: grid.run_one(c, k, x, log)), x["subset"])
           for e, k, x in L if k == "pretrain"]
    pts.sort(key=lambda t: -t[2])
    groks = {}
    for e, k, x in L:
        if k == "grok":
            groks.setdefault(e, []).append(dict(**x, epochs=c["grok_epochs"]))
    gtasks = [(f"{e} ({len(v)} runs)", (lambda v=v: pl.grok_many(v, log=log))) for e, v in groks.items()]
    big = [(n, f) for n, f, s in pts if s >= 20_000_000]
    small = [(n, f) for n, f, s in pts if s < 20_000_000]
    parallel(big + gtasks + small)

    # Etapa G2: SFTs da H2 e da E1 (dependem dos pré-treinos de origem)
    parallel([(f"{e} {grid.target(c, k, x).name}", (lambda k=k, x=x: grid.run_one(c, k, x, log)))
              for e, k, x in L if k == "sft"])

    # Fechamento: o executor original confere tudo, faz a H2c (K_final) e a análise
    _tls.gpu = GPUS[0]
    log("rodando memgen.grid.main() (confere tudo e mede o K_final)")
    sys.argv = ["grid"]
    grid.main()
    from memgen import analysis
    log("rodando memgen.analysis.main()")
    analysis.main()
    _tls.gpu = "-"


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.time()
    if what in ("all", "pilot"):
        pilot_phase()
        log(f"PILOTO PRONTO ({(time.time() - t0) / 3600:.2f} h). Decisões em runs/pilot/decisoes.md")
    if what in ("all", "grid"):
        grid_phase()
    log(f"TUDO PRONTO ({(time.time() - t0) / 3600:.2f} h)")
