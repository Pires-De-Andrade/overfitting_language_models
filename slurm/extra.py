"""Testes extras (30/11), em paralelo nas GPUs do job, reaproveitando o fast.py.

  B  18 SFTs a mais: cada fração de U (25/50/75%) também a partir das outras origens 5M/sem
  C  modelo ~4× maior (12 camadas, d_model 768), 5M/sem, seeds 2-4, + SFT 50% a partir dele
  D  canários vistos 2×/época (os 100 de dup1 viram dup2), 5M/sem, seeds 2-4
  (A é só análise: slurm/extra_analysis.py)

Nada da grade é tocado: pré-treinos novos vão para runs/extra/, SFTs novos para runs/sft/
com nomes que não existem na grade, e a análise principal (memgen.analysis) não os lê.
Uso: python slurm/extra.py [B] [C] [D]   (sem argumentos = todos)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import fast  # aplica o patch de uma GPU por tarefa
from fast import log, parallel
from memgen import grid, names, times
from memgen import pipeline as pl

fast._logf = open("runs/extra.log", "a")

C = grid.load_choices()
LR, E, SFT_LR = C["lr"], C["E"], C["sft_lr"]
S5, SEEDS, BIG_LR = 5_000_000, (2, 3, 4), 4e-4
EXTRA_SFT = {0.25: (5, 6, 7, 8, 9, 10), 0.5: (2, 3, 4, 8, 9, 10), 0.75: (2, 3, 4, 5, 6, 7)}
CFG_BIG, CFG_DUP2 = "configs/extra/pretrain_big.yaml", "configs/extra/pretrain_dup2.yaml"
WORLD, WORLD_DUP2 = Path("data/world"), Path("data/world_dup2")


def origin(seed: int) -> Path:
    return pl.pretrain_dir(S5, "sem", E, LR, seed)


def big_dir(seed: int) -> Path:
    return Path("runs/extra/pretrain_big") / names.pretrain_id(S5, "sem", E, BIG_LR, seed, tag="big")


def dup2_dir(seed: int) -> Path:
    return Path("runs/extra/pretrain_dup2") / names.pretrain_id(S5, "sem", E, LR, seed, tag="dup2")


def make_world_dup2() -> None:
    """Cópia do mundo (links) em que só muda o nível dos canários de dup1: 1 → 2 cópias por época."""
    if (WORLD_DUP2 / "canaries.npz").exists():
        return
    WORLD_DUP2.mkdir(parents=True, exist_ok=True)
    for f in WORLD.iterdir():
        if f.name != "canaries.npz" and not (WORLD_DUP2 / f.name).exists():
            (WORLD_DUP2 / f.name).symlink_to(f.resolve())
    c = dict(np.load(WORLD / "canaries.npz"))
    lv = c["levels"].copy()
    assert (lv == 1).sum() == 100, f"esperava 100 canários dup1, achei {(lv == 1).sum()}"
    lv[lv == 1] = 2
    c["levels"] = lv
    np.savez(WORLD_DUP2 / "canaries_tmp.npz", **c)
    (WORLD_DUP2 / "canaries_tmp.npz").rename(WORLD_DUP2 / "canaries.npz")
    log(f"mundo dup2 criado em {WORLD_DUP2} (níveis: {dict((int(k), int(v)) for k, v in zip(*np.unique(lv, return_counts=True)))})")


def train_eval(cfg: str, d: Path, seed: int, lr: float, tag: str, world: Path, levels: tuple[str, ...]) -> None:
    """Pré-treino + avaliação + poda, como na grade, mas com config/mundo próprios."""
    if not (d / "DONE").exists():
        pl.run_module("memgen.pretrain", ["--config", cfg, "--subset", S5, "--reg", "sem", "--E", E, "--lr", lr,
                                          "--seed", seed, "--tag", tag, "--compile"], 0, log)
    n_ck = len(list((d / "ckpt").glob("ep*.safetensors")))
    ev = d / "eval.parquet"
    n_done = pd.read_parquet(ev, columns=["epoca"])["epoca"].nunique() if ev.exists() else 0
    if n_done < n_ck:
        pl.run_module("memgen.evaluate", [d, "--world", world], 0, log)
    s = pl.summarize_pretrain(d)
    evdf = pd.read_parquet(ev)
    keep = {s["t_val"], s["t_val_min"]}
    for lvl in levels:
        c = pl.curve(evdf, "canario_ajustado", lvl)
        keep |= {times.t_first_above(c.epoca, c.valor, th) for th in pl.THRESHOLDS}
    pl.prune(d, keep, log)


def sft_prune(src: Path, frac: float) -> Path:
    d = pl.sft(src, "last", frac, SFT_LR, log=log)
    s = pl.summarize_sft(d)
    pl.prune(d, {s["t_val"], *[v for k, v in s.items() if k.startswith(("t_mem", "t_K"))]}, log)
    return d


def task_big(seed: int) -> None:
    train_eval(CFG_BIG, big_dir(seed), seed, BIG_LR, "big", WORLD, ("dup1", "dup4", "dup16"))
    sft_prune(big_dir(seed), 0.5)


def task_dup2(seed: int) -> None:
    train_eval(CFG_DUP2, dup2_dir(seed), seed, LR, "dup2", WORLD_DUP2, ("dup2", "dup4", "dup16"))


def main(which: set[str]) -> None:
    log(f"EXTRAS {sorted(which)} com {len(fast.GPUS)} GPUs; escolhas do piloto: {C}")
    tasks = []
    if "C" in which:
        tasks += [(f"C modelo grande s{s}", (lambda s=s: task_big(s))) for s in SEEDS]
    if "D" in which:
        make_world_dup2()
        tasks += [(f"D canários 2× s{s}", (lambda s=s: task_dup2(s))) for s in SEEDS]
    if "B" in which:
        tasks += [(f"B SFT f{round(f * 100)} ← s{s}", (lambda f=f, s=s: sft_prune(origin(s), f)))
                  for f, seeds in EXTRA_SFT.items() for s in seeds]
    erro = None
    try:
        parallel(tasks)
    except SystemExit as e:
        erro = e
        log(f"houve tarefas com erro ({e}); a análise roda com o que terminou")
    fast._tls.gpu = "-"
    import extra_analysis
    extra_analysis.main()
    log("EXTRAS PRONTOS" + (" (COM ERROS)" if erro else ""))
    if erro:
        raise erro


if __name__ == "__main__":
    main(set(sys.argv[1:]) or {"B", "C", "D"})
