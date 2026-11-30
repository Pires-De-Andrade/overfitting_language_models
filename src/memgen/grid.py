"""Fila da grade completa (planejamento, seção 4; pré-registro, seção 2).

Lê as escolhas do piloto (runs/pilot/decisoes.json; todas precisam estar "ok") e roda, nesta
ordem, cada run seguido da sua avaliação:
  1. H1   pré-treino {5M, 20M} × {sem, com} × seeds 2, 3, 4
  2. H2   pré-treinos de origem 5M/sem seeds 5–10; SFT 25% ← 2,3,4 · 50% ← 5,6,7 · 75% ← 8,9,10 · 0% ← 2,3,4
  3. H3   grokking WD {0; 0,1; 0,3; 1} × 30% × seeds 2,3,4, e a variante com 10% de ruído
  4. E1   SFT 50% a partir do checkpoint em t_val dos pré-treinos 5, 6, 7
  5. H3   grokking com 50% de treino
  6. H2c  EM em K_final no t_val e no último checkpoint dos 9 SFTs da H2 (único acesso ao K_final)
A ordem segue a de cortes do plano ao contrário: E1 e H3-50% são os primeiros a sair se faltar
tempo, então vêm por último. Depois de avaliado, cada run fica só com os checkpoints úteis.

Uso:
    python -m memgen.grid --dry-run   # lista o que vai rodar e o que já está pronto
    python -m memgen.grid             # roda (pode ser interrompido e chamado de novo)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from memgen import names
from memgen import pipeline as pl

H1_SEEDS = (2, 3, 4)
SFT_ORIGINS = {0.25: (2, 3, 4), 0.5: (5, 6, 7), 0.75: (8, 9, 10), 0.0: (2, 3, 4)}
E1_SEEDS = (5, 6, 7)
GROK_WDS, GROK_SEEDS = (0.0, 0.1, 0.3, 1.0), (2, 3, 4)
SUBSETS, REGS = (5_000_000, 20_000_000), ("sem", "com")


def load_choices(path: Path = Path("runs/pilot/decisoes.json")) -> dict:
    d = json.loads(path.read_text())
    bad = [k for k, v in d.items() if not v["ok"] and k not in ("SFT: pico em K_val", "Grokking com ruído")]
    if bad:
        raise SystemExit(f"o piloto tem critérios que falharam: {bad}")
    return {"lr": d["LR"]["valor"], "E": d["E"]["valor"], "primary": d["Canário primário"]["valor"],
            "sft_lr": d["LR do SFT"]["valor"], "grok_epochs": d["Orçamento do grokking"]["valor"]}


def plan(c: dict) -> list[tuple[str, str, dict]]:
    """Lista ordenada de (etapa, tipo, argumentos)."""
    L = []
    for subset in SUBSETS:
        for reg in REGS:
            for s in H1_SEEDS:
                L.append(("H1", "pretrain", dict(subset=subset, reg=reg, seed=s)))
    for s in range(5, 11):
        L.append(("H2 origem", "pretrain", dict(subset=5_000_000, reg="sem", seed=s)))
    for frac, seeds in SFT_ORIGINS.items():
        for s in seeds:
            L.append(("H2", "sft", dict(seed=s, ckpt="last", frac=frac)))
    for noise in (0.0, 0.1):
        for wd in GROK_WDS:
            for s in GROK_SEEDS:
                L.append(("H3" + (" ruído" if noise else ""), "grok", dict(wd=wd, frac=0.3, seed=s, noise=noise)))
    for s in E1_SEEDS:
        L.append(("E1", "sft", dict(seed=s, ckpt="t_val", frac=0.5)))
    for wd in GROK_WDS:
        for s in GROK_SEEDS:
            L.append(("H3 50%", "grok", dict(wd=wd, frac=0.5, seed=s, noise=0.0)))
    return L


def origin(c: dict, seed: int) -> Path:
    return pl.pretrain_dir(5_000_000, "sem", c["E"], c["lr"], seed)


def target(c: dict, kind: str, a: dict) -> Path:
    if kind == "pretrain":
        return pl.pretrain_dir(a["subset"], a["reg"], c["E"], c["lr"], a["seed"])
    if kind == "sft":
        return Path("runs/sft") / names.sft_id(a["frac"], a["ckpt"], c["sft_lr"], origin(c, a["seed"]).name)
    return Path("runs/grok") / names.grok_id(a["wd"], a["frac"], a["seed"], a["noise"], c["grok_epochs"])


def run_one(c: dict, kind: str, a: dict, log) -> Path:
    if kind == "pretrain":
        d = pl.pretrain(a["subset"], a["reg"], c["E"], c["lr"], a["seed"], log=log)
        s = pl.summarize_pretrain(d)
        pl.prune(d, {s["t_val"], s["t_val_min"], *[v for k, v in s.items() if k.startswith("t_mem")]}, log)
        return d
    if kind == "sft":
        d = pl.sft(origin(c, a["seed"]), a["ckpt"], a["frac"], c["sft_lr"], log=log)
        s = pl.summarize_sft(d)
        pl.prune(d, {s["t_val"], *[v for k, v in s.items() if k.startswith(("t_mem", "t_K"))]}, log)
        return d
    return pl.grok(a["wd"], a["frac"], a["seed"], a["noise"], c["grok_epochs"], log=log)


def open_k_final(c: dict, log) -> None:
    """H2c: o único ponto em que o K_final é medido (t_val e último checkpoint de cada SFT da H2)."""
    for frac in (0.25, 0.5, 0.75):
        for s in SFT_ORIGINS[frac]:
            d = target(c, "sft", dict(seed=s, ckpt="last", frac=frac))
            sm = pl.summarize_sft(d)
            if not (d / "eval_kfinal.parquet").exists():
                pl.run_module("memgen.evaluate", [d, "--open-k-final-at", sm["t_val"], sm["last_epoch"]],
                              pl.MEM_MB["eval"], log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", default=None, help="rodar só uma etapa (ex.: H1)")
    a = ap.parse_args()
    c = load_choices()
    L = [x for x in plan(c) if a.only is None or x[0] == a.only]
    done = [(target(c, k, x) / "DONE").exists() for _, k, x in L]
    if a.dry_run:
        print(f"escolhas do piloto: {c}")
        for (etapa, k, x), ok in zip(L, done):
            print(f"{'✓' if ok else '·'} {etapa:10s} {target(c, k, x).name}")
        print(f"{sum(done)}/{len(L)} prontos")
        return
    Path("runs").mkdir(exist_ok=True)
    logf = open("runs/grid.log", "a")
    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()
    i = 0
    while i < len(L):
        etapa, k, x = L[i]
        if k == "grok":  # um bloco seguido de runs de grokking roda em paralelo (resultados iguais)
            j = i
            while j < len(L) and L[j][1] == "grok":
                j += 1
            log(f"({i + 1}–{j}/{len(L)}) {etapa}: {j - i} runs de grokking, até {pl.GROK_PARALLEL} ao mesmo tempo")
            pl.grok_many([dict(**y, epochs=c["grok_epochs"]) for _, _, y in L[i:j]], log=log)
            i = j
            continue
        log(f"({i + 1}/{len(L)}) {etapa}: {target(c, k, x).name}")
        run_one(c, k, x, log)
        i += 1
    if a.only is None:
        open_k_final(c, log)
    log("GRADE CONCLUÍDA")


if __name__ == "__main__":
    main()
