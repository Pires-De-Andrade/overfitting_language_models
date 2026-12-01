"""Análise dos testes extras → results/extra/ (extra.md, extra_runs.csv, dose_resposta.png).

  A  r do pré-treino por tamanho de dados (5M × 20M) e regularização, em cada dose de canário
  B  H0 do SFT, H2a e H2b com 27 SFTs (9 da grade + 18 extras)
  C  modelo ~4× maior × modelo base (mesmas seeds), no pré-treino e no SFT
  D  dose 2×/época, para achar onde r cruza o zero
Usa os mesmos critérios da análise principal (t_mem = 1ª avaliação > 50%, UP₂, TOST com IC 90%).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from memgen import analysis as A
from memgen import grid, names, times
from memgen import pipeline as pl

OUT = Path("results/extra")
LEVELS = ("dup1", "dup2", "dup4", "dup16")
DOSE = {"dup1": 1, "dup2": 2, "dup4": 4, "dup16": 16}


def ok(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def pt_row(d: Path, **extra) -> dict | None:
    if not (d / "DONE").exists() or not (d / "eval.parquet").exists():
        return None
    s = pl.summarize_pretrain(d)
    ev = pd.read_parquet(d / "eval.parquet")
    row = {"run": d.name, **extra, "t_val": s["t_val"], "ppl_min": s["ppl_min"],
           "k_extraivel": s["k_extraivel_last"], "divergiu": s["diverged"]}
    for lvl in LEVELS:
        c = pl.curve(ev, "canario_ajustado", lvl)
        if len(c):
            tm = times.t_first_above(c.epoca, c.valor, 0.5)
            row[f"t_mem_{lvl}"] = tm
            row[f"r_{lvl}"] = times.ratio(tm, s["t_val"])
    return row


def sft_row(d: Path, **extra) -> dict | None:
    if not (d / "DONE").exists() or not (d / "eval.parquet").exists():
        return None
    s = pl.summarize_sft(d)
    tv, tm = s["t_val"], s.get("t_mem_0.5")
    return {"run": d.name, **extra, "t_val": tv, "t_mem": tm, "t_K": s.get("t_K_0.5"),
            "r": math.log10(tm / tv) if ok(tm) and ok(tv) and tv > 0 else None,
            "queda_kval": s["kval_max"] - s["kval_last"], "kval_max": s["kval_max"], "max_U": s["max_U"]}


def stat(x, eps: float = A.EPS) -> dict:
    x = [float(v) for v in x if ok(v)]
    if len(x) >= 2:
        m, lo, hi = A.t_ci(x)
        return {"n": len(x), "média": round(m, 3), "IC 90%": f"[{lo:.3f}; {hi:.3f}]", "TOST": A.tost_verdict(lo, hi, eps)}
    return {"n": len(x), "média": round(x[0], 3) if x else None, "IC 90%": "", "TOST": "n < 2"}


def md(df: pd.DataFrame) -> str:
    if df is None or not len(df):
        return "_sem dados (os runs ainda não terminaram)_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join("" if (isinstance(v, float) and math.isnan(v)) or v is None else str(v)
                                for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def main() -> None:
    c = grid.load_choices()
    LR, E, SFT_LR = c["lr"], c["E"], c["sft_lr"]
    OUT.mkdir(parents=True, exist_ok=True)
    txt = ["# Testes extras (30/11)\n", f"Escolhas do piloto: {c}. ε = log10 1,5 = {A.EPS:.3f}. "
           "r = log10(t_mem / t_val); r > 0: memoriza depois do melhor ponto de validação.\n"]
    rows = []

    # ---- base: H1 (5M e 20M, com e sem reg., seeds 2-4) e origens 5M/sem 5-10
    for subset in (5_000_000, 20_000_000):
        for reg in ("sem", "com"):
            for s in (2, 3, 4):
                r = pt_row(pl.pretrain_dir(subset, reg, E, LR, s), teste="base", subset=f"{subset // 10**6}M", reg=reg, seed=s)
                if r:
                    rows.append(r)

    # ---- A
    base = pd.DataFrame(rows)
    tA = []
    for (sub, reg), g in base.groupby(["subset", "reg"]):
        for lvl in ("dup1", "dup4", "dup16"):
            if f"r_{lvl}" in g:
                tA.append({"dados": sub, "regularização": reg, "canário": f"{DOSE[lvl]}×/época", **stat(g[f"r_{lvl}"])})
    txt += ["\n## A. Tamanho dos dados e regularização (pré-treino)\n",
            "Cada linha: 3 seeds. Se o padrão (dup1 > 0, dup4/dup16 < 0) se repete em 20M, ele não depende do tamanho dos dados.\n\n",
            md(pd.DataFrame(tA))]

    # ---- C
    big = [pt_row(Path("runs/extra/pretrain_big") / names.pretrain_id(5_000_000, "sem", E, 4e-4, s, tag="big"),
                  teste="C grande", subset="5M", reg="sem", seed=s) for s in (2, 3, 4)]
    big = [r for r in big if r]
    rows += big
    tC = []
    for lvl in ("dup1", "dup4", "dup16"):
        b = base[(base.subset == "5M") & (base.reg == "sem")]
        tC.append({"canário": f"{DOSE[lvl]}×/época", "modelo": "base (~25M)", **stat(b.get(f"r_{lvl}", []))})
        tC.append({"canário": f"{DOSE[lvl]}×/época", "modelo": "grande (~85M)", **stat([r.get(f"r_{lvl}") for r in big])})
    extraC = pd.DataFrame([{"run": r["run"], "PPL mín.": round(r["ppl_min"], 3), "K extraível": round(r["k_extraivel"], 3),
                            "t_val": r["t_val"], "divergiu": r["divergiu"]} for r in big]) if big else None
    txt += ["\n## C. Modelo ~4× maior (12 camadas, d_model 768, LR 4e-4), 5M sem reg., seeds 2-4\n",
            "Mesmas seeds e dados do modelo base. Se o sinal de r em cada dose se mantém, a conclusão não é artefato do tamanho do modelo.\n\n",
            md(pd.DataFrame(tC)), "\n", md(extraC)]

    # ---- D
    dup2 = [pt_row(Path("runs/extra/pretrain_dup2") / names.pretrain_id(5_000_000, "sem", E, LR, s, tag="dup2"),
                   teste="D dup2", subset="5M", reg="sem", seed=s) for s in (2, 3, 4)]
    dup2 = [r for r in dup2 if r]
    rows += dup2
    b = base[(base.subset == "5M") & (base.reg == "sem")]
    curva = []
    for lvl in ("dup1", "dup2", "dup4", "dup16"):
        src = [r.get(f"r_{lvl}") for r in dup2] if lvl == "dup2" else list(b.get(f"r_{lvl}", []))
        curva.append({"cópias por época": DOSE[lvl], "fonte": "D (mundo dup2)" if lvl == "dup2" else "grade",
                      **stat(src)})
    tD = pd.DataFrame(curva)
    cruz = ""
    m = [(row["cópias por época"], row["média"]) for _, row in tD.iterrows() if ok(row["média"])]
    for (d1, r1), (d2, r2) in zip(m, m[1:]):
        if r1 > 0 >= r2:
            l1, l2 = math.log2(d1), math.log2(d2)
            cruz = f"r cruza o zero perto de **{2 ** (l1 + (l2 - l1) * r1 / (r1 - r2)):.1f} cópias por época** (interpolação em log₂ da dose).\n"
    txt += ["\n## D. Dose de 2 cópias por época (5M sem reg., seeds 2-4)\n",
            "dup1, dup4 e dup16 vêm da grade (mesmas seeds); dup2 vem do mundo em que os 100 canários de dup1 passam a 2 cópias.\n\n",
            md(tD), "\n" + cruz]

    # ---- B (+ SFT do modelo grande)
    sft = []
    for frac, seeds in {0.25: range(2, 11), 0.5: range(2, 11), 0.75: range(2, 11)}.items():
        for s in seeds:
            d = Path("runs/sft") / names.sft_id(frac, "last", SFT_LR, pl.pretrain_dir(5_000_000, "sem", E, LR, s).name)
            r = sft_row(d, teste="B", frac=frac, origem=s, da_grade=s in grid.SFT_ORIGINS[frac])
            if r:
                sft.append(r)
    S = pd.DataFrame(sft)
    tB = []
    if len(S):
        g9 = S[S.da_grade]
        tB.append({"conjunto": "grade (como no relatório)", **stat(g9.r)})
        tB.append({"conjunto": "grade + extras", **stat(S.r)})
        por_origem = S.groupby("origem").r.mean()
        tB.append({"conjunto": "média por origem (sem repetir origem)", **stat(por_origem)})
        for nome, e in A.EPS_GRID.items():
            tB.append({"conjunto": f"grade + extras, ε = log10 {nome}", **stat(S.r, e)})
        a = S[S.t_K.notna() & S.t_mem.notna()]
        k, n = int((a.t_K < a.t_mem).sum()), len(S)
        h2 = f"- **H2a** (K ajustado antes de U): {k}/{n}, p = {A.sign_p(k, n):.4f}\n"
        if len(S) >= 3:
            sl, lo, hi = A.slope_ci(S.frac, S.queda_kval)
            h2 += f"- **H2b** (queda em K_val × fração de U): inclinação {sl:.3f}, IC 90% [{lo:.3f}; {hi:.3f}] → " + \
                  ("queda cresce com U" if lo > 0 else "inconclusivo") + "\n"
    else:
        h2 = ""
    bigsft = [sft_row(Path("runs/sft") / names.sft_id(0.5, "last", SFT_LR,
                      names.pretrain_id(5_000_000, "sem", E, 4e-4, s, tag="big")), teste="C SFT grande", frac=0.5, origem=s)
              for s in (2, 3, 4)]
    bigsft = [r for r in bigsft if r]
    if bigsft:
        tB.append({"conjunto": "modelo grande, 50% de U (C)", **stat([r["r"] for r in bigsft])})
    txt += ["\n## B. SFT com 27 runs (cada fração de U a partir de 9 origens)\n",
            "As 27 não são independentes (cada origem aparece em 3 frações); a linha 'média por origem' é a versão conservadora (n = 9).\n\n",
            md(pd.DataFrame(tB)), "\n", h2]
    sft += bigsft

    pd.concat([pd.DataFrame(rows).assign(fase="pretrain"), pd.DataFrame(sft).assign(fase="sft")],
              ignore_index=True).to_csv(OUT / "extra_runs.csv", index=False)
    (OUT / "extra.md").write_text("".join(txt))
    figura(base, dup2, big)
    print("".join(txt))


def figura(base: pd.DataFrame, dup2: list, big: list) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    b = base[(base.subset == "5M") & (base.reg == "sem")]
    series = {"base ~25M (grade)": {DOSE[l]: list(b.get(f"r_{l}", [])) for l in ("dup1", "dup4", "dup16")},
              "base ~25M, 2×/época (D)": {2: [r.get("r_dup2") for r in dup2]},
              "grande ~85M (C)": {DOSE[l]: [r.get(f"r_{l}") for r in big] for l in ("dup1", "dup4", "dup16")}}
    for (nome, pts), cor, mk in zip(series.items(), ("tab:blue", "tab:orange", "tab:green"), ("o", "s", "^")):
        xs, ms, es = [], [], []
        for dose, vals in sorted(pts.items()):
            v = [x for x in vals if ok(x)]
            if len(v) >= 2:
                m, lo, hi = A.t_ci(v); xs.append(dose); ms.append(m); es.append(hi - m)
            elif len(v) == 1:
                xs.append(dose); ms.append(v[0]); es.append(0)
        if xs:
            ax.errorbar(xs, ms, yerr=es, fmt=mk + "-" if len(xs) > 1 else mk, c=cor, capsize=4, label=nome)
    ax.axhspan(-A.EPS, A.EPS, color="k", alpha=0.08, label="±ε")
    ax.axhline(0, c="k", lw=0.8)
    ax.set_xscale("log", base=2); ax.set_xticks([1, 2, 4, 16], ["1", "2", "4", "16"])
    ax.set(xlabel="cópias do canário por época", ylabel="r = log₁₀(t_mem / t_val)",
           title="Dose-resposta: memoriza antes (r < 0) ou depois (r > 0)?")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(OUT / "dose_resposta.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
