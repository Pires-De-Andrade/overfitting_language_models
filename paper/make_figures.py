"""Figures for the paper (paper/figures/). Reads only results/v2/ (resultados_v2.md and runs_v2.csv).

    python paper/make_figures.py          # from the repository root

Every plotted value is either a row of results/v2/resultados_v2.md (parsed by test name) or computed
directly from the per-run table results/v2/runs_v2.csv. The schematic (fig_schematic) shows no data.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "v2"
OUT = ROOT / "paper" / "figures"
EPS = math.log10(1.5)

# Validated categorical slots (dataviz reference palette, light mode), plus neutral inks.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, BAND = "#191919", "#666666", "#e9e9e9"
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK,
    "lines.linewidth": 1.2, "pdf.fonttype": 42,
})


# ==== parsing the report
def load_report() -> dict[str, dict]:
    """Every table row of resultados_v2.md, keyed by the test name (first column)."""
    rows = {}
    header = None
    for line in (RES / "resultados_v2.md").read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            header = None
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells[0] == "teste":
            header = cells
            continue
        if header is None or set(cells[0]) <= {"-"}:
            continue
        rec = dict(zip(header, cells))
        rows[cells[0]] = rec
    return rows


def num(s: str) -> float | None:
    s = (s or "").strip()
    return float(s) if s else None


def ci(s: str) -> tuple[float, float] | None:
    m = re.match(r"\[\s*([-\d.]+);\s*([-\d.]+)\]", (s or "").strip())
    return (float(m.group(1)), float(m.group(2))) if m else None


def get(rep: dict, name: str) -> tuple[float, float, float]:
    """(estimate, low, high) of a row, from the estimate and the 90% CI columns."""
    r = rep[name]
    lo, hi = ci(r.get("IC 90%", ""))
    return num(r["estimativa"]), lo, hi


def get_extra(rep: dict, name: str, label: str) -> tuple[float, float, float]:
    """(estimate, low, high) of a secondary measure written in the 'extra' column as 'label +x [lo; hi]'."""
    m = re.search(re.escape(label) + r"\s*([+-]?[\d.]+)\s*\[\s*([-\d.]+);\s*([-\d.]+)\]", rep[name]["extra"])
    if not m:
        raise KeyError(f"{label!r} not found in {name!r}")
    return float(m.group(1)), float(m.group(2)), float(m.group(3))


# ==== Figure 1: removal tests
def fig_removal(rep: dict) -> None:
    """Removal test everywhere: loss-based statistic (left) and held-out task measure (right)."""
    B1 = "B1 log10(G sem ruído / G com ruído): ρ = {r}%, d = {d}, remoção na época 4"
    WB = "W B1 log10(G sem ruído / G com ruído): ρ = 10%, d = {d}, remoção na época 4"
    BK = "B1-K Δ cloze das K retidas no fim (sem ruído − com ruído): ρ = {r}%, d = {d}, remoção na época 4"
    FB = ("{lab} Δ EM nas Known do teste no fim (sem Unknown − com Unknown): {f}% de Unknown, "
          "remoção na época 2, lr 1e-05")
    FBD = ("F-B só remoção Δ EM nas Known do teste no fim (sem Unknown − com Unknown): {f}% de Unknown, "
           "remoção na época 2, lr 1e-05")
    EB = ("E-B log10(perda mediana de validação sem ruído / com ruído, da remoção ao fim): "
          "{f}% de rótulos ruidosos, remoção na época 4")

    rows = []  # (group, label, loss (est, lo, hi) or None, task (est, lo, hi) in points or None)
    pts = lambda t: tuple(100 * x for x in t)  # noqa: E731
    for r, d in ((1, 1), (1, 16), (10, 1), (10, 16)):
        rows.append(("pre", f"TinyStories, ρ = {r}%, d = {d}", get(rep, B1.format(r=r, d=d)),
                     pts(get(rep, BK.format(r=r, d=d)))))
    for d in (1, 16):
        rows.append(("pre", f"web text, ρ = 10%, d = {d}", get(rep, WB.format(d=d)), None))
    for lab, name, fracs in (("F-B: 0.5B, EntityQ.", "F-B", (25, 50, 75)), ("FBD: drop only", "FBD", (50, 75)),
                             ("FI: 0.5B-Instruct", "FI-B", (50, 75)), ("FL: 3B", "FL-B", (50, 75)),
                             ("FQ: 0.5B, PopQA", "FQ-B", (50, 75)), ("F2: SmolLM2-1.7B", "F2-B", (50, 75))):
        for f in fracs:
            key = FBD.format(f=f) if name == "FBD" else FB.format(lab=name, f=f)
            rows.append(("sft", f"{lab}, {f}% U", get_extra(rep, key, "medida do B1"), pts(get(rep, key))))
    for f in (20, 40):
        key = EB.format(f=f)
        rows.append(("cifar", f"CIFAR-10, {f}% label noise", get(rep, key),
                     pts(get_extra(rep, key, "Δ acurácia final no teste"))))

    style = {"pre": (BLUE, "o", "pretraining"), "sft": (ORANGE, "s", "real SFT"),
             "cifar": (AQUA, "D", "CIFAR-10 control")}
    pos, ys = 0.0, []
    for i, row in enumerate(rows):  # first row on top, a small gap between groups
        if i and row[0] != rows[i - 1][0]:
            pos += 0.6
        ys.append(pos)
        pos += 1
    y = max(ys) - np.array(ys)

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 3.2), sharey=True, gridspec_kw={"width_ratios": [1, 1]})
    a.axvspan(-EPS, EPS, color=BAND, zorder=0, lw=0)
    a.axvline(0, color=INK2, lw=0.6, zorder=1)
    b.axvline(0, color=INK2, lw=0.6, zorder=1)
    for yi, (g, lab, loss, task) in zip(y, rows):
        c, mk, _ = style[g]
        if loss is not None:
            a.errorbar(loss[0], yi, xerr=[[loss[0] - loss[1]], [loss[2] - loss[0]]], fmt=mk, color=c, ms=4,
                       elinewidth=1.2, capsize=0, zorder=3, mec="white", mew=0.5)
        if task is not None:
            b.errorbar(task[0], yi, xerr=[[task[0] - task[1]], [task[2] - task[0]]], fmt=mk, color=c, ms=4,
                       elinewidth=1.2, capsize=0, zorder=3, mec="white", mew=0.5)
        else:
            b.text(1.0, yi, "not measured", va="center", ha="left", fontsize=6.5, color=INK2)
    a.set_yticks(y, [r[1] for r in rows])
    a.tick_params(axis="y", length=0)
    b.tick_params(axis="y", length=0)
    a.set_xlim(-0.30, 0.20)
    a.text(EPS, y.max() + 0.7, "+ε", ha="right", va="bottom", fontsize=7, color=INK2)
    a.text(-EPS, y.max() + 0.7, "−ε", ha="left", va="bottom", fontsize=7, color=INK2)
    a.set_xlabel("log$_{10}$ ratio, removed / kept")
    b.set_xlabel("Δ accuracy, removed − kept (points)")
    a.set_title("(a) loss-based statistic", loc="left")
    b.set_title("(b) held-out task measure", loc="left")
    a.set_ylim(-0.8, y.max() + 1.6)
    handles = [plt.Line2D([], [], color=style[k][0], marker=style[k][1], ls="", ms=4, label=style[k][2])
               for k in ("pre", "sft", "cifar")]
    b.legend(handles=handles, loc="upper right", frameon=False)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(OUT / "fig_removal.pdf")
    plt.close(fig)


# ==== Figure 2: dose and D
def c_r_by_dose(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean r = log10(t_mem_d / t_val) over seeds, per (size, N, d), from runs_v2.csv (stage C only).
    Runs whose level never reaches 50% within the budget (censored t_mem) are left out of the mean."""
    c = runs[runs.etapa == "C"]
    out = []
    for (size, N), g in c.groupby(["size", "N"]):
        for d in (1, 2, 4, 16):
            tm = g[f"t_mem_d{d}_0.5"].astype(float)
            r = np.log10(tm / g.t_val.astype(float)).dropna()
            out.append({"size": size, "N": int(N), "d": d, "r": r.mean() if len(r) else np.nan,
                        "n": len(r), "n_runs": len(g)})
    return pd.DataFrame(out)


def fig_dose(rep: dict, runs: pd.DataFrame) -> None:
    rd = c_r_by_dose(runs)
    sizes = [("6M", YELLOW, "v"), ("25M", BLUE, "o"), ("85M", ORANGE, "s"), ("300M", AQUA, "D")]
    fig, axs = plt.subplots(1, 4, figsize=(6.3, 1.95), gridspec_kw={"width_ratios": [1, 1, 1, 0.95]})
    for ax, N in zip(axs[:3], (5_000_000, 20_000_000, 80_000_000)):
        ax.axhspan(-EPS, EPS, color=BAND, lw=0, zorder=0)
        ax.axhline(0, color=INK2, lw=0.6)
        for s, c, mk in sizes:
            g = rd[(rd["size"] == s) & (rd.N == N)].dropna(subset=["r"])
            if len(g):
                ax.plot(g.d, g.r, color=c, marker=mk, ms=3.5, mec="white", mew=0.4, label=s)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 16], ["1", "2", "4", "16"])
        ax.set_ylim(-0.85, 0.85)
        ax.set_title(f"C, {N // 1_000_000}M tokens", loc="left")
        ax.set_xlabel("copies per epoch d")
        if ax is not axs[0]:
            ax.set_yticklabels([])
    axs[0].set_ylabel("mean r = log$_{10}$(t$_{mem}$/t$_{val}$)")
    axs[0].legend(loc="lower left", frameon=False, ncol=2, handlelength=1.2, columnspacing=0.6)

    ax = axs[3]
    conds = [("25M, 40M", "D previsão fora da amostra: 25M_40M", 5.38),
             ("150M, 20M", "D previsão fora da amostra: 150M_20M", 3.47)]
    for i, (lab, key, pred) in enumerate(conds):
        obs, lo, hi = get(rep, key)  # the report stores the 90% prediction interval in the CI column
        yy = 1 - i
        ax.fill_betweenx([yy - 0.18, yy + 0.18], pred / 2, pred * 2, color=BAND, lw=0)
        ax.plot([lo, hi], [yy, yy], color=INK, lw=3, solid_capstyle="butt")
        ax.plot(pred, yy, marker="|", color=INK, ms=8)
        ax.plot(obs, yy, marker="o", color=ORANGE, ms=5, mec="white", mew=0.5, ls="")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    ax.set_xlim(1.2, 12)
    ax.set_yticks([1, 0], [c[0] for c in conds])
    ax.set_ylim(-0.6, 1.6)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("critical dose d*")
    ax.set_title("D, held-out conditions", loc="left")
    # legend in the caption: black bar = registered 90% interval, dot = observed, gray = within 2x
    fig.tight_layout(w_pad=0.4)
    fig.savefig(OUT / "fig_dose.pdf")
    plt.close(fig)
    rd.to_csv(OUT / "fig_dose_r_by_d.csv", index=False)


# ==== Appendix: A1 from runs
def fig_tval(runs: pd.DataFrame) -> None:
    """Paired change in log10 t_val against the clean run of the same seed, per noise type and dose."""
    a = runs[runs.etapa == "A"].copy()
    base = np.log10(a[a.tipo == "none"].set_index("seed").t_val.astype(float))
    fig, axs = plt.subplots(1, 3, figsize=(6.3, 1.9), sharey=True)
    names = {"tokens": "random tokens", "shuffled": "shuffled stories", "bios": "random-attribute biographies"}
    for ax, kind in zip(axs, ("tokens", "shuffled", "bios")):
        ax.axhspan(-EPS, EPS, color=BAND, lw=0, zorder=0)
        ax.axhline(0, color=INK2, lw=0.6)
        h = a[a.tipo == kind]
        for d, c, mk in (("1", BLUE, "o"), ("4", AQUA, "D"), ("16", ORANGE, "s")):
            g = h[h.doses.astype(str) == d]
            if not len(g):
                continue
            pts = []
            for rho, gg in g.groupby(g.rho.astype(float)):
                x = (np.log10(gg.set_index("seed").t_val.astype(float)) - base).dropna()
                sd = x.std(ddof=1) if len(x) > 1 else 0.0
                pts.append((100 * rho, x.mean(), sd / math.sqrt(len(x))))
            p = np.array(pts)
            ax.errorbar(p[:, 0], p[:, 1], yerr=p[:, 2], color=c, marker=mk, ms=3.5, mec="white", mew=0.4,
                        capsize=0, label=f"d = {d}")
        ax.set_xscale("log")
        ax.set_title(names[kind], loc="left")
        ax.set_xlabel("noise fraction ρ (% of tokens)")
    axs[0].set_ylabel("Δ log$_{10}$ t$_{val}$ vs. clean")
    axs[0].legend(loc="lower left", frameon=False, fontsize=6.5)
    fig.tight_layout(w_pad=0.4)
    fig.savefig(OUT / "fig_tval.pdf")
    plt.close(fig)


# ==== schematic (no data)
def fig_schematic() -> None:
    """The two questions: when is noise memorized (r), and does removing it change the degradation."""
    t = np.linspace(0, 60, 600)
    val = 1.6 + 0.9 * np.exp(-t / 2.5) + 0.004 * np.clip(t - 9, 0, None) ** 1.15
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.1, 1.5))
    for ax in (a, b):
        ax.set_yticks([])
        ax.set_xticks([])
        ax.set_xlabel("training time", fontsize=6.5)
        ax.set_ylim(1.4, 2.4)
        ax.set_xlim(0, 60)
    a.plot(t, val, color=BLUE)
    a2 = a.twinx()
    a2.plot(t, 1 / (1 + np.exp(-(t - 20) / 2.0)), color=ORANGE)
    a2.set_ylim(0, 1.15)
    a2.set_yticks([])
    for side in ("top", "right"):
        a2.spines[side].set_visible(False)
    a.axvline(9, color=BLUE, ls="--", lw=0.8)
    a.axvline(20, color=ORANGE, ls="--", lw=0.8)
    a.text(8.5, 1.43, "t$_{val}$", color=INK, ha="right", va="bottom", fontsize=7)
    a.text(20.8, 1.43, "t$_{mem}$", color=INK, ha="left", va="bottom", fontsize=7)
    a.text(46, 1.68, "validation loss", color=INK2, fontsize=6.5, ha="center", va="top")
    a.text(40, 2.2, "noise memorized", color=INK2, fontsize=6.5, ha="center", va="top")
    a.set_title("(a) timing: r = log$_{10}$(t$_{mem}$/t$_{val}$)", loc="left", fontsize=7)
    k = 6
    after = t >= k
    b.plot(t, val, color=BLUE, label="kept")
    b.plot(t[after], val[after] - 0.25 * (1 - np.exp(-(t[after] - k) / 15)), color=AQUA,
           label="removed, if causal")
    b.plot(t[after], val[after] + 0.008, color=INK2, ls=":", label="removed, if not")
    b.axvline(k, color=INK2, lw=0.6)
    b.text(k + 1, 1.43, "epoch k", fontsize=6.5, color=INK2, va="bottom")
    b.set_title("(b) removal from the same state", loc="left", fontsize=7)
    b.legend(loc="upper right", frameon=False, fontsize=6, handlelength=1.4)
    fig.tight_layout(w_pad=0.3)
    fig.savefig(OUT / "fig_schematic.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rep = load_report()
    runs = pd.read_csv(RES / "runs_v2.csv")
    fig_removal(rep)
    fig_dose(rep, runs)
    fig_tval(runs)
    fig_schematic()
    print(sorted(p.name for p in OUT.iterdir()))
