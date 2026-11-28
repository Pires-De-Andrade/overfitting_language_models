"""Figures for the README (docs/img/). None of them shows experimental results: they are
schematics or are drawn from the fixed design (configs/world.yaml).

    python scripts/make_readme_figures.py
"""
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

OUT = Path("docs/img")
BLUE, ORANGE, GREEN, RED, GRAY = "#3b6ea8", "#e08a2c", "#4c9a5a", "#c8443a", "#9a9a9a"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def diagnostic():
    """The r diagnostic in three hypothetical regimes."""
    t = np.logspace(-1, 2.3, 400)
    t_val = 10.0
    val = 1.5 + 0.35 * (np.log10(t) - np.log10(t_val)) ** 2
    regimes = [("r < 0: memorizes first, generalizes later\n(e.g. grokking)", 1.2),
               ("r ≈ 0: overfitting starts when the\nhard subgroup is memorized", 10.5),
               ("r > 0: validation degrades well before\nthe hard subgroup is memorized", 80.0)]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.3), sharey=True)
    for ax, (title, t_mem) in zip(axs, regimes):
        mem = 1 / (1 + np.exp(-(np.log10(t) - np.log10(t_mem)) / 0.12))
        ax.plot(t, val, c=BLUE, lw=2, label="validation loss")
        ax.set_xscale("log"); ax.set_ylim(1.3, 3.2); ax.set_yticks([])
        ax2 = ax.twinx(); ax2.plot(t, mem, c=RED, lw=2, label="hard subgroup fitted")
        ax2.set_ylim(0, 1.05); ax2.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"] if ax is axs[-1] else [])
        ax2.spines["top"].set_visible(False)
        ax.axvline(t_val, c=BLUE, ls="--", lw=1); ax.axvline(t_mem, c=RED, ls="--", lw=1)
        ax.text(t_val, 1.33, " t_val", c=BLUE, va="bottom"); ax.text(t_mem, 2.9, " t_mem", c=RED, va="top")
        r = np.log10(t_mem / t_val)
        ax.set_title(title, fontsize=9.5); ax.set_xlabel(f"training time (log)   ·   r = {r:+.2f}")
    axs[0].set_ylabel("validation loss", color=BLUE)
    h = [plt.Line2D([], [], c=BLUE, lw=2), plt.Line2D([], [], c=RED, lw=2)]
    fig.legend(h, ["validation loss (minimum at t_val)", "fraction of hard subgroup fitted (50% at t_mem)"],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Schematic: r = log₁₀(t_mem / t_val) in three hypothetical regimes (not results)", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "diagnostic.png", dpi=160); plt.close(fig)


def data_world(cfg):
    """People splits and the SFT set composition, from the fixed design."""
    pc = cfg["people"]
    fig, axs = plt.subplots(2, 1, figsize=(10, 4.2), gridspec_kw={"height_ratios": [1, 1.5]})
    ax = axs[0]
    parts = [("K_train", pc["known_splits"]["K_train"], BLUE), ("K_val", pc["known_splits"]["K_val"], "#6f97c6"),
             ("K_final", pc["known_splits"]["K_final"], "#a9c1de"),
             ("U_train", pc["unknown_splits"]["U_train"], ORANGE), ("U_test", pc["unknown_splits"]["U_test"], "#efbd86")]
    x = 0
    for name, n, c in parts:
        ax.barh(0, n, left=x, color=c, edgecolor="white")
        ax.text(x + n / 2, 0, f"{name}\n{n} people", ha="center", va="center", fontsize=9)
        x += n
    nk = pc["n_known"]
    ax.annotate("", xy=(0, 0.55), xytext=(nk, 0.55), arrowprops=dict(arrowstyle="<->", color=BLUE))
    ax.text(nk / 2, 0.62, "K (known): biographies in pre-training", ha="center", color=BLUE, fontsize=9)
    ax.annotate("", xy=(nk, 0.55), xytext=(x, 0.55), arrowprops=dict(arrowstyle="<->", color=ORANGE))
    ax.text(nk + (x - nk) / 2, 0.62, "U (unknown): never in pre-training", ha="center", color=ORANGE, fontsize=9)
    ax.set_ylim(-0.5, 0.9); ax.set_xlim(0, x); ax.axis("off")
    ax.set_title("Synthetic people (6 attributes each; split by person, so no fact leaks across splits)", fontsize=10)

    ax = axs[1]
    size, fr = cfg["sft"]["size"], cfg["sft"]["u_fractions"]
    for i, f in enumerate(fr):
        u = round(f * size)
        ax.barh(i, size - u, color=BLUE); ax.barh(i, u, left=size - u, color=ORANGE)
        ax.text((size - u) / 2, i, f"K_train {size - u}", ha="center", va="center", color="white", fontsize=9)
        if u:
            ax.text(size - u / 2, i, f"U_train {u}", ha="center", va="center", fontsize=9)
    ax.set_yticks(range(len(fr)), [f"{f:.0%} unknown" for f in fr]); ax.invert_yaxis()
    ax.set_xlabel("questions in the SFT set (800 per attribute, stratified as in Gekhman et al. 2024)")
    ax.set_title(f"SFT set: always {size} questions; only the share of unknown people changes", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "data_world.png", dpi=160); plt.close(fig)


def packing():
    """How one pre-training epoch is cut into 512-token windows."""
    rng = np.random.default_rng(3)
    L, n_win = 512, 7
    canary_rows = {1: True, 4: True}
    fig, ax = plt.subplots(figsize=(10, 4.0))
    stream_kind, stream_left = None, 0
    def next_doc():
        if rng.random() < 0.18:
            return "bio", int(rng.integers(105, 190))
        return "story", int(rng.integers(120, 420))
    for w in range(n_win):
        x = 0
        if canary_rows.get(w):
            ax.add_patch(Rectangle((0, -w), 33, 0.8, color=RED)); x = 33
        while x < L:
            if stream_left == 0:
                stream_kind, stream_left = next_doc()
                ax.plot([x, x], [-w, -w + 0.8], c="white", lw=1.5)
            n = min(stream_left, L - x)
            ax.add_patch(Rectangle((x, -w), n, 0.8, color=BLUE if stream_kind == "story" else GREEN))
            x += n; stream_left -= n
        ax.text(-8, -w + 0.4, f"window {w + 1}", ha="right", va="center", fontsize=8.5)
    ax.set_xlim(-75, L + 5); ax.set_ylim(-n_win + 0.6, 1.1); ax.set_yticks([])
    ax.set_xticks([0, 128, 256, 384, 512]); ax.set_xlabel("token position in the window")
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[Patch(color=BLUE, label="TinyStories story"), Patch(color=GREEN, label="biography of a K person (re-sampled text every epoch)"),
                       Patch(color=RED, label="canary: [BOS] + 32 random tokens, always at position 0")],
              loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False, fontsize=8.5)
    ax.set_title("Schematic: one epoch = shuffled documents packed into 512-token windows", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "packing.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path("configs/world.yaml").read_text())
    diagnostic(); data_world(cfg); packing()
    print(sorted(p.name for p in OUT.iterdir()))
