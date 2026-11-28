"""Análise pré-registrada (pré-registro, seção 4): da pasta runs/ às tabelas e figuras finais.

  coleta        um resumo por run (tempos, medidas) → results/runs.csv
  testes        H0 (TOST), H1, H2a–c, H3, E1 com os critérios de decisão → results/testes.md
  sensibilidade cada variante pré-registrada refaz o H0 → results/sensibilidade.md
  figuras       as 6 figuras do plano → results/figs/

Uso:
    python -m memgen.analysis            (depois da grade)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from memgen import grid
from memgen import pipeline as pl

EPS = math.log10(1.5)
EPS_GRID = {"1,25×": math.log10(1.25), "1,5×": EPS, "2×": math.log10(2)}


# ----------------------------------------------------------------------------- estatística (puras)
def t_ci(x, level: float = 0.90) -> tuple[float, float, float]:
    """Média e intervalo t (bicaudal, nível `level`)."""
    x = np.asarray(x, float)
    m, se = x.mean(), x.std(ddof=1) / math.sqrt(len(x))
    h = stats.t.ppf(0.5 + level / 2, len(x) - 1) * se
    return float(m), float(m - h), float(m + h)


def bootstrap_ci(x, level: float = 0.90, B: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Intervalo percentil da média (Efron & Tibshirani 1993); só sensibilidade."""
    x = np.asarray(x, float)
    means = np.random.default_rng(seed).choice(x, size=(B, len(x)), replace=True).mean(1)
    a = (1 - level) / 2
    return float(x.mean()), float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def welch_ci(a, b, level: float = 0.90) -> tuple[float, float, float]:
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    d, h = a.mean() - b.mean(), stats.t.ppf(0.5 + level / 2, df) * math.sqrt(va + vb)
    return float(d), float(d - h), float(d + h)


def tost_verdict(lo: float, hi: float, eps: float = EPS) -> str:
    """TOST pelo intervalo de 90% (Schuirmann 1987; Lakens 2017)."""
    if -eps < lo and hi < eps:
        return "equivalente"
    if hi < -eps or lo > eps:
        return "diferente"
    return "inconclusivo"


def sign_p(k: int, n: int) -> float:
    """P(X ≥ k) com X ~ Binomial(n, 1/2): teste de sinal unilateral."""
    return float(stats.binom.sf(k - 1, n, 0.5))


def sign_need(n: int, alpha: float = 0.05) -> int:
    """Menor k com p unilateral ≤ 0,05. Reproduz os limiares do pré-registro (10/12, 8/9, 6/6) e
    vale para qualquer n, caso a grade seja cortada."""
    return next((k for k in range(n + 1) if sign_p(k, n) <= alpha), n + 1) if n else 1


def slope_ci(x, y, level: float = 0.90) -> tuple[float, float, float]:
    r = stats.linregress(np.asarray(x, float), np.asarray(y, float))
    h = stats.t.ppf(0.5 + level / 2, len(x) - 2) * r.stderr
    return float(r.slope), float(r.slope - h), float(r.slope + h)


# ----------------------------------------------------------------------------- coleta
def collect(c: dict) -> pd.DataFrame:
    """Uma linha por run da grade que terminou."""
    rows = []
    for etapa, kind, a in grid.plan(c):
        d = grid.target(c, kind, a)
        if not (d / "DONE").exists():
            continue
        if kind == "pretrain":
            s = pl.summarize_pretrain(d)
        elif kind == "sft":
            s = pl.summarize_sft(d)
            kf = d / "eval_kfinal.parquet"
            if kf.exists():
                k = pl.curve(pd.read_parquet(kf), "qa_em", "K_final")
                s["kfinal_tval"] = float(k[np.isclose(k.epoca, s["t_val"])].valor.iloc[0])
                s["kfinal_last"] = float(k[np.isclose(k.epoca, s["last_epoch"])].valor.iloc[0])
        else:
            s = pl.summarize_grok(d)
            s["last_epoch"] = float(s["epochs"])
        rows.append({"etapa": etapa, "fase": {"pretrain": "pretrain", "sft": "sft", "grok": "grok"}[kind],
                     **{k: v for k, v in a.items() if k not in s}, **s})
    return pd.DataFrame(rows)


def times_for(df: pd.DataFrame, c: dict, variant: dict | None = None) -> pd.DataFrame:
    """t_val, t_mem e r de cada run numa variante (padrão = a análise principal pré-registrada)."""
    v = {"thr": 0.5, "tval": "up2", "primary": c["primary"], "grok_mem": "50", "censored": "fora", **(variant or {})}
    out = []
    for _, s in df.iterrows():
        if s.fase == "pretrain":
            tv = s["t_val"] if v["tval"] == "up2" else s["t_val_min"]
            tm = s.get(f"t_mem_{v['primary']}_{v['thr']:g}")
        elif s.fase == "sft":
            tv, tm = s["t_val"], s.get(f"t_mem_{v['thr']:g}")
        else:
            tv = s["t_val"]
            tm = {"50": s["t_mem"], "99": s["t_mem_99"], "ruido": s.get("t_mem_ruido")}[v["grok_mem"]] \
                if not s.get("noise") else s.get("t_mem_ruido")
        tv = None if tv is None or (isinstance(tv, float) and np.isnan(tv)) else tv
        tm = None if tm is None or (isinstance(tm, float) and np.isnan(tm)) else tm
        cens = tv is None or tm is None
        if cens and v["censored"] == "T":  # sensibilidade: o evento que faltou conta como o fim do orçamento
            tv, tm = tv or s["last_epoch"], tm or s["last_epoch"]
        r = math.log10(tm / tv) if tv and tm else None
        out.append({"t_val": tv, "t_mem": tm, "r": r, "censurado": cens})
    base = df.reset_index(drop=True).rename(columns={"t_val": "t_val_resumo", "t_mem": "t_mem_resumo"})
    return pd.concat([base.drop(columns=[k for k in ("r", "censurado") if k in base]), pd.DataFrame(out)], axis=1)


# ----------------------------------------------------------------------------- testes
def h0_rows(t: pd.DataFrame, eps: float = EPS, ci=t_ci) -> list[dict]:
    pre = t[(t.etapa == "H1") & t.r.notna()].r.to_numpy()
    sft = t[(t.etapa == "H2") & (t.frac > 0) & t.r.notna()].r.to_numpy()
    rows = []
    for nome, x in (("pré-treino", pre), ("SFT", sft)):
        if len(x) >= 2:
            m, lo, hi = ci(x)
            rows.append({"teste": f"H0 {nome}", "n": len(x), "estimativa": m, "ic90": (lo, hi), "decisao": tost_verdict(lo, hi, eps)})
    if len(pre) >= 2 and len(sft) >= 2:
        d, lo, hi = welch_ci(pre, sft)
        rows.append({"teste": "H0 pré − SFT", "n": len(pre) + len(sft), "estimativa": d, "ic90": (lo, hi),
                     "decisao": tost_verdict(lo, hi, eps)})
    return rows


def sign_row(nome: str, k: int, n: int, need: int, yes: str, no: str = "inconclusivo") -> dict:
    return {"teste": nome, "n": n, "estimativa": f"{k}/{n}", "ic90": None, "p": sign_p(k, n) if n else None,
            "decisao": yes if n and k >= need else no}


def run_tests(df: pd.DataFrame, c: dict) -> list[dict]:
    t = times_for(df, c)
    R = h0_rows(t)
    h1 = t[(t.etapa == "H1") & ~t.censurado]
    n = len(h1)
    k_mem_after, k_mem_before = int((h1.t_mem > h1.t_val).sum()), int((h1.t_mem < h1.t_val).sum())
    need = sign_need(n)
    if k_mem_before >= need:
        R.append(sign_row("H1 direção", k_mem_before, n, need, "vence a rival (t_mem < t_val)"))
    else:
        R.append(sign_row("H1 direção", k_mem_after, n, need, "apoia a H1 (t_mem > t_val)"))
    tk = h1[h1.t_K.notna()]
    R.append(sign_row("H1 ordem (t_K < t_mem)", int((tk.t_K < tk.t_mem).sum()), n, need,
                      "biografias antes dos canários"))
    pairs = h1.pivot_table(index=["subset", "seed"], columns="reg", values=["t_mem", "ppl_min"])
    if ("t_mem", "com") in pairs and ("t_mem", "sem") in pairs:
        p = pairs.dropna()
        k = int((p[("t_mem", "com")] > p[("t_mem", "sem")]).sum())
        row = sign_row("H1 regularização (t_mem com > sem)", k, len(p), sign_need(len(p)), "regularização atrasa t_mem")
        row["extra"] = f"ΔPPLmin médio (com − sem) = {(p[('ppl_min', 'com')] - p[('ppl_min', 'sem')]).mean():.3f}"
        R.append(row)
    h2 = t[(t.etapa == "H2") & (t.frac > 0)]
    a = h2[h2["t_K_0.5"].notna() & h2.t_mem.notna()]
    R.append(sign_row("H2a (K antes de U)", int((a["t_K_0.5"] < a.t_mem).sum()), len(h2), sign_need(len(h2)),
                      "U ajustado depois de K"))
    if len(h2) >= 3:
        drop = h2.kval_max - h2.kval_last
        m, lo, hi = slope_ci(h2.frac, drop)
        R.append({"teste": "H2b (queda em K_val × fração de U)", "n": len(h2), "estimativa": m, "ic90": (lo, hi),
                  "decisao": "queda cresce com U" if lo > 0 else "inconclusivo"})
    if "kfinal_tval" in h2:
        k2 = h2.dropna(subset=["kfinal_tval"])
        R.append(sign_row("H2c (K_final em t_val > no fim)", int((k2.kfinal_tval > k2.kfinal_last).sum()), len(k2),
                          sign_need(len(k2)), "parar em t_val preserva K"))
    g = t[t.etapa.isin(["H3", "H3 50%"])]
    for wd, gw in g[g.wd > 0].groupby("wd"):
        x = gw.r.dropna().to_numpy()
        if len(x) >= 2:
            m, lo, hi = t_ci(x)
            R.append({"teste": f"H3 r_grok, WD {wd:g}", "n": len(x), "estimativa": m, "ic90": (lo, hi),
                      "decisao": "r_grok ≪ −ε" if hi < -EPS else "inconclusivo",
                      "extra": f"|r| médio {np.abs(x).mean():.2f}; {int(gw.censurado.sum())} sem grokking"})
    g0 = g[g.wd == 0]
    if len(g0):
        R.append({"teste": "H3 WD = 0 sem grokking", "n": len(g0), "estimativa": f"{int(g0.t_val.isna().sum())}/{len(g0)}",
                  "ic90": None, "decisao": "descritivo"})
    e1 = t[t.etapa == "E1"]
    last = h2[h2.frac == 0.5].set_index("seed")
    if len(e1):
        e = e1.set_index("seed")
        common = e.index.intersection(last.index)
        dt = (e.loc[common, "t_mem"] - last.loc[common, "t_mem"]).tolist()
        dk = ((e.loc[common, "kval_max"] - e.loc[common, "kval_last"]) - (last.loc[common, "kval_max"] - last.loc[common, "kval_last"])).tolist()
        R.append({"teste": "E1 (t_val − último)", "n": len(common), "estimativa": "Δt_mem " + ", ".join(f"{x:+.2f}" for x in dt) + "; Δqueda em K_val " + ", ".join(f"{x:+.3f}" for x in dk),
                  "ic90": None, "decisao": "descritivo"})
    return R


def sensitivity(df: pd.DataFrame, c: dict) -> pd.DataFrame:
    """Refaz o H0 (pré-treino, SFT, diferença) em cada variante pré-registrada."""
    variants = {"principal": {}}
    variants |= {f"limiar {int(th * 100)}%": {"thr": th} for th in (0.3, 0.7)}
    variants["t_val = mínimo global"] = {"tval": "min"}
    variants |= {f"canário {p}": {"primary": p} for p in ("dup1", "dup4", "dup16") if p != c["primary"]}
    variants["censurados com t = T"] = {"censored": "T"}
    rows = []
    for nome, v in variants.items():
        for r in h0_rows(times_for(df, c, v)):
            rows.append({"variante": nome, **r})
    t = times_for(df, c)
    for nome, e in EPS_GRID.items():
        if nome != "1,5×":
            rows += [{"variante": f"ε = log10 {nome}", **r} for r in h0_rows(t, eps=e)]
    rows += [{"variante": "IC bootstrap", **r} for r in h0_rows(t, ci=bootstrap_ci)]
    for nome, v in {"grokking treino ≥ 99%": {"grok_mem": "99"}}.items():
        tg = times_for(df, c, v)
        g = tg[tg.etapa.isin(["H3", "H3 50%"]) & (tg.wd > 0)].r.dropna()
        if len(g) >= 2:
            m, lo, hi = t_ci(g)
            rows.append({"variante": nome, "teste": "H3 r_grok (todos os WD > 0)", "n": len(g), "estimativa": m,
                         "ic90": (lo, hi), "decisao": "r_grok ≪ −ε" if hi < -EPS else "inconclusivo"})
    gr = t[t.etapa == "H3 ruído"]
    g = gr[gr.wd > 0].r.dropna()
    if len(g) >= 2:
        m, lo, hi = t_ci(g)
        rows.append({"variante": "grokking com ruído", "teste": "H3 r_grok (pares ruidosos)", "n": len(g), "estimativa": m,
                     "ic90": (lo, hi), "decisao": "r_grok ≪ −ε" if hi < -EPS else "inconclusivo"})
    return pd.DataFrame(rows)


def to_md(rows) -> str:
    rows = rows.to_dict("records") if isinstance(rows, pd.DataFrame) else rows
    cols = [k for k in ("variante", "teste", "n", "estimativa", "ic90", "p", "decisao", "extra") if any(k in r for r in rows)]
    def fmt(x):
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return ""
        if isinstance(x, tuple):
            return f"[{x[0]:.3f}; {x[1]:.3f}]"
        return f"{x:.3f}" if isinstance(x, float) else str(x)
    head = {"ic90": "IC 90%", "decisao": "decisão", "p": "p (unilateral)"}
    lines = ["| " + " | ".join(head.get(c, c) for c in cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r.get(c)) for c in cols) + " |" for r in rows]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- figuras
def figures(df: pd.DataFrame, c: dict, out: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    t = times_for(df, c)
    t = t[t.etapa.isin(["H1", "H2", "H3", "H3 50%"]) & ~((t.etapa == "H2") & (t.frac == 0))]
    cor = {"pretrain": "tab:blue", "sft": "tab:orange", "grok": "tab:gray"}
    nome = {"pretrain": "pré-treino", "sft": "SFT", "grok": "grokking"}
    files = []

    # 1. log t_val × log t_mem
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ok = t[t.r.notna()]
    for f, g in ok.groupby("fase"):
        ax.scatter(np.log10(g.t_val), np.log10(g.t_mem), c=cor[f], label=nome[f], s=30, alpha=0.8)
    lim = [min(np.log10(ok.t_val).min(), np.log10(ok.t_mem).min()) - 0.3, max(np.log10(ok.t_val).max(), np.log10(ok.t_mem).max()) + 0.3]
    xs = np.array(lim)
    ax.plot(xs, xs, "k-", lw=1); ax.fill_between(xs, xs - EPS, xs + EPS, color="k", alpha=0.08, label="±ε")
    ax.set(xlabel="log₁₀ t_val (épocas)", ylabel="log₁₀ t_mem (épocas)", xlim=lim, ylim=lim, title="Quando valida × quando memoriza")
    ax.legend(); fig.tight_layout(); files.append(out / "1_tval_tmem.png"); fig.savefig(files[-1], dpi=150); plt.close(fig)

    # 2. floresta: média de r por fase com IC 90%
    fig, ax = plt.subplots(figsize=(6, 3))
    ys = []
    for i, f in enumerate(("pretrain", "sft", "grok")):
        x = ok[ok.fase == f].r
        if len(x) >= 2:
            m, lo, hi = t_ci(x)
            ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", c=cor[f], capsize=4)
            ys.append(i)
    ax.axvspan(-EPS, EPS, color="k", alpha=0.08); ax.axvline(0, c="k", lw=0.8)
    ax.set_yticks(range(3), [nome[f] for f in ("pretrain", "sft", "grok")])
    ax.set(xlabel="r = log₁₀(t_mem / t_val), média e IC 90%", title="TOST: o intervalo cabe na faixa ±ε?")
    fig.tight_layout(); files.append(out / "2_floresta.png"); fig.savefig(files[-1], dpi=150); plt.close(fig)

    # 3. curvas do pré-treino (seed 2 de cada condição)
    h1 = t[(t.etapa == "H1") & (t.seed == 2)]
    if len(h1):
        fig, axs = plt.subplots(1, len(h1), figsize=(4 * len(h1), 3.5), squeeze=False)
        for ax, (_, s) in zip(axs[0], h1.iterrows()):
            ev = pd.read_parquet(grid.target(c, "pretrain", dict(subset=int(s.subset), reg=s.reg, seed=int(s.seed))) / "eval.parquet")
            v, k = pl.curve(ev, "val_ppl", "all"), pl.curve(ev, "canario_ajustado", c["primary"])
            ax.plot(v.epoca, v.valor, c="tab:blue"); ax.set_yscale("log"); ax.set_xscale("symlog", linthresh=1)
            ax2 = ax.twinx(); ax2.plot(k.epoca, k.valor, c="tab:red"); ax2.set_ylim(0, 1)
            for tt, cc in ((s.t_val, "tab:blue"), (s.t_mem, "tab:red")):
                if tt:
                    ax.axvline(tt, c=cc, ls="--", lw=1)
            ax.set(title=f"{int(s.subset / 1e6)}M, reg. {s.reg}", xlabel="época")
            ax.set_ylabel("PPL de validação", color="tab:blue"); ax2.set_ylabel(f"canários {c['primary']} ajustados", color="tab:red")
        fig.tight_layout(); files.append(out / "3_curvas_pretreino.png"); fig.savefig(files[-1], dpi=150); plt.close(fig)

    # 4. curvas do SFT por fração de U (seed de origem mais baixa de cada fração)
    h2 = df[(df.etapa == "H2")]
    if len(h2):
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.5))
        for frac, g in h2.groupby("frac"):
            s = g.sort_values("seed").iloc[0]
            ev = pd.read_parquet(grid.target(c, "sft", dict(seed=int(s.seed), ckpt="last", frac=float(frac))) / "eval.parquet")
            kv, u = pl.curve(ev, "qa_em", "K_val"), pl.curve(ev, "qa_em", "U_train_sft")
            axs[0].plot(kv.epoca, kv.valor, label=f"{frac:.0%} de U")
            if len(u):
                axs[1].plot(u.epoca, u.valor, label=f"{frac:.0%} de U")
        axs[0].set(title="EM em K_val (generalização)", xlabel="época do SFT")
        axs[1].set(title="EM em U_train (memorização)", xlabel="época do SFT")
        axs[0].legend(); fig.tight_layout(); files.append(out / "4_curvas_sft.png"); fig.savefig(files[-1], dpi=150); plt.close(fig)

    # 5. grokking: treino × validação por WD (seed 2, 30%)
    g = df[(df.etapa == "H3") & (df.seed == 2)]
    if len(g):
        fig, axs = plt.subplots(1, len(g), figsize=(3.5 * len(g), 3), squeeze=False)
        for ax, (_, s) in zip(axs[0], g.sort_values("wd").iterrows()):
            ev = pd.read_parquet(grid.target(c, "grok", dict(wd=float(s.wd), frac=0.3, seed=2, noise=0.0)) / "eval.parquet")
            for grp, cc in (("train", "tab:blue"), ("val", "tab:red")):
                a = pl.curve(ev, "acc", grp)
                ax.plot(a.epoca.clip(lower=1), a.valor, c=cc, label="treino" if grp == "train" else "validação")
            ax.set_xscale("log"); ax.set(title=f"WD {s.wd:g}", xlabel="época", ylim=(0, 1.02))
        axs[0][0].legend(); fig.tight_layout(); files.append(out / "5_grokking.png"); fig.savefig(files[-1], dpi=150); plt.close(fig)
    return files


# ----------------------------------------------------------------------------- principal
def main(out: str | Path = "results", choices: dict | None = None) -> dict:
    out = Path(out)
    c = choices or grid.load_choices()
    df = collect(c)
    out.mkdir(parents=True, exist_ok=True)
    times_for(df, c).to_csv(out / "runs.csv", index=False)
    tests, sens = run_tests(df, c), sensitivity(df, c)
    (out / "testes.md").write_text("# Testes pré-registrados\n\n" + f"Escolhas do piloto: {json.dumps(c)}\n\n" + to_md(tests))
    (out / "sensibilidade.md").write_text("# Análises de sensibilidade (H0)\n\n" + to_md(sens))  # figura 6 = esta tabela
    figs = figures(df, c, out / "figs")
    print((out / "testes.md").read_text())
    return {"runs": df, "tests": tests, "sens": sens, "figs": figs}


if __name__ == "__main__":
    main()
