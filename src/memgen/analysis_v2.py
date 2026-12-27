"""Análise da v2 (plano main track; pré-registro em docs/preregistro_v2.md).

Lê os resultados pequenos de cada run em shared/results (copiados pelo executor da fila de todos
os nós) e escreve tabelas e figuras em results/v2/.

  resumo por run       t_val (UP₂), PPL mínima, lacuna de overfitting G, t_mem por nível de dose
  tempos por exemplo   quando cada sequência de ruído fica memorizada de vez (EM = 1 daí em diante);
                       censurado se isso não acontece no orçamento
  Exp. A               modelo misto log10 t_val ~ ρ + (1|seed) por tipo de ruído; TOST do efeito em
                       ρ = 30% com ε = log10 1,5; Holm entre tipos; Cox por exemplo (dose e ρ)
  Exp. B               ramo sem ruído contra a origem, pareado por seed: razão das lacunas G e Δt_val
  Exp. C/D             lei de dose t_mem ∝ d^(-α) N^β P^(-γ) (AFT log-normal por run e nível, com
                       censura; Weibull AFT por exemplo como robustez), modelo de t_val, previsão de
                       d* com intervalo de 90% por bootstrap de runs, e a conferência fora da amostra
  Exp. E               r no controle positivo (CIFAR-10 com rótulos ruidosos)

Uso:
  python -m memgen.analysis_v2 report          tudo o que já terminou → results/v2/
  python -m memgen.analysis_v2 fit-dose-law    (tarefa D_fit) ajusta no C e grava as previsões de d*
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from memgen import times
from memgen.analysis import EPS, sign_p, t_ci, to_md, tost_verdict

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "shared" / "results"
OUT = REPO / "results" / "v2"
PREREG = REPO / "prereg"
THRESHOLDS = (0.3, 0.5, 0.7)
SIZE_PARAMS = {"6M": 6.0e6, "25M": 25.2e6, "85M": 85.1e6, "150M": 154.3e6, "300M": 302.3e6}
B_PRIMARY_EB = 4  # ramo primário do Exp. B (~0,5 × t_val)


# ----------------------------------------------------------------------------- leitura
def _curve(ev: pd.DataFrame, metrica: str, grupo: str) -> pd.DataFrame:
    return ev[(ev.metrica == metrica) & (ev.grupo == grupo)].sort_values("epoca")


def summarize_v2(run_dir: Path) -> dict:
    """Um run de pré-treino da v2 → uma linha."""
    info = json.loads((run_dir / "run.json").read_text())
    ev = pd.read_parquet(run_dir / "eval.parquet")
    a = info["args"]
    plan = info.get("noise_plan") or {}
    v = _curve(ev, "val_loss", "all")
    e, vl = v.epoca.to_numpy(), v.valor.to_numpy()
    s = {"run": run_dir.name, "etapa": run_dir.parent.name, "size": a["size"], "P": SIZE_PARAMS[a["size"]],
         "N": a["subset"], "E": a["E"], "lr": a["lr"], "seed": a["seed"], "tipo": plan.get("type", "none"),
         "rho": plan.get("rho", 0.0), "rho_real": plan.get("rho_real", 0.0),
         "doses": "-".join(map(str, plan.get("doses", []))), "off_from": a.get("noise_off_from"),
         "epochs": info["epochs"], "last_epoch": float(e.max())}
    s["diverged"] = not np.isfinite(vl).all()
    s["t_val"] = times.t_val_up2(e, vl)
    s["t_val_min"] = times.t_val_min(e, vl)
    i = int(np.nanargmin(vl))
    s["ppl_min"], s["ppl_end"] = float(np.exp(vl[i])), float(np.exp(vl[-1]))
    s["G"] = float(vl[-1] - vl[i])  # lacuna de overfitting em nats/token: quanto a validação piorou do mínimo ao fim
    if "passo" in v:
        p = dict(zip(v.epoca, v.passo))
        s["t_val_passo"] = p.get(s["t_val"]) if s["t_val"] is not None else None
    for g in ("bios_K_heldout", "bios_U"):
        c = _curve(ev, "val_loss", g)
        if len(c):
            s[f"min_{g}"] = float(c.valor.min())
            s[f"t_min_{g}"] = float(c.epoca.iloc[int(c.valor.argmin())])
    k = _curve(ev, "cloze_em", "K_heldout")
    if len(k):
        s["k_extraivel_last"] = float(k.valor.iloc[-1])
        s["t_K"] = times.t_first_above(k.epoca, k.valor, 0.5)
    for lv in plan.get("levels", []) + [{"name": "fantasma"}]:
        c = _curve(ev, "ruido_ajustado", lv["name"])
        if not len(c):
            continue
        s[f"max_{lv['name']}"] = float(c.valor.max())
        for th in THRESHOLDS:
            s[f"t_mem_{lv['name']}_{th:g}"] = times.t_first_above(c.epoca, c.valor, th)
    return s


def run_dirs(etapa: str) -> list[Path]:
    root = RESULTS / "runs" / "v2" / etapa
    return sorted(d for d in root.iterdir() if (d / "DONE").exists()) if root.exists() else []


def collect(etapas=("pilotA", "pilotLR", "A", "B", "C", "D")) -> pd.DataFrame:
    rows = [summarize_v2(d) | {"dir": str(d)} for et in etapas for d in run_dirs(et)]
    return pd.DataFrame(rows)


def stable_times(em: np.ndarray, epocas: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """em [n_aval, n_ex] → (tempo, evento, primeiro acerto) por exemplo.

    Tempo = primeira avaliação a partir da qual o exemplo é acertado em TODAS as seguintes
    (memorização estável); sem evento → censurado no fim. O primeiro acerto é a variante simples.
    """
    em = em.astype(bool)
    stable = np.flip(np.logical_and.accumulate(np.flip(em, 0), 0), 0)
    has = stable.any(0)
    idx = np.where(has, stable.argmax(0), len(epocas) - 1)
    first = np.where(em.any(0), epocas[em.argmax(0)], np.nan)
    return epocas[idx], has.astype(int), first


def example_times(run_dir: Path, s: dict | None = None) -> pd.DataFrame:
    """Tempos por exemplo de todos os níveis de ruído de um run (sem os fantasmas)."""
    pe = np.load(run_dir / "per_example.npz")
    ep = pe["epocas"]
    s = s or summarize_v2(run_dir)
    rows = []
    for k in pe.files:
        if not k.startswith("em:ruido:") or k.endswith("fantasma"):
            continue
        lvl = k.split(":")[-1]
        T, ev, first = stable_times(pe[k], ep)
        rows.append(pd.DataFrame({"run": run_dir.name, "nivel": lvl, "dose": int(lvl[1:]), "ex": np.arange(len(T)),
                                  "T": T, "evento": ev, "primeiro": first, "seed": s["seed"], "rho": s["rho"],
                                  "tipo": s["tipo"], "N": s["N"], "P": s["P"], "size": s["size"]}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# ----------------------------------------------------------------------------- estatística
def holm(p: list[float]) -> list[float]:
    """p-valores ajustados de Holm (1979)."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def mixed_slope(df: pd.DataFrame, y: str, x: str, group: str = "seed", level: float = 0.90) -> dict:
    """y ~ x + (1|grupo) por máxima verossimilhança restrita; inclinação, IC e p bilateral.
    Com poucos grupos ou variância de grupo nula cai para MQO (o MixedLM avisa e não converge)."""
    import statsmodels.formula.api as smf
    d = df[[y, x, group]].dropna()
    from scipy import stats
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = smf.mixedlm(f"{y} ~ {x}", d, groups=d[group]).fit(reml=True)
        b, se, p = float(m.params[x]), float(m.bse[x]), float(m.pvalues[x])
        dof = max(len(d) - 2, 1)
        kind = "misto"
    except Exception:
        m = smf.ols(f"{y} ~ {x}", d).fit()
        b, se, p, dof, kind = float(m.params[x]), float(m.bse[x]), float(m.pvalues[x]), int(m.df_resid), "MQO"
    h = stats.t.ppf(0.5 + level / 2, dof) * se
    return {"b": b, "lo": b - h, "hi": b + h, "p": p, "n": len(d), "modelo": kind}


def paired(a: pd.Series, b: pd.Series) -> tuple[float, float, float, int]:
    """Média e IC 90% de a − b, pareado pelo índice (seed)."""
    common = a.index.intersection(b.index)
    d = (a.loc[common] - b.loc[common]).dropna()
    if len(d) < 2:
        return (float(d.mean()) if len(d) else float("nan"), float("nan"), float("nan"), len(d))
    m, lo, hi = t_ci(d)
    return m, lo, hi, len(d)


# ----------------------------------------------------------------------------- Exp. A
def exp_A(df: pd.DataFrame) -> list[dict]:
    a = df[df.etapa == "A"].copy()
    if not len(a):
        return []
    a["ltv"] = np.log10(a.t_val.astype(float))
    a["lppl"] = np.log10(a.ppl_min)
    clean = a[a.tipo == "none"]
    R, pv = [], []
    for kind in ("tokens", "shuffled", "bios"):
        k = pd.concat([clean, a[a.tipo == kind]])
        if (a.tipo == kind).sum() < 3:
            continue
        m = mixed_slope(k, "ltv", "rho")
        d30 = (0.3 * m["b"], 0.3 * m["lo"], 0.3 * m["hi"])
        row = {"teste": f"A1 Δlog10 t_val em ρ = 30% ({kind})", "n": m["n"], "estimativa": d30[0],
               "ic90": (d30[1], d30[2]), "p": m["p"],
               "decisao": {"equivalente": "t_val não se move (leitura ii)", "diferente": "ρ move t_val (leitura i)",
                           "inconclusivo": "inconclusivo"}[tost_verdict(d30[1], d30[2])],
               "extra": f"modelo {m['modelo']}; censurados {int(k.t_val.isna().sum())}"}
        R.append(row); pv.append(m["p"])
        for d in sorted(a[a.tipo == kind].doses.unique()):
            kd = pd.concat([clean, a[(a.tipo == kind) & (a.doses == d)]])
            md = mixed_slope(kd, "ltv", "rho")
            R.append({"teste": f"A1 por dose: {kind}, d = {d}", "n": md["n"], "estimativa": 0.3 * md["b"],
                      "ic90": (0.3 * md["lo"], 0.3 * md["hi"]), "p": md["p"],
                      "decisao": tost_verdict(0.3 * md["lo"], 0.3 * md["hi"]), "extra": "secundário"})
        mp = mixed_slope(k, "lppl", "rho")
        R.append({"teste": f"A2 Δlog10 PPL mínima em ρ = 30% ({kind})", "n": mp["n"], "estimativa": 0.3 * mp["b"],
                  "ic90": (0.3 * mp["lo"], 0.3 * mp["hi"]), "p": mp["p"], "decisao": "descritivo"})
    for row, padj in zip([r for r in R if r["teste"].startswith("A1 Δ")], holm(pv)):
        row["extra"] += f"; p Holm {padj:.4f}"
    # A3: quando o ruído é muito, t_val acompanha t_mem?
    for (kind, rho, d), g in a[(a.rho >= 0.10)].groupby(["tipo", "rho", "doses"]):
        r = np.log10(g[f"t_mem_d{d}_0.5"].astype(float) / g.t_val.astype(float)).dropna()
        if len(r) >= 2:
            m, lo, hi = t_ci(r)
            R.append({"teste": f"A3 r em ρ = {rho:.0%}: {kind}, d = {d}", "n": len(r), "estimativa": m,
                      "ic90": (lo, hi), "decisao": tost_verdict(lo, hi), "extra": f"{len(g) - len(r)} censurados"})
    return R


def exp_A_cox(tempos: pd.DataFrame) -> list[dict]:
    """A4: risco de memorização por exemplo (Cox, erros robustos por run) com log2 d e log10 ρ."""
    from lifelines import CoxPHFitter
    R = []
    for kind, t in tempos.groupby("tipo"):
        t = t.assign(log2d=np.log2(t.dose), log10rho=np.log10(t.rho))
        if t.log2d.nunique() < 2 or t.evento.sum() < 10:
            continue
        cph = CoxPHFitter().fit(t[["T", "evento", "log2d", "log10rho", "run"]], "T", "evento", cluster_col="run")
        for cov in ("log2d", "log10rho"):
            ci = cph.confidence_intervals_.loc[cov]
            R.append({"teste": f"A4 Cox ({kind}): HR por {'2× doses' if cov == 'log2d' else '10× ρ'}", "n": len(t),
                      "estimativa": float(np.exp(cph.params_[cov])),
                      "ic90": (float(np.exp(ci.iloc[0])), float(np.exp(ci.iloc[1]))), "p": float(cph.summary.loc[cov, "p"]),
                      "decisao": "descritivo", "extra": "IC 95% robusto por run"})
    return R


# ----------------------------------------------------------------------------- Exp. B
def exp_B(df: pd.DataFrame) -> list[dict]:
    a, b = df[df.etapa == "A"], df[df.etapa == "B"]
    if not len(b):
        return []
    R, pv = [], []
    for (tipo, rho, d, eb), g in b.groupby(["tipo", "rho", "doses", "off_from"]):
        src = a[(a.tipo == tipo) & (a.rho == rho) & (a.doses == d)].set_index("seed")
        br = g.set_index("seed")
        lg = paired(np.log10(br.G.clip(lower=1e-6)), np.log10(src.G.clip(lower=1e-6)))
        lt = paired(np.log10(br.t_val.astype(float)), np.log10(src.t_val.astype(float)))
        primary = math.isclose(eb, B_PRIMARY_EB)
        from scipy import stats
        common = br.index.intersection(src.index)
        diff = (np.log10(br.G.clip(lower=1e-6)) - np.log10(src.G.clip(lower=1e-6))).loc[common].dropna()
        p = float(stats.ttest_1samp(diff, 0).pvalue) if len(diff) >= 2 else float("nan")
        qual = "" if tipo == "tokens" else f"{tipo}, "
        row = {"teste": f"B1 log10(G sem ruído / G com ruído): {qual}ρ = {rho:.0%}, d = {d}, remoção na época {eb:g}",
               "n": lg[3], "estimativa": lg[0], "ic90": (lg[1], lg[2]), "p": p,
               "decisao": {"equivalente": "remover não muda a degradação", "diferente": "remover muda a degradação",
                           "inconclusivo": "inconclusivo"}[tost_verdict(lg[1], lg[2])] if lg[3] >= 2 else "",
               "extra": ("primário" if primary else "secundário") +
                        f"; Δlog10 t_val {lt[0]:+.3f} [{lt[1]:.3f}; {lt[2]:.3f}]"}
        R.append(row)
        if primary:
            pv.append((row, p))
    for (row, _), padj in zip(pv, holm([p for _, p in pv])):
        row["extra"] += f"; p Holm {padj:.4f}"
    return R


def exp_B_secondary(df: pd.DataFrame) -> list[dict]:
    """Secundárias registradas do B (pré-registro, seção B) que faltavam; a remoção nas épocas 2 e 8 e o Δlog10
    t_val já estão no exp_B. (1) ΔPPL mínima pareada por seed: log10(PPL mín. do ramo / PPL mín. da origem).
    (2) Esquecimento das sondas de ruído depois da remoção: das sondas acertadas (EM) na época da remoção, a
    fração que continua acertada na última avaliação, no ramo (sem ruído) e na origem (com ruído)."""
    a, b = df[df.etapa == "A"], df[df.etapa == "B"]
    R = []
    for (tipo, rho, d, eb), g in b.groupby(["tipo", "rho", "doses", "off_from"]):
        src = a[(a.tipo == tipo) & (a.rho == rho) & (a.doses == d)].set_index("seed")
        br = g.set_index("seed")
        lp = paired(np.log10(br.ppl_min.astype(float)), np.log10(src.ppl_min.astype(float)))
        k, mem0, ret_b, ret_s = f"em:ruido:d{d}", [], {}, {}
        for seed in br.index.intersection(src.index):
            pb = np.load(Path(br.loc[seed, "dir"]) / "per_example.npz")
            ps = np.load(Path(src.loc[seed, "dir"]) / "per_example.npz")
            m0 = ps[k][int(np.argmin(np.abs(ps["epocas"] - eb)))].astype(bool)
            mem0.append(m0.mean())
            if m0.any():
                ret_b[seed] = pb[k][-1].astype(bool)[m0].mean()
                ret_s[seed] = ps[k][-1].astype(bool)[m0].mean()
        rb, rs = pd.Series(ret_b, dtype=float), pd.Series(ret_s, dtype=float)
        dr = paired(rb, rs)
        esq = (f"das acertadas, seguem acertadas no fim: ramo {rb.mean():.1%}, origem {rs.mean():.1%} "
               f"(ramo − origem {dr[0]:+.3f} [{dr[1]:.3f}; {dr[2]:.3f}], n {dr[3]})") if len(rb) else \
            "nenhuma sonda acertada na remoção"
        qual = "" if tipo == "tokens" else f"{tipo}, "
        R.append({"teste": f"B secundárias: {qual}ρ = {rho:.0%}, d = {d}, remoção na época {eb:g}", "n": lp[3],
                  "estimativa": lp[0], "ic90": (lp[1], lp[2]), "decisao": "secundário",
                  "extra": f"estimativa: Δlog10 PPL mín. (ramo − origem); sondas acertadas na remoção "
                           f"{np.mean(mem0):.1%}; {esq}"})
    return R


# ----------------------------------------------------------------------------- Exp. C e D: lei de dose
def law_rows(df: pd.DataFrame, etapas=("C",)) -> pd.DataFrame:
    """Uma linha por (run, nível): t_mem a 50% (censurado no fim do orçamento) e t_val do run."""
    rows = []
    for _, s in df[df.etapa.isin(etapas)].iterrows():
        for d in map(int, str(s.doses).split("-")):
            tm = s.get(f"t_mem_d{d}_0.5")
            ok = tm is not None and not (isinstance(tm, float) and np.isnan(tm))
            rows.append({"run": s.run, "seed": s.seed, "size": s["size"], "N": s.N, "P": s.P, "d": d,
                         "T": float(tm) if ok else float(s.last_epoch), "evento": int(ok),
                         "t_val": s.t_val, "last_epoch": s.last_epoch})
    return pd.DataFrame(rows)


def _aft(rows: pd.DataFrame, formula: str):
    from lifelines import LogNormalAFTFitter
    return LogNormalAFTFitter().fit(rows[["T", "evento", "d", "N", "P"]], "T", "evento", formula=formula)


LAW = "np.log(d) + np.log(N) + np.log(P)"


def fit_law(rows: pd.DataFrame) -> dict:
    """log t_mem = c − α log d + β log N − γ log P + σ ε (log-normal, com censura)."""
    m = _aft(rows, LAW)
    p = m.params_.loc["mu_"]
    return {"alpha": -float(p["np.log(d)"]), "beta": float(p["np.log(N)"]), "gamma": -float(p["np.log(P)"]),
            "c": float(p["Intercept"]), "model": m}


def fit_tval(df_runs: pd.DataFrame):
    """log t_val = a + b log N + c log P (log-normal, censurado quando o UP₂ não dispara)."""
    from lifelines import LogNormalAFTFitter
    r = df_runs.reset_index(drop=True)
    r = r.assign(T=r.t_val.astype(float).fillna(r.last_epoch).astype(float), evento=r.t_val.notna().astype(int))
    return LogNormalAFTFitter().fit(r[["T", "evento", "N", "P"]], "T", "evento", formula="np.log(N) + np.log(P)")


def predict_dstar(law, tval_model, N: float, P: float) -> float:
    """d* tal que a mediana prevista de t_mem(d*) = mediana prevista de t_val (log-normal: mediana = e^μ)."""
    pm, pt = law.params_.loc["mu_"], tval_model.params_.loc["mu_"]
    mu_val = pt["Intercept"] + pt["np.log(N)"] * math.log(N) + pt["np.log(P)"] * math.log(P)
    mu_mem1 = pm["Intercept"] + pm["np.log(N)"] * math.log(N) + pm["np.log(P)"] * math.log(P)
    return float(math.exp((mu_val - mu_mem1) / pm["np.log(d)"]))


def bootstrap_dstar(df: pd.DataFrame, targets: list[tuple[str, float, float]], B: int = 500, seed: int = 0) -> dict:
    """Intervalo de 90% de d* por bootstrap de runs dentro de cada condição (N, P) do C."""
    c = df[df.etapa == "C"]
    rng = np.random.default_rng(seed)
    lr_all = law_rows(c)
    law = _aft(lr_all, LAW)
    tv = fit_tval(c)
    point = {name: predict_dstar(law, tv, N, P) for name, N, P in targets}
    draws = {name: [] for name, _, _ in targets}
    groups = [g for _, g in c.groupby(["N", "P"])]
    for _ in range(B):
        sample = pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in groups], ignore_index=True)
        sample = sample.assign(run=[f"{r}#{i}" for i, r in enumerate(sample.run)])
        try:
            lb, tb = _aft(law_rows(sample), LAW), fit_tval(sample)
        except Exception:
            continue
        for name, N, P in targets:
            draws[name].append(predict_dstar(lb, tb, N, P))
    out = {}
    for name, _, _ in targets:
        x = np.log2(np.asarray(draws[name]))
        out[name] = {"d_star": point[name], "pi90": [float(2 ** np.quantile(x, 0.05)), float(2 ** np.quantile(x, 0.95))],
                     "B_ok": int(len(x))}
    return out


def observed_dstar(df_runs: pd.DataFrame) -> dict:
    """d* observado numa condição: o mesmo modelo log-normal só com log d, nos runs dessa condição,
    igualado à mediana de t_val desses runs; e a interpolação de r médio em log2 d (como na v1)."""
    rows = law_rows(df_runs, etapas=tuple(df_runs.etapa.unique()))
    tv = df_runs.t_val.dropna().astype(float)
    if len(tv) < len(df_runs) / 2:
        return {"d_star": None, "motivo": "t_val censurado na maioria dos runs"}
    from lifelines import LogNormalAFTFitter
    m = LogNormalAFTFitter().fit(rows[["T", "evento", "d"]], "T", "evento", formula="np.log(d)")
    p = m.params_.loc["mu_"]
    d_aft = math.exp((math.log(float(np.median(tv))) - p["Intercept"]) / p["np.log(d)"])
    ok = rows[rows.evento == 1]
    rbar = ok.assign(r=np.log10(ok["T"] / ok.t_val.astype(float))).groupby("d").r.mean()
    d_int = None
    ds = sorted(rbar.index)
    for lo, hi in zip(ds, ds[1:]):
        if rbar[lo] >= 0 >= rbar[hi]:
            w = rbar[lo] / (rbar[lo] - rbar[hi])
            d_int = float(2 ** (math.log2(lo) + w * (math.log2(hi) - math.log2(lo))))
    return {"d_star": d_aft, "d_star_interp": d_int, "r_medio_por_d": {int(k): float(v) for k, v in rbar.items()}}


def fit_dose_law() -> dict:
    """Tarefa D_fit: ajusta no C e grava prereg/D_previsoes.json (com hash) antes dos runs do D."""
    from memgen.plan_v2 import D_TEST
    df = collect(("C",))
    rows = law_rows(df)
    law = fit_law(rows)
    targets = [(f"{s}_{N // 1_000_000}M", float(N), SIZE_PARAMS[s]) for s, N in D_TEST]
    pred = bootstrap_dstar(df, targets)
    out = {"criado_em": time.strftime("%Y-%m-%d %H:%M:%S"), "n_runs_C": int(len(df)),
           "lei": {k: v for k, v in law.items() if k != "model"},
           "previsoes": pred,
           "regra": "confirmado se o d* observado (AFT log-normal nos 5 runs da condição) cair no intervalo de 90%; "
                    "critério secundário: |log2(d*_obs / d*_prev)| <= 1"}
    PREREG.mkdir(exist_ok=True)
    p = PREREG / "D_previsoes.json"
    p.write_text(json.dumps(out, indent=1))
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    (PREREG / "D_previsoes.sha256").write_text(f"{h}  D_previsoes.json\n")
    print(json.dumps(out, indent=1))
    print(f"sha256 {h}. Suba D_previsoes.json no OSF e grave o link em prereg/OSF_URL_D para liberar os runs do D.")
    return out


def exp_C(df: pd.DataFrame) -> list[dict]:
    c = df[df.etapa == "C"]
    if c.groupby(["N", "P"]).ngroups < 3:
        return []
    rows = law_rows(c)
    law = fit_law(rows)
    ci = law["model"].confidence_intervals_
    R = []
    for name, cov, sign in (("α (dose)", "np.log(d)", -1), ("β (dados)", "np.log(N)", 1), ("γ (tamanho)", "np.log(P)", -1)):
        lo, hi = sorted(sign * ci.loc[("mu_", cov)].to_numpy())
        R.append({"teste": f"C lei de dose: {name}", "n": len(rows), "estimativa": sign * float(law["model"].params_.loc[("mu_", cov)]),
                  "ic90": (float(lo), float(hi)), "decisao": "> 0" if lo > 0 else "< 0" if hi < 0 else "inclui 0",
                  "extra": "IC 95% (log-normal AFT por run e nível)"})
    for (N, P), g in c.groupby(["N", "P"]):
        o = observed_dstar(g.assign(etapa="C"))
        R.append({"teste": f"C d* observado: {g['size'].iloc[0]}, {int(N // 1e6)}M", "n": len(g),
                  "estimativa": o.get("d_star"), "decisao": "descritivo",
                  "extra": f"interpolação {o.get('d_star_interp')}; r por d {o.get('r_medio_por_d')}"})
    return R


def exp_D(df: pd.DataFrame) -> list[dict]:
    p = PREREG / "D_previsoes.json"
    d = df[df.etapa == "D"]
    if not p.exists() or not len(d):
        return []
    pred = json.loads(p.read_text())["previsoes"]
    R = []
    for name, pr in pred.items():
        size, N = name.split("_")
        g = d[(d["size"] == size) & (d.N == int(N[:-1]) * 1_000_000)]
        if not len(g):
            continue
        o = observed_dstar(g)
        ds = o.get("d_star")
        inside = ds is not None and pr["pi90"][0] <= ds <= pr["pi90"][1]
        R.append({"teste": f"D previsão fora da amostra: {name}", "n": len(g), "estimativa": ds,
                  "ic90": tuple(pr["pi90"]),
                  "decisao": "confirmada" if inside else ("não testável" if ds is None else "não confirmada"),
                  "extra": f"previsto {pr['d_star']:.2f}; |log2 razão| = "
                           f"{abs(math.log2(ds / pr['d_star'])):.2f}" if ds else o.get("motivo", "")})
    return R


# ----------------------------------------------------------------------------- Exp. E
def exp_E() -> list[dict]:
    root = RESULTS / "runs" / "v2" / "E"
    if not root.exists():
        return []
    from memgen import positive_control as pc
    rows = [pc.summarize(d) | {"noise": json.loads((d / "run.json").read_text())["args"]["noise"]}
            for d in sorted(root.iterdir()) if (d / "DONE").exists()]
    if not rows:
        return []
    df = pd.DataFrame(rows)
    R = []
    for noise, g in df[df.noise > 0].groupby("noise"):
        for col, nome in (("r_acc", "t_val = máx. acurácia (primária)"), ("r", "t_val = UP₂ na perda (sensibilidade)")):
            r = g[col].dropna()
            if len(r) >= 2:
                m, lo, hi = t_ci(r)
                R.append({"teste": f"E r com {noise:.0%} de rótulos ruidosos, {nome}", "n": len(r),
                          "estimativa": m, "ic90": (lo, hi), "decisao": tost_verdict(lo, hi),
                          "extra": f"esperado: equivalente; {len(g) - len(r)} censurados"})
    return R


def exp_E_removal() -> list[dict]:
    """Teste de remoção no controle positivo (adicional, fora do pré-registro): o B1 no CIFAR-10 ruidoso,
    onde se sabe que memorizar os rótulos ruidosos causa a degradação. Esperado: remover muda a degradação.

    Medida principal: log10 da razão entre a perda de validação mediana do ramo sem ruído, da época da remoção
    ao fim, e a do run do E com a mesma seed na mesma janela. A mediana ignora os picos isolados de uma só
    avaliação (perda de 13 a 147), que aparecem nos runs que ajustam dados limpos, inclusive no E sem ruído;
    a média vai junto no relatório. A medida do B1 (G = fim − mínimo) vai como
    secundária: no CIFAR a perda volta a cair perto do fim (double descent), então G fica perto de 0 em
    vários runs do E e não mede a degradação (docs/desvios_v2.md). O tronco (até a remoção) repete o run do
    E com a mesma inicialização e a mesma ordem; a diferença na perda de validação na época da remoção mede
    só o não determinismo da GPU."""
    root_b, root_e = RESULTS / "runs" / "v2" / "E_B", RESULTS / "runs" / "v2" / "E"
    if not (root_b.exists() and root_e.exists()):
        return []
    from memgen import positive_control as pc

    def load(root: Path) -> pd.DataFrame:
        rows = []
        for d in sorted(root.iterdir()):
            if (d / "DONE").exists():
                s = pc.summarize(d)
                ev = pd.read_parquet(d / "eval.parquet")
                vl = ev[(ev.metrica == "perda") & (ev.grupo == "val")]
                s["vl"] = pd.Series(vl.valor.to_numpy(), index=vl.epoca.round(4).to_numpy())
                rows.append(s)
        return pd.DataFrame(rows)

    b, e = load(root_b), load(root_e)
    if not len(b) or not len(e):
        return []
    R = []
    for (noise, eb), g in b.groupby(["noise", "clean_from"]):
        src = e[np.isclose(e.noise, noise)].set_index("seed")
        br = g.set_index("seed")
        post = lambda df, f: df.vl.map(lambda v: float(f(v[v.index >= eb])))
        lm = paired(np.log10(post(br, np.median)), np.log10(post(src, np.median)))
        la = paired(np.log10(post(br, np.mean)), np.log10(post(src, np.mean)))
        lg = paired(np.log10(br.G.clip(lower=1e-6)), np.log10(src.G.clip(lower=1e-6)))
        acc = paired(br.test_acc_last, src.test_acc_last)
        common = br.index.intersection(src.index)
        tronco = max((abs(br.vl[k].get(round(float(eb), 4), np.nan) - src.vl[k].get(round(float(eb), 4), np.nan))
                      for k in common), default=float("nan"))
        R.append({"teste": f"E-B log10(perda mediana de validação sem ruído / com ruído, da remoção ao fim): "
                           f"{noise:.0%} de rótulos ruidosos, remoção na época {eb:g}",
                  "n": lm[3], "estimativa": lm[0], "ic90": (lm[1], lm[2]),
                  "decisao": {"equivalente": "remover não muda a degradação", "diferente": "remover muda a degradação",
                              "inconclusivo": "inconclusivo"}[tost_verdict(lm[1], lm[2])] if lm[3] >= 2 else "",
                  "extra": ("primário" if math.isclose(eb, B_PRIMARY_EB) else "secundário") +
                           f"; adicional; esperado: muda; com a média {la[0]:+.3f} [{la[1]:.3f}; {la[2]:.3f}]; "
                           f"G do B1 {lg[0]:+.3f} [{lg[1]:.3f}; {lg[2]:.3f}]; "
                           f"Δ acurácia final no teste {acc[0]:+.3f} [{acc[1]:.3f}; {acc[2]:.3f}]; "
                           f"tronco: |Δ perda val| na remoção ≤ {tronco:.3f}"})
    return R


def exp_F_removal(etapa_b: str = "F_B", etapa_f: str = "F", rotulo: str = "F-B") -> list[dict]:
    """Teste de remoção no SFT real (F-B, exploratório; docs/desvios_v2.md): as Unknown saem do treino a partir
    da época k, com o mesmo número de passos (completado com Known). Compara com o run do F com a mesma seed.

    Medida principal (definida antes dos runs): Δ EM nas Known do teste no fim (ramo − run do F), pareada por
    seed, IC 90%. "Recupera" se o IC fica acima de 0. A remoção na época 2 é a primária (entre t_val ≈ 1 e
    t_mem ≈ 2,75 no F). Vão junto: a fração do dano recuperada (o dano é a diferença para o F com 0% de
    Unknown), a medida do B1 (log10 da razão de G na perda do teste) e a do E-B (log10 da razão da perda
    mediana do teste da remoção ao fim), as duas com ε, e as Unknown do treino ajustadas no fim."""
    root_b, root_f = RESULTS / "runs" / "v2" / etapa_b, RESULTS / "runs" / "v2" / etapa_f
    if not (root_b.exists() and root_f.exists()):
        return []
    from memgen import real_sft
    from memgen.plan_v2 import SEEDS

    def load(root: Path) -> pd.DataFrame:
        rows = []
        for d in sorted(root.glob("rsft_*")):
            if not (d / "DONE").exists():
                continue
            s = real_sft.summarize(d)
            if s["seed"] not in SEEDS:
                continue
            ev = pd.read_parquet(d / "eval.parquet")
            tl = ev[(ev.metrica == "qa_perda") & (ev.grupo == "test")].sort_values("epoca")
            s["tl"] = pd.Series(tl.valor.to_numpy(), index=tl.epoca.round(4).to_numpy())
            s["G"] = float(tl.valor.iloc[-1] - tl.valor.min())
            u = ev[(ev.metrica == "qa_em") & (ev.grupo == "train_U")].sort_values("epoca")
            s["U_end"] = float(u.valor.iloc[-1]) if len(u) else float("nan")
            rows.append(s)
        return pd.DataFrame(rows)

    b, f = load(root_b), load(root_f)
    if not len(b) or not len(f):
        return []
    from memgen.plan_v2 import F_B_OFF
    R = []
    for (frac, k, lr), g in b.groupby(["frac", "clean_from", "lr"]):
        same_lr = np.isclose(f.lr, lr)
        base = f[np.isclose(f.frac, 0) & same_lr].set_index("seed")
        src = f[np.isclose(f.frac, frac) & same_lr].set_index("seed")
        br = g.set_index("seed")
        dk = paired(br.em_test_K_end, src.em_test_K_end)
        dano = paired(base.em_test_K_end, src.em_test_K_end)
        rec = dk[0] / dano[0] if dano[0] > 0 else float("nan")
        post = lambda df: df.tl.map(lambda v: float(np.median(v[v.index >= k])))
        lm = paired(np.log10(post(br)), np.log10(post(src)))
        lg = paired(np.log10(br.G.clip(lower=1e-6)), np.log10(src.G.clip(lower=1e-6)))
        du = paired(br.U_end, src.U_end)
        common = br.index.intersection(src.index)
        tronco = max((abs(br.tl[i].get(round(float(k), 4), np.nan) - src.tl[i].get(round(float(k), 4), np.nan))
                      for i in common), default=float("nan"))
        dec = "" if dk[3] < 2 else ("remover recupera as Known" if dk[1] > 0 else
                                    "remover piora as Known" if dk[2] < 0 else "inconclusivo")
        R.append({"teste": f"{rotulo} Δ EM nas Known do teste no fim (sem Unknown − com Unknown): {frac:.0%} de "
                           f"Unknown, remoção na época {k:g}, lr {lr:g}",
                  "n": dk[3], "estimativa": dk[0], "ic90": (dk[1], dk[2]), "decisao": dec,
                  "extra": ("primário" if k == F_B_OFF[1] else "secundário") +
                           f"; adicional; esperado: recupera; fração do dano recuperada {rec:.2f} "
                           f"(dano {dano[0]:.3f}); medida do B1 {lg[0]:+.3f} [{lg[1]:.3f}; {lg[2]:.3f}] "
                           f"({tost_verdict(lg[1], lg[2]) if lg[3] >= 2 else ''}); medida do E-B {lm[0]:+.3f} "
                           f"[{lm[1]:.3f}; {lm[2]:.3f}] ({tost_verdict(lm[1], lm[2]) if lm[3] >= 2 else ''}); "
                           f"Δ Unknown do treino ajustadas no fim {du[0]:+.3f}; tronco: |Δ perda do teste| na "
                           f"remoção ≤ {tronco:.3f}"})
    return R


def exp_F_fill_vs_drop(k: int = 2) -> list[dict]:
    """Controle do F-B (exploratório; docs/desvios_v2.md): o ramo que completa a época com Known (F_B) contra o que
    só tira as Unknown (F_BD), mesma seed, fração e época de remoção. Δ EM nas Known do teste no fim (fill − drop):
    quanto da recuperação vem do reforço das Known, e não da remoção. A recuperação do drop contra o F sai no
    exp_F_removal("F_BD")."""
    rb, rd = RESULTS / "runs" / "v2" / "F_B", RESULTS / "runs" / "v2" / "F_BD"
    if not (rb.exists() and rd.exists()):
        return []
    from memgen import real_sft
    from memgen.plan_v2 import SEEDS

    def load(root):
        rows = [real_sft.summarize(d) for d in sorted(root.glob("rsft_*")) if (d / "DONE").exists()]
        return pd.DataFrame([r for r in rows if r["seed"] in SEEDS and r["clean_from"] == k])

    fb, fd = load(rb), load(rd)
    if not len(fb) or not len(fd):
        return []
    R = []
    for frac, g in fd.groupby("frac"):
        src = fb[np.isclose(fb.frac, frac)].set_index("seed")
        d = paired(src.em_test_K_end, g.set_index("seed").em_test_K_end)
        R.append({"teste": f"F-B fill − drop: Δ EM nas Known do teste no fim, {frac:.0%} de Unknown, remoção na época {k}",
                  "n": d[3], "estimativa": d[0], "ic90": (d[1], d[2]), "decisao": "exploratório",
                  "extra": "> 0: parte da recuperação vem das Known extras do modo fill"})
    return R


def exp_B_knowledge(df: pd.DataFrame) -> list[dict]:
    """B1 numa medida de conhecimento (exploratório, pós-hoc; docs/desvios_v2.md): Δ cloze das biografias de K
    retidas no fim (ramo sem ruído − run do A com a mesma seed). Decidida depois de ver o F-B parcial, em que a
    medida do B1 (G na perda) não acompanha o efeito que aparece na EM das Known."""
    a, b = df[df.etapa == "A"], df[df.etapa == "B"]
    if not len(b) or "k_extraivel_last" not in b:
        return []
    R = []
    for (rho, d, eb), g in b.groupby(["rho", "doses", "off_from"]):
        src = a[(a.tipo == "tokens") & (a.rho == rho) & (a.doses == d)].set_index("seed")
        k = paired(g.set_index("seed").k_extraivel_last, src.k_extraivel_last)
        R.append({"teste": f"B1-K Δ cloze das K retidas no fim (sem ruído − com ruído): ρ = {rho:.0%}, d = {d}, "
                           f"remoção na época {eb:g}", "n": k[3], "estimativa": k[0], "ic90": (k[1], k[2]),
                  "decisao": "exploratório", "extra": "pós-hoc; comparar com o F-B"})
    return R


def exp_W() -> list[dict]:
    """Exp. W (exploratório; docs/desvios_v2.md): o núcleo do A (limpo, tokens com ρ = 10% e 30%, d = 1 e 16)
    e do B (remoção na época 4 a partir de ρ = 10%) com texto da web (FineWeb-Edu) no lugar do TinyStories.
    Mesmas análises e mesmas regras de decisão do A1, A2, A3 e B1."""
    df = collect(("W_A", "W_B"))
    if not len(df):
        return []
    df = df.assign(etapa=df.etapa.map({"W_A": "A", "W_B": "B"}))
    R = exp_A(df) + exp_B(df)
    for r in R:
        r["teste"] = "W " + r["teste"]
    return R


def exp_BX() -> list[dict]:
    """B-X (exploratório; docs/desvios_v2.md): o B1 com remoção na época 4 em mais dois cenários, com as mesmas
    análises e regras do B1. B85: o modelo de 85M (LR da regra registrada), tokens, ρ = 1% e 10%, d = 1 e 16.
    BT: o modelo de 25M com os ruídos shuffled e bios, ρ = 10%, d = 1 e 16. A fonte de cada ramo é um run novo
    com o mesmo desenho do A (guarda o estado da época 4)."""
    R = []
    for tag, nome in (("B85", "85M"), ("BT", "25M, outros ruídos")):
        df = collect((f"{tag}_A", f"{tag}_B"))
        if not len(df):
            continue
        df = df.assign(etapa=df.etapa.map({f"{tag}_A": "A", f"{tag}_B": "B"}))
        for r in exp_B(df):
            r["teste"] = f"B-X ({nome}) " + r["teste"]
            R.append(r)
    return R


def c_lr_check() -> list[dict]:
    """C com o melhor LR do PX (CX, exploratório): t_val, PPL mínima e d* lado a lado com o C (mesmas seeds,
    mesmas células). Pergunta: a lei de dose depende de o LR ter ficado na borda da grade?"""
    root = RESULTS / "runs" / "v2" / "C_lrx"
    if not root.exists():
        return []
    df = collect(("C", "C_lrx"))
    if not len(df) or not (df.etapa == "C_lrx").any():
        return []
    R = []
    for (size, N), g in df[df.etapa == "C_lrx"].groupby(["size", "N"], sort=False):
        c = df[(df.etapa == "C") & (df["size"] == size) & (df.N == N)]
        lado = []
        for nome, x in (("C", c), ("CX", g)):
            o = observed_dstar(x.assign(etapa="C")) if len(x) >= 2 else {}
            ds = o.get("d_star")
            lado.append(f"{nome} (lr {x.lr.iloc[0]:g}, n {len(x)}): PPL mín. {x.ppl_min.mean():.3f}, "
                        f"t_val {x.t_val.astype(float).median():.2f}, d* {ds:.2f}" if ds is not None else
                        f"{nome} (lr {x.lr.iloc[0]:g}, n {len(x)}): PPL mín. {x.ppl_min.mean():.3f}, sem d*")
        R.append({"teste": f"CX d* com o LR do PX: {size}, {int(N // 1e6)}M", "n": len(g),
                  "estimativa": observed_dstar(g.assign(etapa="C")).get("d_star") if len(g) >= 2 else None,
                  "decisao": "exploratório", "extra": "; ".join(lado)})
    return R


def lr_extension() -> list[dict]:
    """Piloto de LR estendido (exploratório): PPL mínima média (seeds 0 e 1) na grade registrada e em 2× e 4×
    o maior LR dela. Não muda o LR do C, que segue a regra registrada; mede quão longe do ótimo ele ficou."""
    from memgen import plan_v2 as pv
    from memgen.names import robust_id
    R = []
    for size, grid in pv.LR_GRID.items():
        lrs = [(lr, "pilotLR", "grade") for lr in grid] + \
              [(round(grid[-1] * k, 10), "pilotLR_ext", "extensão") for k in pv.LR_EXT]
        rows = []
        for lr, root, origem in lrs:
            v = [pv.ppl_min(RESULTS / "runs" / "v2" / root /
                            robust_id(size, 5_000_000, pv.BASE["E"], lr, s, "tokens", pv.RHO_C, pv.DOSES_C))
                 for s in pv.PILOT_SEEDS]
            v = [x for x in v if x is not None]
            if v:
                rows.append((lr, origem, float(np.mean(v)), len(v)))
        if not any(o == "extensão" for _, o, _, _ in rows):
            continue
        best = min(m for _, _, m, _ in rows)
        grid_best = min((m for _, o, m, _ in rows if o == "grade"), default=float("nan"))
        for lr, origem, m, n in rows:
            R.append({"teste": f"PPL mínima média, {size}, lr {lr:g} ({origem})", "n": n, "estimativa": m,
                      "decisao": "melhor" if m == best else "",
                      "extra": f"{100 * (m / grid_best - 1):+.1f}% contra o melhor da grade"})
    return R


# ----------------------------------------------------------------------------- Exp. F (exploratório)
def exp_F(etapa: str = "F", rotulo: str = "F") -> list[dict]:
    """SFT real (Gekhman): r por fração de Unknown e a queda nas Known do teste. Pythia: α da lei
    t_mem ∝ d^-α com as duplicatas do Pile, por tamanho (AFT log-normal com censura intervalar).
    exp_F("F2", "F2") faz o mesmo com o segundo modelo (runs/v2/F2)."""
    root = RESULTS / "runs" / "v2" / etapa
    if not root.exists():
        return []
    R = []
    from memgen import real_sft
    from memgen.plan_v2 import SEEDS
    rows = [real_sft.summarize(d) for d in sorted(root.glob("rsft_*")) if (d / "DONE").exists()]
    rows = [r for r in rows if r["seed"] in SEEDS]  # o piloto (seed 0) grava no mesmo diretório e fica de fora
    if rows:
        df = pd.DataFrame(rows)
        for (lr, frac), g in df.groupby(["lr", "frac"]):
            r = g["r"].dropna()
            if len(r) >= 2:
                m, lo, hi = t_ci(r)
                R.append({"teste": f"{rotulo} SFT real ({g['model'].iloc[0]}), {frac:.0%} Unknown, lr {lr:g}: r",
                          "n": len(r), "estimativa": m,
                          "ic90": (lo, hi), "decisao": tost_verdict(lo, hi),
                          "extra": f"{len(g) - len(r)} censurados; queda nas Known do teste "
                                   f"{g['drop_test_K'].mean():.3f}"})
    from memgen import pythia_memo
    for d in sorted(root.glob("pythia_*")):
        if not (d / "DONE").exists():
            continue
        for covs in ((), ("zlib_ratio", "n_unique")):
            f = pythia_memo.fit_alpha(d, covariates=covs, level=0.90)
            R.append({"teste": f"F Pythia {d.name.removeprefix('pythia_')}: α" + (" (com previsibilidade)" if covs else ""),
                      "n": f["n"], "estimativa": f["alpha"], "ic90": (f["ci_low"], f["ci_high"]),
                      "decisao": "exploratório", "extra": f"{f['n_eventos']} eventos; erro-padrão sanduíche"})
    return R


# ----------------------------------------------------------------------------- figuras
def figures(df: pd.DataFrame, out: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    files = []
    a = df[df.etapa == "A"]
    if len(a):
        fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
        base = np.log10(a[a.tipo == "none"].set_index("seed").t_val.astype(float))
        for ax, kind in zip(axs, ("tokens", "shuffled", "bios")):
            k = a[a.tipo == kind]
            for d, g in k.groupby("doses"):
                pts = []
                for rho, h in g.groupby("rho"):
                    x = (np.log10(h.set_index("seed").t_val.astype(float)) - base).dropna()
                    if len(x) >= 2:
                        m, lo, hi = t_ci(x)
                        pts.append((rho, m, lo, hi))
                if pts:
                    r, m, lo, hi = map(np.array, zip(*pts))
                    ax.errorbar(r * 100, m, yerr=[m - lo, hi - m], marker="o", capsize=3, label=f"d = {d}")
            ax.axhspan(-EPS, EPS, color="k", alpha=0.08); ax.axhline(0, c="k", lw=0.8)
            ax.set_xscale("log"); ax.set(title=f"ruído: {kind}", xlabel="ρ (% dos tokens)")
            ax.legend(fontsize=8)
        axs[0].set_ylabel("Δ log10 t_val (vs. sem ruído)")
        fig.tight_layout(); files.append(out / "A_tval_rho.png"); fig.savefig(files[-1], dpi=150); plt.close(fig)
    c = df[df.etapa == "C"]
    if len(c):
        rows = law_rows(c)
        fig, axs = plt.subplots(1, len(c.N.unique()), figsize=(4.2 * len(c.N.unique()), 3.6), squeeze=False)
        for ax, (N, g) in zip(axs[0], rows.groupby("N")):
            for size, h in g.groupby("size"):
                med = h[h.evento == 1].groupby("d")["T"].median()
                ax.plot(med.index, med.values, marker="o", label=size)
                tv = h.t_val.dropna().astype(float)
                if len(tv):
                    ax.axhline(np.median(tv), ls=":", lw=0.8, c=ax.lines[-1].get_color())
            ax.set_xscale("log", base=2); ax.set_yscale("log")
            ax.set(title=f"{int(N // 1e6)}M tokens", xlabel="cópias por época (d)", ylabel="t_mem mediano (épocas)")
            ax.legend(fontsize=8)
        fig.tight_layout(); files.append(out / "C_lei_de_dose.png"); fig.savefig(files[-1], dpi=150); plt.close(fig)
    return files


# ----------------------------------------------------------------------------- relatório
def report() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    df = collect()
    if len(df):
        df.to_csv(OUT / "runs_v2.csv", index=False)
    tempos = []
    for et in ("A",):
        for d in run_dirs(et):
            if (d / "per_example.npz").exists():
                tempos.append(example_times(d))
    tempos = pd.concat(tempos, ignore_index=True) if tempos else pd.DataFrame()
    R = {"A": exp_A(df) if len(df) else [], "A4": exp_A_cox(tempos[tempos.rho > 0]) if len(tempos) else [],
         "B": exp_B(df) if len(df) else [],
         "B, secundárias registradas (ΔPPL mínima e esquecimento das sondas)": exp_B_secondary(df) if len(df) else [], "C": exp_C(df) if len(df) else [], "D": exp_D(df) if len(df) else [],
         "E": exp_E(), "E, remoção (adicional, fora do pré-registro)": exp_E_removal(),
         "P, LR acima da grade (exploratório)": lr_extension(), "C com o LR do PX (exploratório)": c_lr_check(),
         "F": exp_F(), "F, remoção das Unknown (adicional, fora do pré-registro)": exp_F_removal(),
         "B, medida de conhecimento (exploratório, pós-hoc)": exp_B_knowledge(df) if len(df) else [],
         "W, texto da web (exploratório)": exp_W(),
         "B-X, remoção no pré-treino com 85M e outros ruídos (exploratório)": exp_BX(),
         "F2, segundo modelo no SFT real (exploratório)": exp_F("F2", "F2") + exp_F_removal("F2_B", "F2", "F2-B"),
         "FI, modelo de chat no SFT real (exploratório)": exp_F("FI", "FI") + exp_F_removal("FI_B", "FI", "FI-B"),
         "FL, modelo maior no SFT real (exploratório)": exp_F("FL", "FL") + exp_F_removal("FL_B", "FL", "FL-B"),
         "FQ, PopQA no SFT real (exploratório)": exp_F("FQ", "FQ") + exp_F_removal("FQ_B", "FQ", "FQ-B"),
         "F-B, controle da dose de Known (exploratório)": exp_F_removal("F_BD", "F", "F-B só remoção") +
                                                          exp_F_fill_vs_drop()}
    md = ["# Resultados da v2 (plano main track)\n", f"Gerado em {time.strftime('%Y-%m-%d %H:%M')}. "
          f"Runs lidos: {len(df)}. Pré-registro: docs/preregistro_v2.md.\n"]
    for k, rows in R.items():
        if rows:
            md += [f"\n## Exp. {k}\n", to_md(rows)]
    (OUT / "resultados_v2.md").write_text("\n".join(md))
    figs = figures(df, OUT / "figs") if len(df) else []
    print("\n".join(md))
    return {"df": df, "tests": R, "figs": figs}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["report", "fit-dose-law"])
    a = ap.parse_args(argv)
    {"report": report, "fit-dose-law": fit_dose_law}[a.cmd]()


if __name__ == "__main__":
    main()
