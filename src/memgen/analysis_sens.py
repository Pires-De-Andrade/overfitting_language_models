"""Sensibilidades pré-registradas da v2 (docs/preregistro_v2.md, seção 5: "todas relatadas").

Cada sensibilidade troca uma definição da análise primária e refaz o teste registrado com as funções do
analysis_v2, que não são reescritas aqui. A troca é feita na tabela de runs (`variante`) e os testes rodam
nela sem mudança:

  limiar 30% e 70%           t_mem do nível com mais de 30% ou 70% das sondas memorizadas
  mediana por exemplo        t_mem do nível = mediana dos tempos de memorização estável das sondas
                             (analysis_v2.stable_times): a primeira avaliação com mais da metade delas
                             memorizada de vez; censurado se não chega lá
  primeiro acerto            a mesma mediana com o primeiro acerto de cada sonda; no Cox do A4 e no Weibull
                             por exemplo do C, o tempo de cada exemplo passa a ser o primeiro acerto
  t_val mínimo global        times.t_val_min no lugar do UP₂ (no E, o mínimo global da perda de validação)
  tempo em passos            t_val, t_mem e o fim do orçamento no passo do otimizador da mesma avaliação
  censurados com t = T       o evento que faltou conta como a última avaliação (no AFT e no Cox, vira evento)
  ε = log10 1,25 e log10 2   o mesmo IC, outro limite de equivalência no TOST
  IC bootstrap               percentil: média (A3, B1, E1, E-B) com analysis.bootstrap_ci; A1 e C1
                             reamostram os runs dentro de cada condição e reajustam o modelo registrado

No D1, cada sensibilidade refaz também a previsão no C com a mesma definição (analysis_v2.bootstrap_dstar,
500 réplicas, semente 0); a previsão congelada em prereg/D_previsoes.json vale só para a primária. As escolhas
que não saem direto do texto registrado estão em docs/desvios_v2.md (26/12/2026, "Definição de análise").

Uso:
  python -m memgen.analysis_sens report      → results/v2/sensibilidade_v2.md
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from memgen import analysis_v2 as A
from memgen import times
from memgen.analysis import EPS, EPS_GRID, bootstrap_ci, t_ci, to_md, tost_verdict

VARIANTES = ("limiar 30%", "limiar 70%", "mediana por exemplo", "primeiro acerto (mediana)",
             "t_val mínimo global", "tempo em passos", "censurados com t = T")
EPS_ALT = {f"ε = log10 {k[:-1]}": v for k, v in EPS_GRID.items() if v != EPS}
APLICA = {  # sensibilidades da tabela de runs que entram em cada teste (as outras não mudam nada nele)
    "A1": ("t_val mínimo global", "tempo em passos", "censurados com t = T"),
    "A3": VARIANTES,
    "C1": ("limiar 30%", "limiar 70%", "mediana por exemplo", "primeiro acerto (mediana)", "tempo em passos",
           "censurados com t = T"),
    "D1": VARIANTES,
}
SEM = "sem veredito"
BOOT = "IC bootstrap"
LEIS = (("α (dose)", "np.log(d)", -1), ("β (dados)", "np.log(N)", 1), ("γ (tamanho)", "np.log(P)", -1))
OUT_MD = A.OUT / "sensibilidade_v2.md"


# ----------------------------------------------------------------------------- tempos por exemplo e passos
def level_times(em: np.ndarray, epocas: np.ndarray) -> tuple[float | None, float | None]:
    """em [n_aval, n_ex] de um nível → mediana dos tempos por exemplo: (memorização estável, primeiro acerto).

    Com tempos discretos e censura, a mediana é a primeira avaliação em que mais da metade das sondas já
    chegou ao evento (o mesmo "mais de 50%" do limiar primário); None se isso não acontece no orçamento."""
    T, ev, first = A.stable_times(em, epocas)
    e = np.asarray(epocas, float)[:, None]
    estavel = ((ev == 1) & (T <= e)).mean(1)
    acerto = (np.nan_to_num(first, nan=np.inf) <= e).mean(1)  # quem nunca acertou não conta
    return times.t_first_above(epocas, estavel, 0.5), times.t_first_above(epocas, acerto, 0.5)


def run_extras(run_dir: Path) -> dict:
    """Do per_example.npz de um run: as medianas por exemplo de cada nível e o passo de cada avaliação."""
    pe = np.load(run_dir / "per_example.npz")
    ep = pe["epocas"]
    out = {"etapa": run_dir.parent.name, "run": run_dir.name,
           "passos": {round(float(e), 4): float(p) for e, p in zip(ep, pe["passos"])}}
    for k in pe.files:
        if k.startswith("em:ruido:") and not k.endswith("fantasma"):
            lvl = k.split(":")[-1]
            out[f"t_mem_{lvl}_med"], out[f"t_mem_{lvl}_prim"] = level_times(pe[k], ep)
    return out


def primeiro_acerto(t: pd.DataFrame) -> pd.DataFrame:
    """Tempos por exemplo (analysis_v2.example_times) com o primeiro acerto no lugar da memorização estável; quem
    nunca acertou fica censurado no fim do orçamento."""
    return t.assign(T=t.primeiro.fillna(t["T"]), evento=t.primeiro.notna().astype(int))


def to_steps(t, passos) -> float:
    """Tempo em épocas (o rótulo de uma avaliação) → passo do otimizador dessa avaliação.
    NaN se o tempo é censurado ou se o run não tem o mapa; erro se a época não é uma avaliação."""
    if not isinstance(passos, dict) or t is None or pd.isna(t):
        return float("nan")
    return passos[round(float(t), 4)]


def load_runs(etapas=("A", "B", "C", "D")) -> pd.DataFrame:
    """A tabela de runs do analysis_v2 com as colunas das sensibilidades (medianas por exemplo e passos)."""
    df = A.collect(etapas)
    ex = [run_extras(d) for et in etapas for d in A.run_dirs(et) if (d / "per_example.npz").exists()]
    return df.merge(pd.DataFrame(ex), on=["etapa", "run"], how="left") if ex else df.assign(passos=None)


def variante(df: pd.DataFrame, nome: str) -> pd.DataFrame:
    """A tabela de runs com uma definição trocada (ver o topo do módulo); as funções do analysis_v2 rodam nela
    sem mudança. Só mexe nas colunas que os testes leem: t_val, t_mem_<nível>_0.5 e last_epoch."""
    v = df.copy()
    niveis = [c[len("t_mem_"):-len("_0.5")] for c in v.columns if c.startswith("t_mem_") and c.endswith("_0.5")]
    doses = [lv for lv in niveis if lv != "fantasma"]
    suf = {"limiar 30%": "0.3", "limiar 70%": "0.7", "mediana por exemplo": "med", "primeiro acerto (mediana)": "prim"}
    if nome in suf:
        for lv in doses:
            v[f"t_mem_{lv}_0.5"] = v[f"t_mem_{lv}_{suf[nome]}"] if f"t_mem_{lv}_{suf[nome]}" in v else np.nan
    elif nome == "t_val mínimo global":
        v["t_val"] = v["t_val_min"]
    elif nome == "tempo em passos":
        for c in ["t_val", "t_val_min", "last_epoch"] + [f"t_mem_{lv}_0.5" for lv in niveis]:
            v[c] = [to_steps(t, p) for t, p in zip(v[c], v.passos)]
    elif nome == "censurados com t = T":
        v["t_val"] = pd.to_numeric(v.t_val).fillna(v.last_epoch)
        for lv in doses:
            c = pd.to_numeric(v[f"t_mem_{lv}_0.5"])
            v[f"t_mem_{lv}_0.5"] = c.where(c.notna() | v[f"max_{lv}"].isna(), v.last_epoch)  # só níveis do run
    else:
        raise ValueError(f"sensibilidade desconhecida: {nome}")
    return v


# ----------------------------------------------------------------------------- linhas e conferências
def _row(teste: str, variante: str, n=None, est=None, ic=None, decisao: str = SEM, extra: str = "", **kw) -> dict:
    return {"teste": teste, "variante": variante, "n": n, "estimativa": est, "ic90": ic, "decisao": decisao,
            "extra": extra, **kw}


def _tost_row(teste: str, variante: str, r: dict | None, eps: float = EPS, extra: str | None = None) -> dict:
    """Linha de um teste decidido por TOST a partir de uma linha do analysis_v2 (None: sem veredito)."""
    if r is None:
        return _row(teste, variante, extra=extra or "")
    lo, hi = r["ic90"]
    return _row(teste, variante, r["n"], r["estimativa"], r["ic90"], tost_verdict(lo, hi, eps),
                r.get("extra", "") if extra is None else extra)


def _mean_rows(teste: str, x: pd.Series, prim: dict | None, conf: list[str]) -> list[dict]:
    """ε alternativos e IC bootstrap de um teste que é uma média (r ou diferença pareada por seed).
    Confere antes que a média e o IC t de `x` reproduzem a linha primária do analysis_v2."""
    if prim is None or len(x) < 2:
        return []
    m, lo, hi = t_ci(x)
    if not np.allclose([m, lo, hi], [prim["estimativa"], *prim["ic90"]], atol=1e-9):
        conf.append(f"ATENÇÃO: {teste}: os valores por run não reproduzem a primária ({m:.4f} [{lo:.4f}; {hi:.4f}])")
    R = [_tost_row(teste, nome, prim, e, "mesmo IC da primária") for nome, e in EPS_ALT.items()]
    m, lo, hi = bootstrap_ci(x)
    R.append(_row(teste, BOOT, len(x), m, (lo, hi), tost_verdict(lo, hi), "percentil, 10.000 réplicas"))
    return R


def _diff(a: pd.Series, b: pd.Series) -> pd.Series:
    """a − b pareado pelo índice (seed), como em analysis_v2.paired."""
    common = a.index.intersection(b.index)
    return (a.loc[common] - b.loc[common]).dropna()


def _sinal(lo: float, hi: float, ref: float = 0.0) -> str:
    return f"> {ref:g}" if lo > ref else f"< {ref:g}" if hi < ref else f"inclui {ref:g}"


# ----------------------------------------------------------------------------- A1 e A3
def r_A3(df: pd.DataFrame) -> dict[str, tuple[pd.Series, int, int]]:
    """r de cada run nas células do A3 (ρ ≥ 10%), como em analysis_v2.exp_A: nome → (r sem censurados, runs, runs
    com t_mem na última avaliação). O último número avisa quando a memorização estável só acontece no fim, onde
    "estável" quer dizer só "memorizado na última avaliação"."""
    a = df[(df.etapa == "A") & (df.rho >= 0.10)]
    out = {}
    for (kind, rho, d), g in a.groupby(["tipo", "rho", "doses"]):
        tm = pd.to_numeric(g[f"t_mem_d{d}_0.5"])
        r = np.log10(tm / pd.to_numeric(g.t_val)).dropna()
        out[f"A3 r em ρ = {rho:.0%}: {kind}, d = {d}"] = (r, len(g), int((tm == g.last_epoch).sum()))
    return out


def boot_A1(df: pd.DataFrame, B: int = 1000, seed: int = 0) -> dict[str, tuple[float, float, int]]:
    """IC 90% percentil de Δ30 do A1: runs reamostrados dentro de cada célula (tipo, ρ, d), inclusive a dos sem
    ruído, e o modelo misto registrado (analysis_v2.mixed_slope) reajustado em cada réplica."""
    a = df[df.etapa == "A"].assign(ltv=lambda x: np.log10(pd.to_numeric(x.t_val)))
    rng = np.random.default_rng(seed)
    out = {}
    for kind in ("tokens", "shuffled", "bios"):
        if (a.tipo == kind).sum() < 3:
            continue
        cells = [g for _, g in a[a.tipo.isin(["none", kind])].groupby(["tipo", "rho", "doses"], dropna=False)]
        x = [0.3 * A.mixed_slope(pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in cells]), "ltv", "rho")["b"]
             for _ in range(B)]
        lo, hi = np.quantile(x, [0.05, 0.95])
        out[f"A1 Δlog10 t_val em ρ = 30% ({kind})"] = (float(lo), float(hi), len(x))
    return out


def sens_A(df: pd.DataFrame, conf: list[str], B: int = 1000) -> dict[str, list[dict]]:
    """A1 (Δlog10 t_val em ρ = 30%, TOST) e A3 (r médio por célula com ρ ≥ 10%, TOST) em cada sensibilidade."""
    tab = {"primária": ({r["teste"]: r for r in A.exp_A(df)}, r_A3(df))}
    for nome in VARIANTES:
        v = variante(df, nome)
        tab[nome] = ({r["teste"]: r for r in A.exp_A(v)}, r_A3(v))
    prim, r3 = tab["primária"]
    a1 = [t for t in prim if t.startswith("A1 Δ")]
    boot = boot_A1(df, B)
    out = {"A1": [], "A3": []}
    for bloco, nomes in (("A1", a1), ("A3", list(r3))):
        for t in nomes:
            for nome, (rows, rr) in tab.items():
                if nome != "primária" and nome not in APLICA[bloco]:
                    continue
                extra = None
                if t not in rows and t in rr:  # o exp_A só relata células do A3 com 2 ou mais runs sem censura
                    x, n, _ = rr[t]
                    extra = f"{n - len(x)} de {n} runs censurados"
                row = _tost_row(t, nome, rows.get(t), extra=extra)
                if t in rr and rr[t][2]:
                    row["extra"] += f"; t_mem na última avaliação em {rr[t][2]} runs"
                out[bloco].append(row)
            if bloco == "A3":
                out[bloco] += _mean_rows(t, r3[t][0], prim.get(t), conf)
            else:
                out[bloco] += [_tost_row(t, nome, prim[t], e, "mesmo IC da primária") for nome, e in EPS_ALT.items()]
                lo, hi, b = boot[t]
                out[bloco].append(_row(t, BOOT, prim[t]["n"], prim[t]["estimativa"], (lo, hi), tost_verdict(lo, hi),
                                       f"percentil, {b} réplicas; runs reamostrados dentro de cada célula (tipo, ρ, d)"))
    return out


# ----------------------------------------------------------------------------- A4
def tempos_A(df: pd.DataFrame) -> pd.DataFrame:
    """Tempos por exemplo dos runs do A com ruído (analysis_v2.example_times), mais o tempo estável em passos."""
    out = []
    for _, s in df[(df.etapa == "A") & (df.rho > 0)].iterrows():
        d = A.RESULTS / "runs" / "v2" / "A" / s.run
        if (d / "per_example.npz").exists():
            t = A.example_times(d, s.to_dict())
            t["T_passo"] = [to_steps(x, s.passos) for x in t["T"]]
            out.append(t)
    return pd.concat(out, ignore_index=True)


def sens_A4(tempos: pd.DataFrame) -> list[dict]:
    """A4 (Cox por exemplo, descritivo; previsão: HR por 2× doses > 1) com o primeiro acerto, o tempo em passos e
    os censurados como evento em T. A conclusão é o lado do IC 95% robusto em relação a 1."""
    tabs = {"primária": tempos,
            "primeiro acerto": primeiro_acerto(tempos),
            "tempo em passos": tempos.assign(T=tempos.T_passo),
            "censurados com t = T": tempos.assign(evento=1)}
    rows = []
    for nome, t in tabs.items():
        for r in A.exp_A_cox(t):
            rows.append(_row(r["teste"], nome, r["n"], r["estimativa"], r["ic90"], _sinal(*r["ic90"], 1.0), r["extra"]))
    ordem = list(dict.fromkeys(r["teste"] for r in rows))
    return sorted(rows, key=lambda r: ordem.index(r["teste"]))


# ----------------------------------------------------------------------------- B1
def diffs_B1(df: pd.DataFrame) -> dict[str, pd.Series]:
    """log10(G do ramo / G da origem) por seed nas condições primárias do B1 (remoção na época 4), como no exp_B."""
    a, b = df[df.etapa == "A"], df[df.etapa == "B"]
    out = {}
    for (rho, d, eb), g in b.groupby(["rho", "doses", "off_from"]):
        if math.isclose(eb, A.B_PRIMARY_EB):
            src = a[(a.tipo == "tokens") & (a.rho == rho) & (a.doses == d)].set_index("seed")
            br = g.set_index("seed")
            out[f"B1 log10(G sem ruído / G com ruído): ρ = {rho:.0%}, d = {d}, remoção na época {eb:g}"] = \
                _diff(np.log10(br.G.clip(lower=1e-6)), np.log10(src.G.clip(lower=1e-6)))
    return out


def sens_B1(df: pd.DataFrame, conf: list[str]) -> list[dict]:
    """B1 (log10 da razão das lacunas G, pareado por seed, TOST): só ε e bootstrap mudam algo, porque G não usa
    t_val, t_mem nem tempo."""
    prim = {r["teste"]: r for r in A.exp_B(df)}
    R = []
    for t, x in diffs_B1(df).items():
        R.append(_tost_row(t, "primária", prim.get(t)))
        R += _mean_rows(t, x, prim.get(t), conf)
    return R


# ----------------------------------------------------------------------------- C1
def boot_C1(df: pd.DataFrame, B: int = 500, seed: int = 0) -> dict[str, tuple[float, float, int]]:
    """IC 95% percentil de α, β e γ: runs reamostrados dentro de cada condição (N, P) do C, como em
    analysis_v2.bootstrap_dstar, e a lei de dose reajustada (analysis_v2.fit_law)."""
    c = df[df.etapa == "C"]
    rng = np.random.default_rng(seed)
    groups = [g for _, g in c.groupby(["N", "P"])]
    x = []
    for _ in range(B):
        s = pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in groups], ignore_index=True)
        try:
            law = A.fit_law(A.law_rows(s))
        except Exception:
            continue
        x.append((law["alpha"], law["beta"], law["gamma"]))
    lo, hi = np.quantile(np.array(x), [0.025, 0.975], axis=0)
    return {f"C lei de dose: {nome}": (float(lo[i]), float(hi[i]), len(x)) for i, (nome, _, _) in enumerate(LEIS)}


def weibull_C(df: pd.DataFrame, primeiro: bool = False) -> dict[str, tuple[float, float, float, int]]:
    """Robustez registrada do C: a mesma lei por exemplo (Weibull AFT), com o tempo de memorização estável de cada
    sonda (ou o primeiro acerto). O IC 95% é o do modelo e trata as sondas como independentes, então é estreito."""
    from lifelines import WeibullAFTFitter
    c = df[df.etapa == "C"]
    t = pd.concat([A.example_times(A.RESULTS / "runs" / "v2" / "C" / s.run, s.to_dict()) for _, s in c.iterrows()],
                  ignore_index=True)
    if primeiro:
        t = primeiro_acerto(t)
    m = WeibullAFTFitter().fit(t.rename(columns={"dose": "d"})[["T", "evento", "d", "N", "P"]], "T", "evento",
                               formula=A.LAW)
    p, ci = m.params_.loc["lambda_"], m.confidence_intervals_.loc["lambda_"]
    out = {}
    for nome, cov, sign in LEIS:
        lo, hi = sorted(sign * ci.loc[cov].to_numpy())
        out[f"C lei de dose: {nome}"] = (sign * float(p[cov]), float(lo), float(hi), len(t))
    return out


def lei_C1(df: pd.DataFrame) -> dict[str, dict]:
    """α, β e γ com IC 95%, como na primeira parte de analysis_v2.exp_C (law_rows e fit_law). A segunda parte do
    exp_C, o d* observado por condição, é descritiva (C2) e fica de fora: em algumas sensibilidades o AFT de uma
    condição quase toda censurada não converge, e isso não mexe no C1."""
    rows = A.law_rows(df[df.etapa == "C"])
    m = A.fit_law(rows)["model"]
    ci = m.confidence_intervals_
    out = {}
    for nome, cov, sign in LEIS:
        lo, hi = sorted(sign * ci.loc[("mu_", cov)].to_numpy())
        out[f"C lei de dose: {nome}"] = {"n": len(rows), "estimativa": sign * float(m.params_.loc[("mu_", cov)]),
                                         "ic90": (float(lo), float(hi)), "decisao": _sinal(lo, hi)}
    return out


def sens_C1(df: pd.DataFrame, conf: list[str], B: int = 500) -> list[dict]:
    """C1 (α, β e γ da lei de dose, AFT log-normal por run e nível; conclusão = lado do IC 95% em relação a 0)."""
    nomes = [f"C lei de dose: {nome}" for nome, _, _ in LEIS]
    tab = {}
    for nome in ("primária",) + APLICA["C1"]:
        try:
            tab[nome] = lei_C1(df if nome == "primária" else variante(df, nome))
        except Exception as e:  # registrado no relatório, nunca trocado por outro número
            tab[nome] = {t: None for t in nomes} | {"erro": f"AFT não ajustou ({type(e).__name__})"}
    prim_v2 = {r["teste"]: r for r in A.exp_C(df)}
    if not all(np.allclose([tab["primária"][t]["estimativa"], *tab["primária"][t]["ic90"]],
                           [prim_v2[t]["estimativa"], *prim_v2[t]["ic90"]]) for t in nomes):
        conf.append("ATENÇÃO: C1: lei_C1 não reproduz o analysis_v2.exp_C na primária")
    boot = boot_C1(df, B)
    wb = {"por exemplo (Weibull AFT)": weibull_C(df), "por exemplo, primeiro acerto (Weibull AFT)": weibull_C(df, True)}
    R = []
    for t in nomes:
        for nome, rows in tab.items():
            r = rows[t]
            R.append(_row(t, nome, extra=rows["erro"]) if r is None else
                     _row(t, nome, r["n"], r["estimativa"], r["ic90"], r["decisao"], "IC 95%"))
        lo, hi, b = boot[t]
        R.append(_row(t, BOOT, tab["primária"][t]["n"], tab["primária"][t]["estimativa"], (lo, hi), _sinal(lo, hi),
                      f"IC 95% percentil, {b} réplicas; runs reamostrados dentro de cada condição (N, P)"))
        for nome, w in wb.items():
            est, lo, hi, n = w[t]
            R.append(_row(t, nome, n, est, (lo, hi), _sinal(lo, hi),
                          "robustez registrada do C; IC 95% do modelo, sondas tratadas como independentes"))
    return R


# ----------------------------------------------------------------------------- D1
def _d1_row(teste: str, nome: str, g: pd.DataFrame, pr: dict) -> dict:
    """Decisão registrada do D1: confirmada se o d* observado cai no intervalo de 90% previsto."""
    if "erro" in pr:
        return _row(teste, nome, len(g), extra=pr["erro"])
    try:
        o = A.observed_dstar(g)
    except Exception as e:  # registrado no relatório, nunca trocado por outro número
        return _row(teste, nome, len(g), None, tuple(pr["pi90"]), extra=f"AFT do d* observado não ajustou ({type(e).__name__})")
    ds = o.get("d_star")
    lo, hi = pr["pi90"]
    if ds is None:
        return _row(teste, nome, len(g), None, (lo, hi), "não testável", o.get("motivo", ""))
    x = abs(math.log2(ds / pr["d_star"]))
    dec = "confirmada" if lo <= ds <= hi else "não confirmada"
    rows = A.law_rows(g, etapas=tuple(g.etapa.unique()))
    extra = (f"previsto {pr['d_star']:.2f}; |log2(obs/prev)| = {x:.2f} (critério secundário {'ok' if x <= 1 else 'falha'}); "
             f"{int((rows.evento == 0).sum())} de {len(rows)} (run, nível) censurados")
    if "B_ok" in pr:
        extra += f"; {pr['B_ok']} réplicas válidas"
    return _row(teste, nome, len(g), ds, (lo, hi), dec, extra)


def sens_D1(df: pd.DataFrame, conf: list[str], B: int = 500) -> list[dict]:
    """D1 em cada sensibilidade: previsão refeita no C (bootstrap_dstar) e d* observado no D, os dois na mesma
    definição. A primária usa a previsão congelada; com B = 500, confere que o bootstrap a reproduz."""
    from memgen.plan_v2 import D_TEST
    targets = [(f"{s}_{N // 1_000_000}M", float(N), A.SIZE_PARAMS[s]) for s, N in D_TEST]
    congelada = json.loads((A.PREREG / "D_previsoes.json").read_text())["previsoes"]
    R = []
    for nome in ("primária",) + APLICA["D1"]:
        v = df if nome == "primária" else variante(df, nome)
        if nome == "primária":
            pred = congelada
            if B == 500:
                rep = A.bootstrap_dstar(df, targets, B=B)
                ok = all(np.allclose([rep[k]["d_star"], *rep[k]["pi90"]], [congelada[k]["d_star"], *congelada[k]["pi90"]],
                                     rtol=1e-9) for k in congelada)
                conf.append("D1: o bootstrap_dstar com as definições primárias " +
                            ("reproduz prereg/D_previsoes.json." if ok else
                             f"NÃO reproduz prereg/D_previsoes.json: {json.dumps(rep)}"))
        else:
            try:
                pred = A.bootstrap_dstar(v, targets, B=B)
            except Exception as e:  # o ajuste pontual no C não convergiu: sem previsão nesta sensibilidade
                pred = {name: {"erro": f"previsão no C não ajustou ({type(e).__name__})"} for name, _, _ in targets}
        for name, N, _ in targets:
            g = v[(v.etapa == "D") & (v["size"] == name.split("_")[0]) & (v.N == N)]
            if len(g):
                R.append(_d1_row(f"D previsão fora da amostra: {name}", nome, g, pred[name]))
    ordem = list(dict.fromkeys(r["teste"] for r in R))
    return sorted(R, key=lambda r: ordem.index(r["teste"]))


# ----------------------------------------------------------------------------- E1 e E-B
def load_E() -> pd.DataFrame:
    """Runs do E com ruído: o resumo do positive_control, as medianas por exemplo (sondas = exemplos com rótulo
    trocado) e os passos por época do run."""
    from memgen import positive_control as pc
    root = A.RESULTS / "runs" / "v2" / "E"
    rows = []
    for d in sorted(root.iterdir()) if root.exists() else []:
        if not (d / "DONE").exists():
            continue
        info = json.loads((d / "run.json").read_text())
        if not info["args"]["noise"] > 0:
            continue
        s = pc.summarize(d) | {"noise": info["args"]["noise"], "passos_epoca": info.get("steps_per_epoch")}
        pe = np.load(d / "per_example.npz")
        s["t_mem_med"], s["t_mem_prim"] = level_times(pe["em_noisy"], pe["epocas"])
        rows.append(s)
    return pd.DataFrame(rows)


def _ratios(tm, tv) -> pd.Series:
    """r = log10(t_mem / t_val) run a run (times.ratio), sem os censurados."""
    nn = lambda x: None if x is None or pd.isna(x) else float(x)
    return pd.Series([times.ratio(nn(m), nn(v)) for m, v in zip(tm, tv)], dtype=float).dropna()


def sens_E1(conf: list[str]) -> list[dict]:
    """E1 (r médio por nível de ruído no CIFAR-10, t_val = máximo da acurácia de validação, TOST)."""
    e = load_E()
    if not len(e):
        return []
    prim = {r["teste"]: r for r in A.exp_E()}
    R = []
    for noise, g in e.groupby("noise"):
        teste = f"E r com {noise:.0%} de rótulos ruidosos"
        p = prim.get(f"{teste}, t_val = máx. acurácia (primária)")
        tmT = pd.to_numeric(g.t_mem).fillna(g.last_epoch)
        tabs = {"primária": (g.t_mem, g.t_val_acc, ""),
                "limiar 30%": (g["t_mem_0.3"], g.t_val_acc, ""),
                "limiar 70%": (g["t_mem_0.7"], g.t_val_acc, ""),
                "mediana por exemplo": (g.t_mem_med, g.t_val_acc, ""),
                "primeiro acerto (mediana)": (g.t_mem_prim, g.t_val_acc, ""),
                "t_val = UP₂ na perda (sensibilidade registrada do E)": (g.t_mem, g.t_val_up2, ""),
                "t_val mínimo global (perda de validação)": (g.t_mem, g.t_val_min, ""),
                "tempo em passos": (pd.to_numeric(g.t_mem) * g.passos_epoca, g.t_val_acc * g.passos_epoca,
                                    f"{'/'.join(map(str, sorted(g.passos_epoca.unique())))} passos por época, fixos no run"),
                "censurados com t = T": (tmT, g.t_val_acc, "")}
        for nome, (tm, tv, extra) in tabs.items():
            r = _ratios(tm, tv)
            fim = int((pd.to_numeric(tm) == g.last_epoch * (g.passos_epoca if nome == "tempo em passos" else 1)).sum())
            cens = f"{len(g) - len(r)} censurados" + (f"; t_mem na última avaliação em {fim} runs" if fim else "")
            if len(r) >= 2:
                m, lo, hi = t_ci(r)
                R.append(_row(teste, nome, len(r), m, (lo, hi), tost_verdict(lo, hi), "; ".join(filter(None, [cens, extra]))))
            else:
                R.append(_row(teste, nome, len(r), extra=cens))
        R += _mean_rows(teste, _ratios(g.t_mem, g.t_val_acc), p, conf)
    return R


def _load_pc(root: Path) -> pd.DataFrame:
    """Runs do controle positivo com a curva de perda de validação, como em analysis_v2.exp_E_removal."""
    from memgen import positive_control as pc
    rows = []
    for d in sorted(root.iterdir()):
        if (d / "DONE").exists():
            s = pc.summarize(d)
            ev = pd.read_parquet(d / "eval.parquet")
            vl = ev[(ev.metrica == "perda") & (ev.grupo == "val")]
            s["vl"] = pd.Series(vl.valor.to_numpy(), index=vl.epoca.round(4).to_numpy())
            rows.append(s)
    return pd.DataFrame(rows)


def sens_EB(conf: list[str]) -> list[dict]:
    """E-B (adicional, fora do registro; remoção na época 4): log10 da razão da perda de validação mediana da remoção
    ao fim, pareada por seed, TOST. Vão junto, fora do resumo, as medidas anteriores às trocas (desvios_v2.md)."""
    root_b, root_e = A.RESULTS / "runs" / "v2" / "E_B", A.RESULTS / "runs" / "v2" / "E"
    if not (root_b.exists() and root_e.exists()):
        return []
    b, e = _load_pc(root_b), _load_pc(root_e)
    prim = {r["teste"]: r for r in A.exp_E_removal()}
    R = []
    for (noise, eb), g in b.groupby(["noise", "clean_from"]):
        if not math.isclose(eb, A.B_PRIMARY_EB):
            continue
        t = (f"E-B log10(perda mediana de validação sem ruído / com ruído, da remoção ao fim): "
             f"{noise:.0%} de rótulos ruidosos, remoção na época {eb:g}")
        src, br = e[np.isclose(e.noise, noise)].set_index("seed"), g.set_index("seed")
        post = lambda df, f: df.vl.map(lambda v: float(f(v[v.index >= eb])))
        R.append(_tost_row(t, "primária", prim.get(t)))
        R += _mean_rows(t, _diff(np.log10(post(br, np.median)), np.log10(post(src, np.median))), prim.get(t), conf)
        for nome, x in (("medida da 1ª versão: G do B1", _diff(np.log10(br.G.clip(lower=1e-6)), np.log10(src.G.clip(lower=1e-6)))),
                        ("medida da 2ª versão: perda média", _diff(np.log10(post(br, np.mean)), np.log10(post(src, np.mean))))):
            m, lo, hi = t_ci(x)
            R.append(_row(t, nome, len(x), m, (lo, hi), tost_verdict(lo, hi), "trocada depois do registro; fora do resumo",
                          fora=True))
    return R


# ----------------------------------------------------------------------------- resumo e relatório
def resumo(blocos: dict[str, list[dict]]) -> list[dict]:
    """Uma linha por teste: a conclusão primária muda em alguma sensibilidade? Linhas marcadas `fora` (medidas
    trocadas depois do registro) não entram."""
    R = []
    for bloco, rows in blocos.items():
        for teste in dict.fromkeys(r["teste"] for r in rows):
            g = [r for r in rows if r["teste"] == teste and not r.get("fora")]
            prim = next(r["decisao"] for r in g if r["variante"] == "primária")
            outras = [r for r in g if r["variante"] != "primária"]
            com = [f"{r['variante']} ({r['decisao']})" for r in outras if r["decisao"] != SEM and r["decisao"] != prim]
            sem = [r["variante"] for r in outras if r["decisao"] == SEM]
            muda = "primária sem veredito" if prim == SEM else ("sim" if com else "não")
            R.append({"bloco": bloco, "teste": teste, "primária": prim, "muda": muda, "quais": "; ".join(com),
                      "sem": "; ".join(sem)})
    return R


def _md(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows]) + "\n"


APLICACAO = [  # sensibilidade × teste (o que entra no relatório e por quê)
    ["limiar 30% e 70%", "não (sem t_mem)", "sim", "não (tempo por exemplo, sem limiar)", "não (sem t_mem)", "sim", "sim", "sim", "não (sem t_mem)"],
    ["mediana por exemplo", "não", "sim", "não (já é por exemplo)", "não", "sim, e Weibull por exemplo", "sim", "sim", "não"],
    ["primeiro acerto", "não", "sim (mediana)", "sim", "não", "sim (mediana e Weibull)", "sim (mediana)", "sim (mediana)", "não"],
    ["t_val mínimo global", "sim", "sim", "não (sem t_val)", "não (G não usa t_val)", "não (a lei não usa t_val)", "sim", "sim (mínimo da perda)", "não"],
    ["ε = log10 1,25 e log10 2", "sim", "sim", "não (sem TOST)", "sim", "não (sinal do IC)", "não (intervalo previsto)", "sim", "sim"],
    ["tempo em passos", "sim", "sim", "sim", "não (sem tempo)", "sim", "sim", "sim (r idêntico)", "não (sem tempo)"],
    ["IC bootstrap", "sim", "sim", "não calculado (ver abaixo)", "sim", "sim", "não (o intervalo já é bootstrap)", "sim", "sim"],
    ["censurados com t = T", "sim", "sim", "sim", "não (sem censura)", "sim", "sim", "sim", "não (sem censura)"],
]

TITULOS = {
    "A1": "A1: Δlog10 t_val em ρ = 30% (modelo misto, TOST; equivalente = t_val não se move, leitura ii; diferente = "
          "ρ move t_val, leitura i)",
    "A3": "A3: r médio por (tipo, ρ, d) com ρ ≥ 10% (TOST)",
    "A4": "A4: Cox por exemplo (descritivo; previsão: HR por 2× doses > 1; conclusão = lado do IC 95% robusto em "
          "relação a 1)",
    "B1": "B1: log10(G sem ruído / G com ruído), remoção na época 4, pareado por seed (TOST; equivalente = remover não "
          "muda a degradação)",
    "C1": "C1: lei de dose (AFT log-normal por run e nível; conclusão = lado do IC 95% em relação a 0; previsão > 0)",
    "D1": "D1: previsão fora da amostra de d* (confirmada se o d* observado cai no intervalo de 90% previsto)",
    "E1": "E1: r no controle positivo, t_val = máximo da acurácia de validação (TOST; esperado: equivalente)",
    "E-B": "E-B (adicional, fora do registro): remoção no controle positivo, época 4 (TOST; esperado: remover muda)",
}


def report(b_a1: int = 1000, b_c1: int = 500, b_d: int = 500) -> dict:
    t0 = time.time()
    conf: list[str] = []
    df = load_runs()
    sem_pe = df[df.etapa.isin(["A", "C", "D"]) & df.passos.isna()].run.tolist()
    conf.append("per_example.npz em todos os runs do A, C e D." if not sem_pe else
                f"ATENÇÃO: sem per_example.npz (mediana por exemplo, primeiro acerto e passos ficam censurados): {sem_pe}")
    blocos = sens_A(df, conf, b_a1)
    blocos["A4"] = sens_A4(tempos_A(df))
    blocos["B1"] = sens_B1(df, conf)
    blocos["C1"] = sens_C1(df, conf, b_c1)
    blocos["D1"] = sens_D1(df, conf, b_d)
    blocos["E1"] = sens_E1(conf)
    blocos["E-B"] = sens_EB(conf)
    blocos = {k: v for k, v in blocos.items() if v}
    if not any(c.startswith("ATENÇÃO") for c in conf):
        conf.append("A3, B1, E1 e E-B (valores run a run refeitos para o bootstrap) e C1 (lei refeita sem o C2): "
                    "reproduzem a estimativa e o IC da primária.")

    res = resumo(blocos)
    md = ["# Sensibilidades da v2 (pré-registro, seção 5)\n",
          f"Gerado em {time.strftime('%Y-%m-%d %H:%M')} por `python -m memgen.analysis_sens report`. Runs lidos: "
          f"{len(df)}. A primária é a de results/v2/resultados_v2.md. Réplicas de bootstrap: A1 {b_a1}, C1 {b_c1}, "
          f"previsão do D1 {b_d}; médias 10.000. As definições estão no topo de src/memgen/analysis_sens.py e, quando "
          f"não saem direto do texto registrado, em docs/desvios_v2.md (26/12/2026).\n",
          "\n## Resumo: a conclusão registrada muda em alguma sensibilidade?\n",
          _md(["teste", "conclusão primária", "muda?", "sensibilidades que mudam (veredito)", "sem veredito em"],
              [[r["teste"], r["primária"], r["muda"], r["quais"], r["sem"]] for r in res])]
    if "E-B" in blocos:
        md.append("No E-B, as medidas anteriores às trocas registradas em docs/desvios_v2.md (G do B1, depois a perda "
                  "média) aparecem na seção do E-B e ficam fora deste resumo.\n")
    md += ["\n## Conferências\n", "\n".join(f"- {c}" for c in conf) + "\n",
           "\n## O que entra em cada teste\n",
           _md(["sensibilidade", "A1", "A3", "A4", "B1", "C1", "D1", "E1", "E-B"], APLICACAO),
           "\nNão calculado: o IC bootstrap do A4. O A4 é descritivo, o IC dele já é robusto por run, e cada réplica "
           "reajusta o Cox em 25 a 70 mil linhas (~10 s por tipo de ruído), o que leva horas com centenas de réplicas. "
           "Todas as outras sensibilidades saem dos dados salvos: o per_example.npz guarda o acerto de cada sonda em "
           "cada avaliação (A, B, C, D e E) e o passo de cada avaliação (A a D); o E guarda os passos por época no "
           "run.json.\n"]
    for bloco, rows in blocos.items():
        md.append(f"\n## {TITULOS[bloco]}\n")
        for teste in dict.fromkeys(r["teste"] for r in rows):
            md += [f"\n### {teste}\n", to_md([{k: v for k, v in r.items() if k not in ("teste", "fora")}
                                              for r in rows if r["teste"] == teste])]
    md.append(f"\nTempo de execução: {(time.time() - t0) / 60:.1f} min.\n")
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(md))
    print("\n".join(md))
    return {"blocos": blocos, "resumo": res, "conferencias": conf}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["report"])
    ap.add_argument("--b-a1", type=int, default=1000, help="réplicas do bootstrap do A1 (modelo misto)")
    ap.add_argument("--b-c1", type=int, default=500, help="réplicas do bootstrap do C1 (lei de dose)")
    ap.add_argument("--b-d", type=int, default=500, help="réplicas da previsão do D1 (500 no registro)")
    a = ap.parse_args(argv)
    report(a.b_a1, a.b_c1, a.b_d)


if __name__ == "__main__":
    main()
