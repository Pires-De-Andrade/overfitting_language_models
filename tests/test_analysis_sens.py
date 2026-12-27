"""Testes das sensibilidades da v2 com dados fabricados de resposta conhecida (só CPU, rápidos)."""
import math

import numpy as np
import pandas as pd
import pytest

from memgen import analysis_sens as S
from memgen import analysis_v2 as A
from memgen import times
from memgen.analysis import EPS, t_ci

# linhas = avaliações (épocas 0 a 4), colunas = 5 sondas de um nível
EP = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
EM = np.array([[0, 0, 0, 0, 0],
               [1, 1, 0, 0, 0],
               [0, 1, 1, 0, 1],
               [1, 1, 0, 0, 1],
               [1, 1, 0, 0, 1]]).astype(bool)
# sonda 0: acerta em 1, esquece em 2, fica de vez a partir de 3; sonda 1: de vez desde 1; sonda 2: só acerta em 2
# (censurada); sonda 3: nunca; sonda 4: de vez desde 2


def test_mediana_por_exemplo_e_primeiro_acerto():
    med, prim = S.level_times(EM, EP)
    # estáveis: 1/5 em 1, 2/5 em 2, 3/5 em 3 → mediana 3; já acertaram: 2/5 em 1, 4/5 em 2 → mediana 2
    assert med == 3.0 and prim == 2.0
    # o limiar primário (fração no momento) dá 2: a mediana estável é outra definição, não um sinônimo
    assert times.t_first_above(EP, EM.mean(1), 0.5) == 2.0
    # menos da metade chega ao evento → censurado
    med, prim = S.level_times(EM[:, [0, 2, 3]], EP)
    assert med is None and prim == 2.0


def test_primeiro_acerto_por_exemplo():
    T, ev, first = A.stable_times(EM, EP)
    t = S.primeiro_acerto(pd.DataFrame({"T": T, "evento": ev, "primeiro": first}))
    assert list(t["T"]) == [1.0, 1.0, 2.0, 4.0, 2.0] and list(t.evento) == [1, 1, 1, 0, 1]


def test_passos():
    p = {0.0: 0.0, 0.25: 28.0, 9.0: 1017.0}
    assert S.to_steps(0.25, p) == 28.0 and S.to_steps(9, p) == 1017.0
    assert math.isnan(S.to_steps(None, p)) and math.isnan(S.to_steps(float("nan"), p)) and math.isnan(S.to_steps(9.0, None))
    with pytest.raises(KeyError):
        S.to_steps(8.5, p)  # tempo que não é uma avaliação: erro, nunca um valor aproximado


def _runs():
    passos = {0.0: 0.0, 2.0: 200.0, 2.5: 250.0, 3.0: 300.0, 4.0: 400.0, 9.0: 900.0, 10.0: 1000.0, 60.0: 6000.0}
    return pd.DataFrame([
        {"run": "r0", "etapa": "A", "doses": "16", "t_val": 9.0, "t_val_min": 10.0, "last_epoch": 60.0,
         "t_mem_d16_0.3": 2.0, "t_mem_d16_0.5": 3.0, "t_mem_d16_0.7": None, "t_mem_d16_med": 4.0,
         "t_mem_d16_prim": 2.5, "max_d16": 0.9, "t_mem_d1_0.5": None, "max_d1": None, "passos": passos},
        {"run": "r1", "etapa": "C", "doses": "1-16", "t_val": None, "t_val_min": 9.0, "last_epoch": 60.0,
         "t_mem_d16_0.3": 10.0, "t_mem_d16_0.5": None, "t_mem_d16_0.7": None, "t_mem_d16_med": None,
         "t_mem_d16_prim": 10.0, "max_d16": 0.4, "t_mem_d1_0.5": None, "max_d1": 0.1, "passos": passos}])


def test_variantes_da_tabela_de_runs():
    df = _runs()
    col = lambda nome, c: list(pd.to_numeric(S.variante(df, nome)[c]))
    assert col("limiar 30%", "t_mem_d16_0.5") == [2.0, 10.0]
    assert np.isnan(col("limiar 70%", "t_mem_d16_0.5")).all()
    assert col("mediana por exemplo", "t_mem_d16_0.5")[0] == 4.0
    assert np.isnan(col("mediana por exemplo", "t_mem_d16_0.5")[1])
    assert col("primeiro acerto (mediana)", "t_mem_d16_0.5") == [2.5, 10.0]
    assert col("t_val mínimo global", "t_val") == [10.0, 9.0]
    # censurados com t = T: só o evento que faltou, e só nos níveis que o run tem (r0 não tem d1)
    c = S.variante(df, "censurados com t = T")
    assert list(c.t_val) == [9.0, 60.0] and list(c["t_mem_d16_0.5"]) == [3.0, 60.0]
    assert np.isnan(c["t_mem_d1_0.5"].iloc[0]) and c["t_mem_d1_0.5"].iloc[1] == 60.0
    # passos: o mesmo evento, contado no passo da avaliação; o censurado continua censurado
    p = S.variante(df, "tempo em passos")
    assert p.t_val.iloc[0] == 900.0 and np.isnan(p.t_val.iloc[1])
    assert p["t_mem_d16_0.5"].iloc[0] == 300.0 and list(p.last_epoch) == [6000.0, 6000.0]
    assert df.t_val.iloc[0] == 9.0 and df["t_mem_d16_0.5"].iloc[0] == 3.0  # a tabela original não muda
    with pytest.raises(ValueError):
        S.variante(df, "outra")


def _cell(tm, tv=9.0, last=60.0):
    return pd.DataFrame([{"run": f"r{s}", "etapa": "A", "tipo": "tokens", "rho": 0.3, "doses": "1", "seed": s,
                          "t_val": tv, "last_epoch": last, "t_mem_d1_0.5": m, "max_d1": 0.4}
                         for s, m in zip(range(2, 7), tm)])


def test_censurados_com_T_no_r():
    df = _cell([20.0, None, None, None, None])
    r, n, fim = S.r_A3(df)["A3 r em ρ = 30%: tokens, d = 1"]
    assert len(r) == 1 and n == 5 and fim == 0  # primária: sem veredito
    r, n, fim = S.r_A3(S.variante(df, "censurados com t = T"))["A3 r em ρ = 30%: tokens, d = 1"]
    assert len(r) == 5 and np.allclose(sorted(r), [math.log10(20 / 9)] + [math.log10(60 / 9)] * 4)
    assert fim == 4  # os 4 censurados passam a valer T, a última avaliação


def test_eps_alternativos():
    r = {"n": 5, "estimativa": 0.13, "ic90": (0.12, 0.15)}
    assert set(S.EPS_ALT) == {"ε = log10 1,25", "ε = log10 2"}
    assert S._tost_row("t", "primária", r)["decisao"] == "equivalente"  # 0,15 < log10 1,5 = 0,176
    assert S._tost_row("t", "x", r, S.EPS_ALT["ε = log10 1,25"])["decisao"] == "diferente"  # 0,12 > 0,097
    assert S._tost_row("t", "x", r, S.EPS_ALT["ε = log10 2"])["decisao"] == "equivalente"
    assert S._tost_row("t", "x", None)["decisao"] == S.SEM


def test_media_bootstrap_e_conferencia():
    x = pd.Series([0.10, 0.12, 0.14, 0.11, 0.13])
    m, lo, hi = t_ci(x)
    conf = []
    R = S._mean_rows("t", x, {"n": 5, "estimativa": m, "ic90": (lo, hi)}, conf)
    assert conf == [] and [r["variante"] for r in R] == ["ε = log10 1,25", "ε = log10 2", S.BOOT]
    b = R[-1]
    assert x.min() <= b["ic90"][0] < b["ic90"][1] <= x.max() and b["decisao"] == "equivalente"
    S._mean_rows("t", x, {"n": 5, "estimativa": m + 0.01, "ic90": (lo, hi)}, conf)
    assert len(conf) == 1 and conf[0].startswith("ATENÇÃO")  # valores que não reproduzem a primária são avisados


def test_bootstrap_do_A1_reamostra_dentro_das_celulas():
    # dentro de cada célula (ρ, d) todos os runs são iguais: qualquer reamostragem dentro das células dá a mesma
    # inclinação, então o IC colapsa no valor verdadeiro (Δ30 = 0,3 × 0,5); reamostrar entre células não colapsaria
    rows = [{"run": f"c{s}", "etapa": "A", "tipo": "none", "rho": 0.0, "doses": "", "seed": s, "t_val": 9.0}
            for s in range(2, 7)]
    for rho in (0.01, 0.1, 0.3):
        for d in ("1", "16"):
            rows += [{"run": f"t{rho}{d}{s}", "etapa": "A", "tipo": "tokens", "rho": rho, "doses": d, "seed": s,
                      "t_val": 9.0 * 10 ** (0.5 * rho)} for s in range(2, 7)]
    out = S.boot_A1(pd.DataFrame(rows), B=15)
    lo, hi, b = out["A1 Δlog10 t_val em ρ = 30% (tokens)"]
    assert b == 15 and abs(lo - 0.15) < 1e-6 and abs(hi - 0.15) < 1e-6 and set(out) == {"A1 Δlog10 t_val em ρ = 30% (tokens)"}


def _fake_D(tv=9.0, alpha=0.6, censura=0, rng=None):
    rng = rng or np.random.default_rng(3)
    rows = []
    for i, s in enumerate(range(2, 7)):
        r = {"run": f"r{s}", "etapa": "D", "seed": s, "size": "25M", "N": 40e6, "P": 25.2e6, "doses": "1-2-4-16",
             "t_val": None if i < censura else tv * math.exp(rng.normal(0, 0.03)), "last_epoch": 30.0}
        for d in (1, 2, 4, 16):
            r[f"t_mem_d{d}_0.5"] = 20 * d ** -alpha * math.exp(rng.normal(0, 0.03))
        rows.append(r)
    return pd.DataFrame(rows)


def test_decisao_do_D1():
    g = _fake_D()
    true = (20 / 9) ** (1 / 0.6)  # 3,78
    r = S._d1_row("D", "x", g, {"d_star": 3.8, "pi90": [3.0, 5.0]})
    assert r["decisao"] == "confirmada" and abs(math.log2(r["estimativa"] / true)) < 0.1 and "ok" in r["extra"]
    assert S._d1_row("D", "x", g, {"d_star": 5.5, "pi90": [5.0, 6.0]})["decisao"] == "não confirmada"
    assert S._d1_row("D", "x", _fake_D(censura=3), {"d_star": 3.8, "pi90": [3.0, 5.0]})["decisao"] == "não testável"


def test_resumo():
    blocos = {"X": [S._row("u", "primária", decisao="equivalente"),
                    S._row("u", "limiar 30%", decisao="equivalente"),
                    S._row("u", "ε = log10 1,25", decisao="diferente"),
                    S._row("u", "limiar 70%"),
                    S._row("v", "primária", decisao="equivalente"),
                    S._row("v", "medida antiga", decisao="diferente", fora=True),
                    S._row("w", "primária"),
                    S._row("w", "censurados com t = T", decisao="diferente")]}
    u, v, w = S.resumo(blocos)
    assert (u["muda"], u["quais"], u["sem"]) == ("sim", "ε = log10 1,25 (diferente)", "limiar 70%")
    assert v["muda"] == "não"  # linhas fora do registro não entram
    assert w["muda"] == "primária sem veredito" and w["quais"] == "censurados com t = T (diferente)"


def test_razoes_ignoram_censurados():
    r = S._ratios([10.0, None, float("nan"), 3.0], [5.0, 5.0, 5.0, None])
    assert list(r) == [math.log10(2.0)]
    assert EPS == pytest.approx(math.log10(1.5))
