"""Testes da análise da v2 com dados fabricados de resposta conhecida (só CPU)."""
import math

import numpy as np
import pandas as pd

from memgen import analysis_v2 as A


def test_tempo_estavel_e_censura():
    ep = np.array([0.25, 0.5, 1.0, 2.0])
    em = np.array([[0, 1, 0, 0],
                   [1, 1, 0, 1],
                   [0, 1, 1, 1],
                   [1, 1, 0, 1]]).astype(bool)
    T, ev, first = A.stable_times(em, ep)
    # linhas = avaliações, colunas = exemplos. ex. 0: acerta em 0,5, esquece, fica só a partir de 2,0;
    # ex. 1: desde 0,25; ex. 2: acerta em 1,0 e esquece (censurado); ex. 3: a partir de 0,5
    assert list(T) == [2.0, 0.25, 2.0, 0.5] and list(ev) == [1, 1, 0, 1]
    assert list(first) == [0.5, 0.25, 1.0, 0.5]


def test_holm():
    adj = A.holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_modelo_misto_recupera_inclinacao():
    rng = np.random.default_rng(0)
    rows = []
    for s in range(5):
        u = rng.normal(0, 0.05)
        for rho in (0, 0.01, 0.1, 0.3):
            rows.append({"seed": s, "rho": rho, "y": 0.9 + u + 0.5 * rho + rng.normal(0, 0.01)})
    m = A.mixed_slope(pd.DataFrame(rows), "y", "rho")
    assert m["lo"] < 0.5 < m["hi"] and m["p"] < 1e-3


def _fake_C(alpha=0.6, beta=0.4, gamma=0.3, tv0=9.0, seeds=range(2, 7), rng=None):
    """Runs fabricados com t_mem(d) = k · d^-α N^β P^-γ e t_val ∝ N^0,1 (ruído log-normal)."""
    rng = rng or np.random.default_rng(1)
    rows = []
    for size, P in (("6M", 6e6), ("25M", 25.2e6), ("85M", 85.1e6), ("300M", 302.3e6)):
        for N in (5e6, 20e6, 80e6):
            for s in seeds:
                tv = tv0 * (N / 5e6) ** 0.1 * math.exp(rng.normal(0, 0.05))
                r = {"run": f"{size}_{N}_{s}", "etapa": "C", "size": size, "P": P, "N": N, "seed": s,
                     "doses": "1-2-4-16", "t_val": tv, "last_epoch": 300.0}
                for d in (1, 2, 4, 16):
                    tm = 20 * d ** -alpha * (N / 5e6) ** beta * (P / 25.2e6) ** -gamma * math.exp(rng.normal(0, 0.1))
                    r[f"t_mem_d{d}_0.5"] = tm
                rows.append(r)
    return pd.DataFrame(rows)


def test_lei_de_dose_recupera_expoentes_e_dstar():
    df = _fake_C()
    law = A.fit_law(A.law_rows(df))
    assert abs(law["alpha"] - 0.6) < 0.05 and abs(law["beta"] - 0.4) < 0.05 and abs(law["gamma"] - 0.3) < 0.05
    tv = A.fit_tval(df)
    N, P = 40e6, 25.2e6
    # d* verdadeiro: 20 d^-0,6 (N/5M)^0,4 = 9 (N/5M)^0,1
    true = (20 * (N / 5e6) ** 0.4 / (9 * (N / 5e6) ** 0.1)) ** (1 / 0.6)
    assert abs(math.log2(A.predict_dstar(law["model"], tv, N, P) / true)) < 0.25
    boot = A.bootstrap_dstar(df, [("25M_40M", N, P)], B=30)
    lo, hi = boot["25M_40M"]["pi90"]
    assert lo < true < hi or abs(math.log2(boot["25M_40M"]["d_star"] / true)) < 0.25


def test_dstar_observado_numa_condicao():
    df = _fake_C()
    g = df[(df["size"] == "25M") & (df.N == 20e6)]
    o = A.observed_dstar(g)
    true = (20 * 4 ** 0.4 / (9 * 4 ** 0.1)) ** (1 / 0.6)
    assert abs(math.log2(o["d_star"] / true)) < 0.3
    assert o["d_star_interp"] is not None and abs(math.log2(o["d_star_interp"] / true)) < 0.5
