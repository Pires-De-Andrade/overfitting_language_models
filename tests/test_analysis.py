"""Análise: as contas estatísticas batem com valores conhecidos, e o fluxo inteiro (runs simulados
com resposta conhecida → tabelas e figuras) chega às decisões esperadas."""
import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from memgen import analysis as A
from memgen import grid

C = {"lr": 4e-4, "E": 2, "primary": "dup1", "sft_lr": 3e-5, "grok_epochs": 50_000}


# ----------------------------------------------------------------------------- contas
def test_intervalo_t_e_tost():
    x = [0.1, -0.05, 0.02, 0.08, -0.01, 0.03]
    m, lo, hi = A.t_ci(x)
    h = stats.t.ppf(0.95, 5) * np.std(x, ddof=1) / math.sqrt(6)
    assert math.isclose(lo, np.mean(x) - h) and math.isclose(hi, np.mean(x) + h)
    assert A.tost_verdict(-0.1, 0.1) == "equivalente"
    assert A.tost_verdict(0.2, 0.5) == "diferente" and A.tost_verdict(-0.9, -0.3) == "diferente"
    assert A.tost_verdict(-0.1, 0.3) == "inconclusivo"


def test_teste_de_sinal_bate_com_o_pre_registro():
    assert math.isclose(A.sign_p(10, 12), 79 / 4096)
    assert math.isclose(A.sign_p(8, 9), 10 / 512)
    assert math.isclose(A.sign_p(6, 6), 1 / 64)
    # os limiares do pré-registro são "o menor k com p ≤ 0,05"; a mesma regra vale com cortes
    assert (A.sign_need(12), A.sign_need(9), A.sign_need(6), A.sign_need(8)) == (10, 8, 6, 7)


def test_welch_e_inclinacao():
    a, b = [1.0, 1.2, 0.9, 1.1], [0.0, 0.2, -0.1, 0.1]
    d, lo, hi = A.welch_ci(a, b)
    assert math.isclose(d, 1.0) and lo < 1.0 < hi
    s, lo, hi = A.slope_ci([0.25, 0.5, 0.75] * 3, [0.1, 0.2, 0.3] * 3)
    assert math.isclose(s, 0.4, rel_tol=1e-6)


# ----------------------------------------------------------------------------- mundo simulado
def _sig(e, t0, w=0.15):
    return 1 / (1 + np.exp(-(np.log10(np.maximum(e, 1e-3)) - np.log10(t0)) / w))


def _write(d, rows, run_json=None, log=True):
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(d / "eval.parquet")
    (d / "DONE").write_text("x")
    if run_json:
        (d / "run.json").write_text(json.dumps(run_json))
    if log:
        (d / "train_log.jsonl").write_text("\n".join(json.dumps({"step": 82 * k, "epoch": k, "loss": 3.0}) for k in (1, 2)))


def _rows(rid, fase, eps_, curves):
    return [{"run_id": rid, "fase": fase, "epoca": float(e), "metrica": m, "grupo": g, "valor": float(v)}
            for (m, g), ys in curves.items() for e, v in zip(eps_, ys)]


def _simulate(rng):
    ep = np.r_[np.arange(0, 10, 0.25), np.arange(10, 61)]
    sft_ep = np.r_[np.arange(0, 10, 0.25), np.arange(10, 51)]
    for etapa, kind, a in grid.plan(C):
        d = grid.target(C, kind, a)
        if kind == "pretrain":
            tv = 8 * (1 + 0.5 * (a["subset"] > 5e6)) * rng.uniform(0.9, 1.1)
            tm = tv * 10 ** rng.normal(0.0, 0.03)  # resposta conhecida: r ≈ 0
            tm *= 1.3 if a["reg"] == "com" else 1.0
            val = 3 + 0.5 * (np.log(ep + 0.5) - np.log(tv)) ** 2
            cur = {("val_loss", "all"): val, ("val_ppl", "all"): np.exp(val),
                   ("canario_ajustado", "dup1"): _sig(ep, tm), ("canario_ajustado", "dup4"): _sig(ep, tm / 2),
                   ("canario_ajustado", "dup16"): _sig(ep, tm / 4), ("cloze_em", "K_heldout"): 0.95 * _sig(ep, tv / 2)}
            _write(d, _rows(d.name, "pretrain", ep, cur))
        elif kind == "sft":
            tv = 4 * rng.uniform(0.9, 1.1)
            tm = 25 * rng.uniform(0.9, 1.1)  # resposta conhecida: r ≈ log10(6) ≫ ε
            kval = 0.6 * _sig(sft_ep, tv / 2) - (0.1 + 0.3 * a["frac"]) * _sig(sft_ep, tm, 0.3)
            cur = {("qa_em", "K_val"): kval, ("qa_em", "K_train_sft"): _sig(sft_ep, tv),
                   ("qa_em", "U_train_sft"): _sig(sft_ep, tm) if a["frac"] > 0 else np.zeros_like(sft_ep)}
            _write(d, _rows(d.name, "sft", sft_ep, cur), log=False)
            if a["ckpt"] == "last" and a["frac"] > 0:
                tval = float(sft_ep[np.argmax(kval)])
                pd.DataFrame(_rows(d.name, "sft", [tval, 50.0], {("qa_em", "K_final"): [0.6, 0.4]})).to_parquet(d / "eval_kfinal.parquet")
        else:
            ge = np.unique(np.r_[np.logspace(0, np.log10(50_000), 200).astype(int), np.arange(0, 50_001, 100)])
            tm = 300 * rng.uniform(0.8, 1.2)
            tv = None if a["wd"] == 0 else 10_000 / a["wd"] ** 0.5 * rng.uniform(0.8, 1.2)  # grokking muito depois
            cur = {("acc", "train"): _sig(ge, tm, 0.05), ("acc", "val"): np.zeros(len(ge)) if tv is None else _sig(ge, tv, 0.02)}
            if a["noise"]:
                cur[("acc", "train_ruidoso")] = _sig(ge, tm * 3, 0.05)
            _write(d, _rows(d.name, "grok", ge, cur), run_json={**a, "epochs": 50_000}, log=False)


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    import os
    root = tmp_path_factory.mktemp("sim")
    old = os.getcwd(); os.chdir(root)
    try:
        _simulate(np.random.default_rng(0))
        yield A.main("results", choices=C), root
    finally:
        os.chdir(old)


def test_fluxo_completo_chega_as_decisoes_esperadas(result):
    res, root = result
    T = {r["teste"]: r for r in res["tests"]}
    assert len(res["runs"]) == 69
    assert T["H0 pré-treino"]["decisao"] == "equivalente" and T["H0 pré-treino"]["n"] == 12
    assert T["H0 SFT"]["decisao"] == "diferente" and T["H0 SFT"]["n"] == 9
    assert T["H0 pré − SFT"]["decisao"] == "diferente"
    assert T["H1 regularização (t_mem com > sem)"]["decisao"] == "regularização atrasa t_mem"
    assert T["H1 ordem (t_K < t_mem)"]["decisao"] == "biografias antes dos canários"
    assert T["H2a (K antes de U)"]["decisao"] == "U ajustado depois de K"
    assert T["H2b (queda em K_val × fração de U)"]["decisao"] == "queda cresce com U"
    assert T["H2c (K_final em t_val > no fim)"]["decisao"] == "parar em t_val preserva K"
    assert all(T[f"H3 r_grok, WD {w:g}"]["decisao"] == "r_grok ≪ −ε" for w in (0.1, 0.3, 1.0))
    assert T["H3 WD = 0 sem grokking"]["estimativa"] == "6/6"
    assert "E1 (t_val − último)" in T


def test_sensibilidade_e_arquivos(result):
    res, root = result
    s = res["sens"]
    assert {"principal", "limiar 30%", "t_val = mínimo global", "canário dup4", "IC bootstrap", "grokking com ruído"} <= set(s.variante)
    for f in ("runs.csv", "testes.md", "sensibilidade.md"):
        assert (root / "results" / f).stat().st_size > 0
    assert len(res["figs"]) == 5 and all(p.stat().st_size > 10_000 for p in res["figs"])
