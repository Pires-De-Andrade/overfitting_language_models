"""Regras do piloto (pré-registro, seção 5) testadas com resultados inventados."""
from types import SimpleNamespace

from memgen import pilot as P
from memgen import pipeline as pl
from memgen.pretrain import run_id


def test_lr_maior_entre_os_que_ficam_a_2_por_cento_do_melhor():
    s = {2e-4: {"ppl_min": 5.00, "diverged": False}, 4e-4: {"ppl_min": 5.08, "diverged": False},
         8e-4: {"ppl_min": 5.20, "diverged": False}}
    assert P.rule_lr(s)[0] == 4e-4            # 5,08 ≤ 5,10; 5,20 não
    s[8e-4] = {"ppl_min": 4.90, "diverged": True}
    assert P.rule_lr(s)[0] == 4e-4            # divergiu: fora, mesmo com PPL menor
    assert P.rule_lr({2e-4: {"ppl_min": 1, "diverged": True}})[0] is None


def test_E_menor_que_passa_de_80():
    assert P.rule_E({1: 0.5, 2: 0.82, 4: 0.95})[0] == 2
    assert P.rule_E({1: 0.8, 2: 0.9, 4: 0.95})[0] == 1   # ≥ 80% (igual conta)
    assert P.rule_E({1: 0.1, 2: 0.2, 4: 0.79})[0] is None


def test_canario_primario_cai_para_o_proximo_nivel():
    assert P.rule_primary({"t_mem_dup1_0.5": 30.0, "t_mem_dup4_0.5": 5.0})[0] == "dup1"
    assert P.rule_primary({"t_mem_dup1_0.5": None, "t_mem_dup4_0.5": 12.0})[0] == "dup4"
    assert P.rule_primary({"t_mem_dup1_0.5": None, "t_mem_dup4_0.5": None, "t_mem_dup16_0.5": None})[0] is None


def test_canarios_inofensivos_comparados_com_a_variacao_entre_seeds():
    assert P.rule_harmless(5.00, 5.10, 4.95)[0]          # 0,05 ≤ 0,10
    assert not P.rule_harmless(5.00, 5.01, 4.90)[0]      # 0,10 > 0,01


def test_validacao_sobe_e_aquecimento():
    assert P.rule_val_rises(12.0, 30.0)[0]
    assert "1M e 5M" in P.rule_val_rises(12.0, None)[1]
    assert P.rule_warmup({"a": 10.0, "b": None}, 3.6)[0]
    assert not P.rule_warmup({"a": 3.0}, 3.6)[0]


def test_lr_do_sft_e_orcamento_do_grokking():
    assert P.rule_sft_lr(0.9)[0] == 3e-5 and P.rule_sft_lr(0.5)[0] == 1e-4  # "passar de 50%"
    assert P.rule_grok_budget([1e4, 2e4, 3e4])[0] == 50_000
    assert P.rule_grok_budget([1e4, None, 3e4])[0] == 100_000


def test_nomes_dos_runs_batem_com_os_scripts():
    a = SimpleNamespace(subset=5_000_000, reg="sem", E=2, lr=4e-4, seed=0, no_canaries=True, tag="p0")
    assert pl.pretrain_dir(5_000_000, "sem", 2, 4e-4, 0, canaries=False, tag="p0").name == run_id(a)


def test_grade_tem_os_runs_do_plano_e_nomes_consistentes():
    from collections import Counter
    from memgen import grid
    c = {"lr": 4e-4, "E": 2, "primary": "dup1", "sft_lr": 3e-5, "grok_epochs": 50_000}
    L = grid.plan(c)
    n = Counter(e for e, _, _ in L)
    assert n == {"H1": 12, "H2 origem": 6, "H2": 12, "H3": 12, "H3 ruído": 12, "E1": 3, "H3 50%": 12}
    # nenhuma seed do piloto (0, 1) entra na grade
    assert all(x["seed"] not in (0, 1) for _, _, x in L)
    # SFT despareado: cada fração de U com pré-treinos próprios (exceto a referência 0%)
    origins = {f: {x["seed"] for _, k, x in L if k == "sft" and x["frac"] == f and x["ckpt"] == "last"} for f in (0.25, 0.5, 0.75)}
    assert not (origins[0.25] & origins[0.5]) and not (origins[0.5] & origins[0.75])
    # o nome previsto pela fila é o mesmo que o treino vai criar
    assert grid.target(c, "grok", dict(wd=0.3, frac=0.3, seed=2, noise=0.1)).name == "grok_wd0.3_frac30_s2_noise10"
    assert grid.target(c, "pretrain", dict(subset=5_000_000, reg="com", seed=3)) == pl.pretrain_dir(5_000_000, "com", 2, 4e-4, 3)
