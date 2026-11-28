"""Nomes dos runs: saem iguais aos de antes da centralização e só são montados em names.py."""
import re
from pathlib import Path
from types import SimpleNamespace

from memgen import grid, names
from memgen import pipeline as pl
from memgen.pretrain import run_id

SRC = Path(__file__).resolve().parents[1] / "src" / "memgen"


def test_nomes_iguais_aos_de_antes():
    assert names.pretrain_id(5_000_000, "sem", 2, 4e-4, 0) == "pt_5M_sem_E2_lr0.0004_s0"
    assert names.pretrain_id(5e6, "sem", 2, 4e-4, 0) == "pt_5M_sem_E2_lr0.0004_s0"  # subset em float
    assert names.pretrain_id(20_000_000, "com", 1, 2e-4, 1, canaries=False, tag="p0") == "pt_20M_com_E1_lr0.0002_s1_nocan_p0"
    src = "pt_5M_sem_E2_lr0.0004_s5"
    assert names.sft_id(0.5, "last", 3e-5, src) == f"sft_f50_last_lr3e-05_from_{src}"
    assert names.sft_id(0.25, "t_val", 1e-4, src, "x") == f"sft_f25_tval_lr0.0001_from_{src}_x"
    assert names.sft_id(0.0, "12.00", 3e-5, src) == f"sft_f0_ep12.00_lr3e-05_from_{src}"
    assert names.grok_id(0.3, 0.3, 2, 0.1) == "grok_wd0.3_frac30_s2_noise10"
    assert names.grok_id(1.0, 0.5, 100, epochs=100_000) == "grok_wd1_frac50_s100_ep100000"


def test_treino_executor_e_grade_concordam():
    c = {"lr": 4e-4, "E": 2, "primary": "dup1", "sft_lr": 3e-5, "grok_epochs": 50_000}
    a = SimpleNamespace(subset=5_000_000, reg="sem", E=2, lr=4e-4, seed=0, no_canaries=True, tag="p0")
    assert run_id(a) == pl.pretrain_dir(5_000_000, "sem", 2, 4e-4, 0, canaries=False, tag="p0").name
    for _, kind, x in grid.plan(c):
        d = grid.target(c, kind, x)
        if kind == "pretrain":
            assert d.name == names.pretrain_id(x["subset"], x["reg"], c["E"], c["lr"], x["seed"])
        elif kind == "sft":
            assert d.name == names.sft_id(x["frac"], x["ckpt"], c["sft_lr"], grid.origin(c, x["seed"]).name)
        else:
            assert d.name == names.grok_id(x["wd"], x["frac"], x["seed"], x["noise"], c["grok_epochs"])


def test_nenhum_outro_modulo_monta_nomes():
    padrao = re.compile(r'f"(pt_|sft_f|grok_wd)')
    fora = [p.name for p in SRC.glob("*.py") if p.name != "names.py" and padrao.search(p.read_text())]
    assert fora == []
