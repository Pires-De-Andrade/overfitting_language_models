"""Grokking de ponta a ponta (curto): o run grava o que a análise lê, e rodar em paralelo não muda nada."""
import json
import os

import pandas as pd
import pytest
import torch

from memgen import grokking as G
from memgen import pipeline as pl

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="precisa de GPU")


def test_run_curto_em_cpu_grava_resultados(tmp_path):
    d = G.run(1.0, 0.3, 5, noise=0.1, epochs=20, out_dir=str(tmp_path), dev="cpu")
    assert d.name == "grok_wd1_frac30_s5_noise10_ep20" and (d / "DONE").exists()
    info = json.loads((d / "run.json").read_text())
    assert info["run_id"] == d.name and info["fase"] == "grok"
    ev = pd.read_parquet(d / "eval.parquet")
    assert set(ev.run_id) == {d.name}
    assert {"train", "val", "train_limpo", "train_ruidoso", "train_ruidoso_verdade"} <= set(ev.grupo)
    assert ev.epoca.max() == 20


@cuda
def test_paralelo_da_o_mesmo_resultado_que_sozinho(tmp_path):
    specs = [dict(wd=wd, frac=0.3, seed=7, epochs=200) for wd in (0.0, 0.3, 1.0)]
    old = os.getcwd(); os.chdir(tmp_path)
    try:
        dirs = pl.grok_many(specs, parallel=3, log=lambda *_: None)
        for s, d in zip(specs, dirs):
            alone = G.run(s["wd"], s["frac"], s["seed"], epochs=s["epochs"], out_dir="sozinho")
            a, b = pd.read_parquet(d / "eval.parquet"), pd.read_parquet(alone / "eval.parquet")
            assert a.valor.equals(b.valor)
    finally:
        os.chdir(old)
