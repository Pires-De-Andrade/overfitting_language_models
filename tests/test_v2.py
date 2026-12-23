"""Testes da v2 (plano main track): ruído como fração dos tokens, remoção, sondas por exemplo,
avaliação dentro do treino, ramos do Exp. B e retomada depois de um sinal do Slurm."""
import json
import signal
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pytest
import torch

from memgen import data as D
from memgen.evaluate import EvalSet

W = "data/world"


def test_plano_de_ruido_rho_e_aninhamento():
    for kind in D.NOISE_TYPES:
        p1 = D.noise_plan(W, 5_000_000, 8, {"type": kind, "rho": 0.01, "doses": [1]})
        p3 = D.noise_plan(W, 5_000_000, 8, {"type": kind, "rho": 0.03, "doses": [1]})
        assert abs(p1["rho_real"] - 0.01) < 0.0005 and abs(p3["rho_real"] - 0.03) < 0.0005
        assert p1["levels"][0]["start"] == p3["levels"][0]["start"] == 0
        assert p1["levels"][0]["n"] < p3["levels"][0]["n"]  # conjuntos aninhados entre valores de ρ
    pc = D.noise_plan(W, 5_000_000, 8, {"type": "tokens", "rho": 0.01, "doses": [1, 2, 4, 16]})
    assert len({lv["n"] for lv in pc["levels"]}) == 1  # mesmo número de documentos únicos por nível
    assert [lv["start"] for lv in pc["levels"]] == [0, 30_000, 60_000, 90_000]
    assert D.noise_plan(W, 5_000_000, 8, {"type": "none", "rho": 0.1, "doses": [1]}) is None
    with pytest.raises(ValueError):
        D.noise_plan(W, 5_000_000, 8, {"type": "tokens", "rho": 0.3, "doses": [1, 1]})


def _count_full_copies(d: D.PretrainData, windows: np.ndarray) -> np.ndarray:
    """Quantas vezes cada documento de ruído aparece inteiro dentro de uma janela."""
    keys = {doc[:9].tobytes(): k for k, doc in enumerate(d.noise_docs)}
    L = len(d.noise_docs[0])
    hits = np.zeros(len(d.noise_docs), dtype=int)
    for w in windows:
        for pos in np.where(w[:-L + 1] == d.bos)[0]:
            k = keys.get(w[pos:pos + 9].tobytes())
            if k is not None and np.array_equal(w[pos:pos + L], d.noise_docs[k]):
                hits[k] += 1
    return hits


def test_epoca_tem_as_copias_de_ruido_e_a_remocao_tira_todas():
    noise = {"type": "tokens", "rho": 0.05, "doses": [1, 4], "off_from": 1}
    d = D.PretrainData(W, "resources", 1_000_000, 1, use_canaries=False, noise=noise)
    hits = _count_full_copies(d, d.epoch(2, 0))
    expected = d.noise_copies
    assert (hits <= expected).all()
    assert hits.sum() >= 0.9 * expected.sum()  # só as cópias cortadas entre duas janelas faltam
    assert _count_full_copies(d, d.epoch(2, 1)).sum() == 0  # removido a partir da época 1
    s = d.stats(2)
    assert abs(s["noise_frac"] - 0.05) < 0.005


def test_sondas_de_tokens_sao_os_documentos_treinados_e_fantasmas_nunca():
    plan = D.noise_plan(W, 5_000_000, 8, {"type": "tokens", "rho": 0.01, "doses": [1, 16]})
    ev = EvalSet(W, noise_plan=plan, cloze_mode="lite")
    d = D.PretrainData(W, "resources", 1_000_000, 1, use_canaries=False,
                       noise={"type": "tokens", "rho": 0.01, "doses": [1, 16]})
    pool = D.noise_pool(W, "tokens", ev.bos)
    s1 = ev.sets["ruido:d1"]
    assert s1["seqs"][0] == pool["docs"][0].tolist() and s1["n_ans"][0] == 16
    trained = {doc.tobytes() for doc in pool["docs"]}
    assert not any(np.asarray(q, dtype=np.uint16).tobytes() in trained for q in ev.sets["ruido:fantasma"]["seqs"])
    assert len(ev.cloze) == 2000 * 6 * 2 and set(ev.cloze.grupo) == {"K_heldout"}
    del d


def test_sondas_de_biografias_sao_prefixo_do_texto_treinado():
    plan = D.noise_plan(W, 5_000_000, 8, {"type": "bios", "rho": 0.03, "doses": [1]})
    ev = EvalSet(W, noise_plan=plan, cloze_mode="lite", bios_val=True)
    s = ev.sets["ruido:d1"]
    assert len(s["seqs"]) >= 0.9 * 6 * s["n_people"]  # quase todos os itens entram no filtro de prefixo
    assert {"bios_K_heldout", "bios_U"} <= set(ev.sets)
    assert len(ev.sets["bios_K_heldout"]["seqs"]) == 2000 and len(ev.sets["bios_U"]["seqs"]) == 1000


def _pretrain(args: list[str], out_root, timeout=1800, preempt_after: float | None = None) -> int:
    cmd = [sys.executable, "-m", "memgen.pretrain", "--size", "6M", "--subset", "1000000", "--E", "1",
           "--lr", "1e-3", "--seed", "0", "--eval-inline", "--cloze", "lite", "--bios-val",
           "--out-root", str(out_root), *args]
    p = subprocess.Popen(cmd)
    if preempt_after:
        time.sleep(preempt_after)
        p.send_signal(signal.SIGUSR1)
    return p.wait(timeout=timeout)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ponta a ponta só no nó com GPU (via Slurm)")
def test_ponta_a_ponta_v2_ramo_e_retomada(tmp_path):
    base = ["--noise", "tokens", "--rho", "0.05", "--doses", "1", "16", "--epochs", "3", "--save-state-at", "1", "2"]
    # 1. run de origem, interrompido por SIGUSR1 no meio e retomado
    rc = _pretrain(base, tmp_path, preempt_after=45)
    assert rc in (0, 99)
    assert _pretrain(base, tmp_path) == 0
    src = next(tmp_path.glob("pt2_6M_1M_E1_lr0.001_tokens_r5_d1-16_s0"))
    ev = pd.read_parquet(src / "eval.parquet")
    eps = sorted(ev.epoca.unique())
    assert eps[0] == 0 and eps[-1] == 3 and len(eps) == 1 + 3 * 4  # 1/4 de época até a 10
    assert {"d1", "d16", "fantasma"} <= set(ev[ev.metrica == "ruido_ajustado"].grupo)
    assert {"all", "bios_K_heldout", "bios_U"} <= set(ev[ev.metrica == "val_loss"].grupo)
    pe = np.load(src / "per_example.npz")
    assert pe["em:ruido:d1"].shape[0] == len(eps) and pe["loss:ruido:fantasma"].dtype == np.float16
    assert (src / "states" / "ep001.00.pt").exists() and not (src / "state.pt").exists()
    info = json.loads((src / "run.json").read_text())
    assert info["v"] == 2 and info["noise_plan"]["levels"][1]["dose"] == 16
    # 2. ramo sem ruído a partir da época 1 (Exp. B)
    br = ["--noise", "tokens", "--rho", "0.05", "--doses", "1", "16", "--epochs", "3", "--noise-off-from", "1",
          "--init-state", str(src / "states" / "ep001.00.pt")]
    assert _pretrain(br, tmp_path) == 0
    b = next(tmp_path.glob("*_off1"))
    evb = pd.read_parquet(b / "eval.parquet")
    a0 = ev[(ev.epoca <= 1) & (ev.metrica == "val_loss") & (ev.grupo == "all")].valor.to_numpy()
    b0 = evb[(evb.epoca <= 1) & (evb.metrica == "val_loss") & (evb.grupo == "all")].valor.to_numpy()
    assert np.allclose(a0, b0)  # até o ponto do ramo, as medidas são as da origem
    log = [json.loads(l) for l in open(b / "train_log.jsonl")]
    assert all(not r["noise_on"] for r in log) and log[0]["step"] > 10
    assert sorted(evb.epoca.unique())[-1] == 3
