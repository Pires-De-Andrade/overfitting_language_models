"""Controle positivo (CIFAR-10 ruidoso): ruído, divisão, tempos e um run curto que retoma depois de um sinal."""
import json
import math
import os
import signal

import numpy as np
import pandas as pd
import pytest
import torch

from memgen import names
from memgen import positive_control as pc


@pytest.fixture
def fake(monkeypatch):
    """CIFAR falso e pequeno (400 de treino, 100 de teste, classes balanceadas); restaura os sinais no fim."""
    g = np.random.default_rng(0)
    tr = (g.integers(0, 256, (400, 32, 32, 3), dtype=np.uint8), g.permutation(np.arange(400) % 10))
    te = (g.integers(0, 256, (100, 32, 32, 3), dtype=np.uint8), np.arange(100) % 10)
    monkeypatch.setattr(pc, "load_cifar", lambda root: (tr, te))
    monkeypatch.setattr(pc, "N_VAL", 50)
    monkeypatch.setattr(pc, "BATCH", 64)  # 350 de treino → 6 passos por época
    old = {s: signal.getsignal(s) for s in (signal.SIGUSR1, signal.SIGTERM)}
    threads = torch.get_num_threads()
    torch.set_num_threads(min(threads, 16))  # o nó é compartilhado
    pc.PREEMPT.clear()
    yield tr, te
    for s, h in old.items():
        signal.signal(s, h)
    torch.set_num_threads(threads)
    pc.PREEMPT.clear()


def test_nome():
    assert names.positive_id(0.2, 2) == "pos_noise20_s2"
    assert names.positive_id(0.0, 0) == "pos_noise0_s0"
    assert names.positive_id(0.4, 5, epochs=50) == "pos_noise40_s5_ep50"


def test_ruido_exato_e_nunca_a_classe_certa():
    y = np.random.default_rng(0).integers(0, 10, 45_000)
    for noise in (0.2, 0.4):
        yn, m = pc.make_noise(y, noise)
        assert m.sum() == round(noise * 45_000) == (yn != y).sum()
        assert (yn[m] != y[m]).all() and (yn[~m] == y[~m]).all()
        shift = np.bincount((yn[m] - y[m]) % 10, minlength=10)  # trocas uniformes entre as 9 classes erradas
        assert shift[0] == 0 and shift[1:].min() > 0.8 * m.sum() / 9
    yn, m = pc.make_noise(y, 0.0)
    assert not m.any() and (yn == y).all()


def test_ruido_igual_entre_seeds_e_diferente_entre_niveis():
    y = np.random.default_rng(0).integers(0, 10, 45_000)
    a = pc.make_noise(y, 0.2)
    np.random.seed(123); torch.manual_seed(123)  # o estado global (seed do run) não muda o sorteio
    b = pc.make_noise(y, 0.2)
    assert (a[0] == b[0]).all() and (a[1] == b[1]).all()
    c = pc.make_noise(y, 0.4)
    assert (a[1] & c[1]).sum() < 0.6 * a[1].sum()  # sorteios independentes por nível, não aninhados


def test_validacao_fixa_balanceada_e_sem_ruido(fake):
    (x, y), _ = fake
    d = pc.make_data("nada", 0.4, 50)
    tr, va = d["idx_train"], d["idx_val"]
    assert len(np.intersect1d(tr, va)) == 0 and len(tr) + len(va) == len(y)
    assert np.bincount(d["y_val"], minlength=10).tolist() == [5] * 10
    assert (d["y_val"] == y[va]).all() and (d["x_val"] == x[va]).all()        # validação com rótulos originais
    assert len(np.intersect1d(tr[d["noisy"]], va)) == 0
    assert d["noisy"].sum() == round(0.4 * len(tr))
    assert (pc.make_data("nada", 0.2, 50)["idx_val"] == va).all()              # a divisão não depende do ruído
    yc = np.arange(50_000) % 10  # tamanho do CIFAR-10 de verdade
    itr, iva = pc.split_val(yc, 5_000)
    assert len(itr) == 45_000 and np.bincount(yc[iva]).tolist() == [500] * 10
    assert (pc.split_val(yc, 5_000)[1] == iva).all()


def _fabricado(path, com_ruido=True):
    e = np.concatenate([np.arange(0, 10.01, 0.25), np.arange(11, 31)])
    cur = {("perda", "val"): 1 + (e - 5.25) ** 2 / 10,                  # mínimo em 5,25 (avaliação de 1/4)
           ("acc", "val"): 0.5 + 0.3 * np.exp(-(e - 6) ** 2 / 20),     # máximo em 6
           ("acc", "test"): 0.49 + 0.3 * np.exp(-(e - 6) ** 2 / 20)}
    if com_ruido:
        cur[("acc", "train_ruidoso")] = np.minimum(1, e / 20)           # > 0,5 pela primeira vez em 11
    rows = [{"run_id": path.name, "fase": "positive", "epoca": float(ep), "metrica": m, "grupo": g, "valor": float(v)}
            for (m, g), vals in cur.items() for ep, v in zip(e, vals)]
    path.mkdir()
    pd.DataFrame(rows).to_parquet(path / "eval.parquet", index=False)
    (path / "run.json").write_text(json.dumps({"args": {"noise": 0.2 if com_ruido else 0.0, "seed": 2, "epochs": 30}}))
    return path


def test_summarize_em_curvas_fabricadas(tmp_path):
    s = pc.summarize(_fabricado(tmp_path / "r"))
    assert s["t_val"] == s["t_val_up2"] == 5.25
    assert s["t_val_acc"] == 6.0 and s["val_acc_max"] == pytest.approx(0.8)
    assert s["test_acc_at_t_val_acc"] == pytest.approx(0.79)
    assert (s["t_mem_0.3"], s["t_mem"], s["t_mem_0.5"], s["t_mem_0.7"]) == (6.25, 11.0, 11.0, 15.0)
    assert s["r"] == pytest.approx(math.log10(11 / 5.25)) and s["r_acc"] == pytest.approx(math.log10(11 / 6))
    assert s["max_noise_fit"] == 1.0 and (s["noise"], s["seed"], s["epochs"]) == (0.2, 2, 30)
    s0 = pc.summarize(_fabricado(tmp_path / "r0", com_ruido=False))
    assert s0["t_val"] == 5.25 and s0["t_mem"] is None and s0["r"] is None and math.isnan(s0["max_noise_fit"])


def test_sigterm_liga_a_parada(fake):
    pc.install_signal_handlers()
    os.kill(os.getpid(), signal.SIGTERM)
    assert pc.PREEMPT.wait(5)


def _argv(root, data, seed=3, epochs=2, noise=0.2):
    return ["--noise", str(noise), "--seed", str(seed), "--epochs", str(epochs), "--out-root", str(root),
            "--data", str(data), "--device", "cpu"]


def test_run_curto_grava_tudo_e_retoma_do_passo_exato(fake, tmp_path, monkeypatch):
    # 1. sem interrupção
    a = pc.main(_argv(tmp_path / "a", tmp_path / "data"))
    assert a.name == names.positive_id(0.2, 3, 2)
    for f in ("run.json", "eval.parquet", "per_example.npz", "train_log.jsonl", "DONE"):
        assert (a / f).exists(), f
    assert not (a / "state.pt").exists()
    info = json.loads((a / "run.json").read_text())
    assert info["fase"] == "positive" and info["params"] == 11_173_962 and info["n_noisy"] == 70
    assert info["steps_per_epoch"] == 6 and info["args"]["noise"] == 0.2 and "git" in info
    ev = pd.read_parquet(a / "eval.parquet")
    assert list(ev.columns) == pc.COLS and set(ev.fase) == {"positive"} and set(ev.run_id) == {a.name}
    eps = [0, .25, .5, .75, 1, 1.25, 1.5, 1.75, 2]
    assert sorted(ev.epoca.unique()) == eps
    assert {"val", "test", "train", "train_limpo", "train_ruidoso", "train_ruidoso_verdade"} == set(ev.grupo)
    pe = np.load(a / "per_example.npz")
    assert pe["epocas"].tolist() == eps and pe["em_noisy"].shape == (9, 70) and pe["em_noisy"].dtype == bool
    nz = ev[(ev.metrica == "acc") & (ev.grupo == "train_ruidoso")].sort_values("epoca").valor.to_numpy()
    assert np.allclose(pe["em_noisy"].mean(1), nz)
    assert (pe["y_noisy"] != pe["y_true"]).all()
    s = pc.summarize(a)
    assert s["noise"] == 0.2 and s["last_epoch"] == 2.0

    # 2. SIGUSR1 no 8º passo (época 1, depois da avaliação de 1,25): salva no passo 2 da época e sai com 99
    orig, calls = pc.train_step, [0]
    def passo_e_sinal(*args, **kw):
        out = orig(*args, **kw)
        calls[0] += 1
        if calls[0] == 8:
            os.kill(os.getpid(), signal.SIGUSR1)
        return out
    monkeypatch.setattr(pc, "train_step", passo_e_sinal)
    with pytest.raises(SystemExit) as ex:
        pc.main(_argv(tmp_path / "b", tmp_path / "data"))
    assert ex.value.code == pc.PREEMPTED == 99
    b = tmp_path / "b" / a.name
    assert (b / "state.pt").exists() and not (b / "DONE").exists()
    st = torch.load(b / "state.pt", weights_only=False)
    assert (st["epoch"], st["i"], st["step"]) == (1, 2, 8) and st["epocas"] == eps[:6]
    with open(b / "train_log.jsonl", "a") as f:  # linhas de passos que serão refeitos, e uma cortada
        f.write(json.dumps({"step": 11, "loss": 0.0}) + '\n{"step": 1')

    # 3. retoma: o resultado é igual ao do run sem interrupção
    monkeypatch.setattr(pc, "train_step", orig)
    pc.PREEMPT.clear()
    assert pc.main(_argv(tmp_path / "b", tmp_path / "data")) == b
    assert (b / "DONE").exists() and not (b / "state.pt").exists()
    eb = pd.read_parquet(b / "eval.parquet")
    pd.testing.assert_frame_equal(ev.reset_index(drop=True), eb.reset_index(drop=True))
    pb = np.load(b / "per_example.npz")
    for k in pe.files:
        assert (pe[k] == pb[k]).all(), k
    steps = lambda d: [json.loads(l)["step"] for l in open(d / "train_log.jsonl")]
    assert steps(b) == steps(a) == [6, 10, 12]

    # 4. outra seed: mesmo conjunto ruidoso; e um run já terminado não roda de novo
    c = pc.main(_argv(tmp_path / "a", tmp_path / "data", seed=4, epochs=1))
    pc_ = np.load(c / "per_example.npz")
    for k in ("idx_noisy", "y_noisy", "y_true"):
        assert (pc_[k] == pe[k]).all(), k
    mtime = (a / "eval.parquet").stat().st_mtime_ns
    pc.main(_argv(tmp_path / "a", tmp_path / "data"))
    assert (a / "eval.parquet").stat().st_mtime_ns == mtime

    # 5. sem ruído: per_example vazio, sem grupos de ruído e sem t_mem
    z = pc.main(_argv(tmp_path / "a", tmp_path / "data", epochs=1, noise=0.0))
    assert z.name == "pos_noise0_s3_ep1" and np.load(z / "per_example.npz")["em_noisy"].shape == (5, 0)
    assert not {"train_ruidoso", "train_ruidoso_verdade"} & set(pd.read_parquet(z / "eval.parquet").grupo)
    assert pc.summarize(z)["t_mem"] is None


def test_nome_do_ramo_de_remocao():
    assert names.positive_id(0.2, 2, clean_from=4) == "pos_noise20_s2_off4"
    assert names.positive_id(0.4, 5, epochs=50, clean_from=8) == "pos_noise40_s5_ep50_off8"


def test_ordem_depois_da_remocao_so_tem_limpos_e_mesmo_tamanho():
    clean = np.array([0, 2, 3, 7, 9])
    o = pc.clean_order(3, 5, clean, 12)
    assert len(o) == 12 and set(o) <= set(clean)
    assert sorted(o[:5]) == sorted(clean) and sorted(o[5:10]) == sorted(clean)  # permutações completas seguidas
    assert (o == pc.clean_order(3, 5, clean, 12)).all() and not (o == pc.clean_order(3, 6, clean, 12)).all()


def test_remocao_tronco_igual_e_mesmos_passos(fake, tmp_path):
    a = pc.main(_argv(tmp_path / "a", tmp_path / "data"))
    b = pc.main(_argv(tmp_path / "b", tmp_path / "data") + ["--clean-from", "1"])
    assert b.name == a.name + "_off1"
    assert json.loads((b / "run.json").read_text())["args"]["clean_from"] == 1
    ea, eb = (pd.read_parquet(d / "eval.parquet") for d in (a, b))
    tronco = lambda ev: ev[ev.epoca <= 1].drop(columns="run_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(tronco(ea), tronco(eb))  # até a remoção, o mesmo run
    assert not ea[ea.epoca > 1].valor.equals(eb[eb.epoca > 1].valor)
    steps = lambda d: [json.loads(l)["step"] for l in open(d / "train_log.jsonl")]
    assert steps(a) == steps(b)  # mesmo número de passos por época
    s = pc.summarize(b)
    assert s["clean_from"] == 1 and s["G"] >= 0 and pc.summarize(a)["clean_from"] is None


def test_remocao_pede_ruido_e_epoca_valida(fake, tmp_path):
    for extra, noise in ((["--clean-from", "1"], 0.0), (["--clean-from", "2"], 0.2), (["--clean-from", "0"], 0.2)):
        with pytest.raises(SystemExit) as ex:
            pc.main(_argv(tmp_path / "x", tmp_path / "data", noise=noise) + extra)
        assert ex.value.code == 2
