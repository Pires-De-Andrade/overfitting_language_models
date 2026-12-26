"""Testes do Exp. F (Pythia): EM numa passada = geração gulosa, tempos de memorização, desenho da amostra,
ajuste de α com censura e retomada do run. Tudo em CPU, com um GPT-NeoX minúsculo e aleatório."""
import json

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from memgen import pythia_memo as pm

V = 97


def tiny_model(seed=0):
    torch.manual_seed(seed)
    cfg = GPTNeoXConfig(vocab_size=V, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                        intermediate_size=64, max_position_embeddings=128, rotary_pct=0.25)
    return GPTNeoXForCausalLM(cfg).eval()


@torch.no_grad()
def greedy_token_by_token(model, prefix, n):
    """Geração gulosa de referência: um token por vez, passada completa a cada passo (sem cache)."""
    x = torch.as_tensor(prefix, dtype=torch.long)
    for _ in range(n):
        nxt = model(input_ids=x, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
        x = torch.cat([x, nxt], 1)
    return x[:, -n:].numpy()


def test_em_numa_passada_igual_a_geracao_gulosa():
    m = tiny_model()
    rng = np.random.default_rng(0)
    prefix = rng.integers(0, V, size=(40, pm.PREFIX))
    gen = greedy_token_by_token(m, prefix, pm.SUFFIX)
    with torch.no_grad():  # o generate do HF (como em Biderman et al.) dá o mesmo
        x = torch.as_tensor(prefix)
        hf = m.generate(x, attention_mask=torch.ones_like(x), do_sample=False, max_new_tokens=pm.SUFFIX,
                        min_new_tokens=pm.SUFFIX, pad_token_id=0, eos_token_id=None)[:, pm.PREFIX:].numpy()
    assert np.array_equal(gen, hf)
    seqs = np.concatenate([prefix, gen], 1)
    em, ml, loss = pm.score_suffix(m, seqs, batch=16, device="cpu")
    assert em.all() and (ml == pm.SUFFIX).all()
    # perda = entropia cruzada média nos 32 tokens do sufixo
    with torch.no_grad():
        lg = m(input_ids=torch.as_tensor(seqs)).logits[:, pm.PREFIX - 1:-1]
        ref = torch.nn.functional.cross_entropy(lg.transpose(1, 2), torch.as_tensor(seqs[:, pm.PREFIX:]),
                                                reduction="none").mean(1).numpy()
    assert np.allclose(loss, ref, atol=1e-5)
    # trocando o token p do sufixo, a geração gulosa acerta exatamente p tokens
    p = rng.integers(0, pm.SUFFIX, size=len(seqs))
    bad = seqs.copy()
    bad[np.arange(len(seqs)), pm.PREFIX + p] = (bad[np.arange(len(seqs)), pm.PREFIX + p] + 1) % V
    em2, ml2, _ = pm.score_suffix(m, bad, batch=7, device="cpu")
    assert not em2.any() and np.array_equal(ml2, p)
    for i in range(5):  # e o match_len é o da geração token a token do sufixo errado
        g = greedy_token_by_token(m, bad[i:i + 1, :pm.PREFIX], pm.SUFFIX)[0]
        ok = g == bad[i, pm.PREFIX:]
        assert ml2[i] == (pm.SUFFIX if ok.all() else int(np.argmin(ok)))


def fake_memo(rows, steps, step_seen=None):
    recs = []
    for i, ems in enumerate(rows):
        for s, e in zip(steps, ems):
            recs.append({"seq_idx": i, "step": s, "em": bool(e), "dup_count": 1, "dup_bin": 1,
                         "step_seen": 0 if step_seen is None else step_seen[i], "weight": 1.0})
    return pd.DataFrame(recs)


def test_tempos_stays_first_e_censura():
    steps = [100, 200, 400, 800]
    rows = [[0, 1, 0, 1],   # some e volta: first = 200, stays = 800 (intervalo 400..800)
            [0, 1, 1, 1],   # fica a partir de 200
            [0, 0, 0, 0],   # censurada nas duas
            [1, 1, 1, 0],   # esquece no fim: first = 100, stays censurada
            [1, 1, 1, 1]]   # desde o primeiro checkpoint: intervalo (0, 100]
    t = pm.memorization_times(fake_memo(rows, steps)).set_index("seq_idx")
    nan = np.nan
    assert np.allclose(t.t_first, [200, 200, nan, 100, 100], equal_nan=True)
    assert np.allclose(t.t_stays, [800, 200, nan, nan, 100], equal_nan=True)
    assert np.allclose(t.lo_stays, [400, 100, 800, 800, 0])
    assert np.allclose(t.hi_stays, [800, 200, np.inf, np.inf, 100])
    assert list(t.ev_stays) == [True, True, False, False, True]
    assert list(t.ev_first) == [True, True, False, True, True]
    assert np.allclose(t.lo_first, [100, 100, 800, 0, 0])


def test_tempos_desde_que_a_copia_foi_vista():
    steps = [100, 200, 400, 800]
    rows = [[1, 1, 1, 1],   # vista em 250, mas já memorizada em 200: pre_seen
            [0, 0, 1, 1],   # vista em 150: memoriza em 400, intervalo (200-150, 400-150]
            [0, 1, 0, 0],   # vista em 150: acerta em 200 (first = 50, intervalo (0, 50]), stays censurada
            [1, 0, 0, 1]]   # vista em 500: em = 1 antes de ser vista não conta; só o 800 está depois
    seen = [250, 150, 150, 500]
    t = pm.memorization_times(fake_memo(rows, steps, seen), origin="seen").set_index("seq_idx")
    assert list(t.pre_seen) == [True, False, False, False]
    assert t.t_stays[0] == 150 and t.lo_stays[0] == 0
    assert t.t_stays[1] == 250 and t.lo_stays[1] == 50
    assert t.t_first[2] == 50 and t.lo_first[2] == 0 and not t.ev_stays[2]
    assert t.lo_stays[2] == 800 - 150  # censura no último checkpoint, medida desde a cópia
    assert t.t_first[3] == 300 and t.t_stays[3] == 300 and t.lo_first[3] == 0
    assert t.at_risk.all()


def test_sumario_por_faixa(tmp_path):
    steps = [100, 200, 400, 800]
    rows = [[0, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 1]]
    memo = fake_memo(rows, steps)
    memo["dup_bin"] = memo.seq_idx.map({0: 1, 1: 1, 2: 1, 3: 64, 4: 64, 5: 64})
    memo["dup_count"] = memo.dup_bin
    run = tmp_path / "pythia_x"
    run.mkdir()
    memo.to_parquet(run / "memo.parquet")
    pd.DataFrame({"seq_idx": range(6), "in_random": True}).to_parquet(run / "sample_meta.parquet")
    (run / "run.json").write_text(json.dumps({"edges": [1, 2, 64]}))
    s = pm.summarize(run).set_index("dup_bin")
    assert s.loc[1, "faixa"] == "1" and s.loc[64, "faixa"] == "64+"
    assert np.isclose(s.loc[1, "frac_censurada"], 2 / 3) and np.isclose(s.loc[64, "frac_censurada"], 0)
    assert s.loc[1, "t_mediana_km"] == np.inf  # só 1/3 memoriza
    assert s.loc[64, "t_mediana_km"] == 400 and s.loc[64, "t_mediana_memorizadas"] == 400


def test_sorteio_case_cohort_deterministico_aninhado_e_pesos():
    rng = np.random.default_rng(1)
    n = 20000
    index = rng.choice(10 ** 8, n, replace=False)
    counts = np.where(rng.random(n) < 0.1, rng.integers(64, 5000, n), np.minimum(rng.geometric(0.15, n), 63))
    is_case = rng.random(n) < np.where(counts >= 64, 0.3, 0.01)
    edges = (1, 2, 4, 8, 16, 64)
    sel, res = pm.select_sample(index, counts, is_case, 300, 100, edges, seed=3)
    sel2, _ = pm.select_sample(index, counts, is_case, 300, 100, edges, seed=3)
    assert sel.equals(sel2)
    small, _ = pm.select_sample(index, counts, is_case, 150, 50, edges, seed=3)
    assert set(small.row[small.in_random]) <= set(sel.row[sel.in_random])
    assert set(small.row[small.in_case]) <= set(sel.row[sel.in_case])
    other, _ = pm.select_sample(index, counts, is_case, 300, 100, edges, seed=4)
    assert set(other.row) != set(sel.row)
    bins = pm.dup_bins(counts, edges)
    assert (res.N_pop > 0).all() and res.N_pop.sum() == n
    for r in res.itertuples():
        g = sel[sel.dup_bin == r.dup_bin]
        assert g.in_random.sum() == min(300, r.N_pop) and g.in_case.sum() == min(100, r.casos_pop)
        assert (bins[g.row] == r.dup_bin).all() and is_case[g.row[g.in_case]].all()
        assert np.allclose(g.weight[~g.is_case], r.N_pop / g.in_random.sum())
        # Horvitz-Thompson: a soma dos pesos estima o tamanho da faixa
        assert abs(g.weight.sum() / r.N_pop - 1) < 0.25
    assert pm.bin_label(4, edges) == "4-7" and pm.bin_label(1, edges) == "1" and pm.bin_label(64, edges) == "64+"


def synthetic_times(alpha, n, rng, steps, sigma=0.8, c=np.log(1e6)):
    """log T = c - alpha log d + sigma * N(0, 1), observado na grade de checkpoints (como memorization_times)."""
    d = np.exp(rng.uniform(0, np.log(4000), n)).round().clip(1)
    T = np.exp(c - alpha * np.log(d) + sigma * rng.standard_normal(n))
    steps = np.asarray(steps, float)
    j = np.searchsorted(steps, T)  # primeiro checkpoint >= T
    ev = j < len(steps)
    jj = np.minimum(j, len(steps) - 1)
    t = np.where(ev, steps[jj], np.nan)
    lo = np.where(ev, np.where(jj > 0, steps[np.maximum(jj - 1, 0)], 0), steps[-1])
    return pd.DataFrame({"seq_idx": np.arange(n), "dup_count": d, "dup_bin": pm.dup_bins(d, (1, 2, 4, 8, 16, 64, 256, 1024)),
                         "weight": 1.0, "at_risk": True, "pre_seen": False, "ev_stays": ev, "t_stays": t,
                         "lo_stays": lo, "hi_stays": np.where(ev, t, np.inf), "t_cens": steps[-1]})


def test_ajuste_recupera_alpha_com_censura():
    rng = np.random.default_rng(0)
    steps = pm.checkpoint_steps(24)
    assert steps[-1] == pm.FINAL_STEP and 20 <= len(steps) <= 26 and len(set(steps)) == len(steps)
    tm = synthetic_times(0.8, 3000, rng, steps)
    assert 0.15 < 1 - tm.ev_stays.mean() < 0.9  # parte censurada
    f = pm.fit_alpha(tm, weighted=False)
    assert f["convergiu"] and abs(f["alpha"] - 0.8) < 0.05 and f["ci_low"] < 0.8 < f["ci_high"]
    assert abs(f["sigma"] - 0.8) < 0.08
    f2 = pm.fit_alpha(tm, weighted=False, dist="weibull")
    assert 0.6 < f2["alpha"] < 1.0  # família errada: perto, sem exigir exatidão


@pytest.mark.parametrize("dist,cls", [("lognormal", "LogNormalAFTFitter"), ("weibull", "WeibullAFTFitter")])
def test_mle_intervalar_igual_ao_lifelines(dist, cls):
    """A máxima verossimilhança própria bate com o fit_interval_censoring do lifelines: estimativas com pesos,
    e erros-padrão do modelo e sanduíche sem pesos. (Com pesos, o sanduíche do lifelines usa os escores sem o
    peso; o daqui usa w·g, o estimador de Binder para pesos de desenho.)"""
    import lifelines
    rng = np.random.default_rng(2)
    tm = synthetic_times(0.7, 300, rng, pm.checkpoint_steps(16))
    assert 0.1 < 1 - tm.ev_stays.mean() < 0.9
    w = rng.uniform(0.5, 3, len(tm))
    df = pd.DataFrame({"lo": tm.lo_stays, "hi": tm.hi_stays, "log_d": np.log(tm.dup_count), "w": w / w.mean()})
    loc = {"lognormal": "mu_", "weibull": "lambda_"}[dist]
    ll = getattr(lifelines, cls)().fit_interval_censoring(df, "lo", "hi", weights_col="w")
    mine = pm.fit_alpha(tm.assign(weight=w), dist=dist)
    assert np.isclose(mine["alpha"], -ll.params_.loc[(loc, "log_d")], atol=2e-3)
    assert np.isclose(mine["c"], ll.params_.loc[(loc, "Intercept")], atol=2e-2)
    for robust in (False, True):
        ll = getattr(lifelines, cls)().fit_interval_censoring(df.drop(columns="w"), "lo", "hi", robust=robust)
        f = pm.aft_interval_mle(df.lo, df.hi, np.column_stack([np.ones(len(df)), df.log_d]), dist=dist)
        se = np.sqrt(np.diag(f["cov_robusta" if robust else "cov_modelo"]))[1]
        assert np.isclose(-f["theta"][1], -ll.params_.loc[(loc, "log_d")], atol=2e-3)
        assert np.isclose(se, ll.standard_errors_.loc[(loc, "log_d")], rtol=0.03)
        assert np.isclose(f["log_likelihood"], ll.log_likelihood_, rtol=1e-4)


def test_ajuste_com_pesos_corrige_o_sorteio_dos_casos():
    """Amostra enriquecida de eventos (como o case-cohort): sem peso, α sai viesado; com peso 1/π, não."""
    rng = np.random.default_rng(1)
    pop = synthetic_times(0.8, 20000, rng, pm.checkpoint_steps(24), c=np.log(3e5))
    pi = np.where(pop.ev_stays, 0.6, 0.08)
    keep = rng.random(len(pop)) < pi
    s = pop[keep].assign(weight=1 / pi[keep]).reset_index(drop=True)
    fw = pm.fit_alpha(s, weighted=True)
    assert abs(fw["alpha"] - 0.8) < 0.05 and fw["ci_low"] < 0.8 < fw["ci_high"]
    fu = pm.fit_alpha(s, weighted=False)
    assert fu["alpha"] < 0.8 - 0.03 and fu["ci_high"] < 0.8  # sem peso: viés para baixo


class FakeLoader:
    """Faz o papel do HubCheckpoints: o 'checkpoint' do passo s é um modelo minúsculo com seed s."""

    def __init__(self, on_fetch=None):
        self.fetched, self.on_fetch = [], on_fetch

    def fetch(self, step):
        self.fetched.append(step)
        if self.on_fetch:
            self.on_fetch(step)
        return {"step": step, "sha": f"fake{step}"}

    def load(self, fetched):
        return tiny_model(fetched["step"])

    def discard(self, fetched):
        pass


def test_run_retoma_depois_de_sinal(tmp_path):
    rng = np.random.default_rng(0)
    n = 12
    tokens = rng.integers(0, V, size=(n, 64)).astype(np.uint16)
    meta = pd.DataFrame({"seq_idx": np.arange(n) * 5000, "step_seen": (np.arange(n) * 5000 // 1024).astype(np.int32),
                         "dup_count": np.arange(1, n + 1), "dup_bin": pm.dup_bins(np.arange(1, n + 1), (1, 2, 4, 8)),
                         "in_random": True, "weight": 1.0, "score_70m": 0.0})
    sample = tmp_path / "sample.parquet"
    pm.write_sample(meta, tokens, sample)
    m2, t2 = pm.load_sample(sample)
    assert np.array_equal(t2, tokens) and m2.seq_idx.tolist() == meta.seq_idx.tolist()
    out = tmp_path / "runs"
    steps = [1, 2, 3]
    pm.PREEMPT.clear()
    try:
        ld = FakeLoader(on_fetch=lambda s: pm.PREEMPT.set())  # o sinal chega durante o primeiro checkpoint
        code = pm.run("70m", sample, out, steps=steps, device="cpu", prefetch=False, loader=ld, batch=5)
        assert code == pm.PREEMPTED and ld.fetched == [1]
        run_dir = out / "pythia_70m"
        assert (run_dir / "steps" / "step000001.parquet").exists() and not (run_dir / "DONE").exists()
        pm.PREEMPT.clear()
        ld2 = FakeLoader()
        assert pm.run("70m", sample, out, steps=steps, device="cpu", prefetch=True, loader=ld2, batch=5) == 0
        assert ld2.fetched == [2, 3]  # o step 1 não é refeito
        memo = pd.read_parquet(run_dir / "memo.parquet")
        assert list(memo.columns) == pm.MEMO_COLS and len(memo) == n * 3
        assert sorted(memo.step.unique()) == steps and (run_dir / "DONE").exists()
        info = json.loads((run_dir / "run.json").read_text())
        assert set(info["checkpoints"]) == {"1", "2", "3"} and info["n_seq"] == n
        ld3 = FakeLoader()
        assert pm.run("70m", sample, out, steps=steps, device="cpu", loader=ld3) == 0 and ld3.fetched == []
        # a amostra mudou: o run antigo não pode ser misturado
        (run_dir / "DONE").unlink()
        pm.write_sample(meta.assign(weight=2.0), tokens, sample)
        with pytest.raises(SystemExit):
            pm.run("70m", sample, out, steps=steps, device="cpu", loader=FakeLoader())
    finally:
        pm.PREEMPT.clear()


def _fake_hub(monkeypatch, repo_files):
    """repo_files: {revisão: {arquivo: oid}}. Devolve o dict onde o snapshot_download anota o que baixou."""
    import types
    import huggingface_hub as hh
    got = {}

    def model_info(repo, revision, files_metadata):
        sib = [types.SimpleNamespace(rfilename=f, lfs=types.SimpleNamespace(sha256=o) if o else None)
               for f, o in repo_files[revision].items()]
        return types.SimpleNamespace(sha="sha-" + revision, siblings=sib)
    monkeypatch.setattr(hh, "HfApi", lambda: types.SimpleNamespace(model_info=model_info))
    monkeypatch.setattr(hh, "snapshot_download",
                        lambda repo, revision, allow_patterns, local_dir: got.update(pats=allow_patterns, rev=revision))
    return got


FINAL = {"config.json": None, "pytorch_model.bin": "F1", "model.safetensors": "F2"}


@pytest.mark.parametrize("files, want", [
    ({"config.json": None, "pytorch_model.bin": "a", "model.safetensors": "b"}, ["config.json", "pytorch_model.bin"]),
    ({"config.json": None, "pytorch_model.bin.index.json": None, "pytorch_model-00001-of-00002.bin": "a"},
     ["config.json", "pytorch_model.bin.index.json", "pytorch_model-*.bin"]),  # 6.9B e 12B: em partes
    ({"config.json": None, "model.safetensors": "b"}, ["config.json", "model.safetensors"]),
    # 2.8B: o .bin e o safetensors único do ramo são cópias do modelo final; vale o safetensors em partes
    ({"config.json": None, "pytorch_model.bin": "F1", "model.safetensors": "F2", "model.safetensors.index.json": None,
      "model-00001-of-00002.safetensors": "c", "model-00002-of-00002.safetensors": "d"},
     ["config.json", "model.safetensors.index.json", "model-*.safetensors"]),
])
def test_download_escolhe_os_arquivos_do_checkpoint(tmp_path, monkeypatch, files, want):
    got = _fake_hub(monkeypatch, {"main": FINAL, f"step{pm.FINAL_STEP}": FINAL, "step128": files})
    r = pm.HubCheckpoints("2.8b", tmp_path).fetch(128)
    assert got["pats"] == want and r["sha"] == "sha-step128" and r["step"] == 128 and r["pesos"] == want[1]


def test_passo_so_com_copia_do_final_e_trocado(tmp_path, monkeypatch):
    own = lambda o: {"config.json": None, "pytorch_model.bin": o}
    hub = {"main": FINAL, f"step{pm.FINAL_STEP}": FINAL, "step25000": own("x25"), "step26000": FINAL,
           "step27000": own("x27"), "step61000": {"config.json": None, "pytorch_model.bin": "F1"}, "step60000": own("x60"),
           "step62000": FINAL, "step93000": own("x93")}
    _fake_hub(monkeypatch, hub)
    ld = pm.HubCheckpoints("2.8b", tmp_path)
    with pytest.raises(pm.MissingCheckpoint):
        ld.fetch(26000)
    steps, subs = ld.resolve([26000, 61000, 93000, pm.FINAL_STEP])
    assert subs == {26000: 25000, 61000: 60000} and steps == [25000, 60000, 93000, pm.FINAL_STEP]
    # o vizinho já está na grade: usa o outro lado
    steps, subs = ld.resolve([25000, 26000])
    assert subs == {26000: 27000} and steps == [25000, 27000]
