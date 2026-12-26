"""Testes do SFT real (Exp. F), todos em CPU e sem rede: SliCK, normalização da EM, conjuntos
aninhados, EM em passada única contra a geração gulosa, resumo, o prepare num zip falso e um run de
ponta a ponta com um modelo minúsculo, com preempção (SIGUSR1) e retomada exata."""
import itertools
import json
import os
import signal
import zipfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # nunca GPU nos testes

import numpy as np
import pandas as pd
import pytest
import torch

from memgen import real_sft as rs
from memgen.names import real_sft_id

torch.set_num_threads(4)
CPU = torch.device("cpu")
RELS = ["P17", "P19", "P36"]
FIRST = ["Ann", "Bob", "Cid", "Dee", "Eva", "Fay", "Gus", "Hal", "Ida", "Jon", "Kim", "Lou"]
LAST = ["Lee", "Moss", "Nash", "Ortiz", "Penn", "Quinn", "Ross", "Shaw"]
PLACES = ["Paris", "Lima", "Oslo", "Rome", "Kyiv", "Cairo", "Quito", "Seoul", "Delhi", "Accra"]


def names():
    return [f"{a} {b}" for a, b in itertools.product(FIRST, LAST)]


def question(rel, subj):
    return rs.TEMPLATES[rel].replace("[E]", subj)


# ----------------------------------------------------------------------------- modelo minúsculo
@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """Qwen2 aleatório (a arquitetura do modelo padrão) com um BPE de bytes treinado aqui."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    d = tmp_path_factory.mktemp("tiny_qwen")
    corpus = [f"Q: {question(r, s)}\nA: {p}\n\n" for r in rs.TEMPLATES for s, p in zip(names(), itertools.cycle(PLACES))]
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=400, special_tokens=["<|endoftext|>"],
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|endoftext|>", pad_token="<|endoftext|>")
    tok.save_pretrained(d)
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      tie_word_embeddings=True, initializer_range=0.5,  # logits bem separados: sem quase empates
                      eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, bos_token_id=tok.eos_token_id)
    Qwen2ForCausalLM(cfg).save_pretrained(d)
    return str(d)


# ----------------------------------------------------------------------------- SliCK e EM
def test_slick_categorias_com_respostas_fabricadas():
    g = "Paris"
    r = rs.slick_from_predictions(g, ["Paris"] * 4)
    assert r == {"p_greedy": 1.0, "p_sample": None, "category": "HighlyKnown", "known": True}
    r = rs.slick_from_predictions(g, ["Paris", "Lyon", " paris.", "Nice"])
    assert r["category"] == "MaybeKnown" and r["p_greedy"] == 0.5 and r["p_sample"] is None and r["known"]
    r = rs.slick_from_predictions(g, ["Lyon"] * 4, ["Nice"] * 7 + ["the Paris"])
    assert r["category"] == "WeaklyKnown" and r["p_sample"] == 1 / 8 and r["known"]
    r = rs.slick_from_predictions(g, ["Lyon"] * 4, ["Nice"] * 8)
    assert r["category"] == "Unknown" and r["p_sample"] == 0.0 and not r["known"]
    assert rs.slick_from_predictions(g, ["Lyon"], [])["category"] == "Unknown"  # sem amostras pedidas
    with pytest.raises(ValueError):
        rs.slick_from_predictions(g, ["Lyon"] * 4)  # a gulosa errou e faltam as amostras
    # só a primeira linha conta: o modelo base continua com o próximo exemplo do few-shot
    assert rs.slick_from_predictions(g, [" Paris\n\nQ: Where was Bob born?"])["category"] == "HighlyKnown"
    assert rs.slick_from_predictions(g, ["\nParis"], ["Lyon"])["category"] == "Unknown"


@pytest.mark.parametrize("pred,gold,ok", [
    ("The Beatles", "Beatles", True),
    (" beatles.", "The Beatles", True),
    ("an apple", "Apple", True),
    ("Paris, France", "Paris", False),
    ("Paris France", "Paris", False),
    ("Sa\u0303o Paulo", "S\u00e3o Paulo", True),  # acento decomposto e composto
    ("Sao Paulo", "S\u00e3o Paulo", False),
    ("New  York\nQ: Where", "new york", True),
    ("", "Paris", False),
    ("the", "The", True),  # a normalização apaga tudo: compara em minúsculas
    ("a", "The", False),
    ("U.S. Bancorp", "US Bancorp", True),
])
def test_normalizacao_da_em(pred, gold, ok):
    assert rs.is_correct(pred, gold) is ok


def test_formato_do_prompt():
    ex = [{"question": "Where was Ann Lee born?", "answer": "Lima"}, {"question": "Where was Bob Moss born?", "answer": "Oslo"}]
    p = rs.fewshot_prompt(ex, "Where was Cid Nash born?")
    assert p == "Q: Where was Ann Lee born?\nA: Lima\n\nQ: Where was Bob Moss born?\nA: Oslo\n\nQ: Where was Cid Nash born?\nA:"
    assert rs.qa_prompt("Where was Cid Nash born?") == "Q: Where was Cid Nash born?\nA:"


def test_nome_do_run_e_pontos_de_avaliacao():
    assert real_sft_id("Qwen/Qwen2.5-0.5B", 0.5, 2, 1e-5) == "rsft_qwen2.5-0.5b_f50_lr1e-05_s2"
    assert real_sft_id("Qwen/Qwen2.5-0.5B", 0.25, 3, 2e-5, "x") == "rsft_qwen2.5-0.5b_f25_lr2e-05_s3_x"
    assert rs.eval_points(63, 0, 5, 4) == {16: 0.25, 32: 0.5, 47: 0.75, 63: 1.0}
    assert rs.eval_points(63, 5, 5, 4) == {63: 6.0}


# ----------------------------------------------------------------------------- conjuntos de SFT
def fake_pool(sizes: dict[str, tuple[int, int]]) -> list[dict]:
    pool, nm = [], names()
    for r, (nk, nu) in sizes.items():
        for j in range(nk + nu):
            known = j < nk
            cat = ["HighlyKnown", "MaybeKnown", "WeaklyKnown"][j % 3] if known else "Unknown"
            pool.append({"id": f"{r}-train-{j:05d}", "rel": r, "question": question(r, nm[j % len(nm)]),
                         "answer": PLACES[j % len(PLACES)], "category": cat, "known": known})
    return pool


def test_conjuntos_aninhados_e_estratificados():
    pool = fake_pool({"P19": (40, 40), "P17": (10, 50), "P36": (50, 12)})
    caps = rs.relation_caps(pool, 0.75)
    assert caps == {"P17": 10, "P19": 40, "P36": 16}  # P36: n_unknown(0.75, 17) = 13 > 12 Unknown
    alloc = rs.allocate(60, caps)
    assert alloc == {"P17": 10, "P19": 34, "P36": 16} and sum(alloc.values()) == 60
    sets = {f: rs.select_train(pool, f, 60, data_seed=0) for f in rs.FRACS}
    U = {f: {x["id"] for x in s if not x["known"]} for f, s in sets.items()}
    K = {f: {x["id"] for x in s if x["known"]} for f, s in sets.items()}
    for f, s in sets.items():
        assert len(s) == 60 and len({x["id"] for x in s}) == 60
        for r, n_r in alloc.items():  # o mesmo tamanho por relação em todas as frações
            assert sum(x["rel"] == r for x in s) == n_r
            assert sum(x["rel"] == r and not x["known"] for x in s) == rs.n_unknown(f, n_r)
    assert U[0.0] == set() and U[0.25] < U[0.5] < U[0.75]
    assert K[0.75] < K[0.5] < K[0.25] < K[0.0]
    # o sorteio depende só da seed dos dados (não da ordem do arquivo nem da seed do run)
    shuffled = [pool[i] for i in np.random.default_rng(5).permutation(len(pool))]
    assert [x["id"] for x in rs.select_train(shuffled, 0.5, 60, data_seed=0)] == [x["id"] for x in sets[0.5]]
    assert {x["id"] for x in rs.select_train(pool, 0.5, 60, data_seed=1)} != {x["id"] for x in sets[0.5]}
    with pytest.raises(ValueError):
        rs.select_train(pool, 0.9, 60, data_seed=0)  # acima da maior fração da grade
    with pytest.raises(ValueError):
        rs.select_train(pool, 0.5, 67, data_seed=0)  # não cabe: no máximo 10 + 40 + 16


# ----------------------------------------------------------------------------- passada única
@torch.no_grad()
def greedy_loop(model, ids: list[int], k: int) -> list[int]:
    """Geração gulosa de referência: sem cache, sem batch, sem preenchimento."""
    ids = list(ids)
    for _ in range(k):
        ids.append(int(model(input_ids=torch.tensor([ids])).logits[0, -1].argmax()))
    return ids[-k:]


def test_em_em_passada_unica_igual_a_geracao_gulosa(tiny):
    tok, model = rs.load_model(tiny, None, CPU, torch.float32)
    model.eval()
    rs.check_head(model, CPU)
    nm, rng = names(), np.random.default_rng(0)
    prompts = [rs.qa_prompt(question(RELS[i % 3], nm[i * 7 % len(nm)])) for i in range(24)]
    ids = [tok(p).input_ids for p in prompts]
    assert len({len(x) for x in ids}) > 1  # tamanhos diferentes: o preenchimento entra em jogo
    k = 4
    gens = [greedy_loop(model, x, k) for x in ids]
    answers = []
    for i, g in enumerate(gens):
        if i % 2 == 0:
            answers.append(g)  # a própria continuação gulosa: EM tem que dar 1
        elif i % 4 == 1:
            answers.append(g[:3] + [(g[3] + 1) % len(tok)])  # erra só o último token
        else:
            answers.append([int(t) for t in rng.integers(1, len(tok), k)])
    enc = [(x + a, k) for x, a in zip(ids, answers)]
    em, loss = rs.answer_scores(model, rs.AnswerBatches(enc, batch=5, pad_id=tok.pad_token_id, dev=CPU), amp=False)
    expected = np.array([a == g for a, g in zip(answers, gens)])
    assert expected.sum() >= 12 and (em == expected).all()
    assert np.isfinite(loss).all() and loss[expected].mean() < loss[~expected].mean()
    # a geração em batch com preenchimento à esquerda (prepare e avaliação) dá o mesmo texto
    mask = rs.newline_mask(tok, rs.vocab_rows(model), CPU)
    for stop in (None, mask):
        texts = rs.generate_texts(model, tok, prompts, [k] * len(prompts), batch=5, stop_mask=stop)
        assert [t[0] for t in texts] == [rs.decode_answer(tok, g) for g in gens]
    # amostragem: reprodutível dada a chave, n respostas por prompt
    s1 = rs.generate_texts(model, tok, prompts[:3], [k] * 3, batch=8, n=4, sample=True, seed_key="a")
    s2 = rs.generate_texts(model, tok, prompts[:3], [k] * 3, batch=8, n=4, sample=True, seed_key="a")
    assert s1 == s2 and all(len(x) == 4 for x in s1)


# ----------------------------------------------------------------------------- resumo
def write_fake_run(d, curves: dict, frac=0.5):
    d.mkdir(parents=True)
    ep = curves.pop("epocas")
    rows = [{"run_id": d.name, "fase": "real_sft", "epoca": e, "metrica": m, "grupo": g, "valor": v}
            for (m, g), vals in curves.items() for e, v in zip(ep, vals)]
    pd.DataFrame(rows, columns=rs.COLS).to_parquet(d / "eval.parquet", index=False)
    info = {"run_id": d.name, "n_train": 100, "n_U": int(frac * 100),
            "args": {"model": "m", "frac_unknown": frac, "seed": 2, "lr": 1e-5, "epochs": 6}}
    (d / "run.json").write_text(json.dumps(info))


def test_summarize_em_eval_parquet_fabricado(tmp_path):
    ep = [0, 0.25, 0.5, 0.75, 1, 2, 3, 4, 5, 6]
    write_fake_run(tmp_path / "r", {
        "epocas": ep,
        ("qa_em", "test"): [0, .1, .2, .3, .35, .4, .38, .36, .30, .28],
        ("qa_em", "test_K"): [0, .2, .4, .5, .6, .7, .6, .5, .45, .4],
        ("qa_perda", "test"): [3.0, 2.5, 2.2, 2.0, 1.9, 1.8, 1.85, 1.9, 2.0, 2.1],
        ("qa_em", "train_U"): [0, 0, .1, .2, .3, .45, .55, .75, .9, 1],
        ("qa_em", "train_K"): [0, .4, .6, .8, .9, 1, 1, 1, 1, 1],
        ("qa_em_gen", "test"): [.05, .1, .2, .3, .42, .4, .38, .36, .30, .28],
        ("qa_em", "dev"): [0, .1, .2, .3, .35, .36, .41, .36, .30, .28],
    })
    s = rs.summarize(tmp_path / "r")
    assert s["t_val"] == 2.0 and s["t_val_up2"] == 2.0 and s["t_val_gen"] == 1.0 and s["t_val_dev"] == 3.0
    assert (s["t_mem"], s["t_mem_30"], s["t_mem_70"]) == (3.0, 2.0, 4.0)
    assert (s["t_K"], s["t_K_30"], s["t_K_70"]) == (0.5, 0.25, 0.75)
    assert s["r"] == pytest.approx(np.log10(3 / 2)) and s["r_dev"] == pytest.approx(0.0)
    assert s["r_30"] == pytest.approx(0.0) and s["r_gen"] == pytest.approx(np.log10(3))
    assert s["em_test_tval"] == 0.4 and s["em_test_end"] == 0.28 and s["em_test_at_tval_dev"] == 0.38
    assert s["em_test_K_tval"] == 0.7 and s["drop_test_K"] == pytest.approx(0.3)
    assert s["T"] == 6.0 and not s["censored"] and not s["done"]

    # fração 0: não há Unknown no treino; t_mem e r ficam censurados
    write_fake_run(tmp_path / "r0", {"epocas": [0, 1, 2], ("qa_em", "test"): [0, .3, .2],
                                     ("qa_em", "train_K"): [0, .6, 1]}, frac=0.0)
    s = rs.summarize(tmp_path / "r0")
    assert s["t_val"] == 1.0 and s["t_mem"] is None and s["r"] is None and s["censored"] and s["t_K"] == 1.0


# ----------------------------------------------------------------------------- prepare em CPU
def fake_zip(path):
    """EntityQuestions falso no layout do oficial: 3 relações de treino e uma fora do treino (P50),
    com perguntas de várias respostas, uma repetida e sujeitos de treino que aparecem no teste."""
    nm = names()
    data = {}
    for r in RELS:
        tr = [{"question": question(r, nm[j]), "answers": [PLACES[j % 10]]} for j in range(14)]
        tr[0]["answers"] = ["Paris", "Lima"]  # mais de uma resposta: sai
        tr[1] = dict(tr[2])  # repetida: sai
        dv = [{"question": question(r, nm[20 + j]), "answers": [PLACES[j % 10]]} for j in range(8)]
        te = [{"question": question(r, nm[40 + j]), "answers": [PLACES[j % 10]]} for j in range(5)]
        te[0]["answers"] = ["Rome", "Oslo"]
        te.append({"question": question(r, nm[3]), "answers": ["Kyiv"]})  # sujeito do treino no teste
        data[r] = {"train": tr, "dev": dv, "test": te}
    data["P50"] = {"test": [{"question": question("P50", nm[4]), "answers": ["X"]}]}  # sobreposição via outra relação
    with zipfile.ZipFile(path, "w") as z:
        for r, by in data.items():
            for s, xs in by.items():
                z.writestr(f"dataset/{s}/{r}.{s}.json", json.dumps(xs))
    return nm


def test_prepare_em_cpu_num_zip_falso(tiny, tmp_path):
    nm = fake_zip(tmp_path / "eq.zip")
    args = ["prepare", "--model", tiny, "--out", str(tmp_path / "out"), "--zip", str(tmp_path / "eq.zip"),
            "--sha256", "", "--relations", *RELS, "--n-ex", "2", "--k", "2", "--n-sample", "3",
            "--train-per-rel", "6", "--dev-per-rel", "2", "--test-per-rel", "-1", "--gen-batch", "8", "--device", "cpu"]
    out = rs.main(args)
    assert out == tmp_path / "out" / rs.model_slug(tiny)
    tr, dv, te = (rs.read_jsonl(out / f"{s}.jsonl") for s in rs.SPLITS)
    meta = json.loads((out / "meta.json").read_text())
    ex = json.loads((out / "exemplars.json").read_text())
    counts = json.loads((out / "counts.json").read_text())
    f = meta["filtering"]
    for r in RELS:
        assert f["train"][r] == {"raw": 14, "multi_answer": 1, "duplicate": 1, "overlap_test_subject": 2,
                                 "no_template": 0, "kept": 10}
        assert f["test"][r]["multi_answer"] == 1 and f["test"][r]["kept"] == 5
        assert len(ex[r]) == 2 and all(len(s) == 2 for s in ex[r])
    banned = {nm[0], nm[3], nm[4]}  # várias respostas, sujeito no teste da mesma relação e no da P50
    assert len(tr) == 18 and not any(x["subject"] in banned for x in tr)
    assert len(dv) == 6 and len(te) == 15
    used = {e["id"] for r in RELS for s in ex[r] for e in s}
    assert used.isdisjoint({x["id"] for x in dv}) and all(i.split("-")[1] == "dev" for i in used)
    for x in tr + dv + te:
        assert x["category"] in rs.CATEGORIES and x["known"] == (x["category"] != "Unknown")
        assert (x["p_sample"] is None) == (x["p_greedy"] > 0)
    assert counts["train"]["all"]["total"] == 18 and counts["test"]["all"]["total"] == 15
    assert sum(counts["train"]["all"][c] for c in rs.CATEGORIES) == 18
    # de novo: tudo vem do cache de blocos e sai idêntico (amostragem com semente fixa)
    before = {s: (out / f"{s}.jsonl").read_text() for s in rs.SPLITS}
    rs.main(args)
    assert {s: (out / f"{s}.jsonl").read_text() for s in rs.SPLITS} == before


# ----------------------------------------------------------------------------- ponta a ponta
def fake_data(d):
    """Saída de um prepare (sem modelo): treino com Known e Unknown, dev e teste categorizados."""
    d.mkdir(parents=True)
    nm = names()
    cats = ["HighlyKnown", "MaybeKnown", "WeaklyKnown", "Unknown"]
    rows = {s: [] for s in rs.SPLITS}
    for s, n, off in (("train", 16, 0), ("dev", 2, 40), ("test", 4, 60)):
        for r in RELS:
            for j in range(n):
                cat = cats[j % 4] if s != "train" else ("Unknown" if j % 2 else cats[j % 6 // 2])
                rows[s].append({"id": f"{r}-{s}-{j:05d}", "rel": r, "question": question(r, nm[(off + j * 3 + RELS.index(r)) % len(nm)]),
                                "answer": PLACES[(j + RELS.index(r)) % 10], "subject": "x", "p_greedy": 0.0,
                                "p_sample": 0.0, "category": cat, "known": cat != "Unknown"})
    for s in rs.SPLITS:
        rs.write_jsonl(d / f"{s}.jsonl", rows[s])
    (d / "meta.json").write_text(json.dumps({"model": "tiny"}))


def train_args(tiny, data, root, **kw):
    a = {"--model": tiny, "--data": str(data), "--frac-unknown": "0.5", "--seed": "3", "--n-train": "24",
         "--epochs": "6", "--batch": "4", "--lr": "1e-2", "--dense-until": "2", "--out-root": str(root),
         "--device": "cpu", "--eval-batch": "16", "--gen-batch": "16", **kw}
    return ["train"] + [str(x) for kv in a.items() for x in kv]


def preempt_at(step):
    def cb(s):
        if s == step:
            os.kill(os.getpid(), signal.SIGUSR1)  # o mesmo sinal que o executor manda
    return cb


def test_ponta_a_ponta_em_cpu_com_preempcao_e_retomada(tiny, tmp_path):
    fake_data(tmp_path / "data")
    rid = real_sft_id(tiny, 0.5, 3, 1e-2)
    a = rs.main(train_args(tiny, tmp_path / "data", tmp_path / "A"))  # sem interrupção
    assert a == tmp_path / "A" / rid
    for f in ("run.json", "eval.parquet", "per_example.npz", "train_log.jsonl", "DONE"):
        assert (a / f).exists(), f
    assert not (a / "state.pt").exists()

    # B: preempção no meio de uma época (passo 8) e no fim de outra (passo 12), depois termina
    root = tmp_path / "B"
    b = root / rid
    with pytest.raises(SystemExit) as e:
        rs.main(train_args(tiny, tmp_path / "data", root), on_step=preempt_at(8))
    assert e.value.code == rs.PREEMPTED and (b / "state.pt").exists() and not (b / "DONE").exists()
    st = torch.load(b / "state.pt", map_location="cpu", weights_only=False)
    assert (st["epoch"], st["i"], st["step"]) == (1, 2, 8)
    with pytest.raises(SystemExit) as e:
        rs.main(train_args(tiny, tmp_path / "data", root), on_step=preempt_at(12))
    assert e.value.code == rs.PREEMPTED
    st = torch.load(b / "state.pt", map_location="cpu", weights_only=False)
    assert (st["epoch"], st["i"], st["step"]) == (2, 0, 12)
    assert rs.main(train_args(tiny, tmp_path / "data", root)) == b
    assert (b / "DONE").exists() and not (b / "state.pt").exists()
    assert signal.getsignal(signal.SIGUSR1) is signal.SIG_DFL  # tratadores restaurados

    # a retomada é exata: as mesmas avaliações, por pergunta, e o mesmo log
    ea, eb = (pd.read_parquet(x / "eval.parquet") for x in (a, b))
    assert len(ea) == len(eb) and (ea[["epoca", "metrica", "grupo"]].values == eb[["epoca", "metrica", "grupo"]].values).all()
    np.testing.assert_allclose(ea["valor"], eb["valor"], rtol=0, atol=1e-6)
    pa, pb = (np.load(x / "per_example.npz") for x in (a, b))
    assert sorted(pa.files) == sorted(pb.files)
    for k in pa.files:
        if pa[k].dtype.kind in "fc":
            np.testing.assert_allclose(pa[k], pb[k], atol=1e-5)
        else:
            assert (pa[k] == pb[k]).all(), k
    la, lb = (rs.read_jsonl(x / "train_log.jsonl") for x in (a, b))
    assert [r["step"] for r in la] == [r["step"] for r in lb]
    np.testing.assert_allclose([r["loss"] for r in la], [r["loss"] for r in lb], atol=1e-6)

    # conteúdo: rótulos das avaliações, grupos, matriz por pergunta das Unknown
    assert sorted(ea["epoca"].unique()) == [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert {"train_K", "train_U", "test", "test_K", "test_U", "dev", "dev_K", "test:P19"} <= set(ea["grupo"])
    assert {"qa_em", "qa_perda", "qa_em_gen"} == set(ea["metrica"])
    assert set(ea["run_id"]) == {rid} and set(ea["fase"]) == {"real_sft"}
    info = json.loads((a / "run.json").read_text())
    assert info["n_train"] == 24 and info["n_U"] == 12 and info["steps_per_epoch"] == 6
    assert pa["em_U"].shape == (13, 12) and pa["ids_U"].shape == (12,) and pa["em_test"].shape == (13, 12)
    assert all(i.split("-")[1] == "train" for i in pa["ids_U"])
    s = rs.summarize(a)
    assert s["run_id"] == rid and s["done"] and s["T"] == 6.0 and s["n_U"] == 12
    assert s["max_K_fitted"] > 0 and s["max_U_fitted"] > 0  # o modelo minúsculo aprende alguma coisa
    assert s["t_val"] is not None

    # com DONE não faz nada; com outra configuração não retoma o estado de um run alheio
    assert rs.main(train_args(tiny, tmp_path / "data", root)) == b
    c = tmp_path / "C"
    with pytest.raises(SystemExit):
        rs.main(train_args(tiny, tmp_path / "data", c), on_step=preempt_at(3))
    with pytest.raises(SystemExit) as e:
        rs.main(train_args(tiny, tmp_path / "data", c, **{"--epochs": "7"}))
    assert e.value.code != rs.PREEMPTED


# ----------------------------------------------------------------------------- teste de remoção (F-B)
def test_ordem_depois_da_remocao_so_tem_known_e_mesmo_tamanho():
    known = np.array([0, 2, 5, 7, 9])
    o = rs.known_order(3, 4, known, 12)
    assert len(o) == 12 and set(o) <= set(known)
    assert np.bincount(o, minlength=10)[known].min() >= 2  # 12 posições, 5 Known: cada uma ao menos 2 vezes
    assert (o == rs.known_order(3, 4, known, 12)).all() and not (o == rs.known_order(3, 5, known, 12)).all()


def test_remocao_sft_tronco_igual_e_mesmos_passos(tiny, tmp_path):
    fake_data(tmp_path / "data")
    a = rs.main(train_args(tiny, tmp_path / "data", tmp_path / "A", **{"--epochs": "4"}))
    b = rs.main(train_args(tiny, tmp_path / "data", tmp_path / "B", **{"--epochs": "4", "--clean-from": "2"}))
    assert b.name == real_sft_id(tiny, 0.5, 3, 1e-2) + "_off2"
    info = json.loads((b / "run.json").read_text())
    assert info["args"]["clean_from"] == 2 and info["fingerprint"]["clean_from"] == 2
    la, lb = (rs.read_jsonl(x / "train_log.jsonl") for x in (a, b))
    assert [r["step"] for r in la] == [r["step"] for r in lb]  # mesmo número de passos
    ea, eb = (pd.read_parquet(x / "eval.parquet") for x in (a, b))
    tronco = lambda e: e[e.epoca <= 2].sort_values(["epoca", "metrica", "grupo"])["valor"].to_numpy()
    np.testing.assert_allclose(tronco(ea), tronco(eb), atol=1e-6)  # em CPU o tronco é idêntico
    depois = lambda e: e[(e.epoca > 2) & (e.metrica == "qa_perda") & (e.grupo == "train_U")]["valor"].to_numpy()
    assert not np.allclose(depois(ea), depois(eb))  # e depois da remoção os runs se separam
    assert rs.summarize(b)["clean_from"] == 2 and rs.summarize(a)["clean_from"] is None


def test_remocao_drop_so_tira_as_unknown(tiny, tmp_path):
    """Modo drop: o tronco é o mesmo e, depois da remoção, cada época passa uma vez só pelas Known."""
    fake_data(tmp_path / "data")
    a = rs.main(train_args(tiny, tmp_path / "data", tmp_path / "A", **{"--epochs": "4"}))
    c = rs.main(train_args(tiny, tmp_path / "data", tmp_path / "C",
                           **{"--epochs": "4", "--clean-from": "2", "--clean-mode": "drop"}))
    assert c.name == real_sft_id(tiny, 0.5, 3, 1e-2) + "_off2drop"
    info = json.loads((c / "run.json").read_text())
    assert info["fingerprint"]["clean_mode"] == "drop" and info["args"]["clean_mode"] == "drop"
    n_steps, n_k = info["steps_per_epoch"], info["n_K"]
    lc = rs.read_jsonl(c / "train_log.jsonl")
    assert lc[-1]["step"] == 2 * n_steps + 2 * -(-n_k // 4) < 4 * n_steps  # batch 4: menos passos depois da época 2
    ea, ec = (pd.read_parquet(x / "eval.parquet") for x in (a, c))
    tronco = lambda e: e[e.epoca <= 2].sort_values(["epoca", "metrica", "grupo"])["valor"].to_numpy()
    np.testing.assert_allclose(tronco(ea), tronco(ec), atol=1e-6)
    assert sorted(ec.epoca.unique())[-1] == 4.0  # as avaliações seguem em épocas
    assert rs.summarize(c)["clean_mode"] == "drop" and rs.summarize(a)["clean_mode"] is None


@pytest.mark.parametrize("kw", [{"--frac-unknown": "0", "--clean-from": "2"}, {"--clean-from": "6"},
                                {"--clean-from": "0"}, {"--clean-mode": "drop"}])
def test_remocao_sft_pede_unknown_e_epoca_valida(tiny, tmp_path, kw):
    with pytest.raises(SystemExit) as e:
        rs.main(train_args(tiny, tmp_path / "data", tmp_path / "A", **kw))
    assert e.value.code == 2


# ----------------------------------------------------------------------------- PopQA
POPQA_COLS = ["id", "subj", "prop", "obj", "subj_id", "prop_id", "question", "possible_answers"]
POPQA_Q = {"place of birth": "In what city was {} born?", "capital": "What is the capital of {}?",
           "color": "What color is {}?"}


def popqa_row(i, subj, sid, prop, obj, aliases=()):
    return {"id": str(i), "subj": subj, "prop": prop, "obj": obj, "subj_id": str(sid),
            "prop_id": str(list(POPQA_Q).index(prop)), "question": POPQA_Q[prop].format(subj),
            "possible_answers": json.dumps([obj, *aliases])}


def fake_popqa(path, n=30):
    """PopQA falso: 2 relações grandes que dividem sujeitos, uma pequena, um (sujeito, relação) com duas
    linhas, um homônimo (mesmo texto de pergunta, sujeitos diferentes) e uma resposta vazia."""
    rows, i = [], 0
    for j in range(n):
        for prop in ("place of birth", "capital"):
            if prop == "capital" and j % 3 == 0:
                continue  # nem todo sujeito tem as duas relações
            rows.append(popqa_row(i, f"Person {j}", 1000 + j, prop, PLACES[j % 10], aliases=[PLACES[j % 10].upper()]))
            i += 1
    rows.append(popqa_row(i, "Person 0", 1000, "place of birth", "Lima")); i += 1  # 2 linhas: saem as duas
    rows.append(popqa_row(i, "Person 1", 5001, "capital", "Oslo")); i += 1  # homônimo do Person 1 (sid 1001)
    rows.append(popqa_row(i, "Person 2", 1002, "color", "red")); i += 1  # relação pequena
    rows.append(popqa_row(i, "Nobody", 9999, "place of birth", " ")); i += 1  # sem resposta
    pd.DataFrame(rows, columns=POPQA_COLS).to_csv(path, sep="\t", index=False)
    return rows


def test_popqa_filtros_e_split_por_sujeito(tmp_path):
    fake_popqa(tmp_path / "p.tsv")
    out, st, rels = rs.load_popqa(tmp_path / "p.tsv", min_rows=10)
    assert rels == ["capital", "place_of_birth"] and st["relations_dropped"] == ["color"]
    assert st["no_answer"] == 1 and st["multi_answer"] == 2 and st["ambiguous_question"] == 2 and st["small_relation"] == 1
    items = [x for s in rs.SPLITS for r in rels for x in out[s][r]]
    assert len(items) == 30 + 20 - 1 - 1  # sai o Person 0 no local de nascimento e o Person 1 na capital
    split_of = {}
    for s in rs.SPLITS:
        for r in rels:
            for x in out[s][r]:
                assert split_of.setdefault(x["subject"], s) == s  # o mesmo sujeito num split só
                assert x["rel"] == r and x["aliases"][0] == x["answer"] and len(set(x["aliases"])) == len(x["aliases"])
    assert {x["subject"] for x in items if x["rel"] == "capital"}.isdisjoint({"Person 1"})
    assert all(rs.popqa_split(str(1000 + int(x["subject"].split()[1]))) == split_of[x["subject"]] for x in items)


def test_acerto_com_aliases():
    assert rs.golds({"answer": "Paris"}) == ["Paris"]
    x = {"answer": "Paris", "aliases": ["Paris", "City of Light"]}
    assert rs.golds(x) == ["Paris", "City of Light"]
    assert rs.is_correct_any(" the city of light.", rs.golds(x)) and not rs.is_correct_any("Lyon", rs.golds(x))
    assert rs.slick_from_predictions(rs.golds(x), ["City of Light"] * 3)["category"] == "HighlyKnown"
    assert rs.slick_from_predictions(rs.golds(x), ["Lyon"] * 3, ["Nice", "paris"])["category"] == "WeaklyKnown"
    assert rs.slick_from_predictions("Paris", ["Lyon"], ["Nice"])["category"] == "Unknown"  # string ainda vale


def test_n_train_automatico():
    pool = lambda nk, nu: [{"rel": r, "known": j < nk} for r in ("a", "b") for j in range(nk + nu)]
    assert rs.auto_n_train(pool(130, 500)) == 200  # 2 × 130 = 260, desce para o múltiplo de 100
    assert rs.auto_n_train(pool(3000, 9000)) == rs.N_TRAIN_MAX
    assert rs.auto_n_train(pool(130, 60), minimum=0) == 100  # teto das Unknown: 0,75·n ≤ 60, então n ≤ 80 por relação
    with pytest.raises(SystemExit):
        rs.auto_n_train(pool(50, 500))


def test_prepare_popqa_em_cpu(tiny, tmp_path):
    fake_popqa(tmp_path / "p.tsv", n=660)  # as duas relações passam do mínimo de 400 perguntas
    args = ["prepare", "--dataset", "popqa", "--model", tiny, "--out", str(tmp_path / "out"), "--file",
            str(tmp_path / "p.tsv"), "--sha256", "", "--n-ex", "2", "--k", "2", "--n-sample", "2",
            "--train-per-rel", "5", "--dev-per-rel", "2", "--test-per-rel", "3", "--gen-batch", "8", "--device", "cpu"]
    out = rs.main(args)
    meta = json.loads((out / "meta.json").read_text())
    assert meta["dataset"] == "popqa" and meta["templates"] is None and "tsv_sha256" in meta
    assert meta["relations"] == ["capital", "place_of_birth"] and meta["filtering"]["relations_dropped"] == ["color"]
    tr, dv, te = (rs.read_jsonl(out / f"{s}.jsonl") for s in rs.SPLITS)
    assert len(tr) == 10 and len(dv) == 4 and len(te) == 6
    assert {x["subject"] for x in tr}.isdisjoint({x["subject"] for x in te})
    for x in tr + dv + te:
        assert x["aliases"][0] == x["answer"] and x["category"] in rs.CATEGORIES
