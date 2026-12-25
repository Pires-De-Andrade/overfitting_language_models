"""Testes das garantias do mundo de dados que o experimento assume."""
import random

import pytest

from memgen import world

CFG = world.load_config("configs/world.yaml")
RES = world.load_resources("resources")


@pytest.fixture(scope="module")
def people():
    return world.make_people(CFG, RES, random.Random(CFG["seed"]))


def test_recursos_tem_tamanhos_do_zucchet():
    assert all(len(v) == 25 for v in RES["templates"].values())
    assert len(RES["first"]) == 900 and len(RES["last"]) == 1000
    assert len(RES["pools"]["university"]) == 200 and len(RES["pools"]["major"]) == 100


def test_populacao_nomes_unicos_e_divisoes(people):
    pc = CFG["people"]
    assert len(people) == pc["n_known"] + pc["n_unknown"]
    assert len({p["name"] for p in people}) == len(people)
    assert len(people[0]["name"].split()) >= 3  # primeiro + do meio + sobrenome
    for split, n in {**pc["known_splits"], **pc["unknown_splits"]}.items():
        assert sum(p["split"] == split for p in people) == n
    assert all((p["group"] == "K") == p["split"].startswith("K") for p in people)


def test_divisao_de_templates_por_pessoa(people):
    for p in people[:200]:
        for a in world.ATTRS:
            t = p["templates"][a]
            assert len(t["train"]) == 20 and len(t["heldout"]) == 5
            assert not set(t["train"]) & set(t["heldout"])


def test_mesma_seed_mesmo_mundo(people):
    again = world.make_people(CFG, RES, random.Random(CFG["seed"]))
    assert again == people


def test_biografia_tem_todos_os_fatos_e_varia(people):
    p = next(q for q in people if q["group"] == "K")
    b1 = world.render_bio(p, RES["templates"], random.Random(1))
    b2 = world.render_bio(p, RES["templates"], random.Random(2))
    assert b1.startswith("<bio> ")
    assert b1.count(p["name"]) == 6
    assert all(v in b1 for v in p["attrs"].values())
    assert b1 != b2  # o fato se repete, o texto não


def test_biografia_so_usa_templates_de_treino(people):
    p = people[0]
    rng = random.Random(0)
    heldout_sentences = {world.fill(RES["templates"][a][j], p["name"], p["attrs"][a])
                         for a in world.ATTRS for j in p["templates"][a]["heldout"]}
    for _ in range(200):
        assert not any(s in world.render_bio(p, RES["templates"], rng) for s in heldout_sentences)


def test_cloze_e_perguntas(people):
    p = people[0]
    items = world.cloze_items(p, RES["templates"], "heldout")
    assert len(items) == 6 * 5
    assert all(i["answer"] not in i["prompt"] for i in items)  # o prompt não entrega a resposta
    qa = world.qa_items(p)
    assert len(qa) == 6 and qa[1]["prompt"] == f"What is the birth city of {p['name']}? Answer:"
    assert qa[1]["answer"] == f" {p['attrs']['birth_place']}."


def test_dedup_remove_duplicatas_normalizadas():
    assert world.dedup(["Era uma vez.", "era  uma vez.", "Outra."]) == ["Era uma vez.", "Outra."]


def test_corpus_parquet_le_documentos_na_ordem_e_corta(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    raw = tmp_path / "raw" / "web"
    raw.mkdir(parents=True)
    docs = [f"documento {i}\nsegunda linha" for i in range(25)] + ["  ", None]
    pq.write_table(pa.table({"text": docs, "id": list(range(27))}), raw / "sample__a.parquet")
    cfg = {"paths": {"raw": str(tmp_path / "raw")},
           "corpus": {"name": "web", "url": "http://nao.usado", "files": ["sample/a.parquet"], "text_field": "text",
                      "max_docs": 10, "val_tokens": 1}}
    got, sec = world.read_corpus(cfg)
    assert got == docs[:10] and sec["val_tokens"] == 1
    cfg["corpus"].pop("max_docs")
    got, _ = world.read_corpus(cfg)
    assert got == docs[:25]  # sem vazios nem nulos


def test_sem_corpus_continua_no_tinystories(tmp_path, monkeypatch):
    p = tmp_path / "ts.txt"
    p.write_text("a<|endoftext|> b <|endoftext|><|endoftext|>c", encoding="utf-8")
    monkeypatch.setattr(world, "download_tinystories", lambda cfg: [p])
    got, sec = world.read_corpus({"tinystories": {"separator": "<|endoftext|>", "val_tokens": 7}})
    assert got == ["a", "b", "c"] and sec["val_tokens"] == 7


def test_ruido_embaralhado_varios_trechos_por_documento():
    docs = [[1] + list(range(100 * i, 100 * i + 100)) for i in range(3)]  # BOS + 100 tokens
    one = world.make_noise_shuffled(docs, 3, 32, seed=5)
    assert one.shape == (3, 32)
    many = world.make_noise_shuffled(docs, 7, 32, seed=5, per_doc=3)
    assert many.shape == (7, 32)
    assert [int(r.min()) // 100 for r in many] == [0, 0, 0, 1, 1, 1, 2]  # 3 trechos por documento, na ordem
    for r in many:
        assert len(set(r.tolist())) == 32  # trechos sem sobreposição e sem repetir token
    with pytest.raises(ValueError):
        world.make_noise_shuffled(docs, 4, 32, seed=5)
