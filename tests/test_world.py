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
