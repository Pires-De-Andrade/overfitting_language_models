"""Testes do SFT: composição do conjunto, rótulos só na resposta e a medida de resposta plausível."""
import collections

import pytest
import sentencepiece as spm

from memgen import world
from memgen.evaluate import generated_text, is_plausible
from memgen.sft import collate, encode_items, load_qa, sft_items

QA = load_qa("data/world")
SP = spm.SentencePieceProcessor(model_file="data/world/tokenizer.model")
POOLS = world.load_resources("resources")["pools"]


@pytest.mark.parametrize("frac", [0, 0.25, 0.5, 0.75])
def test_conjunto_tem_4800_perguntas_e_fracao_exata_por_atributo(frac):
    items = sft_items(QA, frac)
    assert len(items) == 4800 and len({(q["person"], q["attr"]) for q in items}) == 4800
    per = collections.Counter((q["attr"], q["split"]) for q in items)
    for a in world.ATTRS:
        assert per[(a, "U_train")] == round(frac * 800) and per[(a, "K_train")] == 800 - round(frac * 800)
    assert {q["split"] for q in items} <= {"K_train", "U_train"}  # nunca K_val, K_final ou U_test


def test_fracoes_aninhadas():
    key = lambda f: {(q["person"], q["attr"]) for q in sft_items(QA, f) if q["split"] == "U_train"}
    assert key(0.25) < key(0.5) < key(0.75)
    assert len(key(0.75)) == 3600  # todas as 600 pessoas de U_train × 6


def test_perda_so_nos_tokens_da_resposta():
    enc = encode_items(SP, sft_items(QA, 0.5)[:4])
    x, y = collate(enc, "cpu")
    for r, (s, k) in enumerate(enc):
        lab = y[r][y[r] != -100].tolist()
        assert lab == s[-k:]
        assert SP.decode(lab) == SP.decode(s[-k:]) and SP.decode(lab).endswith(".")


def test_resposta_plausivel():
    assert is_plausible(" Madrid. blah", "birth_place", POOLS)
    assert is_plausible(" U.S. Bancorp.", "company", POOLS)  # ponto dentro do nome
    assert not is_plausible(" U.S.", "company", POOLS)
    assert is_plausible(" March 03, 1950.", "birth_date", POOLS)
    assert not is_plausible(" March 3, 1950.", "birth_date", POOLS)
    assert not is_plausible(" Madrid", "birth_place", POOLS)  # sem o ponto que fecha a resposta


def test_texto_gerado_mantem_o_espaco_inicial():
    p = [SP.bos_id()] + SP.encode("Where was Ann born? Answer:")
    g = SP.encode("Where was Ann born? Answer: Madrid.")[len(p) - 1:]
    assert generated_text(SP, p, g) == " Madrid."
    assert is_plausible(generated_text(SP, p, g), "birth_place", POOLS)
