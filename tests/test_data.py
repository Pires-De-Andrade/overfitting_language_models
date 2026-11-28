"""Testes da montagem das épocas e do modelo (o que o desenho assume do treino)."""
import numpy as np
import pytest

from memgen.data import PretrainData
from memgen.model import count_params, make_config, make_model
from memgen.pretrain import checkpoint_steps


@pytest.fixture(scope="module")
def data():
    return PretrainData("data/world", "resources", 1_000_000, bios_per_person=1)


@pytest.fixture(scope="module")
def ep0(data):
    return data.epoch(seed=2, epoch=0)


def _canary_hits(data, windows):
    """Quantas janelas começam com [BOS] + cada canário."""
    head = windows[:, 1:1 + data.canaries.shape[1]]
    starts_bos = windows[:, 0] == data.bos
    keys = {c.tobytes(): i for i, c in enumerate(data.canaries)}
    hits = np.zeros(len(data.canaries), dtype=int)
    for w in np.where(starts_bos)[0]:
        i = keys.get(head[w].tobytes())
        if i is not None:
            hits[i] += 1
    return hits


def test_canarios_na_duplicacao_exata_e_fantasmas_ausentes(data, ep0):
    hits = _canary_hits(data, ep0)
    assert (hits == data.levels).all()  # 1, 4 ou 16 cópias por época; fantasmas (nível 0) nunca


def test_canario_nunca_aparece_fora_da_posicao_0(data, ep0):
    # procura o início de cada canário em qualquer posição > 0 do fluxo
    flat = ep0[:, 1:].ravel()
    firsts = {tuple(c[:4]) for c in data.canaries}
    idx = np.where(np.isin(flat[:-3], [c[0] for c in data.canaries]))[0]
    inside = sum(tuple(flat[i:i + 4]) in firsts for i in idx)
    n_copies = int(data.levels.sum())
    assert inside == n_copies  # só as cópias da posição 1 da janela (logo após o BOS)


def test_epoca_deterministica_e_diferente_entre_epocas(data, ep0):
    assert np.array_equal(ep0, data.epoch(seed=2, epoch=0))
    assert not np.array_equal(ep0[:50], data.epoch(seed=2, epoch=1)[:50])
    assert not np.array_equal(ep0[:50], data.epoch(seed=3, epoch=0)[:50])


def test_tokens_da_epoca_cobrem_historias_e_biografias(data, ep0):
    s = data.stats(seed=2)
    n_bio = len(data.known) * data.E
    n_seen = (ep0 == data.sp.piece_to_id("<bio>")).sum()
    assert n_bio - 1 <= n_seen <= n_bio  # cada biografia uma vez (a sobra do fim pode cortar uma)
    # só a sobra do fim do fluxo (< 512 tokens) fica de fora
    canary_tok = s["canary_windows"] * (1 + data.canaries.shape[1])
    assert 0 <= s["story_tokens"] + s["bio_tokens"] - (ep0.size - canary_tok) < 512


def test_modelo_tem_25M_parametros_sem_embeddings():
    m = make_model(make_config(), seed=0)
    n = count_params(m)["non_embedding"]
    assert 25_000_000 < n < 25_500_000
    assert m.config.rope_parameters["partial_rotary_factor"] == 0.25 and not m.config.use_parallel_residual


def test_agenda_de_checkpoints():
    ck = {"dense_until_epoch": 10, "per_epoch_dense": 4}
    assert list(checkpoint_steps(81, 0, ck).values()) == [0.25, 0.5, 0.75, 1.0]
    assert checkpoint_steps(81, 12, ck) == {81: 13.0}
