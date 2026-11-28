"""Testes da avaliação: o atalho do EM bate com a geração de verdade, e os tempos seguem a definição."""
import numpy as np
import pytest
import torch

from memgen import times
from memgen.evaluate import answer_scores, greedy_generate
from memgen.model import make_config, make_model

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="precisa de GPU")


@cuda
def test_em_numa_passada_igual_a_geracao_gulosa():
    """Com a resposta certa = o que o próprio modelo gera, o EM tem que dar 1; trocando um token, 0."""
    torch.manual_seed(0)
    m = make_model(make_config(), seed=0).cuda().eval()
    rng = np.random.default_rng(0)
    prompts = [rng.integers(3, 4096, size=rng.integers(5, 30)).tolist() for _ in range(40)]
    k = [int(rng.integers(1, 8)) for _ in prompts]
    torch.backends.cuda.matmul.allow_tf32 = False
    gen = greedy_generate(m, prompts, k, batch=1, amp=False)
    seqs = [p + g for p, (g, _) in zip(prompts, gen)]
    em, _ = answer_scores(m, seqs, k, batch=16, amp=False)
    assert em.all()
    wrong = [s[:-1] + [(s[-1] + 1) % 4096] for s in seqs]
    em2, _ = answer_scores(m, wrong, k, batch=16, amp=False)
    assert not em2.any()


def test_up2_para_depois_de_duas_subidas_e_pega_o_minimo_denso():
    e = [0.25, 0.5, 0.75, 1, 2, 3, 4, 5, 6, 7]
    v = [9.0, 8.0, 7.5, 7.0, 6.0, 5.9, 6.1, 5.8, 6.0, 6.2]  # sobe em 4 (uma vez só), depois 6 e 7
    assert times.t_val_up2(e, v) == 5.0  # s = 7; mínimo até 7 está na época 5
    e2 = [0.25, 0.5, 1, 2, 3, 4]
    v2 = [5.0, 4.0, 4.2, 4.5, 4.8, 5.0]  # o mínimo denso (0,5) fica antes do primeiro fim de faixa
    assert times.t_val_up2(e2, v2) == 0.5
    assert times.t_val_up2([1, 2, 3], [3.0, 2.0, 1.0]) is None  # nunca sobe: censurado


def test_t_mem_e_razao():
    assert times.t_first_above([1, 2, 3], [0.1, 0.5, 0.9]) == 3  # "> 50%", não ">= 50%"
    assert times.t_first_above([1, 2], [0.1, 0.2]) is None
    assert times.ratio(10, 10) == 0 and times.ratio(None, 3) is None


def test_grokking_ruido_so_nos_pares_marcados_e_sempre_errado():
    from memgen.grokking import P, make_data
    tr, ytr, ytrue, noisy, va, yva = make_data(0.3, seed=0, noise=0.1)
    assert abs(noisy.float().mean().item() - 0.1) < 1e-3
    assert (ytr[noisy] != ytrue[noisy]).all() and (ytr[~noisy] == ytrue[~noisy]).all()
    assert len(tr) + len(va) == P * P
    tr0, *_ = make_data(0.3, seed=0, noise=0.0)
    assert (tr0 == tr).all()  # o ruído não muda a divisão treino/validação
