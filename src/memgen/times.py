"""Os tempos t_val e t_mem e a razão r = log10(t_mem / t_val) (pré-registro, seção 3.2).

Recebem uma curva (épocas, valores) já lida do eval.parquet. Quando o evento não acontece no
orçamento, devolvem None (run censurado: conta, aparece como "> T" e fica fora da média).
"""
from __future__ import annotations

import math

import numpy as np


def t_val_up2(epochs, val, strip: float = 1.0) -> float | None:
    """UP₂ de Prechelt (1998) em faixas de `strip` épocas, refinado pelas avaliações densas.

    1. Olha a validação só nos fins de faixa (épocas 1, 2, 3, ...).
    2. s = primeiro fim de faixa em que a validação subiu em 2 faixas seguidas:
       val(s) > val(s-1) > val(s-2).
    3. t_val = a avaliação (todas, incluindo as de 1/4 de época) com a menor validação até s.
    """
    e, v = np.asarray(epochs, float), np.asarray(val, float)
    ends = [x for x in np.arange(strip, e.max() + 1e-9, strip) if np.isclose(e, x).any()]
    vend = [v[np.isclose(e, x)][0] for x in ends]
    for j in range(2, len(ends)):
        if vend[j] > vend[j - 1] > vend[j - 2]:
            s = ends[j]
            sel = (e > 0) & (e <= s + 1e-9)
            return float(e[sel][np.argmin(v[sel])])
    return None


def t_val_min(epochs, val) -> float | None:
    """Sensibilidade: mínimo global da validação (Nakkiran et al.). None se o mínimo é o último ponto."""
    e, v = np.asarray(epochs, float), np.asarray(val, float)
    i = int(np.argmin(v))
    return None if i == len(e) - 1 else float(e[i])


def t_first_above(epochs, frac, threshold: float = 0.5) -> float | None:
    """Primeira avaliação com fração > limiar (t_mem com canários; t_K com o cloze de K)."""
    e, f = np.asarray(epochs, float), np.asarray(frac, float)
    hit = np.where(f > threshold)[0]
    return float(e[hit[0]]) if len(hit) else None


def ratio(t_mem: float | None, t_val: float | None) -> float | None:
    if t_mem is None or t_val is None:
        return None
    return math.log10(t_mem / t_val)
