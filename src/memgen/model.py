"""O modelo: GPT-NeoX (a arquitetura do Pythia), no tamanho do Zucchet et al. (~25M sem embeddings).

Escolhas (pré-registro, seção 6; planejamento, seção 2):
  - MLP comum com GELU (não GatedMLP): Physics 3.3 mostra que o GatedMLP prejudica fatos vistos
    ~100 vezes; Zucchet, Pythia e o TinyStories original usam MLP comum.
  - RoPE em 25% das dimensões de cada cabeça (rotary_pct = 0,25, valor do Pythia).
  - Residual sequencial (use_parallel_residual = False), embeddings de entrada e saída separados.
"""
from __future__ import annotations

import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM


# Escada de tamanhos da v2 (Exp. C e D). Parâmetros sem embeddings ≈ 12 · n_layer · d_model².
# 25M é o modelo da v1; 85M é o "modelo maior" dos testes extras; 150M fica fora do ajuste da lei de
# dose (Exp. D, previsão fora da amostra). Cabeças de dimensão 48 a 64, rotary em 25% delas.
SIZES = {
    "6M": dict(n_layer=6, d_model=288, n_head=6, d_mlp=1152),
    "25M": dict(n_layer=8, d_model=512, n_head=8, d_mlp=2048),
    "85M": dict(n_layer=12, d_model=768, n_head=12, d_mlp=3072),
    "150M": dict(n_layer=16, d_model=896, n_head=14, d_mlp=3584),
    "300M": dict(n_layer=24, d_model=1024, n_head=16, d_mlp=4096),
}


def make_config(vocab_size: int = 4096, bos_id: int = 1, eos_id: int = 2, dropout: float = 0.0,
                n_layer: int = 8, d_model: int = 512, n_head: int = 8, d_mlp: int = 2048,
                seq_len: int = 512) -> GPTNeoXConfig:
    return GPTNeoXConfig(
        vocab_size=vocab_size, hidden_size=d_model, num_hidden_layers=n_layer, num_attention_heads=n_head,
        intermediate_size=d_mlp, hidden_act="gelu", max_position_embeddings=seq_len,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25},
        use_parallel_residual=False, tie_word_embeddings=False,
        attention_dropout=dropout, hidden_dropout=dropout,
        bos_token_id=bos_id, eos_token_id=eos_id, use_cache=False,
    )


def make_model(cfg: GPTNeoXConfig, seed: int) -> GPTNeoXForCausalLM:
    torch.manual_seed(seed)  # a seed do run define a inicialização (e, em data.py, a ordem dos dados)
    return GPTNeoXForCausalLM._from_config(cfg, attn_implementation="sdpa")


def count_params(model: torch.nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    emb = model.gpt_neox.embed_in.weight.numel() + model.lm_head.weight.numel()
    return {"total": total, "non_embedding": total - emb}
