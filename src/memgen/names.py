"""Nomes das pastas dos runs: a única definição.

O treino usa esses nomes para criar a pasta, o executor (pipeline) para saber se o run já
terminou, e a grade e a análise para encontrá-lo depois. Por isso existe uma função por fase,
e todos os módulos chamam esta mesma função em vez de montar o nome por conta própria.
"""

GROK_EPOCHS = 50_000  # orçamento padrão do grokking; outro orçamento entra no nome como _ep<N>


def pretrain_id(subset: int, reg: str, E: int, lr: float, seed: int, canaries: bool = True, tag: str = "") -> str:
    rid = f"pt_{int(subset) // 1_000_000}M_{reg}_E{E}_lr{lr:g}_s{seed}"
    rid += "" if canaries else "_nocan"
    return rid + (f"_{tag}" if tag else "")


def ckpt_label(ckpt: str) -> str:
    """'t_val' → 'tval', 'last' → 'last', um rótulo de época como '12.00' → 'ep12.00'."""
    return "tval" if ckpt == "t_val" else ("last" if ckpt == "last" else f"ep{ckpt}")


def sft_id(frac: float, ckpt: str, lr: float, source: str, tag: str = "") -> str:
    """`source` é o nome da pasta do pré-treino de origem."""
    rid = f"sft_f{round(frac * 100)}_{ckpt_label(ckpt)}_lr{lr:g}_from_{source}"
    return rid + (f"_{tag}" if tag else "")


def grok_id(wd: float, frac: float, seed: int, noise: float = 0.0, epochs: int = GROK_EPOCHS) -> str:
    rid = f"grok_wd{wd:g}_frac{round(frac * 100)}_s{seed}"
    rid += f"_noise{round(noise * 100)}" if noise else ""
    return rid + (f"_ep{epochs}" if epochs != GROK_EPOCHS else "")
