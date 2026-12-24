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


def robust_id(size: str, subset: int, E: int, lr: float, seed: int, noise_type: str = "none", rho: float = 0.0,
              doses=(), off_from: float | None = None, tag: str = "") -> str:
    """Pré-treino da v2 (plano main track): tamanho, dados, ruído (tipo, ρ em %, doses) e remoção."""
    nz = "clean" if noise_type == "none" or not rho else f"{noise_type}_r{round(rho * 100, 4):g}_d{'-'.join(map(str, doses))}"
    rid = f"pt2_{size}_{int(subset) // 1_000_000}M_E{E}_lr{lr:g}_{nz}_s{seed}"
    rid += f"_off{off_from:g}" if off_from is not None else ""
    return rid + (f"_{tag}" if tag else "")


def grok_id(wd: float, frac: float, seed: int, noise: float = 0.0, epochs: int = GROK_EPOCHS) -> str:
    rid = f"grok_wd{wd:g}_frac{round(frac * 100)}_s{seed}"
    rid += f"_noise{round(noise * 100)}" if noise else ""
    return rid + (f"_ep{epochs}" if epochs != GROK_EPOCHS else "")


POSITIVE_EPOCHS = 100  # orçamento padrão do controle positivo (CIFAR-10 ruidoso); outro entra no nome como _ep<N>


def positive_id(noise: float, seed: int, epochs: int = POSITIVE_EPOCHS, clean_from: int | None = None) -> str:
    """Controle positivo (Exp. E): o nível de ruído (em %) sempre entra no nome, inclusive o 0. Um ramo com
    os ruidosos removidos a partir da época k (teste de remoção) leva o sufixo _off<k>."""
    rid = f"pos_noise{round(noise * 100, 2):g}_s{seed}"
    rid += f"_ep{epochs}" if epochs != POSITIVE_EPOCHS else ""
    return rid + (f"_off{clean_from}" if clean_from is not None else "")


def real_sft_id(model: str, frac: float, seed: int, lr: float, tag: str = "") -> str:
    """SFT real (Exp. F, EntityQuestions). Do modelo entra só o último pedaço do nome no Hub (ou da
    pasta), em minúsculas: Qwen/Qwen2.5-0.5B, fração 0,5, seed 2 e LR 1e-5 dão
    rsft_qwen2.5-0.5b_f50_lr1e-05_s2."""
    m = "".join(c if c.isalnum() or c in ".-" else "-" for c in model.rstrip("/").split("/")[-1].lower())
    rid = f"rsft_{m}_f{round(frac * 100)}_lr{lr:g}_s{seed}"
    return rid + (f"_{tag}" if tag else "")
