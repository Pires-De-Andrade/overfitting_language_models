"""Executor do piloto (P0–P6) com as regras de decisão do pré-registro (seção 5) embutidas.

As regras são funções puras (resumos → decisão), testadas com dados inventados antes de o
piloto rodar. O executor só treina, avalia, aplica as regras e escreve as decisões com a
evidência em runs/pilot/decisoes.json e runs/pilot/decisoes.md (a tabela da seção 7).
Nenhuma escolha é feita à mão. Se um critério do Portão 1 falha, o executor para e escreve
o que o pré-registro manda fazer.

Uso (pode ser interrompido e chamado de novo; o que já terminou é pulado):
    python -m memgen.pilot
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from memgen import pipeline as pl

SUBSET, REG, SEED, SEED_B = 5_000_000, "sem", 0, 1
LRS = (2e-4, 4e-4, 8e-4)
E_P1, ES_P2 = 2, (1, 4, 8, 16)  # Portão 1 falhou em E (E=4: 76,3%); pré-registro: subir E
GROK_SEEDS = (100, 101, 102)   # piloto do grokking: seeds próprias, fora dos testes (2, 3, 4)
GROK_WDS = (1.0, 0.3, 0.1)
SFT_LR, SFT_LR_B = 3e-5, 1e-4
OUT = Path("runs/pilot")


# ----------------------------------------------------------------------------- regras (puras)
def rule_lr(s: dict[float, dict], tol: float = 0.02) -> tuple[float | None, str]:
    """Elegíveis: sem NaN/inf e PPL mínima a no máximo 2% da melhor. Entre eles, o MAIOR LR."""
    ok = {lr: x for lr, x in s.items() if not x["diverged"]}
    if not ok:
        return None, "todos os LRs divergiram"
    best = min(x["ppl_min"] for x in ok.values())
    elig = sorted(lr for lr, x in ok.items() if x["ppl_min"] <= best * (1 + tol))
    ev = "; ".join(f"{lr:g}: PPLmin {x['ppl_min']:.3f}{' (divergiu)' if x['diverged'] else ''}" for lr, x in sorted(s.items()))
    return elig[-1], f"{ev}; melhor {best:.3f}, limite +{tol:.0%} → elegíveis {[f'{l:g}' for l in elig]}"


def rule_E(kext: dict[int, float], thr: float = 0.8) -> tuple[int | None, str]:
    """O MENOR E com 'K extraível' ≥ 80% no último checkpoint."""
    ev = "; ".join(f"E={e}: {k:.1%}" for e, k in sorted(kext.items()))
    ok = [e for e, k in sorted(kext.items()) if k >= thr]
    return (ok[0] if ok else None), ev


def rule_primary(s: dict) -> tuple[str | None, str]:
    """Duplicação 1 se > 50% ajustados até a época 60; senão 4; senão 16."""
    ev = "; ".join(f"{l}: máx {s.get(f'max_{l}', float('nan')):.1%}" for l in ("dup1", "dup4", "dup16"))
    for lvl in ("dup1", "dup4", "dup16"):
        if s.get(f"t_mem_{lvl}_0.5") is not None:
            return lvl, ev
    return None, ev


def rule_harmless(ppl_s0: float, ppl_s1: float, ppl_nocan: float) -> tuple[bool, str]:
    d_can, d_seed = abs(ppl_nocan - ppl_s0), abs(ppl_s1 - ppl_s0)
    return d_can <= d_seed, f"|sem canários − seed 0| = {d_can:.3f}; |seed 1 − seed 0| = {d_seed:.3f}"


def rule_val_rises(t5: float | None, t20: float | None) -> tuple[bool, str]:
    if t5 is not None and t20 is not None:
        return True, f"UP₂ encontrou t_val: 5M em {t5:g}, 20M em {t20:g}"
    if t5 is not None:
        return False, "só o 20M não sobe → pré-registro: a H1 usa 1M e 5M"
    return False, "o 5M não sobe → pré-registro: usar o subconjunto de 1M"


def rule_warmup(times_: dict[str, float | None], warmup_epoch: float) -> tuple[bool, str]:
    early = {k: v for k, v in times_.items() if v is not None and v <= warmup_epoch}
    ev = f"aquecimento termina na época {warmup_epoch:.2f}; " + ", ".join(f"{k} = {v}" for k, v in times_.items())
    return not early, ev + (f" → antes do fim: {list(early)}" if early else "")


def rule_sft_lr(max_U_at_3e5: float) -> tuple[float, str]:
    ev = f"EM máxima em U_train (perguntas do SFT) com LR 3e-5: {max_U_at_3e5:.1%}"
    return (SFT_LR if max_U_at_3e5 > 0.5 else SFT_LR_B), ev


def rule_grok_budget(t_val_wd03: list[float | None]) -> tuple[int, str]:
    ev = "WD 0,3: " + ", ".join("não fez grokking" if t is None else f"val ≥ 99% na época {t:g}" for t in t_val_wd03)
    return (50_000 if all(t is not None for t in t_val_wd03) else 100_000), ev


# ----------------------------------------------------------------------------- executor
class Decisions:
    def __init__(self, path: Path):
        self.path = path
        self.d = json.loads(path.read_text()) if path.exists() else {}

    def set(self, key: str, value, evidence: str, ok: bool = True):
        self.d[key] = {"valor": value, "evidencia": evidence, "ok": ok, "quando": time.strftime("%Y-%m-%d %H:%M")}
        self.path.write_text(json.dumps(self.d, indent=2, ensure_ascii=False))
        self.write_md()

    def write_md(self):
        rows = ["| Escolha | Valor | Evidência | Situação |", "|---|---|---|---|"]
        rows += [f"| {k} | {v['valor']} | {v['evidencia']} | {'ok' if v['ok'] else '**FALHOU**'} |" for k, v in self.d.items()]
        (self.path.parent / "decisoes.md").write_text("\n".join(rows) + "\n")


class GateFailed(SystemExit):
    pass


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "pilot.log", "a")
    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()
    D = Decisions(OUT / "decisoes.json")
    def gate(key, ok, value, ev):
        D.set(key, value, ev, ok)
        log(f"{key}: {value} ({ev})")
        if not ok:
            log(f"PORTÃO 1 FALHOU em '{key}'. Seguir o que o pré-registro manda e chamar o piloto de novo.")
            raise GateFailed(1)

    # P0 — fumaça de ponta a ponta (pré-treino curto, avaliação, SFT curto, grokking curto)
    p0 = pl.pretrain(SUBSET, REG, E_P1, 4e-4, SEED, epochs=10, tag="p0", log=log)
    pl.sft(p0, "last", 0.5, SFT_LR, epochs=2, tag="p0", log=log)
    pl.grok(1.0, 0.3, GROK_SEEDS[0], epochs=1000, log=log)
    D.set("P0 fumaça", "ok", "pré-treino 10 ép. + avaliação + SFT 2 ép. + grokking 1k ép. rodaram")

    # P1 — LR
    s1 = {lr: pl.summarize_pretrain(pl.pretrain(SUBSET, REG, E_P1, lr, SEED, log=log)) for lr in LRS}
    lr, ev = rule_lr(s1)
    gate("LR", lr is not None, lr, ev)

    # P2 — exposições (E = 2 já veio do P1)
    runs = {E_P1: pl.pretrain_dir(SUBSET, REG, E_P1, lr, SEED)}
    runs |= {e: pl.pretrain(SUBSET, REG, e, lr, SEED, log=log) for e in ES_P2}
    sE = {e: pl.summarize_pretrain(d) for e, d in runs.items()}
    E, ev = rule_E({e: s["k_extraivel_last"] for e, s in sE.items()})
    gate("E", E is not None, E, ev + ("" if E else " → pré-registro: subir E; em último caso, subconjunto de 1M"))
    main_run, sm = runs[E], sE[E]

    # P3 — controles
    s_nocan = pl.summarize_pretrain(pl.pretrain(SUBSET, REG, E, lr, SEED, canaries=False, log=log))
    s_seed1 = pl.summarize_pretrain(pl.pretrain(SUBSET, REG, E, lr, SEED_B, log=log))
    s_20m = pl.summarize_pretrain(pl.pretrain(20_000_000, REG, E, lr, SEED, log=log))
    ok, ev = rule_harmless(sm["ppl_min"], s_seed1["ppl_min"], s_nocan["ppl_min"])
    gate("Canários inofensivos", ok, ok, ev + ("" if ok else " → pré-registro: reduzir a duplicação 16 para 50 canários e repetir"))
    ok, ev = rule_val_rises(sm["t_val"], s_20m["t_val"])
    gate("Validação sobe", ok, ok, ev)

    # P4 — canário primário (do run escolhido)
    prim, ev = rule_primary(sm)
    gate("Canário primário", prim is not None, prim, ev)
    ok, ev = rule_warmup({"t_val 5M": sm["t_val"], "t_mem 5M": sm[f"t_mem_{prim}_0.5"],
                          "t_val 20M": s_20m["t_val"]}, sm["warmup_epoch"])
    gate("Aquecimento não distorce", ok, ok, ev + ("" if ok else " → pré-registro: rever o aquecimento antes da grade"))

    # P5 — SFT a partir do último checkpoint do run escolhido
    pl.sft(main_run, "last", 0.0, SFT_LR, log=log)
    s5 = pl.summarize_sft(pl.sft(main_run, "last", 0.5, SFT_LR, log=log))
    sft_lr, ev = rule_sft_lr(s5["max_U"])
    if sft_lr != SFT_LR:
        s5 = pl.summarize_sft(pl.sft(main_run, "last", 0.5, sft_lr, log=log))
        ok = s5["max_U"] > 0.5
        ev += f"; com LR {sft_lr:g}: {s5['max_U']:.1%}"
        gate("LR do SFT", ok, sft_lr, ev)
    else:
        D.set("LR do SFT", sft_lr, ev)
    D.set("SFT: pico em K_val", s5["kval_has_peak"],
          f"EM máx. em K_val {s5['kval_max']:.1%} na época {s5['t_val']:g}; no fim {s5['kval_last']:.1%}",
          ok=s5["kval_has_peak"])

    # P6 — grokking
    keys = [(wd, sd) for wd in GROK_WDS for sd in GROK_SEEDS]
    pl.grok_many([dict(wd=wd, frac=0.3, seed=sd) for wd, sd in keys] + [dict(wd=1.0, frac=0.3, seed=GROK_SEEDS[0], noise=0.1)],
                 log=log)
    g = {(wd, sd): pl.summarize_grok(pl.grok(wd, 0.3, sd, log=log)) for wd, sd in keys}
    budget, ev = rule_grok_budget([g[(0.3, sd)]["t_val"] for sd in GROK_SEEDS])
    D.set("Orçamento do grokking", budget, ev)
    gn = pl.summarize_grok(pl.grok(1.0, 0.3, GROK_SEEDS[0], noise=0.1, log=log))
    D.set("Grokking com ruído", gn["t_val"] is not None,
          f"WD 1: val ≥ 99% em {gn['t_val']}; pares ruidosos > 50% ajustados em {gn.get('t_mem_ruido')}",
          ok=gn["t_val"] is not None)

    # disco: os runs do piloto ficam só com os checkpoints que podem ser usados depois
    for d in Path("runs/pretrain").glob("pt_*"):
        if (d / "DONE").exists():
            s = pl.summarize_pretrain(d)
            pl.prune(d, {s["t_val"], s["t_val_min"], *[v for k, v in s.items() if k.startswith("t_mem")]}, log)
    log("PILOTO CONCLUÍDO. Decisões em runs/pilot/decisoes.md → copiar para a seção 7 do pré-registro e congelar.")


if __name__ == "__main__":
    main()
