"""Planejador da v2 (docs/plano_main_track.md): escreve as tarefas na fila do cluster DGX.

Cada tarefa é um JSON em shared/queue/tasks, executado por slurm/dgx/worker.py em qualquer nó com
/raid/$USER. A ordem de prioridade segue a ordem de corte do plano, e os experimentos confirmatórios
(A, B, C e D) só ficam elegíveis com o pré-registro público:
  gate "prereg"    prereg/OSF_URL com o link do OSF (hipóteses, regras, ε; docs/preregistro_v2.md)
  gate "prereg_D"  prereg/OSF_URL_D com o link do OSF das previsões de d* (escritas por fit-dose-law)

Etapas:
  S0  testes (pytest no nó, com GPU)
  P   pilotos com as seeds 0 e 1: P_A (ruído: cabe no orçamento?) e P_LR (LR por tamanho, Exp. C)
  A   fração de ruído (causal): 3 tipos × ρ × d × seeds 2-6
  B   remoção contrafactual: ramos sem ruído a partir das épocas 2, 4 e 8 de runs do A
  C   escada de tamanho e de dados (LR de cada tamanho escolhido pela regra do piloto)
  D   lei de dose: ajuste no C, previsão de d* registrada, e as 2 condições de teste
  E   controle positivo (CIFAR-10 com rótulos ruidosos)
  EB  teste de remoção do B no controle positivo (adicional, fora do pré-registro)
  PX  piloto de LR estendido: 2× e 4× o maior LR da grade (exploratório; não muda o LR do C)
  CX  parte do C com o melhor LR do PX (exploratório: a lei de dose depende do LR?)
  FB  teste de remoção no SFT real: as Unknown saem do treino a partir da época k (exploratório)
  W   A1, A3 e B1 com texto da web (FineWeb-Edu) no lugar do TinyStories (exploratório)
  F   Pythia e SFT real
  F2  F e F-B com um segundo modelo, de outra família (SmolLM2-1.7B; exploratório)
  FI  F e F-B com a versão de chat do modelo do F (Qwen2.5-0.5B-Instruct; exploratório)
  FL  F e F-B com um modelo 6x maior da mesma família (Qwen2.5-3B; exploratório)
  FP  Pythia 2.8B e 6.9B (exploratório)
  FQ  F e F-B com outro conjunto de perguntas: PopQA no lugar do EntityQuestions (exploratório)
  FBD controle do F-B: só tira as Unknown, sem completar a época com Known (exploratório)

Uso (CPU, de qualquer nó):
  python -m memgen.plan_v2 init            S0, P, A, B (e limpeza dos estados do B)
  python -m memgen.plan_v2 stage-C         depois do P_LR: escolhe os LRs e cria C, fit-D e D
  python -m memgen.plan_v2 extra E F       E e F (quando os módulos existem)
  python -m memgen.plan_v2 extra E-B       remoção no CIFAR-10 ruidoso (ramos sem ruído das épocas 2, 4 e 8)
  python -m memgen.plan_v2 extra P-LRx     piloto de LR estendido acima da grade (exploratório)
  python -m memgen.plan_v2 extra C-LRx     parte do C com o melhor LR do PX (exploratório)
  python -m memgen.plan_v2 extra F-B       remoção das Unknown no SFT real (exploratório)
  python -m memgen.plan_v2 extra W         mundo com texto da web e o núcleo do A e do B nele (exploratório)
  python -m memgen.plan_v2 extra FI FL F-pythia-big   modelo de chat, modelo maior e Pythia maior (exploratório)
  python -m memgen.plan_v2 extra FQ        PopQA no SFT real (exploratório)
  python -m memgen.plan_v2 extra B-X       o B1 com 85M e com os ruídos shuffled e bios (exploratório)
  python -m memgen.plan_v2 extra F-BD      controle do F-B com a mesma dose de Known (exploratório)
  python -m memgen.plan_v2 status          resumo da fila por etapa
  python -m memgen.plan_v2 retry <prefixo>  devolve à fila as tarefas que falharam
  python -m memgen.plan_v2 cleanup-states <run_dir>   (tarefa do nó) apaga os estados de um run
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from memgen.names import robust_id

REPO = Path(__file__).resolve().parents[2]
SHARED = REPO / "shared"
Q = SHARED / "queue"
TASKS = Q / "tasks"
RESULTS = SHARED / "results"

# ----------------------------------------------------------------------------- desenho
BASE = dict(size="25M", subset=5_000_000, E=8, lr=8e-4)   # o modelo, os dados e o LR da v1
SEEDS = (2, 3, 4, 5, 6)                                   # 0 e 1 continuam reservadas ao piloto
PILOT_SEEDS = (0, 1)
EPOCHS_A = 60                                             # o orçamento da v1
EPOCHS_C = 30                                             # plano, seção 2.C: t_val ~ época 9
NOISE_TYPES = ("tokens", "shuffled", "bios")
RHOS_A = (0.003, 0.01, 0.03, 0.10, 0.30)
DOSES_A = (1, 4, 16)
RHOS_A_OTHER, DOSES_A_OTHER = (0.01, 0.10, 0.30), (1, 16)  # tipos 2 e 3: grade menor
B_SOURCES = [(r, d) for r in (0.01, 0.10) for d in (1, 16)]
B_BRANCH = (2, 4, 8)                                      # ~0,25, 0,5 e 1 × t_val da v1 (8,75)
RHO_C, DOSES_C = 0.01, (1, 2, 4, 16)
SIZES_C = ("6M", "25M", "85M", "300M")
DATA_C = (5_000_000, 20_000_000, 80_000_000)
D_TEST = [("25M", 40_000_000), ("150M", 20_000_000)]      # fora do ajuste da lei de dose
LR_GRID = {"6M": (7e-4, 1.4e-3, 2.8e-3), "25M": (4e-4, 8e-4, 1.6e-3), "85M": (2.5e-4, 5e-4, 1e-3),
           "150M": (2.5e-4, 5e-4, 1e-3), "300M": (2e-4, 4e-4, 8e-4)}  # ~1/d_model, passos de 2×
LR_EXT = (2, 4)                                           # piloto estendido: múltiplos do maior LR da grade
C_LRX = {"25M": 6.4e-3, "85M": 4e-3, "300M": 1.6e-3}       # melhor PPL mínima média do PX (grade + extensão)
WEB_CFG = "configs/pretrain_web.yaml"                     # Exp. W: o mesmo pré-treino com texto da web
W_RHOS, W_DOSES, W_BRANCH, W_B_RHO = (0.10, 0.30), (1, 16), (4,), 0.10
BX_BRANCH = 4                                             # o ramo primário do B (~0,5 × t_val)
BX_85M = [(r, d) for r in (0.01, 0.10) for d in (1, 16)]   # as fontes do B, com 85M
BX_KINDS, BX_RHO, BX_DOSES = ("shuffled", "bios"), 0.10, (1, 16)  # os outros ruídos do A, com 25M
C_LRX_DATA = {"25M": (5_000_000, 20_000_000), "85M": (5_000_000, 20_000_000), "300M": (5_000_000,)}
LR_TOL = 0.02                                             # regra da v1: maior LR a 2% da melhor PPL
MEM_GB = {"6M": 8, "25M": 14, "85M": 32, "150M": 34, "300M": 40}
MICRO = {"300M": 64}
EXCLUSIVE = {"150M", "300M"}
PRIO = {"S0": 1000, "P": 500, "E": 400, "A": 300, "B": 250, "C": 200, "D": 150, "F": 100}


# ----------------------------------------------------------------------------- tarefas
def write_task(t: dict, force: bool = False) -> bool:
    TASKS.mkdir(parents=True, exist_ok=True)
    p = TASKS / f"{t['id']}.json"
    if p.exists() and not force:
        return False
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(t, indent=1))
    tmp.rename(p)
    return True


def pt_task(tid: str, stage: str, root: str, size: str, subset: int, E: int, lr: float, seed: int, epochs: int,
            noise: str = "none", rho: float = 0.0, doses=(1,), off_from: float | None = None,
            init_state: str | None = None, save_state_at=(), deps=(), gate: str | None = None,
            affinity: str | None = None, order: int = 0, config: str | None = None) -> dict:
    args = ["--size", size, "--subset", subset, "--E", E, "--lr", lr, "--seed", seed, "--epochs", epochs,
            "--no-canaries", "--compile", "--eval-inline", "--cloze", "lite", "--bios-val", "--out-root", root]
    if config:
        args += ["--config", config]
    if noise != "none":
        args += ["--noise", noise, "--rho", rho, "--doses", *doses]
    if off_from is not None:
        args += ["--noise-off-from", off_from]
    if init_state:
        args += ["--init-state", init_state]
    if save_state_at:
        args += ["--save-state-at", *save_state_at]
    if size in MICRO:
        args += ["--micro-batch", MICRO[size]]
    rid = robust_id(size, subset, E, lr, seed, noise, rho, doses, off_from)
    return {"id": tid, "stage": stage, "module": "memgen.pretrain", "args": args, "run_dir": f"{root}/{rid}",
            "mem_gb": MEM_GB[size], "exclusive": size in EXCLUSIVE, "deps": list(deps), "gate": gate,
            "affinity": affinity, "priority": PRIO[stage[0]], "order": order, "retries": 1}


def rho_tag(rho: float) -> str:
    return f"{round(rho * 100, 4):g}"


def a_id(kind: str, rho: float, doses, seed: int) -> str:
    return "A_clean_s%d" % seed if not rho else f"A_{kind}_r{rho_tag(rho)}_d{'-'.join(map(str, doses))}_s{seed}"


def plan_init() -> list[dict]:
    T = []
    T.append({"id": "S0_pytest", "stage": "S0", "module": "pytest",
              "args": ["-q", "-x", "-p", "no:cacheprovider", str(REPO / "tests")],
              "run_dir": None, "mem_gb": 16, "deps": [], "priority": PRIO["S0"], "retries": 0})
    S0 = ["S0_pytest"]
    b = BASE
    # P_A: o ruído é ajustável no orçamento? (decide se 60 épocas bastam; nada muda nas regras)
    for i, kind in enumerate(NOISE_TYPES):
        for rho, doses in ((0.01, (1,)), (0.01, (16,)), (0.30, (1,))):
            for s in PILOT_SEEDS:
                T.append(pt_task(f"P_A_{kind}_r{rho_tag(rho)}_d{doses[0]}_s{s}", "P", "runs/v2/pilotA",
                                 b["size"], b["subset"], b["E"], b["lr"], s, EPOCHS_A, kind, rho, doses, deps=S0,
                                 order=i - 100))
    # P_LR: 3 LRs × 2 seeds por tamanho, 5M, ruído do C
    for size, grid in LR_GRID.items():
        for lr in grid:
            for s in PILOT_SEEDS:
                T.append(pt_task(f"P_LR_{size}_lr{lr:g}_s{s}", "P", "runs/v2/pilotLR", size, 5_000_000, b["E"], lr, s,
                                 EPOCHS_C, "tokens", RHO_C, DOSES_C, deps=S0, order=-MEM_GB[size]))
    lr_ids = [t["id"] for t in T if t["id"].startswith("P_LR_")]
    T.append({"id": "P_stage_C", "stage": "P", "module": "memgen.plan_v2", "args": ["stage-C"], "run_dir": None,
              "mem_gb": 0, "deps": lr_ids, "priority": PRIO["P"], "retries": 1})
    # A: fração de ruído, seeds 2-6 (as seeds primeiro: se o tempo acabar, todas as condições têm algumas)
    for s in SEEDS:
        T.append(pt_task(a_id("tokens", 0, (), s), "A", "runs/v2/A", b["size"], b["subset"], b["E"], b["lr"], s,
                         EPOCHS_A, gate="prereg", deps=S0, order=s * 100))
        for kind in NOISE_TYPES:
            rhos, doses_l = (RHOS_A, DOSES_A) if kind == "tokens" else (RHOS_A_OTHER, DOSES_A_OTHER)
            for rho in rhos:
                for d in doses_l:
                    src = kind == "tokens" and (rho, d) in B_SOURCES
                    T.append(pt_task(a_id(kind, rho, (d,), s), "A", "runs/v2/A", b["size"], b["subset"], b["E"],
                                     b["lr"], s, EPOCHS_A, kind, rho, (d,), save_state_at=B_BRANCH if src else (),
                                     gate="prereg", deps=S0, order=s * 100 + (0 if src else 1)))
    # B: ramos sem ruído (mesmo nó da origem, que guardou os estados)
    for s in SEEDS:
        for rho, d in B_SOURCES:
            src_id = a_id("tokens", rho, (d,), s)
            src = next(t for t in T if t["id"] == src_id)
            branches = []
            for eb in B_BRANCH:
                tid = f"B_r{rho_tag(rho)}_d{d}_off{eb}_s{s}"
                state = f"{src['run_dir']}/states/ep{eb:06.2f}.pt"
                T.append(pt_task(tid, "B", "runs/v2/B", b["size"], b["subset"], b["E"], b["lr"], s, EPOCHS_A,
                                 "tokens", rho, (d,), off_from=eb, init_state=state, deps=[src_id], gate="prereg",
                                 affinity=src_id, order=s * 100))
                branches.append(tid)
            T.append({"id": f"B_cleanup_{src_id}", "stage": "B", "module": "memgen.plan_v2",
                      "args": ["cleanup-states", src["run_dir"]], "run_dir": None, "mem_gb": 0, "deps": branches,
                      "affinity": src_id, "priority": PRIO["B"] - 1, "retries": 1})
    return T


# ----------------------------------------------------------------------------- pilotos → C e D
def ppl_min(run_dir: Path) -> float | None:
    p = run_dir / "eval.parquet"
    if not p.exists():
        return None
    ev = pd.read_parquet(p)
    v = ev[(ev.metrica == "val_loss") & (ev.grupo == "all")].valor.to_numpy()
    return float(np.exp(v.min())) if len(v) and np.isfinite(v).all() else math.inf


def rule_lr(ppl: dict[float, list[float]]) -> tuple[float | None, dict]:
    """Regra da v1 (pré-registro, P1), agora com a média de 2 seeds: o maior LR cuja PPL mínima média
    fica a até 2% da melhor. Runs divergentes (PPL infinita) contam como PPL infinita."""
    means = {lr: float(np.mean(v)) for lr, v in ppl.items() if v}
    ok = {lr: m for lr, m in means.items() if math.isfinite(m)}
    if not ok:
        return None, {"medias": means}
    best = min(ok.values())
    lr = max(l for l, m in ok.items() if m <= best * (1 + LR_TOL))
    grid = sorted(ppl)
    return lr, {"medias": means, "melhor": best, "na_borda": lr in (grid[0], grid[-1])}


def lr_choices() -> dict:
    out = {}
    for size, grid in LR_GRID.items():
        ppl = {}
        for lr in grid:
            vals = []
            for s in PILOT_SEEDS:
                rid = robust_id(size, 5_000_000, BASE["E"], lr, s, "tokens", RHO_C, DOSES_C)
                v = ppl_min(RESULTS / "runs/v2/pilotLR" / rid)
                if v is not None:
                    vals.append(v)
            ppl[lr] = vals
        lr, ev = rule_lr(ppl)
        out[size] = {"lr": lr, **ev}
    return out


def plan_stage_c() -> list[dict]:
    ch = lr_choices()
    (RESULTS / "pilot").mkdir(parents=True, exist_ok=True)
    (RESULTS / "pilot" / "lr_por_tamanho.json").write_text(json.dumps(ch, indent=1))
    T = []
    c_ids = []
    for size in SIZES_C:
        lr = ch[size]["lr"]
        if lr is None:
            print(f"sem LR para {size}: C desse tamanho não entra", file=sys.stderr)
            continue
        for N in DATA_C:
            for s in SEEDS:
                tid = f"C_{size}_{N // 1_000_000}M_s{s}"
                cost = {"6M": 1, "25M": 4, "85M": 14, "300M": 50}[size] * N / 5e6
                T.append(pt_task(tid, "C", "runs/v2/C", size, N, BASE["E"], lr, s, EPOCHS_C, "tokens", RHO_C,
                                 DOSES_C, gate="prereg", order=int(-cost * 10) + s))
                c_ids.append(tid)
    T.append({"id": "D_fit", "stage": "D", "module": "memgen.analysis_v2", "args": ["fit-dose-law"], "run_dir": None,
              "mem_gb": 0, "deps": c_ids, "gate": "prereg", "priority": PRIO["D"], "retries": 1})
    for size, N in D_TEST:
        lr = ch[size]["lr"]
        if lr is None:
            continue
        for s in SEEDS:
            T.append(pt_task(f"D_{size}_{N // 1_000_000}M_s{s}", "D", "runs/v2/D", size, N, BASE["E"], lr, s,
                             EPOCHS_C, "tokens", RHO_C, DOSES_C, deps=["D_fit"], gate="prereg_D", order=s))
    return T


# ----------------------------------------------------------------------------- E e F
def plan_extra(which: set[str]) -> list[dict]:
    T = []
    if "E" in which:
        for noise in (0.0, 0.2, 0.4):
            for s in SEEDS:
                from memgen.names import positive_id
                T.append({"id": f"E_noise{round(noise * 100)}_s{s}", "stage": "E", "module": "memgen.positive_control",
                          "args": ["--noise", noise, "--seed", s, "--out-root", "runs/v2/E"],
                          "run_dir": f"runs/v2/E/{positive_id(noise, s, 100)}", "mem_gb": 10, "deps": ["S0_pytest"],
                          "priority": PRIO["E"], "order": s, "retries": 1})
    if "E-B" in which:  # adicional: o teste do B onde se sabe que o ruído causa a degradação; compara com o E
        from memgen.names import positive_id
        for noise in (0.2, 0.4):
            for eb in B_BRANCH:
                for s in SEEDS:
                    T.append({"id": f"EB_noise{round(noise * 100)}_off{eb}_s{s}", "stage": "EB",
                              "module": "memgen.positive_control",
                              "args": ["--noise", noise, "--seed", s, "--clean-from", eb, "--out-root", "runs/v2/E_B"],
                              "run_dir": f"runs/v2/E_B/{positive_id(noise, s, 100, eb)}", "mem_gb": 10,
                              "deps": ["S0_pytest"], "priority": PRIO["E"], "order": s, "retries": 1})
    if "P-LRx" in which:  # exploratório: o LR escolhido ficou na borda da grade em todos os tamanhos
        for size, grid in LR_GRID.items():
            for k in LR_EXT:
                lr = round(grid[-1] * k, 10)
                for s in PILOT_SEEDS:
                    t = pt_task(f"PX_LR_{size}_lr{lr:g}_s{s}", "P", "runs/v2/pilotLR_ext", size, 5_000_000, BASE["E"],
                                lr, s, EPOCHS_C, "tokens", RHO_C, DOSES_C, deps=["S0_pytest"], order=-MEM_GB[size])
                    t.update(stage="PX", priority=PRIO["C"] + 10)  # logo antes do C, para a resposta vir cedo
                    T.append(t)
    if "C-LRx" in which:  # exploratório: o C com o melhor LR do PX, nas células baratas da grade
        for size, lr in C_LRX.items():
            for N in C_LRX_DATA[size]:
                for s in SEEDS:
                    cost = {"25M": 4, "85M": 14, "300M": 50}[size] * N / 5e6
                    t = pt_task(f"CX_{size}_{N // 1_000_000}M_s{s}", "C", "runs/v2/C_lrx", size, N, BASE["E"], lr, s,
                                EPOCHS_C, "tokens", RHO_C, DOSES_C, deps=["S0_pytest"], order=int(-cost * 10) + s)
                    t.update(stage="CX", priority=PRIO["D"] - 10)  # abaixo do D, para não atrasá-lo
                    T.append(t)
    if "B-X" in which:  # exploratório: o B1 (remoção na época 4) com 85M e com os ruídos shuffled e bios
        lr85 = lr_choices()["85M"]["lr"]  # o LR do 85M pela regra registrada (o mesmo do C)
        specs = [("B85", "85M", "tokens", r, d, lr85, PRIO["D"] - 4) for r, d in BX_85M]
        specs += [("BT", BASE["size"], k, BX_RHO, d, BASE["lr"], PRIO["D"] - 5) for k in BX_KINDS for d in BX_DOSES]
        for s in SEEDS:
            for tag, size, kind, rho, d, lr, prio in specs:
                tid = f"{tag}_{kind}_r{rho_tag(rho)}_d{d}_s{s}"
                t = pt_task(tid, "A", f"runs/v2/{tag}_A", size, BASE["subset"], BASE["E"], lr, s, EPOCHS_A, kind,
                            rho, (d,), save_state_at=(BX_BRANCH,), deps=["S0_pytest"], order=s * 100)
                t.update(stage=tag, priority=prio)
                bt = pt_task(f"{tag}_B_{kind}_r{rho_tag(rho)}_d{d}_off{BX_BRANCH}_s{s}", "B", f"runs/v2/{tag}_B",
                             size, BASE["subset"], BASE["E"], lr, s, EPOCHS_A, kind, rho, (d,), off_from=BX_BRANCH,
                             init_state=f"{t['run_dir']}/states/ep{BX_BRANCH:06.2f}.pt", deps=[tid], affinity=tid,
                             order=s * 100)
                bt.update(stage=tag, priority=prio + 1)  # o ramo antes de novas fontes: libera o estado mais cedo
                T += [t, bt, {"id": f"{tag}_cleanup_{tid}", "stage": tag, "module": "memgen.plan_v2",
                              "args": ["cleanup-states", t["run_dir"]], "run_dir": None, "mem_gb": 0,
                              "deps": [bt["id"]], "affinity": tid, "priority": prio, "retries": 1}]
    if "W" in which:  # exploratório: o núcleo do A e do B com texto da web, mesmo modelo, LR e tokenizador
        prio = PRIO["D"] - 6
        T.append({"id": "W_world", "stage": "W", "module": "memgen.world", "args": ["configs/world_web.yaml"],
                  "run_dir": None, "mem_gb": 0, "deps": ["S0_pytest"], "priority": prio, "retries": 1})
        b = BASE
        for s in SEEDS:
            runs = [(f"W_clean_s{s}", "none", 0.0, (1,))]
            runs += [(f"W_tokens_r{rho_tag(r)}_d{d}_s{s}", "tokens", r, (d,)) for r in W_RHOS for d in W_DOSES]
            for tid, kind, rho, doses in runs:
                src = kind == "tokens" and math.isclose(rho, W_B_RHO)
                t = pt_task(tid, "A", "runs/v2/W_A", b["size"], b["subset"], b["E"], b["lr"], s, EPOCHS_A, kind, rho,
                            doses, save_state_at=W_BRANCH if src else (), deps=["W_world"], affinity="W_world",
                            order=s * 100 + (0 if src else 1), config=WEB_CFG)
                t.update(stage="W", priority=prio)
                T.append(t)
                if not src:
                    continue
                branches = []
                for eb in W_BRANCH:
                    bt = pt_task(f"W_B_r{rho_tag(rho)}_d{doses[0]}_off{eb}_s{s}", "B", "runs/v2/W_B", b["size"],
                                 b["subset"], b["E"], b["lr"], s, EPOCHS_A, "tokens", rho, doses, off_from=eb,
                                 init_state=f"{t['run_dir']}/states/ep{eb:06.2f}.pt", deps=[tid], affinity=tid,
                                 order=s * 100, config=WEB_CFG)
                    bt.update(stage="W", priority=prio)
                    T.append(bt)
                    branches.append(bt["id"])
                T.append({"id": f"W_cleanup_{tid}", "stage": "W", "module": "memgen.plan_v2",
                          "args": ["cleanup-states", t["run_dir"]], "run_dir": None, "mem_gb": 0, "deps": branches,
                          "affinity": tid, "priority": prio - 1, "retries": 1})
    if "F2" in which:  # exploratório: o F com um segundo modelo; o LR sai do piloto pela mesma regra do F
        prio = PRIO["F"] + 20
        T.append({"id": "F2_prepare", "stage": "F2", "module": "memgen.real_sft",
                  "args": ["prepare", "--model", F2_MODEL, "--out", "data/real_sft"],
                  "run_dir": f"data/real_sft/{F2_MODEL.replace('/', '__')}", "mem_gb": F2_MEM, "deps": ["S0_pytest"],
                  "priority": prio, "retries": 2})
        for lr in F_LRS:
            t = _rsft_task(0.5, PILOT_SEEDS[0], lr, "F2P", root="runs/v2/F2", model=F2_MODEL, prepare="F2_prepare",
                           mem_gb=F2_MEM, state_every=50)
            t.update(stage="F2", priority=prio)
            T.append(t)
    if "F2-main" in which:  # plan_v2 extra F2-main <lr>: grade do F e ramos do F-B (k = 2) com o segundo modelo
        lr = float(next(x for x in which if x[0].isdigit()))
        prio = PRIO["F"] + 20
        for f in F_FRACS:
            for s in SEEDS:
                t = _rsft_task(f, s, lr, "F2", root="runs/v2/F2", model=F2_MODEL, prepare="F2_prepare",
                               mem_gb=F2_MEM, state_every=50)
                t.update(priority=prio)
                T.append(t)
        for f in F2_FRACS_B:
            for s in SEEDS:
                t = _rsft_task(f, s, lr, "F2B", clean_from=F_B_OFF[1], root="runs/v2/F2_B", model=F2_MODEL,
                               prepare="F2_prepare", mem_gb=F2_MEM)
                t.update(stage="F2", priority=prio - 1)
                T.append(t)
    if "FI" in which:  # exploratório: o F e o F-B com a versão de chat do mesmo modelo (LR do F; desvios, 25/12)
        T += _rsft_family("FI", FI_MODEL, F_FRACS, SEEDS, prepare_mem=16, mem_gb=20, prio=PRIO["D"] - 7)
    if "FL" in which:  # exploratório: o F e o F-B com um modelo 6x maior da mesma família (desvios, 25/12)
        T += _rsft_family("FL", FL_MODEL, FL_FRACS, FL_SEEDS, prepare_mem=30, mem_gb=FL_MEM, prio=PRIO["D"] - 7,
                          prepare_prio=PRIO["D"] - 4)
    if "FQ" in which:  # exploratório: o F e o F-B com outro conjunto de perguntas (PopQA), mesmo modelo e LR do F
        T += _rsft_family("FQ", F_MODEL, F_FRACS, SEEDS, prepare_mem=16, mem_gb=20, prio=PRIO["D"] - 8,
                          data="data/real_sft_popqa", prep_extra=("--dataset", "popqa"), train_extra=("--n-train", 0))
    if "F-BD" in which:  # controle do F-B: só tira as Unknown, sem completar a época com Known (desvios, 25/12)
        for f in (0.5, 0.75):
            for s in SEEDS:
                t = _rsft_task(f, s, F_LR_MAIN, "FBD", clean_from=F_B_OFF[1], root="runs/v2/F_BD", drop=True)
                t.update(priority=PRIO["D"] - 2)
                T.append(t)
    if "F-pythia-big" in which:  # exploratório: o α do Pythia em 2.8B e 6.9B (um checkpoint baixado por vez)
        for i, (size, mem) in enumerate(PYTHIA_BIG):
            T.append({"id": f"F_pythia_{size}", "stage": "FP", "module": "memgen.pythia_memo",
                      "args": ["run", "--model", size, "--out-root", "runs/v2/F"], "run_dir": f"runs/v2/F/pythia_{size}",
                      "mem_gb": mem, "deps": ["F_pythia_prepare"], "affinity": "F_pythia_prepare",
                      "priority": PRIO["D"] - 9, "order": i, "retries": 2})
    if "F" in which:  # SFT real (Gekhman): prepara os dados e roda o piloto de LR
        T.append({"id": "F_rsft_prepare", "stage": "F", "module": "memgen.real_sft",
                  "args": ["prepare", "--model", F_MODEL, "--out", "data/real_sft"],
                  "run_dir": f"data/real_sft/{F_MODEL.replace('/', '__')}", "mem_gb": 16, "deps": ["S0_pytest"],
                  "priority": PRIO["P"], "retries": 2})
        for lr in F_LRS:
            T.append(_rsft_task(0.5, PILOT_SEEDS[0], lr, "P"))
        # Pythia: tempo de memorização x duplicatas no Pile (amostra montada em CPU, checkpoints na GPU)
        T.append({"id": "F_pythia_prepare", "stage": "F", "module": "memgen.pythia_memo", "args": ["prepare"],
                  "run_dir": "data/pythia", "mem_gb": 0, "deps": ["S0_pytest"], "priority": PRIO["F"], "retries": 2})
        for i, (size, mem) in enumerate((("1.4b", 20), ("1b", 16), ("410m", 10), ("160m", 8))):
            T.append({"id": f"F_pythia_{size}", "stage": "F", "module": "memgen.pythia_memo",
                      "args": ["run", "--model", size, "--out-root", "runs/v2/F"], "run_dir": f"runs/v2/F/pythia_{size}",
                      "mem_gb": mem, "deps": ["F_pythia_prepare"], "affinity": "F_pythia_prepare",
                      "priority": PRIO["F"], "order": i, "retries": 2})
    if "F-main" in which:  # grade principal, com o LR escolhido no piloto: plan_v2 extra F-main <lr>
        lr = float(next(x for x in which if x[0].isdigit()))
        T += [_rsft_task(f, s, lr, "F") for f in F_FRACS for s in SEEDS]
    if "F-B" in which:  # exploratório: as Unknown saem do treino a partir da época k (teste de remoção num LM)
        for k in F_B_OFF:
            for f in F_FRACS[1:]:
                for s in SEEDS:
                    t = _rsft_task(f, s, F_LR_MAIN, "F", clean_from=k, root="runs/v2/F_B")
                    t.update(id=f"FB_{t['id'].removeprefix('F_')}", stage="FB", priority=PRIO["D"] - 5)
                    T.append(t)
    return T


F_MODEL = "Qwen/Qwen2.5-0.5B"
F_FRACS = (0.0, 0.25, 0.5, 0.75)
F_LRS = (1e-5, 3e-5)
F2_MODEL = "HuggingFaceTB/SmolLM2-1.7B"                   # F2: segundo modelo, de outra família (Llama)
F2_MEM, F2_FRACS_B = 40, (0.5, 0.75)
F_LR_MAIN = 1e-5                                           # o escolhido pela regra do piloto (desvios, 24/12)
F_B_OFF = (1, 2, 4)                                        # épocas da remoção no F-B; a 2 é a primária
FI_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"                    # FI: versão de chat do modelo do F
FL_MODEL = "Qwen/Qwen2.5-3B"                               # FL: 6x maior, mesma família do F
FL_MEM, FL_SEEDS, FL_FRACS = 64, (2, 3, 4), (0.0, 0.5, 0.75)
PYTHIA_BIG = (("6.9b", 50), ("2.8b", 30))


def _rsft_family(stage: str, model: str, fracs, seeds, *, prepare_mem: int, mem_gb: int, prio: int,
                 prepare_prio: int | None = None, data: str = "data/real_sft", prep_extra=(), train_extra=()) -> list[dict]:
    """Prepare (SliCK) do modelo, a grade do F com o LR do F e os ramos do F-B (k primário) em 50% e 75%.
    Sem piloto de LR: a regra do F escolhe o menor LR com mais de 50% das Unknown ajustadas em 50 épocas,
    e isso é conferido nos runs de 50% da própria grade (se falhar, a grade é refeita com 3e-5)."""
    prep = f"{stage}_prepare"
    T = [{"id": prep, "stage": stage, "module": "memgen.real_sft",
          "args": ["prepare", "--model", model, "--out", data, *prep_extra],
          "run_dir": f"{data}/{model.replace('/', '__')}", "mem_gb": prepare_mem, "deps": ["S0_pytest"],
          "priority": prepare_prio or prio, "retries": 2}]
    for f in fracs:
        for s in seeds:
            t = _rsft_task(f, s, F_LR_MAIN, stage, root=f"runs/v2/{stage}", model=model, prepare=prep,
                           mem_gb=mem_gb, state_every=50, data=data, extra=train_extra)
            t.update(priority=prio)
            T.append(t)
    for f in (0.5, 0.75):
        for s in seeds:
            t = _rsft_task(f, s, F_LR_MAIN, f"{stage}B", clean_from=F_B_OFF[1], root=f"runs/v2/{stage}_B", model=model,
                           prepare=prep, mem_gb=mem_gb, data=data, extra=train_extra)
            t.update(stage=stage, priority=prio - 1)
            T.append(t)
    return T


def _rsft_task(frac: float, seed: int, lr: float, stage: str, clean_from: int | None = None,
               root: str = "runs/v2/F", model: str = F_MODEL, prepare: str = "F_rsft_prepare", mem_gb: int = 20,
               state_every: int | None = None, data: str = "data/real_sft", extra=(), drop: bool = False) -> dict:
    from memgen.names import real_sft_id
    rid = real_sft_id(model, frac, seed, lr, f"off{clean_from}{'drop' if drop else ''}" if clean_from is not None else "")
    extra = [*extra, *(["--clean-mode", "drop"] if drop else [])]
    extra = [*extra, *(["--clean-from", clean_from] if clean_from is not None else [])]
    se = state_every or (5 if clean_from is None else 50)
    return {"id": f"{stage}_{rid}", "stage": stage, "module": "memgen.real_sft",
            "args": ["train", "--model", model, "--data", data, "--frac-unknown", frac, "--seed", seed,
                     "--lr", lr, "--state-every", se, "--out-root", root, *extra],
            "run_dir": f"{root}/{rid}", "mem_gb": mem_gb, "deps": [prepare], "affinity": prepare,
            "priority": PRIO.get(stage, PRIO["F"]), "order": seed, "retries": 2}


# ----------------------------------------------------------------------------- utilidades
def cleanup_states(run_dir: str) -> None:
    d = Path(run_dir) / "states"
    if d.exists():
        n = len(list(d.glob("*.pt")))
        shutil.rmtree(d)
        print(f"{n} estados apagados de {run_dir}")


def status() -> pd.DataFrame:
    tasks = [json.loads(p.read_text()) for p in TASKS.glob("*.json")]
    done = {p.stem for p in (Q / "done").glob("*.json")}
    failed = {p.stem for p in (Q / "failed").glob("*.json")}
    claimed = {p.name for p in (Q / "claims").iterdir()} if (Q / "claims").exists() else set()
    gates = {"prereg": (REPO / "prereg" / "OSF_URL").exists(), "prereg_D": (REPO / "prereg" / "OSF_URL_D").exists()}
    rows = []
    for t in tasks:
        st = ("feita" if t["id"] in done else "falhou" if t["id"] in failed else "rodando" if t["id"] in claimed
              else "travada" if t.get("gate") and not gates.get(t["gate"]) else
              "esperando dep." if not all(d in done for d in t.get("deps", [])) else "na fila")
        rows.append({"etapa": t.get("stage", "?"), "estado": st})
    df = pd.DataFrame(rows)
    return df.pivot_table(index="etapa", columns="estado", aggfunc="size", fill_value=0) if len(df) else df


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["init", "stage-C", "extra", "status", "cleanup-states", "retry"])
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--force", action="store_true", help="reescreve tarefas que já existem")
    a = ap.parse_args(argv)
    if a.cmd == "status":
        print(status().to_string())
        return
    if a.cmd == "cleanup-states":
        cleanup_states(a.rest[0])
        return
    if a.cmd == "retry":  # devolve à fila tarefas que falharam (ids ou prefixos)
        for p in (Q / "failed").glob("*.json"):
            if any(p.stem.startswith(x) for x in a.rest):
                p.unlink(); (Q / "attempts" / p.stem).unlink(missing_ok=True)
                print("de volta à fila:", p.stem)
        return
    T = {"init": plan_init, "stage-C": plan_stage_c}.get(a.cmd, lambda: plan_extra(set(a.rest)))()
    n = sum(write_task(t, a.force) for t in T)
    print(f"{n} tarefas novas ({len(T) - n} já existiam). Por etapa: {dict(Counter(t['stage'] for t in T))}")


if __name__ == "__main__":
    main()
