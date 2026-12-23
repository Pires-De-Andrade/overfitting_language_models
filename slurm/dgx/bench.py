"""Vazão do pré-treino por tamanho e configuração (tarefa curta na fila, com GPU).

Mede tokens/s de treino puro (sem avaliação nem montagem de época), memória de pico e quebras de
grafo do torch.compile, para escolher a configuração dos modelos grandes do Exp. C.
Uso: python slurm/dgx/bench.py 300M [85M ...]
"""
from __future__ import annotations

import json
import sys
import time

import torch

from memgen.model import SIZES, make_config, make_model
from memgen.pretrain import make_optimizer


def bench(size: str, compile_: bool, micro: int | None, steps: int = 25, B: int = 128, L: int = 512) -> dict:
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    torch.backends.cuda.matmul.allow_tf32 = True
    model = make_model(make_config(**SIZES[size]), 0).cuda()
    opt = make_optimizer(model, 1e-4, 0.0, (0.9, 0.95))
    fwd = torch.compile(model) if compile_ else model
    x = torch.randint(5, 4000, (B, L), device="cuda")
    mb = micro or B

    def step():
        for j in range(0, B, mb):
            xb = x[j:j + mb]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = fwd(input_ids=xb, labels=xb).loss * (len(xb) / B)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)

    for _ in range(3):
        step()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(steps):
        step()
    torch.cuda.synchronize(); dt = time.time() - t0
    tok_s = steps * B * L / dt
    n = sum(p.numel() for p in model.parameters())
    out = {"size": size, "compile": compile_, "micro": micro, "tok_s": round(tok_s), "s_por_passo": round(dt / steps, 3),
           "mem_pico_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
           "mfu_h100": round(6 * n * tok_s / 989e12, 3)}
    del model, opt, fwd
    return out


if __name__ == "__main__":
    res = []
    for size in sys.argv[1:] or ["300M"]:
        for compile_, micro in ((True, 64), (True, None), (False, 64), (True, 32)):
            try:
                r = bench(size, compile_, micro)
            except torch.OutOfMemoryError:
                r = {"size": size, "compile": compile_, "micro": micro, "erro": "OOM"}
            print(json.dumps(r), flush=True)
            res.append(r)
    if True:
        import torch._dynamo as dynamo
        m = make_model(make_config(**SIZES[sys.argv[1] if len(sys.argv) > 1 else "300M"]), 0).cuda()
        x = torch.randint(5, 4000, (8, 512), device="cuda")
        ex = dynamo.explain(m)(input_ids=x, labels=x)
        print(json.dumps({"graphs": ex.graph_count, "graph_breaks": ex.graph_break_count,
                          "motivos": [str(b.reason)[:200] for b in ex.break_reasons][:5]}), flush=True)
