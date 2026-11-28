"""Grokking (controle negativo da H3): reimplementação fiel de Nanda et al. (2023).

Fonte: github.com/mechanistic-interpretability-grokking/progress-measures-paper (transformers.py).
Soma módulo 113; entrada "a b =" (3 tokens), perda só na última posição; 1 camada, d_model 128,
4 cabeças, MLP 512 com ReLU, sem LayerNorm, inicialização randn/sqrt(fan) do original; AdamW
lr 1e-3, β = (0,9; 0,98), aquecimento linear de 10 passos, batch completo; perda em float64.

Variante com ruído (sensibilidade da H3): 10% dos pares de treino recebem um rótulo sorteado
entre as respostas ERRADAS (Nakkiran et al. 2019 usam 10–20% de ruído de rótulo). Excluir a
resposta certa faz "ajustar o par ruidoso" nunca coincidir com "acertar a soma".

Exceção ao contrato offline: o modelo é minúsculo, então as medidas são calculadas no próprio
loop, em pontos em escala log (200) mais a cada 100 épocas, e gravadas em eval.parquet no
mesmo formato das outras fases.

Uso:
    python -m memgen.grokking --wd 1.0 --frac 0.3 --seed 2 [--noise 0.1] [--epochs 50000]
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch as t
import torch.nn as nn
import torch.nn.functional as F

P, D_MODEL, N_HEADS, D_MLP, N_CTX = 113, 128, 4, 512, 3
D_HEAD, D_VOCAB = D_MODEL // N_HEADS, P + 1


class OneLayerTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        r = t.randn
        self.W_E = nn.Parameter(r(D_MODEL, D_VOCAB) / np.sqrt(D_MODEL))
        self.W_pos = nn.Parameter(r(N_CTX, D_MODEL) / np.sqrt(D_MODEL))
        self.W_Q = nn.Parameter(r(N_HEADS, D_HEAD, D_MODEL) / np.sqrt(D_MODEL))
        self.W_K = nn.Parameter(r(N_HEADS, D_HEAD, D_MODEL) / np.sqrt(D_MODEL))
        self.W_V = nn.Parameter(r(N_HEADS, D_HEAD, D_MODEL) / np.sqrt(D_MODEL))
        self.W_O = nn.Parameter(r(D_MODEL, D_HEAD * N_HEADS) / np.sqrt(D_MODEL))
        self.W_in = nn.Parameter(r(D_MLP, D_MODEL) / np.sqrt(D_MODEL))
        self.b_in = nn.Parameter(t.zeros(D_MLP))
        self.W_out = nn.Parameter(r(D_MODEL, D_MLP) / np.sqrt(D_MODEL))
        self.b_out = nn.Parameter(t.zeros(D_MODEL))
        self.W_U = nn.Parameter(r(D_MODEL, D_VOCAB) / np.sqrt(D_VOCAB))
        self.register_buffer("mask", t.tril(t.ones(N_CTX, N_CTX)))

    def forward(self, x):
        h = self.W_E[:, x].permute(1, 2, 0) + self.W_pos
        q = t.einsum("ihd,bpd->biph", self.W_Q, h)
        k = t.einsum("ihd,bpd->biph", self.W_K, h)
        v = t.einsum("ihd,bpd->biph", self.W_V, h)
        s = t.einsum("biph,biqh->biqp", k, q)
        s = t.tril(s) - 1e10 * (1 - self.mask)
        a = F.softmax(s / np.sqrt(D_HEAD), dim=-1)
        z = t.einsum("biph,biqp->biqh", v, a)
        z = z.permute(0, 2, 1, 3).reshape(z.shape[0], N_CTX, -1)
        h = h + t.einsum("df,bqf->bqd", self.W_O, z)
        m = F.relu(t.einsum("md,bpd->bpm", self.W_in, h) + self.b_in)
        h = h + t.einsum("dm,bpm->bpd", self.W_out, m) + self.b_out
        return h @ self.W_U


def make_data(frac: float, seed: int, noise: float):
    """Pares (a, b) divididos em treino/validação; rótulos de treino com ruído opcional."""
    pairs = [(i, j, P) for i in range(P) for j in range(P)]
    random.Random(seed).shuffle(pairs)
    div = int(frac * len(pairs))
    tr, va = t.tensor(pairs[:div]), t.tensor(pairs[div:])
    ytr_true, yva = (tr[:, 0] + tr[:, 1]) % P, (va[:, 0] + va[:, 1]) % P
    ytr = ytr_true.clone()
    noisy = t.zeros(len(tr), dtype=t.bool)
    if noise > 0:
        g = np.random.default_rng([seed, 7])
        idx = g.choice(len(tr), size=int(round(noise * len(tr))), replace=False)
        noisy[idx] = True
        shift = t.from_numpy(g.integers(1, P, size=len(idx)))  # 1..P-1: nunca a resposta certa
        ytr[idx] = (ytr_true[idx] + shift) % P
    return tr, ytr, ytr_true, noisy, va, yva


def eval_points(epochs: int) -> set[int]:
    return set(np.unique(np.logspace(0, np.log10(epochs), 200).astype(int)).tolist()) | set(range(0, epochs + 1, 100))


def run(wd: float, frac: float, seed: int, noise: float = 0.0, epochs: int = 50_000,
        out_dir: str = "runs/grok", dev: str = "cuda") -> Path:
    rid = f"grok_wd{wd:g}_frac{round(frac * 100)}_s{seed}" + (f"_noise{round(noise * 100)}" if noise else "") + \
          (f"_ep{epochs}" if epochs != 50_000 else "")
    out = Path(out_dir) / rid
    if (out / "DONE").exists():
        print(f"{out} já terminado")
        return out
    out.mkdir(parents=True, exist_ok=True)

    tr, ytr, ytr_true, noisy, va, yva = (x.to(dev) for x in make_data(frac, seed, noise))
    t.manual_seed(seed)
    model = OneLayerTransformer().to(dev)
    opt = t.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=wd, betas=(0.9, 0.98))
    sched = t.optim.lr_scheduler.LambdaLR(opt, lambda s: min(s / 10, 1))
    ce = lambda lo, y: F.cross_entropy(lo.double(), y)  # float64, como no original

    evals, rows, t0 = eval_points(epochs), [], time.time()
    def log(ep, lo_tr, lo_va):
        def add(m, g, v): rows.append({"run_id": rid, "fase": "grok", "epoca": float(ep), "metrica": m, "grupo": g, "valor": float(v)})
        pred = lo_tr.argmax(-1)
        add("acc", "train", (pred == ytr).float().mean()); add("perda", "train", ce(lo_tr, ytr))
        add("acc", "val", (lo_va.argmax(-1) == yva).float().mean()); add("perda", "val", ce(lo_va, yva))
        if noise:
            add("acc", "train_limpo", (pred[~noisy] == ytr[~noisy]).float().mean())
            add("acc", "train_ruidoso", (pred[noisy] == ytr[noisy]).float().mean())      # ajustou o rótulo falso
            add("acc", "train_ruidoso_verdade", (pred[noisy] == ytr_true[noisy]).float().mean())  # acertou a soma

    for ep in range(epochs + 1):
        if ep in evals:
            with t.no_grad():
                log(ep, model(tr)[:, -1], model(va)[:, -1])
        if ep == epochs:
            break
        loss = ce(model(tr)[:, -1], ytr)
        loss.backward(); opt.step(); sched.step(); opt.zero_grad()

    pd.DataFrame(rows).to_parquet(out / "eval.parquet", index=False)
    (out / "run.json").write_text(json.dumps({"run_id": rid, "fase": "grok", "wd": wd, "frac": frac, "seed": seed,
                                              "noise": noise, "epochs": epochs, "seconds": time.time() - t0}, indent=2))
    (out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    acc = {r["grupo"]: r["valor"] for r in rows if r["epoca"] == epochs and r["metrica"] == "acc"}
    print(f"{rid}: {time.time() - t0:.0f}s  " + "  ".join(f"{k} {v:.3f}" for k, v in acc.items()), flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wd", type=float, required=True)
    ap.add_argument("--frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=50_000)
    a = ap.parse_args()
    run(a.wd, a.frac, a.seed, a.noise, a.epochs)
