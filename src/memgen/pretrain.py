"""Loop do pré-treino. Um run = uma condição (subconjunto, regularização) × uma seed.

O treino só treina e salva checkpoints; toda medida (PPL, canários, cloze) é feita depois,
offline, pela biblioteca de avaliação, a partir dos checkpoints. Assim treino e medida não se
misturam e qualquer métrica nova pode ser calculada sem treinar de novo.

Uso:
    python -m memgen.pretrain --subset 5000000 --reg sem --seed 2 --lr 4e-4 --E 1
    (opções: --no-canaries, --epochs N, --compile, --tag nome)

Saída em runs/pretrain/<run_id>/:
    run.json          configuração completa, versão do código e hash do mundo
    train_log.jsonl   perda de treino, LR, norma do gradiente e velocidade
    ckpt/epXXX.XX.safetensors   pesos (fp32) em cada ponto de avaliação
    state.pt          estado para retomar (sobrescrito ao fim de cada época)
    DONE              criado ao terminar
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from safetensors.torch import save_file

from memgen.data import PretrainData
from memgen.model import count_params, make_config, make_model


def run_id(a) -> str:
    rid = f"pt_{a.subset // 1_000_000}M_{a.reg}_E{a.E}_lr{a.lr:g}_s{a.seed}"
    if a.no_canaries:
        rid += "_nocan"
    return rid + (f"_{a.tag}" if a.tag else "")


def make_optimizer(model, lr: float, wd: float, betas) -> torch.optim.AdamW:
    """AdamW com weight decay só nas matrizes (pesos 2D); vieses e LayerNorm sem decay.

    É a convenção do GPT-NeoX/Pythia e do nanoGPT (configure_optimizers).
    """
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": wd},
                              {"params": no_decay, "weight_decay": 0.0}],
                             lr=lr, betas=tuple(betas), fused=True)


def checkpoint_steps(n_steps: int, epoch: int, ck: dict) -> dict[int, float]:
    """Passos (dentro da época) em que salvar → rótulo em épocas (ex.: 3.25)."""
    k = ck["per_epoch_dense"] if epoch < ck["dense_until_epoch"] else 1
    return {round(n_steps * q / k): epoch + q / k for q in range(1, k + 1)}


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pretrain.yaml")
    ap.add_argument("--subset", type=int, required=True, help="tokens do TinyStories: 1000000, 5000000 ou 20000000")
    ap.add_argument("--reg", choices=["sem", "com"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--E", type=int, required=True, help="biografias por pessoa de K por época")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--no-canaries", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)

    cfg = yaml.safe_load(Path(a.config).read_text())
    tr, ck, reg = cfg["train"], cfg["checkpoints"], cfg["regularization"][a.reg]
    epochs = a.epochs or tr["epochs"]
    out = Path(cfg["out_dir"]) / run_id(a)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        print(f"{out} já terminado; nada a fazer")
        return out

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = "cuda"

    data = PretrainData(cfg["world_dir"], cfg["resources_dir"], a.subset, a.E,
                        use_canaries=not a.no_canaries, seq_len=cfg["model"]["seq_len"])
    mcfg = make_config(vocab_size=data.sp.get_piece_size(), bos_id=data.bos, eos_id=data.sp.eos_id(),
                       dropout=reg["dropout"], **cfg["model"])
    model = make_model(mcfg, a.seed).to(dev)
    opt = make_optimizer(model, a.lr, reg["weight_decay"], tr["betas"])
    fwd = torch.compile(model) if a.compile else model

    world_manifest = json.loads((Path(cfg["world_dir"]) / "manifest.json").read_text())
    info = {"run_id": out.name, "args": vars(a), "config": cfg, "epochs": epochs,
            "params": count_params(model), "data": data.stats(a.seed), "git": git_hash(),
            "world_files": world_manifest["files"], "model_config": mcfg.to_dict()}
    (out / "run.json").write_text(json.dumps(info, indent=2, default=str))

    # Retomada: os dados de cada época dependem só de (seed, época), então retomar no início
    # de uma época reproduz a mesma sequência de janelas (o dropout não é reproduzido bit a bit).
    step, start_epoch = 0, 0
    if (out / "state.pt").exists():
        st = torch.load(out / "state.pt", map_location=dev, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        step, start_epoch = st["step"], st["epoch"]
        print(f"retomando na época {start_epoch} (passo {step})")

    def save_ckpt(label: float):
        sd = {k: v.detach().float().cpu().contiguous() for k, v in model.state_dict().items()}
        save_file(sd, out / "ckpt" / f"ep{label:06.2f}.safetensors",
                  metadata={"epoch": str(label), "step": str(step)})

    if start_epoch == 0:
        save_ckpt(0.0)
    mcfg.save_pretrained(out)  # config.json, para recarregar os checkpoints

    log = open(out / "train_log.jsonl", "a")
    B, ptype = tr["batch_size"], getattr(torch, tr["dtype"])
    for epoch in range(start_epoch, epochs):
        windows = data.epoch(a.seed, epoch)
        n_steps = math.ceil(len(windows) / B)  # a última batch da época pode ser menor
        saves = checkpoint_steps(n_steps, epoch, ck)
        model.train()
        t0, tok = time.time(), 0
        for i in range(n_steps):
            x = torch.from_numpy(windows[i * B:(i + 1) * B].astype(np.int64)).to(dev, non_blocking=True)
            lr = a.lr * min(1.0, (step + 1) / tr["warmup_steps"])
            for g in opt.param_groups:
                g["lr"] = lr
            with torch.autocast("cuda", dtype=ptype):
                loss = fwd(input_ids=x, labels=x).loss  # o HF desloca os rótulos em 1 posição
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"])
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            tok += x.numel()
            if step % 10 == 0 or i == n_steps - 1:
                rec = {"step": step, "epoch": epoch + (i + 1) / n_steps, "loss": loss.item(),
                       "lr": lr, "grad_norm": gnorm.item(), "tok_per_s": tok / (time.time() - t0)}
                log.write(json.dumps(rec) + "\n"); log.flush()
            if (i + 1) in saves:
                save_ckpt(saves[i + 1])
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "epoch": epoch + 1},
                   out / "state.pt")
        print(f"época {epoch + 1}/{epochs}  passo {step}  perda {loss.item():.3f}  "
              f"{tok / (time.time() - t0):,.0f} tok/s", flush=True)
    log.close()
    (out / "state.pt").unlink()
    (out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    return out


if __name__ == "__main__":
    main()
