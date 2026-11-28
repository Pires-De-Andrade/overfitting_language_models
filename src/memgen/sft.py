"""SFT: perguntas e respostas sobre as pessoas, com fração variável de pessoas desconhecidas (U).

Desenho (pré-registro, seções 2 e 6; Gekhman et al. 2024; Zucchet et al. 2025, ap. F.1):
  - Conjunto fixo de 4.800 perguntas: 800 por atributo, das quais f·800 de U_train e o resto de
    K_train. O Gekhman sorteia "X% de Unknown de cada relação", para que a distribuição por
    relação seja a mesma em todas as variantes; aqui, relação = atributo.
  - Os sorteios são aninhados: as perguntas de U com f = 25% estão contidas nas de 50%, que
    estão nas de 75% (= todas as 600 pessoas × 6). Entre frações só muda a proporção.
  - Otimizador novo; LR constante desde o primeiro passo, sem aquecimento (Zucchet F.1: "LR
    constante de 3e-5, o resto do otimizador como no pré-treino", e o pré-treino dele não tem
    aquecimento; Gekhman: "LR fixo, o padrão do SFT"). β, weight decay, dropout e corte de
    gradiente vêm do pré-treino de origem.
  - Cada exemplo = [BOS] + pergunta + " Answer:" + " {VAL}."; a perda é só nos tokens da resposta.

Uso:
    python -m memgen.sft --source runs/pretrain/<run_id> --ckpt last --frac 0.5 --lr 3e-5
    (--ckpt: last, t_val (lido do eval.parquet da origem) ou um rótulo como 12.00)

Saída em runs/sft/<run_id>/ com o mesmo formato do pré-treino (run.json, ckpt/, train_log.jsonl).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file, save_file
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from memgen import times, world
from memgen.pretrain import checkpoint_steps, git_hash, make_optimizer

SFT_SIZE = 4800


def load_qa(world_dir: str | Path) -> list[dict]:
    return [json.loads(l) for l in open(Path(world_dir) / "qa.jsonl", encoding="utf-8")]


def sft_items(qa: list[dict], frac: float, size: int = SFT_SIZE) -> list[dict]:
    """As perguntas do SFT para a fração f de U, estratificadas por atributo e aninhadas entre frações."""
    per_attr = size // len(world.ATTRS)
    out = []
    for a in world.ATTRS:
        k = [q for q in qa if q["attr"] == a and q["split"] == "K_train"]
        u = [q for q in qa if q["attr"] == a and q["split"] == "U_train"]
        random.Random(f"sft-K-{a}").shuffle(k)  # a mesma ordem para todas as frações → aninhado
        random.Random(f"sft-U-{a}").shuffle(u)
        n_u = round(frac * per_attr)
        assert n_u <= len(u) and per_attr - n_u <= len(k)
        out += u[:n_u] + k[:per_attr - n_u]
    return out


def encode_items(sp, items: list[dict]) -> list[tuple[list[int], int]]:
    """(tokens, número de tokens da resposta). A resposta é tokenizada junto com o prompt."""
    out = []
    for q in items:
        full = [sp.bos_id()] + sp.encode(q["prompt"] + q["answer"])
        n_prompt = 1 + len(sp.encode(q["prompt"]))
        out.append((full, len(full) - n_prompt))
    return out


def collate(batch: list[tuple[list[int], int]], dev: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Preenche à direita; rótulo -100 (ignorado pela perda) no prompt e no preenchimento."""
    L = max(len(s) for s, _ in batch)
    x = torch.zeros(len(batch), L, dtype=torch.long)
    y = torch.full((len(batch), L), -100, dtype=torch.long)
    for r, (s, k) in enumerate(batch):
        x[r, :len(s)] = torch.tensor(s)
        y[r, len(s) - k:len(s)] = torch.tensor(s[-k:])
    return x.to(dev), y.to(dev)


def resolve_ckpt(source: Path, which: str) -> Path:
    ckpts = sorted((source / "ckpt").glob("ep*.safetensors"))
    if which == "last":
        return ckpts[-1]
    if which == "t_val":
        ev = pd.read_parquet(source / "eval.parquet")
        v = ev[ev.metrica == "val_loss"].sort_values("epoca")
        t = times.t_val_up2(v.epoca, v.valor)
        if t is None:
            raise SystemExit(f"{source.name}: UP2 não encontrou t_val (run censurado)")
        which = f"{t:.2f}"
    return source / "ckpt" / f"ep{float(which):06.2f}.safetensors"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="diretório do run de pré-treino de origem")
    ap.add_argument("--ckpt", default="last")
    ap.add_argument("--frac", type=float, required=True, help="fração de U: 0, 0.25, 0.5 ou 0.75")
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--seed", type=int, default=None, help="padrão: a seed do pré-treino de origem")
    ap.add_argument("--out", default="runs/sft")
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)

    source = Path(a.source)
    src = json.loads((source / "run.json").read_text())
    seed = src["args"]["seed"] if a.seed is None else a.seed
    ckpt = resolve_ckpt(source, a.ckpt)
    label = "tval" if a.ckpt == "t_val" else ("last" if a.ckpt == "last" else f"ep{a.ckpt}")
    rid = f"sft_f{round(a.frac * 100)}_{label}_lr{a.lr:g}_from_{source.name}" + (f"_{a.tag}" if a.tag else "")
    out = Path(a.out) / rid
    if (out / "DONE").exists():
        print(f"{out} já terminado; nada a fazer")
        return out
    shutil.rmtree(out, ignore_errors=True)  # o SFT é curto: sem retomada, recomeça do zero
    (out / "ckpt").mkdir(parents=True)

    import sentencepiece as spm
    cfg = src["config"]
    sp = spm.SentencePieceProcessor(model_file=str(Path(cfg["world_dir"]) / "tokenizer.model"))
    items = sft_items(load_qa(cfg["world_dir"]), a.frac)
    data = encode_items(sp, items)

    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda"
    mcfg = GPTNeoXConfig.from_pretrained(source)  # inclui o dropout do pré-treino de origem
    torch.manual_seed(seed)
    model = GPTNeoXForCausalLM._from_config(mcfg, attn_implementation="sdpa")
    model.load_state_dict(load_file(ckpt))
    model.to(dev)
    reg = cfg["regularization"][src["args"]["reg"]]
    tr = cfg["train"]
    opt = make_optimizer(model, a.lr, reg["weight_decay"], tr["betas"])  # otimizador novo

    info = {"run_id": rid, "fase": "sft", "args": vars(a), "seed": seed, "source": source.name,
            "source_ckpt": ckpt.name, "n_items": len(items),
            "n_U": sum(q["split"] == "U_train" for q in items), "git": git_hash(),
            "optimizer": {"lr": a.lr, "weight_decay": reg["weight_decay"], "betas": tr["betas"],
                          "grad_clip": tr["grad_clip"], "warmup": 0}}
    (out / "run.json").write_text(json.dumps(info, indent=2))
    (out / "sft_items.jsonl").write_text("\n".join(json.dumps(q, ensure_ascii=False) for q in items))
    mcfg.save_pretrained(out)

    step = 0
    def save_ckpt(lbl: float):
        sd = {k: v.detach().float().cpu().contiguous() for k, v in model.state_dict().items()}
        save_file(sd, out / "ckpt" / f"ep{lbl:06.2f}.safetensors", metadata={"epoch": str(lbl), "step": str(step)})
    save_ckpt(0.0)

    ck = cfg["checkpoints"]
    ptype = getattr(torch, tr["dtype"])
    log = open(out / "train_log.jsonl", "w")
    n_steps = math.ceil(len(data) / a.batch)
    for epoch in range(a.epochs):
        order = np.random.default_rng([seed, 10_000 + epoch]).permutation(len(data))
        saves = checkpoint_steps(n_steps, epoch, ck)
        model.train()
        t0 = time.time()
        for i in range(n_steps):
            x, y = collate([data[j] for j in order[i * a.batch:(i + 1) * a.batch]], dev)
            with torch.autocast("cuda", dtype=ptype):
                loss = model(input_ids=x, labels=y).loss  # média nos tokens da resposta
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"])
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if (i + 1) in saves:
                save_ckpt(saves[i + 1])
        log.write(json.dumps({"step": step, "epoch": epoch + 1, "loss": loss.item(), "grad_norm": gnorm.item(),
                              "s_per_epoch": time.time() - t0}) + "\n"); log.flush()
        if (epoch + 1) % 10 == 0:
            print(f"SFT época {epoch + 1}/{a.epochs}  perda {loss.item():.3f}", flush=True)
    log.close()
    (out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    return out


if __name__ == "__main__":
    main()
