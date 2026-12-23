"""Loop do pré-treino. Um run = uma condição (subconjunto, regularização) × uma seed.

O treino só treina e salva checkpoints; toda medida (PPL, canários, cloze) é feita depois,
offline, pela biblioteca de avaliação, a partir dos checkpoints. Assim treino e medida não se
misturam e qualquer métrica nova pode ser calculada sem treinar de novo.

Uso:
    python -m memgen.pretrain --subset 5000000 --reg sem --seed 2 --lr 4e-4 --E 1
    (opções: --no-canaries, --epochs N, --compile, --tag nome)

v2 (plano main track): --size {6M,25M,85M,150M,300M} troca o modelo do config e o nome do run;
--noise {tokens,shuffled,bios} --rho ρ --doses d [d ...] põe ruído como fração dos tokens;
--noise-off-from E tira o ruído a partir da época E; --init-state começa do estado salvo de outro
run (Exp. B); --save-state-at E ... guarda o estado completo nessas épocas; --eval-inline avalia em
cada ponto da agenda dentro do treino, sem gravar os pesos (memgen.evaluate.PretrainEvaluator).
Retomada: o estado guarda também a batch dentro da época, e SIGUSR1/SIGTERM salvam o estado na
próxima batch e saem com o código 99 (o executor da fila devolve a tarefa e ela continua depois).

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
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from safetensors.torch import save_file

from memgen.data import NOISE_TYPES, PretrainData
from memgen.model import SIZES, count_params, make_config, make_model
from memgen.names import pretrain_id, robust_id

PREEMPTED = 99


def run_id(a) -> str:
    if getattr(a, "size", None):
        return robust_id(a.size, a.subset, a.E, a.lr, a.seed, a.noise, a.rho, a.doses, a.noise_off_from, a.tag)
    return pretrain_id(a.subset, a.reg, a.E, a.lr, a.seed, canaries=not a.no_canaries, tag=a.tag)


def make_optimizer(model, lr: float, wd: float, betas, fused: bool = True) -> torch.optim.AdamW:
    """AdamW com weight decay só nas matrizes (pesos 2D); vieses e LayerNorm sem decay.

    É a convenção do GPT-NeoX/Pythia e do nanoGPT (configure_optimizers).
    """
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": wd},
                              {"params": no_decay, "weight_decay": 0.0}],
                             lr=lr, betas=tuple(betas), fused=fused)


def checkpoint_steps(n_steps: int, epoch: int, ck: dict) -> dict[int, float]:
    """Passos (dentro da época) em que salvar → rótulo em épocas (ex.: 3.25)."""
    k = ck["per_epoch_dense"] if epoch < ck["dense_until_epoch"] else 1
    return {round(n_steps * q / k): epoch + q / k for q in range(1, k + 1)}


def git_hash() -> str:
    """Commit do código (o repositório pode não ser o cwd: no cluster o cwd é o /raid do nó)."""
    repo = Path(__file__).resolve().parents[2]
    try:
        h = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", "src"]).returncode != 0
        return h + ("+mudancas" if dirty else "")
    except Exception:
        return "unknown"


_stop = {"flag": False}


def _on_signal(signum, frame):
    _stop["flag"] = True


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pretrain.yaml")
    ap.add_argument("--subset", type=int, required=True, help="tokens do TinyStories: 1000000, 5000000 ou 20000000")
    ap.add_argument("--reg", choices=["sem", "com"], default="sem")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--E", type=int, required=True, help="biografias por pessoa de K por época")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--no-canaries", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--tag", default="")
    # v2
    ap.add_argument("--size", choices=list(SIZES), default=None)
    ap.add_argument("--noise", choices=["none", *NOISE_TYPES], default="none")
    ap.add_argument("--rho", type=float, default=0.0, help="fração dos tokens de treino que é ruído")
    ap.add_argument("--doses", type=int, nargs="+", default=[1], help="cópias por época de cada nível de ruído")
    ap.add_argument("--noise-off-from", type=float, default=None, help="tira o ruído a partir desta época")
    ap.add_argument("--init-state", default=None, help="estado salvo de outro run (states/epXXX.pt)")
    ap.add_argument("--save-state-at", type=float, nargs="*", default=[])
    ap.add_argument("--eval-inline", action="store_true")
    ap.add_argument("--cloze", choices=["full", "lite"], default="full")
    ap.add_argument("--bios-val", action="store_true")
    ap.add_argument("--eval-batch", type=int, default=512)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--device", default="cuda", help="cpu só nos testes")
    ap.add_argument("--micro-batch", type=int, default=None,
                    help="acumula gradientes em pedaços deste tamanho (mesmo batch efetivo; modelos grandes)")
    a = ap.parse_args(argv)

    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.size:
        cfg["model"] = {**SIZES[a.size], "seq_len": cfg["model"]["seq_len"]}
    tr, ck, reg = cfg["train"], cfg["checkpoints"], cfg["regularization"][a.reg]
    epochs = a.epochs or tr["epochs"]
    out = Path(a.out_root or cfg["out_dir"]) / run_id(a)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        print(f"{out} já terminado; nada a fazer")
        return out
    signal.signal(signal.SIGUSR1, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = a.device

    noise = None if a.noise == "none" else {"type": a.noise, "rho": a.rho, "doses": a.doses, "off_from": a.noise_off_from}
    data = PretrainData(cfg["world_dir"], cfg["resources_dir"], a.subset, a.E,
                        use_canaries=not a.no_canaries, seq_len=cfg["model"]["seq_len"], noise=noise)
    mcfg = make_config(vocab_size=data.sp.get_piece_size(), bos_id=data.bos, eos_id=data.sp.eos_id(),
                       dropout=reg["dropout"], **cfg["model"])
    model = make_model(mcfg, a.seed).to(dev)
    opt = make_optimizer(model, a.lr, reg["weight_decay"], tr["betas"], fused=dev == "cuda")
    fwd = torch.compile(model) if a.compile else model

    world_manifest = json.loads((Path(cfg["world_dir"]) / "manifest.json").read_text())
    info = {"run_id": out.name, "v": 2 if a.size else 1, "args": vars(a), "config": cfg, "epochs": epochs,
            "params": count_params(model), "data": data.stats(a.seed), "git": git_hash(),
            "noise_plan": data.noise, "cloze_mode": a.cloze, "bios_val": a.bios_val, "init_state": a.init_state,
            "world_files": world_manifest["files"], "model_config": mcfg.to_dict()}
    (out / "run.json").write_text(json.dumps(info, indent=2, default=str))
    mcfg.save_pretrained(out)  # config.json, para recarregar os checkpoints

    evaluator = None
    if a.eval_inline:
        from memgen.evaluate import PretrainEvaluator
        evaluator = PretrainEvaluator(out, cfg["world_dir"], a.eval_batch)

    # Retomada: os dados de cada época dependem só de (seed, época), então retomar reproduz a mesma
    # sequência de janelas a partir da batch salva (o dropout não é reproduzido bit a bit).
    step, start_epoch, start_i = 0, 0, 0
    if (out / "state.pt").exists():
        st = torch.load(out / "state.pt", map_location=dev, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        step, start_epoch, start_i = st["step"], st["epoch"], st.get("i", 0)
        print(f"retomando na época {start_epoch}, batch {start_i} (passo {step})")
    elif a.init_state:
        # Exp. B: o ramo começa exatamente do estado do run de origem nesta época. As medidas até
        # aqui são as da origem (mesmos pesos), copiadas para que este run tenha a curva inteira.
        st = torch.load(a.init_state, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        step, start_epoch = st["step"], st["epoch"]
        src = Path(a.init_state).parent.parent
        if evaluator is not None and (src / "eval_rows.jsonl").exists():
            with open(evaluator.rows_path, "w") as f:
                for l in open(src / "eval_rows.jsonl"):
                    r = json.loads(l)
                    if r["epoca"] <= start_epoch + 1e-9:
                        r["run_id"] = out.name
                        f.write(json.dumps(r) + "\n")
            for pf in (src / "pe").glob("ep*.npz"):
                if float(np.load(pf)["epoca"]) <= start_epoch + 1e-9:
                    shutil.copy2(pf, evaluator.pe_dir / pf.name)
        print(f"ramo a partir de {a.init_state} (época {start_epoch}, passo {step})")

    def save_ckpt(label: float):
        if evaluator is not None:
            if round(label, 4) not in evaluator.done():
                head = evaluator(model, label, step)
                print(f"  aval. ep {label:6.2f}  val_ppl {head['val_ppl:all']:.3f}  " +
                      "  ".join(f"{k.split(':')[1]} {v:.2f}" for k, v in head.items() if k.startswith("ruido_ajustado")),
                      flush=True)
            return
        sd = {k: v.detach().float().cpu().contiguous() for k, v in model.state_dict().items()}
        save_file(sd, out / "ckpt" / f"ep{label:06.2f}.safetensors",
                  metadata={"epoch": str(label), "step": str(step)})

    def save_state(path: Path, epoch: int, i: int):
        tmp = path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "epoch": epoch, "i": i}, tmp)
        tmp.rename(path)

    if start_epoch == 0 and start_i == 0 and not a.init_state:
        save_ckpt(0.0)

    log = open(out / "train_log.jsonl", "a")
    B, ptype = tr["batch_size"], getattr(torch, tr["dtype"])
    for epoch in range(start_epoch, epochs):
        windows = data.epoch(a.seed, epoch)
        n_steps = math.ceil(len(windows) / B)  # a última batch da época pode ser menor
        saves = checkpoint_steps(n_steps, epoch, ck)
        model.train()
        t0, tok = time.time(), 0
        first = start_i if epoch == start_epoch else 0
        for i in range(first, n_steps):
            xb = torch.from_numpy(windows[i * B:(i + 1) * B].astype(np.int64)).to(dev, non_blocking=True)
            lr = a.lr * min(1.0, (step + 1) / tr["warmup_steps"])
            for g in opt.param_groups:
                g["lr"] = lr
            mb = a.micro_batch or len(xb)
            loss = 0.0
            for j in range(0, len(xb), mb):  # pedaços de mesmo tamanho: a média dos pedaços é a média da batch
                x = xb[j:j + mb]
                with torch.autocast(dev, dtype=ptype):
                    part = fwd(input_ids=x, labels=x).loss * (len(x) / len(xb))  # o HF desloca os rótulos
                part.backward()
                loss = loss + part.detach()
            x = xb
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"])
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            tok += x.numel()
            if step % 10 == 0 or i == n_steps - 1:
                rec = {"step": step, "epoch": epoch + (i + 1) / n_steps, "loss": loss.item(),
                       "lr": lr, "grad_norm": gnorm.item(), "tok_per_s": tok / (time.time() - t0),
                       "noise_on": data.noise_on(epoch)}
                log.write(json.dumps(rec) + "\n"); log.flush()
            if (i + 1) in saves:
                save_ckpt(saves[i + 1])
            if _stop["flag"] and i + 1 < n_steps:
                save_state(out / "state.pt", epoch, i + 1)
                log.close()
                print(f"sinal recebido: estado salvo na época {epoch}, batch {i + 1}; saindo", flush=True)
                sys.exit(PREEMPTED)
        save_state(out / "state.pt", epoch + 1, 0)
        if any(math.isclose(epoch + 1, e) for e in a.save_state_at):
            (out / "states").mkdir(exist_ok=True)
            shutil.copy2(out / "state.pt", out / "states" / f"ep{epoch + 1:06.2f}.pt")
        print(f"época {epoch + 1}/{epochs}  passo {step}  perda {loss.item():.3f}  "
              f"{tok / max(time.time() - t0, 1e-9):,.0f} tok/s", flush=True)
        if _stop["flag"] and epoch + 1 < epochs:
            log.close()
            print("sinal recebido no fim da época; estado salvo, saindo", flush=True)
            sys.exit(PREEMPTED)
    log.close()
    if evaluator is not None:
        evaluator.finalize()
        shutil.rmtree(out / "ckpt", ignore_errors=True)
    (out / "state.pt").unlink()
    (out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    return out


if __name__ == "__main__":
    main()
