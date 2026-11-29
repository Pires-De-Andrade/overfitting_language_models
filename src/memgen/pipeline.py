"""Peças comuns ao piloto e à grade: esperar a GPU, rodar treino + avaliação, resumir um run.

Cada treino roda num processo separado (a memória da GPU é devolvida ao fim) e é idempotente:
rodar de novo pula o que já terminou, então um executor interrompido pode simplesmente ser
chamado outra vez.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from memgen import names, times

THRESHOLDS = (0.3, 0.5, 0.7)  # t_mem principal = 0,5; 0,3 e 0,7 são sensibilidade


# ----------------------------------------------------------------------------- GPU compartilhada
def gpu_free_mb() -> int:
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)
    return int(out.split()[0])


def wait_gpu(min_free_mb: int, poll_s: int = 60, log=print) -> None:
    """Espera até a GPU ter memória livre suficiente (o servidor é compartilhado)."""
    warned = False
    while (free := gpu_free_mb()) < min_free_mb:
        if not warned:
            log(f"[{time.strftime('%H:%M')}] GPU ocupada ({free} MB livres, precisa de {min_free_mb}); esperando...")
            warned = True
        time.sleep(poll_s)
    if warned:
        log(f"[{time.strftime('%H:%M')}] GPU liberada ({free} MB livres)")


MEM_MB = {"pretrain": 14_000, "sft": 6_000, "eval": 6_000, "grok": 2_000}


def run_module(module: str, args: list[str], need_mb: int, log=print) -> None:
    wait_gpu(need_mb, log=log)
    cmd = [sys.executable, "-m", module, *map(str, args)]
    log("$ " + " ".join(cmd[2:]))
    subprocess.run(cmd, check=True)


# ----------------------------------------------------------------------------- treino + avaliação
def pretrain_dir(subset: int, reg: str, E: int, lr: float, seed: int, canaries: bool = True, tag: str = "",
                 root: str = "runs/pretrain") -> Path:
    return Path(root) / names.pretrain_id(subset, reg, E, lr, seed, canaries, tag)


def pretrain(subset: int, reg: str, E: int, lr: float, seed: int, canaries: bool = True, epochs: int | None = None,
             tag: str = "", log=print) -> Path:
    d = pretrain_dir(subset, reg, E, lr, seed, canaries, tag)
    if not (d / "DONE").exists():
        args = ["--subset", subset, "--reg", reg, "--E", E, "--lr", lr, "--seed", seed, "--compile"]
        args += [] if canaries else ["--no-canaries"]
        args += ["--epochs", epochs] if epochs else []
        args += ["--tag", tag] if tag else []
        run_module("memgen.pretrain", args, MEM_MB["pretrain"], log)
    evaluate(d, log)
    return d


def sft(source: Path, ckpt: str, frac: float, lr: float, epochs: int = 50, tag: str = "", log=print) -> Path:
    d = Path("runs/sft") / names.sft_id(frac, ckpt, lr, source.name, tag)
    if not (d / "DONE").exists():
        args = ["--source", source, "--ckpt", ckpt, "--frac", frac, "--lr", lr, "--epochs", epochs]
        args += ["--tag", tag] if tag else []
        run_module("memgen.sft", args, MEM_MB["sft"], log)
    evaluate(d, log)
    return d


def grok_dir(wd: float, frac: float, seed: int, noise: float = 0.0, epochs: int = names.GROK_EPOCHS) -> Path:
    return Path("runs/grok") / names.grok_id(wd, frac, seed, noise, epochs)


def grok_args(wd: float, frac: float, seed: int, noise: float = 0.0, epochs: int = names.GROK_EPOCHS) -> list:
    return ["--wd", wd, "--frac", frac, "--seed", seed, "--noise", noise, "--epochs", epochs]


def grok(wd: float, frac: float, seed: int, noise: float = 0.0, epochs: int = names.GROK_EPOCHS, log=print) -> Path:
    return grok_many([dict(wd=wd, frac=frac, seed=seed, noise=noise, epochs=epochs)], log=log)[0]


GROK_PARALLEL = 3  # runs de grokking ao mesmo tempo: o modelo é minúsculo e sozinho não ocupa a GPU;
                   # medido: 3 juntos dão 1,45× a vazão de 1, com resultados bit a bit iguais


def grok_many(specs: list[dict], parallel: int = GROK_PARALLEL, log=print) -> list[Path]:
    """Roda vários runs de grokking, até `parallel` ao mesmo tempo (cada um no seu processo).
    Cada run é independente e determinístico, então rodar junto não muda nenhum resultado."""
    dirs = [grok_dir(**s) for s in specs]
    todo = [s for s, d in zip(specs, dirs) if not (d / "DONE").exists()]
    running: list[tuple[subprocess.Popen, str]] = []

    def reap(wait: bool):
        """Tira da lista os processos que terminaram (com wait=True, espera todos)."""
        for proc, name in list(running):
            if wait:
                proc.wait()
            if proc.poll() is not None:
                running.remove((proc, name))
                if proc.returncode != 0:
                    raise subprocess.CalledProcessError(proc.returncode, name)

    for s in todo:
        while len(running) >= parallel:
            time.sleep(1); reap(wait=False)
        wait_gpu(MEM_MB["grok"], log=log)
        cmd = [sys.executable, "-m", "memgen.grokking", *map(str, grok_args(**s))]
        log("$ " + " ".join(cmd[2:]))
        running.append((subprocess.Popen(cmd), grok_dir(**s).name))
        time.sleep(2)  # dá tempo de o processo reservar a memória antes da próxima checagem
    reap(wait=True)
    return dirs


def evaluate(run_dir: Path, log=print) -> None:
    n_ck = len(list((run_dir / "ckpt").glob("ep*.safetensors")))
    ev = run_dir / "eval.parquet"
    n_done = pd.read_parquet(ev, columns=["epoca"])["epoca"].nunique() if ev.exists() else 0
    if n_done < n_ck:
        run_module("memgen.evaluate", [run_dir], MEM_MB["eval"], log)


# ----------------------------------------------------------------------------- resumo de um run
def curve(ev: pd.DataFrame, metrica: str, grupo: str) -> pd.DataFrame:
    return ev[(ev.metrica == metrica) & (ev.grupo == grupo)].sort_values("epoca")


def train_diverged(run_dir: Path) -> bool:
    p = run_dir / "train_log.jsonl"
    if not p.exists():
        return False
    return any(not math.isfinite(json.loads(l)["loss"]) for l in open(p))


def warmup_epochs(run_dir: Path, warmup_steps: int = 300) -> float:
    """Em que época termina o aquecimento (passos por época lidos do log de treino)."""
    recs = [json.loads(l) for l in open(run_dir / "train_log.jsonl")]
    steps_ep1 = next(r["step"] for r in recs if r["epoch"] >= 1 - 1e-9)
    return warmup_steps / steps_ep1


def summarize_pretrain(run_dir: Path) -> dict:
    ev = pd.read_parquet(run_dir / "eval.parquet")
    v = curve(ev, "val_loss", "all")
    ppl = np.exp(v.valor.to_numpy())
    s = {"run": run_dir.name, "diverged": train_diverged(run_dir) or not np.isfinite(ppl).all(),
         "ppl_min": float(np.nanmin(ppl)) if np.isfinite(ppl).any() else float("inf"),
         "t_val": times.t_val_up2(v.epoca, v.valor), "t_val_min": times.t_val_min(v.epoca, v.valor),
         "last_epoch": float(v.epoca.max()), "warmup_epoch": warmup_epochs(run_dir)}
    k = curve(ev, "cloze_em", "K_heldout")
    s["k_extraivel_last"] = float(k.valor.iloc[-1])
    s["t_K"] = times.t_first_above(k.epoca, k.valor, 0.5)
    for lvl in ("dup1", "dup4", "dup16"):
        c = curve(ev, "canario_ajustado", lvl)
        if len(c):
            s[f"max_{lvl}"] = float(c.valor.max())
            for th in THRESHOLDS:
                s[f"t_mem_{lvl}_{th:g}"] = times.t_first_above(c.epoca, c.valor, th)
    return s


def summarize_sft(run_dir: Path) -> dict:
    ev = pd.read_parquet(run_dir / "eval.parquet")
    kv = curve(ev, "qa_em", "K_val")
    u = curve(ev, "qa_em", "U_train_sft")
    kt = curve(ev, "qa_em", "K_train_sft")
    s = {"run": run_dir.name, "last_epoch": float(kv.epoca.max())}
    i = int(np.argmax(kv.valor.to_numpy()))  # argmax pega a primeira ocorrência do máximo
    s["t_val"] = float(kv.epoca.iloc[i])
    s["kval_max"], s["kval_last"] = float(kv.valor.max()), float(kv.valor.iloc[-1])
    s["kval_has_peak"] = s["t_val"] < s["last_epoch"] and s["kval_max"] > s["kval_last"]
    s["max_U"] = float(u.valor.max()) if len(u) else float("nan")
    for th in THRESHOLDS:
        s[f"t_mem_{th:g}"] = times.t_first_above(u.epoca, u.valor, th) if len(u) else None
        s[f"t_K_{th:g}"] = times.t_first_above(kt.epoca, kt.valor, th) if len(kt) else None
    return s


def summarize_grok(run_dir: Path) -> dict:
    ev = pd.read_parquet(run_dir / "eval.parquet")
    info = json.loads((run_dir / "run.json").read_text())
    va, tr = curve(ev, "acc", "val"), curve(ev, "acc", "train")
    s = {"run": run_dir.name, **{k: info[k] for k in ("wd", "frac", "seed", "noise", "epochs")}}
    s["t_val"] = next((float(e) for e, x in zip(va.epoca, va.valor) if x >= 0.99), None)  # Power et al.: ≥ 99%
    s["t_mem"] = times.t_first_above(tr.epoca, tr.valor, 0.5)
    s["t_mem_99"] = next((float(e) for e, x in zip(tr.epoca, tr.valor) if x >= 0.99), None)
    if info["noise"]:
        n = curve(ev, "acc", "train_ruidoso")
        s["t_mem_ruido"] = times.t_first_above(n.epoca, n.valor, 0.5)
    return s


# ----------------------------------------------------------------------------- disco
def prune(run_dir: Path, keep: set[float], log=print) -> int:
    """Apaga checkpoints já avaliados, exceto os de `keep` (e múltiplos de 10 épocas, o 0 e o último)."""
    ck = sorted((run_dir / "ckpt").glob("ep*.safetensors"))
    if not ck or not (run_dir / "DONE").exists():
        return 0
    done = set(pd.read_parquet(run_dir / "eval.parquet", columns=["epoca"])["epoca"])
    eps = [float(c.stem[2:]) for c in ck]
    keep = {round(k, 2) for k in keep if k is not None} | {0.0, max(eps)} | {e for e in eps if e % 10 == 0}
    n = 0
    for c, e in zip(ck, eps):
        if e in done and round(e, 2) not in keep:
            c.unlink(); n += 1
    log(f"{run_dir.name}: {n} checkpoints apagados, {len(ck) - n} mantidos")
    return n
