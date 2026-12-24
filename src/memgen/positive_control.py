"""Controle positivo do diagnóstico r (Exp. E): CIFAR-10 com ruído de rótulo simétrico e ResNet-18.

O grokking é o controle negativo (r ≪ 0). Aqui é o contrário: com rótulos ruidosos, memorizar o ruído
coincide com a queda da validação (Arpit et al. 2017; Zhang et al. 2017), então o esperado é r ≈ 0.

Dados: CIFAR-10 do torchvision, baixado em --data se faltar. 5.000 imagens de treino (500 por classe)
ficam de fora como validação: sempre as mesmas e nunca ruidosas. O teste é o oficial (10k). Nas 45.000
restantes, exatamente round(ruído · 45.000) exemplos recebem uma classe ERRADA sorteada uniformemente
(nunca a verdadeira). O sorteio usa uma semente fixa por nível de ruído (como os canários do LM), então o
conjunto ruidoso é o mesmo para todas as seeds; a seed do run controla só a inicialização e a ordem dos dados.

Modelo e treino: ResNet-18 de CIFAR (entrada 3×3 com passo 1, sem maxpool). Sem aumento de dados, para o
ruído ser memorizado dentro do orçamento (Arpit et al. 2017). SGD com momento 0,9, LR constante 0,01 depois
de um aquecimento linear curto (LR constante não distorce o eixo do tempo, como no LM), weight decay 5e-4,
batch 128, bf16 e channels_last. O conjunto inteiro fica no dispositivo como uint8.

Como no grokking, as medidas são calculadas no próprio loop (a cada 1/4 de época até a época 10, depois a
cada época, e na época 0) e gravadas em eval.parquet no formato longo das outras fases.

Teste de remoção (--clean-from k; adicional, fora do pré-registro): o mesmo teste do Exp. B do LM, aqui
onde se sabe que memorizar o ruído causa a degradação. Até a época k o run repete o do E com a mesma seed
(mesma inicialização e mesma ordem; a GPU não reproduz bit a bit); da época k em diante os exemplos ruidosos saem do treino. Cada época
mantém o número de passos do run original, completada com mais exemplos limpos (mesmo cômputo, para a
diferença vir do conteúdo dos dados e não de menos passos). Os ruidosos continuam sendo medidos.

Retomada (regra do cluster): state.pt é salvo ao fim de cada época. SIGUSR1 ou SIGTERM fazem o run salvar o
estado no próximo passo (com o índice do passo dentro da época) e sair com código 99. Ao reiniciar, a ordem
da época é refeita a partir de (seed, época) e o treino continua exatamente daquele passo.

Uso:
    python -m memgen.positive_control --noise 0.2 --seed 2 [--epochs 100] [--out-root runs/positive]
                                      [--data data/cifar10] [--device cuda] [--clean-from 4]

Saída em <out-root>/<run_id>/:
    run.json          argumentos, hash do código, número de parâmetros, tamanhos e hiperparâmetros
    eval.parquet      run_id, fase, epoca, metrica, grupo, valor
    per_example.npz   epocas [n_eval]; em_noisy [n_eval, n_noisy] (previu o rótulo ruidoso?);
                      idx_noisy (índice no treino original de 50k), y_noisy e y_true dos ruidosos
    train_log.jsonl   perda de treino, LR e velocidade
    state.pt          estado para retomar (apagado quando DONE é escrito)
    DONE              criado ao terminar

Grupos do eval.parquet: val e test (perda, acc); train (perda, acc contra os rótulos usados no treino);
train_limpo (acc nos exemplos de rótulo limpo); train_ruidoso (fração dos ruidosos prevista como o rótulo
ruidoso, isto é, ruído memorizado) e train_ruidoso_verdade (fração prevista como a classe verdadeira).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from memgen import times
from memgen.names import POSITIVE_EPOCHS, positive_id

N_CLASSES, N_VAL = 10, 5_000
SPLIT_SEED, NOISE_SEED = 7_001, 7_002  # fixas: validação e conjunto ruidoso não dependem da seed do run
LR, MOMENTUM, WD, BATCH, WARMUP_STEPS = 0.01, 0.9, 5e-4, 128, 300  # 300 passos (< 1 época), como no LM
DENSE_UNTIL, PER_EPOCH_DENSE = 10, 4  # avaliação a cada 1/4 de época até a época 10, depois a cada época
EVAL_BATCH = 1024
MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)  # do treino do CIFAR-10
PREEMPTED = 99  # código de saída quando o run para por sinal (o executor relança o mesmo comando)
COLS = ["run_id", "fase", "epoca", "metrica", "grupo", "valor"]
THRESHOLDS = (0.3, 0.5, 0.7)  # t_mem principal = 0,5; 0,3 e 0,7 são sensibilidade (como no LM)

PREEMPT = threading.Event()  # ligado pelo tratador de SIGUSR1/SIGTERM


# ----------------------------------------------------------------------------- dados
def load_cifar(root: str | Path):
    """CIFAR-10 do torchvision: ((x_treino, y_treino), (x_teste, y_teste)), imagens uint8 [N, 32, 32, 3].

    Baixa em `root` se faltar. Um lock de arquivo evita que vários runs que começam juntos no mesmo nó
    baixem ao mesmo tempo na mesma pasta.
    """
    from torchvision.datasets import CIFAR10
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with open(root / ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        tr = CIFAR10(str(root), train=True, download=True)
        te = CIFAR10(str(root), train=False, download=True)
    return (tr.data, np.asarray(tr.targets, np.int64)), (te.data, np.asarray(te.targets, np.int64))


def split_val(y: np.ndarray, n_val: int) -> tuple[np.ndarray, np.ndarray]:
    """Índices (treino, validação) no treino original: n_val/10 imagens de cada classe vão para a validação.
    A semente é fixa, então a divisão é sempre a mesma."""
    g = np.random.default_rng(SPLIT_SEED)
    k = n_val // N_CLASSES
    va = np.sort(np.concatenate([g.permutation(np.flatnonzero(y == c))[:k] for c in range(N_CLASSES)]))
    return np.setdiff1d(np.arange(len(y)), va), va


def make_noise(y: np.ndarray, noise: float) -> tuple[np.ndarray, np.ndarray]:
    """Rótulos com ruído simétrico e a máscara dos ruidosos.

    Exatamente round(noise · n) exemplos recebem y + k (mod 10), com k uniforme em 1..9: uma classe errada
    uniforme, nunca a verdadeira. A semente depende só do nível de ruído.
    """
    y_noisy, mask = y.copy(), np.zeros(len(y), bool)
    n = int(round(noise * len(y)))
    if n:
        g = np.random.default_rng([NOISE_SEED, round(noise * 10_000)])
        idx = g.choice(len(y), size=n, replace=False)
        mask[idx] = True
        y_noisy[idx] = (y[idx] + g.integers(1, N_CLASSES, size=n)) % N_CLASSES
    return y_noisy, mask


def make_data(root: str | Path, noise: float, n_val: int) -> dict:
    """Arrays numpy do experimento: treino (45k, rótulos ruidosos), validação (5k limpa) e teste (10k)."""
    (x, y), (x_te, y_te) = load_cifar(root)
    i_tr, i_va = split_val(y, n_val)
    y_noisy, noisy = make_noise(y[i_tr], noise)
    return {"x_train": x[i_tr], "y_train": y_noisy, "y_true": y[i_tr], "noisy": noisy, "idx_train": i_tr,
            "x_val": x[i_va], "y_val": y[i_va], "idx_val": i_va, "x_test": x_te, "y_test": y_te}


class Images:
    """Imagens uint8 [N, 32, 32, 3] no dispositivo; cada lote sai normalizado, em float, NCHW e channels_last."""

    def __init__(self, x: np.ndarray, dev: torch.device):
        self.x = torch.from_numpy(np.ascontiguousarray(x)).to(dev)
        self.mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1) * 255
        self.std = torch.tensor(STD, device=dev).view(1, 3, 1, 1) * 255

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx) -> torch.Tensor:
        xb = self.x[idx].permute(0, 3, 1, 2).float()  # a permutação de NHWC já é channels_last
        return ((xb - self.mean) / self.std).contiguous(memory_format=torch.channels_last)


def epoch_order(seed: int, epoch: int, n: int) -> np.ndarray:
    """Ordem dos exemplos numa época: depende só de (seed, época), então a retomada refaz a mesma ordem."""
    return np.random.default_rng([seed, epoch]).permutation(n)


def clean_order(seed: int, epoch: int, clean: np.ndarray, n: int) -> np.ndarray:
    """Ordem de uma época depois da remoção: só os índices em `clean`, em permutações seguidas até completar
    n exemplos, para a época manter o número de passos do run original. Depende só de (seed, época)."""
    g = np.random.default_rng([seed, epoch, 1])
    k = math.ceil(n / len(clean))
    return np.concatenate([clean[g.permutation(len(clean))] for _ in range(k)])[:n]


# ----------------------------------------------------------------------------- modelo e treino
def make_model() -> nn.Module:
    """ResNet-18 de CIFAR (He et al. 2016): entrada 3×3 com passo 1 e sem maxpool; o resto é o do torchvision."""
    from torchvision.models import resnet18
    m = resnet18(num_classes=N_CLASSES)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    nn.init.kaiming_normal_(m.conv1.weight, mode="fan_out", nonlinearity="relu")  # como as outras convoluções
    m.maxpool = nn.Identity()
    return m


def train_step(model: nn.Module, opt: torch.optim.Optimizer, xb: torch.Tensor, yb: torch.Tensor,
               lr: float, amp: bool) -> torch.Tensor:
    for g in opt.param_groups:
        g["lr"] = lr
    with torch.autocast(xb.device.type, dtype=torch.bfloat16, enabled=amp):
        loss = F.cross_entropy(model(xb).float(), yb)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    return loss.detach()


def eval_steps(n_steps: int, epoch: int) -> dict[int, float]:
    """Passos (contados dentro da época, a partir de 1) em que avaliar → rótulo em épocas (ex.: 3.25)."""
    k = PER_EPOCH_DENSE if epoch < DENSE_UNTIL else 1
    return {max(1, round(n_steps * q / k)): epoch + q / k for q in range(1, k + 1)}


@torch.no_grad()
def predict(model: nn.Module, imgs: Images, amp: bool) -> torch.Tensor:
    """Logits float32 de todas as imagens, em modo de avaliação (BatchNorm com as médias acumuladas)."""
    model.eval()
    out = []
    for s in range(0, len(imgs), EVAL_BATCH):
        with torch.autocast(imgs.x.device.type, dtype=torch.bfloat16, enabled=amp):
            out.append(model(imgs[s:s + EVAL_BATCH]).float())
    model.train()
    return torch.cat(out)


def measure(model: nn.Module, D: dict, amp: bool) -> tuple[dict, np.ndarray]:
    """Um ponto de avaliação: {(metrica, grupo): valor} e, por exemplo ruidoso, se previu o rótulo ruidoso."""
    out = {}
    for g in ("val", "test"):
        lo, y = predict(model, D[f"x_{g}"], amp), D[f"y_{g}"]
        out[("perda", g)] = F.cross_entropy(lo, y).item()
        out[("acc", g)] = (lo.argmax(-1) == y).float().mean().item()
    lo, y, yt, nz = predict(model, D["x_train"], amp), D["y_train"], D["y_true"], D["noisy"]
    pred = lo.argmax(-1)
    out[("perda", "train")] = F.cross_entropy(lo, y).item()
    out[("acc", "train")] = (pred == y).float().mean().item()
    out[("acc", "train_limpo")] = (pred[~nz] == y[~nz]).float().mean().item()
    em = pred[nz] == y[nz]
    if len(em):
        out[("acc", "train_ruidoso")] = em.float().mean().item()                         # ruído memorizado
        out[("acc", "train_ruidoso_verdade")] = (pred[nz] == yt[nz]).float().mean().item()  # classe verdadeira
    return out, em.cpu().numpy()


# ----------------------------------------------------------------------------- arquivos
def git_hash() -> str:
    """Hash do código (o run roda com cwd fora do repositório, então pergunta na pasta deste arquivo)."""
    try:
        here = Path(__file__).resolve().parent
        h = subprocess.check_output(["git", "-C", str(here), "rev-parse", "HEAD"], text=True,
                                    stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "-C", str(here), "status", "--porcelain", "--untracked-files=no"],
                                        text=True, stderr=subprocess.DEVNULL).strip()
        return h + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def _replace(tmp: Path, path: Path) -> None:
    os.replace(tmp, path)  # escrita atômica: um arquivo pela metade nunca fica com o nome final


def write_results(out: Path, rows: list, epocas: list, ems: list, noisy_info: dict) -> None:
    pd.DataFrame(rows, columns=COLS).to_parquet(out / "eval.parquet.tmp", index=False)
    _replace(out / "eval.parquet.tmp", out / "eval.parquet")
    n = len(noisy_info["idx_noisy"])
    em = np.stack(ems) if ems else np.zeros((0, n), bool)
    np.savez_compressed(out / "per_example.tmp.npz", epocas=np.asarray(epocas, float), em_noisy=em.astype(bool), **noisy_info)
    _replace(out / "per_example.tmp.npz", out / "per_example.npz")


def trim_log(path: Path, step: int) -> None:
    """Na retomada, tira do log os passos depois do estado salvo (eles serão refeitos)."""
    if not path.exists():
        return
    keep = []
    for line in path.read_text().splitlines():
        try:
            if json.loads(line)["step"] <= step:
                keep.append(line + "\n")
        except (json.JSONDecodeError, KeyError):
            pass  # linha cortada por um kill no meio da escrita
    path.write_text("".join(keep))


# ----------------------------------------------------------------------------- run
def run(noise: float, seed: int, epochs: int = POSITIVE_EPOCHS, out_root: str = "runs/positive",
        data_root: str = "data/cifar10", device: str = "cuda", n_val: int | None = None,
        clean_from: int | None = None) -> Path:
    out = Path(out_root) / positive_id(noise, seed, epochs, clean_from)
    out.mkdir(parents=True, exist_ok=True)
    # Uma cópia relançada antes de a anterior sair espera aqui e depois retoma do estado que ela salvou.
    with open(out / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (out / "DONE").exists():
            (out / "state.pt").unlink(missing_ok=True)
            print(f"{out} já terminado")
            return out
        return _train(out, noise, seed, epochs, out_root, data_root, device, n_val, clean_from)


def _train(out: Path, noise: float, seed: int, epochs: int, out_root: str, data_root: str, device: str,
           n_val: int | None, clean_from: int | None = None) -> Path:
    rid, state_path = out.name, out / "state.pt"
    dev = torch.device(device)
    amp = dev.type == "cuda"
    if amp:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    d = make_data(data_root, noise, N_VAL if n_val is None else n_val)
    D = {f"x_{g}": Images(d[f"x_{g}"], dev) for g in ("train", "val", "test")}
    for k in ("y_train", "y_true", "y_val", "y_test", "noisy"):
        D[k] = torch.from_numpy(d[k]).to(dev)
    nz = d["noisy"]
    noisy_info = {"idx_noisy": d["idx_train"][nz], "y_noisy": d["y_train"][nz], "y_true": d["y_true"][nz]}
    n_train = len(d["y_train"])
    n_steps = math.ceil(n_train / BATCH)  # o último lote da época pode ser menor
    clean_idx = np.flatnonzero(~nz)

    torch.manual_seed(seed)  # inicialização: o modelo nasce na CPU, então é a mesma em CPU e GPU
    model = make_model().to(dev, memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM, weight_decay=WD)

    info = {"run_id": rid, "fase": "positive",
            "args": {"noise": noise, "seed": seed, "epochs": epochs, "out_root": str(out_root),
                     "data_root": str(data_root), "device": device, "clean_from": clean_from},
            "git": git_hash(), "params": sum(p.numel() for p in model.parameters()),
            "n_train": n_train, "n_val": len(d["y_val"]), "n_test": len(d["y_test"]), "n_noisy": int(nz.sum()),
            "steps_per_epoch": n_steps,
            "hparams": {"lr": LR, "momentum": MOMENTUM, "weight_decay": WD, "batch": BATCH,
                        "warmup_steps": WARMUP_STEPS, "dtype": "bfloat16" if amp else "float32",
                        "augmentation": None, "split_seed": SPLIT_SEED, "noise_seed": NOISE_SEED},
            "torch": torch.__version__, "gpu": torch.cuda.get_device_name(dev) if amp else None}
    (out / "run.json").write_text(json.dumps(info, indent=2))

    rows, epocas, ems = [], [], []

    def evaluate(label: float):
        vals, em = measure(model, D, amp)
        rows.extend({"run_id": rid, "fase": "positive", "epoca": float(label), "metrica": m, "grupo": g,
                     "valor": float(v)} for (m, g), v in vals.items())
        epocas.append(float(label))
        ems.append(em)

    t0 = time.time()
    log_path = out / "train_log.jsonl"
    if state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        epoch0, i0, step, secs = st["epoch"], st["i"], st["step"], st["seconds"]
        rows, epocas, ems = st["rows"], st["epocas"], st["ems"]
        torch.set_rng_state(st["rng_cpu"])
        if amp and st["rng_cuda"] is not None:
            torch.cuda.set_rng_state(st["rng_cuda"], dev)
        trim_log(log_path, step)
        print(f"{rid}: retomando na época {epoch0}, passo {i0} da época (passo global {step})", flush=True)
    else:
        epoch0, i0, step, secs = 0, 0, 0, 0.0
        log_path.unlink(missing_ok=True)
        evaluate(0.0)

    def save_state(epoch: int, i: int):
        st = {"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch, "i": i, "step": step,
              "seconds": secs + time.time() - t0, "rows": rows, "epocas": epocas, "ems": ems,
              "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state(dev) if amp else None}
        torch.save(st, out / "state.pt.tmp")
        _replace(out / "state.pt.tmp", state_path)

    log = open(log_path, "a")
    for epoch in range(epoch0, epochs):
        removed = clean_from is not None and epoch >= clean_from
        order = clean_order(seed, epoch, clean_idx, n_train) if removed else epoch_order(seed, epoch, n_train)
        order = torch.from_numpy(order).to(dev)
        evs = eval_steps(n_steps, epoch)
        t_ep, n_img = time.time(), 0
        for i in range(i0 if epoch == epoch0 else 0, n_steps):
            if PREEMPT.is_set():
                save_state(epoch, i)
                log.close()
                print(f"{rid}: sinal recebido; estado salvo na época {epoch}, passo {i}; saindo com {PREEMPTED}",
                      flush=True)
                sys.exit(PREEMPTED)
            idx = order[i * BATCH:(i + 1) * BATCH]
            lr = LR * min(1.0, (step + 1) / WARMUP_STEPS)
            loss = train_step(model, opt, D["x_train"][idx], D["y_train"][idx], lr, amp)
            step += 1
            n_img += len(idx)
            if step % 10 == 0 or i == n_steps - 1:
                rec = {"step": step, "epoch": epoch + (i + 1) / n_steps, "loss": loss.item(), "lr": lr,
                       "img_per_s": n_img / (time.time() - t_ep)}
                log.write(json.dumps(rec) + "\n")
                log.flush()
            if (i + 1) in evs:
                evaluate(evs[i + 1])
        save_state(epoch + 1, 0)
        write_results(out, rows, epocas, ems, noisy_info)  # cópia parcial, para acompanhar o run
        last = {(r["metrica"], r["grupo"]): r["valor"] for r in rows if r["epoca"] == epocas[-1]}
        print(f"{rid}: época {epoch + 1}/{epochs}  perda {loss.item():.3f}  val {last[('acc', 'val')]:.3f}  "
              f"ruído ajustado {last.get(('acc', 'train_ruidoso'), float('nan')):.3f}  "
              f"{time.time() - t_ep:.1f}s", flush=True)
    log.close()

    write_results(out, rows, epocas, ems, noisy_info)
    info["seconds"] = secs + time.time() - t0
    info["peak_mem_gb"] = torch.cuda.max_memory_allocated(dev) / 1e9 if amp else None
    (out / "run.json").write_text(json.dumps(info, indent=2))
    (out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    state_path.unlink(missing_ok=True)
    print(f"{rid}: terminado em {info['seconds']:.0f}s", flush=True)
    return out


# ----------------------------------------------------------------------------- resumo de um run
def _curve(ev: pd.DataFrame, metrica: str, grupo: str) -> pd.DataFrame:
    return ev[(ev.metrica == metrica) & (ev.grupo == grupo)].sort_values("epoca")


def _at(c: pd.DataFrame, e: float | None) -> float | None:
    if e is None:
        return None
    v = c.valor[np.isclose(c.epoca, e)]
    return float(v.iloc[0]) if len(v) else None


def summarize(run_dir: str | Path) -> dict:
    """Tempos do run: t_val (UP₂ na perda de validação, faixas de 1 época), t_val_acc (máximo da acurácia de
    validação), t_mem (primeira avaliação com > 50% dos ruidosos previstos como o rótulo ruidoso; 0,3 e 0,7
    são sensibilidade) e r = log10(t_mem / t_val). Sem ruído não há t_mem (None)."""
    run_dir = Path(run_dir)
    ev = pd.read_parquet(run_dir / "eval.parquet")
    vl, va, te = _curve(ev, "perda", "val"), _curve(ev, "acc", "val"), _curve(ev, "acc", "test")
    s = {"run": run_dir.name}
    if (run_dir / "run.json").exists():
        a = json.loads((run_dir / "run.json").read_text())["args"]
        s.update({k: a[k] for k in ("noise", "seed", "epochs")})
        s["clean_from"] = a.get("clean_from")
    s["last_epoch"] = float(vl.epoca.max())
    s["t_val_up2"] = times.t_val_up2(vl.epoca, vl.valor, strip=1.0)
    s["t_val"] = s["t_val_up2"]
    s["t_val_min"] = times.t_val_min(vl.epoca, vl.valor)
    s["G"] = float(vl.valor.iloc[-1] - vl.valor.min())  # lacuna de overfitting: quanto a validação piorou do mínimo ao fim
    i = int(np.argmax(va.valor.to_numpy()))  # a primeira ocorrência do máximo
    s["t_val_acc"] = float(va.epoca.iloc[i])
    s["val_acc_max"], s["val_acc_last"] = float(va.valor.iloc[i]), float(va.valor.iloc[-1])
    s["test_acc_at_t_val"], s["test_acc_at_t_val_acc"] = _at(te, s["t_val"]), _at(te, s["t_val_acc"])
    s["test_acc_max"], s["test_acc_last"] = float(te.valor.max()), float(te.valor.iloc[-1])
    nz = _curve(ev, "acc", "train_ruidoso")
    s["max_noise_fit"] = float(nz.valor.max()) if len(nz) else float("nan")
    for th in THRESHOLDS:
        s[f"t_mem_{th:g}"] = times.t_first_above(nz.epoca, nz.valor, th) if len(nz) else None
    s["t_mem"] = s["t_mem_0.5"]
    s["r"] = times.ratio(s["t_mem"], s["t_val"])
    s["r_acc"] = times.ratio(s["t_mem"], s["t_val_acc"])
    return s


# ----------------------------------------------------------------------------- linha de comando
def _on_signal(signum, frame):
    PREEMPT.set()  # sem print aqui: escrever no stdout dentro do tratador pode dar erro de reentrada


def install_signal_handlers() -> None:
    for s in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(s, _on_signal)


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description="Controle positivo: CIFAR-10 com ruído de rótulo e ResNet-18")
    ap.add_argument("--noise", type=float, required=True, help="fração de rótulos de treino trocados (0, 0.2, 0.4)")
    ap.add_argument("--seed", type=int, required=True, help="inicialização e ordem dos dados")
    ap.add_argument("--epochs", type=int, default=POSITIVE_EPOCHS)
    ap.add_argument("--out-root", default="runs/positive")
    ap.add_argument("--data", default="data/cifar10")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--clean-from", type=int, default=None,
                    help="teste de remoção: tira os exemplos ruidosos do treino a partir desta época")
    a = ap.parse_args(argv)
    if not 0 <= a.noise < 1:
        ap.error("--noise deve estar em [0, 1)")
    if a.clean_from is not None and not (a.noise > 0 and 1 <= a.clean_from < a.epochs):
        ap.error("--clean-from pede --noise > 0 e uma época entre 1 e --epochs - 1")
    install_signal_handlers()
    return run(a.noise, a.seed, a.epochs, a.out_root, a.data, a.device, clean_from=a.clean_from)


if __name__ == "__main__":
    main()
