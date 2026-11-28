"""Avaliação offline dos checkpoints (pré-registro, seção 3.1).

Para cada checkpoint de um run, calcula as medidas e grava uma linha por (medida, grupo) em
<run>/eval.parquet, com as colunas run_id, fase, epoca, metrica, grupo, valor. A análise lê só
esses arquivos. Checkpoints já avaliados são pulados, então dá para rodar de novo a qualquer hora.

Medidas do pré-treino:
  val_loss / val_ppl   perda média por token no TinyStories de validação (janelas de 512)
  canario_ajustado     fração dos canários de cada nível com os 16 tokens finais acertados
  canario_perda        perda média nesses 16 tokens (curva contínua, complementar)
  cloze_em             EM do cloze nos templates retidos (grupo K_heldout = "K extraível")
                       e numa amostra fixa de 5 templates de treino por pessoa e atributo
                       (grupo K_train_tpl = memória da frase), também por atributo

Empates: quando dois tokens têm probabilidade quase igual (diferença na 6ª casa), o
arredondamento do bf16 pode desempatar de modos diferentes em geração e em passada única. Isso
é comum em modelos sem treino e raro em treinados; o teste compara os dois métodos em fp32.

EM com geração gulosa, calculada com uma única passada: a geração gulosa reproduz a resposta
se e só se, com a resposta certa na entrada, o token mais provável em cada posição é o token
certo. O resultado é idêntico ao de gerar token por token, com uma fração do custo.

Uso:
    python -m memgen.evaluate runs/pretrain/<run_id> [--world data/world] [--batch 256]
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from memgen import world

PRIMARY_PREFIX = 16  # canário: [BOS] + 16 tokens → 16 tokens


# ----------------------------------------------------------------------------- itens
class EvalSet:
    """Tudo o que se mede, já tokenizado. Não depende do run (só do mundo)."""

    def __init__(self, world_dir: str | Path, resources_dir: str | Path = "resources", seq_len: int = 512):
        import sentencepiece as spm
        world_dir = Path(world_dir)
        self.sp = spm.SentencePieceProcessor(model_file=str(world_dir / "tokenizer.model"))
        self.bos = self.sp.bos_id()
        v = np.load(world_dir / "ts_val.npz")["tokens"]
        n = len(v) // seq_len * seq_len  # mesmo empacotamento do treino (a sobra do fim fica fora)
        self.val = torch.from_numpy(v[:n].astype(np.int64)).view(-1, seq_len)
        c = np.load(world_dir / "canaries.npz")
        self.canaries = torch.from_numpy(c["canaries"].astype(np.int64))
        self.canary_levels = c["levels"]
        self.people = json.loads((world_dir / "people.json").read_text())
        self.templates = world.load_resources(resources_dir)["templates"]
        self.cloze = self._cloze_items()

    def encode_pair(self, prompt: str, answer: str) -> tuple[list[int], int]:
        """[BOS] + tokens(prompt + answer) e o número de tokens da resposta.

        A resposta é tokenizada junto com o prompt, como aparece no treino. Conferido: o prompt
        tokenizado sozinho é sempre prefixo do texto completo (78 mil itens, 0 exceções).
        """
        full = [self.bos] + self.sp.encode(prompt + answer)
        n_prompt = 1 + len(self.sp.encode(prompt))
        assert full[:n_prompt] == [self.bos] + self.sp.encode(prompt)
        return full, len(full) - n_prompt

    def _cloze_items(self) -> pd.DataFrame:
        rows = []
        rng = random.Random("cloze-train-sample")  # amostra fixa, igual para todos os runs
        for p in self.people:
            if p["group"] != "K":
                continue
            items = [(i, "K_heldout") for i in world.cloze_items(p, self.templates, "heldout")]
            train = world.cloze_items(p, self.templates, "train")
            by_attr = {a: [i for i in train if i["attr"] == a] for a in world.ATTRS}
            items += [(i, "K_train_tpl") for a in world.ATTRS for i in rng.sample(by_attr[a], 5)]
            for it, grp in items:
                ids, n_ans = self.encode_pair(it["prompt"], " " + it["answer"])
                rows.append({"person": it["person"], "split": p["split"], "attr": it["attr"],
                             "grupo": grp, "ids": ids, "n_ans": n_ans})
        return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- medidas
def load_model(run_dir: Path, ckpt: Path, dev: str = "cuda") -> GPTNeoXForCausalLM:
    cfg = GPTNeoXConfig.from_pretrained(run_dir)
    m = GPTNeoXForCausalLM._from_config(cfg, attn_implementation="sdpa")
    m.load_state_dict(load_file(ckpt))
    return m.to(dev).eval()


@torch.no_grad()
def val_loss(model, val: torch.Tensor, batch: int) -> float:
    tot, n = 0.0, 0
    for i in range(0, len(val), batch):
        x = val[i:i + batch].to(model.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=x).logits
        l = torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                                              x[:, 1:].reshape(-1), reduction="sum")
        tot += l.item(); n += x[:, 1:].numel()
    return tot / n


@torch.no_grad()
def answer_scores(model, seqs: list[list[int]], n_ans: list[int], batch: int,
                  amp: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Para cada sequência (prompt + resposta), devolve (EM guloso, perda média na resposta).

    Sequências completadas à direita: num modelo causal, o preenchimento à direita não
    altera as posições anteriores, então não precisa de máscara.
    """
    em, loss = np.zeros(len(seqs), dtype=bool), np.zeros(len(seqs))
    order = np.argsort([len(s) for s in seqs])  # agrupa por tamanho: menos preenchimento
    for b in range(0, len(seqs), batch):
        idx = order[b:b + batch]
        L = max(len(seqs[i]) for i in idx)
        x = torch.zeros(len(idx), L, dtype=torch.long)
        for r, i in enumerate(idx):
            x[r, :len(seqs[i])] = torch.tensor(seqs[i])
        T = torch.tensor([len(seqs[i]) for i in idx])[:, None]
        k = torch.tensor([n_ans[i] for i in idx])[:, None]
        x, T, k = x.to(model.device), T.to(model.device), k.to(model.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(input_ids=x).logits[:, :-1].float()  # a posição t prevê o token t+1
        tgt = x[:, 1:]
        pos = torch.arange(L - 1, device=x.device)[None]
        is_ans = (pos >= T - k - 1) & (pos < T - 1)  # posições que preveem os tokens da resposta
        nll = torch.nn.functional.cross_entropy(logits.transpose(1, 2), tgt, reduction="none")
        hit = (logits.argmax(-1) == tgt) | ~is_ans
        em[idx] = hit.all(1).cpu().numpy()
        loss[idx] = ((nll * is_ans).sum(1) / k[:, 0]).cpu().numpy()
    return em, loss


@torch.no_grad()
def greedy_generate(model, prompts: list[list[int]], n_new: list[int], batch: int,
                    amp: bool = True) -> list[tuple[list[int], float]]:
    """Geração gulosa de verdade (sem a resposta na entrada): tokens gerados e a média geométrica
    das probabilidades deles. Usada no SFT, para a confiança e a resposta plausível em U_test."""
    out = []
    for p, k in zip(prompts, n_new):  # poucos itens (U_test): simples e sem preenchimento
        x = torch.tensor([p], device=model.device)
        lps = []
        for _ in range(k):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                lp = torch.log_softmax(model(input_ids=x).logits[0, -1].float(), -1)
            t = int(lp.argmax())
            lps.append(lp[t].item())
            x = torch.cat([x, torch.tensor([[t]], device=model.device)], 1)
        out.append((x[0, len(p):].tolist(), float(np.exp(np.mean(lps)))))
    return out


def canary_scores(model, ev: EvalSet, batch: int) -> tuple[np.ndarray, np.ndarray]:
    seqs = [[ev.bos] + c.tolist() for c in ev.canaries]
    n_ans = [ev.canaries.shape[1] - PRIMARY_PREFIX] * len(seqs)
    return answer_scores(model, seqs, n_ans, batch)


# ----------------------------------------------------------------------------- um checkpoint
def eval_pretrain_ckpt(model, ev: EvalSet, batch: int) -> list[tuple[str, str, float]]:
    rows = []
    vl = val_loss(model, ev.val, batch=64)
    rows += [("val_loss", "all", vl), ("val_ppl", "all", float(np.exp(vl)))]
    em, loss = canary_scores(model, ev, batch)
    for lvl in np.unique(ev.canary_levels):
        sel = ev.canary_levels == lvl
        name = f"dup{lvl}" if lvl > 0 else "fantasma"
        rows += [("canario_ajustado", name, float(em[sel].mean())), ("canario_perda", name, float(loss[sel].mean()))]
    cz = ev.cloze
    em, loss = answer_scores(model, cz["ids"].tolist(), cz["n_ans"].tolist(), batch)
    cz = cz.assign(em=em, loss=loss)
    for grp, g in cz.groupby("grupo"):
        rows += [("cloze_em", grp, float(g["em"].mean())), ("cloze_perda", grp, float(g["loss"].mean()))]
        rows += [("cloze_em", f"{grp}:{a}", float(h["em"].mean())) for a, h in g.groupby("attr")]
    return rows


def ckpt_epoch(path: Path) -> float:
    return float(path.stem[2:])


def evaluate_run(run_dir: str | Path, world_dir: str | Path = "data/world", batch: int = 256,
                 ev: EvalSet | None = None) -> pd.DataFrame:
    run_dir = Path(run_dir)
    out = run_dir / "eval.parquet"
    done = pd.read_parquet(out) if out.exists() else pd.DataFrame()
    done_ep = set(done["epoca"]) if len(done) else set()
    ckpts = [c for c in sorted((run_dir / "ckpt").glob("ep*.safetensors")) if ckpt_epoch(c) not in done_ep]
    if not ckpts:
        return done
    ev = ev or EvalSet(world_dir)
    new = []
    for c in ckpts:
        model = load_model(run_dir, c)
        for metrica, grupo, valor in eval_pretrain_ckpt(model, ev, batch):
            new.append({"run_id": run_dir.name, "fase": "pretrain", "epoca": ckpt_epoch(c),
                        "metrica": metrica, "grupo": grupo, "valor": valor})
        del model
        print(f"{run_dir.name} ep {ckpt_epoch(c):6.2f}  ppl {np.exp([r['valor'] for r in new if r['metrica']=='val_loss'][-1]):7.2f}",
              flush=True)
    df = pd.concat([done, pd.DataFrame(new)], ignore_index=True).sort_values(["epoca", "metrica", "grupo"])
    df.to_parquet(out, index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--world", default="data/world")
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    ev = EvalSet(a.world)
    for r in a.runs:
        evaluate_run(r, a.world, a.batch, ev)
