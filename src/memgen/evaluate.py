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

Medidas do SFT (perguntas; grupos K_train, K_val, U_train, U_test e, com sufixo _sft, só as
perguntas que estão no conjunto de treino do run):
  qa_em / qa_perda     EM e perda na resposta " {VAL}."
  confianca            U_test: média geométrica das probabilidades dos primeiros n tokens gerados
                       (n = tamanho da resposta-alvo)
  plausivel            U_test: fração das respostas geradas que são um valor válido do atributo
  K_final só é medido com --open-k-final-at (H2c), e vai para eval_kfinal.parquet.

EM com geração gulosa, calculada com uma única passada: a geração gulosa reproduz a resposta
se e só se, com a resposta certa na entrada, o token mais provável em cada posição é o token
certo. O resultado é idêntico ao de gerar token por token, com uma fração do custo.

v2 (plano main track): runs com ruído (run.json traz o "noise_plan") medem também, por exemplo:
  ruido_ajustado / ruido_perda   por nível de dose (d1, d4, ...) e nos fantasmas; para biografias
                                 de ruído, o item é (pessoa, atributo) e a medida é o cloze no texto
                                 exato do treino
  val_loss por domínio           grupos all (histórias), bios_K_heldout (biografias de K com templates
                                 retidos) e bios_U (biografias de pessoas nunca vistas), se pedido
e gravam per_example.npz: para cada conjunto, EM e perda de cada exemplo em cada checkpoint
(base da análise de sobrevivência). A avaliação pode rodar dentro do treino (PretrainEvaluator),
sem gravar os checkpoints: os números são os mesmos da avaliação offline dos mesmos pesos.

Uso:
    python -m memgen.evaluate runs/pretrain/<run_id> [--world data/world] [--batch 512]
"""
from __future__ import annotations

import argparse
import json
import random
import re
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
    """Tudo o que se mede, já tokenizado. Depende do mundo e, na v2, do plano de ruído do run."""

    def __init__(self, world_dir: str | Path, resources_dir: str | Path = "resources", seq_len: int = 512,
                 noise_plan: dict | None = None, cloze_mode: str = "full", bios_val: bool = False):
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
        self.cloze_mode = cloze_mode
        self.cloze = self._cloze_items()
        self._packed: dict = {}
        self.sets: dict[str, dict] = {}  # conjuntos extras (ruído, biografias de validação)
        self.noise_plan = noise_plan
        if noise_plan:
            self._noise_sets(world_dir, noise_plan)
        self.bios_val = bios_val
        if bios_val:
            self._bio_val_sets()

    def packed(self, name: str, batch: int, dev) -> Packed:
        """Batches do cloze ou dos canários, montadas na primeira vez e reaproveitadas."""
        key = (name, batch, str(dev))
        if key not in self._packed:
            if name == "cloze":
                seqs, n_ans = self.cloze["ids"].tolist(), self.cloze["n_ans"].tolist()
            elif name in self.sets:
                seqs, n_ans = self.sets[name]["seqs"], self.sets[name]["n_ans"]
            else:
                seqs = [[self.bos] + c.tolist() for c in self.canaries]
                n_ans = [self.canaries.shape[1] - PRIMARY_PREFIX] * len(seqs)
            self._packed[key] = Packed(seqs, n_ans, batch, dev)
        return self._packed[key]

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
            if self.cloze_mode == "lite":  # v2: só "K extraível", com 2 dos 5 templates retidos
                keep = {a: sorted(p["templates"][a]["heldout"])[:2] for a in world.ATTRS}
                items = [(i, g) for i, g in items if i["template"] in keep[i["attr"]]]
            else:
                train = world.cloze_items(p, self.templates, "train")
                by_attr = {a: [i for i in train if i["attr"] == a] for a in world.ATTRS}
                items += [(i, "K_train_tpl") for a in world.ATTRS for i in rng.sample(by_attr[a], 5)]
            for it, grp in items:
                ids, n_ans = self.encode_pair(it["prompt"], " " + it["answer"])
                rows.append({"person": it["person"], "split": p["split"], "attr": it["attr"],
                             "grupo": grp, "ids": ids, "n_ans": n_ans})
        return pd.DataFrame(rows)


    # ------------------------------------------------------------------------- v2
    def _noise_sets(self, world_dir: Path, plan: dict) -> None:
        """Sondas de memorização: os primeiros exemplos de cada nível de dose e os fantasmas.

        Tokens aleatórios e histórias embaralhadas: [BOS] + 16 tokens → os 16 seguintes (como os
        canários). Biografias de ruído: um item por (pessoa, atributo), o texto exato do treino até o
        valor → o valor; só entram itens cuja tokenização é prefixo do documento treinado (assim
        acertar o item é reproduzir os tokens que o modelo viu).
        """
        from memgen.data import MAX_PROBES, noise_pool
        kind = plan["type"]
        pool = noise_pool(world_dir, kind, self.bos)
        bios = json.loads((world_dir / "noise_bios.json").read_text()) if kind == "bios" else None
        n_pool = len(pool["docs"])
        groups = [(lv["name"], np.arange(lv["start"], lv["start"] + lv["probes"])) for lv in plan["levels"]]
        groups.append(("fantasma", n_pool + np.arange(min(len(pool["ghosts"]), MAX_PROBES[kind]))))
        for name, idx in groups:
            docs = [pool["docs"][i] if i < n_pool else pool["ghosts"][i - n_pool] for i in idx]
            if kind != "bios":
                L = len(docs[0]) - 1
                self.sets[f"ruido:{name}"] = {"seqs": [d.astype(np.int64).tolist() for d in docs],
                                              "n_ans": [L - PRIMARY_PREFIX] * len(docs), "idx": idx}
                continue
            seqs, n_ans, item_idx, item_attr = [], [], [], []
            for i, doc in zip(idx, docs):
                full_doc = doc.astype(np.int64).tolist()
                for k, it in enumerate(bios[i]["items"]):
                    ids, n = self.encode_pair(it["prompt"], it["answer"])
                    if full_doc[:len(ids)] == ids:
                        seqs.append(ids); n_ans.append(n); item_idx.append(i); item_attr.append(k)
            self.sets[f"ruido:{name}"] = {"seqs": seqs, "n_ans": n_ans, "idx": np.array(item_idx),
                                          "attr": np.array(item_attr), "n_people": len(idx)}

    def _bio_val_sets(self) -> None:
        """Validação no domínio das biografias: K com templates retidos (o fato é conhecido, a frase
        não) e U com templates de treino (pessoas nunca vistas). Perda média por token após o BOS."""
        for name, group, which, seed in (("bios_K_heldout", "K", "heldout", "bio-val-K"), ("bios_U", "U", "train", "bio-val-U")):
            rng = random.Random(seed)
            texts = []
            for p in self.people:
                if p["group"] != group:
                    continue
                sent = [world.fill(self.templates[a][rng.choice(p["templates"][a][which])], p["name"], p["attrs"][a])
                        for a in world.ATTRS]
                rng.shuffle(sent)
                texts.append(f"{world.BIO_TOKEN} " + " ".join(sent))
            seqs = [[self.bos] + ids for ids in self.sp.encode(texts)]
            self.sets[name] = {"seqs": seqs, "n_ans": [len(x) - 1 for x in seqs]}


# ----------------------------------------------------------------------------- medidas
def load_model(run_dir: Path, ckpt: Path, dev: str = "cuda") -> GPTNeoXForCausalLM:
    cfg = GPTNeoXConfig.from_pretrained(run_dir)
    m = GPTNeoXForCausalLM._from_config(cfg, attn_implementation="sdpa")
    m.load_state_dict(load_file(ckpt))
    return m.to(dev).eval()


def load_weights(model: GPTNeoXForCausalLM, ckpt: Path) -> GPTNeoXForCausalLM:
    """Troca os pesos de um modelo já na GPU pelos de outro checkpoint do mesmo run."""
    model.load_state_dict(load_file(ckpt, device=str(model.device)))
    return model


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


class Packed:
    """Sequências (prompt + resposta) já agrupadas em batches e copiadas para a GPU, com as
    posições que preveem cada token da resposta. Monta-se uma vez e serve para todos os
    checkpoints de um run (antes, as batches eram refeitas a cada checkpoint).

    Ordenadas por tamanho (menos preenchimento) e completadas à direita: num modelo causal, o
    preenchimento à direita não altera as posições anteriores, então não precisa de máscara.
    """

    def __init__(self, seqs: list[list[int]], n_ans: list[int], batch: int, dev: str | torch.device = "cuda"):
        self.n = len(seqs)
        order = np.argsort([len(s) for s in seqs])
        self.batches = []
        for b in range(0, len(seqs), batch):
            idx = order[b:b + batch]
            x = np.zeros((len(idx), max(len(seqs[i]) for i in idx)), dtype=np.int64)
            rows, cols = [], []
            for r, i in enumerate(idx):
                T, k = len(seqs[i]), n_ans[i]
                x[r, :T] = seqs[i]
                rows.append(np.full(k, r)); cols.append(np.arange(T - k - 1, T - 1))  # a posição t prevê t+1
            rows, cols = np.concatenate(rows), np.concatenate(cols)
            self.batches.append({"idx": idx, "x": torch.from_numpy(x).to(dev),
                                 "rows": torch.from_numpy(rows).to(dev), "cols": torch.from_numpy(cols).to(dev),
                                 "tgt": torch.from_numpy(x[rows, cols + 1]).to(dev),
                                 "k": torch.tensor([n_ans[i] for i in idx], dtype=torch.float32, device=dev)})


@torch.no_grad()
def packed_scores(model, P: Packed, amp: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Para cada sequência, (EM guloso, perda média na resposta)."""
    em, loss = np.zeros(P.n, dtype=bool), np.zeros(P.n)
    for B in P.batches:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(input_ids=B["x"]).logits
        lg = logits[B["rows"], B["cols"]].float()  # só as posições da resposta
        nll = torch.nn.functional.cross_entropy(lg, B["tgt"], reduction="none")
        miss = (lg.argmax(-1) != B["tgt"]).float()
        z = torch.zeros(len(B["idx"]), device=lg.device)
        em[B["idx"]] = (z.index_add(0, B["rows"], miss) == 0).cpu().numpy()
        loss[B["idx"]] = (z.index_add(0, B["rows"], nll) / B["k"]).cpu().numpy()
    return em, loss


def answer_scores(model, seqs: list[list[int]], n_ans: list[int], batch: int,
                  amp: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Atalho para avaliar um conjunto uma vez só (empacota e avalia)."""
    return packed_scores(model, Packed(seqs, n_ans, batch, model.device), amp)


@torch.no_grad()
def greedy_generate(model, prompts: list[list[int]], n_new: list[int], batch: int,
                    amp: bool = True) -> list[tuple[list[int], list[float]]]:
    """Geração gulosa de verdade (sem a resposta na entrada): tokens gerados e o log da
    probabilidade de cada um. Prompts do mesmo tamanho são gerados juntos, sem preenchimento.

    Usa o cache de chaves e valores (KV cache, o padrão da geração na Hugging Face): cada passo
    processa só o token novo em vez de reler a frase inteira. É a mesma conta; só o
    arredondamento do bf16 pode cair diferente em casos de quase empate.
    """
    out: list = [None] * len(prompts)
    by_len: dict[int, list[int]] = {}
    for i, p in enumerate(prompts):
        by_len.setdefault(len(p), []).append(i)
    for idx_all in by_len.values():
        for b in range(0, len(idx_all), batch):
            idx = idx_all[b:b + batch]
            inp = torch.tensor([prompts[i] for i in idx], device=model.device)
            k = max(n_new[i] for i in idx)
            toks, lps, cache = [], [], None
            for _ in range(k):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    o = model(input_ids=inp, cache=cache, use_cache=True, logits_to_keep=1)
                cache = o.cache
                lp = torch.log_softmax(o.logits[:, -1].float(), -1)
                t = lp.argmax(-1, keepdim=True)
                toks.append(t); lps.append(lp.gather(1, t))
                inp = t
            gen, lps = torch.cat(toks, 1).cpu().tolist(), torch.cat(lps, 1).cpu().tolist()
            for r, i in enumerate(idx):
                out[i] = (gen[r][:n_new[i]], lps[r][:n_new[i]])
    return out


def canary_scores(model, ev: EvalSet, batch: int) -> tuple[np.ndarray, np.ndarray]:
    return packed_scores(model, ev.packed("canarios", batch, model.device))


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
    em, loss = packed_scores(model, ev.packed("cloze", batch, model.device))
    cz = ev.cloze.assign(em=em, loss=loss)
    for grp, g in cz.groupby("grupo"):
        rows += [("cloze_em", grp, float(g["em"].mean())), ("cloze_perda", grp, float(g["loss"].mean()))]
        rows += [("cloze_em", f"{grp}:{a}", float(h["em"].mean())) for a, h in g.groupby("attr")]
    return rows


def eval_pretrain_v2(model, ev: EvalSet, batch: int) -> tuple[list[tuple[str, str, float]], dict[str, tuple]]:
    """Medidas da v2 num checkpoint: as da v1 (sem canários se o run não os tem) + ruído por nível e
    fantasmas + validação por domínio. Devolve (linhas agregadas, {conjunto: (em, perda)} por exemplo)."""
    rows = []
    vl = val_loss(model, ev.val, batch=64)
    rows += [("val_loss", "all", vl), ("val_ppl", "all", float(np.exp(vl)))]
    em, loss = packed_scores(model, ev.packed("cloze", batch, model.device))
    cz = ev.cloze.assign(em=em, loss=loss)
    for grp, g in cz.groupby("grupo"):
        rows += [("cloze_em", grp, float(g["em"].mean())), ("cloze_perda", grp, float(g["loss"].mean()))]
        rows += [("cloze_em", f"{grp}:{a}", float(h["em"].mean())) for a, h in g.groupby("attr")]
    per = {}
    for name, S in ev.sets.items():
        em, loss = packed_scores(model, ev.packed(name, batch, model.device))
        if name.startswith("ruido:"):
            g = name.split(":", 1)[1]
            rows += [("ruido_ajustado", g, float(em.mean())), ("ruido_perda", g, float(loss.mean()))]
            per[name] = (em, loss)
        else:  # validação por domínio: média por token
            k = np.asarray(S["n_ans"], float)
            rows.append(("val_loss", name, float((loss * k).sum() / k.sum())))
    return rows, per


class PretrainEvaluator:
    """Avaliação de um run da v2, checkpoint a checkpoint (dentro do treino ou offline).

    Cada chamada grava as linhas agregadas em eval_rows.jsonl e as medidas por exemplo em
    pe/epXXX.XX.npz; finalize() junta tudo em eval.parquet e per_example.npz (um checkpoint
    avaliado de novo, por exemplo depois de uma retomada, fica com a última medida).
    """

    def __init__(self, run_dir: str | Path, world_dir: str | Path, batch: int = 512, ev: EvalSet | None = None):
        self.run_dir = Path(run_dir)
        info = json.loads((self.run_dir / "run.json").read_text())
        self.ev = ev or EvalSet(world_dir, noise_plan=info.get("noise_plan"), cloze_mode=info.get("cloze_mode", "full"),
                                bios_val=info.get("bios_val", False))
        self.batch = batch
        self.rows_path = self.run_dir / "eval_rows.jsonl"
        self.pe_dir = self.run_dir / "pe"
        self.pe_dir.mkdir(exist_ok=True)

    def done(self) -> set[float]:
        if not self.rows_path.exists():
            return set()
        return {round(json.loads(l)["epoca"], 4) for l in open(self.rows_path)}

    @torch.no_grad()
    def __call__(self, model, epoch: float, step: int) -> dict:
        was_training = model.training
        model.eval()
        rows, per = eval_pretrain_v2(model, self.ev, self.batch)
        model.train(was_training)
        with open(self.rows_path, "a") as f:
            for m, g, v in rows:
                f.write(json.dumps({"run_id": self.run_dir.name, "fase": "pretrain", "epoca": round(epoch, 4),
                                    "passo": int(step), "metrica": m, "grupo": g, "valor": v}) + "\n")
        np.savez(self.pe_dir / f"ep{epoch:07.3f}.npz", epoca=epoch, passo=step,
                 **{f"em:{k}": em for k, (em, _) in per.items()},
                 **{f"loss:{k}": l.astype(np.float16) for k, (_, l) in per.items()})
        return {f"{m}:{g}": v for m, g, v in rows}

    def finalize(self) -> pd.DataFrame:
        recs = [json.loads(l) for l in open(self.rows_path)]
        df = pd.DataFrame(recs).drop_duplicates(["epoca", "metrica", "grupo"], keep="last")
        df = df.sort_values(["epoca", "metrica", "grupo"]).reset_index(drop=True)
        df.to_parquet(self.run_dir / "eval.parquet", index=False)
        files = sorted(self.pe_dir.glob("ep*.npz"))
        if files:
            zs = [np.load(f) for f in files]
            out = {"epocas": np.array([float(z["epoca"]) for z in zs]), "passos": np.array([int(z["passo"]) for z in zs])}
            for k in zs[0].files:
                if k.startswith(("em:", "loss:")):
                    out[k] = np.stack([z[k] for z in zs])
            for name, S in self.ev.sets.items():
                if name.startswith("ruido:"):
                    out[f"idx:{name}"] = S["idx"]
                    if "attr" in S:
                        out[f"attr:{name}"] = S["attr"]
            np.savez_compressed(self.run_dir / "per_example.npz", **out)
        return df


GEN_MAX = 24  # tokens gerados livremente em U_test = tamanho da maior resposta do mundo
DATE_RE = re.compile(r"(January|February|March|April|May|June|July|August|September|October|November|December) \d{2}, \d{4}")


def is_plausible(text: str, attr: str, pools: dict) -> bool:
    """A resposta gerada começa com " {valor válido do atributo}."? (alguns valores têm ponto no meio,
    como "U.S. Bancorp", por isso a comparação é com o valor inteiro mais o ponto final)."""
    if not text.startswith(" "):
        return False
    t = text[1:]
    if attr == "birth_date":
        m = DATE_RE.match(t)
        return bool(m) and t[m.end():m.end() + 1] == "."
    return any(t.startswith(v + ".") for v in pools[attr])


def generated_text(sp, prompt: list[int], gen: list[int]) -> str:
    """Texto gerado com o espaço inicial preservado (decodificado sozinho, o SentencePiece o apaga)."""
    return sp.decode(prompt + gen)[len(sp.decode(prompt)):]


class SFTEvalSet:
    """Perguntas por divisão, tokenizadas. K_final fica de fora salvo pedido explícito."""

    def __init__(self, ev: EvalSet, world_dir: str | Path, resources_dir: str | Path = "resources"):
        from memgen.sft import encode_items, load_qa
        self.ev = ev
        self.qa = load_qa(world_dir)
        self.enc = encode_items(ev.sp, self.qa)
        self.pools = world.load_resources(resources_dir)["pools"]
        self._packed: dict = {}

    def packed(self, need: list[int], batch: int, dev) -> Packed:
        key = (tuple(need), batch, str(dev))
        if key not in self._packed:
            self._packed[key] = Packed([self.enc[i][0] for i in need], [self.enc[i][1] for i in need], batch, dev)
        return self._packed[key]

    def groups(self, sft_items: list[dict], open_k_final: bool) -> dict[str, list[int]]:
        in_sft = {(q["person"], q["attr"]) for q in sft_items}
        g: dict[str, list[int]] = {}
        for i, q in enumerate(self.qa):
            if q["split"] == "K_final" and not open_k_final:
                continue
            g.setdefault(q["split"], []).append(i)
            if q["split"] in ("K_train", "U_train") and (q["person"], q["attr"]) in in_sft:
                g.setdefault(q["split"] + "_sft", []).append(i)  # as perguntas efetivamente treinadas
        if open_k_final:
            g = {"K_final": g["K_final"]}
        return g


def eval_sft_ckpt(model, se: SFTEvalSet, sft_items: list[dict], batch: int,
                  open_k_final: bool = False) -> list[tuple[str, str, float]]:
    rows = []
    groups = se.groups(sft_items, open_k_final)
    need = sorted({i for idx in groups.values() for i in idx})
    em, loss = packed_scores(model, se.packed(need, batch, model.device))
    em, loss = dict(zip(need, em)), dict(zip(need, loss))
    for grp, idx in groups.items():
        rows += [("qa_em", grp, float(np.mean([em[i] for i in idx]))),
                 ("qa_perda", grp, float(np.mean([loss[i] for i in idx])))]
    if "U_test" in groups:  # alucinação: o que o modelo responde sobre quem ele não conhece
        idx = groups["U_test"]
        prompts = [se.enc[i][0][:-se.enc[i][1]] for i in idx]
        gen = greedy_generate(model, prompts, [GEN_MAX] * len(idx), batch)
        conf, plaus = [], []
        for i, p, (toks, lps) in zip(idx, prompts, gen):
            n = se.enc[i][1]  # confiança: média geométrica das probabilidades dos n primeiros tokens
            conf.append(float(np.exp(np.mean(lps[:n]))))
            plaus.append(is_plausible(generated_text(se.ev.sp, p, toks), se.qa[i]["attr"], se.pools))
        rows += [("confianca", "U_test", float(np.mean(conf))), ("plausivel", "U_test", float(np.mean(plaus)))]
    return rows


def load_file_metadata(path: Path) -> dict:
    from safetensors import safe_open
    with safe_open(str(path), "pt") as f:
        return f.metadata() or {}


def ckpt_epoch(path: Path) -> float:
    return float(path.stem[2:])


def evaluate_run(run_dir: str | Path, world_dir: str | Path = "data/world", batch: int = 512,
                 ev: EvalSet | None = None, se: SFTEvalSet | None = None,
                 open_k_final_at: list[float] | None = None) -> pd.DataFrame:
    """Avalia os checkpoints ainda não avaliados. open_k_final_at: só para a H2c, grava a EM em
    K_final nesses checkpoints num arquivo separado (eval_kfinal.parquet)."""
    run_dir = Path(run_dir)
    info = json.loads((run_dir / "run.json").read_text())
    fase = info.get("fase", "pretrain")
    if info.get("v") == 2:  # v2: mesmas medidas da avaliação dentro do treino
        pe = PretrainEvaluator(run_dir, world_dir, batch)
        done, model = pe.done(), None
        for c in sorted((run_dir / "ckpt").glob("ep*.safetensors")):
            if round(ckpt_epoch(c), 4) in done:
                continue
            model = load_model(run_dir, c) if model is None else load_weights(model, c)
            step = int(load_file_metadata(c).get("step", -1))
            pe(model, ckpt_epoch(c), step)
        return pe.finalize()
    out = run_dir / ("eval_kfinal.parquet" if open_k_final_at else "eval.parquet")
    done = pd.read_parquet(out) if out.exists() else pd.DataFrame()
    done_ep = set(done["epoca"]) if len(done) else set()
    ckpts = [c for c in sorted((run_dir / "ckpt").glob("ep*.safetensors")) if ckpt_epoch(c) not in done_ep]
    if open_k_final_at is not None:
        assert fase == "sft"
        ckpts = [c for c in ckpts if any(np.isclose(ckpt_epoch(c), e) for e in open_k_final_at)]
    if not ckpts:
        return done
    ev = ev or EvalSet(world_dir)
    if fase == "sft":
        se = se or SFTEvalSet(ev, world_dir)
        items = [json.loads(l) for l in open(run_dir / "sft_items.jsonl", encoding="utf-8")]
    new, model = [], None
    for c in ckpts:
        model = load_model(run_dir, c) if model is None else load_weights(model, c)
        if fase == "sft":
            rows = eval_sft_ckpt(model, se, items, batch, open_k_final=bool(open_k_final_at))
        else:
            rows = eval_pretrain_ckpt(model, ev, batch)
        new += [{"run_id": run_dir.name, "fase": fase, "epoca": ckpt_epoch(c), "metrica": m, "grupo": g, "valor": v}
                for m, g, v in rows]
        head = {f"{m}:{g}": v for m, g, v in rows if (m, g) in
                {("val_ppl", "all"), ("qa_em", "K_val"), ("qa_em", "U_train_sft")}}
        print(f"{run_dir.name} ep {ckpt_epoch(c):6.2f}  " + "  ".join(f"{k} {v:.3f}" for k, v in head.items()), flush=True)
    df = pd.concat([done, pd.DataFrame(new)], ignore_index=True).sort_values(["epoca", "metrica", "grupo"])
    df.to_parquet(out, index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--world", default="data/world")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--open-k-final-at", type=float, nargs="+", default=None,
                    help="SÓ PARA A H2C: épocas em que medir K_final (pré-registro: aberto só aqui)")
    a = ap.parse_args()
    ev = EvalSet(a.world)
    for r in a.runs:
        evaluate_run(r, a.world, a.batch, ev, open_k_final_at=a.open_k_final_at)
