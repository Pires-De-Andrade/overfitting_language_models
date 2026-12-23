"""Montagem das épocas do pré-treino (seção 2 do planejamento; pré-registro, seção 6).

Uma época = uma passada pelo subconjunto do TinyStories, mais:
  - E biografias novas de cada pessoa de K (texto sorteado de novo a cada época);
  - as cópias dos canários (1, 4 ou 16 por época, conforme o nível; fantasmas nunca entram).

Os documentos (histórias e biografias) são embaralhados, concatenados num fluxo único e
cortados em janelas de 512 tokens, como no llama2.c e no Pythia (sem máscara entre documentos).
Cada cópia de canário abre uma janela própria: [BOS] + 32 tokens na posição 0, e o resto da
janela continua o fluxo. Assim o canário é visto sempre no mesmo contexto da avaliação
([BOS] + 16 tokens → 16 tokens).

Tudo é determinístico a partir de (seed do run, época): rodar de novo dá as mesmas janelas.

v2 (plano main track, Exp. A a D): ruído como FRAÇÃO ρ dos tokens de treino. O ruído é um conjunto
de documentos sem padrão (tokens aleatórios, histórias embaralhadas ou biografias com atributos
sorteados), cada um repetido d vezes por época, que entram no fluxo como as histórias (sem janela
própria, como num corpus real). Com vários níveis de dose no mesmo run (Exp. C e D), cada nível tem
o mesmo número de documentos únicos. Os tokens de ruído por época são ρ/(1-ρ) vezes os tokens limpos,
então os dados limpos são os mesmos em todo ρ e a época continua sendo "uma passada pelos dados
limpos". O ruído pode ser desligado a partir de uma época (Exp. B, remoção contrafactual).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from memgen import world

NOISE_TYPES = ("tokens", "shuffled", "bios")
NOISE_FILE = {"tokens": "noise_tokens.npz", "shuffled": "noise_shuffled.npz", "bios": "noise_bios.npz"}
MAX_PROBES = {"tokens": 1000, "shuffled": 1000, "bios": 500}  # exemplos medidos por nível (os primeiros)


def noise_pool(world_dir: str | Path, kind: str, bos: int) -> dict:
    """Reservatório de um tipo de ruído: documentos ([BOS] + conteúdo) do treino e dos fantasmas."""
    z = np.load(Path(world_dir) / NOISE_FILE[kind])
    if kind == "bios":
        tok, off, n = z["tokens"], z["offsets"], int(z["n_pool"])
        docs = [tok[off[i]:off[i + 1]] for i in range(len(off) - 1)]
        return {"docs": docs[:n], "ghosts": docs[n:]}
    bos = np.uint16(bos)
    add = lambda a: np.concatenate([np.full((len(a), 1), bos, dtype=np.uint16), a], axis=1)
    return {"docs": add(z["seqs"]), "ghosts": add(z["ghosts"])}


def noise_plan(world_dir: str | Path, subset_tokens: int, bios_per_person: int, noise: dict,
               use_canaries: bool = False) -> dict | None:
    """Quantos documentos de ruído únicos cada nível de dose recebe, e quais (índices do reservatório).

    noise = {"type": tokens|shuffled|bios, "rho": fração dos tokens, "doses": [d, ...]}.
    Tokens limpos por época = histórias + E biografias por pessoa de K (comprimento médio do mundo)
    + canários antigos, se ligados. Tokens de ruído = ρ/(1-ρ) × limpos, divididos igualmente entre
    os níveis em número de documentos únicos: n = ruído / (comprimento do documento × Σd).
    O nível j usa o bloco j do reservatório, a partir do início, então os conjuntos são aninhados
    entre valores de ρ (o de ρ menor é prefixo do de ρ maior).
    """
    if not noise or noise.get("type", "none") == "none" or noise.get("rho", 0) <= 0:
        return None
    kind, rho, doses = noise["type"], float(noise["rho"]), [int(d) for d in noise["doses"]]
    assert kind in NOISE_TYPES and 0 < rho < 1 and all(d >= 1 for d in doses)
    m = json.loads((Path(world_dir) / "manifest.json").read_text())
    stories = m["tokens"]["train_subsets"][str(subset_tokens)]
    n_known = sum(v for k, v in m["people"].items() if k.startswith("K"))
    clean = stories + bios_per_person * n_known * (m["bio_tokens"]["mean"] + 1)  # +1: o BOS de cada biografia
    if use_canaries:
        clean += sum(int(l) * n for l, n in m["canaries"]["levels"].items()) * (1 + world_canary_len(m))
    nm = m["noise"][kind]
    doc_len = nm.get("doc_tokens") or nm["doc_tokens_mean"]
    total = rho / (1 - rho) * clean
    n = int(total // (doc_len * sum(doses)))
    if n < 1:
        raise ValueError(f"ρ = {rho} pequeno demais: nenhum documento de ruído")
    R = nm["pool"] // len(doses)
    if n > R:
        raise ValueError(f"reservatório de ruído pequeno: {n} documentos por nível, bloco de {R}")
    levels = [{"name": f"d{d}", "dose": d, "start": j * R, "n": n,
               "probes": min(n, MAX_PROBES[kind])} for j, d in enumerate(doses)]
    if len(set(doses)) < len(doses):
        raise ValueError("doses repetidas no mesmo run")
    return {"type": kind, "rho": rho, "doses": doses, "levels": levels, "clean_tokens": float(clean),
            "noise_tokens": float(n * doc_len * sum(doses)), "doc_tokens": float(doc_len),
            "rho_real": float(n * doc_len * sum(doses) / (clean + n * doc_len * sum(doses))),
            "off_from": noise.get("off_from")}


def world_canary_len(m: dict) -> int:
    return int(m["config"]["canaries"]["length"])


class PretrainData:
    def __init__(self, world_dir: str | Path, resources_dir: str | Path, subset_tokens: int,
                 bios_per_person: int, use_canaries: bool = True, seq_len: int = 512,
                 noise: dict | None = None):
        import sentencepiece as spm
        world_dir = Path(world_dir)
        manifest = json.loads((world_dir / "manifest.json").read_text())
        n_stories = manifest["stories"]["train_subsets_n_stories"][str(subset_tokens)]
        ts = np.load(world_dir / "ts_train.npz")
        offsets = ts["offsets"][: n_stories + 1]
        self.story_tokens = ts["tokens"][: offsets[-1]]
        self.story_offsets = offsets
        self.sp = spm.SentencePieceProcessor(model_file=str(world_dir / "tokenizer.model"))
        self.bos = self.sp.bos_id()
        self.templates = world.load_resources(resources_dir)["templates"]
        people = json.loads((world_dir / "people.json").read_text())
        self.known = [p for p in people if p["group"] == "K"]
        self.E = bios_per_person
        self.seq_len = seq_len
        c = np.load(world_dir / "canaries.npz")
        self.canaries, self.levels = c["canaries"], c["levels"]
        self.use_canaries = use_canaries
        self.noise = noise_plan(world_dir, subset_tokens, bios_per_person, noise or {}, use_canaries)
        self.noise_docs, self.noise_copies = [], np.zeros(0, dtype=np.int64)
        if self.noise:
            pool = noise_pool(world_dir, self.noise["type"], self.bos)["docs"]
            self.noise_docs = [np.asarray(pool[lv["start"] + i], dtype=np.uint16)
                               for lv in self.noise["levels"] for i in range(lv["n"])]
            self.noise_copies = np.concatenate([np.full(lv["n"], lv["dose"]) for lv in self.noise["levels"]])

    def noise_on(self, epoch: int) -> bool:
        off = self.noise and self.noise.get("off_from")
        return bool(self.noise) and not (off is not None and epoch >= off)

    # -------------------------------------------------------------------------------
    def bios(self, seed: int, epoch: int) -> list[list[int]]:
        """E biografias por pessoa de K, com texto sorteado a partir de (seed, época, pessoa)."""
        texts = []
        for p in self.known:
            rng = random.Random(f"bio-{seed}-{epoch}-{p['id']}")
            texts += [world.render_bio(p, self.templates, rng) for _ in range(self.E)]
        return [[self.bos] + ids for ids in self.sp.encode(texts, num_threads=16)]

    def canary_copies(self) -> np.ndarray:
        """Índices dos canários repetidos conforme o nível (duplicação por época); fantasmas fora."""
        if not self.use_canaries:
            return np.zeros(0, dtype=np.int64)
        return np.repeat(np.arange(len(self.levels)), self.levels)

    def epoch(self, seed: int, epoch: int) -> np.ndarray:
        """Janelas da época, já embaralhadas: array [n_janelas, seq_len] de uint16."""
        rng = np.random.default_rng([seed, epoch])
        L = self.seq_len

        # 1. Documentos: histórias (fatias do array) + biografias desta época + cópias do ruído, em
        #    ordem aleatória.
        n_st = len(self.story_offsets) - 1
        bios = self.bios(seed, epoch)
        noise_idx = np.repeat(np.arange(len(self.noise_docs)), self.noise_copies) if self.noise_on(epoch) \
            else np.zeros(0, dtype=np.int64)
        n_doc = n_st + len(bios)
        order = rng.permutation(n_doc + len(noise_idx))
        parts = []
        for i in order:
            if i < n_st:
                parts.append(self.story_tokens[self.story_offsets[i]: self.story_offsets[i + 1]])
            elif i < n_doc:
                parts.append(np.asarray(bios[i - n_st], dtype=np.uint16))
            else:
                parts.append(self.noise_docs[noise_idx[i - n_doc]])
        stream = np.concatenate(parts)

        # 2. Tipos de janela: comum (só fluxo) ou com canário (canário + continuação do fluxo).
        copies = self.canary_copies()
        canary_len = 1 + self.canaries.shape[1]  # [BOS] + 32
        n_canary = len(copies)
        n_plain = (len(stream) - n_canary * (L - canary_len)) // L  # descarta a sobra do fim (< 512)
        kinds = np.concatenate([np.full(n_plain, -1), rng.permutation(copies)])
        kinds = kinds[rng.permutation(len(kinds))]

        # 3. Preenche as janelas na ordem sorteada, consumindo o fluxo.
        out = np.empty((len(kinds), L), dtype=np.uint16)
        pos = 0
        for w, k in enumerate(kinds):
            if k < 0:
                out[w] = stream[pos: pos + L]
                pos += L
            else:
                out[w, 0] = self.bos
                out[w, 1:canary_len] = self.canaries[k]
                n = L - canary_len
                out[w, canary_len:] = stream[pos: pos + n]
                pos += n
        assert pos <= len(stream)
        return out

    def stats(self, seed: int = 0) -> dict:
        x = self.epoch(seed, 0)
        n_bio_tok = sum(len(b) for b in self.bios(seed, 0))
        s = {"windows": int(len(x)), "tokens": int(x.size), "story_tokens": int(self.story_offsets[-1]),
             "bio_tokens": n_bio_tok, "bio_frac": n_bio_tok / x.size,
             "canary_windows": int(len(self.canary_copies()))}
        if self.noise:
            n_tok = int(sum(len(d) * c for d, c in zip(self.noise_docs, self.noise_copies)))
            s |= {"noise_tokens": n_tok, "noise_frac": n_tok / x.size, "noise_docs": len(self.noise_docs)}
        return s
