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
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from memgen import world


class PretrainData:
    def __init__(self, world_dir: str | Path, resources_dir: str | Path, subset_tokens: int,
                 bios_per_person: int, use_canaries: bool = True, seq_len: int = 512):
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

        # 1. Documentos: histórias (fatias do array) + biografias desta época, em ordem aleatória.
        n_st = len(self.story_offsets) - 1
        bios = self.bios(seed, epoch)
        order = rng.permutation(n_st + len(bios))
        parts = []
        for i in order:
            if i < n_st:
                parts.append(self.story_tokens[self.story_offsets[i]: self.story_offsets[i + 1]])
            else:
                parts.append(np.asarray(bios[i - n_st], dtype=np.uint16))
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
        return {"windows": int(len(x)), "tokens": int(x.size), "story_tokens": int(self.story_offsets[-1]),
                "bio_tokens": n_bio_tok, "bio_frac": n_bio_tok / x.size,
                "canary_windows": int(len(self.canary_copies()))}
