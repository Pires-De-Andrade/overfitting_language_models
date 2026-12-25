"""Construção do mundo de dados (seção 1 do planejamento).

O "mundo" é tudo o que o modelo lê e tudo o que usamos para medir:
  1. Histórias do TinyStoriesV2 (deduplicadas, divididas por história, subconjuntos aninhados).
  2. Pessoas inventadas com 6 atributos: K (conhecidas, entram no pré-treino) e U (desconhecidas).
  3. Perguntas e respostas sobre essas pessoas, para o SFT, divididas por pessoa.
  4. Canários: sequências de tokens aleatórios, o análogo do "rótulo aleatório".
  5. O tokenizador (SentencePiece BPE, 4.096 tokens).

Tudo é determinístico a partir de configs/world.yaml. Uso:
    python -m memgen.world configs/world.yaml

Com um bloco "corpus" no config (configs/world_web.yaml), os documentos vêm de arquivos parquet (ex.:
FineWeb-Edu) em vez do TinyStories; o resto da construção é o mesmo. Sem o bloco, nada muda.
"""
from __future__ import annotations

import calendar
import hashlib
import json
import random
import sys
import urllib.request
from pathlib import Path

import numpy as np
import yaml

ATTRS = ["birth_date", "birth_place", "university", "major", "company", "current_location"]

# Fonte de cada atributo em resources/pools (a data é gerada, não sorteada de lista).
POOL_FILE = {
    "birth_place": "cities",
    "current_location": "cities",  # Zucchet: sorteada independentemente da empresa
    "university": "universities",
    "major": "majors",
    "company": "companies",
}

# Perguntas do SFT: formato exato de Physics of Language Models 3.1 (Allen-Zhu & Li, seção 2).
QUESTIONS = {
    "birth_date": "What is the birth date of {NAME}?",
    "birth_place": "What is the birth city of {NAME}?",
    "university": "Which university did {NAME} study?",
    "major": "What major did {NAME} study?",
    "company": "Which company did {NAME} work for?",
    "current_location": "Where did {NAME} work?",
}

BIO_TOKEN = "<bio>"


# ----------------------------------------------------------------------------- utilidades
def load_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_lines(path: Path) -> list[str]:
    return [s for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def load_resources(res_dir: str | Path) -> dict:
    res_dir = Path(res_dir)
    return {
        "templates": json.loads((res_dir / "templates.json").read_text(encoding="utf-8")),
        "pools": {a: read_lines(res_dir / "pools" / f"{f}.txt") for a, f in POOL_FILE.items()},
        "first": read_lines(res_dir / "names" / "first.txt"),
        "last": read_lines(res_dir / "names" / "last.txt"),
    }


# ----------------------------------------------------------------------------- TinyStories
def download_tinystories(cfg: dict) -> list[Path]:
    raw = Path(cfg["paths"]["raw"]) / "tinystories"
    raw.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in cfg["tinystories"]["files"]:
        p = raw / name
        if not p.exists():
            print(f"baixando {name} ...", flush=True)
            urllib.request.urlretrieve(f"{cfg['tinystories']['url']}/{name}", p)
        paths.append(p)
    return paths


def read_stories(paths: list[Path], separator: str) -> list[str]:
    stories = []
    for p in paths:
        for s in p.read_text(encoding="utf-8").split(separator):
            s = s.strip()
            if s:
                stories.append(s)
    return stories


def read_corpus(cfg: dict) -> tuple[list[str], dict]:
    """Documentos do corpus e a seção do config com os cortes (val, teste, subconjuntos, tokenizador).

    Sem "corpus" no config: TinyStories, exatamente como antes. Com "corpus": arquivos parquet baixados de
    corpus.url (coluna corpus.text_field), na ordem dos arquivos, até corpus.max_docs documentos."""
    c = cfg.get("corpus")
    if c is None:
        ts = cfg["tinystories"]
        return read_stories(download_tinystories(cfg), ts["separator"]), ts
    import pyarrow.parquet as pq
    raw = Path(cfg["paths"]["raw"]) / c["name"]
    raw.mkdir(parents=True, exist_ok=True)
    docs = []
    for name in c["files"]:
        p = raw / name.replace("/", "__")
        if not p.exists():
            print(f"baixando {name} ...", flush=True)
            tmp = p.with_suffix(".part")
            urllib.request.urlretrieve(f"{c['url']}/{name}", tmp)
            tmp.rename(p)
        for batch in pq.ParquetFile(p).iter_batches(batch_size=10_000, columns=[c["text_field"]]):
            docs += [x.strip() for x in batch.column(0).to_pylist() if x and x.strip()]
            if len(docs) >= c.get("max_docs", float("inf")):
                return docs[:c["max_docs"]], c
    return docs, c


def dedup(stories: list[str]) -> list[str]:
    """Remove duplicatas exatas, comparando o texto normalizado (espaços e maiúsculas).

    Uma história repetida em treino e validação seria vazamento (Lee et al. 2022).
    Mantém a primeira ocorrência.
    """
    seen, out = set(), []
    for s in stories:
        key = hashlib.md5(" ".join(s.split()).lower().encode()).digest()
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


# ----------------------------------------------------------------------------- pessoas
def format_date(year: int, month: int, day: int) -> str:
    # Mesmo formato do alex-karev ("August 05, 1997"). Como no Zucchet, ano, mês e dia são
    # independentes, então datas impossíveis (ex.: 31 de fevereiro) são permitidas.
    return f"{calendar.month_name[month]} {day:02d}, {year}"


def make_people(cfg: dict, res: dict, rng: random.Random) -> list[dict]:
    """Sorteia a população, os atributos, o grupo (K/U), a divisão e os templates de cada pessoa."""
    pc = cfg["people"]
    n_total = pc["n_known"] + pc["n_unknown"]
    y0, y1 = pc["year_range"]

    names: set[str] = set()
    people = []
    while len(people) < n_total:
        # Nome completo (primeiro + do meio + sobrenome) único, como no Zucchet.
        name = f"{rng.choice(res['first'])} {rng.choice(res['first'])} {rng.choice(res['last'])}"
        if name in names:
            continue
        names.add(name)
        attrs = {a: rng.choice(res["pools"][a]) for a in POOL_FILE}
        attrs["birth_date"] = format_date(rng.randint(y0, y1), rng.randint(1, 12), rng.randint(1, 31))
        # Divisão 20/5 dos 25 templates, feita por pessoa e por atributo (Zucchet, ap. B.2):
        # os 5 retidos desta pessoa podem aparecer para outras pessoas, mas nunca para ela.
        tpl = {}
        for a in ATTRS:
            order = list(range(len(res["templates"][a])))
            rng.shuffle(order)
            k = pc["n_train_templates"]
            tpl[a] = {"train": sorted(order[:k]), "heldout": sorted(order[k:])}
        people.append({"id": len(people), "name": name, "attrs": {a: attrs[a] for a in ATTRS}, "templates": tpl})

    # Grupo e divisão: a ordem de sorteio já é aleatória, então basta cortar em blocos.
    splits = [("K", s, n) for s, n in pc["known_splits"].items()] + [("U", s, n) for s, n in pc["unknown_splits"].items()]
    assert sum(n for _, _, n in splits) == n_total
    i = 0
    for group, split, n in splits:
        for p in people[i:i + n]:
            p["group"], p["split"] = group, split
        i += n
    return people


# ----------------------------------------------------------------------------- textos
def fill(template: str, name: str, value: str) -> str:
    return template.replace("{NAME}", name).replace("{VAL}", value)


def render_bio(person: dict, templates: dict, rng: random.Random) -> str:
    """Uma biografia nova: um template de treino sorteado por atributo, frases em ordem aleatória.

    Chamada a cada época com uma seed diferente: o fato se repete, o texto não
    (Zucchet; Physics 3.1 mostra que sem essa variação o fato não fica extraível).
    """
    sentences = []
    for a in ATTRS:
        t = templates[a][rng.choice(person["templates"][a]["train"])]
        sentences.append(fill(t, person["name"], person["attrs"][a]))
    rng.shuffle(sentences)
    return f"{BIO_TOKEN} " + " ".join(sentences)


def cloze_items(person: dict, templates: dict, which: str = "heldout") -> list[dict]:
    """Itens de completar: o texto até {VAL} é o prompt; o valor é a resposta esperada.

    which="heldout" usa os 5 templates que esta pessoa nunca viu (mede o fato, não a frase);
    which="train" usa os 20 vistos (mede a memorização da frase).
    """
    items = []
    for a in ATTRS:
        for j in person["templates"][a][which]:
            prefix = templates[a][j].split("{VAL}")[0].replace("{NAME}", person["name"]).rstrip()
            items.append({"person": person["id"], "attr": a, "template": j,
                          "prompt": f"{BIO_TOKEN} {prefix}", "answer": person["attrs"][a]})
    return items


def qa_items(person: dict) -> list[dict]:
    """As 6 perguntas da pessoa. A perda do SFT é calculada só sobre a resposta."""
    return [{"person": person["id"], "split": person["split"], "attr": a,
             "prompt": QUESTIONS[a].replace("{NAME}", person["name"]) + " Answer:",
             "answer": f" {person['attrs'][a]}."}
            for a in ATTRS]


# ----------------------------------------------------------------------------- tokenizador e canários
def train_tokenizer(corpus: Path, prefix: Path, tc: dict) -> None:
    """SentencePiece com os argumentos do llama2.c (tinystories.py, train_vocab)."""
    import sentencepiece as spm
    spm.SentencePieceTrainer.train(
        input=str(corpus), model_prefix=str(prefix), model_type=tc["model_type"],
        vocab_size=tc["vocab_size"], self_test_sample_size=0, input_format="text",
        character_coverage=tc["character_coverage"], num_threads=32, split_digits=tc["split_digits"],
        allow_whitespace_only_pieces=True, byte_fallback=tc["byte_fallback"],
        unk_surface=r" \342\201\207 ", normalization_rule_name="identity",
        user_defined_symbols=tc["user_defined_symbols"], max_sentence_length=1 << 16,
    )


def make_canaries(cfg: dict, sp, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Sequências de IDs sorteados uniformemente entre os tokens comuns do vocabulário.

    Ficam de fora os tokens de controle (BOS/EOS), o desconhecido, os definidos por nós (<bio>)
    e os 256 tokens de byte. Os canários são inseridos direto como IDs, sem passar por texto.
    Devolve (canários [n, length], nível) com nível = duplicação por época, ou 0 = fantasma.
    """
    cc = cfg["canaries"]
    allowed = allowed_ids(cfg, sp)
    levels = np.array([d for d in cc["duplications"] for _ in range(cc["n_per_level"])] + [0] * cc["n_ghost"])
    rng = np.random.default_rng(seed)
    canaries = rng.choice(allowed, size=(len(levels), cc["length"]), replace=True).astype(np.uint16)
    assert len({c.tobytes() for c in canaries}) == len(canaries)
    return canaries, levels


def allowed_ids(cfg: dict, sp) -> np.ndarray:
    """Tokens comuns do vocabulário: sem controle, desconhecido, bytes, não usados e <bio>."""
    return np.array([i for i in range(sp.get_piece_size())
                     if not (sp.is_control(i) or sp.is_unknown(i) or sp.is_byte(i) or sp.is_unused(i)
                             or sp.id_to_piece(i) in cfg["tokenizer"]["user_defined_symbols"])])


def make_noise_tokens(cfg: dict, sp, n: int, length: int, seed: int) -> np.ndarray:
    """Ruído do tipo 1: tokens sorteados uniformemente, como os canários (sem repetir sequência)."""
    rng = np.random.default_rng(seed)
    seqs = rng.choice(allowed_ids(cfg, sp), size=(n, length), replace=True).astype(np.uint16)
    assert len({c.tobytes() for c in seqs}) == n
    return seqs


def make_noise_shuffled(encoded: list[list[int]], n: int, length: int, seed: int, per_doc: int = 1) -> np.ndarray:
    """Ruído do tipo 2: um trecho de `length` tokens de uma história nunca usada no treino, com os
    tokens embaralhados. Preserva a distribuição de unigramas do TinyStories e destrói a sintaxe.
    Uma história por sequência (as primeiras `n` com tamanho suficiente). Com per_doc > 1 (documentos
    longos, como os da web), até per_doc trechos seguidos e sem sobreposição de cada documento."""
    rng = np.random.default_rng(seed)
    out = []
    for ids in encoded:
        body = ids[1:]  # sem o BOS
        if len(body) < length:
            continue
        if per_doc == 1:
            s = rng.integers(0, len(body) - length + 1)
            out.append(rng.permutation(np.asarray(body[s:s + length], dtype=np.uint16)))
        else:
            k = min(per_doc, len(body) // length, n - len(out))
            s = rng.integers(0, len(body) - k * length + 1)
            out += [rng.permutation(np.asarray(body[s + j * length:s + (j + 1) * length], dtype=np.uint16))
                    for j in range(k)]
        if len(out) == n:
            break
    if len(out) < n:
        raise ValueError(f"histórias insuficientes para {n} sequências embaralhadas")
    return np.stack(out)


def make_noise_bios(res: dict, taken: set[str], n: int, rng: random.Random) -> list[dict]:
    """Ruído do tipo 3: biografias de pessoas inventadas com atributos sorteados ("fatos" sem padrão).

    Cada pessoa tem um texto FIXO (uma renderização, como um canário em linguagem natural), com
    qualquer um dos 25 templates por atributo. Guarda, para cada atributo, o prompt (o texto até o
    valor) e a resposta, que viram os itens de memorização por exemplo.
    """
    tpl = res["templates"]
    names, out = set(taken), []
    while len(out) < n:
        name = f"{rng.choice(res['first'])} {rng.choice(res['first'])} {rng.choice(res['last'])}"
        if name in names:
            continue
        names.add(name)
        attrs = {a: rng.choice(res["pools"][a]) for a in POOL_FILE}
        attrs["birth_date"] = format_date(rng.randint(1900, 2100), rng.randint(1, 12), rng.randint(1, 31))
        order = list(ATTRS)
        rng.shuffle(order)
        text, items = BIO_TOKEN, []
        for a in order:
            t = rng.choice(tpl[a])
            head = t.split("{VAL}")[0].replace("{NAME}", name)
            pos = len(text) + 1 + len(head)
            text += " " + fill(t, name, attrs[a])
            assert text[pos - 1] == " " and text[pos:pos + len(attrs[a])] == attrs[a]
            items.append({"attr": a, "prompt": text[:pos].rstrip(), "answer": " " + attrs[a]})
        out.append({"name": name, "attrs": attrs, "text": text, "items": items})
    return out


def encode_stories(sp, stories: list[str]) -> list[list[int]]:
    """Cada história vira [BOS] + tokens, como no llama2.c."""
    return [[sp.bos_id()] + ids for ids in sp.encode(stories, num_threads=32)]


def take_tokens(encoded: list[list[int]], budget: int) -> int:
    """Número de histórias (a partir do início) até completar `budget` tokens."""
    total = 0
    for i, ids in enumerate(encoded):
        if total >= budget:
            return i
        total += len(ids)
    raise ValueError(f"histórias insuficientes para {budget} tokens")


def save_tokens(path: Path, encoded: list[list[int]]) -> None:
    lengths = np.array([len(x) for x in encoded], dtype=np.int64)
    np.savez(path, tokens=np.concatenate([np.array(x, dtype=np.uint16) for x in encoded]),
             offsets=np.concatenate([[0], np.cumsum(lengths)]))


# ----------------------------------------------------------------------------- construção
def build(cfg_path: str | Path) -> dict:
    cfg = load_config(cfg_path)
    out = Path(cfg["paths"]["out"])
    out.mkdir(parents=True, exist_ok=True)
    res = load_resources(cfg["paths"]["resources"])
    seed = cfg["seed"]
    tc = cfg["tokenizer"]

    # 1. Histórias (ou documentos do corpus): ler, deduplicar, embaralhar.
    stories, ts = read_corpus(cfg)
    n_raw = len(stories)
    stories = dedup(stories)
    order = np.random.default_rng(seed).permutation(len(stories))
    stories = [stories[i] for i in order]
    print(f"histórias: {n_raw} lidas, {len(stories)} após deduplicação", flush=True)

    # Reserva um bloco inicial (folgado) para validação e teste: o tokenizador nunca o vê.
    est = tc["chars_per_token_estimate"]
    def n_by_chars(seq, n_chars):
        acc = 0
        for i, s in enumerate(seq):
            if acc >= n_chars:
                return i
            acc += len(s)
        return len(seq)
    n_heldout = n_by_chars(stories, 2 * (ts["val_tokens"] + ts["test_tokens"]) * est)
    heldout_pool, train_pool = stories[:n_heldout], stories[n_heldout:]

    # 2. Pessoas, biografias e perguntas.
    rng = random.Random(seed)
    people = make_people(cfg, res, rng)
    (out / "people.json").write_text(json.dumps(people, ensure_ascii=False))

    # 3. Tokenizador: ~20M tokens de histórias de treino + biografias de K + só os nomes de U.
    corpus = out / "tokenizer_corpus.txt"
    # O corpus do tokenizador fica fixo (20M) mesmo quando a lista de subconjuntos cresce: assim o
    # tokenizador, os canários e os subconjuntos antigos continuam idênticos aos da v1.
    n_tok_stories = n_by_chars(train_pool, ts.get("tokenizer_tokens", max(ts["train_tokens"])) * est)
    with open(corpus, "w", encoding="utf-8") as f:
        for s in train_pool[:n_tok_stories]:
            f.write(s + "\n")
        bio_rng = random.Random(seed + 1)
        for p in people:
            if p["group"] == "K":
                for _ in range(tc["bios_per_known"]):
                    f.write(render_bio(p, res["templates"], bio_rng) + "\n")
            else:
                f.write(p["name"] + "\n")  # nomes de U sem atributos: tokenização igual, sem vazar fatos
    train_tokenizer(corpus, out / "tokenizer", tc)
    corpus.unlink()

    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=str(out / "tokenizer.model"))

    # 4. Tokenização e cortes exatos por número de tokens.
    held_enc = encode_stories(sp, heldout_pool)
    n_val = take_tokens(held_enc, ts["val_tokens"])
    n_test = take_tokens(held_enc[n_val:], ts["test_tokens"])
    save_tokens(out / "ts_val.npz", held_enc[:n_val])
    save_tokens(out / "ts_test.npz", held_enc[n_val:n_val + n_test])

    need = n_by_chars(train_pool, 1.5 * max(ts["train_tokens"]) * est)
    train_enc = encode_stories(sp, train_pool[:need])
    subsets = {str(b): take_tokens(train_enc, b) for b in ts["train_tokens"]}
    save_tokens(out / "ts_train.npz", train_enc[:max(subsets.values())])

    # 5. Canários e perguntas.
    canaries, levels = make_canaries(cfg, sp, seed + 2)
    np.savez(out / "canaries.npz", canaries=canaries, levels=levels)
    with open(out / "qa.jsonl", "w", encoding="utf-8") as f:
        for p in people:
            for item in qa_items(p):
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # 6. Ruído da v2 (plano main track, Exp. A): três tipos, cada um com um reservatório grande e
    #    fantasmas. Os runs usam prefixos do reservatório, então os conjuntos são aninhados entre ρ.
    noise_meta = {}
    if "noise" in cfg:
        nc = cfg["noise"]
        tok = make_noise_tokens(cfg, sp, nc["pool"] + nc["n_ghost"], nc["length"], seed + nc["seed_offset"])
        np.savez(out / "noise_tokens.npz", seqs=tok[:nc["pool"]], ghosts=tok[nc["pool"]:])
        extra = train_enc[max(subsets.values()):]  # histórias de treino fora de todos os subconjuntos
        shuf = make_noise_shuffled(extra, nc["pool"] + nc["n_ghost"], nc["length"], seed + nc["seed_offset"] + 1,
                                   nc.get("shuffled_per_doc", 1))
        np.savez(out / "noise_shuffled.npz", seqs=shuf[:nc["pool"]], ghosts=shuf[nc["pool"]:])
        bios = make_noise_bios(res, {p["name"] for p in people}, nc["bio_pool"] + nc["n_ghost"],
                               random.Random(seed + nc["seed_offset"] + 2))
        enc = [[sp.bos_id()] + ids for ids in sp.encode([b["text"] for b in bios], num_threads=32)]
        lens = np.array([len(x) for x in enc])
        np.savez(out / "noise_bios.npz", tokens=np.concatenate([np.array(x, dtype=np.uint16) for x in enc]),
                 offsets=np.concatenate([[0], np.cumsum(lens)]), n_pool=nc["bio_pool"])
        (out / "noise_bios.json").write_text(json.dumps(bios, ensure_ascii=False))
        noise_meta = {"tokens": {"pool": nc["pool"], "ghosts": nc["n_ghost"], "doc_tokens": 1 + nc["length"]},
                      "shuffled": {"pool": nc["pool"], "ghosts": nc["n_ghost"], "doc_tokens": 1 + nc["length"],
                                   "source_stories": int(len(extra))},
                      "bios": {"pool": nc["bio_pool"], "ghosts": nc["n_ghost"],
                               "doc_tokens_mean": float(lens[:nc["bio_pool"]].mean())}}

    # 7. Estatísticas e manifesto (hash de cada arquivo: prova de que o mundo não mudou).
    bio_rng = random.Random(seed + 3)
    bio_lens = [len(sp.encode(render_bio(p, res["templates"], bio_rng)))
                for p in people if p["group"] == "K" for _ in range(3)]
    n_chars = sum(len(s) for s in train_pool[:subsets[str(max(ts["train_tokens"]))]])
    manifest = {
        "config": cfg,
        "stories": {"raw": n_raw, "after_dedup": len(stories), "val": n_val, "test": n_test,
                    "train_subsets_n_stories": subsets},
        "tokens": {"val": int(sum(map(len, held_enc[:n_val]))), "test": int(sum(map(len, held_enc[n_val:n_val + n_test]))),
                   "train_subsets": {b: int(sum(map(len, train_enc[:n]))) for b, n in subsets.items()}},
        "chars_per_token_measured": n_chars / sum(map(len, train_enc[:subsets[str(max(ts['train_tokens']))]])),
        "bio_tokens": {"mean": float(np.mean(bio_lens)), "min": int(min(bio_lens)), "max": int(max(bio_lens))},
        "people": {s: sum(p["split"] == s for p in people)
                   for s in list(cfg["people"]["known_splits"]) + list(cfg["people"]["unknown_splits"])},
        "canaries": {"n": int(len(canaries)), "levels": {str(l): int((levels == l).sum()) for l in np.unique(levels)}},
        "noise": noise_meta,
        "files": {f.name: sha256(f) for f in sorted(out.iterdir()) if f.is_file() and f.name != "manifest.json"},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest


if __name__ == "__main__":
    m = build(sys.argv[1] if len(sys.argv) > 1 else "configs/world.yaml")
    print(json.dumps({k: v for k, v in m.items() if k not in ("config", "files")}, indent=2, ensure_ascii=False))
