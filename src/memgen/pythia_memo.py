"""Exp. F: quando o Pythia memoriza sequências da Pile, em função do número de duplicatas.

Pergunta: o expoente α de t_mem ∝ d^(-α), medido no mundo sintético (Exp. D), aparece em escala real?
Só inferência em checkpoints públicos do Pythia (160M a 1,4B, Pile padrão, não deduplicada).

Dados (públicos no HF Hub; revisões fixadas nas constantes *_SRC):
  EleutherAI/pile-duped-pythia-random-sampled
      5M sequências de treino sorteadas ao acaso (3,4% das 146.432.000). Colunas: Index (posição da
      sequência na ordem de treino), Tokens (os 64 primeiros tokens) e o escore de memorização de
      Biderman et al. (2023) no checkpoint final de cada tamanho (70M ... 12B; 1,0 = memorizada).
  usvsnsp/generation-num-duplicates, split duped
      Para cada uma das 146.432.000 sequências (sequence_id = Index), quantas vezes a continuação de 32
      tokens (tokens 32..63) aparece na Pile de treino, em qualquer posição de qualquer sequência (conta a
      própria; mínimo 1). É o `sequence_duplicates` de Prashanth et al. (2024).
  usvsnsp/duped-num-duplicates
      Contagem anterior do mesmo pipeline (Index, Counts), sempre <= a de cima e diferente em ~10% das
      sequências. Vai junto como dup_count_alt, para sensibilidade.
  EleutherAI/pile-standard-pythia-preshuffled
      A Pile tokenizada na ordem exata do treino (600 GB). Não é baixada: o prepare lê 128 bytes de
      algumas sequências por HTTP e confere que Index i é mesmo a sequência i do treino.

Ordem do treino: o passo k usa as sequências 1024k ... 1024k+1023, e o checkpoint stepN viu as sequências de
índice < 1024N (como no eval_memorization.py de Biderman et al. 2023). Então step_seen = Index // 1024, e o
checkpoint N já viu a cópia sorteada se e só se step_seen < N.

Memorização (k-extraível com k = 32, Carlini et al. 2023; Biderman et al. 2023): com os 32 primeiros tokens
de contexto, a geração gulosa reproduz exatamente os 32 seguintes. É calculada numa passada só: a geração
gulosa reproduz o sufixo se e só se, com o sufixo certo na entrada, o argmax de cada posição é o token certo.
A mesma passada dá match_len (quantos tokens do sufixo a geração gulosa acerta antes do primeiro erro, de 0
a 32) e a perda média no sufixo.

Desenho da amostra (case-cohort, Prentice 1986): a memorização é rara. No checkpoint final do 1,4B, 0,1% das
sequências com d = 1 estão memorizadas, e 30% das com d >= 64. Uma amostra só aleatória por faixa de d quase
não teria eventos nas faixas baixas. Por isso, em cada faixa de duplicatas:
  subcoorte  n_random sequências sorteadas ao acaso na faixa;
  casos      n_case sequências sorteadas entre as memorizadas no checkpoint final por algum modelo de
             case_models, segundo os escores oficiais (todas, se houver menos).
Cada sequência leva o peso 1/π, com π a probabilidade exata de inclusão. Com o peso, frações, Kaplan-Meier e
o ajuste de α valem para a população; sem o peso, só a subcoorte (in_random) é amostra aleatória. O sorteio
é pela ordem de um hash da Index com a semente: determinístico, independe da versão do numpy e é aninhado
(um n maior contém a amostra de um n menor).

Tempo de memorização por sequência (memorization_times), em passos:
  stays  primeiro checkpoint com em = 1 a partir do qual a sequência fica memorizada em todos os checkpoints
         avaliados depois (só há evento se em = 1 no último checkpoint);
  first  primeiro checkpoint com em = 1 (conta também memorizações que somem depois).
Origem "start": a partir do início do treino. É o análogo das épocas do mundo sintético, porque as d cópias
estão espalhadas ao acaso pela única época do Pythia. Origem "seen": a partir de step_seen, usando só os
checkpoints que já viram a cópia sorteada. Só faz sentido para d = 1, porque com d > 1 a cópia sorteada não é,
em geral, a primeira.
Com a grade esparsa, o evento cai no intervalo (checkpoint anterior, checkpoint do evento]. O ajuste de α usa
essa censura intervalar e a censura à direita no último checkpoint.

Ajuste (fit_alpha): log t_mem = c - α log d + σ ε, por AFT com censura intervalar (log-normal por padrão, como
em analysis_v2.fit_law, ou Weibull e log-logística), com os pesos do desenho e erro-padrão sanduíche. A máxima
verossimilhança é feita aqui (aft_interval_mle, gradiente analítico) e bate com o lifelines nos testes; o
robust=True do lifelines levaria minutos com 50 mil sequências.

Disco: um checkpoint por vez, só config.json e pytorch_model.bin (fp16: 0,4 GB no 160M, 2,9 GB no 1,4B), em
$HF_HOME/pythia_memo/pythia-<modelo>/step<N>. Os arquivos são apagados assim que o modelo está na memória, e o
próximo checkpoint é baixado enquanto o atual é avaliado (no máximo um checkpoint no disco).

Precisão: fp32 por padrão (pesos fp16 do HF convertidos sem perda, TF32 desligado). Num teste em CPU com o 160M
final e 1.500 sequências da amostra, o bf16 achou 58 memorizadas contra 191 do fp32 (o bf16 arredonda os pesos
fp16), e o fp16 trocou o rótulo de 1,9% das sequências. O fp32 também não depende do tipo de GPU (H100 ou B200).

Modelos: --suite v1 (padrão) usa os Pythia atuais, EleutherAI/pythia-<modelo>. Os escores oficiais do
pile-duped-pythia-random-sampled vêm dos modelos antigos (--suite v0, EleutherAI/pythia-<modelo>-v0): no 160M
final, o v0 concorda com eles em 99,7% das sequências e o v1 em 92,5%. Isso não enviesa o desenho (os casos são
um estrato conhecido de toda a população e os pesos são exatos), só tira um pouco de eficiência no v1. No v0, os
modelos 160M, 410M e 1,4B treinaram com lotes de 4M tokens, e o HF renomeou os passos para a escala de 2M tokens
(o step1000 do v0 viu os mesmos tokens que o step1000 do v1), então step_seen vale igual.

Retomada: cada checkpoint avaliado vira <run>/steps/step<N>.parquet (escrita atômica) e é pulado ao relançar.
SIGUSR1 ou SIGTERM: termina o checkpoint atual, salva e sai com código 99.

Uso:
    python -m memgen.pythia_memo prepare [--out data/pythia/sample.parquet] [--n-random 4000] [--n-case 4000]
    python -m memgen.pythia_memo run --model 410m [--sample data/pythia/sample.parquet] [--out-root runs/pythia]
                                     [--suite v1] [--dtype float32] [--n-steps 24] [--batch 512]
    python -m memgen.pythia_memo summarize runs/pythia/pythia_410m

Saída em <out-root>/pythia_<modelo>/ (pythia_<modelo>-v0/ com --suite v0):
    memo.parquet         seq_idx, dup_count, dup_bin, step_seen, step, em, match_len, loss, weight
    sample_meta.parquet  uma linha por sequência: estratos, peso, escores oficiais, covariáveis (sem tokens)
    steps/               um parquet por checkpoint (para retomar)
    run.json             argumentos, versões, commits dos checkpoints, tempos e a validação no checkpoint final
    DONE                 criado ao terminar
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import math
import os
import shutil
import signal
import socket
import sys
import threading
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

PREEMPTED = 99  # código de saída quando o run para por sinal (o executor relança o mesmo comando)
PREEMPT = threading.Event()  # ligado pelo tratador de SIGUSR1/SIGTERM

PREFIX = SUFFIX = 32
SEQ_TOKENS = 2049
SEQS_PER_STEP = 1024
FINAL_STEP = 143_000
N_TRAIN_SEQS = FINAL_STEP * SEQS_PER_STEP  # 146.432.000
AVAILABLE_STEPS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512) + tuple(range(1000, FINAL_STEP + 1, 1000))

SIZES = ("70m", "160m", "410m", "1b", "1.4b", "2.8b", "6.9b", "12b")
DEFAULT_CASE_MODELS = ("160m", "410m", "1b", "1.4b")
DEFAULT_EDGES = (1, 2, 4, 8, 16, 64, 256, 1024)

# (repositório, commit, arquivos)
SAMPLE_SRC = ("EleutherAI/pile-duped-pythia-random-sampled", "49487e95e42f4532534e8d7d8bc17d42795b5af8",
              ("data/train-00000-of-00001-f31e0ee06938cd93.parquet",))
DUP_SRC = ("usvsnsp/generation-num-duplicates", "6d35017b92861897aaa7c61a0c0a79f871d3aba2",
           tuple(f"data/duped-0000{i}-of-00003.parquet" for i in range(3)))
DUP_ALT_SRC = ("usvsnsp/duped-num-duplicates", "7c907f19a91af9b2be063f6cf23bfc3c9db4ca34",
               ("data/train-00000-of-00001-0af281fb929b7d87.parquet",))
PRESHUFFLED = "EleutherAI/pile-standard-pythia-preshuffled"
PRESHUFFLED_SHARD = 30_000_000_000  # bytes por arquivo document-000XX-of-00020.bin

DTYPES = ("float32", "float16", "bfloat16")
SUITES = ("v1", "v0")
DISTS = ("lognormal", "weibull", "loglogistic")
MEMO_COLS = ["seq_idx", "dup_count", "dup_bin", "step_seen", "step", "em", "match_len", "loss", "weight"]


def score_col(size: str) -> str:
    """Coluna do escore oficial de um tamanho no pile-duped-pythia-random-sampled ("1.4b" -> "1.4B")."""
    return size.upper()


# ----------------------------------------------------------------------------- utilidades
def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _write_json(path: Path, obj) -> None:
    _atomic_write_bytes(path, json.dumps(obj, indent=2, ensure_ascii=False, default=str).encode())


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _retry(fn, tries: int = 6, what: str = ""):
    for k in range(tries):
        try:
            return fn()
        except Exception as e:  # rede instável: tenta de novo com espera crescente
            if k == tries - 1:
                raise
            wait = min(120, 5 * 2 ** k)
            print(f"falhou {what} ({type(e).__name__}: {e}); nova tentativa em {wait}s", flush=True)
            time.sleep(wait)


def _mix64(x, key: int) -> np.ndarray:
    """Hash splitmix64 de inteiros não negativos, com uma chave (ordem pseudoaleatória reprodutível)."""
    off = (key * 0x9E3779B97F4A7C15 + 0x632BE59BD9B4E019) & ((1 << 64) - 1)
    z = np.asarray(x).astype(np.uint64) + np.uint64(off)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def dup_bins(counts, edges=DEFAULT_EDGES) -> np.ndarray:
    """Faixa de cada contagem de duplicatas, identificada pelo limite inferior (1, 2, 4, ...)."""
    e = np.asarray(edges, np.int64)
    c = np.asarray(counts, np.int64)
    if len(c) and c.min() < e[0]:
        raise ValueError(f"contagem menor que o primeiro limite {e[0]}")
    return e[np.searchsorted(e, c, side="right") - 1]


def bin_label(lo: int, edges=DEFAULT_EDGES) -> str:
    """Rótulo legível de uma faixa: 1, 2-3, 4-7, ..., 1024+."""
    e = [int(x) for x in edges]
    i = e.index(int(lo))
    if i == len(e) - 1:
        return f"{lo}+"
    hi = e[i + 1] - 1
    return str(lo) if hi == lo else f"{lo}-{hi}"


def checkpoint_steps(n: int = 24, lo: int = 128, hi: int = FINAL_STEP) -> list[int]:
    """~n checkpoints do Pythia espaçados em log entre lo e hi (inclusive), sem repetição.

    Abaixo de 1000 só existem as potências de 2, então a grade fica mais densa no fim do treino.
    """
    cand = np.array([s for s in AVAILABLE_STEPS if lo <= s <= hi and s > 0])
    if len(cand) == 0:
        raise ValueError("nenhum checkpoint no intervalo")
    if n >= len(cand):
        return cand.tolist()
    logc = np.log(cand)
    for m in range(n, 20 * n):
        tg = np.geomspace(cand[0], cand[-1], m)
        pick = np.unique(cand[np.abs(logc[None, :] - np.log(tg)[:, None]).argmin(1)])
        if len(pick) >= n:
            return pick.tolist()
    return cand.tolist()


# ----------------------------------------------------------------------------- amostra (CPU)
def select_sample(index, counts, is_case, n_random: int, n_case: int, edges=DEFAULT_EDGES,
                  seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sorteio case-cohort por faixa de duplicatas.

    index, counts, is_case: uma posição por sequência da população de onde se sorteia.
    Devolve (sel, por_faixa). sel tem uma linha por sequência sorteada: row (posição nos vetores de entrada),
    dup_bin, in_random, in_case, is_case, pi (probabilidade de inclusão) e weight = 1/pi. A subcoorte e os
    casos são sorteados de forma independente; pi = 1 - (1 - n_r/N_b)(1 - n_c/M_b) para um caso e n_r/N_b
    para os demais (N_b sequências e M_b casos na faixa b).
    """
    index = np.asarray(index, np.int64)
    is_case = np.asarray(is_case, bool)
    bins = dup_bins(counts, edges)
    kr, kc = _mix64(index, 2 * seed + 1), _mix64(index, 2 * seed + 2)
    parts, resumo = [], []
    for lo in edges:
        pos = np.flatnonzero(bins == lo)
        cases = pos[is_case[pos]]
        nr, nc = min(n_random, len(pos)), min(n_case, len(cases))
        r = pos[np.argsort(kr[pos], kind="stable")[:nr]]
        c = cases[np.argsort(kc[cases], kind="stable")[:nc]]
        sel = np.union1d(r, c)
        pr = nr / len(pos) if len(pos) else 0.0
        pc = nc / len(cases) if len(cases) else 0.0
        pi = np.where(is_case[sel], 1 - (1 - pr) * (1 - pc), pr)
        parts.append(pd.DataFrame({"row": sel, "dup_bin": lo, "in_random": np.isin(sel, r),
                                   "in_case": np.isin(sel, c), "is_case": is_case[sel], "pi": pi, "weight": 1 / pi}))
        resumo.append({"dup_bin": int(lo), "faixa": bin_label(lo, edges), "N_pop": int(len(pos)),
                       "casos_pop": int(len(cases)), "n_random": int(nr), "n_case": int(nc), "n": int(len(sel))})
    return pd.concat(parts, ignore_index=True), pd.DataFrame(resumo)


def _hf_files(src, raw_dir: Path) -> list[Path]:
    """Baixa os arquivos de um dataset para raw_dir/<repo> (fora do cache compartilhado do HF, para apagar fácil)."""
    from huggingface_hub import hf_hub_download
    repo, rev, files = src
    dest = raw_dir / repo.replace("/", "--")
    return [Path(_retry(lambda f=f: hf_hub_download(repo, f, repo_type="dataset", revision=rev, local_dir=dest),
                        what=f"{repo}/{f}")) for f in files]


def _counts_at(paths, id_col: str, count_col: str, index: np.ndarray) -> np.ndarray:
    """Contagens das sequências `index`, lidas de arquivos que cobrem os ids 0..N-1 em ordem (conferido)."""
    import pyarrow.parquet as pq
    parts, start = [], 0
    for p in paths:
        t = pq.read_table(p, columns=[id_col, count_col])
        ids = t.column(id_col).to_numpy().astype(np.int64)
        if len(ids) == 0 or ids[0] != start or not (np.diff(ids) == 1).all():
            raise ValueError(f"{p}: {id_col} não é contíguo a partir de {start}")
        parts.append(t.column(count_col).to_numpy().astype(np.int64))
        start += len(ids)
        del t, ids
    allc = np.concatenate(parts)
    if len(allc) != N_TRAIN_SEQS:
        raise ValueError(f"esperava {N_TRAIN_SEQS} contagens, vieram {len(allc)}")
    return allc[index]


def _tokens_of(column) -> np.ndarray:
    """Coluna de listas de 64 tokens (pyarrow) -> matriz uint16 [n, 64]."""
    import pyarrow.compute as pc
    col = column.combine_chunks() if hasattr(column, "combine_chunks") else column
    lens = pc.list_value_length(col).to_numpy(zero_copy_only=False)
    if not (lens == PREFIX + SUFFIX).all():
        raise ValueError("há sequências com tamanho diferente de 64 tokens")
    return col.flatten().to_numpy(zero_copy_only=False).astype(np.uint16).reshape(-1, PREFIX + SUFFIX)


def complexity(tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Covariáveis de previsibilidade (o eixo "reconstruct" de Prashanth et al. 2024), por sequência:
    razão de compressão zlib dos 64 tokens (uint16) e número de tokens distintos."""
    tok = np.asarray(tokens, dtype="<u2")
    z = np.array([len(zlib.compress(r.tobytes(), 9)) / r.nbytes for r in tok], np.float32)
    nu = np.array([len(np.unique(r)) for r in tok], np.int16)
    return z, nu


def verify_against_pile(index, tokens, n: int = 8) -> dict:
    """Confere, lendo 128 bytes por HTTP do preshuffled, que os 64 tokens da sequência `index` são os da
    posição index * 2049 do treino. Diferença = erro. Falha de rede = aviso (o resultado diz quantas
    foram conferidas)."""
    if n <= 0:
        return {"conferidas": 0}
    from huggingface_hub import HfFileSystem
    index = np.asarray(index, np.int64)
    pick = np.argsort(_mix64(index, 12345), kind="stable")[:n]
    fs, ok = HfFileSystem(), 0
    try:
        for j in pick:
            off = int(index[j]) * SEQ_TOKENS * 2
            shard, loc = divmod(off, PRESHUFFLED_SHARD)
            if loc + 2 * (PREFIX + SUFFIX) > PRESHUFFLED_SHARD:
                continue  # atravessa dois arquivos; raro, pula
            path = f"datasets/{PRESHUFFLED}/document-{shard:05d}-of-00020.bin"
            b = _retry(lambda: fs.cat_file(path, start=loc, end=loc + 2 * (PREFIX + SUFFIX)), tries=3,
                       what=f"preshuffled {index[j]}")
            if not np.array_equal(np.frombuffer(b, dtype="<u2"), np.asarray(tokens[j], np.uint16)):
                raise RuntimeError(f"sequência {index[j]}: tokens diferentes do preshuffled; Index não é a ordem de treino")
            ok += 1
    except RuntimeError:
        raise
    except Exception as e:
        print(f"aviso: não deu para conferir no preshuffled ({type(e).__name__}: {e})", flush=True)
        return {"conferidas": ok, "erro": f"{type(e).__name__}: {e}"}
    return {"conferidas": ok}


def write_sample(meta: pd.DataFrame, tokens: np.ndarray, path: str | Path) -> None:
    """Grava a amostra: as colunas de meta mais tokens (lista fixa de 64 uint16)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tok = np.ascontiguousarray(tokens, dtype=np.uint16)
    t = pa.Table.from_pandas(meta.reset_index(drop=True), preserve_index=False)
    t = t.append_column("tokens", pa.FixedSizeListArray.from_arrays(pa.array(tok.ravel()), PREFIX + SUFFIX))
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(t, tmp)
    os.replace(tmp, path)


def load_sample(path: str | Path, limit: int | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """(meta sem tokens, tokens uint16 [n, 64]). limit: subamostra espalhada por todas as faixas (testes)."""
    import pyarrow.parquet as pq
    t = pq.read_table(path)
    tokens = _tokens_of(t.column("tokens"))
    meta = t.drop_columns(["tokens"]).to_pandas()
    if limit is not None and limit < len(meta):
        rows = np.unique(np.linspace(0, len(meta) - 1, limit).round().astype(int))
        meta, tokens = meta.iloc[rows].reset_index(drop=True), tokens[rows]
    return meta, tokens


def prepare(out: str | Path = "data/pythia/sample.parquet", n_random: int = 4000, n_case: int = 4000,
            edges=DEFAULT_EDGES, case_models=DEFAULT_CASE_MODELS, seed: int = 0, alt_counts: bool = True,
            verify: int = 8, keep_raw: bool = False, force: bool = False) -> Path:
    """Monta a amostra estratificada uma vez (só CPU, ~6 min, ~9 GB de RAM).

    Baixa ~1,9 GB (2,9 GB com alt_counts) em $HF_HOME/pythia_memo/raw e apaga ao fim, a não ser com keep_raw.
    """
    import pyarrow.parquet as pq
    out = Path(out)
    raw_dir = Path(os.environ["HF_HOME"] if os.environ.get("HF_HOME") else out.parent) / "pythia_memo" / "raw"
    side = out.with_suffix(".json")
    params = {"n_random": n_random, "n_case": n_case, "edges": [int(e) for e in edges],
              "case_models": list(case_models), "seed": seed, "alt_counts": alt_counts}
    if out.exists() and side.exists() and not force:
        old = json.loads(side.read_text())
        if old.get("params") == params and old.get("sha256") == _sha256(out):
            print(f"amostra já existe: {out}", flush=True)
            return out
        raise SystemExit(f"{out} existe com outros parâmetros; use --force para refazer")
    for m in case_models:
        if m not in SIZES:
            raise ValueError(f"modelo desconhecido: {m}")
    t0 = time.time()
    (sample_file,) = _hf_files(SAMPLE_SRC, raw_dir)
    cols = ["Index"] + [score_col(s) for s in SIZES]
    pop = pq.read_table(sample_file, columns=cols).to_pandas()
    index = pop["Index"].to_numpy(np.int64)
    if len(np.unique(index)) != len(index) or index.min() < 0 or index.max() >= N_TRAIN_SEQS:
        raise ValueError("Index repetido ou fora do intervalo")
    print(f"população: {len(index)} sequências ({time.time() - t0:.0f}s)", flush=True)
    counts = _counts_at(_hf_files(DUP_SRC, raw_dir), "sequence_id", "counts", index)
    alt = _counts_at(_hf_files(DUP_ALT_SRC, raw_dir), "Index", "Counts", index) if alt_counts else np.full(len(index), -1)
    print(f"contagens lidas ({time.time() - t0:.0f}s)", flush=True)
    is_case = np.zeros(len(index), bool)
    for m in case_models:
        is_case |= pop[score_col(m)].to_numpy() >= 1.0
    sel, resumo = select_sample(index, counts, is_case, n_random, n_case, edges, seed)
    rows = sel["row"].to_numpy()
    toks = _tokens_of(pq.read_table(sample_file, columns=["Tokens"]).column("Tokens"))[rows]
    meta = pd.DataFrame({
        "seq_idx": index[rows], "step_seen": (index[rows] // SEQS_PER_STEP).astype(np.int32),
        "dup_count": counts[rows], "dup_count_alt": alt[rows], "dup_bin": sel["dup_bin"].to_numpy(np.int64),
        "in_random": sel["in_random"].to_numpy(), "in_case": sel["in_case"].to_numpy(),
        "is_case": sel["is_case"].to_numpy(), "pi": sel["pi"].to_numpy(), "weight": sel["weight"].to_numpy()})
    for s in SIZES:
        meta[f"score_{s}"] = pop[score_col(s)].to_numpy(np.float32)[rows]
    meta["zlib_ratio"], meta["n_unique"] = complexity(toks)
    order = np.lexsort((meta["seq_idx"].to_numpy(), meta["dup_bin"].to_numpy()))
    meta, toks = meta.iloc[order].reset_index(drop=True), toks[order]
    ver = verify_against_pile(meta["seq_idx"].to_numpy(), toks, verify)
    write_sample(meta, toks, out)
    info = {"params": params, "sha256": _sha256(out), "n": int(len(meta)), "criado": time.strftime("%Y-%m-%d %H:%M:%S"),
            "fontes": {"amostra": SAMPLE_SRC, "duplicatas": DUP_SRC, "duplicatas_alt": DUP_ALT_SRC if alt_counts else None},
            "populacao": int(len(index)), "por_faixa": resumo.to_dict("records"), "conferencia_preshuffled": ver,
            "segundos": round(time.time() - t0, 1)}
    _write_json(side, info)
    print(resumo.to_string(index=False), flush=True)
    print(f"amostra: {out} ({len(meta)} sequências, {time.time() - t0:.0f}s)", flush=True)
    if not keep_raw:
        shutil.rmtree(raw_dir, ignore_errors=True)
    return out


# ----------------------------------------------------------------------------- medida (GPU)
def score_suffix(model, tokens: np.ndarray, batch: int = 512, device="cuda") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """EM guloso, match_len e perda média do sufixo de 32 tokens dado o prefixo de 32, numa passada só.

    tokens: [n, 64]. A entrada é tokens[:, :63] e os logits das 32 últimas posições (31..62) preveem os tokens
    32..63. match_len = posição do primeiro argmax errado (32 se nenhum), que é exatamente quantos tokens a
    geração gulosa acerta antes de divergir; em = (match_len == 32).
    """
    import torch
    import torch.nn.functional as F
    n = len(tokens)
    ml = np.zeros(n, np.int8)
    loss = np.zeros(n, np.float32)
    with torch.inference_mode():
        for i in range(0, n, batch):
            x = torch.as_tensor(np.asarray(tokens[i:i + batch], np.int64), device=device)
            logits = model(input_ids=x[:, :-1], logits_to_keep=SUFFIX, use_cache=False).logits.float()
            tgt = x[:, PREFIX:]
            ok = logits.argmax(-1) == tgt
            first_bad = torch.where(ok.all(1), torch.full_like(tgt[:, 0], SUFFIX), (~ok).int().argmax(1))
            ml[i:i + len(x)] = first_bad.cpu().numpy()
            loss[i:i + len(x)] = F.cross_entropy(logits.transpose(1, 2), tgt, reduction="none").mean(1).cpu().numpy()
    return ml == SUFFIX, ml, loss


class MissingCheckpoint(RuntimeError):
    """O ramo stepN do Hub não tem pesos próprios (só cópias do modelo final)."""


# conjuntos de pesos, na ordem de preferência: (arquivo que define o conjunto, padrões a baixar).
# Os .bin são fp16; os safetensors únicos desses repositórios costumam estar em fp32 (2x maiores).
WEIGHT_SETS = (("pytorch_model.bin", ("pytorch_model.bin",)),
               ("pytorch_model.bin.index.json", ("pytorch_model.bin.index.json", "pytorch_model-*.bin")),
               ("model.safetensors.index.json", ("model.safetensors.index.json", "model-*.safetensors")),
               ("model.safetensors", ("model.safetensors",)))


class HubCheckpoints:
    """Baixa, carrega e apaga checkpoints stepN de EleutherAI/pythia-<size>, um por vez.

    No pythia-2.8b, vários ramos stepN trazem o pytorch_model.bin (ou o model.safetensors) do modelo final; os
    pesos certos do passo ficam em outro arquivo do mesmo ramo (safetensors em partes) ou não existem. Por isso o
    conjunto de pesos é escolhido pelo hash LFS: nenhum arquivo pode ser igual a um arquivo do modelo final.
    """

    def __init__(self, size: str, root: Path, dtype: str = "float32", device: str = "cuda", suite: str = "v1"):
        name = f"pythia-{size}" + ("-v0" if suite == "v0" else "")
        self.repo, self.root, self.dtype, self.device = f"EleutherAI/{name}", Path(root) / name, dtype, device
        self._final = None

    def dest(self, step: int) -> Path:
        return self.root / f"step{step}"

    def clean(self, keep: int | None = None) -> None:
        """Apaga downloads de checkpoints antigos (sobras de um run interrompido), menos o de `keep`."""
        if self.root.exists():
            for p in self.root.iterdir():
                if p.name != f"step{keep}":
                    shutil.rmtree(p, ignore_errors=True)

    def _files(self, rev: str) -> tuple[str, dict]:
        """(sha do commit, {arquivo: sha256 LFS ou None}) do ramo `rev`."""
        from huggingface_hub import HfApi
        info = _retry(lambda: HfApi().model_info(self.repo, revision=rev, files_metadata=True),
                      what=f"{self.repo}@{rev}")
        return info.sha, {s.rfilename: (s.lfs.sha256 if getattr(s, "lfs", None) else None) for s in info.siblings}

    def final_oids(self) -> set:
        if self._final is None:
            self._final = set()
            for rev in ("main", f"step{FINAL_STEP}"):
                self._final |= {v for v in self._files(rev)[1].values() if v}
        return self._final

    def choose(self, step: int, files: dict) -> tuple[str, ...] | None:
        """Padrões do primeiro conjunto de pesos do ramo que não seja cópia do modelo final (None se não houver)."""
        for key, pats in WEIGHT_SETS:
            if key not in files:
                continue
            weights = [n for n in files if n.endswith((".bin", ".safetensors")) and any(fnmatch.fnmatch(n, p) for p in pats)]
            if not weights:
                continue
            if step != FINAL_STEP and any(files[n] in self.final_oids() for n in weights):
                continue
            return ("config.json",) + pats
        return None

    def resolve(self, steps: list[int], max_shift: int = 3) -> tuple[list[int], dict]:
        """Troca cada passo sem pesos próprios pelo passo disponível mais próximo que tenha (até max_shift posições
        em AVAILABLE_STEPS). Devolve (passos, {passo pedido: passo usado})."""
        out, subs = [], {}
        for s in steps:
            if s == FINAL_STEP or self.choose(s, self._files(f"step{s}")[1]) is not None:
                out.append(s)
                continue
            i = AVAILABLE_STEPS.index(s)
            near = sorted((abs(j - i), AVAILABLE_STEPS[j]) for j in range(max(1, i - max_shift), min(len(AVAILABLE_STEPS), i + max_shift + 1)) if j != i)
            for _, c in near:
                if c not in steps and c not in out and self.choose(c, self._files(f"step{c}")[1]) is not None:
                    out.append(c)
                    subs[s] = c
                    break
            else:
                raise MissingCheckpoint(f"{self.repo}: step{s} e vizinhos sem pesos próprios")
        return sorted(out), subs

    def fetch(self, step: int) -> dict:
        from huggingface_hub import snapshot_download
        t0 = time.time()
        sha, files = self._files(f"step{step}")
        pats = self.choose(step, files)
        if pats is None:
            raise MissingCheckpoint(f"{self.repo}@step{step}: só há cópias do modelo final")
        dest = self.dest(step)
        _retry(lambda: snapshot_download(self.repo, revision=sha, allow_patterns=list(pats), local_dir=dest),
               what=f"{self.repo}@step{step}")
        size = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())
        return {"step": step, "path": str(dest), "sha": sha, "bytes": size, "download_s": round(time.time() - t0, 1),
                "pesos": pats[1]}

    def load(self, fetched: dict):
        import torch
        from transformers import GPTNeoXForCausalLM
        m = GPTNeoXForCausalLM.from_pretrained(fetched["path"], dtype=getattr(torch, self.dtype))
        return m.to(self.device).eval()

    def discard(self, fetched: dict) -> None:
        shutil.rmtree(fetched["path"], ignore_errors=True)


class _Prefetch(threading.Thread):
    """Baixa um checkpoint em segundo plano (thread daemon: não segura a saída quando o run é interrompido)."""

    def __init__(self, loader, step: int):
        super().__init__(daemon=True)
        self.loader, self.step, self.result, self.error = loader, step, None, None
        self.start()

    def run(self):
        try:
            self.result = self.loader.fetch(self.step)
        except BaseException as e:  # repassado ao get()
            self.error = e

    def get(self) -> dict:
        self.join()
        if self.error is not None:
            raise self.error
        return self.result


def _versions() -> dict:
    import huggingface_hub
    import torch
    import transformers
    v = {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__,
         "huggingface_hub": huggingface_hub.__version__, "numpy": np.__version__, "pandas": pd.__version__,
         "codigo_sha256": _sha256(__file__)}
    return v


def run(size: str, sample: str | Path = "data/pythia/sample.parquet", out_root: str | Path = "runs/pythia",
        steps=None, n_steps: int = 24, min_step: int = 128, batch: int = 512, dtype: str = "float32",
        device: str = "cuda", ckpt_root: str | Path | None = None, limit: int | None = None,
        prefetch: bool = True, loader=None, suite: str = "v1") -> int:
    """Mede em, match_len e perda de cada sequência da amostra em cada checkpoint. Devolve 0 ou PREEMPTED.

    loader: objeto com fetch(step) -> dict, load(dict) -> modelo e discard(dict) (padrão: HubCheckpoints).
    """
    if dtype not in DTYPES:
        raise ValueError(f"dtype deve ser um de {DTYPES}")
    if suite not in SUITES:
        raise ValueError(f"suite deve ser um de {SUITES}")
    name = f"pythia-{size}" + ("-v0" if suite == "v0" else "")
    run_dir = Path(out_root) / ("pythia_" + name.removeprefix("pythia-"))
    if (run_dir / "DONE").exists():
        print(f"{run_dir} já terminado", flush=True)
        return 0
    sample = Path(sample)
    if not sample.exists():
        raise SystemExit(f"amostra {sample} não existe; rode antes: python -m memgen.pythia_memo prepare")
    meta, tokens = load_sample(sample, limit)
    steps = sorted({int(s) for s in steps}) if steps else checkpoint_steps(n_steps, min_step)
    parts = run_dir / "steps"
    parts.mkdir(parents=True, exist_ok=True)
    rj = run_dir / "run.json"
    info = json.loads(rj.read_text()) if rj.exists() else {}
    ident = {"model": size, "suite": suite, "sample_sha256": _sha256(sample), "limit": limit, "dtype": dtype}
    for k, v in ident.items():
        if k in info and info[k] != v:
            raise SystemExit(f"{run_dir}: {k} mudou ({info[k]} -> {v}); apague o run ou use outro --out-root")
    if ckpt_root is None:
        ckpt_root = Path(os.environ["HF_HOME"]) / "pythia_memo" if os.environ.get("HF_HOME") else run_dir / "_ckpt"
    gpu = None
    if str(device).startswith("cuda"):
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False  # fp32 de verdade (o TF32 tem a mantissa do fp16)
        torch.backends.cudnn.allow_tf32 = False
        gpu = torch.cuda.get_device_name(torch.device(device))
    info.update(ident, repo=f"EleutherAI/{name}", sample=str(sample), n_seq=int(len(meta)), steps=steps,
                batch=batch, device=str(device), gpu=gpu, host=socket.gethostname(), ckpt_root=str(ckpt_root),
                versions=_versions(), argv=sys.argv[1:])
    info.setdefault("checkpoints", {})
    info.setdefault("inicio", time.strftime("%Y-%m-%d %H:%M:%S"))
    sample_sidecar = sample.with_suffix(".json")
    if sample_sidecar.exists():
        sj = json.loads(sample_sidecar.read_text())
        info["sample_params"], info["edges"] = sj.get("params"), sj.get("params", {}).get("edges")
    _write_json(rj, info)
    _write_parquet(meta, run_dir / "sample_meta.parquet")

    loader = loader or HubCheckpoints(size, Path(ckpt_root), dtype, device, suite)
    if hasattr(loader, "resolve"):
        steps, subs = loader.resolve(steps)
        info.update(steps=steps, substituicoes={str(k): v for k, v in subs.items()})
        if subs:
            print(f"[{name}] passos sem pesos próprios no Hub, trocados: {subs}", flush=True)
        _write_json(rj, info)
    pending = [s for s in steps if not (parts / f"step{s:06d}.parquet").exists()]
    if hasattr(loader, "clean"):
        loader.clean(keep=pending[0] if pending else None)
    base = pd.DataFrame({"seq_idx": meta["seq_idx"].to_numpy(np.int64), "dup_count": meta["dup_count"].to_numpy(np.int64),
                         "dup_bin": meta["dup_bin"].to_numpy(np.int64), "step_seen": meta["step_seen"].to_numpy(np.int32),
                         "weight": meta["weight"].to_numpy(np.float64)})
    print(f"[{name}] {len(meta)} sequências, {len(steps)} checkpoints, faltam {len(pending)}", flush=True)
    nxt = _Prefetch(loader, pending[0]) if (pending and prefetch) else None
    done = 0
    for k, s in enumerate(pending):
        if PREEMPT.is_set():
            break
        fetched = nxt.get() if nxt is not None else loader.fetch(s)
        t0 = time.time()
        model = loader.load(fetched)
        loader.discard(fetched)  # os pesos já estão na memória: libera o disco antes do próximo download
        t_load = time.time() - t0
        nxt = _Prefetch(loader, pending[k + 1]) if (prefetch and k + 1 < len(pending)) else None
        t0 = time.time()
        em, ml, loss = score_suffix(model, tokens, batch, device)
        t_eval = time.time() - t0
        del model
        if str(device).startswith("cuda"):
            import torch
            torch.cuda.empty_cache()
        part = base.assign(step=np.int32(s), em=em, match_len=ml, loss=loss)[MEMO_COLS]
        _write_parquet(part, parts / f"step{s:06d}.parquet")
        info["checkpoints"][str(s)] = {kk: fetched.get(kk) for kk in ("sha", "bytes", "download_s", "pesos")} | {
            "load_s": round(t_load, 1), "eval_s": round(t_eval, 1), "em": float(em.mean()),
            "loss": float(loss.mean()), "fim": time.strftime("%Y-%m-%d %H:%M:%S")}
        _write_json(rj, info)
        done += 1
        print(f"[{name}] step {s}: em={em.mean():.4f} perda={loss.mean():.3f} "
              f"(download {fetched.get('download_s')}s, carga {t_load:.0f}s, avaliação {t_eval:.0f}s)", flush=True)
    if done < len(pending):
        print(f"[{name}] interrompido por sinal; {len(pending) - done} checkpoints ficam para depois", flush=True)
        return PREEMPTED

    memo = pd.concat([pd.read_parquet(parts / f"step{s:06d}.parquet") for s in steps], ignore_index=True)
    memo = memo.sort_values(["seq_idx", "step"], kind="stable").reset_index(drop=True)
    _write_parquet(memo, run_dir / "memo.parquet")
    if FINAL_STEP in steps and f"score_{size}" in meta:
        fin = memo[memo.step == FINAL_STEP].set_index("seq_idx")["em"].reindex(meta["seq_idx"]).to_numpy(bool)
        off = meta[f"score_{size}"].to_numpy() >= 1.0
        # os escores oficiais são do v0: concordância esperada ~99,7% no v0 e ~92-93% no v1
        info["validacao_final"] = {"n": int(len(off)), "rotulos": "escores oficiais (modelos v0)",
                                   "concordancia": float((fin == off).mean()),
                                   "memorizadas_oficial": int(off.sum()), "memorizadas_aqui": int(fin.sum()),
                                   "so_aqui": int((fin & ~off).sum()), "so_oficial": int((~fin & off).sum())}
        print(f"[{name}] validação no step {FINAL_STEP}: {info['validacao_final']}", flush=True)
    info["fim"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _write_json(rj, info)
    (run_dir / "DONE").write_text(info["fim"] + "\n")
    print(f"[{name}] pronto: {run_dir / 'memo.parquet'}", flush=True)
    return 0


# ----------------------------------------------------------------------------- análise (CPU)
def load_run(run_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(memo, sample_meta) de um run. Sem memo.parquet (run incompleto), junta os checkpoints já feitos."""
    run_dir = Path(run_dir)
    if (run_dir / "memo.parquet").exists():
        memo = pd.read_parquet(run_dir / "memo.parquet")
    else:
        files = sorted((run_dir / "steps").glob("step*.parquet"))
        if not files:
            raise FileNotFoundError(f"nenhum checkpoint avaliado em {run_dir}")
        memo = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return memo, pd.read_parquet(run_dir / "sample_meta.parquet")


def memorization_times(memo: pd.DataFrame, origin: str = "start") -> pd.DataFrame:
    """Tempo de memorização por sequência, nas duas definições (stays e first).

    memo: formato longo com seq_idx, step, em, step_seen, dup_count, dup_bin e weight (opcional).
    origin: "start" (passos desde o início do treino) ou "seen" (passos desde step_seen, só com os checkpoints
    que já viram a cópia sorteada).
    Colunas de saída, para cada definição D: ev_D (houve evento), t_D (tempo do checkpoint do evento; NaN se
    censurado), lo_D e hi_D (intervalo do evento; censurado: lo = t_cens e hi = inf). t_cens é o tempo do último
    checkpoint. at_risk: há checkpoint depois de step_seen (sempre, na origem start). pre_seen: em = 1 no último
    checkpoint antes da cópia sorteada ser vista (memorizada por outras cópias ou por ser previsível).
    """
    if origin not in ("start", "seen"):
        raise ValueError("origin deve ser 'start' ou 'seen'")
    em = memo.pivot(index="seq_idx", columns="step", values="em").sort_index(axis=1)
    if em.isna().any().any():
        raise ValueError("faltam checkpoints para algumas sequências")
    steps = em.columns.to_numpy(np.int64)
    E = em.to_numpy(bool)
    keep = [c for c in ("dup_count", "dup_bin", "step_seen", "weight") if c in memo]
    per = memo.drop_duplicates("seq_idx").set_index("seq_idx").loc[em.index, keep]
    n, S = E.shape
    seen = per["step_seen"].to_numpy(np.int64)
    k = np.searchsorted(steps, seen, side="right")  # primeiro checkpoint com step > step_seen
    k0, org = (np.zeros(n, np.int64), np.zeros(n)) if origin == "start" else (k, seen.astype(float))
    at_risk = k0 < S
    rows = np.arange(n)
    pre_seen = (k > 0) & E[rows, np.maximum(k - 1, 0)]
    tail = np.flip(np.logical_and.accumulate(np.flip(E, 1), 1), 1)  # tail[:, j] = em = 1 de j até o fim
    cols = np.arange(S)[None, :]
    late = E & (cols >= k0[:, None])
    defs = {"stays": (tail[:, -1] & at_risk, np.maximum(tail.argmax(1), k0)),
            "first": (late.any(1), late.argmax(1))}
    out = per.reset_index()
    out["at_risk"], out["pre_seen"] = at_risk, pre_seen
    t_end = np.where(at_risk, steps[-1] - org, np.nan)
    for name, (ev, j) in defs.items():
        j = np.minimum(j, S - 1)
        t = steps[j] - org
        prev = np.where(j - 1 >= k0, steps[np.maximum(j - 1, 0)] - org, 0.0)
        out[f"ev_{name}"] = ev
        out[f"t_{name}"] = np.where(ev, t, np.nan)
        out[f"lo_{name}"] = np.where(ev, prev, t_end)
        out[f"hi_{name}"] = np.where(ev, t, np.where(at_risk, np.inf, np.nan))
    out["t_cens"] = t_end
    return out


def _wquantile(x, w, q: float = 0.5) -> float:
    x, w = np.asarray(x, float), np.asarray(w, float)
    if len(x) == 0:
        return float("nan")
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, q * c[-1])])


def km_median(T, ev, w=None) -> float:
    """Mediana de Kaplan-Meier com pesos (T = tempo do evento ou da censura). inf se S(t) não chega a 1/2."""
    T, ev = np.asarray(T, float), np.asarray(ev, bool)
    w = np.ones(len(T)) if w is None else np.asarray(w, float)
    s = 1.0
    for u in np.unique(T[ev]):
        at = w[T >= u].sum()
        s *= 1 - w[ev & (T == u)].sum() / at
        if s <= 0.5:
            return float(u)
    return float("inf")


def _times_for(run_dir_or_times, origin: str) -> pd.DataFrame:
    if isinstance(run_dir_or_times, pd.DataFrame):
        return run_dir_or_times
    memo, meta = load_run(run_dir_or_times)
    tm = memorization_times(memo, origin)
    extra = [c for c in meta.columns if c not in tm.columns or c == "seq_idx"]
    return tm.merge(meta[extra], on="seq_idx", how="left")


def summarize(run_dir, definition: str = "stays", origin: str = "start", edges=None) -> pd.DataFrame:
    """Por faixa de duplicatas: n, eventos, fração censurada (com pesos e só na subcoorte), mediana de
    Kaplan-Meier com pesos (inf se mais da metade nunca memoriza) e mediana/média geométrica do tempo entre
    as memorizadas. Na origem "seen", ficam de fora as sequências pre_seen."""
    tm = _times_for(run_dir, origin)
    if edges is None and not isinstance(run_dir, pd.DataFrame):
        rj = Path(run_dir) / "run.json"
        edges = json.loads(rj.read_text()).get("edges") if rj.exists() else None
    present = sorted(int(b) for b in tm["dup_bin"].unique())
    edges = edges or present
    if origin == "seen":
        n_pre = tm.groupby("dup_bin")["pre_seen"].sum()
        tm = tm[tm.at_risk & ~tm.pre_seen]
    rows = []
    for b, g in tm.groupby("dup_bin"):
        ev = g[f"ev_{definition}"].to_numpy(bool)
        w = g["weight"].to_numpy(float) if "weight" in g else np.ones(len(g))
        t = g[f"t_{definition}"].to_numpy(float)
        T = np.where(ev, t, g["t_cens"].to_numpy(float))
        r = {"dup_bin": int(b), "faixa": bin_label(b, edges) if int(b) in [int(e) for e in edges] else str(b),
             "n": int(len(g)), "n_eventos": int(ev.sum()), "d_mediana": _wquantile(g["dup_count"], w),
             "frac_censurada": float(1 - np.average(ev, weights=w)),
             "t_mediana_km": km_median(T, ev, w),
             "t_mediana_memorizadas": _wquantile(t[ev], w[ev]),
             "t_geo_memorizadas": float(np.exp(np.average(np.log(t[ev]), weights=w[ev]))) if ev.any() else float("nan")}
        if "in_random" in g:
            sub = g["in_random"].to_numpy(bool)
            r["n_subcoorte"] = int(sub.sum())
            r["frac_censurada_subcoorte"] = float(1 - ev[sub].mean()) if sub.any() else float("nan")
        if origin == "seen":
            r["n_pre_seen"] = int(n_pre.get(b, 0))
        rows.append(r)
    return pd.DataFrame(rows)


def _std_error_dist(dist: str):
    """Distribuição padrão de ε em log T = μ + σ ε (normal, logística ou Gumbel de mínimo = Weibull)."""
    from scipy import stats
    return {"lognormal": stats.norm, "loglogistic": stats.logistic, "weibull": stats.gumbel_l}[dist]


def aft_interval_mle(lo, hi, X, w=None, dist: str = "lognormal") -> dict:
    """MLE de log T = X β + σ ε com censura intervalar T em (lo, hi] (lo = 0: só o limite de cima; hi = inf:
    censura à direita) e pesos w. Gradiente analítico; Hessiana por diferenças do gradiente.

    Devolve theta = (β, log σ), cov_modelo = H⁻¹ e cov_robusta = H⁻¹ (Σ w² gᵢgᵢᵀ) H⁻¹ (sanduíche, a usar com
    pesos de desenho), e o log da verossimilhança. Equivale ao fit_interval_censoring do lifelines (conferido
    nos testes), mas o robust=True de lá leva minutos com 50 mil sequências.
    """
    from scipy import optimize
    D = _std_error_dist(dist)
    lo, hi, X = np.asarray(lo, float), np.asarray(hi, float), np.asarray(X, float)
    w = np.ones(len(lo)) if w is None else np.asarray(w, float)
    if not (np.all(lo >= 0) and np.all(hi > lo)):
        raise ValueError("precisa de 0 <= lo < hi")
    with np.errstate(divide="ignore"):
        ylo, yhi = np.log(lo), np.log(hi)  # log 0 = -inf, log inf = inf

    def parts(theta):
        s = math.exp(theta[-1])
        mu = X @ theta[:-1]
        zl, zh = (ylo - mu) / s, (yhi - mu) / s
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            lsl, lsh, lcl, lch = D.logsf(zl), D.logsf(zh), D.logcdf(zl), D.logcdf(zh)
            logp = np.where(zl > 0, lsl + np.log1p(-np.exp(lsh - lsl)), lch + np.log1p(-np.exp(lcl - lch)))
            fl, fh = np.exp(D.logpdf(zl) - logp), np.exp(D.logpdf(zh) - logp)  # f(z) / P
            zfl = np.where(np.isfinite(zl), zl * fl, 0.0)
            zfh = np.where(np.isfinite(zh), zh * fh, 0.0)
        fl, fh = np.where(np.isfinite(zl), fl, 0.0), np.where(np.isfinite(zh), fh, 0.0)
        g = np.column_stack([X * ((fl - fh) / s)[:, None], zfl - zfh])  # d log P / d theta, por linha
        return logp, g

    def obj(theta):
        logp, g = parts(theta)
        if not np.all(np.isfinite(logp)):
            return 1e300, np.zeros_like(theta)
        return -float(w @ logp), -(w @ g)

    # início: mínimos quadrados no ponto médio do intervalo (em log)
    y0 = np.where(np.isfinite(yhi), np.where(np.isfinite(ylo), (ylo + yhi) / 2, yhi - 1), ylo + 1)
    b0 = np.linalg.lstsq(X * np.sqrt(w)[:, None], y0 * np.sqrt(w), rcond=None)[0]
    theta0 = np.r_[b0, math.log(max(float(np.std(y0 - X @ b0)), 0.1))]
    r = optimize.minimize(obj, theta0, jac=True, method="BFGS", options={"gtol": 1e-6 * w.sum(), "maxiter": 2000})
    theta = r.x
    p = len(theta)
    H = np.zeros((p, p))
    for j in range(p):
        h = 1e-5 * max(1.0, abs(theta[j]))
        e = np.zeros(p)
        e[j] = h
        H[:, j] = (obj(theta + e)[1] - obj(theta - e)[1]) / (2 * h)
    H = (H + H.T) / 2
    Hi = np.linalg.inv(H)
    _, g = parts(theta)
    wg = g * w[:, None]
    return {"theta": theta, "cov_modelo": Hi, "cov_robusta": Hi @ (wg.T @ wg) @ Hi, "log_likelihood": -float(r.fun),
            "convergiu": bool(r.success), "mensagem": str(r.message)}


def fit_alpha(run_dir_or_times, definition: str = "stays", origin: str = "start", dist: str = "lognormal",
              weighted: bool = True, covariates=(), dup_min: int = 1, dup_max: int | None = None,
              n_boot: int = 0, seed: int = 0, level: float = 0.95) -> dict:
    """Ajusta log t_mem = c - α log d (+ covariáveis) + σ ε por AFT com censura intervalar e devolve α.

    run_dir_or_times: pasta de um run ou a saída de memorization_times (com weight e as covariáveis).
    dist: lognormal (como analysis_v2.fit_law), weibull ou loglogistic.
    weighted: pesos do desenho (1/π) com erro-padrão sanduíche. Sem pesos, o erro-padrão é o do modelo, e a
    amostra deve ser só a subcoorte (in_random), porque os casos foram sorteados pelo desfecho.
    covariates: colunas extras (por exemplo zlib_ratio, n_unique, step_seen) para separar dose de previsibilidade.
    n_boot > 0: também um intervalo percentil por bootstrap estratificado por faixa.
    """
    from scipy.stats import norm
    if dist not in DISTS:
        raise ValueError(f"dist deve ser um de {DISTS}")
    tm = _times_for(run_dir_or_times, origin)
    sel = tm["at_risk"].to_numpy(bool) & (tm["dup_count"].to_numpy() >= dup_min)
    if dup_max is not None:
        sel &= tm["dup_count"].to_numpy() <= dup_max
    if origin == "seen":
        sel &= ~tm["pre_seen"].to_numpy(bool)
    g = tm[sel].reset_index(drop=True)
    covs = list(covariates)
    ev = g[f"ev_{definition}"].to_numpy(bool)
    lo, hi = g[f"lo_{definition}"].to_numpy(float), g[f"hi_{definition}"].to_numpy(float)
    X = np.column_stack([np.ones(len(g)), np.log(g["dup_count"].to_numpy(float))] + [g[c].to_numpy(float) for c in covs])
    w = g["weight"].to_numpy(float) if (weighted and "weight" in g) else np.ones(len(g))
    w = w / w.mean()
    f = aft_interval_mle(lo, hi, X, w, dist)
    cov = f["cov_robusta"] if weighted else f["cov_modelo"]
    b, se = float(f["theta"][1]), float(math.sqrt(cov[1, 1]))
    z = float(norm.ppf(0.5 + level / 2))
    names = ["c", "log_d", *covs, "log_sigma"]
    res = {"alpha": -b, "se": se, "ci_low": -b - z * se, "ci_high": -b + z * se, "level": level,
           "n": int(len(g)), "n_eventos": int(ev.sum()), "dist": dist, "definition": definition, "origin": origin,
           "weighted": weighted, "covariates": covs, "c": float(f["theta"][0]), "sigma": float(math.exp(f["theta"][-1])),
           "params": dict(zip(names, map(float, f["theta"]))),
           "se_params": dict(zip(names, map(float, np.sqrt(np.diag(cov))))),
           "log_likelihood": f["log_likelihood"], "convergiu": f["convergiu"]}
    if n_boot > 0:
        rng = np.random.default_rng(seed)
        bins = g["dup_bin"].to_numpy()
        groups = [np.flatnonzero(bins == b_) for b_ in np.unique(bins)]
        draws = []
        for _ in range(n_boot):
            idx = np.concatenate([gi[rng.integers(0, len(gi), len(gi))] for gi in groups])
            try:
                draws.append(-float(aft_interval_mle(lo[idx], hi[idx], X[idx], w[idx], dist)["theta"][1]))
            except (ValueError, np.linalg.LinAlgError):
                continue
        a = (1 - level) / 2
        res["boot_ci"] = (float(np.quantile(draws, a)), float(np.quantile(draws, 1 - a))) if draws else None
        res["n_boot_ok"] = len(draws)
    return res


# ----------------------------------------------------------------------------- linha de comando
def _on_signal(signum, frame):
    print(f"sinal {signal.Signals(signum).name}: termino o checkpoint atual e paro", flush=True)
    PREEMPT.set()


def install_signal_handlers() -> None:
    for s in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(s, _on_signal)


def _ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m memgen.pythia_memo",
                                 description="Exp. F: tempo de memorização no Pythia em função das duplicatas")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="monta a amostra estratificada (só CPU)")
    p.add_argument("--out", default="data/pythia/sample.parquet")
    p.add_argument("--n-random", type=int, default=4000, help="subcoorte aleatória por faixa")
    p.add_argument("--n-case", type=int, default=4000, help="memorizadas no fim (escores oficiais) por faixa")
    p.add_argument("--edges", default=",".join(map(str, DEFAULT_EDGES)), help="limites inferiores das faixas")
    p.add_argument("--case-models", default=",".join(DEFAULT_CASE_MODELS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-alt-counts", action="store_true", help="não baixa usvsnsp/duped-num-duplicates")
    p.add_argument("--verify", type=int, default=8, help="sequências conferidas no preshuffled (0 desliga)")
    p.add_argument("--keep-raw", action="store_true", help="mantém os parquets brutos no cache do HF")
    p.add_argument("--force", action="store_true")
    r = sub.add_parser("run", help="mede em/perda em cada checkpoint (GPU)")
    r.add_argument("--model", required=True, choices=SIZES)
    r.add_argument("--sample", default="data/pythia/sample.parquet")
    r.add_argument("--out-root", default="runs/pythia")
    r.add_argument("--steps", type=_ints, default=None, help="lista de checkpoints; padrão: grade log")
    r.add_argument("--n-steps", type=int, default=24)
    r.add_argument("--min-step", type=int, default=128)
    r.add_argument("--batch", type=int, default=512)
    r.add_argument("--dtype", default="float32", choices=DTYPES)
    r.add_argument("--suite", default="v1", choices=SUITES, help="v1: Pythia atuais; v0: os dos escores oficiais")
    r.add_argument("--device", default="cuda")
    r.add_argument("--ckpt-root", default=None, help="onde baixar os checkpoints (padrão: $HF_HOME/pythia_memo)")
    r.add_argument("--limit", type=int, default=None, help="só n sequências espalhadas (teste)")
    r.add_argument("--no-prefetch", action="store_true")
    s = sub.add_parser("summarize", help="tabela por faixa e α (CPU)")
    s.add_argument("run_dir")
    s.add_argument("--origin", default="start", choices=("start", "seen"))
    s.add_argument("--dist", default="lognormal", choices=DISTS)
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        prepare(a.out, a.n_random, a.n_case, tuple(_ints(a.edges)), tuple(a.case_models.split(",")), a.seed,
                not a.no_alt_counts, a.verify, a.keep_raw, a.force)
        return 0
    if a.cmd == "run":
        install_signal_handlers()
        return run(a.model, a.sample, a.out_root, a.steps, a.n_steps, a.min_step, a.batch, a.dtype, a.device,
                   a.ckpt_root, a.limit, not a.no_prefetch, suite=a.suite)
    pd.set_option("display.width", 200)
    for definition in ("stays", "first"):
        print(f"\n== {definition} (origem {a.origin})")
        print(summarize(a.run_dir, definition, a.origin).to_string(index=False))
        if a.origin == "seen":
            continue  # desde a cópia sorteada, só a faixa d = 1 tem leitura limpa: sem ajuste de α
        try:
            f = fit_alpha(a.run_dir, definition, a.origin, a.dist)
            print(f"alpha = {f['alpha']:.3f} (IC 95% {f['ci_low']:.3f} a {f['ci_high']:.3f}; "
                  f"n = {f['n']}, eventos = {f['n_eventos']}, {a.dist})")
        except Exception as e:
            print(f"ajuste falhou: {type(e).__name__}: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
