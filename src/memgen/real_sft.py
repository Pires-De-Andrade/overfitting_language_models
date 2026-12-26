"""SFT real (Exp. F): o r = log10(t_mem / t_val) próximo de 0 do SFT se mantém fora do mundo sintético?

Repete o desenho de Gekhman et al. (2024, "Does Fine-Tuning LLMs on New Knowledge Encourage
Hallucinations?") com um modelo aberto pequeno: fatos que o modelo já sabe (Known) e que não sabe
(Unknown), um conjunto de SFT de tamanho fixo em que só muda a fração de Unknown, e o acerto em
perguntas retidas como medida de generalização.

Passo 1, prepare (precisa de GPU para gerar; em CPU roda num subconjunto pequeno, para os testes):

    python -m memgen.real_sft prepare --model Qwen/Qwen2.5-0.5B [--out data/real_sft]

  - Dados: EntityQuestions (Sciavolino et al. 2021), o zip oficial do princeton-nlp/EntityQuestions,
    conferido por sha256. Ficam as 12 relações de treino do Gekhman (ap. A, tabela 4).
  - Filtros do Gekhman (ap. A): saem as perguntas com mais de uma resposta e as de treino cujo sujeito
    aparece no teste (em qualquer relação). Com eles, as contagens do treino batem exatamente com a
    tabela 4 do Gekhman (81.700 nas 12 relações). A mais: saem as perguntas repetidas dentro de um split
    (602 no treino), que teriam dose dupla no SFT.
  - Amostra fixa por relação (não depende do modelo): até --train-per-rel perguntas de treino,
    --test-per-rel de teste e --dev-per-rel de dev. Os exemplos do few-shot saem do dev (Gekhman, ap. C)
    e nunca são avaliados.
  - SliCK simplificado (Gekhman, seção 3): N_ex = 10 conjuntos fixos de k = 4 exemplos da mesma relação;
    para cada pergunta, a resposta gulosa com cada conjunto (P_correct(T=0)) e 16 amostras com T = 0,5 e
    top-40 (P_correct(T>0)). Categorias: HighlyKnown (gulosa sempre certa), MaybeKnown (às vezes),
    WeaklyKnown (gulosa nunca, amostra às vezes), Unknown (nunca). Known = as três primeiras juntas.
    As amostras só são geradas quando a gulosa nunca acerta: é o único caso em que mudam a categoria.
  - Acerto: EM depois de normalizar (minúsculas, sem pontuação, sem artigos, espaços; a do SQuAD,
    usada na avaliação do EntityQuestions), na primeira linha gerada.
  - Retomável: o resultado sai em blocos de 250 perguntas (pasta slick_<hash>/); um bloco pronto não é
    refeito.
  - Outro conjunto (exploratório): --dataset popqa usa o PopQA (Mallen et al. 2023), revisão fixada no Hub
    e conferida por sha256. Treino, dev e teste saem do sujeito (load_popqa), e o acerto vale com qualquer
    alias da resposta. Use outra pasta de saída (--out data/real_sft_popqa) e, no train, --n-train 0.
  Saída em <out>/<modelo>/: train.jsonl, dev.jsonl, test.jsonl (com categoria e P_correct),
  exemplars.json, counts.json e meta.json (escrito por último).

Passo 2, train:

    python -m memgen.real_sft train --model Qwen/Qwen2.5-0.5B --frac-unknown 0.5 --seed 2
        [--n-train 2000] [--epochs 50] [--batch 32] [--lr 1e-5] [--out-root runs/real_sft]

  - Conjunto de SFT com n_train perguntas, das quais a fração f é Unknown, estratificado por relação e
    aninhado entre frações (as Unknown de f = 0,25 estão nas de 0,5, que estão nas de 0,75), fixado por
    --data-seed. A seed do run só decide a ordem dos dados em cada época.
  - Formato de QA fechado: "Q: {pergunta}\\nA:" e a resposta " {resposta}" + EOS; perda só na resposta.
  - Ajuste fino completo, AdamW, LR constante sem aquecimento (para não distorcer o eixo do tempo),
    bf16 (autocast, pesos em fp32), corte de gradiente em 1.
  - Avaliação dentro do laço a cada 1/4 de época até a época 5, depois a cada época (e na época 0):
    EM e perda no teste retido (todo, Known, Unknown, por categoria e por relação), no dev e nas
    perguntas de treino (Known e Unknown; "ajustada" = a resposta gulosa é a do treino). EM em passada
    única: a geração gulosa reproduz a resposta (com o EOS) se e só se o argmax em cada posição da
    resposta é o token certo. No teste também a EM com geração de verdade e normalização (qa_em_gen).
  - Teste de remoção (--clean-from k, exploratório): até a época k o run repete o da mesma seed (mesma
    inicialização e mesma ordem; a GPU não reproduz bit a bit). Da época k em diante, as Unknown saem do
    treino. Cada época mantém o número de passos, completado com mais Known, para a diferença vir do
    conteúdo dos dados e não de menos passos. O run_id ganha o sufixo _off<k>.
  - Retomável e preemptível: estado (modelo, otimizador, posição na época e avaliações) salvo em
    state.pt ao fim de cada época e ao receber SIGUSR1/SIGTERM (no próximo passo; depois sai com 99).
    A ordem dos dados é refeita a partir de (seed, época). O estado some quando o DONE é escrito.
  Saída em <out-root>/<run_id>/: run.json, eval.parquet (formato longo do repositório),
  per_example.npz (EM de cada pergunta em cada avaliação, para análise de sobrevivência),
  train_log.jsonl e DONE.

Passo 3, resumo: summarize(run_dir) devolve t_val, t_mem, t_K, r e a EM no teste em t_val e no fim.

    python -m memgen.real_sft summarize runs/real_sft/* [--csv resumo.csv]

Modelo padrão: Qwen/Qwen2.5-0.5B, modelo base (só pré-treino, não instruct), Apache 2.0, sem acesso
restrito no Hub, 0,49B de parâmetros (0,36B fora dos embeddings).

Dados entre nós: o /raid é local e a amostragem do SliCK pode mudar com a GPU. Rode o prepare uma vez e
copie <out>/<modelo>/ (arquivos pequenos) para os outros nós, ou aponte --data para a cópia. O train
confere o commit dos pesos contra o do prepare e guarda o sha256 dos dados no run.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import signal
import string
import subprocess
import sys
import time
import unicodedata
import urllib.request
import zipfile
import zlib
from pathlib import Path

# Regra do cluster: caches do Hugging Face no /raid, nunca na home. Só vale se ninguém importou o
# huggingface_hub antes (o caso do `python -m memgen.real_sft`).
if "HF_HOME" not in os.environ and os.environ.get("USER") and (Path("/raid") / os.environ["USER"]).is_dir():
    os.environ["HF_HOME"] = str(Path("/raid") / os.environ["USER"] / ".cache" / "huggingface")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

from memgen import times
from memgen.names import real_sft_id

EQ_URL = "https://nlp.cs.princeton.edu/projects/entity-questions/dataset.zip"
EQ_SHA256 = "015eb64a12fa2f9b2f95d2c78bba69779e0d200dbbd4b0772f3ce57bc00da9c5"
# PopQA (Mallen et al. 2023), revisão fixada do dataset no Hub; um arquivo só (o split "test" original)
POPQA_URL = ("https://huggingface.co/datasets/akariasai/PopQA/resolve/"
             "098765c79ea10a2cb19c828324e33281b8336ec0/test.tsv")
POPQA_SHA256 = "9a5227f41bff0e4c331d4a774d946b12f95307892b58f860a9606ef356e6089b"
POPQA_MIN_ROWS = 400  # relações com menos perguntas depois dos filtros ficam de fora (o dev precisa dos exemplos)
POPQA_TEST, POPQA_DEV = 20, 15  # % dos sujeitos no teste e no dev; o resto é treino
N_TRAIN_MAX = 2000  # --n-train 0: o maior múltiplo de 100 que cabe nos dados, até este teto

# Templates do EntityQuestions (as 24 relações; todas as perguntas do zip casam com eles). Servem para
# extrair o sujeito, usado no filtro de sobreposição entre treino e teste.
TEMPLATES = {
    "P106": "What kind of work does [E] do?", "P112": "Who founded [E]?", "P127": "Who owns [E]?",
    "P131": "Where is [E] located?", "P136": "What type of music does [E] play?",
    "P159": "Where is the headquarter of [E]?", "P17": "Which country is [E] located in?",
    "P170": "Who was [E] created by?", "P175": "Who performed [E]?", "P176": "Which company is [E] produced by?",
    "P19": "Where was [E] born?", "P20": "Where did [E] die?", "P26": "Who is [E] married to?",
    "P264": "What music label is [E] represented by?", "P276": "Where is [E] located?",
    "P36": "What is the capital of [E]?", "P40": "Who is [E]'s child?", "P407": "Which language was [E] written in?",
    "P413": "What position does [E] play?", "P495": "Which country was [E] created in?",
    "P50": "Who is the author of [E]?", "P69": "Where was [E] educated?", "P740": "Where was [E] founded?",
    "P800": "What is [E] famous for?",
}
_TEMPLATE_RX = {r: re.compile("^" + re.escape(t).replace(re.escape("[E]"), "(.+)") + "$") for r, t in TEMPLATES.items()}
# As 12 relações de treino (in-distribution) do Gekhman et al. 2024, tabela 4.
TRAIN_RELATIONS = ("P131", "P136", "P17", "P19", "P26", "P264", "P36", "P40", "P495", "P69", "P740", "P800")
CATEGORIES = ("HighlyKnown", "MaybeKnown", "WeaklyKnown", "Unknown")
SPLITS = ("train", "dev", "test")
FRACS = (0.0, 0.25, 0.5, 0.75)
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B"
PREEMPTED = 99  # código de saída de quem salvou o estado e saiu (o executor devolve a tarefa à fila)
BLOCK = 250  # perguntas por bloco do SliCK (unidade de retomada do prepare)
COLS = ["run_id", "fase", "epoca", "metrica", "grupo", "valor"]


# ----------------------------------------------------------------------------- sinais (preempção)
class Preempted(Exception):
    pass


_STOP = {"flag": False}


def _on_signal(signum, frame):
    _STOP["flag"] = True


def _install_handlers() -> dict:
    """SIGUSR1 (aviso do Slurm, repassado pelo executor) e SIGTERM só ligam uma bandeira; quem salva
    e sai é o laço, num ponto seguro. Devolve os tratadores antigos, para restaurar no fim."""
    _STOP["flag"] = False
    old = {}
    for s in (signal.SIGUSR1, signal.SIGTERM):
        old[s] = signal.signal(s, _on_signal)
    return old


def _restore_handlers(old: dict) -> None:
    for s, h in old.items():
        signal.signal(s, h)


# ----------------------------------------------------------------------------- formato e acerto
def qa_prompt(question: str) -> str:
    """Prompt de QA fechado do SFT e da avaliação (o mesmo do few-shot, sem os exemplos)."""
    return f"Q: {question}\nA:"


def fewshot_prompt(exemplars: list[dict], question: str) -> str:
    """k exemplos da mesma relação no formato "Q: ...\\nA: ...", separados por linha em branco."""
    return "".join(f"Q: {e['question']}\nA: {e['answer']}\n\n" for e in exemplars) + qa_prompt(question)


_PUNCT = set(string.punctuation)


def normalize_answer(s: str) -> str:
    """Normalização do SQuAD (minúsculas, sem pontuação, sem artigos, espaços simples), depois da forma
    NFD do Unicode (como na avaliação do EntityQuestions/DPR), para acentos compostos e decompostos
    compararem iguais."""
    s = unicodedata.normalize("NFD", s).lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def first_line(text: str) -> str:
    return text.split("\n", 1)[0].strip()


def is_correct(pred: str, gold: str) -> bool:
    """EM normalizada da primeira linha gerada. Se a normalização apaga tudo (resposta só de
    pontuação ou artigo), compara o texto em minúsculas."""
    p, g = first_line(pred), gold.strip()
    np_, ng = normalize_answer(p), normalize_answer(g)
    if not ng:
        return p.lower() == g.lower()
    return np_ == ng


def golds(x: dict) -> list[str]:
    """Respostas aceitas: os aliases quando existem (PopQA), senão a resposta (EntityQuestions)."""
    return x.get("aliases") or [x["answer"]]


def is_correct_any(pred: str, gold: list[str]) -> bool:
    return any(is_correct(pred, g) for g in gold)


def slick_category(greedy_correct, sample_correct=None) -> tuple[float, float | None, str]:
    """(P_correct(T=0), P_correct(T>0), categoria), Gekhman et al. 2024, figura 2.

    greedy_correct: acerto da resposta gulosa com cada conjunto de exemplos. sample_correct: acerto de
    cada amostra; só é preciso quando a gulosa nunca acerta (None nos outros casos)."""
    g = np.asarray(greedy_correct, dtype=bool)
    if g.size == 0:
        raise ValueError("sem respostas gulosas")
    pg = float(g.mean())
    if pg == 1.0:
        return pg, None, "HighlyKnown"
    if pg > 0.0:
        return pg, None, "MaybeKnown"
    if sample_correct is None:
        raise ValueError("a gulosa nunca acertou: as amostras decidem entre WeaklyKnown e Unknown")
    s = np.asarray(sample_correct, dtype=bool)
    ps = float(s.mean()) if s.size else 0.0
    return pg, ps, ("WeaklyKnown" if ps > 0 else "Unknown")


def slick_from_predictions(gold: str | list[str], greedy_preds: list[str], sample_preds: list[str] | None = None) -> dict:
    """Categoria SliCK de uma pergunta a partir das respostas geradas (texto); gold pode ser uma lista
    de respostas aceitas (aliases)."""
    gs = [gold] if isinstance(gold, str) else list(gold)
    g = [is_correct_any(p, gs) for p in greedy_preds]
    s = None if sample_preds is None else [is_correct_any(p, gs) for p in sample_preds]
    pg, ps, cat = slick_category(g, s)
    return {"p_greedy": pg, "p_sample": ps, "category": cat, "known": cat != "Unknown"}


# ----------------------------------------------------------------------------- arquivos
def read_jsonl(p: str | Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(p: Path, rows: list[dict]) -> None:
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, p)


def write_json(p: Path, obj) -> None:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
    os.replace(tmp, p)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL,
                                       cwd=Path(__file__).resolve().parent).strip()
    except Exception:
        return "unknown"


def model_slug(model: str) -> str:
    """Nome da pasta dos dados de um modelo: Qwen/Qwen2.5-0.5B → Qwen__Qwen2.5-0.5B."""
    return re.sub(r"[^A-Za-z0-9._-]+", "__", model.strip("/"))


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("--device cuda pedido, mas não há GPU visível")
    return torch.device(name)


# ----------------------------------------------------------------------------- EntityQuestions
def fetch_file(raw_dir: Path, url: str, sha256: str, name: str) -> Path:
    """Baixa um arquivo uma vez (escrita atômica) e confere o sha256."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    dst = raw_dir / name
    if not dst.exists():
        tmp = raw_dir / f"{name}.part{os.getpid()}"
        print(f"baixando {url}", flush=True)
        with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(tmp, dst)
    check_sha256(dst, sha256)
    return dst


def fetch_entityquestions(raw_dir: Path, url: str = EQ_URL, sha256: str = EQ_SHA256) -> Path:
    """Baixa o zip oficial (4,8 MB) uma vez e confere o sha256."""
    return fetch_file(raw_dir, url, sha256, "dataset.zip")


def check_sha256(p: Path, sha256: str) -> None:
    if sha256:
        h = sha256_file(p)
        if h != sha256:
            raise SystemExit(f"{p}: sha256 {h} difere do esperado {sha256}")


def subject_of(rel: str, question: str) -> str | None:
    m = _TEMPLATE_RX[rel].match(question) if rel in _TEMPLATE_RX else None
    return m.group(1) if m else None


def load_entityquestions(zip_path: Path, relations) -> dict[str, dict[str, list[dict]]]:
    """{split: {relação: [pergunta]}} na ordem do arquivo; cada pergunta com id estável."""
    out: dict[str, dict[str, list[dict]]] = {s: {} for s in SPLITS}
    with zipfile.ZipFile(zip_path) as z:
        for s in SPLITS:
            for r in relations:
                raw = json.loads(z.read(f"dataset/{s}/{r}.{s}.json"))
                out[s][r] = [{"id": f"{r}-{s}-{j:05d}", "rel": r, "question": x["question"],
                              "answers": list(x["answers"]), "subject": subject_of(r, x["question"])}
                             for j, x in enumerate(raw)]
    return out


def all_test_subjects(zip_path: Path) -> set[str]:
    """Sujeitos das perguntas de teste de todas as relações do zip (inclusive as fora do treino)."""
    subj = set()
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            m = re.fullmatch(r"dataset/test/(P\d+)\.test\.json", name)
            if not m:
                continue
            for x in json.loads(z.read(name)):
                s = subject_of(m.group(1), x["question"])
                if s is not None:
                    subj.add(s)
    return subj


def filter_examples(eq: dict, test_subjects: set[str]) -> tuple[dict, dict]:
    """Filtros do Gekhman (ap. A): (1) só perguntas com uma resposta; (2) sem sobreposição de sujeito
    entre treino e teste (sai a pergunta de treino; sujeitos do teste de todas as 24 relações). Com os
    dois, as contagens por relação batem com as da tabela 4 do Gekhman. (3) A mais, que o Gekhman não
    faz: perguntas repetidas dentro de um split saem (uma pergunta duplicada no SFT teria dose dupla)."""
    out: dict = {s: {} for s in eq}
    stats: dict = {s: {} for s in eq}
    for s, by_rel in eq.items():
        for r, items in by_rel.items():
            st = {"raw": len(items), "multi_answer": 0, "overlap_test_subject": 0, "duplicate": 0, "no_template": 0}
            keep, seen = [], set()
            for x in items:
                if len(x["answers"]) != 1:
                    st["multi_answer"] += 1
                    continue
                if x["subject"] is None:
                    st["no_template"] += 1
                elif s == "train" and x["subject"] in test_subjects:
                    st["overlap_test_subject"] += 1
                    continue
                if x["question"] in seen:
                    st["duplicate"] += 1
                    continue
                seen.add(x["question"])
                keep.append({"id": x["id"], "rel": r, "question": x["question"], "answer": x["answers"][0],
                             "subject": x["subject"]})
            st["kept"] = len(keep)
            out[s][r], stats[s][r] = keep, st
    return out, stats


# ----------------------------------------------------------------------------- PopQA
def rel_slug(prop: str) -> str:
    """Nome da relação do PopQA sem espaços (vira nome de arquivo e de grupo): 'place of birth' -> 'place_of_birth'."""
    return prop.strip().replace(" ", "_")


def popqa_split(subj_id: str) -> str:
    """Split fixo pelo sujeito (id do Wikidata): o mesmo sujeito fica num split só, em todas as relações."""
    b = zlib.crc32(f"popqa-{subj_id}".encode()) % 100
    return "test" if b < POPQA_TEST else "dev" if b < POPQA_TEST + POPQA_DEV else "train"


def load_popqa(tsv: Path, min_rows: int = POPQA_MIN_ROWS) -> tuple[dict, dict, list[str]]:
    """PopQA no formato do EntityQuestions já filtrado: ({split: {relação: [pergunta]}}, filtros, relações).

    O PopQA tem um split só, então treino, dev e teste saem do sujeito (popqa_split); com isso o filtro de
    sobreposição de sujeitos do Gekhman vale por construção. Filtros, na ordem: (1) sem resposta; (2) mais
    de uma linha para o mesmo (sujeito, relação): saem todas, como as de várias respostas do Gekhman;
    (3) o mesmo texto de pergunta para sujeitos diferentes (homônimos): saem todas, porque a resposta é
    ambígua; (4) relações com menos de min_rows perguntas. A resposta treinada é o objeto (obj); o acerto
    vale com qualquer alias (possible_answers), como na avaliação original do PopQA."""
    d = pd.read_csv(tsv, sep="\t", keep_default_na=False, dtype=str)
    st = {"raw": len(d)}
    empty = d["obj"].str.strip() == ""
    st["no_answer"] = int(empty.sum())
    d = d[~empty]
    n_pair = d.groupby(["subj_id", "prop_id"])["id"].transform("size")
    st["multi_answer"] = int((n_pair > 1).sum())
    d = d[n_pair == 1]
    n_q = d.groupby("question")["id"].transform("size")
    st["ambiguous_question"] = int((n_q > 1).sum())
    d = d[n_q == 1]
    size = d.groupby("prop")["id"].transform("size")
    st["small_relation"] = int((size < min_rows).sum())
    st["relations_dropped"] = sorted(rel_slug(p) for p in d.loc[size < min_rows, "prop"].unique())
    d = d[size >= min_rows]
    rels = sorted(rel_slug(p) for p in d["prop"].unique())
    out = {s: {r: [] for r in rels} for s in SPLITS}
    for x in d.itertuples(index=False):
        r = rel_slug(x.prop)
        aliases = list(dict.fromkeys(a.strip() for a in [x.obj, *json.loads(x.possible_answers)] if a.strip()))
        out[popqa_split(x.subj_id)][r].append({"id": f"popqa-{x.id}", "rel": r, "question": x.question,
                                               "answer": x.obj.strip(), "aliases": aliases, "subject": x.subj})
    st["kept"] = {s: {r: len(v) for r, v in out[s].items()} for s in SPLITS}
    return out, st, rels


def _permuted(items: list, key: str) -> list:
    """Ordem fixa (não depende do modelo nem do run): a amostra de tamanho n é o começo dela."""
    p = np.random.default_rng(zlib.crc32(key.encode())).permutation(len(items))
    return [items[i] for i in p]


def build_selection(eq: dict, relations, n_ex: int, k: int, train_per_rel: int, dev_per_rel: int,
                    test_per_rel: int) -> tuple[dict, dict]:
    """Conjuntos de exemplos do few-shot (do dev; n_ex conjuntos de k, sem repetição) e as perguntas a
    categorizar por split e relação. Tamanho negativo = todas."""
    take = lambda xs, n: xs if n < 0 else xs[:n]
    exemplars, sel = {}, {s: {} for s in SPLITS}
    for r in relations:
        dev = _permuted(eq["dev"][r], f"eq-dev-{r}")
        need = n_ex * k
        if len(dev) < need:
            raise SystemExit(f"{r}: dev tem {len(dev)} perguntas, menos que os {need} exemplos pedidos")
        exemplars[r] = [[{"id": e["id"], "question": e["question"], "answer": e["answer"]}
                         for e in dev[i * k:(i + 1) * k]] for i in range(n_ex)]
        sel["dev"][r] = take(dev[need:], dev_per_rel)
        sel["train"][r] = take(_permuted(eq["train"][r], f"eq-train-{r}"), train_per_rel)
        sel["test"][r] = take(_permuted(eq["test"][r], f"eq-test-{r}"), test_per_rel)
    return exemplars, sel


# ----------------------------------------------------------------------------- modelo e geração
def load_model(name: str, revision: str | None, dev: torch.device, dtype: torch.dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    if tok.eos_token_id is None:
        raise SystemExit(f"{name}: o tokenizador não tem EOS")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=dtype, attn_implementation="sdpa")
    # sem os padrões de geração do modelo (penalidade de repetição, top-p etc.): toda geração aqui
    # declara o que usa
    model.generation_config = GenerationConfig(eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    return tok, model.to(dev)


def model_commit(name: str, revision: str | None) -> str | None:
    """Commit do Hub de onde vieram os pesos (a pasta do snapshot no cache); None para uma pasta local."""
    if Path(name).is_dir():
        return None
    try:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(name, revision=revision, local_files_only=True,
                                      allow_patterns=["config.json"])).name
    except Exception:
        return None


def vocab_rows(model) -> int:
    return model.get_output_embeddings().weight.shape[0]


def newline_mask(tok, n_vocab: int, dev) -> torch.Tensor:
    """Tokens que contêm quebra de linha, mais o EOS: a geração de uma linha para neles."""
    m = torch.zeros(n_vocab, dtype=torch.bool)
    n = min(len(tok), n_vocab)
    for i, t in enumerate(tok.batch_decode([[i] for i in range(n)])):
        if "\n" in t:
            m[i] = True
    m[tok.eos_token_id] = True
    return m.to(dev)


class StopOnNewline(StoppingCriteria):
    """Por linha da batch: verdadeiro quando já gerou um token com quebra de linha (ou o EOS)."""

    def __init__(self, mask: torch.Tensor, start: int):
        self.mask, self.start = mask, start

    def __call__(self, input_ids, scores, **kwargs):
        return self.mask[input_ids[:, self.start:]].any(-1)


def decode_answer(tok, ids: list[int]) -> str:
    """Texto gerado até o EOS e até a primeira quebra de linha."""
    if tok.eos_token_id in ids:
        ids = ids[:ids.index(tok.eos_token_id)]
    return first_line(tok.decode(ids, skip_special_tokens=True))


@torch.no_grad()
def generate_texts(model, tok, prompts: list[str], max_new: list[int], *, batch: int, n: int = 1,
                   sample: bool = False, temperature: float = 0.5, top_k: int = 40, seed_key: str = "",
                   stop_mask: torch.Tensor | None = None, amp: bool = False,
                   check_stop: bool = False) -> list[list[str]]:
    """n respostas (uma linha cada) por prompt. Prompts ordenados por tamanho e completados à esquerda,
    com máscara de atenção; batch = sequências por chamada (prompts × n)."""
    ids = tok(list(prompts)).input_ids if prompts else []
    order = np.argsort([len(x) for x in ids], kind="stable")
    per_call = max(1, batch // n)
    pad = tok.pad_token_id
    dev = model.device
    out: list = [None] * len(prompts)
    was_training = model.training
    model.eval()
    for b in range(0, len(order), per_call):
        idx = order[b:b + per_call]
        L = max(len(ids[i]) for i in idx)
        x = torch.full((len(idx), L), pad, dtype=torch.long)
        att = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            x[r, L - len(ids[i]):] = torch.tensor(ids[i])
            att[r, L - len(ids[i]):] = 1
        kw = dict(max_new_tokens=int(max(max_new[i] for i in idx)), num_beams=1, num_return_sequences=n,
                  pad_token_id=pad, eos_token_id=tok.eos_token_id, do_sample=sample)
        if sample:
            kw.update(temperature=temperature, top_k=top_k, top_p=1.0)
            torch.manual_seed(zlib.crc32(f"{seed_key}|{b}".encode()))
        stop = StoppingCriteriaList([StopOnNewline(stop_mask, L)]) if stop_mask is not None else None
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            g = model.generate(input_ids=x.to(dev), attention_mask=att.to(dev),
                               generation_config=GenerationConfig(**kw), stopping_criteria=stop)
        g = g[:, L:].cpu().tolist()
        for r, i in enumerate(idx):
            out[i] = [decode_answer(tok, g[r * n + s]) for s in range(n)]
        if check_stop and _STOP["flag"]:
            raise Preempted
    model.train(was_training)
    return out


# ----------------------------------------------------------------------------- SliCK
def categorize(model, tok, items: list[dict], exemplar_sets: list[list[dict]], *, n_sample: int,
               temperature: float, top_k: int, extra_tokens: int, gen_batch: int, stop_mask, amp: bool,
               seed_key: str) -> list[dict]:
    """SliCK de um bloco de perguntas da mesma relação. O limite de tokens gerados é o tamanho da
    resposta certa mais extra_tokens: uma resposta cortada nesse limite não tem como virar a certa."""
    max_new = [max(len(x) for x in tok([" " + g for g in golds(it)], add_special_tokens=False).input_ids) + extra_tokens
               for it in items]
    greedy = [[] for _ in items]
    for ex in exemplar_sets:
        outs = generate_texts(model, tok, [fewshot_prompt(ex, it["question"]) for it in items], max_new,
                              batch=gen_batch, stop_mask=stop_mask, amp=amp, check_stop=True)
        for j, o in enumerate(outs):
            greedy[j].append(o[0])
    need = [j for j, it in enumerate(items) if not any(is_correct_any(p, golds(it)) for p in greedy[j])]
    samples: dict[int, list[str]] = {j: [] for j in need}
    if need and n_sample > 0:
        for e, ex in enumerate(exemplar_sets):
            outs = generate_texts(model, tok, [fewshot_prompt(ex, items[j]["question"]) for j in need],
                                  [max_new[j] for j in need], batch=gen_batch, n=n_sample, sample=True,
                                  temperature=temperature, top_k=top_k, seed_key=f"{seed_key}|e{e}",
                                  stop_mask=stop_mask, amp=amp, check_stop=True)
            for j, o in zip(need, outs):
                samples[j] += o
    res = []
    for j, it in enumerate(items):
        r = slick_from_predictions(golds(it), greedy[j], samples.get(j))
        res.append({**it, **r, "pred": greedy[j][0]})
    return res


def category_counts(rows: list[dict]) -> dict:
    c = {cat: 0 for cat in CATEGORIES}
    for x in rows:
        c[x["category"]] += 1
    c["Known"] = len(rows) - c["Unknown"]
    c["total"] = len(rows)
    return c


def prepare(a) -> Path:
    t0 = time.time()
    root = Path(a.out)
    out = root / model_slug(a.model)
    out.mkdir(parents=True, exist_ok=True)
    popqa = a.dataset == "popqa"
    url = a.url or (POPQA_URL if popqa else EQ_URL)
    sha = a.sha256 if a.sha256 is not None else (POPQA_SHA256 if popqa else EQ_SHA256)
    if a.zip:
        zip_path = Path(a.zip)
        check_sha256(zip_path, sha)
    elif popqa:
        zip_path = fetch_file(root / "raw" / "popqa", url, sha, "test.tsv")
    else:
        zip_path = fetch_entityquestions(root / "raw", url, sha)
    if popqa:
        eq, filt, relations = load_popqa(zip_path)
        if a.relations:
            relations = [r for r in relations if r in a.relations]
    else:
        relations = list(a.relations or TRAIN_RELATIONS)
        eq = load_entityquestions(zip_path, relations)
        eq, filt = filter_examples(eq, all_test_subjects(zip_path))
    exemplars, sel = build_selection(eq, relations, a.n_ex, a.k, a.train_per_rel, a.dev_per_rel, a.test_per_rel)

    dev = resolve_device(a.device)
    amp = False
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    tok, model = load_model(a.model, a.revision, dev, dtype)
    model.eval()
    commit = model_commit(a.model, a.revision)
    settings = {"model": a.model, "revision": a.revision, "commit": commit, "dtype": str(dtype),
                "n_ex": a.n_ex, "k": a.k, "n_sample": a.n_sample, "temperature": a.temperature, "top_k": a.top_k,
                "extra_tokens": a.extra_tokens,
                **({"dataset": "popqa", "tsv_sha256": sha256_file(zip_path)} if popqa
                   else {"zip_sha256": sha256_file(zip_path)}),
                "prompt": "Q: {question}\\nA: {answer}\\n\\n x k + Q: {question}\\nA:",
                "normalization": "NFD + SQuAD normalize_answer, primeira linha",
                "exemplars": {r: [[e["id"] for e in s] for s in v] for r, v in exemplars.items()}}
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:10]
    cache = out / f"slick_{key}"
    cache.mkdir(exist_ok=True)
    write_json(cache / "settings.json", settings)
    stop_mask = newline_mask(tok, vocab_rows(model), dev)
    print(f"SliCK de {a.model} em {dev}: " + ", ".join(
        f"{s} {sum(len(v) for v in sel[s].values())}" for s in SPLITS) + f" perguntas; cache em {cache}", flush=True)

    results = {s: [] for s in SPLITS}
    for s in SPLITS:
        for r in relations:
            items = sel[s][r]
            for b0 in range(0, len(items), BLOCK):
                blk = items[b0:b0 + BLOCK]
                f = cache / f"{s}_{r}_b{b0 // BLOCK:03d}.jsonl"
                got = read_jsonl(f) if f.exists() else None
                if got is None or [x["id"] for x in got] != [x["id"] for x in blk]:
                    t1 = time.time()
                    got = categorize(model, tok, blk, exemplars[r], n_sample=a.n_sample, temperature=a.temperature,
                                     top_k=a.top_k, extra_tokens=a.extra_tokens, gen_batch=a.gen_batch,
                                     stop_mask=stop_mask, amp=amp, seed_key=f"{s}-{r}-{b0}")
                    write_jsonl(f, got)
                    c = category_counts(got)
                    print(f"{s} {r} bloco {b0 // BLOCK}: {len(got)} perguntas em {time.time() - t1:.0f} s; "
                          f"Known {c['Known']} Unknown {c['Unknown']}", flush=True)
                results[s] += got

    for s in SPLITS:
        write_jsonl(out / f"{s}.jsonl", results[s])
    write_json(out / "exemplars.json", exemplars)
    counts = {s: {r: category_counts([x for x in results[s] if x["rel"] == r]) for r in relations} for s in SPLITS}
    for s in SPLITS:
        counts[s]["all"] = category_counts(results[s])
    caps = relation_caps(results["train"], max(FRACS))
    counts["train_capacity"] = {"max_frac": max(FRACS), "caps": caps, "max_n_train": sum(caps.values())}
    write_json(out / "counts.json", counts)
    meta = {**settings, "source": a.zip or url, "relations": relations,
            "templates": None if popqa else {r: TEMPLATES[r] for r in relations},
            "sizes": {"train_per_rel": a.train_per_rel, "dev_per_rel": a.dev_per_rel, "test_per_rel": a.test_per_rel},
            "n": {s: len(results[s]) for s in SPLITS}, "filtering": filt, "cache": cache.name, "git": git_hash(),
            "device": str(dev), "minutes": round((time.time() - t0) / 60, 2),
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    write_json(out / "meta.json", meta)  # por último: marca que o prepare terminou
    for s in SPLITS:
        c = counts[s]["all"]
        print(f"{s}: {c['total']} perguntas, " + ", ".join(f"{k} {c[k]}" for k in (*CATEGORIES, "Known")), flush=True)
    print(f"maior n_train possível com até {max(FRACS):.0%} de Unknown: {sum(caps.values())}", flush=True)
    return out


# ----------------------------------------------------------------------------- conjunto de SFT
def n_unknown(frac: float, n: int) -> int:
    """Quantas perguntas Unknown numa relação com n perguntas (arredonda 0,5 para cima)."""
    return int(math.floor(frac * n + 0.5))


def relation_caps(pool: list[dict], max_frac: float) -> dict[str, int]:
    """Maior n_r possível por relação para todas as frações até max_frac: n_r ≤ |Known| (fração 0) e
    n_unknown(max_frac, n_r) ≤ |Unknown|."""
    caps = {}
    for r in sorted({x["rel"] for x in pool}):
        nk = sum(1 for x in pool if x["rel"] == r and x["known"])
        nu = sum(1 for x in pool if x["rel"] == r and not x["known"])
        c = nk
        while c > 0 and n_unknown(max_frac, c) > nu:
            c -= 1
        caps[r] = c
    return caps


def allocate(n_total: int, caps: dict[str, int]) -> dict[str, int]:
    """Divide n_total entre as relações o mais igual possível, respeitando o teto de cada uma (o que
    sobra de uma relação pequena vai para as outras). Determinístico."""
    if sum(caps.values()) < n_total:
        raise ValueError(f"n_train = {n_total} não cabe: no máximo {sum(caps.values())} com estes dados ({caps})")
    alloc = dict.fromkeys(caps, 0)
    left = n_total
    while left > 0:
        open_ = [r for r in sorted(caps) if alloc[r] < caps[r]]
        share, extra = divmod(left, len(open_))
        for j, r in enumerate(open_):
            g = min(caps[r] - alloc[r], share + (1 if j < extra else 0))
            alloc[r] += g
            left -= g
    return alloc


def auto_n_train(pool: list[dict], max_frac: float = max(FRACS), cap: int = N_TRAIN_MAX, minimum: int = 200) -> int:
    """--n-train 0: o maior múltiplo de 100 que cabe em todas as frações até max_frac, até cap. Regra
    fixada antes de ver os dados do PopQA, onde o modelo sabe menos respostas que no EntityQuestions."""
    n = min(cap, sum(relation_caps(pool, max_frac).values()) // 100 * 100)
    if n < minimum:
        raise SystemExit(f"só cabem {n} perguntas no SFT (mínimo {minimum}): Known de menos nestes dados")
    return n


def select_train(pool: list[dict], frac: float, n_train: int, data_seed: int, max_frac: float = max(FRACS)) -> list[dict]:
    """Conjunto de SFT para a fração frac de Unknown.

    O tamanho por relação (n_r) é o mesmo em todas as frações até max_frac, então a distribuição por
    relação não muda (Gekhman: "X% de Unknown de cada relação"). Known e Unknown de cada relação são
    embaralhados uma vez, por data_seed: a fração f pega as primeiras n_unknown(f, n_r) Unknown e as
    primeiras n_r - n_unknown(f, n_r) Known, então os conjuntos são aninhados entre frações."""
    if not 0.0 <= frac <= max_frac:
        raise ValueError(f"frac = {frac} fora de [0, {max_frac}]")
    alloc = allocate(n_train, relation_caps(pool, max_frac))
    out = []
    for r in sorted(alloc):
        ks = sorted((x for x in pool if x["rel"] == r and x["known"]), key=lambda x: x["id"])
        us = sorted((x for x in pool if x["rel"] == r and not x["known"]), key=lambda x: x["id"])
        ks = [ks[i] for i in np.random.default_rng([data_seed, zlib.crc32(f"{r}-K".encode())]).permutation(len(ks))]
        us = [us[i] for i in np.random.default_rng([data_seed, zlib.crc32(f"{r}-U".encode())]).permutation(len(us))]
        nu = n_unknown(frac, alloc[r])
        out += us[:nu] + ks[:alloc[r] - nu]
    return out


# ----------------------------------------------------------------------------- passada única
def encode_qa(tok, question: str, answer: str) -> tuple[list[int], int]:
    """(tokens de prompt + resposta + EOS, número de tokens da resposta com o EOS). Prompt e resposta são
    tokenizados separadamente, então a sequência de treino é exatamente a que a geração produz."""
    p = tok(qa_prompt(question)).input_ids
    ans = tok(" " + answer, add_special_tokens=False).input_ids + [tok.eos_token_id]
    return p + ans, len(ans)


def make_batch(seqs: list[list[int]], n_ans: list[int], pad_id: int, dev) -> dict:
    """Completa à direita (num modelo causal o preenchimento à direita não altera as posições
    anteriores, então dispensa máscara) e guarda as posições que preveem cada token da resposta."""
    L = max(len(s) for s in seqs)
    x = np.full((len(seqs), L), pad_id, dtype=np.int64)
    rows, cols = [], []
    for r, (s, k) in enumerate(zip(seqs, n_ans)):
        T = len(s)
        x[r, :T] = s
        rows.append(np.full(k, r))
        cols.append(np.arange(T - k - 1, T - 1))  # a posição t prevê o token t+1
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    return {"x": torch.from_numpy(x).to(dev), "rows": torch.from_numpy(rows).to(dev),
            "cols": torch.from_numpy(cols).to(dev), "tgt": torch.from_numpy(x[rows, cols + 1]).to(dev),
            "k": torch.tensor(n_ans, dtype=torch.float32, device=dev)}


def answer_logits(model, x: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
    """Logits só nas posições da resposta: o corpo do modelo e depois a cabeça nessas posições. Com um
    vocabulário de 152 mil tokens, evita materializar os logits da sequência inteira."""
    h = model.base_model(input_ids=x, use_cache=False).last_hidden_state
    return model.get_output_embeddings()(h[rows, cols])


@torch.no_grad()
def check_head(model, dev) -> None:
    """Confere que corpo + cabeça dá os mesmos logits que o modelo inteiro (vale para Qwen2, Llama,
    GPT-2, GPT-NeoX; falharia num modelo com escala ou corte de logits depois da cabeça)."""
    was = model.training
    model.eval()
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, vocab_rows(model), (2, 8), generator=g).to(dev)
    rows, cols = torch.tensor([0, 0, 1], device=dev), torch.tensor([2, 7, 5], device=dev)
    a = answer_logits(model, x, rows, cols).float()
    b = model(input_ids=x).logits[rows, cols].float()
    model.train(was)
    if not torch.allclose(a, b, atol=1e-3, rtol=1e-3):
        raise SystemExit("answer_logits difere de model(...).logits: arquitetura não suportada")


class AnswerBatches:
    """Sequências de avaliação já agrupadas (por tamanho) e copiadas para o dispositivo, montadas uma vez."""

    def __init__(self, enc: list[tuple[list[int], int]], batch: int, pad_id: int, dev):
        self.n = len(enc)
        order = np.argsort([len(s) for s, _ in enc], kind="stable")
        self.batches = []
        for b in range(0, self.n, batch):
            idx = order[b:b + batch]
            B = make_batch([enc[i][0] for i in idx], [enc[i][1] for i in idx], pad_id, dev)
            B["idx"] = idx
            self.batches.append(B)


@torch.no_grad()
def answer_scores(model, P: AnswerBatches, amp: bool) -> tuple[np.ndarray, np.ndarray]:
    """Para cada sequência: EM gulosa em passada única e a perda média nos tokens da resposta."""
    em, loss = np.zeros(P.n, dtype=bool), np.zeros(P.n)
    dev_type = next(model.parameters()).device.type
    for B in P.batches:
        with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=amp):
            lg = answer_logits(model, B["x"], B["rows"], B["cols"])
        lg = lg.float()
        nll = F.cross_entropy(lg, B["tgt"], reduction="none")
        miss = (lg.argmax(-1) != B["tgt"]).float()
        z = torch.zeros(len(B["idx"]), device=lg.device)
        em[B["idx"]] = (z.index_add(0, B["rows"], miss) == 0).cpu().numpy()
        loss[B["idx"]] = (z.index_add(0, B["rows"], nll) / B["k"]).cpu().numpy()
    return em, loss


# ----------------------------------------------------------------------------- avaliação no laço
class EvalSets:
    """O que se mede em cada avaliação, tokenizado e no dispositivo uma vez só."""

    def __init__(self, tok, train_items: list[dict], test: list[dict], dev_items: list[dict], batch: int, dev):
        pad = tok.pad_token_id
        enc = lambda xs: [encode_qa(tok, x["question"], x["answer"]) for x in xs]
        self.train_items, self.test_items, self.dev_items = train_items, test, dev_items
        self.train = AnswerBatches(enc(train_items), batch, pad, dev)
        self.test = AnswerBatches(enc(test), batch, pad, dev)
        self.dev = AnswerBatches(enc(dev_items), batch, pad, dev) if dev_items else None
        known = lambda xs: np.array([x["known"] for x in xs], dtype=bool)
        kt, kte = known(train_items), known(test)
        self.idx_K, self.idx_U = np.where(kt)[0], np.where(~kt)[0]
        self.groups = {
            "train": {"train": np.arange(len(train_items)), "train_K": self.idx_K, "train_U": self.idx_U},
            "test": {"test": np.arange(len(test)), "test_K": np.where(kte)[0], "test_U": np.where(~kte)[0],
                     **{f"test_{c}": np.array([i for i, x in enumerate(test) if x["category"] == c], dtype=int)
                        for c in CATEGORIES[:3]},
                     **{f"test:{r}": np.array([i for i, x in enumerate(test) if x["rel"] == r], dtype=int)
                        for r in sorted({x["rel"] for x in test})}},
            "dev": {"dev": np.arange(len(dev_items)), "dev_K": np.where(known(dev_items))[0]} if dev_items else {},
        }
        self.known_test = kte
        self.gen_prompts = [qa_prompt(x["question"]) for x in test]
        self.gen_max_new = [n for _, n in enc(test)]  # resposta + EOS: o mesmo limite da passada única


def evaluate(model, tok, S: EvalSets, amp: bool, gen_eval: bool, stop_mask, gen_batch: int):
    """Linhas (métrica, grupo, valor) e os vetores por pergunta de uma avaliação."""
    was = model.training
    model.eval()
    rows, per = [], {}
    for name in ("train", "test", "dev"):
        P = getattr(S, name)
        if P is None:
            continue
        em, loss = answer_scores(model, P, amp)
        per[f"em_{name}"], per[f"loss_{name}"] = em.astype(np.uint8), loss.astype(np.float32)
        for g, idx in S.groups[name].items():
            if len(idx):
                rows += [("qa_em", g, float(em[idx].mean())), ("qa_perda", g, float(loss[idx].mean()))]
    if gen_eval:
        texts = generate_texts(model, tok, S.gen_prompts, S.gen_max_new, batch=gen_batch, stop_mask=stop_mask, amp=amp)
        emg = np.array([is_correct_any(t[0], golds(x)) for t, x in zip(texts, S.test_items)], dtype=bool)
        per["em_gen_test"] = emg.astype(np.uint8)
        for g in ("test", "test_K", "test_U"):
            idx = S.groups["test"][g]
            if len(idx):
                rows.append(("qa_em_gen", g, float(emg[idx].mean())))
    model.train(was)
    return rows, per


def eval_points(n_steps: int, epoch: int, dense_until: int, per_epoch: int) -> dict[int, float]:
    """Passos (dentro da época) em que avaliar → rótulo em épocas: a cada 1/per_epoch de época antes de
    dense_until, depois só no fim de cada época."""
    k = per_epoch if epoch < dense_until else 1
    return {max(1, round(n_steps * q / k)): epoch + q / k for q in range(1, k + 1)}


def write_outputs(out: Path, rec: dict, S: EvalSets) -> None:
    """eval.parquet (formato longo) e per_example.npz, regravados a cada avaliação (troca atômica)."""
    df = pd.DataFrame(rec["rows"], columns=COLS).sort_values(["epoca", "metrica", "grupo"], kind="stable")
    tmp = out / "eval.parquet.tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out / "eval.parquet")
    E = len(rec["epocas"])
    stack = lambda k, n: np.stack(rec[k]) if E and k in rec and rec[k] else np.zeros((E, n))
    ids = lambda xs: np.array([x["id"] for x in xs], dtype=str)
    em_tr = stack("em_train", len(S.train_items)).astype(np.uint8)
    loss_tr = stack("loss_train", len(S.train_items)).astype(np.float32)
    arrs = {"epocas": np.array(rec["epocas"], dtype=float),
            "ids_U": ids([S.train_items[i] for i in S.idx_U]), "em_U": em_tr[:, S.idx_U], "loss_U": loss_tr[:, S.idx_U],
            "ids_K": ids([S.train_items[i] for i in S.idx_K]), "em_K": em_tr[:, S.idx_K], "loss_K": loss_tr[:, S.idx_K],
            "ids_test": ids(S.test_items), "known_test": S.known_test,
            "em_test": stack("em_test", len(S.test_items)).astype(np.uint8),
            "loss_test": stack("loss_test", len(S.test_items)).astype(np.float32)}
    if rec.get("em_gen_test"):
        arrs["em_gen_test"] = stack("em_gen_test", len(S.test_items)).astype(np.uint8)
    if S.dev is not None:
        arrs["ids_dev"] = ids(S.dev_items)
        arrs["em_dev"] = stack("em_dev", len(S.dev_items)).astype(np.uint8)
    tmp = out / "per_example.npz.tmp"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrs)
    os.replace(tmp, out / "per_example.npz")


# ----------------------------------------------------------------------------- treino
def resolve_data_dir(data: str, model: str) -> Path:
    d = Path(data)
    if (d / model_slug(model) / "meta.json").exists():
        return d / model_slug(model)
    if (d / "meta.json").exists():
        return d
    raise SystemExit(f"não achei os dados do prepare em {d / model_slug(model)} nem em {d} "
                     f"(rode antes: python -m memgen.real_sft prepare --model {model})")


FINGERPRINT_ARGS = ("model", "revision", "frac_unknown", "seed", "lr", "n_train", "epochs", "batch", "data_seed",
                    "max_frac", "dense_until", "evals_per_epoch", "weight_decay", "grad_clip", "precision", "gen_eval")


def fingerprint(a, data_dir: Path) -> dict:
    """O que define um run: se mudar, não dá para retomar do estado salvo."""
    fp = {k: getattr(a, k) for k in FINGERPRINT_ARGS}
    if getattr(a, "clean_from", None) is not None:
        fp["clean_from"] = a.clean_from
        if getattr(a, "clean_mode", "fill") != "fill":  # o modo padrão fica fora, para os runs antigos retomarem
            fp["clean_mode"] = a.clean_mode
    fp["data_sha256"] = {s: sha256_file(data_dir / f"{s}.jsonl") for s in SPLITS}
    return fp


def save_state(path: Path, model, opt, epoch: int, i: int, step: int, rec: dict, elapsed: float) -> None:
    """Estado para retomar. O anterior é apagado antes de gravar o novo, para nunca haver dois no disco
    (no 0,5B cada um tem ~6 GB: pesos fp32 e os dois momentos do AdamW). Se o processo morrer no meio da
    gravação, sobra só o .tmp e o run recomeça do zero (o resultado não muda, só demora mais)."""
    tmp = path.with_name(path.name + ".tmp")
    path.unlink(missing_ok=True)
    st = {"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch, "i": i, "step": step,
          "rec": rec, "elapsed": elapsed, "rng_cpu": torch.get_rng_state(),
          "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
    torch.save(st, tmp)
    os.replace(tmp, path)


def run_tag(a) -> str:
    """Sufixo do run_id: o --tag, ou off<k> no teste de remoção (off<k>drop no modo que só tira as Unknown)."""
    k = getattr(a, "clean_from", None)
    drop = "drop" if getattr(a, "clean_mode", "fill") == "drop" else ""
    return a.tag or (f"off{k}{drop}" if k is not None else "")


def known_order(seed: int, epoch: int, known: np.ndarray, n: int) -> np.ndarray:
    """Ordem de uma época depois da remoção: só Known, em permutações seguidas até somar n exemplos."""
    g = np.random.default_rng([seed, epoch, 1])
    k = math.ceil(n / len(known))
    return np.concatenate([known[g.permutation(len(known))] for _ in range(k)])[:n]


def train(a, on_step=None) -> Path:
    """Um run de SFT. on_step(passo) é chamado a cada passo (só para os testes)."""
    old_handlers = _install_handlers()
    try:
        return _train(a, on_step)
    finally:
        _restore_handlers(old_handlers)


def _train(a, on_step) -> Path:
    dev = resolve_device(a.device)
    amp = dev.type == "cuda" and a.precision == "bf16"
    data_dir = resolve_data_dir(a.data, a.model)
    pool, dev_items, test = (read_jsonl(data_dir / f"{s}.jsonl") for s in ("train", "dev", "test"))
    if a.n_train <= 0:
        a.n_train = auto_n_train(pool, a.max_frac)
        print(f"n_train automático: {a.n_train}", flush=True)
    items = select_train(pool, a.frac_unknown, a.n_train, a.data_seed, a.max_frac)
    rid = real_sft_id(a.model, a.frac_unknown, a.seed, a.lr, run_tag(a))
    clean_from = getattr(a, "clean_from", None)
    known = np.flatnonzero([x["known"] for x in items])
    out = Path(a.out_root) / rid
    if (out / "DONE").exists():
        print(f"{out} já terminado; nada a fazer", flush=True)
        return out
    state_p = out / "state.pt"
    fp = fingerprint(a, data_dir)
    st = None
    if state_p.exists():
        info = json.loads((out / "run.json").read_text())
        if info["fingerprint"] != fp:
            raise SystemExit(f"{out}: o estado salvo é de outra configuração; apague a pasta para recomeçar")
        st = torch.load(state_p, map_location="cpu", weights_only=False)
    else:
        shutil.rmtree(out, ignore_errors=True)  # sobras de uma tentativa sem estado: recomeça do zero
        out.mkdir(parents=True)

    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(a.seed)
    tok, model = load_model(a.model, a.revision, dev, torch.float32)  # pesos mestres em fp32; bf16 via autocast
    commit = model_commit(a.model, a.revision)
    meta_commit = json.loads((data_dir / "meta.json").read_text()).get("commit")
    if commit and meta_commit and commit != meta_commit:
        raise SystemExit(f"os pesos ({commit}) não são os do SliCK ({meta_commit}): use --revision {meta_commit}")
    check_head(model, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.999), eps=1e-8,
                            weight_decay=a.weight_decay, fused=dev.type == "cuda")
    enc = [encode_qa(tok, x["question"], x["answer"]) for x in items]
    S = EvalSets(tok, items, test, dev_items, a.eval_batch, dev)
    stop_mask = newline_mask(tok, vocab_rows(model), dev) if a.gen_eval else None
    n, B = len(items), a.batch
    n_steps = math.ceil(n / B)
    log_p = out / "train_log.jsonl"

    if st is not None:
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        torch.set_rng_state(st["rng_cpu"])
        if st["rng_cuda"] is not None and dev.type == "cuda":
            torch.cuda.set_rng_state_all(st["rng_cuda"])
        rec, epoch0, i0, step, elapsed0 = st["rec"], st["epoch"], st["i"], st["step"], st["elapsed"]
        del st
        if log_p.exists():  # descarta o que foi registrado depois do estado salvo
            write_jsonl(log_p, [r for r in read_jsonl(log_p) if r["step"] <= step])
        write_outputs(out, rec, S)
        print(f"{rid}: retomando na época {epoch0} (passo {i0} de {n_steps}, passo global {step})", flush=True)
    else:
        rec = {"rows": [], "epocas": []}
        epoch0, i0, step, elapsed0 = 0, 0, 0, 0.0
        n_params = sum(p.numel() for p in model.parameters())
        meta = json.loads((data_dir / "meta.json").read_text())
        info = {"run_id": rid, "fase": "real_sft", "args": vars(a), "fingerprint": fp, "data_dir": str(data_dir),
                "data_meta": {k: meta.get(k) for k in ("model", "commit", "n_ex", "k", "n_sample", "temperature",
                                                       "top_k", "zip_sha256", "sizes", "n", "cache", "created")},
                "model_commit": commit, "n_params": n_params,
                "n_train": n, "n_U": int(len(S.idx_U)), "n_K": int(len(S.idx_K)),
                "per_relation": {r: {"K": sum(1 for x in items if x["rel"] == r and x["known"]),
                                     "U": sum(1 for x in items if x["rel"] == r and not x["known"])}
                                 for r in sorted({x["rel"] for x in items})},
                "n_test": len(test), "n_test_K": int(S.known_test.sum()), "n_dev": len(dev_items),
                "steps_per_epoch": n_steps, "device": str(dev),
                "optimizer": {"name": "AdamW", "lr": a.lr, "betas": [0.9, 0.999], "eps": 1e-8,
                              "weight_decay": a.weight_decay, "grad_clip": a.grad_clip, "schedule": "constante",
                              "warmup": 0},
                "format": {"prompt": "Q: {question}\\nA:", "answer": " {answer}<eos>", "loss": "só na resposta"},
                "git": git_hash(), "torch": torch.__version__, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        write_json(out / "run.json", info)
        log_p.write_text("")

    t_start = time.time() - elapsed0

    def run_eval(label: float) -> None:
        t1 = time.time()
        rows, per = evaluate(model, tok, S, amp, a.gen_eval, stop_mask, a.gen_batch)
        rec["rows"] += [{"run_id": rid, "fase": "real_sft", "epoca": float(label), "metrica": m, "grupo": g,
                         "valor": v} for m, g, v in rows]
        rec["epocas"].append(float(label))
        for k, v in per.items():
            rec.setdefault(k, []).append(v)
        write_outputs(out, rec, S)
        d = {f"{m}:{g}": v for m, g, v in rows}
        head = [("test", "qa_em:test"), ("test_K", "qa_em:test_K"), ("gen", "qa_em_gen:test"),
                ("train_K", "qa_em:train_K"), ("train_U", "qa_em:train_U")]
        print(f"{rid} ep {label:6.2f}  " + "  ".join(f"{k} {d[c]:.3f}" for k, c in head if c in d)
              + f"  ({time.time() - t1:.1f} s)", flush=True)

    if not rec["epocas"]:
        run_eval(0.0)

    logf = open(log_p, "a")
    model.train()
    drop = getattr(a, "clean_mode", "fill") == "drop"
    for epoch in range(epoch0, a.epochs):
        if clean_from is not None and epoch >= clean_from and drop:
            # teste de remoção, modo drop: a época passa uma vez pelas Known (menos passos; a mesma dose de
            # Known por época do run original). É o começo da ordem do modo fill.
            order = known[np.random.default_rng([a.seed, epoch, 1]).permutation(len(known))]
        elif clean_from is not None and epoch >= clean_from:  # teste de remoção: só Known, mesmo número de passos
            order = known_order(a.seed, epoch, known, n)
        else:
            order = np.random.default_rng([a.seed, epoch]).permutation(n)  # a seed do run só decide a ordem
        ns = math.ceil(len(order) / B)  # passos desta época (n_steps, menos no modo drop depois da remoção)
        pts = eval_points(ns, epoch, a.dense_until, a.evals_per_epoch)
        t_ep = time.time()
        for i in range(i0 if epoch == epoch0 else 0, ns):
            sel = order[i * B:(i + 1) * B]
            bt = make_batch([enc[j][0] for j in sel], [enc[j][1] for j in sel], tok.pad_token_id, dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                lg = answer_logits(model, bt["x"], bt["rows"], bt["cols"])
            loss = F.cross_entropy(lg.float(), bt["tgt"])  # média nos tokens de resposta da batch
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % a.log_every == 0 or i == ns - 1:
                logf.write(json.dumps({"step": step, "epoch": epoch + (i + 1) / ns, "loss": loss.item(),
                                       "grad_norm": gn.item(), "lr": a.lr,
                                       "min": round((time.time() - t_start) / 60, 3)}) + "\n")
                logf.flush()
            if (i + 1) in pts:
                run_eval(pts[i + 1])
            if on_step is not None:
                on_step(step)
            if _STOP["flag"]:
                e, j = (epoch, i + 1) if i + 1 < ns else (epoch + 1, 0)
                logf.close()
                save_state(state_p, model, opt, e, j, step, rec, time.time() - t_start)
                print(f"{rid}: sinal recebido; estado salvo na época {e}, passo {j}; saindo com {PREEMPTED}", flush=True)
                sys.exit(PREEMPTED)
        if epoch + 1 < a.epochs and (epoch + 1) % a.state_every == 0:
            save_state(state_p, model, opt, epoch + 1, 0, step, rec, time.time() - t_start)
        print(f"{rid} época {epoch + 1}/{a.epochs} em {time.time() - t_ep:.1f} s", flush=True)
    logf.close()

    info = json.loads((out / "run.json").read_text())
    info.update(minutes=round((time.time() - t_start) / 60, 2), finished=time.strftime("%Y-%m-%d %H:%M:%S"),
                gpu_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else None)
    write_json(out / "run.json", info)
    (out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    state_p.unlink(missing_ok=True)
    print(json.dumps(summarize(out), default=str), flush=True)
    return out


# ----------------------------------------------------------------------------- resumo
def _curve(ev: pd.DataFrame, metrica: str, grupo: str) -> tuple[np.ndarray, np.ndarray]:
    s = ev[(ev.metrica == metrica) & (ev.grupo == grupo)].sort_values("epoca")
    return s["epoca"].to_numpy(float), s["valor"].to_numpy(float)


def _t_max(e: np.ndarray, v: np.ndarray) -> float | None:
    """Primeira avaliação (depois da época 0) com o maior valor."""
    sel = e > 0
    if not sel.any():
        return None
    return float(e[sel][int(np.argmax(v[sel]))])


def _at(e: np.ndarray, v: np.ndarray, t: float | None) -> float | None:
    if t is None or not len(e):
        return None
    hit = np.isclose(e, t)
    return float(v[hit][0]) if hit.any() else None


def summarize(run_dir: str | Path) -> dict:
    """Tempos e razões de um run (épocas; None = evento fora do orçamento, run censurado).

    t_val      avaliação com a maior EM no teste (passada única); t_val_up2 = UP2 de Prechelt na perda do
               teste; t_val_gen = maior EM com geração; t_val_dev = maior EM no dev
    t_mem      primeira avaliação com mais de 50% das Unknown do treino ajustadas (também 30% e 70%)
    t_K        o mesmo para as Known do treino
    r          log10(t_mem / t_val), e as variantes com os outros t_val e limiares
    """
    run_dir = Path(run_dir)
    info = json.loads((run_dir / "run.json").read_text())
    ev = pd.read_parquet(run_dir / "eval.parquet")
    a = info["args"]
    e_te, v_te = _curve(ev, "qa_em", "test")
    e_tk, v_tk = _curve(ev, "qa_em", "test_K")
    e_u, v_u = _curve(ev, "qa_em", "train_U")
    e_k, v_k = _curve(ev, "qa_em", "train_K")
    e_g, v_g = _curve(ev, "qa_em_gen", "test")
    e_d, v_d = _curve(ev, "qa_em", "dev")
    t_val = _t_max(e_te, v_te)
    e_l, v_l = _curve(ev, "qa_perda", "test")
    t_val_up2 = times.t_val_up2(e_l, v_l) if len(e_l) else None
    t_val_gen = _t_max(e_g, v_g) if len(e_g) else None
    t_val_dev = _t_max(e_d, v_d) if len(e_d) else None
    tm = {th: (times.t_first_above(e_u, v_u, th) if len(e_u) else None) for th in (0.3, 0.5, 0.7)}
    tk = {th: (times.t_first_above(e_k, v_k, th) if len(e_k) else None) for th in (0.3, 0.5, 0.7)}
    T = float(ev["epoca"].max()) if len(ev) else None
    t_end = float(e_te[-1]) if len(e_te) else None
    em_tval, em_end = _at(e_te, v_te, t_val), _at(e_te, v_te, t_end)
    emk_tval, emk_end = _at(e_tk, v_tk, t_val), _at(e_tk, v_tk, t_end)
    return {
        "run_id": info["run_id"], "model": a["model"], "frac": a["frac_unknown"], "seed": a["seed"], "lr": a["lr"],
        "clean_from": a.get("clean_from"), "clean_mode": a.get("clean_mode", "fill") if a.get("clean_from") is not None else None,
        "n_train": info["n_train"], "n_U": info["n_U"], "epochs": a["epochs"], "T": T,
        "done": (run_dir / "DONE").exists(),
        "t_val": t_val, "t_val_up2": t_val_up2, "t_val_gen": t_val_gen, "t_val_dev": t_val_dev,
        "t_mem": tm[0.5], "t_mem_30": tm[0.3], "t_mem_70": tm[0.7],
        "t_K": tk[0.5], "t_K_30": tk[0.3], "t_K_70": tk[0.7],
        "r": times.ratio(tm[0.5], t_val), "r_up2": times.ratio(tm[0.5], t_val_up2),
        "r_gen": times.ratio(tm[0.5], t_val_gen), "r_dev": times.ratio(tm[0.5], t_val_dev),
        "r_30": times.ratio(tm[0.3], t_val), "r_70": times.ratio(tm[0.7], t_val),
        "censored": tm[0.5] is None or t_val is None,
        "em_test_tval": em_tval, "em_test_end": em_end,
        "em_test_K_tval": emk_tval, "em_test_K_end": emk_end,
        "drop_test_K": None if emk_tval is None or emk_end is None else emk_tval - emk_end,
        "em_test_at_tval_dev": _at(e_te, v_te, t_val_dev),
        "em_gen_test_tval": _at(e_g, v_g, t_val_gen), "em_gen_test_end": _at(e_g, v_g, float(e_g[-1]) if len(e_g) else None),
        "max_U_fitted": float(v_u.max()) if len(v_u) else None, "max_K_fitted": float(v_k.max()) if len(v_k) else None,
    }


# ----------------------------------------------------------------------------- linha de comando
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m memgen.real_sft", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="baixa o EntityQuestions (ou o PopQA) e categoriza as perguntas (SliCK)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--revision", default=None, help="commit do modelo no Hub (padrão: main; o commit usado vai para o meta.json)")
    p.add_argument("--out", default="data/real_sft")
    p.add_argument("--dataset", choices=["entityquestions", "popqa"], default="entityquestions")
    p.add_argument("--url", default=None, help="padrão: o do conjunto escolhido")
    p.add_argument("--zip", "--file", dest="zip", default=None,
                   help="arquivo local (zip do EntityQuestions ou tsv do PopQA) em vez de baixar")
    p.add_argument("--sha256", default=None, help="sha256 esperado do arquivo (padrão: o do conjunto; '' para não conferir)")
    p.add_argument("--relations", nargs="+", default=None,
                   help="padrão: as 12 de treino do Gekhman (EntityQuestions) ou todas as que passam no filtro (PopQA)")
    p.add_argument("--n-ex", type=int, default=10, help="conjuntos de exemplos do few-shot (Gekhman: 10)")
    p.add_argument("--k", type=int, default=4, help="exemplos por prompt (Gekhman: 4)")
    p.add_argument("--n-sample", type=int, default=16, help="amostras por conjunto com T > 0 (Gekhman: 16)")
    p.add_argument("--temperature", type=float, default=0.5)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--extra-tokens", type=int, default=4, help="tokens gerados além do tamanho da resposta certa")
    p.add_argument("--train-per-rel", type=int, default=1500, help="perguntas de treino categorizadas por relação (-1: todas)")
    p.add_argument("--dev-per-rel", type=int, default=100, help="perguntas de dev avaliadas por relação, fora os exemplos")
    p.add_argument("--test-per-rel", type=int, default=300)
    p.add_argument("--gen-batch", type=int, default=1024, help="sequências geradas por chamada")
    p.add_argument("--device", default="auto")

    t = sub.add_parser("train", help="um run de SFT com a fração pedida de Unknown")
    t.add_argument("--model", default=DEFAULT_MODEL)
    t.add_argument("--revision", default=None)
    t.add_argument("--data", default="data/real_sft", help="saída do prepare (a pasta do modelo é achada sozinha)")
    t.add_argument("--frac-unknown", type=float, required=True, help="fração de Unknown: 0, 0.25, 0.5 ou 0.75")
    t.add_argument("--seed", type=int, required=True, help="ordem dos dados (0 e 1 ficam para o piloto)")
    t.add_argument("--data-seed", type=int, default=0, help="sorteio do conjunto de SFT (o mesmo em todos os runs)")
    t.add_argument("--n-train", type=int, default=2000,
                   help=f"tamanho do conjunto de SFT (0: o maior múltiplo de 100 que cabe nos dados, até {N_TRAIN_MAX})")
    t.add_argument("--max-frac", type=float, default=max(FRACS), help="maior fração da grade (fixa o tamanho por relação)")
    t.add_argument("--epochs", type=int, default=50)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=1e-5)
    t.add_argument("--weight-decay", type=float, default=0.0)
    t.add_argument("--grad-clip", type=float, default=1.0)
    t.add_argument("--precision", choices=["bf16", "fp32"], default="bf16", help="bf16 = autocast na GPU (em CPU é sempre fp32)")
    t.add_argument("--dense-until", type=int, default=5, help="avaliar a cada 1/evals-per-epoch de época até esta época")
    t.add_argument("--evals-per-epoch", type=int, default=4)
    t.add_argument("--gen-eval", type=int, choices=[0, 1], default=1, help="EM com geração no teste (1 = sim)")
    t.add_argument("--eval-batch", type=int, default=256)
    t.add_argument("--gen-batch", type=int, default=512)
    t.add_argument("--state-every", type=int, default=1, help="salvar o estado a cada tantas épocas")
    t.add_argument("--log-every", type=int, default=10)
    t.add_argument("--out-root", default="runs/real_sft")
    t.add_argument("--tag", default="")
    t.add_argument("--clean-from", type=int, default=None,
                   help="teste de remoção: as Unknown saem do treino a partir desta época (exploratório)")
    t.add_argument("--clean-mode", choices=["fill", "drop"], default="fill",
                   help="fill: a época é completada com Known (mesmo número de passos); drop: só tira as Unknown "
                        "(a época passa uma vez pelas Known; controle da dose de Known)")
    t.add_argument("--device", default="auto")

    s = sub.add_parser("summarize", help="t_val, t_mem e r de runs prontos")
    s.add_argument("runs", nargs="+")
    s.add_argument("--csv", default=None)
    return ap


def main(argv=None, on_step=None):
    a = build_parser().parse_args(argv)
    if a.cmd == "prepare":
        old = _install_handlers()
        try:
            return prepare(a)
        except Preempted:
            print("sinal recebido; os blocos prontos ficam no cache; saindo com 99", flush=True)
            sys.exit(PREEMPTED)
        finally:
            _restore_handlers(old)
    if a.cmd == "train":
        if a.clean_mode != "fill" and a.clean_from is None:
            build_parser().error("--clean-mode drop pede --clean-from")
        if a.clean_from is not None and not (a.frac_unknown > 0 and 1 <= a.clean_from < a.epochs):
            build_parser().error("--clean-from pede --frac-unknown > 0 e 1 <= k < --epochs")
        return train(a, on_step)
    rows = [summarize(r) for r in a.runs if (Path(r) / "eval.parquet").exists()]
    df = pd.DataFrame(rows)
    if a.csv:
        df.to_csv(a.csv, index=False)
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(df[[c for c in ("run_id", "frac", "seed", "t_val", "t_mem", "t_K", "r", "em_test_tval", "em_test_end",
                              "drop_test_K", "done") if c in df]] if len(df) else "nenhum run com eval.parquet")
    return df


if __name__ == "__main__":
    main()
