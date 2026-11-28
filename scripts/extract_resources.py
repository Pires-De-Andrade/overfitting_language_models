"""Extrai os recursos fixos do mundo de dados a partir das fontes brutas.

Roda uma única vez; o resultado (pasta resources/) é versionado no repositório, de modo que
o mundo pode ser regenerado sem depender dos downloads originais.

Fontes (baixadas antes em data/raw/):
  - alex-karev/biographies (Hugging Face, Apache-2.0): 25 templates por atributo e as listas
    de cidades, universidades, cursos e empresas, no desenho de Zucchet et al. (2025, ap. B.2).
  - Censo dos EUA de 1990 (domínio público): primeiros nomes femininos e masculinos e sobrenomes.

Uso:  python scripts/extract_resources.py data/raw resources
"""
import collections
import json
import sys
from pathlib import Path

import pyarrow as pa

ATTRS = ["birth_date", "birth_place", "university", "major", "company", "current_location"]
N_FIRST_PER_SEX = 450   # 450 femininos + 450 masculinos = 900 (Zucchet: 900 primeiros/do meio)
N_LAST = 1000           # Zucchet: 1.000 sobrenomes


def read_arrow(path):
    with pa.memory_map(str(path)) as src:
        try:
            return pa.ipc.open_stream(src).read_all().to_pylist()
        except pa.ArrowInvalid:
            return pa.ipc.open_file(src).read_all().to_pylist()


def extract_templates(rows):
    """Recupera os templates trocando nome e valor por {NAME} e {VAL}.

    Frases em que o nome ou o valor não aparecem exatamente uma vez são descartadas
    (o dataset tem ~0,7% de nomes corrompidos, ex.: "Andrew Onitshaoung").
    """
    out = {}
    for a in ATTRS:
        c = collections.Counter()
        for r in rows:
            name, val = r["name"], str(r["labels"][a])
            for s in r[a]:
                if s.count(name) == 1 and s.count(val) == 1:
                    c[s.replace(name, "{NAME}").replace(val, "{VAL}")] += 1
        templates = sorted(c)
        assert len(templates) == 25, (a, len(templates))
        out[a] = templates
    return out


def unique_lines(path):
    seen, out = set(), []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def census_names(path, n):
    """Arquivos do Censo de 1990: NOME FREQ FREQ_ACUM RANK, já ordenados por frequência."""
    names = [line.split()[0].capitalize() for line in Path(path).read_text().splitlines() if line.strip()]
    return names[:n]


def main(raw, out):
    raw, out = Path(raw), Path(out)
    (out / "pools").mkdir(parents=True, exist_ok=True)
    (out / "names").mkdir(parents=True, exist_ok=True)

    rows = read_arrow(raw / "alex-karev/data/1k/train/data-00000-of-00001.arrow")
    (out / "templates.json").write_text(json.dumps(extract_templates(rows), indent=2, ensure_ascii=False))

    for name in ["cities", "companies", "majors", "universities"]:
        items = unique_lines(raw / f"alex-karev/{name}.txt")
        (out / "pools" / f"{name}.txt").write_text("\n".join(items) + "\n", encoding="utf-8")
        print(f"{name}: {len(items)}")

    # Intercala as listas feminina e masculina por ordem de frequência até ter 900 nomes únicos
    # (alguns nomes, como "Jean", aparecem nas duas listas).
    female = census_names(raw / "census/dist.female.first", 10_000)
    male = census_names(raw / "census/dist.male.first", 10_000)
    first = []
    for f, m in zip(female, male):
        for x in (f, m):
            if x not in first and len(first) < 2 * N_FIRST_PER_SEX:
                first.append(x)
    last = census_names(raw / "census/dist.all.last", N_LAST)
    (out / "names" / "first.txt").write_text("\n".join(first) + "\n")
    (out / "names" / "last.txt").write_text("\n".join(last) + "\n")
    print(f"primeiros nomes: {len(first)} | sobrenomes: {len(last)}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
