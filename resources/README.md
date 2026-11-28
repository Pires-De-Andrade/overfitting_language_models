# Recursos fixos do mundo de dados

Arquivos pequenos e versionados a partir dos quais o mundo é gerado (`python -m memgen.world configs/world.yaml`).
Foram extraídos uma única vez por `scripts/extract_resources.py`.

| Arquivo | Conteúdo | Origem | Licença |
|---|---|---|---|
| `templates.json` | 25 templates por atributo, com `{NAME}` e `{VAL}` | [alex-karev/biographies](https://huggingface.co/datasets/alex-karev/biographies) (config `1k`, split `train`), templates recuperados trocando nome e valor por marcadores; frases com nome corrompido (~0,7%) descartadas | Apache-2.0 |
| `pools/cities.txt` | 792 cidades (800 da fonte, sem duplicatas) | alex-karev/biographies | Apache-2.0 |
| `pools/universities.txt` | 200 universidades | alex-karev/biographies | Apache-2.0 |
| `pools/majors.txt` | 100 cursos | alex-karev/biographies | Apache-2.0 |
| `pools/companies.txt` | 499 empresas (500 da fonte, sem duplicatas) | alex-karev/biographies | Apache-2.0 |
| `names/first.txt` | 900 primeiros nomes (femininos e masculinos intercalados por frequência) | Censo dos EUA de 1990 (`dist.female.first`, `dist.male.first`) | Domínio público |
| `names/last.txt` | 1.000 sobrenomes mais frequentes | Censo dos EUA de 1990 (`dist.all.last`) | Domínio público |

Os tamanhos seguem o desenho de Zucchet et al. (2025, *How do language models learn facts?*, ap. B.2):
25 templates por atributo (20 de treino e 5 retidos, divididos por pessoa), 800 cidades, 200 universidades,
100 cursos, 500 empresas, 900 primeiros nomes e 1.000 sobrenomes. As listas originais do Zucchet não são públicas.
