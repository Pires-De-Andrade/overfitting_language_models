# Memorization vs. generalization in language models

**Does a language model start to overfit at the moment it memorizes the examples that have no pattern?**

We train small GPT-NeoX models (~25M non-embedding parameters) under controlled conditions and, in every run,
measure two moments:

- **t_val**: when the model *generalizes best*. This is the classic early-stopping point.
- **t_mem**: when it *memorizes a "hard subgroup"* of patternless data. This subgroup plays the role of random
  labels: random-token canaries in pre-training, and facts about unknown people in fine-tuning.

The diagnostic is the log-ratio between the two:

$$ r = \log_{10}\frac{t_\text{mem}}{t_\text{val}} $$

The central hypothesis (H0) is that the two coincide (|r| ≤ ε = log₁₀ 1.5), which we test with an equivalence
test. Grokking serves as a **negative control**: there, memorization is known to come long before generalization (r ≪ 0).

> **Status.** The design is closed, and all code is written and tested (39 tests). The pilot has not run yet, so
> **there are no results in this repository**. All figures below are schematics or are drawn from the fixed
> design. The preregistration (`preregistro.md`, in Portuguese) is committed after the pilot and before the
> main grid.

Course project for Supervised Machine Learning (INF/UFG).

---

## The idea in one figure

![Schematic of the r diagnostic in three regimes](docs/img/diagnostic.png)

| Phase | Data | t_val (generalization) | Hard subgroup → t_mem | Role |
|---|---|---|---|---|
| **Pre-training** | TinyStories + synthetic biographies + canaries | Minimum of validation perplexity ([UP₂ rule](#definitions), Prechelt 1998) | First evaluation with > 50% of canaries fitted | **When** overfitting starts (correlational) |
| **SFT** | Questions about known (K) and unknown (U) people | Maximum exact match on held-out known people (Gekhman et al. 2024) | First evaluation with > 50% of the U questions in the SFT set fitted | **Why** (the share of U is manipulated, so this phase is causal) |
| **Grokking** | Addition mod 113 (Nanda et al. 2023) | Validation accuracy ≥ 99% (Power et al. 2022) | Training accuracy > 50% | Negative control: r ≪ 0 |

The framing follows Feldman (2020) and Feldman & Zhang (2020). Some memorization is useful: here, the facts
about known people, which the model must later retrieve with questions it never saw. Other memorization has no
pattern to learn: the canaries and the facts about unknown people. We ask whether overfitting starts when the
second kind kicks in.

### Hypotheses

| | Statement |
|---|---|
| **H0** | In pre-training and in SFT, the mean of r across conditions is equivalent to 0 (within ±ε), and so is the difference between the two phases |
| **H1** | Pre-training: stories and biographies are learned before the canaries are memorized; regularization delays t_mem without changing the best perplexity much. *Rival* (Tirumala et al. 2022): canaries are memorized before the validation minimum |
| **H2** | SFT: unknown facts are fitted after known ones; after t_mem, accuracy on held-out known people drops, and drops more as the share of unknown people grows (Gekhman et al. 2024); stopping at t_val preserves knowledge |
| **H3** | Grokking: r ≪ −ε; more weight decay shrinks \|r\|; with no weight decay there is no grokking within the budget |
| **E1** (exploratory) | SFT that starts from the t_val checkpoint fits unknown facts more slowly and loses less knowledge than SFT from the last checkpoint |

---

## System overview

```mermaid
flowchart LR
  subgraph W["Data world (deterministic, configs/world.yaml)"]
    TS["TinyStoriesV2<br/>deduplicated, split by story<br/>nested subsets 1M ⊂ 5M ⊂ 20M tokens"]
    PE["3,000 synthetic people<br/>6 attributes each<br/>K = known, U = unknown"]
    CA["400 canaries<br/>32 uniform random token ids"]
    TK["SentencePiece BPE<br/>4,096 tokens"]
  end
  W --> EP["Epoch assembly<br/>data.py"]
  EP --> PT["Pre-training<br/>pretrain.py"]
  PT --> C1[("checkpoints")]
  C1 --> SFT["SFT on questions<br/>sft.py"]
  SFT --> C2[("checkpoints")]
  C1 --> EV["Offline evaluation<br/>evaluate.py"]
  C2 --> EV
  GR["Grokking<br/>grokking.py<br/>(measured in-loop)"] --> PQ
  EV --> PQ[("eval.parquet per run<br/>run · phase · epoch · metric · group · value")]
  PQ --> TI["t_val, t_mem, r<br/>times.py"]
  TI --> AN["Tests, sensitivity, figures<br/>analysis.py"]
```

Training only trains and saves checkpoints. Every measurement is computed afterwards from the checkpoints and
written in a single long format, so adding a metric never requires retraining.

### The data world

![People splits and SFT composition](docs/img/data_world.png)

- **People.** Each person has a unique three-part name (from the 1990 US Census lists) and six attributes:
  birth date, birth city, university, major, company and work city. The value pools and the 25 sentence
  templates per attribute come from [alex-karev/biographies](https://huggingface.co/datasets/alex-karev/biographies),
  which follows Zucchet et al. (2025). Details and licenses are in [resources/README.md](resources/README.md).
- **Biographies.** Only the 2,000 K people appear in pre-training. Every epoch each of them gets E freshly
  sampled biographies: the facts repeat, the wording does not. This varied wording is what makes facts
  extractable (Allen-Zhu & Li 2023).
- **Templates split per person.** For each person and attribute, 20 templates are used in training and 5 are
  held out. "Known" is measured by completing a held-out template (cloze), so it measures the fact, not the
  sentence.
- **Questions.** The questions use the exact format of Allen-Zhu & Li (2023), for example
  `What is the birth city of {NAME}? Answer: {VAL}.` The SFT set always has 4,800 questions, and only the
  share coming from unknown people changes. The shares are stratified per attribute (Gekhman et al. 2024) and
  nested across conditions.
- **Canaries.** Canaries are duplicated 1, 4 or 16 times per epoch, with 100 canaries per level, to get a
  dose–response curve (Carlini et al. 2023). Another 100 "ghost" canaries are never trained on and serve as a
  control.

### How an epoch is packed

![Packing of one epoch into 512-token windows](docs/img/packing.png)

- Stories and biographies are shuffled every epoch, concatenated and cut into 512-token windows, as in
  llama2.c and Pythia.
- Each copy of a canary opens its own window at position 0. It is therefore always seen in exactly the context
  used to test it: `[BOS]` + 16 tokens, after which the model must reproduce the remaining 16.
- Each epoch's data is a deterministic function of the run seed and the epoch number.

---

## Execution pipeline

```mermaid
flowchart TD
  subgraph PILOT["Pilot — python -m memgen.pilot (seeds 0, 1; grokking seeds 100–102)"]
    P0["P0 smoke test,<br/>end to end"] --> P1["P1 learning rate<br/>{2, 4, 8}×10⁻⁴"]
    P1 --> P2["P2 biographies per epoch<br/>E ∈ {1, 2, 4}"]
    P2 --> P3["P3 controls<br/>no canaries · seed 1 · 20M subset"]
    P3 --> P4["P4 primary canary level"]
    P4 --> P5["P5 SFT with 0% and 50% unknown"]
    P5 --> P6["P6 grokking budget"]
  end
  P6 --> G{"Gate 1<br/>all criteria met?"}
  G -- "no" --> FB["apply the fallback written<br/>in the preregistration, rerun"]
  FB --> PILOT
  G -- "yes" --> FR["freeze the preregistration<br/>(commit, before any test run)"]
  subgraph GRID["Main grid — python -m memgen.grid (seeds 2–10)"]
    H1["H1 · 12 pre-training runs<br/>{5M, 20M} × {no reg, reg} × 3 seeds"] --> H2["H2 · 6 more pre-trainings<br/>+ 12 SFT runs"]
    H2 --> H3["H3 · 24 grokking runs<br/>(clean + 10% label noise)"]
    H3 --> E1["E1 · 3 SFT runs from t_val"]
    E1 --> H3b["H3 · 12 grokking runs<br/>with 50% training split"]
    H3b --> H2c["H2c · the only access<br/>to the K_final split"]
  end
  FR --> GRID
  GRID --> AN["python -m memgen.analysis<br/>results/: tests, sensitivity, figures"]
```

- **The pilot decides nothing by hand.** Each rule of the preregistration (for example *"the largest learning
  rate whose minimum perplexity is within 2% of the best"*) is a pure function, unit-tested on made-up inputs.
  The pilot writes every choice, together with its evidence, to `runs/pilot/decisoes.md`.
- **The grid is resumable.** It skips finished runs, and before each run it waits until the GPU has enough free
  memory, since the GPU is shared. Once a run is evaluated, it keeps only the checkpoints that later steps can
  use.
- **The ordering matches the cut order** in case time runs out: the exploratory E1 and the 50%-split grokking
  runs come last.

### Gate 1 (all must hold before the grid)

| Criterion | Measured as |
|---|---|
| Facts are extractable | Cloze exact match on held-out templates ≥ 80% at the end of pre-training |
| Validation degrades | UP₂ finds t_val within 60 epochs on the 5M and 20M subsets |
| Canaries are harmless | \|PPL_min(no canaries) − PPL_min(seed 0)\| ≤ \|PPL_min(seed 1) − PPL_min(seed 0)\| |
| Hard subgroup is fittable | The primary canary level passes 50% within the budget |
| SFT works | > 50% exact match on the unknown questions within 50 epochs |
| Warmup does not distort time | t_val and t_mem come after the 300 warmup steps |

---

## Model and training

| | Value | Source |
|---|---|---|
| Architecture | GPT-NeoX (Pythia): 8 layers, d_model 512, 8 heads, MLP 2048 with GELU, rotary on 25% of head dims, sequential residual, untied embeddings, context 512, vocab 4,096 (~25.2M non-embedding) | Biderman et al. 2023; size of Zucchet et al. 2025 |
| Optimizer | AdamW β = (0.9, 0.95); weight decay only on matrices; gradient clipping at 1.0; bf16 mixed precision | Pythia |
| Schedule | 300-step linear warmup, then a **constant** learning rate (a decaying schedule would distort the time axis) | Hägele et al. 2024; Nakkiran et al. 2019 |
| Pre-training | Batch 128 × 512 tokens, 60 epochs; regularization off (WD 0, dropout 0) or on (WD 0.1, dropout 0.1) | — |
| SFT | Fresh optimizer, constant LR 3×10⁻⁵ with no warmup, batch 128, 50 epochs, loss only on answer tokens | Zucchet et al. 2025 (app. F.1); Gekhman et al. 2024 |
| Grokking | Addition mod 113, 1 layer, d_model 128, no LayerNorm, AdamW 10⁻³, full batch; weight decay {0, 0.1, 0.3, 1} | Nanda et al. 2023 |
| Checkpoints | Every ¼ epoch up to epoch 10, then every epoch | — |

Measured on an RTX 4090 while another job was also using the GPU, so these are upper bounds:
- one 5M-token pre-training run (60 epochs, with `torch.compile`) takes about 15 minutes;
- one SFT epoch takes about 1.4 seconds;
- one 50k-epoch grokking run takes about 4 minutes.

## Definitions

- **Exact match.** Generation is always greedy, and a prediction counts as correct only if the generated
  tokens are identical to the answer tokens. It is computed in a single forward pass: greedy decoding
  reproduces the answer exactly when, with the answer as input, the argmax at every answer position is the
  answer token. This is tested against token-by-token generation.
- **t_val in pre-training (UP₂, Prechelt 1998).** Validation is checked at the end of each 1-epoch strip. The
  stopping epoch s is the first strip end at which validation got worse twice in a row. t_val is then the
  evaluation with the lowest validation perplexity up to s, including the dense quarter-epoch evaluations.
- **Hallucination** (Gekhman et al. 2024) is measured in two ways:
  1. the drop in accuracy on held-out known people;
  2. confidence and "plausible answer" rate on unknown people. An answer is plausible if it is a valid value
     for the attribute, even though it is wrong.
- **Censoring.** A run whose event never happens within the budget is counted, plotted as "> T" and left out of
  the mean. The sensitivity analysis sets t = T for it instead.

## Statistics

- **H0: equivalence.** We use the two one-sided tests procedure (TOST), via the 90% t-interval of the mean of r
  (Schuirmann 1987; Lakens 2017). The result is read as follows:
  - the whole interval lies inside ±ε → *equivalent*;
  - the whole interval lies outside ±ε → *different*;
  - otherwise → *inconclusive*, which is a legitimate outcome.
- **Directional claims.** These use sign tests. The threshold is the smallest k with one-sided p ≤ 0.05
  (10/12, 8/9, 6/6).
- **H2b** regresses the drop in accuracy on held-out known people on the share of unknown people.
- **Sensitivity** is always reported for:
  - t_mem thresholds of 30% and 70%;
  - t_val taken as the global minimum;
  - every canary level;
  - ε ∈ {log 1.25, log 2};
  - bootstrap intervals (Efron & Tibshirani 1993);
  - censored runs at t = T;
  - grokking with a 99% threshold and with label noise.
- **Seed separation.** Seeds 0 and 1 are used only to make pilot choices, and never in a test.

---

## Reproducing

```bash
uv sync                                   # Python 3.12, PyTorch, Transformers
uv run python -m memgen.world configs/world.yaml   # builds data/world/ (downloads TinyStoriesV2, ~2.2 GB)
uv run pytest -q                          # 39 tests
uv run python -m memgen.pilot             # pilot + automatic decisions → runs/pilot/decisoes.md
uv run python -m memgen.grid --dry-run    # what the grid will run
uv run python -m memgen.grid              # main grid (resumable)
uv run python -m memgen.analysis          # results/ (tables and figures)
```

Single runs can be launched directly, for example
`python -m memgen.pretrain --subset 5000000 --reg sem --seed 2 --lr 4e-4 --E 1 --compile`, then
`python -m memgen.evaluate runs/pretrain/<run_id>`.

## Repository layout

```
configs/      world.yaml (data world), pretrain.yaml (fixed training config)
resources/    templates, value pools and name lists (small, versioned; see its README)
scripts/      extract_resources.py, make_readme_figures.py
src/memgen/
  world.py      builds the data world: stories, people, questions, canaries, tokenizer
  data.py       assembles one pre-training epoch into 512-token windows
  model.py      GPT-NeoX configuration
  pretrain.py   pre-training loop and checkpoints
  sft.py        SFT set construction and training loop
  grokking.py   faithful re-implementation of Nanda et al. (2023), plus a label-noise variant
  evaluate.py   offline evaluation of checkpoints → eval.parquet
  times.py      t_val (UP₂), t_mem and r
  names.py      run folder names, defined once (training, runner, grid and analysis all call it)
  pipeline.py   shared runner pieces: GPU wait, train + evaluate, run summaries, pruning
  pilot.py      pilot P0–P6 with the preregistered decision rules
  grid.py       main grid queue
  analysis.py   preregistered tests, sensitivity analyses and figures
tests/        unit and end-to-end tests (including a simulated 69-run grid with known answers)
docs/img/     README figures
```

`data/` and `runs/` are generated and not versioned.

## References

- Allen-Zhu, Z. & Li, Y. (2023). *Physics of Language Models: Part 3.1, Knowledge Storage and Extraction.* arXiv:2309.14316
- Biderman, S. et al. (2023). *Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling.* arXiv:2304.01373
- Carlini, N. et al. (2023). *Quantifying Memorization Across Neural Language Models.* arXiv:2202.07646
- Efron, B. & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap.* doi:10.1007/978-1-4899-4541-9
- Eldan, R. & Li, Y. (2023). *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?* arXiv:2305.07759
- Feldman, V. (2020). *Does Learning Require Memorization? A Short Tale about a Long Tail.* arXiv:1906.05271
- Feldman, V. & Zhang, C. (2020). *What Neural Networks Memorize and Why: Discovering the Long Tail via Influence Estimation.* arXiv:2008.03703
- Gekhman, Z. et al. (2024). *Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?* arXiv:2405.05904
- Hägele, A. et al. (2024). *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations.* arXiv:2405.18392
- Lakens, D. (2017). *Equivalence Tests: A Practical Primer for t Tests, Correlations, and Meta-Analyses.* doi:10.1177/1948550617697177
- Lee, K. et al. (2022). *Deduplicating Training Data Makes Language Models Better.* arXiv:2107.06499
- Nakkiran, P. et al. (2019). *Deep Double Descent: Where Bigger Models and More Data Hurt.* arXiv:1912.02292
- Nanda, N. et al. (2023). *Progress Measures for Grokking via Mechanistic Interpretability.* arXiv:2301.05217
- Nosek, B. A. et al. (2018). *The Preregistration Revolution.* doi:10.1073/pnas.1708274114
- Power, A. et al. (2022). *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets.* arXiv:2201.02177
- Prechelt, L. (1998). *Early Stopping — But When?* doi:10.1007/3-540-49430-8_3
- Schuirmann, D. J. (1987). *A Comparison of the Two One-Sided Tests Procedure and the Power Approach for Assessing the Equivalence of Average Bioavailability.* doi:10.1007/bf01068419
- Tirumala, K. et al. (2022). *Memorization Without Overfitting: Analyzing the Training Dynamics of Large Language Models.* arXiv:2205.10770
- Zhang, C. et al. (2017). *Understanding Deep Learning Requires Rethinking Generalization.* arXiv:1611.03530
- Zucchet, N. et al. (2025). *How Do Language Models Learn Facts? Dynamics, Curricula and Hallucinations.* arXiv:2503.21676
