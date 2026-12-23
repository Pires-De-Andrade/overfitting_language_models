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

> **Status (30 Nov 2026).** The pilot and the full main grid have run (29 pre-trainings, 47 grokking runs and
> 18 SFT runs on 4× NVIDIA L40S, ~5 h of wall-clock time). All results are in [`results/`](results/), and the
> pilot decisions, with their timestamps, are in [`results/pilot/`](results/pilot/). There were two documented
> deviations from the plan (see [Deviations](#deviations-from-the-plan)). The figures in the *design* sections
> are schematics; the figures in [Results](#results) are real.

Course project for Supervised Machine Learning (INF/UFG).

> **v2 in progress (Dec 2026).** The robustness plan for a main-track paper ([docs/plano_main_track.md](docs/plano_main_track.md))
> is implemented and running on the DGX cluster. See [v2: towards a main-track paper](#v2-towards-a-main-track-paper).
> The confirmatory experiments wait for the public preregistration ([docs/preregistro_v2.md](docs/preregistro_v2.md)).

## Results at a glance

**Short answer: there is no single moment.** Whether patternless data is memorized before or after
overfitting starts depends on how often that data is seen.

```mermaid
flowchart LR
  Q["Does overfitting start<br/>when patternless data<br/>is memorized?"]
  Q --> PT["Pre-training<br/>random-token canaries"]
  Q --> SF["SFT<br/>facts about unknown people"]
  Q --> GK["Grokking<br/>negative control"]
  PT --> D1["seen 1× per epoch<br/>r = +0.43<br/>memorized AFTER t_val"]
  PT --> D16["seen 4× / 16× per epoch<br/>r = −0.29 / −0.65<br/>memorized BEFORE t_val"]
  SF --> S0["r = +0.05<br/>the two moments ≈ coincide<br/>equivalent at ε = log 2"]
  GK --> G0["r = −1.3 to −2.1<br/>memorizes long before<br/>generalizing: control works"]
```

Where each moment falls in pre-training, relative to the best validation point (geometric mean over seeds):

```mermaid
flowchart LR
  a["16× per epoch canaries<br/>memorized at<br/>≈ 0.22 · t_val"] --> b["4× per epoch canaries<br/>memorized at<br/>≈ 0.52 · t_val"]
  b --> c(["t_val<br/>best validation<br/>overfitting starts"])
  c --> d["1× per epoch canaries<br/>memorized at<br/>≈ 2.7 · t_val"]
```

| Phase | Main result | Reading |
|---|---|---|
| **Pre-training** (primary canary, 1×/epoch) | r = **+0.43**, 90% CI [0.28; 0.58], 9/9 runs with t_mem > t_val | Canaries are memorized ~2.7× *after* validation starts to degrade. H0 and the rival (Tirumala et al. 2022) are rejected at this dose |
| Pre-training (sensitivity: 4× and 16×/epoch) | r = **−0.29** and **−0.65** | The sign flips: repeated random data is memorized *before* overfitting (dose–response) |
| **SFT** (unknown facts) | r = **+0.05**, CI [−0.18; 0.28] | Close to 0 in every variant. Inconclusive at the preregistered ε = log 1.5, equivalent at ε = log 2 |
| **Grokking** (control) | r = −2.13 / −1.90 / −1.34 for WD 0.1 / 0.3 / 1 | Memorization long before generalization, and \|r\| shrinks with more weight decay, as expected. The diagnostic detects r ≪ 0 when it should |

**Extra tests (exploratory, 30 Nov; details in [Extra tests](#extra-tests-exploratory)):**
- **The crossover sits at ~2 copies per epoch.** At that dose the two moments coincide (r = −0.02, equivalent).
- **The dose–response holds with 4× more data (20M), with regularization, and with a ~4× larger model (~85M).** Rare noise is memorized after t_val, repeated noise before.
- **SFT with 27 runs:** r = +0.04, **equivalent** at the preregistered ε, and the H2b slope becomes significant.

![t_val versus t_mem for every run](results/figs/1_tval_tmem.png)

![Forest plot: mean r per phase with 90% CI against the ±ε band](results/figs/2_floresta.png)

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
  subgraph W["Data world · configs/world.yaml"]
    TS["TinyStoriesV2<br/>deduplicated,<br/>split by story<br/>subsets 1M ⊂ 5M ⊂ 20M"]
    PE["3,000 synthetic people<br/>6 attributes each<br/>K known · U unknown"]
    CA["400 canaries<br/>32 random tokens each"]
    TK["SentencePiece BPE<br/>4,096 tokens"]
  end
  W --> EP["Epoch assembly<br/>data.py"]
  EP --> PT["Pre-training<br/>pretrain.py"]
  PT --> C1[("checkpoints")]
  C1 --> SFT["SFT on questions<br/>sft.py"]
  SFT --> C2[("checkpoints")]
  C1 --> EV["Offline evaluation<br/>evaluate.py"]
  C2 --> EV
  GR["Grokking<br/>grokking.py<br/>measured in-loop"] --> PQ
  EV --> PQ[("eval.parquet<br/>one per run")]
  PQ --> TI["t_val, t_mem, r<br/>times.py"]
  TI --> AN["Tests, sensitivity,<br/>figures<br/>analysis.py"]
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
  subgraph PILOT["Pilot · seeds 0, 1"]
    P0["P0 smoke test,<br/>end to end"] --> P1["P1 learning rate<br/>{2, 4, 8}×10⁻⁴"]
    P1 --> P2["P2 biographies per epoch<br/>E ∈ {1, 2, 4}<br/>extended to {8, 16} after Gate 1"]
    P2 --> P3["P3 controls<br/>no canaries · seed 1<br/>20M subset"]
    P3 --> P4["P4 primary canary level"]
    P4 --> P5["P5 SFT with<br/>0% and 50% unknown"]
    P5 --> P6["P6 grokking budget<br/>seeds 100–102"]
  end
  P6 --> G{"Gate 1:<br/>criteria met?"}
  G -- "no" --> FB["apply the<br/>preregistered<br/>fallback, rerun"]
  FB --> PILOT
  G -- "yes" --> FR["freeze the<br/>preregistration<br/>(commit before<br/>the grid)"]
  subgraph GRID["Main grid · seeds 2–10"]
    H1["H1 · 12 pre-trainings<br/>{5M, 20M} × {no reg, reg}<br/>× 3 seeds"] --> H2["H2 · 6 more pre-trainings<br/>+ 12 SFT runs"]
    H2 --> H3["H3 · 24 grokking runs<br/>clean + 10% label noise"]
    H3 --> E1["E1 · 3 SFT runs from t_val"]
    E1 --> H3b["H3 · 12 grokking runs<br/>50% training split"]
    H3b --> H2c["H2c · only access<br/>to the K_final split"]
  end
  FR --> GRID
  GRID --> AN["memgen.analysis<br/>tests, sensitivity,<br/>figures → results/"]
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

## Results

All numbers come from [`results/testes.md`](results/testes.md), [`results/sensibilidade.md`](results/sensibilidade.md)
and [`results/runs.csv`](results/runs.csv) (one row per run, with t_val, t_mem, r and the censoring flag).

### What ran, and when

```mermaid
gantt
  title Execution on 4x NVIDIA L40S (Slurm), 29-30 Nov 2026
  dateFormat YYYY-MM-DD HH:mm
  axisFormat %H:%M
  section Setup
  Data world + 44 tests         :done, s1, 2026-11-29 17:44, 6m
  section Pilot
  Attempt 1 (Gate 1 fails on E) :crit, p1, 2026-11-29 18:00, 53m
  Attempt 2 (E in 8, 16)        :done, p2, 2026-11-29 19:55, 92m
  section Main grid
  69 runs + K_final + analysis  :done, g1, 2026-11-30 01:02, 210m
```

Independent runs were spread over 4 GPUs by `slurm/fast.py` (see [Running on a Slurm cluster](#running-on-a-slurm-cluster)).
It calls the same `memgen` functions as the serial runners, and the pilot decisions are still made by
`memgen.pilot.main()`. Measured speed: ~420k tokens/s per L40S, ~15–20 min per 5M pre-training (with
evaluation) and ~1 h per 20M pre-training.

### Pilot and Gate 1

```mermaid
flowchart TD
  A1["Attempt 1<br/>E ∈ {1, 2, 4}"] --> R1{"Facts extractable<br/>≥ 80%?"}
  R1 -- "no: 13.9% · 56.5% · 76.3%" --> FB["Preregistered fallback:<br/>raise E"]
  FB --> A2["Attempt 2<br/>E ∈ {1, 2, 4, 8, 16}"]
  A2 --> R2{"≥ 80%?"}
  R2 -- "yes: E = 8 gives 87.6%<br/>smallest E that passes" --> OK["Gate 1 passed<br/>LR 8e-4 · E 8 · dup1<br/>SFT LR 3e-5 · grokking 50k"]
  OK --> NZ{"Grokking with 10% noise<br/>reaches val ≥ 99%?"}
  NZ -- "no: val ≈ 62%<br/>not a Gate 1 criterion" --> CEN["Treated as censored<br/>see Definitions"]
  CEN --> GRID["Main grid"]
```

| Choice | Value | Evidence |
|---|---|---|
| Learning rate | 8×10⁻⁴ | min PPL 6.470 / 6.225 / **5.996** for 2 / 4 / 8×10⁻⁴; the largest LR within 2% of the best. It is the edge of the range, so the optimum may be higher |
| Biographies per epoch E | 8 | cloze EM on held-out templates: E=1 13.9%, E=2 56.5%, E=4 76.3%, **E=8 87.6%**, E=16 94.9% |
| Canaries are harmless | yes | \|no canaries − seed 0\| = 0.010 ≤ \|seed 1 − seed 0\| = 0.039 (PPL) |
| Validation degrades | yes | UP₂ finds t_val at epoch 8.75 on both 5M and 20M |
| Primary canary level | dup1 | max fitted: dup1 80%, dup4 98%, dup16 100% (dose–response) |
| Warmup does not distort time | yes | warmup ends at epoch 2.63, before t_val (8.75) and t_mem (14.0) |
| SFT learning rate | 3×10⁻⁵ | 100% EM on the unknown SFT questions |
| SFT peak on K_val | yes | max 51.4% at epoch 4.25, 38.6% at the end (50% unknown) |
| Grokking budget | 50k epochs | WD 0.3 groks at epochs 30.7k, 39.1k and 14.5k |
| Grokking with 10% noise | no grokking | val stays at ~62%; the noisy pairs are fitted by epoch 107 |

The pilot decision files are [`results/pilot/decisoes_tentativa1.md`](results/pilot/decisoes_tentativa1.md)
(attempt 1) and [`results/pilot/decisoes_final.md`](results/pilot/decisoes_final.md) (final, with timestamps).

### Preregistered tests

| Test | n | Estimate | 90% CI | p (one-sided) | Decision |
|---|---|---|---|---|---|
| H0 pre-training | 9 | 0.429 | [0.278; 0.581] | | **different** |
| H0 SFT | 9 | 0.048 | [−0.183; 0.279] | | inconclusive |
| H0 pre-training − SFT | 18 | 0.381 | [0.119; 0.643] | | inconclusive |
| H1 direction (t_mem > t_val) | 9 | 9/9 | | 0.002 | **supports H1** |
| H1 order (t_K < t_mem) | 9 | 9/9 | | 0.002 | biographies before canaries |
| H1 regularization (t_mem with > without) | 3 | 3/3 | | 0.125 | inconclusive (n = 3 cannot reach p ≤ 0.05); ΔPPL_min (with − without) = −0.62 |
| H2a (K fitted before U) | 9 | 9/9 | | 0.002 | **U fitted after K** |
| H2b (drop in K_val × share of U) | 9 | slope 0.102 | [−0.020; 0.223] | | inconclusive, in the predicted direction |
| H2c (K_final at t_val > at the end) | 9 | 9/9 | | 0.002 | **stopping at t_val preserves knowledge** |
| H3 r_grok, WD 0.1 | 4 | −2.130 | [−2.579; −1.681] | | **r ≪ −ε** (2 runs without grokking) |
| H3 r_grok, WD 0.3 | 6 | −1.898 | [−2.321; −1.475] | | **r ≪ −ε** |
| H3 r_grok, WD 1 | 6 | −1.342 | [−1.758; −0.925] | | **r ≪ −ε** |
| H3 WD = 0 does not grok | 6 | 6/6 | | | descriptive |
| E1 (SFT from t_val − from last) | 3 | Δt_mem −2.25, −2.25, −2.00; Δdrop in K_val +0.04, +0.11, +0.08 | | | descriptive: the opposite of the prediction |

How H0 is read: the whole 90% CI inside ±ε means *equivalent*, the whole CI outside means *different*,
and anything else is *inconclusive*.

### Sensitivity of H0

| Variant | Pre-training r [90% CI] | SFT r [90% CI] | Pre − SFT |
|---|---|---|---|
| Main (t_mem at 50%, UP₂, dup1, ε = log 1.5) | 0.429 [0.278; 0.581] **different** | 0.048 [−0.183; 0.279] inconclusive | 0.381, inconclusive |
| t_mem threshold 30% | 0.261 [0.195; 0.328] **different** | −0.003 [−0.233; 0.227] inconclusive | 0.264, inconclusive |
| t_mem threshold 70% | 0.478 [0.373; 0.583] **different** (n = 6) | 0.096 [−0.137; 0.328] inconclusive | 0.382, inconclusive |
| t_val = global minimum | 0.420 [0.265; 0.576] **different** | 0.048 inconclusive | 0.372, inconclusive |
| Canary dup4 | **−0.285** [−0.335; −0.236] **different** | — | −0.333, inconclusive |
| Canary dup16 | **−0.651** [−0.742; −0.559] **different** | — | −0.699, **different** |
| Censored runs at t = T | 0.423 [0.313; 0.532] **different** (n = 12) | 0.048 inconclusive | 0.375, inconclusive |
| ε = log 1.25 | **different** | inconclusive | **different** |
| ε = log 2 | inconclusive | **equivalent** | inconclusive |
| Bootstrap CI | 0.429 [0.312; 0.556] **different** | 0.048 [−0.199; 0.178] inconclusive | inconclusive |
| Grokking, t_mem = train acc ≥ 99% | H3 r_grok (all WD > 0) = −1.610 [−1.860; −1.360], **r ≪ −ε** | | |

```mermaid
xychart-beta
  title "Pre-training: r = log10(t_mem / t_val) by canary dose"
  x-axis "canary copies per epoch" ["1x", "4x", "16x"]
  y-axis "mean r" -0.8 --> 0.6
  line [0.429, -0.285, -0.651]
  line [0.176, 0.176, 0.176]
  line [-0.176, -0.176, -0.176]
```

*The two flat lines are ±ε = ±log₁₀ 1.5. Between them, t_mem and t_val count as equivalent.*

The pre-training result for the primary canary holds under every variant except ε = log 2. In the main
analysis, 3 of the 12 H1 runs are censored, because one of the two events did not happen within 60 epochs.
Setting them to t = T gives the same answer (0.423).

### Curves

![Pre-training: validation PPL and fitted canaries, seed 2 of each condition](results/figs/3_curvas_pretreino.png)

*Pre-training, seed 2 of each condition. Blue: validation PPL. Red: share of dup1 canaries fitted. The dashed lines mark t_val and t_mem.*

![SFT: EM on K_val (generalization) and on U_train (memorization) by share of unknown people](results/figs/4_curvas_sft.png)

*SFT, by share of unknown people. Left: held-out known people (generalization). Right: unknown facts in the SFT set (memorization).*

![Grokking: train and validation accuracy for each weight decay](results/figs/5_grokking.png)

*Grokking, seed 2, 30% training split. Train accuracy (blue) reaches 100% long before validation (red).*

### Discussion

- **Patterns before noise.** In both phases, data with a pattern is learned before patternless data:
  biographies before canaries (9/9) and known facts before unknown ones (9/9). This is the ordering reported
  by Arpit et al. (2017) for random labels, and it agrees with Zhang et al. (2017): the network can fit
  random labels, but does so later and more slowly than real structure.
- **But "memorizing the noise" is not a fixed overfitting marker.** In pre-training, *when* random sequences
  are memorized depends on their dose. Canaries seen once per epoch are memorized only after validation has
  started to degrade. Canaries seen 4 or 16 times per epoch are memorized well before that, which matches
  the memorization-without-overfitting picture of Tirumala et al. (2022) and the duplication dose–response
  of Carlini et al. (2023). The crossover (r = 0) lies between 1 and 4 copies per epoch.
- **In SFT, the two moments nearly coincide**, and the Gekhman et al. (2024) pattern reproduces: unknown facts
  are fitted after known ones, and early stopping at t_val preserves knowledge on the untouched K_final split.
- **Regularization** delayed the memorization of canaries in every pair (3/3), but it also improved the best
  perplexity by 0.62. H1 predicted it would not change the best perplexity much.
- **E1 went the other way.** SFT from the t_val checkpoint fitted unknown facts *faster* and lost *more*
  knowledge than SFT from the last checkpoint. One possible reading is that knowledge is less consolidated
  at t_val (exploratory, n = 3).
- **The grokking control behaves as known**: r ≪ 0, |r| shrinks as weight decay grows, there is no grokking
  without weight decay, and there is no grokking with 10% label noise within 50k epochs.

**Limitations.** The models are small (~25M non-embedding parameters), and the data are a controlled
synthetic world: TinyStories, invented people and random tokens. There are 3 seeds per condition. The
dose–response finding comes from a sensitivity analysis, not from the primary preregistered test. In the
borderline cases, the choice of ε changes the decision.

### Extra tests (exploratory)

Run after the main analysis (30 Nov 2026, ~1 h 20 min on 4 L40S) to check whether the results depend on the
controlled setting. None of them is preregistered, and they do not change any main run. Scripts:
`slurm/extra.py` (runs) and `slurm/extra_analysis.py` (analysis). Outputs: [`results/extra/extra.md`](results/extra/extra.md),
[`results/extra/extra_runs.csv`](results/extra/extra_runs.csv) and the figure below.

```mermaid
flowchart LR
  Q["Is it the controlled setting?"] --> A["A · 4× more data<br/>5M vs 20M,<br/>with and without reg."]
  Q --> B["B · 27 SFT runs<br/>instead of 9"]
  Q --> C["C · ~4× larger model<br/>12 layers, d_model 768"]
  Q --> D["D · canaries at<br/>2 copies per epoch"]
  A --> RA["dose–response holds<br/>in all 4 conditions"]
  B --> RB["SFT: r ≈ 0,<br/>equivalent"]
  C --> RC["dose–response holds;<br/>1× moves closer to 0"]
  D --> RD["crossover at<br/>~2 copies per epoch"]
```

![Dose–response: r by canary copies per epoch, base model, 2× dose and larger model](results/extra/dose_resposta.png)

*Mean r (90% CI) by canary dose. Blue: base model in the main grid (5M, no regularization, seeds 2–4).
Orange: the same runs with the dup1 canaries seen twice per epoch (D). Green: the ~4× larger model (C).
Grey band: ±ε.*

**A. Data size and regularization** (pre-training, seeds 2–4; mean r [90% CI]):

| Data | Regularization | 1× per epoch | 4× per epoch | 16× per epoch |
|---|---|---|---|---|
| 5M | off | +0.27 [0.21; 0.33] | −0.21 [−0.22; −0.20] | −0.46 [−0.49; −0.43] |
| 5M | on | +0.27 [0.22; 0.32] | −0.28 [−0.29; −0.27] | −0.60 [−0.65; −0.56] |
| 20M | off | **+0.75** [0.61; 0.89] | −0.22 [−0.23; −0.22] | −0.63 [−0.67; −0.59] |
| 20M | on | censored (3/3 never reach 50% in 60 epochs) | −0.43 [−0.55; −0.31] | −0.91 [−1.08; −0.75] |

The sign pattern is the same in all four conditions: rare noise is memorized after t_val, repeated noise
before. More data pushes the memorization of once-per-epoch canaries even later (r goes from 0.27 to 0.75),
and with regularization on 20M it never happens within the budget. These 20M runs are what raise the
pooled main estimate (+0.43): at 5M alone, r ≈ +0.27.

**C. A ~4× larger model** (12 layers, d_model 768, ~85M non-embedding parameters, LR 4×10⁻⁴; 5M, no
regularization, same seeds and data as the base model):

| Canary | Base (~25M) | Larger (~85M) |
|---|---|---|
| 1× per epoch | +0.27 [0.21; 0.33] different | **+0.13** [0.09; 0.16] **equivalent** |
| 4× per epoch | −0.21 [−0.22; −0.20] different | −0.25 [−0.27; −0.23] different |
| 16× per epoch | −0.46 [−0.49; −0.43] different | −0.50 [−0.50; −0.50] different |
| SFT, 50% unknown | — | +0.11 [0.08; 0.15] equivalent |

The larger model trained normally: no divergence, minimum PPL 5.97–5.99, 94% of facts extractable, and t_val
at epoch 8.75, the same as the base model. It memorizes the rare canaries earlier relative to t_val, so the
crossover moves toward fewer copies. This agrees with larger models memorizing faster (Tirumala et al. 2022).
Caveat: the larger model also used half the learning rate, so here model size and learning rate are confounded.

**D. Where is the crossover?** With the dup1 canaries seen twice per epoch (same seeds, everything else equal),
r = **−0.02** [−0.033; −0.008], which is **equivalent** to 0. Interpolating in log₂ of the dose, r crosses
zero at **~1.9 copies per epoch**. At this dose, memorizing the noise and the onset of overfitting coincide,
which is exactly H0.

**B. SFT with more runs.** Each share of unknown people (25/50/75%) was also trained from the other 6 origins,
giving 27 SFT runs instead of 9:

| Set | n | Mean r | 90% CI | Decision |
|---|---|---|---|---|
| Main grid (as in the preregistered test) | 9 | 0.048 | [−0.183; 0.279] | inconclusive |
| Grid + extra runs | 27 | 0.038 | [−0.081; 0.156] | **equivalent** |
| Mean per origin (conservative, no repeated origin) | 9 | 0.038 | [−0.075; 0.150] | **equivalent** |
| Grid + extra runs, ε = log 1.25 | 27 | 0.038 | [−0.081; 0.156] | inconclusive |
| Grid + extra runs, ε = log 2 | 27 | 0.038 | [−0.081; 0.156] | equivalent |

With 27 runs, H2a holds in 27/27 (p < 10⁻⁴), and **H2b becomes significant**: the drop in K_val grows with
the share of unknown people (slope 0.085, 90% CI [0.029; 0.141]). The 27 runs are not independent, since each
origin appears in three shares. The per-origin version (n = 9) gives the same answer.

**What changes in the conclusion.** In pre-training, whether patternless data is memorized before or after
overfitting starts is set by how often it is repeated. The crossover is at ~2 copies per epoch, and it moves
with data size (more data → later) and model size (larger → earlier). The direction of the effect is the same
in every condition we tried. In SFT, the two moments coincide (equivalent at the preregistered ε), and
unknown facts hurt held-out knowledge more the larger their share (Gekhman et al. 2024). All of this is
exploratory: 3 seeds per condition, chosen after seeing the main results.

### Deviations from the plan

1. **E outside the preregistered grid.** Gate 1 failed on "facts are extractable" with E ∈ {1, 2, 4}. Following
   the preregistered fallback ("raise E"), the pilot was extended to E ∈ {8, 16} (`ES_P2` in `pilot.py`), and the
   unchanged rule chose the smallest E that passed (E = 8).
2. **Grokking with label noise treated as censored.** No noisy run reached validation ≥ 99%. This is not a Gate 1
   criterion, so `grid.load_choices` now lets it through (as it already did for "SFT: peak on K_val"), and the
   noisy runs are handled with the README's censoring rule.
3. **Preregistration freeze after the grid.** The grid was chained right after the pilot to save time. The
   decisions were all made automatically, and their timestamps are in `results/pilot/decisoes_final.md`.

---

## Reproducing

```bash
uv sync                                   # Python 3.12, PyTorch, Transformers
uv run python -m memgen.world configs/world.yaml   # builds data/world/ (downloads TinyStoriesV2, ~2.2 GB)
uv run pytest -q                          # 44 tests
uv run python -m memgen.pilot             # pilot + automatic decisions → runs/pilot/decisoes.md
uv run python -m memgen.grid --dry-run    # what the grid will run
uv run python -m memgen.grid              # main grid (resumable)
uv run python -m memgen.analysis          # results/ (tables and figures)
```

Single runs can be launched directly, for example
`python -m memgen.pretrain --subset 5000000 --reg sem --seed 2 --lr 4e-4 --E 1 --compile`, then
`python -m memgen.evaluate runs/pretrain/<run_id>`.

### Running on a Slurm cluster

The results above were produced with the scripts in [`slurm/`](slurm/), on one node with 8× L40S
(4 of them used).

```mermaid
flowchart LR
  E["env.sh<br/>caches and uv on /raid"] --> W["00_world.sh<br/>data world, CPU"]
  W --> T["01_tests.sh<br/>pytest on 1 GPU"]
  T --> F["fast.sh → fast.py all<br/>pilot + grid + analysis<br/>on 4 GPUs"]
  F -. "if the pilot stops at a gate" .-> FG["fast_grid.sh → fast.py grid<br/>grid + analysis only"]
```

```bash
source slurm/env.sh && uv sync
J0=$(sbatch --parsable slurm/00_world.sh)
J1=$(sbatch --parsable --dependency=afterok:$J0 slurm/01_tests.sh)
sbatch --dependency=afterok:$J1 slurm/fast.sh       # pilot → grid → analysis
tail -F runs/fast.log                                # one line per task, with its GPU and minutes
```

`fast.py` gives each subprocess its own GPU (`CUDA_VISIBLE_DEVICES`) and runs only independent work in
parallel: P1, P6 and P0 together, then P2, P3 and P5 as soon as their decisions are known, and in the grid the
20M pre-trainings first, then grokking, then 5M, then the SFT runs. Everything stays resumable. If a job is
killed, submitting it again skips every run that has a `DONE` file.

## v2: towards a main-track paper

The v1 results above are exploratory on the key point (the dose-response) and correlational in pre-training.
v2 asks whether memorizing patternless data **causes** the onset of overfitting, following
[docs/plano_main_track.md](docs/plano_main_track.md). Everything confirmatory is preregistered in
[docs/preregistro_v2.md](docs/preregistro_v2.md) and only runs once that document is registered on OSF.

| Exp. | Question | Design | Runs |
|---|---|---|---|
| **A** | Does the amount of noise move t_val? | noise as a fraction ρ of training tokens: 3 noise types (random tokens, token-shuffled stories, biographies with random attributes), ρ up to 30%, d ∈ {1, 4, 16} copies per epoch, 25M model, seeds 2 to 6 | 140 |
| **B** | Counterfactual: does removing the noise change the degradation? | branch from the exact training state at epochs 2, 4, 8 and continue without noise; compare with the run that keeps it | 60 |
| **C** | How does the time of memorization scale? | sizes 6M to 300M (LR tuned per size) × data 5M to 80M tokens, 4 dose levels per run | 60 + 30 pilot |
| **D** | Can a dose law predict the crossover out of sample? | fit t_mem ∝ d^(−α) N^β P^(−γ) on C, register the predicted d* on OSF, then run 25M/40M and 150M/20M | 10 |
| **E** | Positive control | CIFAR-10 with 20%/40% label noise, ResNet-18: r ≈ 0 expected | 15 |
| **F** | Real models (exploratory) | Pythia 160M to 1.4B: memorization time vs. Pile duplicate count (case-cohort sample, 24 checkpoints); Gekhman-style SFT with Qwen2.5-0.5B on EntityQuestions | n/a |

**Method changes.** Per-example memorization (every noise probe and ghost at every evaluation, `per_example.npz`),
survival analysis (stable memorization time per example, Cox and AFT models with censoring) instead of a single
50% threshold, mixed models with a seed random intercept, Holm correction within each confirmatory family,
validation loss per domain (stories, held-out-template biographies, unseen people), and evaluation inside the
training loop with the same weights a checkpoint would have (no checkpoint files, which the cluster quota cannot hold).

**Code.** `world.py` builds the 40M/80M subsets and three noise reservoirs (the tokenizer corpus stays at 20M, so
the v1 tokenizer is unchanged); `data.py` (`noise_plan`) turns ρ and doses into nested noise sets; `pretrain.py`
adds model sizes (`model.SIZES`), noise, noise removal, branching from a saved state, inline evaluation,
micro-batches and mid-epoch resume on `SIGUSR1`; `evaluate.py` (`PretrainEvaluator`) writes per-example metrics;
`plan_v2.py` defines every task; `analysis_v2.py` runs the preregistered analysis; `positive_control.py` is Exp. E; `pythia_memo.py` and `real_sft.py` are Exp. F.

### Running on the DGX cluster

The cluster allows two running jobs per user, `/raid` is local to each node, and jobs can be preempted. So each
job is a persistent queue worker that never ends on its own and pulls tasks from a file queue shared over NFS:

```mermaid
flowchart LR
  P["memgen.plan_v2<br/>writes task JSONs"] --> Q[("shared/queue<br/>tasks · claims · done")]
  Q --> W1["mg-worker job<br/>dgx-H100-02"]
  Q --> W2["mg-worker job<br/>dgx-B200-1"]
  W1 --> R1[("/raid: venv, data,<br/>runs, saved states")]
  W2 --> R2[("/raid: venv, data,<br/>runs, saved states")]
  W1 --> S[("shared/results<br/>small files per run")]
  W2 --> S
  S --> A["memgen.analysis_v2<br/>results/v2"]
```

```bash
sbatch -p h100n2 --gres=gpu:2 slurm/dgx/worker.sh   # prepares /raid (uv sync, data world) and runs the worker
python -m memgen.plan_v2 init                      # S0 tests, pilots, A and B
python -m memgen.plan_v2 extra E                   # positive control
python -m memgen.plan_v2 status                    # tasks per stage: queued, locked, running, done, failed
echo "<OSF link>" > prereg/OSF_URL                 # unlocks A, B and C (see prereg/README.md)
python -m memgen.analysis_v2 report                # results/v2/resultados_v2.md and figures
```

A task is eligible when its dependencies are done, its gate is open and, for the B branches, it is on the node that
holds the source run's saved state. Several small runs share a GPU up to its free memory, measured with
`nvidia-smi` (memory used by other users' processes on the same GPU is subtracted). Each finished run copies its
small files (run.json, eval.parquet, per_example.npz, logs) to `shared/results`. `shared/control/` pauses,
restarts or preempts a worker without ending the Slurm job.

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
slurm/        cluster scripts: env.sh, 00_world.sh, 01_tests.sh, fast.py (multi-GPU runner), fast.sh, fast_grid.sh,
              extra.py, extra_analysis.py, extra.sh (extra tests)
results/      testes.md, sensibilidade.md, runs.csv, figs/ (5 figures), pilot/ (pilot decisions), extra/ (extra tests)
docs/img/     README schematics
```

`data/` and `runs/` are generated and not versioned.

## References

- Allen-Zhu, Z. & Li, Y. (2023). *Physics of Language Models: Part 3.1, Knowledge Storage and Extraction.* arXiv:2309.14316
- Arpit, D. et al. (2017). *A Closer Look at Memorization in Deep Networks.* arXiv:1706.05394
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
