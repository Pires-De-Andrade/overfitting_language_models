# Preregistration (v2): memorizing noise and the onset of overfitting in language models

*Version 1, 2026-12-23. Registered on OSF before the confirmatory experiments A, B, C and D. The code
that implements every rule is in the repository at the commit given on OSF; function names below refer
to that commit. This is an English translation of `docs/preregistro_v2.md`; if they differ, the
Portuguese file at the registered commit is authoritative.*

## 0. Background and what is already known

v1 (README, `results/`) showed, with 3 seeds and as an exploratory analysis, that random-token canaries
seen once per epoch are memorized **after** the best validation point (r = log10(t_mem / t_val) ≈ +0.43),
while those seen 4 or 16 times per epoch are memorized **before** it (r ≈ -0.29 and -0.65), with the
crossover near 2 copies per epoch. Canaries were about 0.06% of the tokens and t_val was 8.75 epochs in
every run. v2 asks whether noise **causes** overfitting: we vary the amount of noise (A), remove the
noise mid-training (B), measure how the timing of memorization depends on dose, data and model size (C),
test an out-of-sample prediction (D), and run a positive control (E).

**Question:** does memorizing patternless data mark the onset of overfitting in LMs?

## 1. Definitions (as in v1 unless stated)

- **Epoch**: one pass over the clean data (stories plus 8 new biographies per known person). Noise is
  added on top: with fraction ρ, noise tokens per epoch are ρ/(1-ρ) times the clean tokens.
- **t_val**: Prechelt's (1998) UP₂ on the TinyStories validation loss (strips of 1 epoch, refined with
  the 1/4-epoch evaluations), `memgen.times.t_val_up2`. Censored if it never fires.
- **t_mem of a dose level**: first evaluation with more than 50% of the level's probes memorized
  (`times.t_first_above`). A probe is memorized when greedy decoding reproduces the last 16 tokens given
  BOS and the first 16 (random tokens and shuffled stories), or the attribute value given the exact
  training text up to it (noise biographies). Probes: the first 1,000 documents of the level (500 people
  for biographies). Ghosts: 1,000 documents from the same distribution that are never trained on.
- **Per-example memorization time**: first evaluation from which the example is correct at every later
  evaluation; censored at the end of the budget (`analysis_v2.stable_times`).
- **Overfitting gap G**: validation loss at the end minus the minimum validation loss (nats per token).
- **r** = log10(t_mem / t_val); **ε** = log10 1.5; TOST on the 90% CI (equivalent: CI inside ±ε;
  different: CI entirely outside; otherwise inconclusive).
- **Evaluation**: every 1/4 epoch up to epoch 10, then every epoch, run inside training with the same
  weights a checkpoint would hold (`evaluate.PretrainEvaluator`).

## 2. Common setup

GPT-NeoX as in v1 (`model.SIZES`), AdamW (0.9, 0.95), 300 warmup steps then constant LR, batch of
128 × 512 tokens, bf16, no regularization, TinyStories 5M, E = 8. **Seeds 2 to 6** in every confirmatory
condition (seeds 0 and 1 are reserved for pilots). Noise is inserted as documents in the stream (no
dedicated window), with noise sets nested across values of ρ. The data world is the v1 world plus 40M
and 80M subsets and the noise pools (`configs/world.yaml`, manifest with hashes).

## 3. Experiments and hypotheses

### A. Noise fraction (causal)
- **Design.** 25M model, LR 8e-4, 60 epochs. Type 1 (random tokens): ρ ∈ {0.3, 1, 3, 10, 30}% ×
  d ∈ {1, 4, 16}. Types 2 (shuffled stories) and 3 (biographies with random attributes):
  ρ ∈ {1, 10, 30}% × d ∈ {1, 16}. Plus 5 runs without noise. 140 runs.
- **A1 (primary, one per type).** Mixed model log10 t_val ~ ρ + (1 | seed), using the runs of that type
  and the no-noise runs (`analysis_v2.mixed_slope`). Estimate: Δ30 = 0.3 × slope (change in log10 t_val
  at ρ = 30%). Decision by TOST with ε: *equivalent* = "t_val does not move" (reading ii, decoupling);
  *different* = "ρ moves t_val" (reading i, noise causes or brings forward overfitting); otherwise
  inconclusive. Two-sided test of slope ≠ 0 with Holm correction across the 3 types (α = 0.05).
- **A2.** Same model for log10 of the minimum PPL (descriptive, with CI).
- **A3.** For ρ ≥ 10%: mean r per (type, ρ, d), TOST with ε. Question: with much noise, does t_val
  track t_mem?
- **A4.** Per-example Cox model with log2 d and log10 ρ, robust errors clustered by run (descriptive).
  Prediction: more copies are memorized earlier (HR per doubling of dose > 1).
- **Predictions.** No direction is preregistered for A1: both readings are results. v1 suggests that
  t_val does not move at small ρ.

### B. Counterfactual removal
- **Design.** For random tokens with ρ ∈ {1, 10}% and d ∈ {1, 16}, the A runs save the full state
  (weights and optimizer) at epochs 2, 4 and 8. Each branch starts from that state with the same clean
  data stream and **no noise** from then on, up to epoch 60. The reference is the continuation with
  noise. 60 branches.
- **B1 (primary, one per condition, removal at epoch 4 ≈ 0.5 · v1 t_val).** Paired by seed:
  log10(G without noise / G with noise). TOST with ε: *equivalent* = "removing the noise does not
  change the degradation" (memorizing noise does not cause it); *different* = "it changes". Holm across
  the 4 conditions for the two-sided test (α = 0.05).
- **Secondary.** Removal at epochs 2 and 8; paired Δlog10 t_val and Δ minimum PPL; forgetting of the
  probes after removal.

### C. Model size and data ladder
- **LR pilot (seeds 0 and 1, 5M, 30 epochs, C noise).** Per size, 3 LRs in steps of 2×
  (`plan_v2.LR_GRID`). v1 rule on the mean of the 2 seeds: the largest LR whose mean minimum PPL is
  within 2% of the best (`plan_v2.rule_lr`). If the chosen LR is at the edge of the grid, this is
  reported.
- **Design.** Sizes 6M, 25M, 85M and 300M × data 5M, 20M and 80M × seeds 2 to 6, 30 epochs. Noise:
  random tokens, ρ = 1%, with 4 dose levels in the same run (d ∈ {1, 2, 4, 16}, same number of unique
  documents per level). 60 runs.
- **C1.** Dose law fitted by a censored log-normal AFT, one row per (run, level):
  log t_mem = c - α log d + β log N - γ log P + σ ε (`analysis_v2.fit_law`). We report α, β and γ with
  95% CIs. Directional predictions (from the exploratory v1): α > 0, β > 0, γ > 0.
- **C2.** Observed d* per condition (descriptive) and the map of d* over (N, P).
- **Robustness.** The same fit per example (Weibull AFT), thresholds of 30% and 70%, and time in steps.

### D. Out-of-sample prediction
- After all of C, the `D_fit` task fits the dose law and a log-normal model of t_val
  (log t_val = a + b log N + c log P), and predicts **d\*** (where the median of t_mem(d) equals the
  median of t_val) for two conditions outside the fit: **25M with 40M tokens** and **150M with 20M
  tokens** (150M LR from the pilot rule). 90% interval by bootstrap of runs within each C condition
  (500 replicates).
- The predictions are written to `prereg/D_previsoes.json` with a hash and are **uploaded to OSF before**
  the D runs (the queue only releases them once `prereg/OSF_URL_D` exists).
- **D1.** For each condition: observed d* = the same log-normal AFT with only log d on the 5 runs,
  set equal to the median t_val of those runs. *Confirmed* if the observed d* falls inside the 90%
  interval. Secondary criterion: |log2(d*_obs / d*_pred)| ≤ 1. If t_val is censored in most runs, the
  condition is declared not testable.

### E. Positive control
- CIFAR-10 with 0, 20 and 40% symmetric label noise, ResNet-18 without data augmentation, SGD with
  constant LR, 100 epochs, seeds 2 to 6. t_val = evaluation with the highest clean validation accuracy
  (the usual stopping point in classification, Arpit et al. 2017); t_mem = first evaluation with > 50%
  of the noisy examples predicted with their noisy label. Sensitivity: t_val by UP₂ on the validation
  loss (without augmentation, the loss can rise early from overconfidence, before the noise is
  memorized).
- **E1.** Mean r per noise level, TOST with ε. Prediction: *equivalent* (memorizing noise coincides
  with the onset of overfitting, Arpit et al. 2017). Together with grokking (r ≪ 0), this closes the
  diagnostic on both sides.

### F. Real models (exploratory)
Pythia (160M to 1.4B): memorization time of Pile sequences by number of duplicates, and the exponent α
compared with the one from C. Real SFT in the design of Gekhman et al. (2024) with an open 0.5B model.
No confirmatory test.

- **Pythia** (`memgen.pythia_memo`, current suite, fp32): case-cohort sample of 53,687 sequences in 8
  duplicate-count bins (count of the 32-token suffix in the Pile), with 1/π weights; 24 log-spaced
  checkpoints from step 128 to 143,000. t_mem = first checkpoint from which the sequence stays memorized
  (exact match of the suffix). α comes from log t = c - α log d + σε (log-normal AFT, interval
  censoring, sandwich standard errors), without and with predictability covariates (zlib ratio, unique
  tokens).
- **Real SFT** (`memgen.real_sft`, Qwen2.5-0.5B base, EntityQuestions with the 12 training relations and
  Gekhman's filters): 2,000 SFT examples with 0, 25, 50 and 75% Unknown (SliCK), 50 epochs, seeds 2 to 6.
  t_val = highest test EM; t_mem = first evaluation with more than 50% of the training Unknown examples
  fitted. The LR (1e-5 or 3e-5) comes from a pilot with seed 0: the smallest LR at which more than 50%
  of the Unknown examples are fitted within 50 epochs.

## 4. Censoring, exclusions and deviations

- Divergent run (non-finite loss): excluded and reported; not replaced.
- Event outside the budget: censored. In per-run summaries it is left out of the mean and shown as
  "> T"; in survival models and the AFT it enters as right censoring. Sensitivity: censored with t = T.
- A run interrupted by the cluster resumes from its saved state (same data, same batch); this is not a
  deviation.
- Any change to these rules after registration goes into a dated deviations section.

## 5. Sensitivity analyses (all reported)

t_mem thresholds of 30% and 70%; per-example t_mem (median) instead of the threshold; t_val as the
global minimum; ε ∈ {log10 1.25, log10 2}; time in optimizer steps instead of epochs; bootstrap CIs;
censored with t = T; first hit instead of stable memorization.

## 6. What runs before registration (pilots, seeds 0 and 1)

- P_A: the 3 noise types with (ρ, d) ∈ {(1%, 1), (1%, 16), (30%, 1)}, to check that the noise can be
  fitted within 60 epochs. It does not change any rule above.
- P_LR: the LR pilot for C (includes the 150M model for D).
- E and F are not confirmatory and may run before registration.

## 7. Multiple comparisons

Families with Holm (α = 0.05): A1 (3 types) and B1 (4 conditions). C1 has one direction per
coefficient; D1 and E1 are interval decisions and use no p-value.
