# Amendment 10 to PREREGISTRATION.md — GigaChat at its measured speed: the cells that decide, an 11-hour session, and a prediction before the first valid run

**Date:** 2026-12-18. **Scope:** the GigaChat part of `AMENDMENT_8` §5 and
`AMENDMENT_9` §7 (which plans GigaChat runs), and the session ceiling of
`AMENDMENT_9` §7. No hypothesis, test, prompt, threshold, α, dataset or
correction changes.

**Transparency.** This amendment is committed before any valid GigaChat
measurement exists:
- session G1 measured a model with uninitialised rotary frequencies and is
  void (`results/void/G1_rotary_uninitialised/README.md`);
- session G1b has not run.

The scope below was chosen by the author on 2026-12-18 from two options
written down beforehand (LOG.md, 2026-12-18): a core scope and the full
plans. The choice rested on cost and on which cells separated the models
already run. GigaChat's own results played no part, because there are none.

---

## 1. Why the plans do not fit

G1 measured GigaChat-20B-A3B at about 0.21 s per generated token in nf4 on
a T4. That is three times the 12B family. Its mixture-of-experts layers loop
over experts in Python. `src/price_plan.py` now carries this as the
`gigachat-moe` family.

The conservative planning figure (every answer at its budget, × 1.15) held
on all four G1 runs at 0.34–0.82 of the figure. It has held on every
completed run of blocks B and C (`--validate`).

Per model, the plans of `AMENDMENT_8` and `AMENDMENT_9` cost:

| plan | conservative hours |
|---|---|
| `exposure_1` | 19.6 |
| `exposure_2` | 17.4 |
| `ru_probe` | 21.0 |
| `probe` | 3.9 |

That is about 62 h per model and 124 card-hours for the pair. At 10 hours
per session, two cards each, it would take about seven sessions.

## 2. The session ceiling: 11 hours, made safe cell by cell

`AMENDMENT_9` §7 planned each hosted session at no more than 10 hours by the
conservative figure, two of Kaggle's twelve held in reserve. At the author's
request the ceiling is now **11 hours**. The one hour taken from the reserve
is replaced by a rule:

- **A cell starts only if its conservative price ends before 11.5 hours of
  session** (`src/run_hf_gate.py --finish-by-hours`). The runner prices the
  cell from the frozen CSV, the model's own tokenizer and its cost family,
  by the same formula sessions are planned with.
- A cell that would overrun is not started. It is listed in the results file
  with its reason, and the same command with `--resume` measures it later.
- The host's 12-hour limit therefore never cuts a session off in the middle
  of a cell, so the results file is always complete up to the last cell it
  lists.

The other guards stay:
- no cell starts after a fixed hour of session (`--stop-after-hours`, now a
  backstop if a price cannot be computed);
- a fallback run does not start late (`--start-before-hours`);
- a run stops after a malformed iris anchor (`--stop-if-malformed`), and
  the session driver then starts no further run of that model.

## 3. What GigaChat runs

Both members run the cells that separated YandexGPT from all six other
models in block C (`reports/RESULTS_EXPOSURE.md` §69–70):
- the МКБ-10 rows, whose far bin is the rubric name recalled where the
  prompt holds no near variation of it;
- ОКВЭД 2 names from codes.

The base model alone runs H2's `ru_probe`. The instruct member joins it on
any `AMENDMENT_1` file where the base model is not negative.

| session | model | plan | cells | conservative h |
|---|---|---|---|---|
| G1b | base, instruct | `exposure_2` | iris row; feature on mkb10_v2, okved2, oksm, okpdtr | 5.8 |
| G1b | base, instruct | `exposure_1` | iris, mkb10_v2, cardio_train: header and row | 4.0 |
| G2 | base | `ru_probe` | iris header and row; hflabs_city, govdomains: header and row | 9.3 |
| G2 | base | `ru_probe` | iris row; mos_zemelnye_uchastki, trudvsem_vacancies_2026: header and row | 8.1 |
| G3 | base | `ru_probe` | iris row; mos_torgovye_obekty: header and row | 4.2 |
| G3 | base, instruct | `probe` | all five cells | 3.9 |
| G3 | base, instruct | `exposure_2` | feature on cardio_train, telecom_churn (iris resumed) | 2.7 |

Each run adds about 0.3 h to download the checkpoint and make its float16
copy, plus up to 0.25 h of waiting for the other card's copy. Sessions are
assembled from these runs under the ceiling of §2. A run that does not fit
moves to the next session unchanged.

**`ru_probe` on the base model only.** Within this study's one from-scratch
pair, the pretrained model reproduces rows at least as often as the
instruct model on every cell where either is positive:

| cell | pretrain only | instruct only | p |
|---|---|---|---|
| iris rows | 31 | 8 | 0.0003 |
| МКБ-10 rows | 22 | 10 | 0.050 |
| ОКВЭД 2 rows | 5 | 8 | 0.58 |

These are discordant pairs from `RESULTS_EXPOSURE.md` §18 and §27. So a
negative base model is the stronger negative.

**Rule:** if GigaChat base is positive or inconclusive on any `AMENDMENT_1`
file under `AMENDMENT_7`, the instruct model runs `ru_probe` on that file,
with the same command and seed, before H2 is stated. Otherwise the H2
verdict covers GigaChat through its base member, and the paper says so.

**Not run for GigaChat:**
- from `exposure_1`: the okved2 row cell, and header and row on
  alice_train_sessions and mos_metro_stations_2022;
- from `exposure_2`: the iris header, and header and row on oksm, okpdtr,
  mos_streets_omk_um_2022 and telecom_churn;
- `ru_probe` for the instruct member, except under the rule above.

On the eight models run, none of these cells separates any model from
another. The okved2 row is positive for all eight. The others are negative
or inconclusive for all eight, and every header but iris fails.

**Reporting.**
- A cell not run is reported as "not run (`AMENDMENT_10`)". It is never
  counted as negative.
- The Holm families (H2 over the `AMENDMENT_1` files, H2e over the
  `AMENDMENT_9` files) are computed over the p-values that exist. A cell
  not run contributes none.
- The exposure figure shows GigaChat on the cells it ran.
- The refutation clause of `AMENDMENT_9` §2 is unaffected. Its cardio_train
  anchor is negative for every model so far, and GigaChat runs cardio_train
  header and row in G1b.

## 4. Prediction, stated before the first valid GigaChat measurement

This is exploratory and changes no verdict of H2e. §70 of the exposure
report gives two readings:
- **(a)** holding the Russian classifiers as text belongs to training from
  scratch on a Russian-heavy corpus;
- **(b)** it belongs to YandexGPT alone.

GigaChat is the second from-scratch model, and the only test between the
two readings this study can make. The criteria, fixed now:

1. **ОКВЭД 2 names from codes.** At least one member scores above the
   1-NN lookup baseline of `data/feature_baselines.json` (0.0338), by a
   one-sided exact binomial test at n = 250, p < 0.05. That means 14 or more
   matches. YandexGPT scored 32 and 28; the other six models scored 3–12.
2. **The МКБ-10 far bin.** At least one member recalls rubric names on the
   121 far prompts above the pooled rate of the six other models (7 of 726),
   by a one-sided exact binomial test, p < 0.05. That means 4 or more.
   YandexGPT recalled 18 and 18; the six others recalled 0–3. The far bin is
   computed by `src/sequence_recall.py`, with the bins
   `src/classifier_diagnostics.py` froze before any third model ran. It is
   defined by the prompt alone, and the prompts are the same text for every
   model.

**Floor.** Under the floor of `RESULTS_EXPOSURE.md` §20 (fewer than half
the answers parse as `feature = value`; fewer than half the row answers are
CSV rows), a member is inconclusive on that criterion.

**How the outcome is read.** Neither outcome is preferred, and the paper
reports whichever occurs.

| criteria met | reading |
|---|---|
| both | (a): the property is shared by both from-scratch Russian models |
| neither, both members readable | (b): it belongs to one model, not to from-scratch Russian training as such |
| one | mixed, reported as mixed |

## 5. What does not change

The following stay as they are:
- the hypotheses, their decision rules and α;
- the four tests and their prompts;
- the datasets and their hashes;
- the near-duplicate rule and the witness tiers;
- the reporting rules of `AMENDMENT_5`;
- the fresh-control precondition of `AMENDMENT_5` §4;
- the plans themselves. Every cell GigaChat runs is a cell of a frozen plan,
  with the prompt and seed every other model had.
