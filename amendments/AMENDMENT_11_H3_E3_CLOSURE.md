# Amendment 11 to PREREGISTRATION.md — H3 is not testable at the preregistered power; the second fresh control is withdrawn

**Date:** 2026-12-18. **Scope:** H3 (§6) and the second fresh control
(§4.3, `AMENDMENT_5` §4, `AMENDMENT_7` R5). No hypothesis that is tested
changes. No test, prompt, threshold, α or correction changes.

**Transparency.** Both items are decided after the canon results (block B)
and the H2 and H2e results (block C) of eight models were seen. Neither can
change a verdict that has been reported:
- H3 has no result to change, because no H3 run exists;
- the withdrawn control can only invalidate a positive H2 cell, and there
  is no positive H2 cell.

GigaChat's results do not exist yet (`AMENDMENT_10`). §1.4 states how H3 is
treated for GigaChat before any of its results exist.

---

## 1. H3

### 1.1 The precondition, read by its letter

`AMENDMENT_6` §5: H3 runs for a model only if blocks B and C give that model
at least three datasets with a positive verbatim verdict.

`LOG.md` (2026-12-13) said that no model meets
this. That was wrong by the letter. The header test is a verbatim test
(§5), and three models pass it on a second canon file:

| model | positive canon files | how |
|---|---|---|
| Qwen2.5-7B-Instruct | iris, openml-diabetes, adult-train | iris by rows; the other two by the header test only (2 rows and 1 row of the file's head) |
| Mistral-Nemo, Vikhr-Nemo, ruadapt-Qwen | iris, openml-diabetes | iris by rows, diabetes by header |
| the other four models | iris | |

The H2e positives (МКБ-10 and ОКВЭД 2 by rows, ОКСМ by feature) do not count
toward the three. H3 measures few-shot classification accuracy, and these
tables carry no class column. `AMENDMENT_1` admits a dataset to H3 only if it
defines a learnable task, so they cannot enter the H3 contrast.

Only Qwen2.5-7B-Instruct therefore meets the precondition. It is a
multilingual control, not a Russian-centric model.

### 1.2 The power analysis

§6 requires a power analysis before the main H3 runs, at 80% power. It is now
run: `src/power_h3.py`, output `results/power_h3.json`.

**Method:**
- The effect sizes come from the authors' own responses. For each dataset
  the drop is original − task. Panel A gives ten such drops for memorized
  datasets, Panel B ten for novel datasets (`RESULTS_TABLE4.md`).
- Three seen datasets are drawn against 1–8 unseen ones.
- The test is the preregistered one-sided permutation test over datasets.
  It confirms at p < 0.05 with Δ ≥ 3 pp.
- Seed noise is left out, so every power figure below is an upper bound.

| unseen datasets | smallest attainable p | power, every seen dataset memorized like GPT-3.5/4 | at half that effect | as measured here |
|---|---|---|---|---|
| 1 (the fresh control alone) | 0.25 | 0.00 | 0.00 | 0.00 |
| 4 | 0.029 | 0.58 | 0.24 | 0.04 |
| 6 | 0.012 | 0.77 | 0.34 | 0.07 |
| 8 | 0.006 | 0.80 | 0.37 | 0.08 |

**The "as measured here" column.** One seen dataset (iris, rows reproduced)
behaves like a memorized dataset of the reference. The two seen only by
their first rows behave like novel data. Qwen reproduces no other row and no
feature of diabetes or adult (`RESULTS_CANON.md` §6), so this is the
realistic case.

80% is reached only in the most generous case:
- all three seen datasets carry a GPT-4-sized memorization effect;
- every dataset the study holds is used as unseen, Russian files included,
  although their few-shot formats would also change the language.

In the realistic case power is below 10%.

### 1.3 The rule applied

§6: if power is below 80%, "we add datasets/seeds or narrow the model set".
- **Seeds** do not enter a permutation over datasets.
- **Seen datasets** cannot be added. Which datasets are seen is a finding,
  not a choice.
- **Narrowing the model set** leaves Qwen2.5-7B as the only candidate.

**H3 is therefore reported as not testable at the preregistered power for
every model measured so far.** The report gives each model's seen set, and
no few-shot compute is spent. The 6-point headline it was designed to test
is examined from the authors' own data instead (`RESULTS_TABLE4.md`). That
analysis already gives the most useful H3-related result of this study: the
statistical format costs 8.7 points on novel data, so the headline mixes a
memorization effect with a difficulty effect.

### 1.4 GigaChat, decided before its data

GigaChat runs `probe` in G3. If its H3-admissible seen set reaches three
datasets, `src/power_h3.py` is re-run with that set:
- datasets positive by rows, feature or first token draw from Panel A;
- datasets positive by the header test alone draw from Panel B.

H3 runs for GigaChat only if the realistic power is at least 0.80. Otherwise
it is reported as not testable, like the other models.

---

## 2. The second fresh control (E3) is withdrawn

§4.3 promised at least two fresh controls, one of them a construction-matched
twin of a Russian pre-cutoff file. `AMENDMENT_5` §4 made the twin a
precondition of the H2 and H3 verdicts. `AMENDMENT_7` R5 restated it for
positive registry-style cells.

Only one fresh control exists: `trudvsem_vacancies_2026`. All eight models
score 0 of 207 on it, with 98% of answers in the row shape.

What the twin was for, and why each purpose no longer applies:
- **H3.** "That asymmetry is what the H3 contrast rests on"
  (`AMENDMENT_5` §4). H3 does not run (§1).
- **The validity gate on positive cells.** A twin that came out positive
  would invalidate positive H2 cells of its construction. All 34 H2 cells
  are negative or inconclusive. A twin can change none of them.
- **R5.** It applies to a positive registry-style cell, and there is none.

**The twin is not collected.** The study reports one fresh control instead
of the two §4.3 promised, as a deviation.

Two things the single control does not support, stated as limitations:
- It cannot separate "never seen" from "rows of this shape are easy to get
  wrong". `AMENDMENT_5` §4 raised exactly this.
- The H2 negatives therefore rest on other evidence:
  - the positive controls in the same sessions (iris rows; the mock
    memorizer);
  - the minimum detectable rate printed beside every zero.

---

## 3. H4 is not decided here

H4a (prompt language) has no form under the primary completion probe
(`AMENDMENT_6` §4). Under chat prompting it needs one session on the
Mistral-Nemo pair (D1, about 2 × 2.6 h). Whether to run D1 or to withdraw
H4 is the author's decision. It is recorded in the next amendment.

---

## 4. What does not change

Each of these stays exactly as it was reported:
- H1, H1b, H2 and H2e, with their decision rules and Holm families;
- the fresh-control gate, which is applied to the control that exists;
- the GigaChat scope and prediction of `AMENDMENT_10`.
