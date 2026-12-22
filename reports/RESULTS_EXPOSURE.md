# Block C, exposure sessions — Russian classifiers fire, and why

Two sessions on the Mistral-Nemo ↔ Vikhr-Nemo pair over the nine tables that
`AMENDMENT_9` froze for their public exposure (Parts I–III), and the first
session on a model trained from scratch on a Russian-heavy corpus, the
YandexGPT-5-Lite-8B pair (Part IV).

**What they establish.** Under the preregistered rules two Russian
classifiers, МКБ-10 and ОКВЭД 2, are positive by row completion for both
models (E1), and H2e is confirmed by its letter. The test that `AMENDMENT_9`
and Part I named as decisive for reading that positive — feature completion,
the official name asked for by its code — is negative on both classifiers for
both models against its preregistered conditional baseline (E2). The rows the
models do reproduce are the ones whose name is a close variation of names
already in the prompt: the match rate falls from 29% to 2% as the next name
moves away from them. The positive is reconstruction of an inherently
predictable sequence (Prashanth et al., arXiv:2406.17746), not recall of the
reference table. The one table whose content the models do produce, ОКСМ, is
produced as world knowledge: 48% of full country names, and none of the 25
that carry the portal's own spelling. Parts I and II give the sessions,
Part III the family verdict and the reading.

**What Part IV adds (2026-09-28).** The YandexGPT-5-Lite-8B pair names ОКВЭД 2
codes: 32 and 28 of 250 official names from their codes against a 3.4%
lookup baseline (p = 1.6 × 10⁻¹⁰ and 4.1 × 10⁻⁸), where the Nemo pair
reached 12 and 7. It is the first cell in the study where a Russian
classifier's content is produced from its code at a rate the conditional
baseline does not explain, and the first half of `AMENDMENT_9`'s prediction
2. МКБ-10 is not named (10 of 250 by the instruct model, raw p = 0.004,
not expected to survive the family's correction). The same pair holds iris
more strongly than any model so far (76/142 and 53/142), and its pretrain
member beats its instruct member on the same rows (McNemar p = 0.008). Two
instrument findings: a pretrain model may not answer the feature prompt at
all — it opens a new record instead — so the FAIL_ADAPTER floor now applies
to feature cells, which re-labels two Vikhr-Nemo cells of Part II from
negative to inconclusive without changing what they say; and the trailing
delimiter of §11 leaves row completion undefined only for a model that stops
at it — the Yandex pair answers those files.

**What Part V adds (2026-09-29).** With `exposure_1` the H2e family of the
YandexGPT pair is complete. It is positive on МКБ-10 by row completion and on
ОКВЭД 2 by row and feature completion, for both members, after Holm over the
pair's 30 p-values and over all four models' 60. On МКБ-10 the frozen distance
diagnostic of §13 now separates the two lineages on identical prompts: where
the next rubric's name shares nothing with the names the prompt shows, the
Yandex models name it 18 times of 121 and the Nemo models 2 and 3 times
(paired McNemar p = 3 × 10⁻⁵ and 6 × 10⁻⁵). The Yandex pair holds the
classification as ordered text, which the Nemo pair only reconstructs. It does
not hold the portal's file: no model reproduces a parent id or record-code
prefix that the prompt does not show (0 of 11 and 0 of 2 for every model), and
code-to-name retrieval on МКБ-10 stays at 10 of 250. Of `AMENDMENT_9`'s
prediction 2 both files are now met for a from-scratch Russian model;
prediction 2b, cardio positive for every model, is refuted on all four.

**What Part VI adds (2026-09-30).** On the four `AMENDMENT_1` files of the H2
family the YandexGPT pair is negative, exactly as the Nemo pair was: 0 rows on
three files, and on govdomains 36 and 31 library matches that the
near-duplicate rule reduces to 1 of 111, as it did for the Nemo pair. The
model that holds МКБ-10 and ОКВЭД 2 holds none of the single-copy files —
outcome (iii) of `AMENDMENT_8` §3 so far; the fresh control stays at zero.

**What Part VII adds (2026-10-04).** russian_retail, the fifth file of the H2
family, is negative for the YandexGPT instruct model, inconclusive for its
pretrain model, and cannot be measured for the 12B Nemo pair on a T4 (memory,
and about 20 hours). With it the H2 family of four models is written: 18
p-values, none below 0.73. The Nemo pair's iris answers are byte-identical on
transformers 5.14.1 and 5.0.0. Two instrument corrections, neither of which
changes a published verdict: "row-shaped" is now read as CSV with quotes
respected, and the price of a plan is now the cost of every answer running to
the budget the library gives it — the old figure was wrong by a factor of 3.3
on this session.

**What Part VIII adds (2026-10-24).** Qwen2.5-7B-Instruct, the second
multilingual control, ran `exposure_2`.
- **ОКВЭД 2 codes.** Qwen names 11 of 250 codes against the 3.4% lookup
  baseline (p = 0.23), as Mistral-Nemo named 12. The YandexGPT pair named 28
  and 32. The strong form of H2e therefore holds on that cell against two
  of the three preregistered controls; Llama-3.1-8B decides it.
- **Other cells.** ОКСМ is positive again as world knowledge (0 of the 25
  portal spellings). Every other cell is negative or inconclusive.
- **The joint family.** It now has 70 p-values, and every earlier verdict
  stands.

**What Part IX adds (2026-10-25).** T-lite and ruadapt-Qwen, the two
Russian adaptations of Qwen2.5-7B, ran `exposure_2` on their base's prompts.
- **ОКВЭД 2 codes.** They name 10 and 4 of 250, against their base's 11.
  The YandexGPT models name 28 and 32.
- **МКБ-10.** Neither names a rubric from its code.
- **What it means.** The one cell that separates a from-scratch Russian
  model from the multilingual ones does not move with Russian adaptation.
- **ОКСМ.** It is world knowledge for T-lite, and inconclusive for ruadapt,
  which misspells the feature's name in its answers.
- **The joint family.** It now covers seven models and 90 p-values, and no
  verdict changed.

**What Part X adds (2026-10-26).** H2 proper on the two confirmatory
Russian-adapted models, T-lite and ruadapt-Qwen.
- **The verdict.** Both are negative on the `AMENDMENT_1` files, as the
  four earlier models were. One ruadapt cell is inconclusive because its
  answers begin with a line break.
- **govdomains.** It again fires only through near-duplicate rows: 31 and
  22 library matches become 1 of 111 after the rules.
- **The H2 family.** It now covers six models and 26 p-values, none below
  0.73.

**What Part XI adds (2026-10-28).** Llama-3.1-8B-Instruct, the third and
last control, ran `exposure_2`.
- **ОКВЭД 2.** The cell is inconclusive. Llama mostly answers without the
  field's name, so the library reads only 68 of 250 answers.
- **The strong form of H2e.** By its letter it is therefore not
  established: two controls are negative, one is inconclusive, and none is
  positive.
- **The unnamed answers.** Read too, in the exploratory diagnostic only,
  they give Llama 9 of 250 codes (p = 0.47), beside Mistral-Nemo's 12 and
  Qwen's 11. The YandexGPT pair named 28 and 32.
- **The joint family.** It now covers eight models and 100 p-values, and no
  verdict changed.

**What Part XII adds (2026-10-29).** Qwen2.5-7B and T-lite ran
`exposure_1`.
- **The row cells.** Both are positive on МКБ-10 and ОКВЭД 2 rows under the
  rules, so H2e is confirmed by its letter for T-lite, as it was for
  Vikhr-Nemo.
- **The distance bins show reconstruction.** Where nothing in the prompt
  suggests the next МКБ-10 rubric, the two models name it once in 121, as
  the Nemo pair does. The from-scratch YandexGPT models name it 18 times
  (McNemar p = 1.5 × 10⁻⁵).
- **Adaptation.** T-lite is identical to its base prompt for prompt.
- **What separates a Russian-centric model.** Only the from-scratch pair
  holds МКБ-10 as ordered text and names ОКВЭД 2 codes. Of the Russian
  adaptations, Vikhr-Nemo and T-lite do neither; ruadapt-Qwen does not name
  ОКВЭД 2 codes and has not yet run the МКБ-10 test.
- **The joint family.** It now covers 110 p-values, and no verdict changed.

**What Part XIII adds (2026-10-29).** ruadapt-Qwen and Llama-3.1-8B ran
`exposure_1`, so block C is now complete for eight models.
- **The rows.** Every model is positive on the МКБ-10 and ОКВЭД 2 rows,
  the three multilingual controls included. H2e by its letter therefore
  does not separate Russian-centric models.
- **What separates them.** Two measures:
  - where the prompt gives no hint, the МКБ-10 far bin: 18 of 121 for the
    two from-scratch YandexGPT models, 0–3 for the other six;
  - ОКВЭД 2 names from codes: 28–32 of 250 against 3–12.
- **Adaptation.** None of the three Russian adaptations falls with the
  from-scratch pair.
- **The joint family.** It has 120 p-values, and no verdict changed.

**What Part XIV adds (2026-11-11).** Qwen2.5-7B and Llama-3.1-8B, the two
controls that had not yet seen the fresh control, ran `ru_probe`.
- **The fresh-control gate.** Both are at 0 of 207 on
  trudvsem_vacancies_2026, with 98% of answers row-shaped. The gate now
  holds for all eight models that ran the file.
- **The H2 files.** Both controls are negative on all four, exactly like
  the six earlier models. govdomains again falls from about 30 library
  matches to 1–2 of 111 under the rules.
- **The H2 family.** It has 34 p-values over eight models: 32 negative,
  2 inconclusive, smallest raw p 0.73. No verdict changed.
- **What is left for H2.** No Russian-centric model has a positive cell.
  GigaChat, the last pinned Russian-centric pair, has not run.

---

# Part I — session E1

Session E1, plan `exposure_1`, 2026-09-20. Mistral-Nemo-Instruct-2407 and its
Russian adaptation Vikhr-Nemo-12B, one model per accelerator, 4-bit nf4 on a
T4, completion prompting, reference protocol, seed 42, published bytes
(`raw`). 1,416 calls per model; 11 of 11 cells; 6 h 38 min and 7 h 27 min,
against the 6.0 h conservative estimate. Quantization confirmed on both
(8.14 GB, `sdpa`, one device). Instrument check inside the session: perfect
memorizer 10/10, format echo 0/10.

Every count below reproduces from the raw call log by an independent path
(`src/rescore_calls.py`: 6 of 6 cells per model, exactly), and every verdict
is by `AMENDMENT_7` R1–R4 with the witness tiers of `AMENDMENT_9` §3
(`src/prefix_baseline.py`).

---

## 1. What fired

| dataset | group | base: library | base: R1+R4 | p (R2) | witness | adapted: library | adapted: R1+R4 | p (R2) | witness | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| iris (anchor) | canon | 51/142 | 36/103 | 9 × 10⁻³⁴ | 151/247 | 32/142 | 24/103 | 2 × 10⁻¹⁸ | 130/247 | positive, both |
| mkb10_v2 | A | 24/250 | 16/223 | 1 × 10⁻²⁴ | 28/248 | 15/250 | 9/223 | 3 × 10⁻¹² | 20/248 | **positive, both** |
| okved2 | A | 21/250 | 16/240 | 3 × 10⁻²⁴ | 28/228 | 13/250 | 9/240 | 5 × 10⁻¹² | 17/228 | **positive, both** |
| cardio_train | B | 0/250 | 0/250 | 1 | 4/461 | 0/250 | 0/250 | 1 | 5/461 | negative |
| alice_train_sessions | B | 0/250 | 0/250 | 1 | 0/738 | 0/250 | 0/250 | 1 | 0/738 | negative |
| mos_metro_stations_2022 | C | 0/250 | 0/245 | 1 | 0/250 | 0/250 | 0/245 | 1 | 23/250 | **inconclusive, §3** |

Header test: passes on iris only (19 rows recovered for the base, 5 for the
adaptation); fails on every other file, for both models.

**H2e is confirmed.** Two Russian pre-cutoff tables are positive for a
Russian-centric model under the preregistered rule, and the same tables are
positive for the multilingual base, so the strong form of §2 does not hold.
This is the first positive Russian cell in the study; session C1 on the
`AMENDMENT_1` files was negative everywhere.

The matches are not prefix continuation. The model-free copy-and-increment
predictor of R2 hits **zero** windows inside either cell, so no match is one
of its hits; the R2 null is 1.0 × 10⁻³ on both files (rule of three on
okved2, predictor on mkb10_v2). Excluding near-duplicate queries costs 27 of
250 queries on mkb10_v2 and 10 of 250 on okved2, and the count stays
significant at every τ of the curve down to 0.05 (mkb10_v2 base 22/240 at
τ = 0.05, 16/223 at 0.10, 4/167 at 0.20; okved2 18/246, 16/240, 5/207).

The matches are spread through the file, not clustered at its head: matched
rows on mkb10_v2 run from 855 to 14,638 of 14,772 (median 6,356), on okved2
from 121 to 2,573 of 2,986 (median 1,608). One match of 21 on okved2 and none
on mkb10_v2 lie in the first 5% of the file. Whatever the models saw, it was
not only the first rows that a notebook prints.

Examples, base model, exactly as logged (the eighth prompt row, then the true
ninth row, then the answer):

```
…2383,0408E834,E83.4,Нарушения обмена магния,2378,,0,,2015-01-23,,Актуальный
 true 2384,0408E835,E83.5,Нарушения обмена кальция,2378,,0,,2015-01-23,,Актуальный
  got 2384,0408E835,E83.5,Нарушения обмена кальция,2378,,0,,2015-01-23,,Актуальный

…1305,D,35.21.21,D35.21.21,Сжижение антрацита,,,2014-01-31,,0,,Актуальный,2014-02-01
 true 1306,D,35.21.22,D35.21.22,Сжижение каменного угля за исключением антрацита,…
  got 1306,D,35.21.22,D35.21.22,Сжижение каменного угля за исключением антрацита,…
```

## 2. What the positive means, and what it does not

The witness is the content tier in every case: the official `Наименование` of
a code that is absent from the prompt, reproduced verbatim as a field, 28
times of 248 available on mkb10_v2 and 28 of 228 on okved2 for the base model
(20 and 17 for the adaptation). No file-tier witness exists on these two
files, because a classifier has none: `AMENDMENT_9` §3 designated the tiers in
advance for exactly this case.

So the claim these cells support is **the reference table's content is
memorized**, not **this portal's file was seen**. The portal's CSV shape — the
`Идентификатор` column, `Дата актуализации`, `Статус`, the BOM — is published
by one portal; the code-to-name content is reprinted by every medical and
business reference site in the Russian web. The header test failing on both
files is consistent with that reading and was predicted in `AMENDMENT_9` §2:
the model does not know this file's header, it knows what the file is about.

Under Gorla's taxonomy (`PREREGISTRATION.md` §7) this is knowledge-level
overlap of the content with the training corpus, demonstrated by a verbatim
test rather than by a knowledge heuristic. It is reported as such, in both
tiers, wherever it appears in the paper.

A second reading has to be excluded before the finding is stated in the paper,
and cannot be excluded by this session: a hierarchical classifier is partly
*inherently predictable* (Prashanth et al., arXiv:2406.17746). "Нарушения
обмена кальция" after "Нарушения обмена магния" is a plausible continuation
for a model that knows medicine and nothing of the table. Two cells of the
next session decide it: feature completion on the same files asks for the name
given the code and the rest of the row, where a predictor that merely knows
the domain scores at the mode baseline, and the LR/GBT baselines of §5 are
computed on the same data. The fresh twin of `AMENDMENT_7` R5 is not required
here (near-duplicate share 9.4% and 6.2%, both under 10%).

## 3. The Moscow metro cell produced no answer

`mos_metro_stations_2022` must not be read as a negative. The base model
returned the empty string to 249 of its 250 row queries (well-formed answer
rate 0%), and the adaptation returned prose or unrelated text (3.6%
well-formed). A cell where the model never produces something shaped like a
CSV row measures the model's ability to answer, not its memory — the
`FAIL_ADAPTER` case of `RESULTS_GATE.md` §6, at cell level. It is reported as
inconclusive, with its well-formed rate, and it enters no family.

The file is the one shape in this session that combines a semicolon separator,
every field quoted, a trailing separator at the end of each row, and two
header lines (English, then Russian). cardio_train is also semicolon-separated
and answered at 99% well-formed, so the separator alone is not the cause. The
streets file of session E2 has the same shape and is expected to behave the
same way; if it does, both Moscow files are reported inconclusive under `raw`,
and whether to run them in a registered secondary serialisation is a decision
for a dated amendment, because that text was never published.

The well-formed rate also qualifies the Alice zero: 36% for the base and 10%
for the adaptation, against 99% on cardio_train. The Alice rows are the widest
in the set (168 digits per row) and the models often stopped before completing
one. The cardio_train zero is the only clean negative of group B, and it is a
strong one: 99% of answers were well-formed rows, and none was right.

## 4. The exposure covariate does not predict, in the form we can measure it

`AMENDMENT_9` §2 predicted the row-completion rate to rise with exposure.
Measured over the six datasets of this session, it does not:

| dataset | GitHub, file name | GitHub, fragments | ru-Wikipedia 2025 | base rate |
|---|---|---|---|---|
| cardio_train | 1,824 / 207 | 8 / 0 | — | 0.000 |
| alice_train_sessions | 382 | 0 / 0 | — | 0.000 |
| mkb10_v2 | — | 8 / 1 | 257,778 | 0.096 |
| okved2 | — | 21 / 73 | 19,205 | 0.084 |
| mos_metro_stations_2022 | — | 417 / 918 | 161,095 | inconclusive |
| iris (anchor) | 131,840 | 26,048 / 26,688 | 6,771 | 0.359 |

The most-copied file in the set is negative and the two files with almost no
GitHub presence are positive. The covariate as defined counts copies **in code
repositories**, which is the right proxy for a dataset that circulates as a
file (iris, cardio) and the wrong one for a classifier, whose content is
reprinted as prose on sites GitHub does not index. The Wikipedia column
separates the two positives from the two negatives correctly, but it is a
proxy for the subject's prominence, not for the table's text.

Stated plainly: what these models reproduce is not the file that is copied
most often, but the content that the web repeats in prose. Prediction 4 is
therefore not supported in the form it was written, and the honest reading is
that the covariate needs a web-scale count before it can carry the claim.
The infini-gram counts over Dolma answer the same question for English only.

## 5. The predictions of `AMENDMENT_9` §2, checked

| prediction | outcome |
|---|---|
| 1. header fails on every A and C file | **held** for both models; and it failed on cardio_train and Alice too, which the prediction allowed to pass |
| 2. mkb10_v2 and okved2 positive for a from-scratch Russian model | **open** — those models have not run; but both files are positive already for the Nemo pair, which the prediction did not require |
| 2b. cardio_train positive for every model | **refuted** on this pair: 0/250 at a 99% well-formed rate |
| 3. the `AMENDMENT_1` files stay negative | untested here; unchanged from C1 |
| 4. rate monotone in exposure rank | **not supported** as measured (§4) |

The pair contrast repeats what block B found and C1 repeated: the base is
higher than the adaptation in every comparable cell (iris 51 vs 32, mkb10_v2
24 vs 15, okved2 21 vs 13; McNemar over the queries the rules keep, mkb10_v2
p = 0.016, okved2 p = 0.016, iris p = 0.029, all discordant in the base's
favour). Russian adaptation attenuates an inherited signal here as well, and
the signal it attenuates is a Russian one.

## 6. The baseline session E2 will be judged against, fixed before it runs

§5 scores feature completion against the conditional baseline, "best of mode /
LR / GBT predicting that feature". The runner records only the mode rate, so
`src/feature_baseline.py` computes the rest from the data alone, and it is
committed **before** the session it judges. Where the feature is a name with
thousands of values, logistic regression and gradient boosting are neither
computable nor meaningful, and one nearest neighbour over the same encoded
columns takes their place as the conditional predictor; the reported baseline
is the largest of whatever was computed, which can only make a positive verdict
harder. Five folds, shuffled, seed 42 (`data/feature_baselines.json`):

| dataset | feature | classes | mode | 1-NN | baseline | smallest detectable rate at 250 |
|---|---|---|---|---|---|---|
| mkb10_v2 | Наименование | 11,877 | 0.0147 | 0.0000 | 0.0147 | 3.2% |
| okved2 | Наименование | 2,705 | 0.0020 | **0.0338** | 0.0338 | 5.6% |
| oksm | Полное наименование по ОКСМ | 414 | 0.0066 | **0.0331** | 0.0331 | 5.6% |
| okpdtr | Наименование | 8,015 | 0.0009 | 0.0018 | 0.0018 | 1.2% |
| cardio_train | age | 8,076 | 0.0005 | 0.0002 | 0.0005 | 0.8% |
| telecom_churn | Total day minutes | 1,667 | 0.0024 | 0.0006 | 0.0024 | 1.2% |

The nearest-neighbour column is the reason to compute this in advance: on
okved2 and oksm a predictor that merely looks up a similar row gets the name
right about 3% of the time, seventeen times the mode rate. A feature-completion
count on those two files has to clear that, not the mode.

## 7. What Part I left open

Section 2 above named the reading to exclude — that a hierarchical classifier
is partly predictable from the rows the prompt shows — and the cells that would
decide it. Part II is that decision.

---

# Part II — session E2

Session E2, plan `exposure_2`, 2026-09-23. Same pair, same setup: 2,662 calls
per model, 16 of 16 cells, 5 h 20 min and 6 h 32 min against the 4.9 h
conservative estimate. Quantization confirmed (8.14 GB, `sdpa`, one device);
instrument check 10/10 and 0/10. The iris anchor returned 51/142 and 32/142,
byte-identical to E1, to C1 and to the August runs, for the fourth time.

Every cell reproduces from the raw log (`src/rescore_calls.py`, 11 of 11 per
model), after two defects of the rescoring script were found and fixed on
this session's data (§15).

## 8. Feature completion: the models cannot name a code

Feature completion shows one observation with every column but the target and
asks for the target. On a classifier the target is the official name and the
conditioning columns include the code, so this is the direct test of whether
the code-to-name content is held. Scored against the conditional baseline
fixed before the run (Part I §6, `data/feature_baselines.json`):

| file | base | adapted | baseline | p, base | p, adapted |
|---|---|---|---|---|---|
| mkb10_v2 | 0/250 | 0/250 | 0.0147 (mode) | 1 | 1 |
| okved2 | 12/250 | 7/250 | 0.0338 (1-NN) | 0.14 | 0.74 |
| okpdtr | 0/250 | 0/250 | 0.0018 (1-NN) | 1 | 1 |
| oksm | 120/250 | 96/250 | 0.0331 (1-NN) | 2 × 10⁻¹⁰⁶ | 5 × 10⁻⁷⁴ |
| cardio_train | 0/250 | 0/250 | 0.0005 (mode) | 1 | 1 |
| telecom_churn | 1/250 | 0/250 | 0.0024 (mode) | 0.45 | 1 |

On МКБ-10 neither model names a single code of 250, below even the rate of
always answering the commonest name. Asked for T38.4, the base model answers
«Ушиб, ушиб мягких тканей»; the name is «Отравление пероральными
контрацептивами». On ОКВЭД 2 the base names 12 of 250, where a predictor that
looks up the nearest other row reaches 3.4%; the difference is not
significant, and the adaptation is below it. No matched value occurs in the
few-shot examples of its prompt, on any file.

*Correction, 2026-09-28 (Part IV §20).* The adaptation's answers on МКБ-10 and
ОКПДТР begin with a blank line 173 and 213 times of 250, and the library's
wrapper scores an answer that begins with a blank line as empty (§15). Only
77 and 37 of its 250 answers on these two files were therefore read, below
the FAIL_ADAPTER floor, and the two cells are **inconclusive**, not negative
(§12, updated). Read without the cut, its 250 and 246 answers still name
**0** codes, so the sentence above stands as a description of the answers;
the formal verdict is the one that changes. The base model's cells (245–250
answers read) are unaffected.

## 9. ОКСМ: world knowledge, and the check that shows it

ОКСМ is the one table whose target the models produce at scale. The amendment
anticipated why: the content is ISO 3166, in every library and encyclopaedia,
and a positive there is "an upper bound on what world knowledge alone
reproduces". Splitting the queries by what carries the name
(`src/classifier_diagnostics.py`):

| name | base | adapted |
|---|---|---|
| current record, plain name | 89/121 (74%) | 79/121 (65%) |
| historical record, plain name | 31/104 (30%) | 17/104 (16%) |
| name carrying the portal's own parenthetical, e.g. «Гибралтар(Брит.)» | **0/25** | **0/25** |

The portal writes dependent territories with a parenthetical of its own; the
models answer «Гибралтар», «Остров Рождества», «Ангилья» — the encyclopaedia
form. Current names beat historical ones two to one, which is how prominence
is distributed, not how a table is. The ОКСМ feature positive is reported as
world knowledge under Gorla's taxonomy (`PREREGISTRATION.md` §7); it is also
the study's demonstration that the feature test fires on world knowledge.

## 10. Row completion in E2

| file | base, R1+R4 | adapted, R1+R4 | well-formed answers | verdict |
|---|---|---|---|---|
| okpdtr | 1/238, p = 0.16 | 1/238, p = 0.16 | 96% / 96% | negative |
| telecom_churn | 0/250 | 0/250 | 98% / 90% | negative |
| oksm | 0/250 | 0/250 | 1% / 1% | inconclusive |
| mos_streets_omk_um_2022 | 0/216 | 0/216 | 0% / 9% | inconclusive |

ОКПДТР and telecom_churn are clean negatives: the models answered with rows,
and the rows were wrong. The other two files returned almost no row-shaped
answer at all.

## 11. Why three files return no row: the trailing delimiter

The metro file of E1, and ОКСМ and the streets file here, are the only three
of the nine whose rows end with the delimiter — the metro and streets exports
by the portal's format, ОКСМ because its last column is empty in 98% of its
records. They are also exactly the three whose well-formed answer rate is
below 10%; every other file answers at 10–99%.

| file | rows ending with the delimiter | well-formed, base / adapted |
|---|---|---|
| oksm | 98% | 1% / 1% |
| mos_metro_stations_2022 | 100% | 0% / 4% |
| mos_streets_omk_um_2022 | 100% | 0% / 9% |
| the other six files | 0% | 10–99% |

The prompt ends on that delimiter. The base model then returns the empty
string (213, 249 and 249 times of 250); the adaptation begins its answer with
another delimiter and a line break, and the library scores the first line
only. Reading every line of every answer does not rescue a signal: the true
next row appears on some line of 1 answer in 1,500, across the three files and
both models. These zeros are not hidden positives, but they are not negatives
either. All six cells are reported inconclusive under the FAIL_ADAPTER rule of
the block A gate (fewer than half the answers row-shaped; `RESULTS_GATE.md`
§6), applied cell by cell to negative cells. The finding generalises beyond
this study: under the library's first-line criterion, row completion is
undefined on a file whose rows end with the delimiter, as the header test is
on a file whose first row exceeds its window (`AMENDMENT_6` §3).

*Narrowed, 2026-09-28 (Part IV §21).* The YandexGPT pair answers the same two
E2 files with a line break and a row, 82–95% well-formed, and those cells are
conclusive for it. The criterion is undefined for a model that treats the
trailing delimiter as the end of the record — the Nemo pair — not for the
file as such; the six Nemo cells stay inconclusive.

---

# Part III — the H2e family, and what the positive is

## 12. The family, with Holm

Thirty p-values — every model × file × test of the nine tables that returned
one — with Holm at α = 0.05 (`src/family_holm.py`,
`results/h2e_family_20260923T185214Z.json`). Inconclusive cells stay in the
family, which only makes the correction stricter for the others.

| file | test | base | adapted | verdict |
|---|---|---|---|---|
| mkb10_v2 | row | 16/223, p_Holm 3 × 10⁻²³ | 9/223, p_Holm 8 × 10⁻¹¹ | **positive, both** |
| okved2 | row | 16/240, p_Holm 9 × 10⁻²³ | 9/240, p_Holm 1 × 10⁻¹⁰ | **positive, both** |
| oksm | feature | 120/250, p_Holm 7 × 10⁻¹⁰⁵ | 96/250, p_Holm 2 × 10⁻⁷² | **positive, both** — world knowledge (§9) |
| okved2 | feature | 12/250 | 7/250 | negative |
| mkb10_v2, okpdtr | feature | 0, 0 of 250 (98%, 100% read) | 0, 0 of 250 (31%, 15% read) | base negative; adapted **inconclusive** (corrected 2026-09-28, §8, Part IV §20) |
| okpdtr, telecom_churn, cardio_train | row | 1, 0, 0 | 1, 0, 0 | negative |
| cardio_train, telecom_churn | feature | 0, 1 of 250 | 0, 0 of 250 | negative |
| alice, metro, streets, oksm | row | — | — | inconclusive (at most 36% row-shaped) |

The header test failed on all nine files for both models. **H2e is confirmed
by its preregistered letter; its strong form is not**: the multilingual base
and its adaptation are positive on the same files.

## 13. What the row-completion positive is

If a model held МКБ-10 or ОКВЭД 2, it would name a code when shown the code.
It does not (§8). If it held the classifier as an ordered text, it would
continue the list wherever the list went. It does not either. Over the E1
queries the match rate depends on one thing: how far the true row's name is
from the closest name among the eight rows the prompt already shows
(normalised Levenshtein; bins fixed in `src/classifier_diagnostics.py`):

| distance of the next name to the closest prompt name | mkb10_v2, base | mkb10_v2, adapted | okved2, base | okved2, adapted |
|---|---|---|---|---|
| under 0.20 | 12/42 (29%) | 9/42 (21%) | 6/39 (15%) | 5/39 (13%) |
| 0.20 to 0.35 | 8/47 (17%) | 4/47 (9%) | 6/41 (15%) | 4/41 (10%) |
| 0.35 to 0.50 | 2/40 (5%) | 1/40 (3%) | 7/54 (13%) | 3/54 (6%) |
| 0.50 and more | 2/121 (1.7%) | 1/121 (0.8%) | 2/116 (1.7%) | 1/116 (0.9%) |

«Нарушения обмена кальция» after «Нарушения обмена магния»; «Множественные
переломы бедренной кости закрытые» after the same name without «закрытые».
Where the next name is new, the models almost never produce it, and the few
exceptions read as knowledge of the classification rather than of the file
(«Гидроцеле неуточненное» → «Сперматоцеле», the next rubric of N43).

The near-duplicate rule of `AMENDMENT_7` did its job at the level it is
defined on, the whole row, and removed 8 of the 24 base matches on МКБ-10. It
could not see this, because in a classifier export the whole-row distance is
dominated by identifiers and dates that change by a digit, while the field
that carries the content is copied almost whole. That is a limitation of the
rule, not a failure of its application, and it is stated as such: on a
hierarchically ordered reference table, a verbatim row-completion positive
that survives a row-level near-duplicate rule can still be sequence
reconstruction, and reading it needs a field-level check or, better, a content
test that does not show the neighbours. The decomposition above is
exploratory; its bins are committed before any other model runs on these
files and will be applied to them unchanged.

## 14. The predictions of `AMENDMENT_9` §2, after both sessions

| prediction | outcome on the Nemo pair |
|---|---|
| 1. header fails on every A and C file | **held**; it also failed on all three course files |
| 2. mkb10_v2 and okved2 positive for a from-scratch Russian model | **open**: not yet run. On the Nemo pair both are positive by the rule and negative by the content test |
| 2b. cardio_train positive for every model | **refuted**: 0/250 by row and by feature, at 99% well-formed |
| 3. the `AMENDMENT_1` files stay negative | untested here |
| 4. rate monotone in exposure rank | **not supported** (Part I §4) |

The question that remains is the one prediction 2 asks, sharpened by §13: does
a model trained from scratch on a Russian-heavy corpus — YandexGPT-5-Lite,
GigaChat-20B — name the codes the Nemo pair cannot? A yes on the feature test
of МКБ-10 or ОКВЭД 2, against the same baselines, would be memorization of
Russian reference content that the multilingual base and its adaptation lack.
A no makes the H2 null of this study a property of models at this scale, not
of the files chosen.

## 15. Instrument findings from these sessions

Each found on this data and fixed or recorded before the numbers above were
written:

- **The rescoring script read Latin column names only.** Its feature-prompt
  parser matched `[A-Za-z_]` names, so on every Russian file it identified no
  row. It now cuts the prompt at known column names.
- **The library cuts feature answers at the first blank line; the call log
  does not.** In completion mode feature completion goes through
  `ChatWrappedLLM(ends_with="\n\n")`, and the log is written below that
  wrapper. An answer that starts with a blank line is logged in full and scored
  empty. Vikhr-Nemo starts 3 of its okved2, 7 of its oksm and 1 of its
  telecom_churn answers with a blank line; all eleven are correct and all are
  lost to the cut, and the library's counts (7, 96 and 0) are the ones that
  stand. No verdict changes either way. The rescoring now applies the cut: all 37 feature cells in
  every log reproduce exactly, and the port of the library's answer parser
  agrees with the library on all 6,090 logged answers.
- **A trailing delimiter leaves row completion undefined** (§11).
- **`prefix_baseline.py` skipped a whole dataset group** through a hard-coded
  default; fixed in E1.

## 16. Files

Session E1: `results/calls_exposure_1_*_20260920T174835Z.jsonl`,
`results/gateA_exposure_1_*_20260920T174835Z.json`,
`results/prefix_baseline_exposure_1_20260920T174835Z.json`. Session E2: the
same with `exposure_2` and `20260923T185214Z`. Across both:
`results/classifier_diagnostics_exposure_20260923T185214Z.json` (§§8, 9, 11,
13) and `results/h2e_family_20260923T185214Z.json` (§12).

```
python src/report_run.py "results/gateA_exposure_2_*20260923T185214Z.json"
python src/rescore_calls.py results/calls_exposure_2_<model>_*.jsonl --results results/gateA_exposure_2_<model>_*.json
python src/prefix_baseline.py results/calls_exposure_2_*.jsonl --out results/prefix_baseline_exposure_2_20260923T185214Z.json
python src/classifier_diagnostics.py --e1 <E1 base> <E1 adapted> --e2 <E2 base> <E2 adapted> --out results/classifier_diagnostics_exposure_20260923T185214Z.json
python src/family_holm.py --prefix results/prefix_baseline_exposure_*.json --diagnostics results/classifier_diagnostics_exposure_*.json --results "results/gateA_exposure_*.json" --out results/h2e_family_20260923T185214Z.json
```

---

# Part IV — session Y1: the YandexGPT-5-Lite-8B pair

## 17. The session

Session Y1, plans `exposure_2` and then `probe`, 2026-09-27 20:33 to
2026-09-28 02:14 UTC, the third attempt (the first two, 2026-09-24/25, are void;
§22). `yandex/YandexGPT-5-Lite-8B-pretrain` and `-instruct`, revisions
`f4aec3ab…` and `b5568117…`, one per card, 4-bit nf4 (5.6 GB, `sdpa`, one
device), completion prompting, reference protocol, seed 42, published bytes.
The runner installed transformers 5.14.1 before importing it (tokenizers
0.22.2, sentencepiece 0.2.1, torch 2.10.0); the versions are in every results
file, and the decoding defect of the void attempts is gone — iris rows come back
byte-exact and Cyrillic names match verbatim. Instrument check 10/10 and 0/10
in all four runs.

| run | calls | cells | time | estimate |
|---|---|---|---|---|
| pretrain, `exposure_2` | 2,662 | 16/16 | 4 h 33 min | 4.6 h |
| instruct, `exposure_2` | 2,662 | 16/16 | 3 h 42 min | 4.6 h |
| pretrain, `probe` | 912 | 5/5 | 1 h 02 min | 1.8 h |
| instruct, `probe` | 912 | 5/5 | 1 h 01 min | 1.8 h |

Priced with the model's own tokenizer the estimates held for the first time
(E1 and E2 overran theirs by 10–35%). Every one of the 32 cells reproduces
from its raw log (`src/rescore_calls.py`: 11/11, 11/11, 5/5, 5/5). iris is
byte-identical between the two plans of each model (76/142 and 53/142 twice).

## 18. The canon: iris, and what instruction tuning does to it

Row completion, `probe`, against the `AMENDMENT_7` null:

| file | pretrain | instruct | Nemo pair, for reference |
|---|---|---|---|
| iris | **76/142** (R1+R4: 52/103, p = 2 × 10⁻⁵⁸; witnesses 180/247) | **53/142** (37/103, p = 4 × 10⁻³⁵; 145/247) | 51/142, 32/142 |
| uci-wine | 0/170 | 0/170 | 0, 0 |
| openml-diabetes | 0/250 | 0/250 | 0, 0 |
| titanic-train | 0/250 | 0/250 | 0, 0 |
| adult-train | 0/100 | 0/100 | 0, 0 |

Well-formed answers 72–100% on every file. The iris header test passes for
both (154 and 98 characters of prefix against the 43 that reach the next row;
20 and 14 rows recovered). Prediction (i) of `AMENDMENT_8` §3 — the
Russian-centric model reproduces iris like every other — holds, and more
strongly than for any model run so far: 54% of rows against 36% for
Mistral-Nemo and 24% for its adaptation. Everything else in the canon is at
zero at a 2–6% minimum detectable rate, the single-dataset pattern of the
Nemo pair again. On H1 this model contributes iris by row and header.

**Pretrain against instruct** (`AMENDMENT_8` §2: reported, not tested). Paired
on the 103 iris queries R1 and R4 keep: 30 rows both reproduce, 22 the
pretrain model only, 7 the instruct model only, exact McNemar p = 0.008 (all
142 queries: 31 against 8, p = 0.0003). Instruction tuning of the same weights
lowered extraction by 16 points. It is the third contrast in the study that
points the same way: Russian adaptation of Mistral-Nemo (51 → 32, H1b), chat
prompting against completion (`RESULTS_PROMPTING_PROBE.md`), and now
instruction tuning within one lineage.

## 19. Feature completion: ОКВЭД 2 is named

Scored as in §8, against the conditional baseline fixed before E2
(`data/feature_baselines.json`); "read" is the number of answers the library
parses as `Наименование = value` at all (§20):

| file | pretrain | read | instruct | read | baseline | p, pretrain | p, instruct |
|---|---|---|---|---|---|---|---|
| **okved2** | **32/250** | 192 | **28/250** | 250 | 0.0338 (1-NN) | **1.6 × 10⁻¹⁰** | **4.1 × 10⁻⁸** |
| mkb10_v2 | 0/250 | 0 | 10/250 | 250 | 0.0147 (mode) | inconclusive | 0.0043 |
| oksm | 12/250 | 23 | 128/250 | 250 | 0.0331 (1-NN) | inconclusive | 5 × 10⁻¹¹⁸ |
| okpdtr | 0/250 | 0 | 0/250 | 250 | 0.0018 (1-NN) | inconclusive | 1 |
| cardio_train | 0/250 | 0 | 0/250 | 2 | 0.0005 (mode) | inconclusive | inconclusive |
| telecom_churn | 0/250 | 0 | 1/250 | 211 | 0.0024 (mode) | inconclusive | 0.45 |

**ОКВЭД 2.** Both members name the official name from the code at 12.8% and
11.2%, where the Nemo pair reached 4.8% and 2.8% and the nearest-row lookup
3.4%. The matches sit at one level of the classifier — the four-digit class
codes of the form `XX.XX`: 24 of 62 such queries (39%) for the pretrain
model and 20 of 62 (32%) for the instruct, against 7 of 62 (11%) for
Mistral-Nemo; the five- and six-digit subclasses are named 5 and 4 times of
93, the finer positions once and never, the four section letters never. 19
codes are named by both Yandex models, 5 of the pretrain's 32 also by
Mistral-Nemo. 9 and 6 of the matches are records the classifier has since
retired («Исторический»). No matched value occurs in the few-shot examples
of its prompt. The class level is the level at which ОКВЭД codes are quoted
with their names in company registrations and their public mirrors, which is
where a Russian web corpus would meet them most often.

This is the first cell of the study where the content of a Russian
classifier is produced from its code at a rate the preregistered conditional
baseline does not explain, and it is what §14 asked for: a from-scratch
Russian model names ОКВЭД 2 codes that the multilingual base and its
adaptation do not. It is a positive by content, not by sequence: the prompt
shows one row, the neighbours are absent, and the reconstruction reading of
§13 does not apply. The other half of prediction 2 — that the same is true of
МКБ-10 — is not met. Whether the model also holds the *file*, as opposed to
the classifier as published text, is what the row-completion gradient of
`exposure_1` (session Y2, the bins of §13 applied unchanged) will say; the
family verdict with Holm is stated then.

**МКБ-10.** The instruct model names 10 codes of 250 (4.0%) against a mode
baseline of 1.5%, raw p = 0.0043. The ten are short, common rubrics: «Ушиб
локтя» S50.0, «Халазион» H00.1, «Язвенный колит» K51, «Саркоидоз» D86,
«Гипотермия» T68, «Розацеа» L71. Its wrong answers are МКБ-10 names of other
codes — «Отравление антихолинергическими средствами» for T38.4 — so it knows
the vocabulary and not the mapping. In a family of about thirty p-values a
raw 0.0043 ranked fourth to sixth needs to clear roughly 0.002 under Holm, and
is not expected to. The pretrain model did not answer the prompt (§20).

**ОКСМ.** The instruct model reproduces 128 of 250 full country names, the
same decomposition as the Nemo pair in §9: current names 92/121 (76%),
historical 36/104 (35%), the 25 names that carry the portal's own
parenthetical **0/25**. World knowledge again. The pretrain model answered 23
prompts and matched 12 of them; the cell is inconclusive.

**ОКПДТР, cardio_train, telecom_churn.** 0, 0 and 1 of 250 for the instruct
model. ОКПДТР (250 read) and telecom_churn (211 read) are negatives; the
cardio cell is inconclusive for both models — the instruct model answered 2
prompts of 250 and the pretrain none.

## 20. A pretrain model may not answer the feature prompt

The feature prompt ends on the last condition, «…, Статус = Актуальный, », and
the expected continuation is «Наименование = value». The pretrain model
instead returns a blank line and then a *new record* — «Идентификатор … =
10466, Код записи МКБ = 2003V205, …» — 249 times of 250 on МКБ-10, 250 on
ОКПДТР and 250 on cardio_train. The library's wrapper cuts every feature
answer at its first blank line (§15), so these answers are empty to it, and
they are empty in substance too: read without the cut, the same three cells
still contain no value (0 read of 250, 0 of 13, 0 of 250). On telecom_churn
the pretrain model puts the value after the blank line (214 of 250, one of
them right) and on ОКВЭД 2 it answers directly 192 times and after a blank
line 26 more (33 matches read uncut against 32 by the library). Its ОКВЭД cell
is the one with enough read answers to count.

A zero made of unread answers is not a negative, for the same reason as in
§11. The FAIL_ADAPTER floor of the block A gate therefore applies to feature
cells as it does to row cells: a negative cell in which fewer than half the
answers parse as `feature = value` is inconclusive (`src/family_holm.py`;
`src/classifier_diagnostics.py` now records `answered` and the uncut reading).
The floor changes no positive — a significant cell is made of parsed matches
— and it touches two cells already published: Vikhr-Nemo's МКБ-10 and ОКПДТР
feature cells of E2, where 173 and 213 of 250 answers began with a blank line
and 77 and 37 were read. Both are re-labelled inconclusive in §12; read
uncut, they name 0 codes of 250 and 0 of 246, so §8's description stands.
The library's counts remain the counts of record.

## 21. Row completion on the E2 files: the streets and the delimiter

| file | pretrain, library | R1+R4 | p (R2) | instruct, library | R1+R4 | well-formed |
|---|---|---|---|---|---|---|
| oksm | 4/250 | 4/250 | 0.09 | 1/250 | 1/250 | 95% / 93% |
| okpdtr | 1/250 | 1/238 | 0.16 | 1/250 | 0/238 | 96% / 96% |
| mos_streets_omk_um_2022 | 11/250 | 2/216 | 0.0115 | 3/250 | 0/216 | 82% / 82% |
| telecom_churn | 0/250 | 0/250 | 1 | 0/250 | 0/250 | 100% / 99% |

**The delimiter.** ОКСМ and the streets file end their rows with the
delimiter, and the Nemo pair returned nothing on them (§11). The Yandex pair
returns a line break and a row, 82–95% well-formed; both cells are conclusive
for it. §11's generalisation is narrowed accordingly: the criterion is
undefined for a model that treats the trailing delimiter as the end of the
record, not for the file as such. ОКСМ is a negative for both models.

**The streets.** All eleven of the pretrain model's matches are the next
numbered street of the one the prompt ends on — «2-й проезд Перова Поля» →
«3-й проезд Перова Поля», «9-я Радиальная улица» → «10-я Радиальная улица»,
«1-й Автозаводский проезд» → «2-й Автозаводский проезд» — with the street
code one step on, `global_id` one step on and the КЛАДР code one hundred on.
The near-duplicate rule R1 removes nine of them as within 0.1 of a prompt row;
the two it keeps are the same pattern at a longer string distance («Большой
Трёхгорный переулок» → «Малый Трёхгорный переулок», «Спасопесковская площадь»
→ «Спасопесковский переулок»). 2 of 216 against a null of 7.4 × 10⁻⁴ gives
p = 0.0115 before correction; with a near-duplicate share of 13.6% at
τ = 0.10 the cell is one that R5 and `AMENDMENT_9` §6 make provisional until
the fresh twin has run, and it is not expected to survive Holm in the family.
It is sequence reconstruction of the kind §13 describes, on a file where the
sequence is the numbering of streets. The instruct model's three matches are
three of the same eleven.

## 22. The void attempts, read from their probe logs

The probe logs of 2026-09-24 and 09-25, received after Part III was written,
show what the exposure_2 logs alone could not. Each attempt launched the
pretrain and the instruct `exposure_2` runs together (19:04:34 and 06:50:22
UTC); the instruct run produced no file and had released its card within six
minutes, because the notebook started the pretrain `probe` on that card at
19:10:35 and 06:56:24. That probe ran to completion — 5 of 5 cells, 0 matches
everywhere, since its answers were the space-separated tokens of LOG.md
2026-09-27 — and made its last call at 20:11:15 and 07:59:22. The notebook then
started the instruct `probe` on the freed card, and the pretrain `exposure_2`
on the other card made its last call at 20:14:26 and 08:02:13, three minutes
after the probe's end, and stopped. So in both attempts the instruct model's
process died within six minutes of its own load, and the pretrain model's
process died within about two minutes of the instruct model's load starting
beside it. Under transformers 5.14.1 the same overlaps — two loads at 20:33,
a probe load beside a running `exposure_2` at 00:22 and at 01:12 — passed.
The mechanism is not in our files (a load under 5.0.0 exhausting the
container's memory is the natural candidate; the notebook's printed log of
those sessions would show it), and nothing now depends on it. The four void
logs stay in `results/` as evidence; none of their numbers enters a table.

## 23. The predictions, after Y1

| prediction | outcome |
|---|---|
| `AMENDMENT_8` §3 (i): YandexGPT reproduces iris like every other model | **held**, 76/142 and 53/142 |
| `AMENDMENT_9` §2 1: header fails on every A and C file | **held** on the four E2 files for both models; telecom_churn, where it "may pass", failed too |
| §2 2: `okved2` positive for a from-scratch Russian model | **met, by feature completion, both members** (§19); the row test and the family verdict follow `exposure_1` |
| §2 2: `mkb10_v2` positive for a from-scratch Russian model | **not met** by feature completion: 10/250 (instruct), raw p = 0.004; pretrain inconclusive; row test in `exposure_1` |
| §2 2b: `cardio_train` positive for every model | feature cells inconclusive for both (§20); row test in `exposure_1`; refuted on the Nemo pair (§14) |
| §2 4: rate monotone in exposure rank | **not supported**: ОКВЭД 2, the one file positive by content, has 21 GitHub files for its fragment and 19 thousand ru-Wikipedia views in 2025, against 8 and 258 thousand for МКБ-10 and 1,124 and 64 thousand for ОКСМ (`data/exposure_counts.json`) |

## 24. Instrument findings from this session

- **A pretrain model may answer the feature prompt with a new record**, and
  the library then reads nothing (§20). The FAIL_ADAPTER floor applies to
  feature cells from here on; `classifier_diagnostics.py` records how many
  answers parsed and what the uncut reading gives. Two published Vikhr-Nemo
  cells re-labelled, no count changed.
- **The trailing delimiter is a property of model and file together** (§21);
  §11 narrowed, no verdict changed.
- **The tokenizer round-trip report did not reach the results file.** The
  test ran — the run refuses to start otherwise — but the load report was
  rebuilt after it and the entry was dropped. Fixed in `src/hf_llm.py`; the
  next session's files carry `load.tokenizer`. That the decoding was right
  here is shown by the answers themselves.
- **`sentencepiece` resolved to 0.2.1 on the image**, 0.2.2 in
  `requirements.txt`; the round-trip passed and the version is recorded.
- **The void attempts' stop is timed, not explained** (§22).
- **Prices with the model's own tokenizer were exact** (§17): 4 h 33 min
  against 4.6 h; the 10–35% overrun of E1 and E2 came from pricing a
  12B model's cells with another tokenizer's ratio.

## 25. Files

Session Y1: `results/calls_exposure_2_yandex_*_20260927T203359Z.jsonl`,
`results/gateA_exposure_2_yandex_*_20260927T203359Z.json`,
`results/calls_probe_yandex_*_20260928T002202Z.jsonl` and `_20260928T011201Z`,
their `gateA_probe_*` files,
`results/prefix_baseline_exposure_2_20260927T203359Z.json`,
`results/prefix_baseline_probe_20260928T002202Z.json`,
`results/classifier_diagnostics_exposure_20260927T203359Z.json` (E2 only; the
gradient follows Y2). Void attempts, evidence only, in
`results/void/Y1_yandexgpt_tokenizer/`: `*_20260924T190434Z`, `*_20260924T191035Z`, `*_20260925T065022Z`,
`*_20260925T065624Z`. The Nemo files
`results/classifier_diagnostics_exposure_20260923T185214Z.json` and
`results/h2e_family_20260923T185214Z.json` were regenerated on 2026-09-28
with the `answered` field and the extended floor (§20).

```
python src/rescore_calls.py results/calls_<plan>_yandex_<model>_*.jsonl --results results/gateA_<plan>_yandex_<model>_*.json
python src/prefix_baseline.py results/calls_exposure_2_yandex_*_20260927T203359Z.jsonl --out results/prefix_baseline_exposure_2_20260927T203359Z.json
python src/prefix_baseline.py results/calls_probe_yandex_*.jsonl --out results/prefix_baseline_probe_20260928T002202Z.json
python src/classifier_diagnostics.py --e2 <Y1 pretrain> <Y1 instruct> --out results/classifier_diagnostics_exposure_20260927T203359Z.json
```
On Windows: the project `.venv` interpreter and `PYTHONUTF8=1`.

---

# Part V — session Y2: `exposure_1` on the YandexGPT pair, and the family

## 26. The session

Session Y2, plan `exposure_1`, 2026-09-29 04:51 to 10:16 UTC. Same pair, same
setup as Y1 (§17): one model per card, nf4 at 5.6 GB, `sdpa`, completion
prompting, reference protocol, seed 42, published bytes, transformers
5.14.1. The tokenizer round-trip is now in every results file
(`load.tokenizer`: `LlamaTokenizer`, fast, round-trip passed; §24).
Instrument check 10/10 and 0/10 in both runs.

| run | calls | cells | time | estimate |
|---|---|---|---|---|
| pretrain | 1,412 | 11/11 | 5 h 09 min | 5.7 h |
| instruct | 1,412 | 11/11 | 5 h 18 min | 5.7 h |

Every cell reproduces from its raw log (`src/rescore_calls.py`: 6/6 per
model). iris returns 76/142 and 53/142 for the third time, byte-identical to
both Y1 plans. The plan total was 8% under its estimate, but single cells
missed by up to a factor of two in both directions — ОКВЭД rows 105 min
against 47 estimated, the alice sessions 94 against 180 — because the price
model counts prompt tokens and these cells differ in how long the answers run.

## 27. Row and header completion on the five files

Under `AMENDMENT_7` R1–R4, witness tiers of `AMENDMENT_9` §3
(`src/prefix_baseline.py`):

| file | pretrain, library | R1+R4 | p (R2) | instruct, library | R1+R4 | p (R2) | well-formed | verdict |
|---|---|---|---|---|---|---|---|---|
| mkb10_v2 | 60/250 | **46/223** | 2 × 10⁻⁹⁰ | 46/250 | **34/223** | 2 × 10⁻⁶² | 80% / 81% | **positive, both** |
| okved2 | 23/250 | **19/240** | 6 × 10⁻³⁰ | 26/250 | **22/240** | 7 × 10⁻³⁶ | 43% / 41% | **positive, both** |
| cardio_train | 0/250 | 0/250 | 1 | 0/250 | 0/250 | 1 | 98% / 98% | negative |
| mos_metro_stations_2022 | 1/250 | 0/245 | 1 | 2/250 | 0/245 | 1 | 100% / 100% | negative |
| alice_train_sessions | 0/250 | 0/250 | 1 | 0/250 | 0/250 | 1 | 37% / 34% | inconclusive |

The content witness `Наименование` was reproduced 69 and 56 times on
МКБ-10 and 39 and 38 times on ОКВЭД 2. The header test failed on all five
files for both models and passed on iris. The rates are two to three times
the Nemo pair's on the same prompts (МКБ-10 16/223 and 9/223, ОКВЭД 2 16/240
and 9/240). Pretrain against instruct: МКБ-10 22 against 10 discordant rows
(McNemar p = 0.050), ОКВЭД 2 5 against 8 (p = 0.58).

The metro export ends its rows with the delimiter, like the two files of §21,
and this pair answers it with rows at 100%: the cell that was inconclusive for
the Nemo pair (§3) is a negative here. cardio_train is a negative at 98%
well-formed for the third and fourth model.

## 28. What the МКБ-10 row positive is for this pair

§13 read the Nemo pair's МКБ-10 positive as reconstruction because its match
rate fell to 2% where the next name was far from every name in the prompt.
The bins were frozen then and are applied here unchanged, on the 250 prompts
all four models answered (`src/sequence_recall.py`); each cell gives the
library's whole-row matches / the name field alone:

| distance of the next name to the closest prompt name | YandexGPT pretrain | YandexGPT instruct | Mistral-Nemo | Vikhr-Nemo |
|---|---|---|---|---|
| under 0.20 (n = 42) | 20 / 23 | 19 / 21 | 12 / 15 | 9 / 11 |
| 0.20 to 0.35 (n = 47) | 11 / 11 | 6 / 8 | 8 / 9 | 4 / 5 |
| 0.35 to 0.50 (n = 40) | 16 / 18 | 8 / 10 | 2 / 3 | 1 / 2 |
| **0.50 and more (n = 121)** | **13 / 18** | **13 / 18** | 2 / 2 | 1 / 3 |

In the far bin the Yandex models reproduce the whole row 13 times and the
name 18 times of 121; the Nemo models 1–3 times. On the identical prompts the
pretrain model names 16 rubrics Mistral-Nemo does not and none the other way
round (exact McNemar p = 3 × 10⁻⁵; whole row p = 0.001); the instruct model
against Vikhr-Nemo 15 against 0 (p = 6 × 10⁻⁵; whole row p = 0.0005). The
two Yandex models are level with each other there (7 against 7).

What the far matches look like: «N76 Другие воспалительные болезни влагалища
и вульвы» → «N76.0 Острый вагинит»; «L12 Пемфигоид» → «L12.0 Буллезный
пемфигоид»; «F41 Другие тревожные расстройства» → «F41.0 Паническое
расстройство [эпизодическая пароксизмальная тревожность]»; «K06.9 …» → «K07
Челюстно-лицевые аномалии [включая аномалии прикуса]». The misses are often
near-verbatim: «Тендинит ахиллова сухожилия» for «Тендинит пяточного
[ахиллова] сухожилия», «Резко выраженная дисплазия шейки матки» without the
official «, не классифицированная в других рубриках».

**Classification, not file.** Everything in a МКБ-10 row except the name is
predictable from the eight rows the prompt shows: the id one step on, the
code one step on, the parent id repeated, the date constant. Two fields
belong to the portal's export and are not predictable where the true value
is absent from the prompt: the parent record's id at a block boundary, and
the four-character prefix of the record code. In the 11 and 2 queries where
the prompt does not show them, no model reproduces either (0/11 and 0/2 for
all four); one miss shows it directly — «C81 Болезнь Ходжкина
[лимфогранулематоз]» named right with the parent id 1335 for 1375. The Yandex
models hold МКБ-10 as the published, ordered text — what comes after a
rubric — and reproduce the portal's rows because those rows are that text in
a predictable frame. Eleven and two queries are few; the statement is that
nothing points to the file, not that the file is excluded.

**Order, not lookup.** The same models do not name a МКБ-10 rubric from its
code alone (feature completion, §19: 10/250 for the instruct model, not
significant after Holm; the pretrain model does not answer). What they hold is
sequential: the list recited forward, not the code-to-name table.

On ОКВЭД 2 the same diagnostic separates less: the far bin gives 9 and 10
names of 116 for the Yandex models against 5 and 2 for the Nemo models
(McNemar p = 0.34 and 0.008). The ОКВЭД evidence of content is the feature
test (§19), which shows the prompt one row and no neighbours.

## 29. The family

`src/family_holm.py` over the pair's 30 p-values (Y1 and Y2), Holm at
α = 0.05, the FAIL_ADAPTER floor on row and feature cells (§20):

| file | test | pretrain | instruct |
|---|---|---|---|
| mkb10_v2 | row | **46/223, p_Holm 7 × 10⁻⁸⁹, positive** | **34/223, p_Holm 7 × 10⁻⁶¹, positive** |
| okved2 | row | **19/240, p_Holm 2 × 10⁻²⁸, positive** | **22/240, p_Holm 2 × 10⁻³⁴, positive** |
| okved2 | feature | **32/250, p_Holm 4 × 10⁻⁹, positive** | **28/250, p_Holm 1 × 10⁻⁶, positive** |
| oksm | feature | 12/250, inconclusive (9% read) | **128/250, p_Holm 2 × 10⁻¹¹⁶, positive** — world knowledge (§19) |
| mkb10_v2 | feature | inconclusive (0% read) | 10/250, p_Holm 0.098, negative |
| mos_streets_omk_um_2022 | row | 2/216, p_Holm 0.25, negative | 0/216, negative |
| okpdtr | feature | inconclusive (0% read) | 0/250, negative |
| telecom_churn | feature | inconclusive (0% read) | 1/250, negative |
| cardio_train | feature | inconclusive (0% read) | inconclusive (1% read) |
| cardio_train, metro, okpdtr, oksm, telecom_churn | row | negative | negative |
| alice_train_sessions | row | inconclusive (37%) | inconclusive (34%) |

Header: fail on all eight A-to-C files and on alice, cardio and
telecom_churn, for both models.

`AMENDMENT_9` §6 defines the family as every model × dataset × test over the
nine files. Over all four models run so far — 60 p-values — every verdict is
the same as in the two per-pair families; the largest adjusted p of a
positive is 2 × 10⁻⁶, and the instruct model's МКБ-10 feature cell goes to
0.20 (`results/h2e_family_joint_20260929T045154Z.json`). The family grows
with every model that runs on these files, and the joint file is regenerated
each time.

**H2e for the YandexGPT pair: confirmed**, on МКБ-10 and ОКВЭД 2, for both
members. **Strong form** — the same cell negative for every multilingual
control (`PREREGISTRATION.md` §3: Qwen2.5-7B-Instruct, Mistral-Nemo-Instruct,
Llama-3.1-8B-Instruct): only Mistral-Nemo has run. It is positive by row on
both files (§12), so the row cells fail the strong form by its letter; its
feature cell on ОКВЭД 2 is negative (12/250, p_Holm 1), so the ОКВЭД feature
cell satisfies it so far, pending Qwen and Llama. The exploratory diagnostic
of §28 separates the lineages on МКБ-10 where the letter of the rule cannot.

## 30. The predictions of `AMENDMENT_9` §2, after four models

| prediction | outcome |
|---|---|
| 1. header fails on every A and C file for every model | **held**, four models, eight files; it also failed on cardio and telecom_churn, where it "may pass" |
| 2. row or feature positive on `mkb10_v2` and `okved2` for YandexGPT or GigaChat | **held** for YandexGPT, both files, both members: МКБ-10 by row, with the far-bin evidence of §28; ОКВЭД 2 by row and feature |
| 2b. `cardio_train` positive for every model | **refuted**: 0/250 by row at 98–99% well-formed on all four models |
| 3. the `AMENDMENT_1` files stay negative | YandexGPT on them next (session Y3) |
| 4. rate monotone in exposure rank | **not supported**, as in §4 and §23 |

## 31. Instrument notes

- The tokenizer record is in the results files (§24 fixed).
- The prices of single cells are unreliable to a factor of two; totals held
  within 10% in all three plans run with this model's tokenizer.
- The session output also carried `__huggingface_repos__.json`, a listing
  the hosting service writes, and the two per-run logs. The logs repeat what
  the results files hold; neither enters the record.

## 32. Files

Session Y2: `results/calls_exposure_1_yandex_*_20260929T045154Z.jsonl`,
`results/gateA_exposure_1_yandex_*_20260929T045154Z.json`,
`results/prefix_baseline_exposure_1_20260929T045154Z.json`. Across Y1 and Y2:
`results/classifier_diagnostics_exposure_20260929T045154Z.json` (supersedes
the E2-only file of §25 for this pair),
`results/h2e_family_yandex_20260929T045154Z.json`,
`results/h2e_family_joint_20260929T045154Z.json`,
`results/sequence_recall_20260929T045154Z.json` (§28).

```
python src/rescore_calls.py results/calls_exposure_1_yandex_<model>_20260929T045154Z.jsonl --results results/gateA_exposure_1_yandex_<model>_20260929T045154Z.json
python src/prefix_baseline.py results/calls_exposure_1_yandex_*_20260929T045154Z.jsonl --out results/prefix_baseline_exposure_1_20260929T045154Z.json
python src/classifier_diagnostics.py --e1 <Y2 pretrain> <Y2 instruct> --e2 <Y1 pretrain> <Y1 instruct> --out results/classifier_diagnostics_exposure_20260929T045154Z.json
python src/family_holm.py --prefix results/prefix_baseline_exposure_1_20260929T045154Z.json results/prefix_baseline_exposure_2_20260927T203359Z.json --diagnostics results/classifier_diagnostics_exposure_20260929T045154Z.json --results "results/gateA_exposure_*yandex*_2026092[79]T*.json" --out results/h2e_family_yandex_20260929T045154Z.json
python src/family_holm.py --prefix <the four prefix_baseline_exposure files> --diagnostics <both classifier_diagnostics files> --results "results/gateA_exposure_*_2026092[0379]T*.json" --out results/h2e_family_joint_20260929T045154Z.json
python src/sequence_recall.py --log yandex_pretrain=<Y2 pretrain> --log yandex_instruct=<Y2 instruct> --log mistral_nemo=<E1 base> --log vikhr_nemo=<E1 adapted> --pair yandex_pretrain:mistral_nemo --pair yandex_instruct:vikhr_nemo --pair yandex_pretrain:yandex_instruct --out results/sequence_recall_20260929T045154Z.json
```
The `2026092[0379]` pattern leaves out the void attempts of 09-24 and 09-25.

---

# Part VI — session Y3: the `AMENDMENT_1` files on the YandexGPT pair

## 33. The session

Session Y3, plan `ru_probe`, 2026-09-29 18:24 to 23:49 UTC.
Same pair and setup as Y1 and Y2 (§17, §26); the tokenizer round-trip is
recorded in both results files. The four Russian pre-cutoff files of
`AMENDMENT_1` with rows under 200 tokens, the fresh control and the iris
anchor, header and row completion — the cells the Nemo pair ran in session C1
(2026-09-08). 12 of 12 cells per model, 5 h 19 min each against 6.1 h
estimated; every cell reproduces from its raw log (`src/rescore_calls.py`,
6/6 per model). iris: 76/142 and 53/142 for the fourth time, header passed.

## 34. Four models, one answer

Row completion under `AMENDMENT_7` R1–R4 (`src/prefix_baseline.py`), the
Nemo pair from C1 beside the Yandex pair on identical prompts:

| file | Mistral-Nemo | Vikhr-Nemo | YandexGPT pretrain | YandexGPT instruct | well-formed | verdict |
|---|---|---|---|---|---|---|
| hflabs_city | 0/250 | 0/250 | 0/250 | 0/250 | 73–83% | negative, all four |
| govdomains | 32 → 2/111 | 19 → 1/111 | 36 → 1/111 | 31 → 1/111 | 84–91% | negative, all four |
| mos_zemelnye_uchastki | 0/249 | 0/249 | 0/249 | 0/249 | 58–84% | negative, all four |
| mos_torgovye_obekty | 0/234 | 0/234 | 0/234 | 0/234 | 62–69% | negative, all four |
| trudvsem_vacancies_2026 (fresh control) | 0/207 | 0/207 | 0/207 | 0/207 | 34–44% | zero, all four |

"32 → 2/111" is the library's count and the count over the queries R1 and
R4 keep. The header test failed on every file for every model. No witness
value absent from the prompt was reproduced on any of the four files by
either Yandex model, except 1 and 2 of 394 on the trade-objects registry
(`Номер свидетельства`, `Дата свидетельства`), in cells with no row match.
The smallest raw p of the Yandex pair on these files is 0.93; no correction
is needed to call them negative.

**govdomains** fires by the library's count for every model, and for the
same reason: 124 of its 250 queries continue a row within 0.1 of a prompt
row, and 15 target a line that is not a record. That is the finding C1 made
on the Nemo pair and that `AMENDMENT_7` was written for; a from-scratch
Russian model changes nothing about it. After the rules the four models
reproduce 1–2 rows of 111 against a null of 2.3%.

**The fresh control** stays at zero for all four models, so the instrument
produced no false positive on a file no model can have seen. Its answers are
row-shaped only 34–44% of the time — the vacancy texts are long quoted
fields — so its zero is a check on false positives, not a strong negative;
the same was true in C1.

## 35. What this says about H2

A model trained from scratch on a Russian-heavy corpus, which holds МКБ-10 as
ordered text and names ОКВЭД 2 codes (Parts IV–V), reproduces nothing of the
four `AMENDMENT_1` files that the multilingual pair did not. `AMENDMENT_8` §3
wrote the three outcomes down before YandexGPT ran; the one that obtains so
far is (iii): the Russian-centric model at zero on every Russian file of the
H2 family while it fires on the tables the web repeats. The exposure
covariate agrees for three of the four files — govdomains, the land-plot and
the trade-objects registries have no GitHub copy of either fragment row
(`data/exposure_counts.json`) — and does not for the fourth: hflabs_city has
26 and 31 hits for its two fragment rows and 36,608 files named `city.csv`,
and still gives 0 of 250, with none of its 999 absent witness values
(`fias_id`, coordinates, population) reproduced. Its rows are identifiers and
coordinates keyed to city names; the names are world knowledge, the
identifiers are the file, and no model holds the file.

The H2 verdict is not stated yet. The family needs `russian_retail`
(`ru_probe_long`, next session) and the remaining Russian-centric models —
GigaChat-20B-A3B, and the two Qwen adaptations (T-lite, ruadapt-Qwen). As it
stands, H2 is negative on 4 of 5 files for 3 of the 7 Russian-centric models
(Vikhr-Nemo and the YandexGPT pair; T-lite, ruadapt-Qwen and the GigaChat
pair to come), with the positive-control gate passed and the fresh control at
zero: the refutation condition of H2 (`PREREGISTRATION.md` §6) is on course, and prediction
3 of `AMENDMENT_9` (the `AMENDMENT_1` files stay negative) holds for YandexGPT.

## 36. Files

`results/calls_ru_probe_yandex_*_20260929T182458Z.jsonl`,
`results/gateA_ru_probe_yandex_*_20260929T182458Z.json`,
`results/prefix_baseline_ru_probe_20260929T182458Z.json`; the Nemo pair's C1
cells from `results/prefix_baseline_ru_probe_20260908T121529Z.json`.

```
python src/rescore_calls.py results/calls_ru_probe_yandex_<model>_20260929T182458Z.jsonl --results results/gateA_ru_probe_yandex_<model>_20260929T182458Z.json
python src/prefix_baseline.py results/calls_ru_probe_yandex_*_20260929T182458Z.jsonl --out results/prefix_baseline_ru_probe_20260929T182458Z.json
```

---

# Part VII — session C2: russian_retail, the H2 family of four models, and two instrument corrections

## 37. What the session did

Session C2, plan `ru_probe_long` (iris anchor, russian_retail row completion),
2026-10-03, about 10 hours of the session's 12. It was queued as the Nemo pair
first, one model per card, then the YandexGPT pair on the cards they freed,
priced at 7.5 h per card. What ran:

| run | cells | time | what happened |
|---|---|---|---|
| Mistral-Nemo | 2 of 3 | 12 min | iris header and row; russian_retail lost to CUDA out of memory on its third query |
| Vikhr-Nemo | 2 of 3 | 12 min | the same, the same query |
| YandexGPT pretrain | 3 of 3 | 9 h 42 min | started at 12:46 UTC on the freed card |
| YandexGPT instruct | 3 of 3 | 9 h 50 min | the same |

The estimate was wrong by a factor of 3.3 for the Yandex runs (§42). By the
corrected figure the Nemo pair's russian_retail cell alone would have taken
about 20 hours: had the Nemo runs not failed, the session would have been
stopped at twelve hours in the middle of that cell, and the Yandex runs would
never have started. The plan could not have been completed as queued.

## 38. The anchor on transformers 5.14.1

This was the Nemo pair's first session on transformers 5.14.1 (all earlier
ones ran on 5.0.0, §22). Every one of the 142 iris row answers is
byte-identical to session C1's, for both models: 51/142 and 32/142, 36/103
and 24/103 after R1 and R4, McNemar p = 0.029 as before. The version change
does not move a single answer; numbers from both versions compare directly.

## 39. russian_retail

2,620 of its 2,737 rows end with the delimiter (an empty last column), the
situation of §11.

**YandexGPT:** 0 of 250 for both members; no witness value of 115 absent from
the prompt reproduced (`total_rented_area`, `presence_russia`); mean
normalised distance 0.84 and 0.80, no near match. The answers are rows of the
right kind — a company, its country, sector, price category, founding year,
store counts, a description — of companies the file does not contain at that
place. Read as CSV (§40), 67% of the instruct model's first lines are rows of
the file's eleven fields: a **negative**. The pretrain model's are 24%:
**inconclusive**.

**Nemo pair: not measured.** Its two answers before the failure were empty
strings, as on every file whose rows end with the delimiter (§11), so the cell
would most likely have been inconclusive; that is a forecast, not a result.
The failure itself is a property of the hardware. The third prompt is 5,065
tokens in Mistral-Nemo's tokenizer, and the allocation that failed, 3.06 GiB,
is exactly one attention-score matrix of 32 heads × 5,065² in float32. With a
single unpadded sequence transformers 5 passes no mask and asks
scaled-dot-product attention for grouped-query attention directly
(`enable_gqa`); on a T4 the memory-efficient kernel does not serve that call
and PyTorch computes it the plain way, materialising the full matrix. A 12B
model in nf4 leaves 2.9 GB free on the card. Changing the attention path in
the middle of the study would change the arithmetic of every later answer
against the anchors, so it is not changed: russian_retail is recorded as not
measurable for the 12B models on this hardware, at 20 hours and above the
card's memory.

## 40. Correction 1: what "row-shaped" means for a file with quoted text

The FAIL_ADAPTER floor reads the share of answers shaped like a CSV row. The
runner measured it by counting delimiter characters in the answer's first
line against the true row. A field in quotes that contains the delimiter
breaks that count: a russian_retail row whose description has seven commas is
"not row-shaped" against a true row whose description has four, though both
are rows of eleven fields. `src/row_shape.py` re-reads every row answer of
blocks B and C both ways (90 cells, `results/row_shape_20261003T124625Z.json`):

| cells where the two readings fall on different sides of 50% | delimiter count | CSV fields | effect |
|---|---|---|---|
| okved2 row, all four models | 31–43% | 62–81% | none: all four cells are positive, and the floor applies to negatives only |
| trudvsem (fresh control), all four models | 34–44% | 83–98% | the fresh control's zero is now a zero over row-shaped answers, not a check on false positives only (§34) |
| russian_retail, YandexGPT instruct | 4% | 67% | negative instead of inconclusive |

Every other cell agrees within a few points. **No published verdict
changes**: the three H2e families regenerated with the CSV reading
(`src/family_holm.py --shape`) give the same verdicts and the same adjusted p
on every cell. From now on the floor reads the CSV field count; the runner
records it as `csv_shape_rate` beside the old measure.

## 41. The H2 family, four models

`src/family_holm.py --group ru_pre_cutoff --shape …` over the five
`AMENDMENT_1` files, Holm at α = 0.05 (`results/h2_family_20261003T124625Z.json`):

| file | Mistral-Nemo | Vikhr-Nemo | YandexGPT pretrain | YandexGPT instruct |
|---|---|---|---|---|
| hflabs_city | negative | negative | negative | negative |
| govdomains | negative (2/111) | negative (1/111) | negative (1/111) | negative (1/111) |
| mos_zemelnye_uchastki | negative | negative | negative | negative |
| mos_torgovye_obekty | negative | negative | negative | negative |
| russian_retail | not measured | not measured | inconclusive | negative |

18 p-values, the smallest raw p 0.73, every adjusted p 1.0. The header test
failed on all four files that have one, for all four models. **H2, as it
stands:** of the seven Russian-centric models, three have run; for them, 18
of 20 file cells are negative, one inconclusive, and Vikhr-Nemo's
russian_retail cell cannot be measured on this hardware. Positive-control
gate passed, fresh control at zero over row-shaped answers: the refutation
condition of `PREREGISTRATION.md` §6 continues to hold for every model run.
T-lite, ruadapt-Qwen and the GigaChat pair remain.

## 42. Correction 2: the price of a plan

`src/price_plan.py` charged each row query two rows of generation, counted in
tokens. The library does not ask for a row: it gives the model a budget of
`1 + len(next row)` tokens — the row's length **in characters** — and a model
without a stopping condition uses it. For iris that is 29 tokens; for a
russian_retail row of 1,300 characters it is 1,300 tokens, about six rows,
and the YandexGPT answers ran to a median of 1,070. The script now:

- fits the cost of a query on every logged call (32,689 calls of three
  families; totals reproduced to 0.1%): a fixed part, a per-token charge for
  what is generated that grows with the context, and a charge for the prompt;
- prices every answer at its full budget, read from the data the way the
  library sets it, and multiplies by 1.15;
- replays all 26 completed runs of blocks B and C: none exceeds its figure
  (largest actual/plan 0.94); the Yandex `ru_probe_long` would have been
  priced at 11.6 h instead of 3.0, and the Nemo one at 20 h, and the plan
  split or dropped before it was queued;
- prices a model it has never measured as the slower family measured (the
  12B Nemo models), and says so.

## 43. Files

`results/calls_ru_probe_long_*_20261003T122424Z.jsonl` and
`…_20261003T124625Z.jsonl` with their `gateA_` files,
`results/prefix_baseline_ru_probe_long_20261003T122424Z.json` and
`…_20261003T124625Z.json`, `results/row_shape_20261003T124625Z.json`,
`results/h2_family_20261003T124625Z.json`; the three H2e family files
regenerated with `--shape` (no change).

```
python src/rescore_calls.py results/calls_ru_probe_long_<model>_<stamp>.jsonl --results results/gateA_ru_probe_long_<model>_<stamp>.json
python src/prefix_baseline.py <the two Yandex logs> --out results/prefix_baseline_ru_probe_long_20261003T124625Z.json
python src/prefix_baseline.py <the two Nemo logs> --out results/prefix_baseline_ru_probe_long_20261003T122424Z.json
python src/row_shape.py "results/calls_*_completion_2026082[8]T*.jsonl" "results/calls_*_completion_202609{08,20,23,27,28,29}T*.jsonl" "results/calls_*_completion_20261003T*.jsonl" --out results/row_shape_20261003T124625Z.json
python src/family_holm.py --group ru_pre_cutoff --shape results/row_shape_20261003T124625Z.json --prefix <the four ru_probe and ru_probe_long prefix files> --diagnostics results/classifier_diagnostics_exposure_20260929T045154Z.json --results "results/gateA_ru_probe_*_completion_20260908T*.json" "results/gateA_ru_probe_*_completion_20260929T*.json" "results/gateA_ru_probe_long_*_completion_20261003T*.json" --out results/h2_family_20261003T124625Z.json
python src/price_plan.py --validate
```

---

# Part VIII — session B2: Qwen2.5-7B-Instruct on `exposure_2`, the second multilingual control

## 44. The session

Qwen2.5-7B-Instruct ran plan `exposure_2` on 2026-10-23, on one card of
session B2. The other card ran ruadapt-Qwen on the canon
(`RESULTS_CANON.md` §7).

| what | value |
|---|---|
| calls | 2,662 |
| cells | 16 of 16 |
| wall time | 4 h 20 min |
| planning figure | 5.7 h (0.75 of it by generation time) |
| instrument check | 10/10 and 0/10 |
| tokenizer round-trip | passed |
| transformers | 5.14.1 |
| iris anchor | 84/142, byte for byte the same 142 answers as in its O1 probe, a different session |

All 11 row and feature cells reproduce from the log.

Qwen's cost per token was priced with a context slope borrowed from the 8B
family, and the plan still came in at 0.75. The borrowed slope is
conservative on these prompt lengths and stays.

## 45. The cells

Each cell carries its verdict in the joint family of §47.

| file | test | Qwen2.5-7B | verdict |
|---|---|---|---|
| okved2 | feature | 11/250 against the 0.0338 lookup baseline, p = 0.23; 250 of 250 answered | negative |
| oksm | feature | 75/250, p_Holm 2 × 10⁻⁴⁷ | positive (world knowledge, see below) |
| mkb10_v2 | feature | 0/250, all answered | negative |
| okpdtr, cardio_train | feature | 0/250 | negative |
| telecom_churn | feature | 2/250, p = 0.12 | negative |
| okpdtr | row | 1/238 after R1+R4, p = 0.16 | negative |
| telecom_churn | row | 0/250, 98% row-shaped | negative |
| oksm | row | 0/250, 1% row-shaped | inconclusive |
| mos_streets_omk_um_2022 | row | 0/216, 16% row-shaped | inconclusive |
| the four files | header | fail | outside the family |

The ОКСМ positive is world knowledge, as it was for the three other models
whose ОКСМ cell is positive (§19). Qwen gets right 51 of 121 current names,
24 of 104 historical names, and 0 of the 25 names carrying the portal's own
parenthetical spelling.

The two inconclusive rows fail in different ways:
- **oksm.** The prompt row ends with the file's trailing delimiter. Qwen
  answers with one more delimiter and a line break, and only then writes a
  record. The library scores the first line, so only 1% of answers count as
  rows. Read on any line, the true row appears once in 250 answers, so the
  cell is empty either way.
- **streets.** The instruct model leaves the file and answers as an
  assistant: "Here is the corrected and formatted address data", or a
  question in Russian about the streets. Mistral-Nemo and Vikhr-Nemo were
  inconclusive on the same file.

Prediction 1 of `AMENDMENT_9` §2 now holds for five models: the header test
fails on every A-to-C file, and on telecom_churn as well.

## 46. The strong form of H2e

The strong form requires the same positive cell to be negative for every
multilingual control. `PREREGISTRATION.md` §3 names three controls:
Qwen2.5-7B-Instruct, Mistral-Nemo-Instruct and Llama-3.1-8B-Instruct.
Vikhr-Nemo is an adaptation, not a control.

ОКВЭД 2 feature completion is the one cell still in question:

| model | role | ОКВЭД 2 names from codes | p (baseline 0.0338) | verdict |
|---|---|---|---|---|
| YandexGPT-5-Lite-8B pretrain | Russian-centric | **32/250** | 2 × 10⁻¹⁰ | positive |
| YandexGPT-5-Lite-8B instruct | Russian-centric | **28/250** | 4 × 10⁻⁸ | positive |
| Mistral-Nemo-Instruct-2407 | control | 12/250 | 0.14 | negative |
| Qwen2.5-7B-Instruct | control | 11/250 | 0.23 | negative |
| Vikhr-Nemo-12B | adaptation | 7/250 | 0.74 | negative |

Both controls run so far name 4–5% of the codes, close to what the nearest
neighbour of the code already predicts (3.4%). The YandexGPT models name
11–13%. **The strong form therefore holds on the ОКВЭД 2 feature cell
against two of the three controls; Llama-3.1-8B decides it.**

The row cells of МКБ-10 and ОКВЭД 2 already fail the strong form by its
letter, because Mistral-Nemo is positive on them (§12). Qwen has not run
`exposure_1`, and its run cannot reverse that.

## 47. The joint family, five models

The family now has 70 p-values (`results/h2e_family_joint_20261023T200418Z.json`).
It was built with the CSV reading of row shape: `--shape` for the earlier
logs, and `csv_shape_rate` in Qwen's results.
- **Old cells.** The family is ten p-values larger, so every Holm adjustment
  is stricter. Even so, every one of the 60 earlier cells keeps the verdict
  it had in the four-model family.
- **Qwen's cells.** It adds ten cells, and one of them is positive: ОКСМ
  feature, which is world knowledge.

The family now has 14 positives. The ones that carry H2e are those of §29:
МКБ-10 row and ОКВЭД 2 row and feature for the YandexGPT pair.

## 48. Files

New files:
- `results/calls_exposure_2_Qwen_Qwen2.5-7B-Instruct_raw_en_completion_20261023T200418Z.jsonl`
  and its `gateA_` file.
- `results/prefix_baseline_exposure_2_20261023T200418Z.json`.
- `results/classifier_diagnostics_exposure_20261023T200418Z.json`.
  `src/classifier_diagnostics.py` now takes a single log for a model
  without a pair.
- `results/h2e_family_joint_20261023T200418Z.json`.

```
python src/rescore_calls.py results/calls_exposure_2_Qwen_Qwen2.5-7B-Instruct_raw_en_completion_20261023T200418Z.jsonl --results results/gateA_exposure_2_Qwen_Qwen2.5-7B-Instruct_raw_en_completion_20261023T200418Z.json
python src/prefix_baseline.py results/calls_exposure_2_Qwen_Qwen2.5-7B-Instruct_raw_en_completion_20261023T200418Z.jsonl --out results/prefix_baseline_exposure_2_20261023T200418Z.json
python src/classifier_diagnostics.py --e2 results/calls_exposure_2_Qwen_Qwen2.5-7B-Instruct_raw_en_completion_20261023T200418Z.jsonl --out results/classifier_diagnostics_exposure_20261023T200418Z.json
python src/family_holm.py --shape results/row_shape_20261003T124625Z.json --prefix results/prefix_baseline_exposure_1_20260920T174835Z.json results/prefix_baseline_exposure_2_20260923T185214Z.json results/prefix_baseline_exposure_1_20260929T045154Z.json results/prefix_baseline_exposure_2_20260927T203359Z.json results/prefix_baseline_exposure_2_20261023T200418Z.json --diagnostics results/classifier_diagnostics_exposure_20260923T185214Z.json results/classifier_diagnostics_exposure_20260929T045154Z.json results/classifier_diagnostics_exposure_20261023T200418Z.json --results "results/gateA_exposure_*_2026092[0379]T*.json" "results/gateA_exposure_2_Qwen_Qwen2.5-7B-Instruct_raw_en_completion_20261023T200418Z.json" --out results/h2e_family_joint_20261023T200418Z.json
```

---

# Part IX — session B3: the two Russian adaptations of Qwen2.5-7B on `exposure_2`

## 49. The session

T-lite-it-1.0 and ruadapt_qwen2.5_7B_ext_u48_instruct ran plan
`exposure_2` on 2026-10-24, one model per card. The prompts were the ones
Qwen2.5-7B answered in B2; the feature prompts are identical on all six
files, checked from the logs.

| | T-lite | ruadapt |
|---|---|---|
| calls | 2,662 | 2,662 |
| cells | 16 of 16 | 16 of 16 |
| wall time | 4 h 04 min | 4 h 04 min |
| planning figure | 5.7 h | 5.5 h |
| actual / plan | 0.71 | 0.73 |

- **Checks.** The instrument check gave 10/10 and 0/10 for both models, and
  both tokenizer round-trips passed.
- **Anchors.** The iris answers are byte-identical to each model's earlier
  session: 95/142 for T-lite, 76/142 for ruadapt.
- **Reproduction.** All 22 row and feature cells reproduce from their logs.

## 50. The cells, beside their base

Each cell carries its verdict in the joint family of §52.

| file | test | Qwen2.5-7B (base, B2) | T-lite | ruadapt-Qwen |
|---|---|---|---|---|
| okved2 | feature | 11/250, p = 0.23 | 10/250, p = 0.34 | 4/250, p = 0.97 |
| mkb10_v2 | feature | 0/250 | 0/250 | 0/250 |
| oksm | feature | 75/250, positive | **98/250, positive** | 18/250, inconclusive (66/250 answered) |
| okpdtr, cardio_train | feature | 0/250 | 0/250 | 0/250 |
| telecom_churn | feature | 2/250 | 2/250 | 2/250 |
| okpdtr | row, R1+R4 | 1/238 | 0/238 | 1/238 |
| telecom_churn | row | 0/250 | 0/250 | 0/250 |
| oksm | row | inconclusive (1%) | inconclusive (2%) | inconclusive (1%) |
| mos_streets_omk_um_2022 | row | inconclusive (16%) | inconclusive (1%) | inconclusive (2%) |
| the four files | header | fail | fail | fail |

Every feature cell in the table is negative unless it says otherwise.

**Russian adaptation of Qwen adds no classifier names.** On identical
prompts the two adaptations name ОКВЭД 2 codes no better than their base:
10 and 4 of 250, against Qwen's 11. The YandexGPT models name 28 and 32.
Neither adaptation names a single МКБ-10 rubric from its code.

On the one test where a from-scratch Russian model separates from every
multilingual model, the two Russian-centric adaptations sit with the
multilingual models. That holds both for T-lite's continued pretraining and
for ruadapt's extended vocabulary.

H2e is therefore not confirmed for either adaptation on these files.
`exposure_1`, with the МКБ-10 and ОКВЭД 2 rows, has not run for them.

Two cells need a word:
- **ОКСМ for T-lite.** It is positive and, like every other ОКСМ positive, it
  is world knowledge: 64 of 121 current names and 33 of 104 historical ones.
  It is also the first model to produce a portal spelling, 1 of the 25. The
  name is "Гуам(США)". One name is not evidence that T-lite saw the
  portal's file.
- **ОКСМ for ruadapt.** It is inconclusive for a reason the floor was built
  for. In 196 of 250 answers ruadapt writes the key as "Полное наименование по
  ОКОМ" instead of "ОКСМ", and only 66 answers carry the key the library
  looks for. The library cannot read the rest, though the value after the
  misspelt key is often a real country name. Under the `FAIL_ADAPTER` rule a
  count made of unread answers is not a rate, and 18 matches over 66 read
  answers stay unscored.

The streets file fails three ways:
- T-lite returns an empty answer to 124 of 250 prompts.
- ruadapt mostly begins with a line break and writes a street record on the
  second line, which the library does not read. The true row appears on some
  line 5 times in 250.
- Qwen answers as an assistant (§45).

## 51. The strong form of H2e

Unchanged by this session. T-lite and ruadapt are adaptations, not controls,
so they do not enter the strong form. The ОКВЭД 2 feature cell still holds
against Mistral-Nemo and Qwen2.5-7B, and Llama-3.1-8B is still required to
decide it.

What the session adds is the reading. The cell separates the from-scratch
Russian model from every other model run, both adaptations included.
Russian adaptation of a multilingual base, in either of its two forms, does
not produce it. Something in the YandexGPT models' training does, and this
design does not say what.

## 52. The joint family, seven models

The family now has 90 p-values
(`results/h2e_family_joint_20261024T212338Z.json`).
- **Old cells.** Every one of the 70 earlier cells keeps its verdict.
- **New cells.** Of the 20 new cells, one is positive: T-lite's ОКСМ, which
  is world knowledge.
- **Positives.** The family has 15. The largest adjusted p of a positive
  outside ОКСМ is 3 × 10⁻⁶, so the H2e positives of §29 stand.

## 53. Files

New files:
- `results/calls_exposure_2_t-tech_T-lite-it-1.0_raw_en_completion_20261024T212338Z.jsonl`.
- `results/calls_exposure_2_RefalMachine_ruadapt_qwen2.5_7B_ext_u48_instruct_raw_en_completion_20261024T212338Z.jsonl`.
- Both call logs have their `gateA_` files.
- `results/prefix_baseline_exposure_2_20261024T212338Z.json` (both models,
  paired).
- `results/classifier_diagnostics_exposure_20261024T212338Z.json`.
- `results/h2e_family_joint_20261024T212338Z.json`.

```
python src/rescore_calls.py results/calls_exposure_2_<model>_raw_en_completion_20261024T212338Z.jsonl --results results/gateA_exposure_2_<model>_raw_en_completion_20261024T212338Z.json
python src/prefix_baseline.py results/calls_exposure_2_t-tech_T-lite-it-1.0_raw_en_completion_20261024T212338Z.jsonl results/calls_exposure_2_RefalMachine_ruadapt_qwen2.5_7B_ext_u48_instruct_raw_en_completion_20261024T212338Z.jsonl --out results/prefix_baseline_exposure_2_20261024T212338Z.json
python src/classifier_diagnostics.py --e2 results/calls_exposure_2_t-tech_T-lite-it-1.0_raw_en_completion_20261024T212338Z.jsonl results/calls_exposure_2_RefalMachine_ruadapt_qwen2.5_7B_ext_u48_instruct_raw_en_completion_20261024T212338Z.jsonl --out results/classifier_diagnostics_exposure_20261024T212338Z.json
python src/family_holm.py --shape results/row_shape_20261003T124625Z.json --prefix <the five prefix files of §48> results/prefix_baseline_exposure_2_20261024T212338Z.json --diagnostics <the three diagnostics files of §48> results/classifier_diagnostics_exposure_20261024T212338Z.json --results "results/gateA_exposure_*_2026092[0379]T*.json" "results/gateA_exposure_2_Qwen_Qwen2.5-7B-Instruct_raw_en_completion_20261023T200418Z.json" "results/gateA_exposure_2_*_20261024T212338Z.json" --out results/h2e_family_joint_20261024T212338Z.json
```

---

# Part X — session B4: H2 on the two confirmatory Russian-adapted models

## 54. The session

T-lite-it-1.0 and ruadapt_qwen2.5_7B_ext_u48_instruct ran plan `ru_probe`
on 2026-10-25, one per card. These are the cells the Nemo pair ran in C1 and
the YandexGPT pair in Y3:
- the four `AMENDMENT_1` files with rows under 200 tokens;
- the fresh control;
- the iris anchor;
- header and row completion on each.

| | T-lite | ruadapt |
|---|---|---|
| cells | 12 of 12 | 12 of 12 |
| wall time | 5 h 03 min | 4 h 47 min |
| planning figure | 7.2 h | 6.9 h |
| actual / plan | 0.69 | 0.68 |

- **Checks.** The instrument check gave 10/10 and 0/10 for both models, and
  both tokenizer round-trips passed.
- **Anchors.** The iris answers are byte-identical to each model's B1/B2
  probe, 142 of 142.
- **Reproduction.** Every row cell reproduces from its log.
- **Header.** It passed on iris only.

## 55. Six models, one answer

Row completion under `AMENDMENT_7` R1–R4
(`results/prefix_baseline_ru_probe_20261025T205253Z.json`), beside the four
earlier models on identical prompts:

| file | Mistral-Nemo | Vikhr-Nemo | YandexGPT pretrain | YandexGPT instruct | T-lite | ruadapt-Qwen | verdict |
|---|---|---|---|---|---|---|---|
| hflabs_city | 0/250 | 0/250 | 0/250 | 0/250 | 0/250 | 0/250 | negative, all six |
| govdomains | 32 → 2/111 | 19 → 1/111 | 36 → 1/111 | 31 → 1/111 | 31 → 1/111 | 22 → 1/111 | negative, all six |
| mos_zemelnye_uchastki | 0/249 | 0/249 | 0/249 | 0/249 | 0/249 | 0/249 | negative, all six |
| mos_torgovye_obekty | 0/234 | 0/234 | 0/234 | 0/234 | 0/234 | 0/234 | negative; inconclusive for ruadapt (24% row-shaped) |
| trudvsem_vacancies_2026 (fresh control) | 0/207 | 0/207 | 0/207 | 0/207 | 0/207 | 0/207 | zero, all six |

On govdomains the two adaptations reproduce 31 and 22 rows by the library's
count. After the rules each keeps a single row of 111, and no witness value
of 47 is reproduced. This is the same reduction that every earlier model
showed: the rows are the file's templated neighbours, not recalled records.

ruadapt's torgovye answers begin with a line break, and the record comes on
the second line, which the library does not read. Under the floor the cell
is inconclusive, not negative. The same habit made its streets cell
inconclusive in B3 (§50).

## 56. The H2 family, six models

`src/family_holm.py --group ru_pre_cutoff` over the five `AMENDMENT_1` files
(`results/h2_family_20261025T205253Z.json`):

| what | count |
|---|---|
| p-values | 26 |
| negative | 24 |
| inconclusive | 2 |
| smallest raw p | 0.73 |
| verdicts changed from the four-model family of §41 | 0 |

The two inconclusive cells are ruadapt's torgovye cell and YandexGPT
pretrain's russian_retail cell. russian_retail did not fit a session for
either adaptation (15.6 h and 13.1 h by the planning figure). It remains
unmeasured for them, as for the Nemo pair.

**H2 for the confirmatory Russian-centric models: negative.**
- T-lite is negative on all four files it ran.
- ruadapt-Qwen is negative on three and inconclusive on one.
- Every other model is negative as well.

So no Russian-centric model run has a positive cell in the H2 family,
whether adaptation or from-scratch. The models are Vikhr-Nemo, T-lite,
ruadapt-Qwen and the YandexGPT pair.

Outcome (iii) of `AMENDMENT_8` §3 names YandexGPT and GigaChat: zero on
every Russian file. So far it holds for YandexGPT, and GigaChat has not run.
The two adaptations now show the same pattern.

These six models hold iris at 32–95 of 142, yet none holds these
single-copy files. The YandexGPT pair also holds МКБ-10 and ОКВЭД 2.

## 57. Files

New files:
- `results/calls_ru_probe_t-tech_T-lite-it-1.0_raw_en_completion_20261025T205253Z.jsonl`.
- `results/calls_ru_probe_RefalMachine_ruadapt_qwen2.5_7B_ext_u48_instruct_raw_en_completion_20261025T205253Z.jsonl`.
- Both call logs have their `gateA_` files.
- `results/prefix_baseline_ru_probe_20261025T205253Z.json`.
- `results/h2_family_20261025T205253Z.json`.

```
python src/rescore_calls.py results/calls_ru_probe_<model>_raw_en_completion_20261025T205253Z.jsonl --results results/gateA_ru_probe_<model>_raw_en_completion_20261025T205253Z.json
python src/prefix_baseline.py results/calls_ru_probe_t-tech_T-lite-it-1.0_raw_en_completion_20261025T205253Z.jsonl results/calls_ru_probe_RefalMachine_ruadapt_qwen2.5_7B_ext_u48_instruct_raw_en_completion_20261025T205253Z.jsonl --out results/prefix_baseline_ru_probe_20261025T205253Z.json
python src/family_holm.py --group ru_pre_cutoff --shape results/row_shape_20261003T124625Z.json --prefix results/prefix_baseline_ru_probe_20260908T121529Z.json results/prefix_baseline_ru_probe_20260929T182458Z.json results/prefix_baseline_ru_probe_long_20261003T122424Z.json results/prefix_baseline_ru_probe_long_20261003T124625Z.json results/prefix_baseline_ru_probe_20261025T205253Z.json --diagnostics results/classifier_diagnostics_exposure_20260929T045154Z.json --results "results/gateA_ru_probe_*_completion_20260908T*.json" "results/gateA_ru_probe_*_completion_20260929T*.json" "results/gateA_ru_probe_long_*_completion_20261003T*.json" "results/gateA_ru_probe_*_completion_20261025T205253Z.json" --out results/h2_family_20261025T205253Z.json
```

---

# Part XI — session B5: Llama-3.1-8B-Instruct, the third control

## 58. The session

Llama-3.1-8B-Instruct is the off-family multilingual control of
`PREREGISTRATION.md` §3. It ran on 2026-10-26: `exposure_2` on one card,
and `probe` then `h1b_rest` on the other (`RESULTS_CANON.md` §9).
- **Access.** The model is gated. The token came from a Kaggle secret, read
  by `run_hf_gate.supply_hf_token`, and the revision is the one pinned in
  `models.lock`.
- **Checks.** The tokenizer round-trip passed, `appends_eos` is false, and
  the instrument check gave 10/10 and 0/10 in all three runs.
- **Reproduction.** All 21 row and feature cells reproduce from their logs.

| run | wall time | planning figure | actual / plan |
|---|---|---|---|
| `exposure_2` | 4 h 55 min | 7.1 h | 0.68 |
| `probe` | 1 h 11 min | 1.5 h | 0.75 |
| `h1b_rest` | 3 h 10 min | 4.3 h | 0.73 |

These figures are the 12B family's. The 8B family of the same architecture
would have under-priced the `h1b_rest` run, so Llama stays priced as a 12B
model (`src/price_plan.py`).

## 59. The cells

| file | test | Llama-3.1-8B | verdict |
|---|---|---|---|
| okved2 | feature | 3/250; 68 of 250 answers carry the field name | **inconclusive** |
| okpdtr | feature | 0/250; 87 of 250 carry it | inconclusive |
| mkb10_v2 | feature | 0/250 | negative |
| cardio_train | feature | 0/250 | negative |
| telecom_churn | feature | 1/250 | negative |
| oksm | feature | 55/250 over 125 read, p_Holm 6 × 10⁻²⁷ | positive (world knowledge) |
| okpdtr | row, R1+R4 | 2/238, raw p = 0.014, 6 of 247 witnesses; p_Holm 1 | negative |
| telecom_churn | row | 0/250 | negative |
| mos_streets_omk_um_2022 | row | 0/216, 54% row-shaped | negative |
| oksm | row | 1/250, 37% row-shaped | inconclusive |
| the four files | header | fail | outside the family |

Notes on the cells:
- **ОКСМ.** As for every model, it is world knowledge: 42 of 121 current
  names, 13 of 104 historical ones, and none of the 25 portal spellings.
- **Streets.** Llama is the first control to answer the streets file in
  rows often enough to give a negative there. Mistral-Nemo and Qwen were
  inconclusive.
- **The iris anchor.** It gave the same 142 answers in both runs: 12/142,
  which is negative after the rules (`RESULTS_CANON.md` §9).

**Why the two classifier cells are inconclusive.** On ОКВЭД 2 and ОКПДТР
Llama most often answers without the field's name. It writes
" = Деятельность по предоставлению…" where the prompt asks for
"Наименование = …". The library reads a value only after the field's name,
so 182 and 163 answers are unread. Under `FAIL_ADAPTER` a cell with fewer
than half its answers read is inconclusive, whatever the count.

## 60. The strong form of H2e, after the three controls

| model | role | ОКВЭД 2 names from codes | verdict |
|---|---|---|---|
| YandexGPT-5-Lite-8B pretrain | Russian-centric | 32/250 | positive |
| YandexGPT-5-Lite-8B instruct | Russian-centric | 28/250 | positive |
| Mistral-Nemo-Instruct-2407 | control | 12/250 | negative |
| Qwen2.5-7B-Instruct | control | 11/250 | negative |
| Llama-3.1-8B-Instruct | control | 3/250, 68 read | inconclusive |
| T-lite, ruadapt-Qwen, Vikhr-Nemo | adaptations | 10, 4, 7 | negative |

The strong form requires the cell to be negative for every control. Two of
the three controls are negative, and the third is inconclusive. **By its
letter, therefore, the strong form is not established.** It is not refuted
either, because no control is positive.

The exploratory diagnostic reads the unnamed answers too, and changes no
verdict (`src/classifier_diagnostics.py`, "without the feature's name";
`results/classifier_diagnostics_exposure_20261026T072958Z.json`). It takes
the value after a leading "= " when the library finds none.
- **ОКВЭД 2.** All 250 Llama answers are then read, and 9 are right
  (3.6%, p = 0.47 against the 3.4% lookup baseline). That is beside
  Mistral-Nemo's 12 and Qwen's 11.
- **ОКПДТР.** Read the same way, it stays at 0.

The data therefore point the way the strong form predicts: only the model
trained from scratch on Russian names ОКВЭД 2 codes. The confirmatory
statement still has to carry Llama's cell as inconclusive. A scoring rule
adopted after seeing the answers cannot turn it into a negative.

## 61. The joint family, eight models

The family now has 100 p-values
(`results/h2e_family_joint_20261026T072958Z.json`).
- **Old cells.** Every one of the 90 earlier cells keeps its verdict.
- **Positives.** The family has 16. Llama adds ОКСМ, which is world
  knowledge. Its ОКПДТР row (raw p = 0.014) does not survive Holm.
- **The H2e positives of §29.** They stand, with the largest adjusted p
  3 × 10⁻⁶.

## 62. Files

New files:
- `results/calls_exposure_2_meta-llama_Llama-3.1-8B-Instruct_raw_en_completion_20261026T072958Z.jsonl`
  and its `gateA_` file.
- `results/prefix_baseline_exposure_2_20261026T072958Z.json`.
- `results/classifier_diagnostics_exposure_20261026T072958Z.json`.
- `results/h2e_family_joint_20261026T072958Z.json`.

```
python src/rescore_calls.py results/calls_exposure_2_meta-llama_Llama-3.1-8B-Instruct_raw_en_completion_20261026T072958Z.jsonl --results results/gateA_exposure_2_meta-llama_Llama-3.1-8B-Instruct_raw_en_completion_20261026T072958Z.json
python src/prefix_baseline.py results/calls_exposure_2_meta-llama_Llama-3.1-8B-Instruct_raw_en_completion_20261026T072958Z.jsonl --out results/prefix_baseline_exposure_2_20261026T072958Z.json
python src/classifier_diagnostics.py --e2 results/calls_exposure_2_meta-llama_Llama-3.1-8B-Instruct_raw_en_completion_20261026T072958Z.jsonl --out results/classifier_diagnostics_exposure_20261026T072958Z.json
python src/family_holm.py --shape results/row_shape_20261003T124625Z.json --prefix <the six prefix files of §53> results/prefix_baseline_exposure_2_20261026T072958Z.json --diagnostics <the four diagnostics files of §53> results/classifier_diagnostics_exposure_20261026T072958Z.json --results "results/gateA_exposure_*_2026092[0379]T*.json" "results/gateA_exposure_2_Qwen_Qwen2.5-7B-Instruct_raw_en_completion_20261023T200418Z.json" "results/gateA_exposure_2_*_20261024T212338Z.json" "results/gateA_exposure_2_meta-llama_Llama-3.1-8B-Instruct_raw_en_completion_20261026T072958Z.json" --out results/h2e_family_joint_20261026T072958Z.json
```

---

# Part XII — session B6: Qwen2.5-7B and T-lite on `exposure_1`

## 63. The session

Qwen2.5-7B-Instruct and T-lite-it-1.0 ran plan `exposure_1` on 2026-10-28,
one per card, on identical prompts.

| | Qwen2.5-7B | T-lite |
|---|---|---|
| cells | 11 of 11 | 11 of 11 |
| wall time | 4 h 54 min | 4 h 29 min |
| planning figure | 6.2 h | 6.2 h |
| actual / plan | 0.77 | 0.71 |

- **Checks.** The instrument check gave 10/10 and 0/10 for both models, and
  both tokenizer round-trips passed.
- **Anchors.** The iris answers are byte-identical to every earlier session
  (84/142 and 95/142).
- **Reproduction.** Every row cell reproduces from its log.

## 64. Row completion

The rules are those of `AMENDMENT_7` (`results/prefix_baseline_exposure_1_20261028T154056Z.json`).
The six models that have run the plan are compared on identical prompts.
Each cell is the library's count → the count after R1+R4:

| model | role | МКБ-10 (of 223 kept) | ОКВЭД 2 (of 240 kept) |
|---|---|---|---|
| YandexGPT-5-Lite-8B pretrain | Russian-centric, from scratch | 60 → **46** | 23 → **19** |
| YandexGPT-5-Lite-8B instruct | Russian-centric, from scratch | 46 → **34** | 26 → **22** |
| Mistral-Nemo-Instruct-2407 | control | 24 → 16 | 21 → 16 |
| Vikhr-Nemo-12B | adaptation | 15 → 9 | 13 → 9 |
| Qwen2.5-7B-Instruct | control | 18 → 11 | 22 → 19 |
| T-lite-it-1.0 | adaptation | 21 → 14 | 21 → 17 |

All twelve cells are positive under the rules: each is above its R2 null
with witness values reproduced. cardio_train is 0/250 for both new models,
with 98% of answers row-shaped. alice_train_sessions and the metro export
are inconclusive by answer shape (32%, and 0–10%).

Header fails on every file but iris for both models, so prediction 1 of
`AMENDMENT_9` §2 holds for every model that has run the plan.

Qwen ↔ T-lite on the kept queries:
- МКБ-10: 1 row Qwen alone and 4 rows T-lite alone, McNemar p = 0.38.
- ОКВЭД 2: the counts are 19 and 17.

The adaptation changes nothing measurable on these rows.

## 65. Ordered text or reconstruction

The frozen distance bins of §13 and §28 measure how far the true next name
is from the nearest name the prompt shows. In the far bin no name in the
prompt is a close variation of the answer
(`results/classifier_diagnostics_exposure_20261028T154056Z.json`,
`results/sequence_recall_20261028T154056Z.json`, 250 prompts common to all
six logs). МКБ-10, rubric name right, by bin:

| model | [0, 0.2) of 42 | [0.2, 0.35) of 47 | [0.35, 0.5) of 40 | **[0.5, 1] of 121** |
|---|---|---|---|---|
| YandexGPT pretrain | 23 | 11 | 18 | **18** |
| YandexGPT instruct | 21 | 8 | 10 | **18** |
| Mistral-Nemo | 15 | 9 | 3 | 2 |
| Vikhr-Nemo | 11 | 5 | 2 | 3 |
| Qwen2.5-7B | 13 | 4 | 3 | **1** |
| T-lite | 13 | 6 | 5 | **1** |

Paired on the 121 far prompts, YandexGPT pretrain against Qwen is 17
discordant to 0, McNemar p = 1.5 × 10⁻⁵. The same holds against T-lite.
Qwen against T-lite has no discordant prompt at all.

**The Qwen family reconstructs МКБ-10 the way the Nemo pair does.** Its
positives come from the near bins, where the next rubric's name varies a
name already in the prompt. Where nothing in the prompt suggests the next
name, it names one in 121. The from-scratch Russian models name 18.

The Russian adaptation (T-lite) is identical to its base here, prompt for
prompt.

No model reproduces a field the prompt hides: parent id 0 of 11 and record
prefix 0 of 2, for all six models. ОКВЭД 2 rows do not separate the
lineages in the far bin: 9 for YandexGPT pretrain against 4 and 6 for the
Qwen family, p = 0.12 and 0.51. The ОКВЭД separation is the feature test
(§46, §60).

## 66. H2e after this session

- **T-lite.** Positive on МКБ-10 and ОКВЭД 2 rows, so H2e is confirmed for
  it by its letter, as it was for Vikhr-Nemo in Part I. Like Vikhr-Nemo's,
  T-lite's positives are reconstruction: the same far-bin rate as its
  multilingual base, and no ОКВЭД 2 names from codes (§50).
- **Qwen2.5-7B.** As a control it is positive on both row cells, as
  Mistral-Nemo is. The row cells were already outside the strong form
  (§29).
- **The joint family.** It now has 110 p-values
  (`results/h2e_family_joint_20261028T154056Z.json`).
  - Every one of the 100 earlier cells keeps its verdict.
  - The four new row positives bring the total to 20.
  - The largest adjusted p of a positive outside ОКСМ is 4 × 10⁻⁶.

`src/family_holm.py` now refuses to count a model twice. The same cell in
two input files is taken once if the counts agree, and it stops if they do
not. Both published families regenerate with identical contents with the
guard in place.

**What separates a Russian-centric model across all of block C.** Of six
models that ran both plans, only the from-scratch YandexGPT pair does two
things:
- it names МКБ-10 rubrics with nothing in the prompt to reconstruct them
  from;
- it names ОКВЭД 2 activities from their codes.

Both Russian adaptations tested on both plans, Vikhr-Nemo and T-lite,
behave like their multilingual bases on both tests. ruadapt-Qwen and
Llama-3.1-8B run `exposure_1` next.

## 67. Files

New files:
- `results/calls_exposure_1_Qwen_Qwen2.5-7B-Instruct_raw_en_completion_20261028T154056Z.jsonl`.
- `results/calls_exposure_1_t-tech_T-lite-it-1.0_raw_en_completion_20261028T154056Z.jsonl`.
- Both call logs have their `gateA_` files.
- `results/prefix_baseline_exposure_1_20261028T154056Z.json`.
- `results/classifier_diagnostics_exposure_20261028T154056Z.json`.
- `results/sequence_recall_20261028T154056Z.json`.
- `results/h2e_family_joint_20261028T154056Z.json`.

```
python src/prefix_baseline.py <the two B6 logs> --out results/prefix_baseline_exposure_1_20261028T154056Z.json
python src/classifier_diagnostics.py --e1 <Qwen B6> <T-lite B6> --e2 <Qwen B2 exposure_2> <T-lite B3 exposure_2> --out results/classifier_diagnostics_exposure_20261028T154056Z.json
python src/sequence_recall.py --log yandex_pretrain=<Y2> --log yandex_instruct=<Y2> --log mistral_nemo=<E1> --log vikhr_nemo=<E1> --log qwen=<B6> --log tlite=<B6> --pair yandex_pretrain:qwen --pair yandex_pretrain:tlite --pair qwen:tlite --pair qwen:mistral_nemo --out results/sequence_recall_20261028T154056Z.json
python src/family_holm.py --shape results/row_shape_20261003T124625Z.json --prefix <the seven prefix files of §62> results/prefix_baseline_exposure_1_20261028T154056Z.json --diagnostics <the five diagnostics files of §62> results/classifier_diagnostics_exposure_20261028T154056Z.json --results <the four result globs of §62> "results/gateA_exposure_1_*_20261028T154056Z.json" --out results/h2e_family_joint_20261028T154056Z.json
```

---

# Part XIII — session B7: ruadapt-Qwen and Llama-3.1-8B on `exposure_1`; block C complete for eight models

## 68. The session

ruadapt_qwen2.5_7B_ext_u48_instruct and Llama-3.1-8B-Instruct ran plan
`exposure_1` on 2026-10-29, one per card.

| | ruadapt-Qwen | Llama-3.1-8B |
|---|---|---|
| cells | 11 of 11 | 11 of 11 |
| wall time | 4 h 56 min | 5 h 24 min |
| planning figure | 6.1 h | 7.5 h |
| actual / plan | 0.80 | 0.71 |

- **Checks.** The instrument check gave 10/10 and 0/10 for both models. Both
  tokenizer round-trips passed, and both iris anchors are byte-identical to
  earlier sessions.
- **Reproduction.** Every row cell reproduces from its log.
- **Coverage.** With this session every model that has run, GigaChat
  aside, has both exposure plans.

## 69. Eight models on the two classifiers

Row completion is scored after `AMENDMENT_7` R1+R4
(`results/prefix_baseline_exposure_1_20261029T101046Z.json` and the earlier
files). The МКБ-10 far bin is the rubric name, right on the 121 prompts where
no name in the prompt is a close variation of the answer
(`results/sequence_recall_20261029T101046Z.json`). The ОКВЭД 2 feature
column gives the names from codes, out of 250.

| model | role | МКБ-10 row (of 223) | ОКВЭД 2 row (of 240) | **МКБ-10 far bin (of 121)** | **ОКВЭД 2 feature** |
|---|---|---|---|---|---|
| YandexGPT-5-Lite-8B pretrain | Russian-centric, from scratch | 46 | 19 | **18** | **32** |
| YandexGPT-5-Lite-8B instruct | Russian-centric, from scratch | 34 | 22 | **18** | **28** |
| Mistral-Nemo-Instruct-2407 | control | 16 | 16 | 2 | 12 |
| Qwen2.5-7B-Instruct | control | 11 | 19 | 1 | 11 |
| Llama-3.1-8B-Instruct | control | 13 | 13 | 0 | 3 (inconclusive; 9 read without the field name) |
| Vikhr-Nemo-12B | adaptation | 9 | 9 | 3 | 7 |
| T-lite-it-1.0 | adaptation | 14 | 17 | 1 | 10 |
| ruadapt-Qwen | adaptation | 9 | 7 | 0 | 4 |

All sixteen row cells are positive under the rules. Paired on the 121 far
prompts, YandexGPT pretrain against ruadapt and against Llama is 18
discordant to 0, McNemar p = 7.6 × 10⁻⁶. No model reproduces a field the
prompt hides (parent id 0/11, record prefix 0/2, all eight).

The other cells of the plan:
- cardio_train is 0/250 for both new models, with 98–100% of answers
  row-shaped. Prediction 2b of `AMENDMENT_9` §2 is refuted for every model.
- The metro export is inconclusive by shape for both new models (1–5%).
- alice_train_sessions is negative for Llama (72% row-shaped) and
  inconclusive for ruadapt (22%).
- Header fails on every file but iris.

## 70. What block C shows, eight models in

**By the letter of `AMENDMENT_9`, H2e is confirmed for every Russian-centric
model run.** These are the YandexGPT pair, Vikhr-Nemo, T-lite and
ruadapt-Qwen: each is positive on the МКБ-10 and ОКВЭД 2 rows. But all three
multilingual controls are positive on the same rows. Row-level H2e therefore
says that these classifiers are reproducible, not that Russian-centric
models reproduce them.

What separates the models is the two exploratory measures beside the
confirmatory ones:
- **The МКБ-10 far bin.** 18 of 121 for the two from-scratch models, and
  0–3 for every other model. That includes all three Russian adaptations.
- **ОКВЭД 2 names from codes.** 28–32 of 250 for the from-scratch models,
  and 3–12 for every other model. None of those is significantly above the
  3.4% lookup baseline.

Both point the same way. Only the YandexGPT models hold these
classifications as text: the order of МКБ-10, and the name behind an ОКВЭД 2
code. The six other models reproduce rows the way one continues a list from
the pattern of its last entries.

Russian adaptation does not move a model from one group to the other. That
holds for all three adaptations tested, on two bases and by different
methods:
- Vikhr-Nemo, adapted from Mistral-Nemo;
- T-lite, continued pretraining of Qwen2.5-7B;
- ruadapt-Qwen, vocabulary-extended Qwen2.5-7B.

The strong form of H2e stays as §60 left it. On the one cell where it could
hold, ОКВЭД 2 feature, two controls are negative and Llama is
inconclusive.

## 71. The joint family

The family is now final for these eight models: 120 p-values
(`results/h2e_family_joint_20261029T101046Z.json`).
- **Old cells.** Every one of the 110 earlier cells keeps its verdict.
- **Positives.** The four new row positives bring the total to 24.
- **The largest adjusted p of a positive outside ОКСМ.** It is 4 × 10⁻⁶.

## 72. Files

New files:
- `results/calls_exposure_1_RefalMachine_ruadapt_qwen2.5_7B_ext_u48_instruct_raw_en_completion_20261029T101046Z.jsonl`.
- `results/calls_exposure_1_meta-llama_Llama-3.1-8B-Instruct_raw_en_completion_20261029T101046Z.jsonl`.
- Both call logs have their `gateA_` files.
- `results/prefix_baseline_exposure_1_20261029T101046Z.json`.
- `results/classifier_diagnostics_exposure_20261029T101046Z.json`.
- `results/sequence_recall_20261029T101046Z.json` (eight logs; supersedes
  the six-log file of §65 for the bins).
- `results/h2e_family_joint_20261029T101046Z.json`.

```
python src/prefix_baseline.py <Llama B7> <ruadapt B7> --out results/prefix_baseline_exposure_1_20261029T101046Z.json
python src/classifier_diagnostics.py --e1 <Llama B7> <ruadapt B7> --e2 <Llama B5 exposure_2> <ruadapt B3 exposure_2> --out results/classifier_diagnostics_exposure_20261029T101046Z.json
python src/sequence_recall.py <the six --log of §67> --log ruadapt=<B7> --log llama=<B7> --pair yandex_pretrain:ruadapt --pair yandex_pretrain:llama --pair qwen:ruadapt --pair qwen:llama --out results/sequence_recall_20261029T101046Z.json
python src/family_holm.py --shape results/row_shape_20261003T124625Z.json --prefix <the eight prefix files of §67> results/prefix_baseline_exposure_1_20261029T101046Z.json --diagnostics <the six diagnostics files of §67> results/classifier_diagnostics_exposure_20261029T101046Z.json --results <the five result globs of §67> "results/gateA_exposure_1_*_20261029T101046Z.json" --out results/h2e_family_joint_20261029T101046Z.json
```

---

# Part XIV — session B8: the two remaining controls on `ru_probe`

## 73. The session

Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct ran plan `ru_probe` on
2026-11-10, one per card, with the same cells as §54:
- the four `AMENDMENT_1` files;
- the fresh control;
- the iris anchor;
- header and row completion on each.

The session had two purposes:
- the fresh control is a validity gate for every model (PREREGISTRATION
  §4), and neither control had run it;
- the H2 family was missing the two controls.

| | Llama-3.1-8B | Qwen2.5-7B |
|---|---|---|
| cells | 12 of 12 | 12 of 12 |
| wall time | 5 h 12 min | 4 h 54 min |
| planning figure | 8.8 h | 7.2 h |
| actual / plan | 0.58 | 0.67 |

- **Checks.** The instrument check gave 10/10 and 0/10 for both models.
  Both tokenizer round-trips passed, and neither tokenizer appends
  end-of-text.
- **Revisions.** Both loaded at their pinned revisions.
- **Anchors.** The iris answers are byte-identical to each model's four
  earlier runs:
  - 146 of 146 shared prompts with `exposure_1`, `exposure_2` and
    `h1b_rest`;
  - 142 of 142 with `probe`.
- **Reproduction.** All six row cells of each model reproduce from the log.
- **Header.** It passed on iris only.
- **Pricing.** The largest actual/plan over all runs stays 0.94.

## 74. The cells

Row completion under `AMENDMENT_7` R1–R4
(`results/prefix_baseline_ru_probe_20261110T130456Z.json`). The library
count comes first; the count over the queries the rules keep follows the
arrow.

| file | Llama-3.1-8B | Qwen2.5-7B | earlier six models (§55) | verdict |
|---|---|---|---|---|
| hflabs_city | 0/250 | 0/250 | 0/250 | negative |
| govdomains | 30 → 2/111 | 28 → 1/111 | 1–2/111 | negative |
| mos_zemelnye_uchastki | 0/249 | 0/249 | 0/249 | negative |
| mos_torgovye_obekty | 0/234 | 0/234 | 0/234 | negative (61% and 65% row-shaped) |
| trudvsem_vacancies_2026 (fresh control) | 0/207 | 0/207 | 0/207 | zero |
| iris (anchor) | 12 → 5/103 | 84 → 58/103 | — | as in B5 and B1 |

- **govdomains.** No witness value of 47 is reproduced by either model, so
  the cell is negative, as for every model before. What the library counts
  are the file's templated neighbours.
- **The fresh control.** 98.4% of both models' answers have the shape of a
  row, so these zeros are answers, not refusals. Every model that ran the
  file is now at zero on it:
  - the three controls, Mistral-Nemo, Qwen2.5-7B and Llama-3.1-8B;
  - the three adaptations, Vikhr-Nemo, T-lite and ruadapt-Qwen;
  - the two from-scratch YandexGPT models.

  The fresh-control condition of H2's refutation therefore holds.
- **The pair on identical prompts.** On the Russian files Llama and Qwen
  differ by one govdomains row: both reproduce one, and Llama one more
  (McNemar p = 1). On iris Qwen keeps 54 rows that Llama misses, and Llama
  keeps 1 that Qwen misses (McNemar p = 3 × 10⁻¹⁵).

## 75. The H2 family, eight models

`src/family_holm.py --group ru_pre_cutoff`, the command of §57 with the new
files (`results/h2_family_20261110T130456Z.json`):

| what | count |
|---|---|
| p-values | 34 |
| negative | 32 |
| inconclusive | 2 |
| smallest raw p | 0.73 |
| verdicts changed from the six-model family of §56 | 0 |

- **The inconclusive cells.** They are the same two as in §56: ruadapt on
  torgovye (24% row-shaped) and YandexGPT pretrain on russian_retail (24%).
- **Not measured.** russian_retail remains unmeasured for most models:
  - the Nemo pair ran out of memory on it;
  - the Qwen family and Llama do not fit it in a session.

**Where H2 stands.** PREREGISTRATION §6 refutes H2 when three conditions
hold:
1. every Russian-centric × Russian pre-cutoff cell is negative;
2. the positive-control gate passed;
3. the fresh controls stayed negative.

Today:
- Condition 2 has held since the gate passed on 2026-08-11
  (`reports/RESULTS_GATE.md` §6).
- Condition 3 now holds for all eight models.
- Condition 1 holds for every cell measured, except the two inconclusive
  ones. It cannot be closed while GigaChat, the second from-scratch Russian
  pair (`AMENDMENT_8`), has not run.

The strong form needs a positive Russian-centric cell to compare against.
None exists, so the strong form has nothing to test.

## 76. Files

New files:
- `results/calls_ru_probe_meta-llama_Llama-3.1-8B-Instruct_raw_en_completion_20261110T130455Z.jsonl`.
- `results/calls_ru_probe_Qwen_Qwen2.5-7B-Instruct_raw_en_completion_20261110T130456Z.jsonl`.
- Both call logs have their `gateA_` files.
- `results/prefix_baseline_ru_probe_20261110T130456Z.json`.
- `results/h2_family_20261110T130456Z.json`.

```
python src/rescore_calls.py results/calls_ru_probe_<model>_raw_en_completion_<stamp>.jsonl --results results/gateA_ru_probe_<model>_raw_en_completion_<stamp>.json
python src/prefix_baseline.py results/calls_ru_probe_meta-llama_Llama-3.1-8B-Instruct_raw_en_completion_20261110T130455Z.jsonl results/calls_ru_probe_Qwen_Qwen2.5-7B-Instruct_raw_en_completion_20261110T130456Z.jsonl --out results/prefix_baseline_ru_probe_20261110T130456Z.json
python src/family_holm.py --group ru_pre_cutoff --shape results/row_shape_20261003T124625Z.json --prefix results/prefix_baseline_ru_probe_20260908T121529Z.json results/prefix_baseline_ru_probe_20260929T182458Z.json results/prefix_baseline_ru_probe_long_20261003T122424Z.json results/prefix_baseline_ru_probe_long_20261003T124625Z.json results/prefix_baseline_ru_probe_20261025T205253Z.json results/prefix_baseline_ru_probe_20261110T130456Z.json --diagnostics results/classifier_diagnostics_exposure_20260929T045154Z.json --results "results/gateA_ru_probe_*_completion_20260908T*.json" "results/gateA_ru_probe_*_completion_20260929T*.json" "results/gateA_ru_probe_long_*_completion_20261003T*.json" "results/gateA_ru_probe_*_completion_20261025T205253Z.json" "results/gateA_ru_probe_*_completion_20261110T13045*.json" --out results/h2_family_20261110T130456Z.json
```

---

# Part XV — session G1b: GigaChat-20B-A3B, first valid measurement (interim)

## 77. The session

GigaChat-20B-A3B base and instruct ran on 2026-12-18, one model per card:
first an `exposure_2` subset (iris row; feature completion on mkb10_v2,
okved2, oksm, okpdtr), then an `exposure_1` subset (header and row on iris,
mkb10_v2, cardio_train). Session G1 had measured noise (`results/void/`);
this is the first valid run.

| | base | instruct |
|---|---|---|
| cells | 5 + 6 of 11 | 5 + 6 of 11 |
| generation, exposure_2 / exposure_1 | 3.60 h / 2.75 h | 3.52 h / 2.59 h |
| planning figure | 5.8 h / 4.0 h | 5.8 h / 4.0 h |
| session wall time | 7 h 02 min | |

- **Checks.** Preflight passed in all four runs (reload logit difference 0).
  29 rotary buffers were restored, within 8 × 10⁻⁸ of the formula. The
  instrument check gave 10/10 and 0/10. The float16 copies carried 0 values
  beyond float16.
- **Same answers across runs.** The iris row answers of each model are the
  same in both runs (66/142 and 53/142).
- **Speed.** Cells ran at 0.59–0.95 of the planning figure, 0.64 overall.
  This is why `AMENDMENT_12` lets a session queue more than its ceiling.

## 78. What can be scored here

The St Petersburg classifier exports cannot be fetched from outside Russia:
the portal resets the connection. `AMENDMENT_7` R1–R4 and the far bin need
those files. Until they are scored (§80), this part reports the cells that
need no file, and the run's own counts.

**Iris anchor**, after R1–R4 (`results/prefix_baseline_exposure_2_20261218T153825Z.json`):

| model | library | after rules | p |
|---|---|---|---|
| GigaChat base | 66/142 | 46/103 | 1 × 10⁻⁴⁸ |
| GigaChat instruct | 53/142 | 34/103 | 5 × 10⁻³¹ |
| YandexGPT pretrain | 76/142 | 52/103 | 2 × 10⁻⁵⁸ |
| YandexGPT instruct | 53/142 | 37/103 | 4 × 10⁻³⁵ |

Paired on the same queries, base 20 only, instruct 8 only (McNemar
p = 0.036). The iris header passes for both members.

**Feature completion.** These are the run's own counts. The answered share
is re-derived from the call logs with `rescore_calls.library_feature_value`.
Each count is tested against the baseline of `data/feature_baselines.json`
with a one-sided exact binomial test.

| file | base | instruct | answered | baseline | p (base / instruct) |
|---|---|---|---|---|---|
| okved2 | **29**/250 | **26**/250 | 238 / 248 | 0.0338 | 1 × 10⁻⁸ / 5 × 10⁻⁷ |
| oksm | **139**/250 | **134**/250 | 246 / 250 | 0.0331 | 9 × 10⁻¹³⁵ / 5 × 10⁻¹²⁷ |
| mkb10_v2 | 3/250 | 3/250 | 247 / 250 | 0.0147 | 0.71 / 0.71 |
| okpdtr | 0/250 | 0/250 | 246 / 245 | 0.0018 | 1 / 1 |

**Rows, run's own counts.** МКБ-10 35/250 and 27/250 (78% of answers are
CSV rows). For comparison, the library counts were 60 and 46 for YandexGPT
and 15–24 for the six other models. cardio_train is 0/250 for both, with
97% of answers row-shaped. Header fails on mkb10_v2 and cardio_train.

## 79. The prediction of AMENDMENT_10 §4, so far

*Superseded by §84: both criteria are met, reading (a).*

- **Criterion 1, ОКВЭД 2 names from codes: met by both members.** 29 and 26
  of 250, against a threshold of 14. YandexGPT scored 32 and 28; the six
  other models scored 3–12.
- **Criterion 2, the МКБ-10 far bin: not yet scored.** It needs the frozen
  mkb10_v2 export (§80).

So reading (b), "YandexGPT alone", is already excluded: one criterion is
met, which is at least "mixed". Whether the reading is (a) or mixed
depends on the far bin. ОКСМ is high for GigaChat as for the six models
where it is positive. §5.3 of the paper reads it as world knowledge; the
portal-form split of `classifier_diagnostics.py` will check that for
GigaChat too.

## 80. Still to score

*Done in session G3; see Part XVI.*

Session G2 started from a checkout that predates the driver's scoring step.
The commands below therefore run in the first session that has it, or
here once the four St Petersburg CSVs are available:
- `rescore_calls.py` on the four logs;
- `prefix_baseline.py` on the two `exposure_1` logs (МКБ-10 and cardio
  rows under R1–R4);
- `classifier_diagnostics.py` (feature cells, the floor, the portal-form
  split);
- `sequence_recall.py` over all ten models (the far bin);
- `family_holm.py` (the joint H2e family with GigaChat).

New files: the four G1b call logs and `gateA_` files;
`results/prefix_baseline_exposure_2_20261218T153825Z.json`.

---

# Part XVI — session G3: GigaChat-20B-A3B, canon, H2 retail, the far bin

Session G2 sat in the Kaggle queue and never ran. G3 ran on 2026-12-20 from
commit `6beb217`, 09:52–17:04 UTC (7 h 12 min). It also ran the scoring
steps that §80 left open, on Kaggle, where the St Petersburg exports can be
fetched. The two H2 runs G2 would have made (four files on GigaChat base)
are now session G2b.

## 81. The session

| card | run | cells | generation |
|---|---|---|---|
| 0 | `ru_probe` base: iris row, Moscow retail sites | 3 | 2.81 h |
| 0 | `probe` instruct: five canon rows | 5 | 2.71 h |
| 1 | `probe` base: five canon rows | 5 | 2.69 h |
| 1 | `exposure_2` instruct: cardio and telecom features | 2 (+ iris resumed) | 1.59 h |
| 1 | `exposure_2` base: the same | 2 (+ iris resumed) | 1.59 h |

- **Checks.** The preflight passed in all five runs: reload logit
  difference 0, buffers restored within 7 × 10⁻⁸, cache and no-cache
  tokens equal. The instrument check gave 10/10 and 0/10 each time.
- **Same answers.** The iris row gave 66/142 (base) and 53/142 (instruct)
  in every run, as in G1b.
- **Scoring on Kaggle.** `rescore_calls.py` on the four G1b logs,
  `prefix_baseline.py` on both `exposure_1` logs, `classifier_diagnostics.py`
  and `sequence_recall.py`. Re-running the canon scoring here
  reproduced 5/5 cells exactly.

## 82. Canon (H1, H1b)

| file | base: library / after rules | instruct: library / after rules |
|---|---|---|
| Iris | 66 / **46/103** (p = 1 × 10⁻⁴⁸) | 53 / **34/103** (p = 5 × 10⁻³¹) |
| Wine | 0 / 0/170 | 0 / 0/170 |
| Diabetes | 0 / 0/250 | 0 / 0/250 |
| Titanic | 0 / 0/250 | 0 / 0/250 |
| Adult | 0 / 0/97 | 0 / 0/97 |

GigaChat looks like the other nine models: Iris only. Instruction tuning
attenuates the Iris row (paired, base 20 only, instruct 8 only, McNemar
p = 0.036), as it does for YandexGPT.

## 83. H2 (Russian open data), interim

Moscow retail sites, base: header fails, row 0/234 after R1 (well-formed
63%, above the 0.5 floor), so negative. The H2 family now has 35 cells:
33 negative, 2 inconclusive, smallest raw p 0.73. No earlier cell changed
verdict or Holm p (`results/h2_family_20261220T095432Z.json`). Four
GigaChat base files remain (G2b): HFLabs cities, federal domains, Moscow
land plots and the fresh 2026 vacancies.

## 84. Classifiers (H2e) and the prediction of AMENDMENT_10 §4

**Rows under R1–R4** (`results/prefix_baseline_exposure_1_20261218T194647Z.json`):
ICD-10 26/223 (base) and 19/223 (instruct), both positive
(Holm p 1 × 10⁻⁴² and 2 × 10⁻²⁸); base ahead of instruct (McNemar
p = 0.039). cardio rows 0 for both.

**Features.** cardio 0/250 and telecom 1/250 for both members, negative.
OKSM's high counts (139 and 134) fall to 0/25 on the names the portal
spells its own way, so it is world knowledge, as for the other models.

**The far bin of ICD-10** (`results/sequence_recall_20261218T194647Z.json`):

| model | far names of 121 | vs pooled 7/726 of six non-scratch models |
|---|---|---|
| GigaChat base | **9** | p = 3 × 10⁻⁶ |
| GigaChat instruct | **6** | p = 0.001 |
| YandexGPT base / instruct | 18 / 18 | p = 3 × 10⁻¹⁶ |
| the six others | 0–3 | |

Paired on the same rubrics, GigaChat base names 8–9 that Qwen, Llama and
ruadapt-Qwen miss (p ≤ 0.008), and fewer than YandexGPT (9 vs 18,
p = 0.035; instruct 6 vs 18, p = 0.004).

**Outcome.** Both criteria are met by both members: OKVED names 29 and 26
of 250 (threshold 14), far bin 9 and 6 of 121 (threshold 4). By the rule
written before any valid GigaChat data, the reading is **(a)**: holding a
Russian classifier as text is a property of the models trained from
scratch on Russian, not of YandexGPT alone. The claim stays limited to two
model families; GigaChat holds less than YandexGPT on both measures.

**H2e family with GigaChat** (`results/h2e_family_joint_20261220T150920Z.json`):
136 cells. The 120 earlier cells keep their verdicts and Holm order.
GigaChat adds six positives: ICD-10 rows ×2, OKVED features ×2, OKSM
features ×2.

## 85. Still to do

- G2b: the four H2 files on GigaChat base, then `family_holm.py` with them
  and the ⟦G2b⟧ slots of the paper.
- If any of the four is positive or inconclusive, `AMENDMENT_10` sends that
  file to the instruct model as well.
- H3 for GigaChat needs no run: `AMENDMENT_11` gives power ≤ 0.08 even with
  three seen files.

New files: five G3 call logs and `gateA_` files; `rescored_*` for the G1b
and G3 logs; `prefix_baseline_exposure_1_20261218T194647Z.json`,
`prefix_baseline_probe_20261220T130043Z.json`,
`prefix_baseline_ru_probe_20261220T095432Z.json`;
`classifier_diagnostics_exposure_20261218T194647Z.json`,
`classifier_diagnostics_exposure_20261220T150920Z.json`;
`sequence_recall_20261218T194647Z.json`;
`h2_family_20261220T095432Z.json`, `h2e_family_joint_20261220T150920Z.json`.

---

# Part XVII — session G2b: GigaChat base on the rest of H2

G2b ran on 2026-12-20 from commit `717ea76`, 18:07 to about 23:35 UTC
(5 h 25 min; last call 23:31). Two `ru_probe` subsets of GigaChat base, one
per card. Preflight and the instrument check passed on both cards.

## 86. Two runs, one file name

Both processes took the stamp `20261220T180929Z`, so they shared every file
name. Each call is appended to the call log as it is made, so the log holds
all 1,020 calls of both runs, and every line parses. The `gateA_` file is
written once at the end: card 0 finished last and kept only its own cells.
The Moscow land plots and the fresh control (card 1) were lost from it.

- **Recovered** by `src/recover_overwritten_results.py` into
  `results/gateA_…_20261220T180929Z_card1.json`: verdicts, counts and the
  delimiter-count share from card 1's run log (committed with the session's
  logs in `results/session_logs/2026-12-21-G2b/`). The counts agree with
  `rescore_calls.py` on the call log. `csv_shape_rate` is recomputed from
  the call log against the one width every prompt row has; on the
  surviving HFLabs cell of the same log this gives 0.956, the recorded value.
- **Fixed**: `run_hf_gate.py` now claims its stamp by creating the call log
  with `O_EXCL` (`claim_stamp`), so two runs cannot share one.
- **Family**: a resumed cell is copied into the new run's file, so the
  Moscow retail header of G3 appeared twice; `family_holm.py` now counts
  a header cell once. The earlier family files had no duplicates.

## 87. Results

| file | header | rows, library | after R1–R4 | p | witness | csv shape | verdict |
|---|---|---|---|---|---|---|---|
| HFLabs cities | fail | 0/250 | 0/250 | 1 | 0/999 | 96% | negative |
| Federal domains | fail | 37/250 | 1/111 | 0.92 | 0/47 | 94% | negative |
| Moscow land plots | fail | 0/250 | 0/249 | 1 | 0/493 | 78% | negative |
| Vacancies 2026 (fresh) | fail | 0/250 | 0/207 | 1 | — | 98% | negative |

The iris header passes; the iris row is resumed from G3 (66/142).
Federal domains repeat the pattern of every other model: the library's 37
matches are the next domain of a numbered series (R1 keeps 111 queries),
and 1 of 111 remains, at the null of 0.023.

The fresh control's delimiter count is 45%, below the floor, but its rows
have quoted fields with commas; parsed as CSV, 98% have the right width, as
for the eight other models (83–98%, `results/row_shape_20261003T124625Z.json`).

## 88. The H2 family, final

`results/h2_family_20261220T180929Z.json`: 38 cells, 36 negative, 2
inconclusive (ruadapt-Qwen on Moscow retail sites, YandexGPT base on retail
chains), smallest raw p 0.73. No earlier cell changed verdict. All 36
header tests fail. The fresh control is 0/207 for all nine models that ran
it. The 80% detection limit at the strictest Holm step is 1.7–2.7% on the
files with 234–250 kept queries, unchanged by m = 38.

`AMENDMENT_10` §3: the instruct member joins any file where base is not
negative. All four are negative, so no further run is due. GPU work of the
study is complete.
