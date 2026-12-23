---
title: "Do Russian Elephants Forget? A Preregistered Audit of Tabular-Data Memorization in Open Russian-Language LLMs"
author: "[Author names and affiliations withheld in the draft]"
bibliography: paper/references.bib
---

<!--
DRAFT v0.10, 2026-12-23 (content measures recomputed on the full frozen files; style pass).
- Every number is produced by `bash paper/build.sh` (paper/numbers.json,
  paper/tables/, paper/figures/) or quoted from a report in reports/ that
  names its source file in results/.
- Citations are pandoc keys into paper/references.bib.
- build.sh replaces each "include" comment with the table it names.
-->

## Abstract

Bordt et al. showed that GPT-3.5 and GPT-4 reproduce popular tabular
datasets verbatim, which compromises evaluation on them. Neither
Russian-language LLMs nor Russian tables have been audited this way. We
report a preregistered audit of eleven open-weight models (7–20B): three
multilingual models, their three Russian adaptations, base and instruct
checkpoints of two families that Russian developers pretrained with a large
Russian share (YandexGPT-5 Lite and GigaChat), and OLMo as a method check. Of the Western
benchmarks, only Iris is reproduced at random rows, by ten models; Russian
adaptation does not remove it. No model reproduces single-source Russian
open data above the null (38 cells on five files, one of them barely
tested). Every model tested passes the standard row test on the Russian
ICD-10 and the OKVED 2 industry codes, but mostly by varying neighboring
entries. Only the two Russian-pretrained families go further. They
name 26–32 of 250 OKVED 2 classes from their codes (other models: 3–12) and
write 6–18 of 121 ICD-10 names that differ from every name in the prompt
(others: 0–3). Under stricter controls the rates are low, but the other
models score zero: 3–7 of 158 classes whose record shows no description, and
3–12 of 110 ICD-10 names that contain a word absent from the prompt. We singled out this contrast after YandexGPT had run;
GigaChat then met criteria fixed in advance. Two methodological results apply to audits in general:
ordered data require a near-duplicate rule, and in one model pair chat
prompting concealed a difference that raw completion reveals.

## 1 Introduction

Given eight consecutive rows of the Iris dataset, a large language model
often writes the ninth correctly, to the last digit. The rows are
measurements of different flowers, so the first eight do not determine the
ninth, and a correct answer is evidence that the model has seen the file. Bordt et
al. turned this observation into four tests and showed that GPT-3.5 and
GPT-4 had memorized many of the datasets on which language models are
evaluated [@bordt2023testing; @bordt2024elephants]. The finding matters for evaluation as well as for privacy: on a dataset the
model has seen, few-shot accuracy partly measures recall.

This line of work covers English data and mostly English-centric models. Two
gaps remain. The first concerns the models. Most
Russian-language LLMs start from a multilingual model and adapt it to
Russian, by continued pretraining, as T-lite [@tlite2024card] and ruadapt
[@tikhomirov2024ruadapt] do, or by instruction and preference tuning alone,
as Vikhr-Nemo does [@vikhrnemo2024card]. A few, such as YandexGPT and
GigaChat [@gigachat2025], are not adapted but pretrained on corpora with a
large Russian share; we call these *Russian-pretrained*, and both kinds
together *Russian-centric*. Russian
evaluation suites guard against leakage by keeping test sets closed
[@fenogenova2024mera], but what these models reproduce has not been tested. The second gap concerns the data. Official classifiers, such as the Russian edition of
ICD-10, are reprinted across the Russian web, while the open-data exports of
government portals are published once. A model trained on Russian text may
therefore know Russian tables in ways that no English study could observe.

We ask four questions. Have Russian-centric models memorized the *Western
canon*, the six popular benchmark tables of Bordt et al. (H1)? Does
adaptation to Russian retain, attenuate, or amplify what the source model
memorized (H1b)? Have these models memorized Russian open datasets (H2)?
And have they memorized Russian tables that are widely reprinted on the web (H2e)? The first
three were preregistered before any model was queried [@prereg2026]; the
fourth was added by amendment after the open datasets came back negative.
Two further hypotheses, on few-shot accuracy (H3) and prompt language (H4),
were withdrawn as untestable in our setting. Section 7 gives the status of
every hypothesis, and Appendix C lists every deviation.

Our contributions are as follows:

1. **The first audit, to our knowledge, of Russian-language LLMs for tabular
   memorization:** ten models in three groups, plus OLMo as a method check. Row by row, only
   Iris is reproduced, and adaptation does not remove it (§5.1).
2. **A null result on single-source Russian open data, with its detection
   limits** (§5.2).
3. **A separation that the standard test misses.** Every model passes the
   row test on two Russian classifiers; only the Russian-pretrained models
   also produce official names that the neighboring entries do not suggest.
   We found the contrast in YandexGPT, and GigaChat met criteria fixed before
   its first valid run (§5.3).
4. **A reproduction and reanalysis of Bordt et al.** Their tests agree with
   the published values in 14 of 15 comparable cells. A recomputation by
   format shows that the accuracy drop specific to memorized data, 2.5–4
   points, appears in two of their three formats (§4).
5. **Three lessons for memorization audits,** on prompting mode, ordered
   data, and formats that change the task (§6).

## 2 Related work

**Memorization in language models.** Verbatim extraction was shown for GPT-2
[@carlini2021extracting]; it grows with model size, duplication, and context
length [@carlini2023quantifying] and falls when training data are
deduplicated [@lee2022dedup; @kandpal2022dedup]. Alignment hides
memorization rather than removing it: a divergence attack makes ChatGPT emit
training data at about 150 times its usual rate [@nasr2025scalable].
Prashanth et al. distinguish *recitation* of highly duplicated text,
*reconstruction* of predictable sequences, and *recollection* of rare ones
[@prashanth2024recite]. Luo et al. find across 32 languages that apparent
memorization of personal data is driven mainly by surface cues in the prompt
and shrinks once they are controlled [@luo2026pii]. Both distinctions are
central to §5.3.

**Tabular memorization.** Bordt et al. introduced the header, row, feature,
and first-token tests and released them as `tabmemcheck`; in open models
they found memorization mostly of Iris and of the first rows of other files
[@bordt2024elephants]. Silvestri et al. ran these tests on open 7–32B models
and found near-zero row completion on Adult and Titanic and a split on Iris
(182 of 250 rows for a Qwen 32B model, 5 of 250 for a Llama 8B model); they
argue that the tests are too coarse and compare multiple-choice answers over
transformed copies instead [@silvestri2025latent]. Others combine probes into
a contamination decision [@ronval2025detection], infer membership
[@german2025tabmia], or add recognition probes [@grushina2026tablens]. Gorla
and Puduppully trace the apparent generalization of a tabular language model
to evaluation artifacts, train–test overlap among them [@gorla2026illusion].
Contaminated data are not always exploited at test time
[@magar2022exploitation], a distinction that matters in §4.

**Detection without verbatim output.** Likelihood-based methods
[@oren2024proving; @shi2024detecting; @zhang2025minkpp] and guided
completion [@golchin2024timetravel] need no reproduced text, but membership
inference on pretrained LLMs is close to chance in controlled settings
[@duan2024mia] and detectors disagree with one another [@fu2025detection;
surveyed by @cheng2025survey]. In our verbatim tests a reproduced row is
evidence by itself, and the results are comparable with Bordt et al.

**Languages other than English.** Contamination survives translation
[@yao2024crosslingual; @abbas2026arabic] and is widespread in multilingual
benchmarks [@ahuja2024multilingual]. For Russian, technical reports describe
how models were built [@zmitrovich2024family; @nikolich2024vikhr;
@tikhomirov2024ruadapt; @tpro2025; @gigachat2025]. The closest measurement
is a developer's own probe, in which a Yandex base model reproduced Russian
statutory provisions from their article numbers in 6% of cases
[@alice2026]. We found no third-party test of what Russian-language models
memorized.

## 3 Method

### 3.1 Tests

We use the four tests of Bordt et al. as implemented in `tabmemcheck` 0.1.6
[@tabmemcheck]. In the *header test* the model continues the first rows of a
file and passes if it reproduces at least one complete following row. In
*row completion* it sees eight consecutive rows from a random position and
writes the ninth; we count exact matches. In *feature completion* it sees a
record without one designated high-entropy field and supplies that field.
The *first-token test* scores only the first token of the next row. One
model × file × test combination is a *cell*.

Bordt et al. assessed results qualitatively. Here each count is tested with
a one-sided exact binomial test against a baseline that sees only what the
model sees, with a Holm correction within each hypothesis family at α = 0.05.
Each baseline is computed from the file and treated as known. Where we
compare counts between models, we use paired or two-sample tests instead.
For zero counts we also report the smallest rate that the test could have detected
(Amendment 5; Tables A3 and C3).

### 3.2 Prompting

The library's *chat mode* wraps the rows in a system prompt and five
question–answer examples from other datasets. In *completion mode* the model
receives the rows and nothing else. We started in chat mode. Amendment 4 then
took over the parameters of Bordt et al.'s code for open models (eight prefix
rows, and 350 characters for the header test) and added a 2 × 2 comparison of
the two modes on Mistral-Nemo and Vikhr-Nemo. It showed that chat mode lowers
extraction by a different amount in each model (§6), and we made completion
mode primary before the confirmatory runs (Appendix C.1).

All models run with greedy decoding in 4-bit NF4 quantization
[@dettmers2023qlora] on one NVIDIA T4, at revisions pinned by commit hash.
Instruction-tuned models receive the same raw text as base models. All
models receive byte-identical prompts, so two models can be compared with an
exact McNemar test.

### 3.3 When a correct row is not evidence of memory

Row completion assumes that the next row cannot be predicted from the rows
before it [@bordt2023testing]. Russian registry exports break this
assumption. In a register of government domains sorted by organization,
`deti.r36.nalog.ru` is followed by `deti.r37.nalog.ru`; in that file 54% of
all eight-row windows are followed by a row within normalized edit distance
0.1 of one of the eight. On the canon the share is 0–1.7%, except for Iris,
at 27%. After scoring the first run on the Russian files, and before running
any other model on them, we fixed five rules (Amendment 7).

- **R1.** A query is dropped if its true next row lies within normalized
  Levenshtein distance τ = 0.10 of a prompt row. The condition depends only
  on the prompt and the truth, never on the answer. Appendix B gives the
  verdicts at four values of τ.
- **R2.** The null rate is never zero. It is the largest of three numbers:
  the share of duplicate rows, the hit rate of a predictor that copies or
  increments the last row, and the rule-of-three bound over the file's
  windows [@hanley1983rule].
- **R3.** A positive needs a *witness*: a reproduced value that the prompt
  does not show, in a column that no public reference supplies, such as
  coordinates or amounts. Classifiers have no such column; there the entry
  name serves, and a positive is only the starting point of §5.3.
- **R4.** A query whose target is a fragment of a multiline record is
  dropped.
- **R5.** On a Russian file where more than 10% of rows have a near
  duplicate, a positive is provisional until a post-cutoff file of the same
  construction has been tested. No positive here falls under R5; the ICD-10
  file comes close, at 9.4%.

The rules apply to the canon too. On Iris they keep 103 of 142 queries, and
the R2 null of 2.1% is conservative.

### 3.4 Models

| model | checkpoint | size | Russian in training, as reported |
|---|---|---|---|
| *multilingual* | | | |
| Mistral-Nemo | Mistral-Nemo-Instruct-2407 | 12B | share not disclosed |
| Qwen2.5 | Qwen2.5-7B-Instruct | 7B | one of 29+ languages; share not disclosed |
| Llama-3.1 | Llama-3.1-8B-Instruct | 8B | all non-English languages: 8% of 15T tokens |
| *Russian adaptations* | | | |
| Vikhr-Nemo | Vikhr-Nemo-12B-Instruct-R-21-09-24 | 12B | from Mistral-Nemo-Instruct; 150k instructions and preference tuning, no pretraining reported |
| T-lite | T-lite-it-1.0 | 7B | from Qwen2.5-7B; +100B tokens, Russian mixed with English, then +40B of instruction and pretraining data |
| ruadapt-Qwen | ruadapt_qwen2.5_7B_ext_u48_instruct | 7B | from Qwen2.5-7B; new vocabulary, continued pretraining on a Russian corpus, size not stated |
| *Russian-pretrained* | | | |
| YandexGPT | YandexGPT-5-Lite-8B, base and instruct | 8B | 15T tokens, "mainly Russian and English" |
| GigaChat | GigaChat-20B-A3B, base and instruct | 20B MoE, 3B active | about 9.5T tokens seen; web part 26% Russian, 64% English |
| *method check* | | | |
| OLMo | OLMo-7B | 7B | English only (Dolma, 2.5T tokens) |

*Table 1. Models. The multilingual models are pretrained from scratch as
well; "Russian-pretrained" marks the families whose own pretraining had a
large Russian share. Sources are in Appendix D.*

The preregistration named the three adaptations and their source models. We
compare each adaptation with the instruct checkpoint of its source family,
its *parent*, although T-lite and ruadapt-Qwen were initialized from the
base checkpoint of Qwen2.5-7B. YandexGPT and GigaChat were added by
Amendment 8, after the Mistral-Nemo pair had been negative on the Russian
files: Russian tables would be memorized, if anywhere, by a model that saw a
large volume of Russian text. By the developers' figures, GigaChat saw on the
order of a trillion Russian web tokens, T-lite at most 140B added tokens.

### 3.5 Datasets

The *Western canon* is Iris, Wine, Diabetes, Titanic, Adult, and California
Housing. California Housing entered only the header and feature tests, where
all seven models tested fail, and we do not show it further.

The *single-source Russian files* are five tables published before 2023 and
frozen with SHA-256 hashes before any model saw them (Amendment 1): the
HFLabs city reference (1,117 rows), a register of federal government domains
(7,528), two Moscow open-data exports, on land plots (5,881) and on kiosks
and other non-stationary retail sites (10,212), and a Kaggle table of retail
chains (2,737). For four of the five, GitHub code search finds two fixed row
fragments in no file; for the city reference, itself distributed on GitHub,
in 26 and 31 files. Two Iris rows occur in about 26,000 files each (Appendix
D).

The *high-exposure Russian tables* were chosen after the single-source files
came back negative and frozen with predictions before any run on them
(Amendment 9). Four are official classifiers that reference sites and
registries reprint: the Russian ICD-10 (14,772 rows), OKVED 2 industry codes
(2,986; harmonized with NACE Rev. 2), OKSM country codes (453), and OKPDTR
occupation codes (8,182). Two are Moscow reference tables, of streets and of
metro stations. Three are datasets of Russian machine-learning courses and
competitions: cardiovascular disease, telecom churn, and the "Alice" web
sessions. Their exposure is argued from how they are published. GitHub, which
does not cover reference sites, does not confirm it for all: the ICD-10
fragments occur in 8 files and 1, fewer than those of the city reference
(Table D2).

The *post-cutoff control* is a table of 1,196 vacancies from the federal
portal Rabota Rossii ("Work in Russia"), created between June 1 and
August 1, 2026, after every reported training cutoff. A positive verdict on it would mark a
test as unreliable.

## 4 Reproduction and reanalysis of Bordt et al.

**The tests reproduce.** A cell is consistent if the published rate lies in
the 95% interval of ours or, for the header test, if the verdict is the
same. Of 15 comparable cells, 2 on `gpt-4-0613` and 13 on
`gpt-3.5-turbo-0125`, 14 are consistent. With 25–50 queries per cell this is
a check for gross disagreement, not a precise replication. The exception is
GPT-3.5 on Iris rows, 20 of 50 against the published 35 of 136 (Fisher
p = 0.07); the checkpoint behind the paper's GPT-3.5 column was shut down in
September 2024. For OLMo, Bordt et al. give a definite verdict in
eight cells, and our formal rules return the same verdict in all eight.

**What the formats measure.** Bordt et al. report in their introduction that
transforming memorized datasets lowers few-shot accuracy by 6 percentage
points on average, while the same transformations "do not affect"
performance on unseen data. There are three transformed formats: *perturbed*
(digits slightly changed), *task* (features renamed and categories re-coded
with their meaning kept, numbers rounded), and *statistical* (values
standardized, features renamed X1…Xn). The authors do not say which of them
enter the average: over all three it is 6.4 points in their data, and for
GPT-4 on the task format alone it is 6.4 as well. Their §4.2 finds no
significant change on novel data between the original, perturbed, and task
formats, and their §4.3 notes that accuracy "significantly drops for the
statistical format", which hides the feature names and natural scales that
LLMs rely on [see also @hegselmann2023tabllm]. We quantify both remarks, using the 171,768 responses the authors released
[@bordt2024data]; each published value we compared is reproduced to within
about 0.01.

<!-- include: paper/tables/bordt_formats.md -->

*Table 2. Change in few-shot accuracy relative to the original format, in
percentage points, averaged over GPT-3.5 and GPT-4 and over five memorized
and five novel datasets. Difference: memorized minus novel, rounded after
subtraction, with a Welch interval over datasets; p: exact permutation test
over datasets.*

The perturbed and task formats lower accuracy by 3.6 points on memorized data and do not lower it on novel data. The difference is 3.9 points, and 2.5 [0.9, 4.2] without Titanic,
the dataset with the largest drop. This supports the authors' reading that
the drop reflects memorization. The statistical format lowers accuracy on the novel datasets as well, by 8.7 points, though with only five of them the interval is
wide (95% CI −1.8 to 19.1, p = 0.08), and under it memorized and novel data
cannot be told apart. A comparison of seen with unseen data should therefore
rest on the first two formats, as in the authors' §4.2, and not on an
average over all three. We grouped the formats after seeing the numbers.

## 5 Results

![**Figure 1.** One verdict per model and table. Numbers give the share of
queries answered exactly: in row completion after rules R1–R4 (§3.3), or in
feature completion where only that test gives a verdict; for ICD-10 and OKVED 2 the
content measure of §5.3 (far names, names from codes), which also sets the
color. Light blue: the row or feature test is positive, but §5.3 explains it
without memory of the table. H: the header test passes, but row completion is
not above the null. F: only feature completion is positive. OOM: out of GPU
memory. †: post-cutoff control. Dashed cells were not run.](paper/figures/verdict_map.png)

### 5.1 The Western canon: Iris and the first rows of Diabetes

Ten of eleven models reproduce random Iris rows, on 9–65% of the 103 queries
that R1–R4 keep (Figure 1; Table A1). The null is 2.1%, and all ten remain significant even under a Bonferroni correction over the 104 count tests of the canon (largest
adjusted p = 0.037). The exception, Llama-3.1, with 5 of 103, passes the
header and first-token tests but not row completion. No model reproduces a
random row of Wine, Diabetes, Titanic, or Adult, in 97–250 queries per file:
the answers are well-formed rows with plausible but wrong values. This
matches what Silvestri et al. found for open models of similar size, down to
the weak Llama result, and extends it to Russian-centric models. The header
passes on Diabetes and Adult show a memory of the first rows, not of the
file.

By its preregistered rule, at least two canon files for one Russian-centric
model, H1 is confirmed through Vikhr-Nemo and ruadapt-Qwen, on Iris rows and
the Diabetes header. In substance, these models have memorized Iris and the
opening rows of Diabetes, as their parents have.

| pair | first only | second only | difference, pp [95% CI] | p | Holm p |
|---|---|---|---|---|---|
| Mistral-Nemo → Vikhr-Nemo | 19 | 7 | −11.7 [−21.1, −2.2] | 0.029 | 0.087 |
| Qwen2.5 → T-lite | 12 | 21 | +8.7 [−2.1, +19.5] | 0.16 | 0.30 |
| Qwen2.5 → ruadapt-Qwen | 16 | 8 | −7.8 [−17.0, +1.4] | 0.15 | 0.30 |
| YandexGPT base → instruct | 22 | 7 | −14.6 [−24.4, −4.7] | 0.008 | 0.016 |
| GigaChat base → instruct | 20 | 8 | −11.7 [−21.5, −1.8] | 0.036 | 0.036 |

*Table 3. Iris rows reproduced by only one model of a pair, on the same 103
queries. Difference: second minus first, with an unadjusted Wald interval;
p: exact McNemar test. Holm is applied within the three adaptations (H1b)
and, separately, within the two exploratory instruction-tuning contrasts.*

For H1b, every adaptation still reproduces Iris, on 23–65% of queries, and no
difference from the parent survives the correction (Table 3). The signs
differ: Vikhr-Nemo and ruadapt-Qwen reproduce fewer rows than their parents
and T-lite more. "Retained" therefore means that we detect no change;
changes of up to about 20 points remain compatible with the data. The other
preregistered outcomes, first-token accuracy and a Wilcoxon test across
datasets, show no difference either, the latter with no power (Appendix A.1).
Within the two Russian-pretrained families, the instruct model reproduces
fewer Iris rows than the base model. If all five contrasts are corrected
together, this holds for YandexGPT (p = 0.04) but not for GigaChat
(p = 0.12).

### 5.2 Single-source Russian data: no reproduction, on four of five files

The H2 family has 38 measured cells. Of these, 36 are negative and 2 are
inconclusive because fewer than half of the answers were rows of the table
(Table A3). The smallest raw p is 0.73, and all 36 header tests fail. The
only nonzero counts are 1–2 of 111 per model on the federal-domain register,
at the null. Values that only the file could supply, such as identifiers,
coordinates, and cadastral numbers, are nearly absent as well: none of 999
in the city reference, none of 493 in the land plots, and one or two of 394
in the retail sites, in three models. The
post-cutoff control stays at 0 of 207 for all nine models tested.

**Detection limits.** On three files a true rate of 1.2–1.7% would have
been detected with probability 0.8, or 1.7–2.7% at the strictest step of the
Holm correction; on the federal-domain register, 7.0% and 10.1%. The fifth file, the retail chains, remains largely untested: with rows of 1,300 characters on average, Mistral-Nemo
and Vikhr-Nemo ran out of memory, and only the YandexGPT pair completed it (negative
for the instruct model, inconclusive for the base). GigaChat enters H2
through its base model alone, as Amendment 10 set out.

The federal-domain register shows why the rules are needed. Before them, the
library counted 19–37 exact matches of 250 per model, all but one or two of
them the next domain in a numbered series, another near copy of a prompt row,
or a fragment of a record.

H2 is not confirmed. By its preregistered rule it would be *refuted* if
every Russian-centric cell were negative while Iris is positive and the
control negative; the two inconclusive cells prevent this verdict. Low exposure
alone could explain the null: a text seen once is rarely regenerated
[@kandpal2022dedup], and pipelines that drop data-heavy files, as Dolma's
does [@soldaini2024dolma], may never show such tables to a model. The null bounds what these models reproduce, not what
they saw.

### 5.3 Two Russian classifiers: every model passes the row test, only Russian-pretrained models go beyond it

**The standard test is positive for every model.** Row completion is positive on
the Russian ICD-10 for all ten models and on OKVED 2 for all eight models
tested. In the whole H2e family of nine tables, 18 of 76 row cells are
positive, and none of 68 header tests passes. By the rule fixed in Amendment
9, H2e is confirmed. Taken at face value, this would mean that every model, Llama-3.1 included, has memorized the Russian ICD-10. The verdicts are, however, not robust: 11 of the 18 depend on the near-duplicate threshold (Appendix B).

**What the positives reflect.** On these files the next row is often a
variation of a name already shown: *multiple closed fractures of the femur*
follows *multiple fractures of the femur*. We measured the normalized edit
distance from the true next name to the closest name in the prompt and
grouped the queries into four bins, whose edges were fixed after the first
model pair (Appendix A.4). The Mistral-Nemo pair reproduces the next ICD-10
name in 26–36% of queries when it is close to a prompt name and in about 2%
when it is far: reconstruction in the sense of Prashanth et al., driven by
surface cues as Luo et al. report for personal data. Rule R1 cannot see it,
because it compares whole rows, and neighboring rows differ in their
identifiers even when the names nearly coincide.

**Two indicators of content.** *Names from codes* is feature completion on
OKVED 2: the model sees a record without its name, after five complete
records from elsewhere in the file, and must write the official name. A
lookup baseline that returns the name of the most similar other record
scores 3.4%. *Far names* are exact names in the far bin, the 121 ICD-10
queries whose next name is at distance 0.5 or more from every name in the
prompt. Neither indicator excludes composition by a fluent model. Names from
codes is a cell of the H2e family, declared before any run on these files;
after the correction over all 136 cells it is positive for the four
Russian-pretrained models and for no other (Table A5). The contrast between
the groups, on both indicators, we singled out after YandexGPT had run. With
the files exchanged, the same measures point the same way at lower rates:
on ICD-10 names from codes, YandexGPT instruct has 10 of 250, both GigaChat models 3, and
the six others none (Appendix A.4).

<!-- include: paper/tables/classifier_text.md -->

*Table 4. Official names produced. Bold: Russian-pretrained models. New word:
the far names that contain at least one content word absent from the prompt.
No description: the 158 OKVED 2 records whose prompt shows no description of
the class; close: similarity to the official name of at least 0.6 (one minus
the normalized edit distance), with fewer than one expected from mismatched
names. All other columns count exact names. "Inc.": the library could read
fewer than half of the answers. OLMo was not run on Russian files.*

**The Russian-pretrained models stand apart.** From codes they name 26–32 of
250 classes and the others 3–12; each of the four exceeds the best other
model, Mistral-Nemo (Fisher p ≤ 0.03). Llama-3.1's 3 is a floor, because the
library reads only 68 of its answers; read in full, 9 are correct. In the far bin YandexGPT writes 18 of 121 names in both versions,
GigaChat base 9, and GigaChat instruct 6. The six others write 7 in total,
and all seven belong to three entries whose words the prompt already shows,
such as *N43.4 Spermatocele* after *N43 Hydrocele and spermatocele*. In 110
of the 121 queries the name contains a content word that the prompt does not
show. On these the six others score zero, and the Russian-pretrained models
write 11, 12, 5, and 3 names in the order of Table 4. For example, after
*F41 Other anxiety disorders*, YandexGPT base and both GigaChat models write
*F41.0 Panic disorder [episodic paroxysmal anxiety]*. An exact test that
exchanges a model with the three base families of the others within each
query, so that shared prompts and related models are not counted as
independent, gives p < 10^−9^ for both YandexGPT models, 9 × 10^−5^ for
GigaChat base, and 0.006 for GigaChat instruct on all 121 queries, and
p < 10^−6^, 0.002, and 0.03 on the 110.

**The role of the class description.** For 92 of the 250 OKVED 2 records the
prompt also contains the official description of the class, from which a
fluent model can compose the name, and most hits of every model fall on these
records: 22–29 of 92 for the Russian-pretrained models and 3–12 for the
others. In the remaining 158 records only the code and administrative fields
are given. Here the Russian-pretrained models name 3, 3, 7, and 4 classes in
the order of Table 4, and the six others none (exchange test p = 0.03, 0.03,
10^−4^, and 0.008). These are 17 hits on 12 classes; six of the hits are
template names of the form "other …, not elsewhere classified". The
difference is larger for close names, 16–27 of 158 against 1–5
(p ≤ 6 × 10^−5^). In the answers we read, the others' misses name a different
industry and do not paraphrase the right one. For roughly one code in ten to
one in six, the Russian-pretrained models thus produce the name of the class,
or a close variant, from the code alone. The 26–32 of 250, by contrast,
reflect such recall and command of official Russian together. The splits by
description and by new word, and the count of close names, were made after all
runs.

**The criteria for GigaChat.** After YandexGPT's results and before
GigaChat's first valid run (an earlier one produced noise and was voided),
Amendment 10 set out two readings: holding the classifiers as text belongs to
models trained from scratch "on a Russian-heavy corpus", or to YandexGPT
alone. The first required 14 of 250 names from codes and 4 of 121 far names,
each from at least one GigaChat model. These are the smallest counts
significant in a one-sided test, a low bar just above the best other model.
Both models meet both. The far-bin evidence is weaker than YandexGPT's:
GigaChat instruct's 6 names do not differ significantly from those of any
model that has one to three, and both GigaChat models stay below their
YandexGPT counterparts (post hoc McNemar p = 0.035 and 0.004). Outside the
H2e family, no p-value in this section is corrected.

**The adaptations** score like their parents: 0–3 far names and 4–10 names
from codes, against 1–2 and 11–12. They write none that contains a new word and none without a description. In these three cases, neither instruction tuning, nor a new vocabulary with continued
pretraining, nor up to 140B further tokens taught a model these names.

**The other tables.** OKSM, the country classifier, is positive by feature
completion for eight models. They write common country names correctly, but of
25 names that carry the file's own spelling, one model writes one and the
others none; we interpret this as general knowledge, not as memory of the table. The
remaining tables are negative or inconclusive, including the cardiovascular
dataset, which we had predicted to be positive for every model.

## 6 Lessons for memorization audits

**Prompting mode can change who remembers more.** We asked the Mistral-Nemo
pair for the same 142 Iris rows in both modes. In chat mode, Mistral-Nemo
reproduces 13 and Vikhr-Nemo 19 (p = 0.29); in completion mode, 51 and 32
(p = 0.003). The interaction is −18 points (95% CI [−28, −7], p = 0.001).
After rules R1–R4 the completion-mode gap is 36 against 24 of 103
(p = 0.029). Chat mode adds a system prompt, five examples from other
datasets, and each model's own template. Although this is one pair and one file, it shows that an audit conducted through a chat interface can measure the interface together with the memory.

**Ordered data need their own null.** Sorted exports, numbered series, and
hierarchical classifiers let a model predict the next row. Rules R1–R4
repair the test for whole rows; classifiers need a check at the level of the
content field, or a test that shows no neighbors (§5.3). We recommend reporting the
near-duplicate share of every file next to its result, and checking whether
other fields of a record already describe the field being asked for.

**A format that changes the task is not a memorization control.** Hiding
feature names and scales makes a task harder whether or not the data were
seen (§4). A contrast between seen and unseen data should rest on formats
that keep the task, or be reported per format.

## 7 What was confirmatory, and what changed

Hypotheses H1, H1b, and H2 are confirmatory and were preregistered on July
17, 2026. That date and those of Amendments 1–9 are attested by us; no third
party recorded them (Appendix C.2). H1 is confirmed by its rule, H1b finds no
change that survives correction, and H2 is not confirmed. H2e was added after
H2's first results and before any run on its files. It is confirmed by its
rule, but its strong form, positive for a Russian-centric model and negative
for every multilingual one, is not established: on the row cells the
multilingual models are positive too, and on names from codes Llama-3.1 is
inconclusive. The predicted rise of the rate with exposure is not supported.
The other analyses of §5.3 are exploratory; for GigaChat their thresholds
were fixed in advance. Rules R1–R5 were written after one scored run.

Two hypotheses produced no test. H3 needs three seen datasets per model; only
Qwen2.5 has them, and the preregistered power analysis gives at most 8% power
(Amendment 11). H4 cannot be posed in completion mode, which has no
instructions (Amendment 13). Appendix C lists all thirteen amendments and the
planned analyses that were not run.

## 8 Conclusion

The answer to the question in our title depends on the data. Iris is not
forgotten: Russian-centric models reproduce it as the multilingual models do,
and we detect no loss after adaptation to Russian. For Russian open data
published by a single source, we observe no reproduction above the null. The
Russian classifiers lie between these cases. Every model
continues ICD-10 and OKVED 2 by varying what it has just read, and only the
two families pretrained with a large Russian share also produce official names that the prompt does not suggest, in 2–11% of
cases under the strictest measures. We observed this in YandexGPT, fixed
criteria for GigaChat, and GigaChat met them; whether the cause is the volume
of Russian text cannot be decided from two families. The standard test alone
would have led to a different conclusion, that every model has memorized the
Russian ICD-10. A positive result on ordered data is informative only once
one has controlled for what the prompt already reveals.

## Limitations

**Two families, and what they stand for.** Training from scratch is not
enough to produce the classifier names: Mistral-Nemo, Qwen2.5, and Llama-3.1
were trained from scratch as well. What sets YandexGPT and GigaChat apart is
Russian text in pretraining, but we cannot separate its volume from crawl
sources that may reprint classifiers more often, from a tokenizer suited to
Russian [@rust2021tokenizer; @kharitonov2021bpe], or from other choices of
the two developers. ruadapt-Qwen, which has a Russian vocabulary and writes
no far name, speaks against the tokenizer alone, and YandexGPT, at 8B,
against model size. More Russian text predicts the same pattern
[@kandpal2023longtail], while volume alone does not explain memorization
across languages [@luo2025shared]. GigaChat's web data are 64% English and
26% Russian, so "Russian-pretrained" is a matter of degree. With two such
families against three others, no test at the level of families can be
significant (p = 0.1 at best). Other Russian-pretrained models with open
weights, such as ruGPT-3.5 13B, would be the natural next test.

**No unseen classifier.** Our post-cutoff control is a table of vacancies. How
often a fluent Russian model composes an official name it has never seen is
therefore unknown, and part of the counts in Table 4 may be of this kind.
Running the same measures on an English classifier would separate command of
the language from exposure.

**Base and instruct checkpoints.** The multilingual models and the
adaptations were run as instruct checkpoints only, while the
Russian-pretrained side includes base checkpoints, which reproduce more. The like-for-like comparison is between instruct models: YandexGPT differs from the others on both indicators there, and GigaChat on names from codes, while its 6 far names do
not differ significantly from any single model with 1–3. The base models
Mistral-Nemo-Base-2407, Qwen2.5-7B, and Llama-3.1-8B were not run.

**Exact official wording.** Exact match rewards the official phrase. After
*F41*, Vikhr-Nemo and T-lite write *Panic disorder* without the official
addition in brackets and score zero, while a right name under a wrong code
counts. An edit-distance bin has limits too: a far name can still
be suggested by the prompt, as the three shared entries of §5.3 show.

**Scale, precision, and decoding.** The models are small, and larger or
API-only Russian systems may differ. Every model ran in 4-bit precision; we
ran no cell at full precision. Greedy exact match gives a yes-or-no answer
per query and ignores what sampling could extract
[@hayes2025probabilistic]; likelihood-based tests could also detect more
[@oren2024proving; @shi2024detecting].

**Exposure is argued, not measured.** Except for OLMo's, no training corpus of
these models is public. Our proxies, GitHub code search and Wikipedia page
views, miss the pages that reprint classifiers. The H2 null therefore cannot
separate "never seen" from "seen and forgotten" [@jagielski2023forgetting;
@bordt2025forget].

**One prompt language and one control.** Prompts are file content alone in
completion mode and carry English instructions in chat mode. One post-cutoff
file cannot separate "never seen" from "rows of this shape are hard to
reproduce"; our negatives rest on the Iris positives obtained by the same
procedure and on the stated detection limits.

**Further notes.** Our Titanic file is byte-identical to the copy shipped
with `tabmemcheck`; our zeros on it contrast with the 194 of 250 that Bordt
et al. report for GPT-3.5. A recent release of `transformers` warns that the
pre-tokenizer pattern shipped with Mistral-Nemo and Vikhr-Nemo is incorrect.
On the one Wine row we compared, both patterns give the same tokens; we did
not rerun Iris.

## Ethics and data statement

All models are public. The tables are public or de-identified: classifiers,
registries of organizations and places, and course datasets. The vacancy
records of the control name employers, some of them sole proprietors listed
by their own names, and no applicants. Prompts and responses contain rows of
the tables, so call logs are released in full only for files whose license
permits it; for the others, rows are replaced by hashes (Appendix C.4). The
repository contains the preregistration and its amendments, the code from
model calls to scoring, the hashes of all models and files, and the logs. All
counts are recomputed from the logs by scripts that do not read the runs' own
results, and `bash paper/build.sh` regenerates every table and figure. Runs
that measured nothing are kept with their diagnosis.

## References

::: {#refs}
:::

## Appendix A. Per-cell results

Every table in the appendices is generated by `src/paper_appendix.py` from
the files in `results/`. A dash marks a cell that was not run; "inc."
marks an inconclusive cell, in which fewer than half of the answers had the
shape of a row of the table (Amendment 7). The floor applies only to cells
that are not significant: a significant cell is judged on its count,
whatever the share of well-formed answers.

### A.1 The Western canon, all four tests

<!-- include: paper/tables/appendix_a1_canon.md -->

*Table A1. YandexGPT and GigaChat ran the header test on Iris only, and OLMo
ran the canon only. Header: the verdict of the header test. Rows, library: exact
matches as `tabmemcheck` counts them, of 142 queries on Iris and up to 250
elsewhere. Rows, after rules: matches on the queries that R1–R4 keep at
τ = 0.10, with the p-value against the R2 null. Feature: exact matches of
the feature that Bordt et al. designate; Iris has none. First token: matches
on the first token of the next row, with the p-value against the better of
the two predictors that see only the prompt, the most common token and the
previous row's token (Amendment 6). The first-token test runs only on the three
files whose first column cannot be predicted from the rows above it (the
library's independence precheck). Feature and first token were
run for the three multilingual models, the three adaptations and OLMo; the
YandexGPT and GigaChat plans hold row completion and, on Iris, the header
test. No feature cell exceeds one match. For the Nemo pair, the zero cells
of Wine, Diabetes, Titanic and Adult give the library's own query count,
since a zero needs no rescoring.*

<!-- include: paper/tables/appendix_a1_first_token_pairs.md -->

*Table A2. First-token accuracy, the second preregistered signal of H1b, for
each adaptation and its parent on identical prompts, before R1–R4. The three
files are those on which the first-token test runs. No difference is
significant.*

H1b also has a graded secondary outcome (Amendment 3), the mean normalized
edit distance between the answer and the true row. On the 103 Iris queries
it is 0.111 for Mistral-Nemo and 0.174 for Vikhr-Nemo, and 0.085 for
Qwen2.5, 0.060 for T-lite, and 0.082 for ruadapt-Qwen. For the first two
pairs it moves in the direction of the exact matches; ruadapt-Qwen is as
close to the true rows as its parent although it reproduces fewer of them
exactly. With four or five files per pair, a Wilcoxon test on this outcome
cannot reach p < 0.05 (observed p = 0.125, 0.44, and 0.44). Between the two
Qwen adaptations, T-lite reproduces 26 Iris rows that ruadapt-Qwen does not,
and ruadapt-Qwen 9 that T-lite does not (p = 0.006, exploratory).

### A.2 Single-source Russian files (H2)

<!-- include: paper/tables/appendix_a2_h2.md -->

*Table A3. Rows reproduced after R1–R4, per model. Nemo: Mistral-Nemo; YaGPT
b, i: YandexGPT base, instruct; Giga b, i: GigaChat base, instruct. Kept: queries that R1–R4
keep, the same for every model because R1 reads only the prompt and the
truth. Null: the R2 null rate. Needed: the fewest reproduced rows that would
reject the null at p < 0.05. 80% power: the true reproduction rate at which
a cell reaches that count with probability 0.8; with Holm, the same at the
strictest step of the correction over the family's 38 cells. OOM: the
model ran out of T4 memory; the retail chains have 1,335 characters per row
on average, and the models marked with a dash were not run on them. The fresh
control lies outside the family. All 36 header tests fail.*

### A.3 Russian high-exposure tables (H2e)

<!-- include: paper/tables/appendix_a3_h2e.md -->

*Table A4. Every cell of the joint H2e family: matches after R1–R4 for row
completion, exact matches of the designated feature for feature
completion. Bold: positive, that is, significant after the Holm correction
over the family's 136 cells and, for row completion, with at least one
witness value reproduced (R3). GigaChat ran the core scope of its
amendment (Amendment 10).*

<!-- include: paper/tables/appendix_a3_h2e_positive.md -->

*Table A5. The positive cells of Table A4. Witness: witness values
reproduced, of those that the true rows of all record queries contain and
their prompts do not show, counted before R1; for the two classifiers the
witness column is the name. Well-formed: the share of
answers in the shape of a row or of the feature. The p-values are against
the R2 null for row completion and against the conditional baseline for
feature completion, which is the lookup baseline for names from codes; Holm
p is adjusted over the family.*

### A.4 Classifier rows by distance from the prompt

For each query, the distance is the normalized Levenshtein distance between
the name in the true next row and the closest name among the eight prompt
rows. The bins were fixed on the Mistral-Nemo pair, before any other model
ran on these files. Each cell gives the names reproduced, then in brackets
the whole rows reproduced, of the queries in the bin. The last column of
the ICD-10 table is the far bin of §5.3.

<!-- include: paper/tables/appendix_a4_bins_mkb10_v2.md -->

*Table A6. Russian ICD-10 row completion by distance bin.*

<!-- include: paper/tables/appendix_a4_bins_okved2.md -->

*Table A7. OKVED 2 row completion by distance bin.*

![**Figure A1.** The two content measures of §5.3 for every model that ran
them. Dashed lines: the criteria that Amendment 10 fixed for GigaChat.
Dotted lines: the pooled rate of the six other models
(left) and the lookup baseline (right).](paper/figures/classifier_text.png)

*Shared entries.* The seven far names of the six other models are *N43.4
Spermatocele* (Mistral-Nemo, Vikhr-Nemo, Qwen2.5, T-lite), *E78.5
Hyperlipidemia, unspecified* (Mistral-Nemo, Vikhr-Nemo), and *Q30.8 Other
congenital malformations of nose* (Vikhr-Nemo). In all three every content word of the name already appears in the prompt, and all four Russian-pretrained models write all three. This fixes the overlap of every
pair, so the exact McNemar tests on identical prompts are known. Each
Russian-pretrained model writes every far name of the others. For YandexGPT,
base and instruct alike, p ≤ 6 × 10^−5^ against each of the six. For
GigaChat base p is 0.004 against Llama-3.1 and ruadapt-Qwen, 0.008 against
Qwen2.5 and T-lite, 0.016 against Mistral-Nemo, and 0.031 against Vikhr-Nemo;
for GigaChat instruct it is 0.031, 0.063, 0.125, and 0.25 in the same order.
None of these tests is corrected.

*New words.* Content words are compared by stem (their first five letters). In 11 of the 121 far queries
every content word of the next name already appears in the prompt; there
YandexGPT base and instruct write 7 and 6 names, GigaChat base and instruct 4
and 3, and the six others 0–3. In the other 110 the counts are 11, 12, 5, and
3 against zero for each of the six (exchange test p = 5 × 10^−7^,
1 × 10^−7^, 0.002, and 0.03).

*The exchange test* of §5.3 treats the three base families of the other
models (Mistral, Qwen, and Llama) as three units; a family scores on a query
if any of its members does. Within each query the model under test is
exchanged with these units, which gives an exact distribution of its count,
and the p-value is twice the upper tail.

<!-- include: paper/tables/appendix_a4_description.md -->

*Table A8. Names from codes in OKVED 2, split by whether the prompt shows the official description of the class. Exact: names matched under the library's
reading. Unread: answers that start with a blank line or omit the field's
name, which the library does not score. First line: exact names when the
first line of every answer is read. Close: first lines whose similarity to
the official name is at least the given value; in brackets, the count
expected if the answers were paired with the names of other records.*

*The measures with the files exchanged.* On names from codes in ICD-10,
YandexGPT instruct names 10 of 250, GigaChat base and instruct 3 each, and
the six others none; the library could read none of YandexGPT base's answers.
On far names in OKVED 2, YandexGPT writes 9 and 10 of 116 and the six others
2–6 (Table A7); GigaChat did not run that row test.

Nothing suggests that the models saw this particular export of ICD-10: no
model reproduces the identifier of the higher-level record or the code
prefix that only the export contains. But the prompt omits them in only 11
and 2 queries, too few to rule it out.

## Appendix B. The near-duplicate rule at four thresholds

R1 drops a query when its true next row lies within normalized Levenshtein
distance τ of a prompt row. The verdicts of §5 use τ = 0.10. Table B1
gives every row-completion cell with at least one match at some threshold;
the other cells are zero at every threshold.

<!-- include: paper/tables/appendix_b_tau.md -->

*Table B1. Matches of kept queries at each threshold. Bold: p < 0.05
against the R2 null, before the Holm correction and the witness rule.*

No cell of the H2 family clears the Holm correction at any threshold, even
on its count alone. In the H2e family, judged the same way, the threshold
moves the verdicts as §3.3 predicts. At τ = 0.05, one row cell clears the correction that does
not at τ = 0.10: the Moscow street register for YandexGPT base, with
11 matches of 250. Nine of the 11 are on queries whose true row lies
between 0.05 and 0.10 of a prompt row, and at τ = 0.10 the cell keeps 2 of
216. In the other direction, 10 of the 18 positive row cells survive at
τ = 0.20 and 7 at τ = 0.30; by Amendment 7 the 11 that do not hold over the
whole range are threshold-dependent. At τ = 0.30 the only ICD-10 cells left
belong to Russian-pretrained models, the two YandexGPT models and GigaChat base,
with 7, 5 and 4 of 105 queries, in line with the content
measures of §5.3. On Iris the stricter thresholds keep 9 and 2 of 142
queries, too few to judge.

## Appendix C. Deviations, amendments, and data

### C.1 Amendments to the preregistration

| no. | date | what changed | why | written |
|---|---|---|---|---|
| 1 | 2026-08-11 | Russian file list frozen with hashes | as promised in the preregistration | before any model saw the files |
| 2 | 2026-08-11 | canon refrozen with Unix line endings | Windows conversion; no measurement affected | before the canon runs |
| 3 | 2026-08-11 | graded secondary outcome for H1b; number normalization; chat-template asymmetry logged | most canon cells were zero in the gate run of a 7B model | after that gate run, before the main canon runs |
| 4 | 2026-08-14 | parameters of Bordt et al.'s code for open models; the 2 × 2 comparison of prompting modes, with a rule for switching | weak results in chat mode; the authors' own code | after the chat-mode pilot, before the 2 × 2 comparison |
| 5 | 2026-08-15 | detection limit beside every zero; a second fresh control | power; interpretability | before the Russian runs |
| 6 | 2026-09-07 | first-token baseline from the data; H4a only under chat; H3 precondition | the library's baseline depended on the model | after six first-token cells had been scored |
| 7 | 2026-09-09 | rules R1–R5, witness columns | registry structure (§3.3) | after one session on the Russian files had been scored |
| 8 | 2026-09-09 | YandexGPT and GigaChat added; OLMo as method check | open weights released | before these models ran |
| 9 | 2026-09-18 | nine high-exposure Russian tables (H2e) with predictions | single-source files negative | before any H2e run |
| 10 | 2026-12-18 | GigaChat scope; prediction with thresholds | a three-times-slower model | before GigaChat's first valid run |
| 11 | 2026-12-18 | H3 not testable at the preregistered power; second fresh control withdrawn | power analysis; no positive H2 cell | after the canon and Russian runs |
| 12 | 2026-12-19 | a session may queue more runs than it can finish | scheduling only; no measurement affected | — |
| 13 | 2026-12-19 | H4 withdrawn | cannot be posed in completion mode | after the canon and Russian runs |

*Table C1. Amendments, in the repository under `amendments/`.*

*The switch to completion mode.* Amendment 4 set the rule before the 2 × 2
comparison ran: completion mode becomes primary if it lifts row completion
"materially above chat mode (any dataset moving from ≤0.05 to ≥0.20)". Iris
rose from 9% to 36% for Mistral-Nemo (Fisher p = 7 × 10^−8^) and from 13% to
23% for Vikhr-Nemo (p = 0.06). We read the condition as met, although not in
the numbers of the parenthesis, since chat mode already stood at 9%. The
report on the comparison records this reading.

**Decision rules and outcomes.**

| claim | origin | decision rule | outcome |
|---|---|---|---|
| H1 | preregistered | at least one Russian-centric model positive on at least 2 of 6 canon files | confirmed; in substance Iris and the Diabetes header |
| H1b | preregistered; graded outcome from Amendment 3 | paired comparison per file; Wilcoxon across files | no paired change survives Holm; the Wilcoxon test is uninformative |
| H2 | preregistered | refuted if all cells are negative, the positive control passed, and the control file stayed negative | not confirmed: 36 negative, 2 inconclusive |
| H2e | Amendment 9 | at least one Russian-centric model positive on a classifier or reference table | confirmed; the strong form (no multilingual model positive) is not established |
| H2e, exposure | Amendment 9, prediction | the rate rises with exposure | not supported |
| content measures | singled out after YandexGPT | — | exploratory |
| GigaChat | Amendment 10, exploratory with fixed criteria | at least 14 of 250 names from codes and at least 4 of 121 far names, each significant, by at least one model each | met by both models |
| H3 | preregistered | difference in differences of at least 3 points, permutation p < 0.05 | withdrawn: at most 8% power in the case as measured (Amendment 11) |
| H4 | preregistered | McNemar over verdicts, or Wilcoxon with a median drop of at least 25% | withdrawn (Amendment 13) |

*Table C2. Status of every hypothesis and claim.*

### C.2 Other departures from the plan

**Not run.**

- The multiple-choice probes of Silvestri et al. on transformed copies of the
  Russian files, and the planned checks of knowledge against memorization.
- Feature completion on the five single-source files, which Amendment 6
  deferred to cells where row completion found something; and the first-token
  test, whose precheck none of these files passed.
- Row completion on California Housing.
- Few-shot accuracy by prompt language (H4b), and the reporting of
  majority-class lift planned for H3.
- The rank correlation between exposure and hit rate announced in Amendment
  9: with nearly all rates at zero we report the comparison in words only.
- The second post-cutoff control, a twin built like the registry files. It
  could only have invalidated positive H2 cells, and there are none
  (Amendment 11).

**Reduced.** One serialization of each file and one seed instead of four and
three. Verbatim memorization is defined on the published file, and greedy
decoding at pinned revisions proved deterministic: the ten row-completion
cells of the Mistral-Nemo pair on the canon, repeated four days later, gave
identical counts.

**Added without an amendment.** The lookup baseline of names from codes was
fixed before the first OKVED 2 feature run, but in a report. The check that
an answer has the shape of a row was changed from counting delimiters to
parsing CSV after quoted fields broke the count; this moved one cell from
inconclusive to negative (retail chains, YandexGPT instruct). The split of OKVED 2 by description, the count of close names, and the count of far names with a new word were made on December 22–23, 2026, after all runs reported here.

**Written after seeing data.** Amendment 7 (rules R1–R5) followed one scored
run on the Russian files; its witness columns for the city reference were
chosen after that run had shown the models reproducing 10–23% of the public
address and territorial codes but none of the file's own identifiers.
Amendment 6 fixed the first-token baseline after six cells had been scored
with the library's.

**A recovered result file.** In the last session two GigaChat runs started in
the same second and wrote to the same file names. The call log kept every
call of both, but the result file of one run was overwritten. Its counts
were rebuilt from that run's console log and checked against an independent
rescoring of the call log; the script is in the repository.

**Dates.** The dates of the preregistration and of Amendments 1–9 are
attested by the author: these files entered the present repository in one
commit on December 13, 2026. Amendment 10 was committed on December 18 at
14:51 UTC, and the first valid GigaChat run started at 15:38 UTC. On December
19 the commit messages were rewritten; file contents and commit dates were
kept, except that the last commit was split into four.

### C.3 Properties of the files

<!-- include: paper/tables/appendix_c_files.md -->

*Table C3. Size and shape of the files used for row completion. Near-duplicate
queries: those that R1 drops, of the queries sampled. Longer rows with more
digits are harder to reproduce exactly, so zeros on different files are not
equally strong evidence. Detectable rate: the true reproduction rate at which
the row test of one model rejects the null at p < 0.05 with probability 0.8,
before any correction. The share for ICD-10 is that of the sampled queries;
over the whole file it is 9.4%, the figure that R5 uses.*

### C.4 Data sources and licenses

| dataset | source | license or status | call logs released |
|---|---|---|---|
| Iris, Wine, Adult | UCI ML Repository | CC BY 4.0 | full |
| Diabetes | OpenML 37 | public | full |
| Titanic | Kaggle; shipped with `tabmemcheck` | competition data, redistributed by the library | full |
| City reference | HFLabs (GitHub) | CC BY-SA 4.0 | full |
| Federal domains | Infoculture (GitHub) | CC BY-SA 3.0 | full |
| Moscow land plots, retail sites (2013) | data.mos.ru, via the Infoculture mirror | CC BY 4.0; reproduction allowed with a link to the portal‡ | full |
| Moscow metro, streets (2022) | data.mos.ru | CC BY 4.0; reproduction allowed with a link to the portal‡ | full |
| ICD-10 (Russian ed.) | St Petersburg open-data portal | city terms for open data: free reuse with a link to the source‡; WHO classifications under CC BY-ND 3.0 IGO | full |
| OKVED 2, OKSM, OKPDTR | St Petersburg open-data portal | city terms for open data: free reuse with a link to the source‡ | full |
| Vacancies 2026 | Rabota Rossii open data | federal open data, attribution required‡ | full |
| Cardio, Telecom churn | mlcourse.ai (GitHub) and Kaggle | CC BY-NC-SA 4.0 | full, same license |
| Retail chains | Kaggle | no license stated | rows replaced by hashes |
| Alice sessions | Kaggle InClass competition | competition rules‡ | rows replaced by hashes |

*Table C4. Sources and licenses, checked on December 21, 2026, except the
entries marked ‡, whose terms are still to be re-read on the publisher's page before submission.*

## Appendix D. Training data and exposure

### D.1 What the developers report about training data

| model | source of the last column of Table 1 |
|---|---|
| Mistral-Nemo | model card of Mistral-Nemo-Base-2407 (Hugging Face) |
| Qwen2.5 | model card of Qwen2.5-7B-Instruct; Qwen2.5 technical report [@qwen2024qwen25] |
| Llama-3.1 | The Llama 3 Herd of Models [@grattafiori2024llama3] |
| OLMo | model card of OLMo-7B [@groeneveld2024olmo]; Dolma [@soldaini2024dolma] |
| Vikhr-Nemo | model card of Vikhr-Nemo-12B-Instruct-R-21-09-24 |
| T-lite | model card of T-lite-it-1.0 |
| ruadapt-Qwen | model card; Tikhomirov and Chernyshev [@tikhomirov2024ruadapt] |
| YandexGPT-5 Lite | model card of YandexGPT-5-Lite-8B-pretrain; Yandex's technical post on Habr (article 885218) |
| GigaChat | model card of GigaChat-20B-A3B-base; GigaChat technical report [@gigachat2025], which covers the family |

*Table D1. The quotes and links are in `reports/E2_CORPUS_COMPOSITION.md`.*

### D.2 Exposure proxies

<!-- include: paper/tables/appendix_d_exposure.md -->

*Table D2. GitHub code-search counts of files containing each of two fixed
row fragments of the file, and of files carrying the file's name where the
name is distinctive (generic names such as `city.csv` are not counted),
measured on 18 September 2026, before any H2e run (Amendment 9). Wikipedia:
2025 page views of the Russian Wikipedia article on the table's subject. A
dash: not counted.*
