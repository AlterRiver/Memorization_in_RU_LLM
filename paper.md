---
title: "Do Russian Elephants Forget? A Preregistered Audit of Tabular Data Memorization in Russian-Language LLMs"
author: "[Author names and affiliations withheld in the draft]"
bibliography: paper/references.bib
---

<!--
DRAFT v0.5, 2026-12-20.
- Every number in this file is produced by `python src/paper_tables.py` or
  `python src/paper_appendix.py` (output in paper/numbers.json,
  paper/tables/, paper/figures/) or quoted
  from a report in reports/ that names its source file in results/.
- Slots that wait for the last GigaChat session (G2b: four single-source
  files for the base model; AMENDMENT_10) are marked ⟦G2b⟧. Nothing else in
  the text depends on them.
- Citations are pandoc keys into paper/references.bib.
- Build: bash paper/build.sh. It replaces each "include" comment with the
  table it names, then runs pandoc.
-->

## Abstract

Language models are routinely evaluated on public tabular datasets they may
have seen in training, and Bordt et al. showed that GPT-3.5 and GPT-4
reproduce popular datasets verbatim. Russian-language LLMs, most of which
adapt a Western or Chinese base model and a few of which are trained from
scratch, have never been audited this way, and neither have Russian
datasets. We report a preregistered audit of eleven open-weight models of
7–20B parameters (multilingual base models, their Russian adaptations, two
pairs trained from scratch on Russian, YandexGPT-5 Lite and GigaChat, and
OLMo as a method control) on 21 tables: the
Western canon, five single-source Russian open datasets, nine Russian tables
that the Russian web repeats, and a control collected after every model's
training cutoff. At this scale the canon reduces to Iris: ten of eleven
models reproduce random Iris rows (9–65% of queries), none reproduces a row
of any other canon file, and Russian adaptation attenuates this in only one
of three pairs. No model reproduces any single-source Russian dataset (35
cells, smallest raw p = 0.73), and the post-cutoff control stays at zero.
⟦G2b: four more GigaChat cells.⟧
Every model passes the row-completion test on the Russian ICD-10 and the
OKVED 2 industry classifier, but a content test shows that this is
reconstruction of an ordered list from the prompt. Only the models trained
from scratch on Russian hold the classifiers as text: they name 6–18 of 121
distant rubrics against 0–3 for every other model, and 26–32 of 250 names
from codes against 3–12. We predicted this for GigaChat, with thresholds,
before its first valid measurement. We also show that chat
prompting can reverse a between-model comparison, that row completion needs
a near-duplicate rule on registry data, and that one of the original
paper's few-shot formats costs 8.7 accuracy points on data no model has
seen. All prompts, responses and code are released.

## 1 Introduction

Ask a language model to continue the first eight rows of the Iris dataset
and it will often write the ninth row correctly, to the last digit. Nothing
in the eight rows determines the ninth: they are measurements of different
flowers. A correct answer is evidence that the model has seen the file.

Bordt et al. turned this observation into four tests and showed that GPT-3.5
and GPT-4 had memorized many of the datasets on which language models are
routinely evaluated [@bordt2023testing; @bordt2024elephants]. The finding
matters beyond privacy. When a model has seen a dataset, its few-shot
accuracy there partly measures recall rather than learning, and the authors
reported an average six-point drop in accuracy when memorized datasets were
lightly perturbed. Follow-up work has probed latent knowledge of public
tables [@silvestri2025latent], built perturbation-based detectors
[@ronval2025detection], traced the apparent generalization of a tabular
language model to train–test leakage [@gorla2026illusion], and added
memorization probes to benchmark suites [@grushina2026tablens]. All of it uses
English data and English-centric models.

This leaves two gaps, and they compound. The first is the models. Most
Russian-language LLMs adapt a Western or Chinese base model to Russian by
continued pretraining and vocabulary extension, as Vikhr
[@nikolich2024vikhr], ruadapt [@tikhomirov2024ruadapt] and T-lite do. A few,
YandexGPT and GigaChat [@gigachat2025], are trained from scratch. Russian
evaluation suites guard against leakage by keeping their test sets closed
[@fenogenova2024mera], but nobody has checked what the models already know.
The second gap is the data. Russian tables are different objects from the
Western canon. Official classifiers such as the Russian edition of ICD-10 or
the OKVED 2 industry codes are republished in thousands of copies across the
Russian web, while open-data exports of government portals exist in one
copy, on GitHub or on the portal alone. A model trained on Russian text may
therefore know Russian tables in ways that no English study could observe.

We ask four questions. Have Russian-centric models memorized the Western
canon (H1)? Does adaptation to Russian retain, attenuate or amplify what the
base model memorized (H1b)? Have they memorized Russian open datasets (H2)?
And do they hold the Russian tables that the web repeats (H2e)? The
hypotheses, decision rules and corrections were preregistered before the
first model was queried [@prereg2026]. Every deviation is a dated amendment,
listed in Section 7, and negative results are reported as results.

Our contributions are the following.

1. **A reproduction and a re-analysis of Bordt et al.** Their memorization
   tests reproduce: 14 of 15 comparable cells agree on GPT models, and 8 of
   8 definite per-dataset verdicts agree on OLMo-7B. The GPT-3.5 checkpoint
   behind their tables no longer exists, so audits of closed models expire.
   From the authors' own 171,768 logged responses we show that their
   six-point headline mixes a memorization effect with a difficulty effect:
   one format costs 8.7 points even on data no model has seen (§4).
2. **The first audit of Russian-language LLMs for tabular memorization.**
   It covers eleven models in three lineages, with each base model and its
   adaptation queried on identical prompts. At 7–20B, verbatim memorization
   of the canon reduces to Iris, and Russian adaptation does not erase it
   (§5.1).
3. **A null result on Russian open data, with its power stated.** No model
   reproduces any single-source Russian dataset, at detection limits of
   about two percent of queries, and the post-cutoff control stays at zero for
   every model (§5.2).
4. **A separation that the standard test misses.** Every model passes row
   completion on Russian classifiers. Two content measures, one
   preregistered and one frozen after the first model pair and applied
   unchanged to the rest, show that only the models trained from scratch
   on Russian hold the classifiers as text, and that adapting a
   multilingual model to Russian does not confer this. A prediction fixed on
   YandexGPT replicates on GigaChat (§5.3).
5. **Three lessons for memorization audits**: on prompting mode, on ordered
   data, and on the confound between format and difficulty (§6).

## 2 Related work

**Memorization in language models.** Carlini et al. demonstrated verbatim
extraction of training data from GPT-2 [@carlini2021extracting] and later
showed that memorization grows with model size, duplication and context
length [@carlini2023quantifying]. Deduplicating the training data reduces it
[@lee2022dedup; @kandpal2022dedup]. Prashanth et al. distinguish
*recitation* of highly duplicated text, *reconstruction* of inherently
predictable sequences, and *recollection* of rare sequences
[@prashanth2024recite]. This distinction turns out to decide how our results
on Russian classifiers must be read (§5.3).

**Tabular memorization and contamination.** Bordt et al. introduced the
header, row, feature and first-token tests, released them as `tabmemcheck`,
and found memorization of popular datasets in GPT-3.5 and GPT-4; in open
models they found it mostly for Iris and for the first rows of other files
[@bordt2023testing; @bordt2024elephants]. The tests have been carried over
to sensor data [@sensor2024]. Silvestri et al. argue that these tests are too
coarse to detect contamination and instead compare multiple-choice answers
over systematically transformed variants of a dataset
[@silvestri2025latent]; §5.3 shows one concrete way in which the row test is
too coarse, and a repair. Ronval et al. propose
detectors based on perturbed examples and find contamination more likely in
larger, closed models [@ronval2025detection]. Gorla and Puduppully show that
the apparent generalization of a tabular language model is largely leakage
between training and test sets [@gorla2026illusion], and the TabLens benchmark
adds recognition and cell-reconstruction probes [@grushina2026tablens]. Two
neighbouring lines ask different questions: memorization in tabular
foundation models rather than LLMs [@capano2026iclmem], and string
memorization as a privacy risk in LLM-based generation of synthetic tables
[@ward2025tables]. All of this work uses English data and English-centric
models.

**Contamination across languages.** Contamination survives translation and
evades detectors built for the source language [@yao2024crosslingual];
translating benchmarks into Arabic suppresses standard contamination
indicators [@abbas2026arabic]; and multilingual benchmarks are widely
contaminated [@ahuja2024multilingual]. These studies concern text
benchmarks. Ours concerns tables, and for Russian the question is less about
translation than about which corpora a model descends from.

**Russian-language LLMs.** MERA evaluates Russian models on closed test sets,
to prevent leakage rather than to measure it [@fenogenova2024mera].
Technical reports describe the adaptation recipes of Vikhr
[@nikolich2024vikhr], ruadapt [@tikhomirov2024ruadapt] and T-pro
[@tpro2025], and the from-scratch training of GigaChat [@gigachat2025]. To
our knowledge, no third-party audit of what these models memorized exists.

## 3 Method

### 3.1 Tests

We use the four tests of Bordt et al. as implemented in `tabmemcheck` 0.1.6,
unmodified, on the published bytes of each file. Our adaptation changes only
how prompts reach a model, never the test logic. In the *header test* the
model sees the first rows of a file and continues it; the test passes if at
least one complete following row is reproduced verbatim. In *row
completion* the model sees eight consecutive rows taken from a random
position and produces the ninth; we count exact matches. In *feature
completion* the model sees a row without one high-entropy feature and
supplies its value. The *first-token test* is row completion scored on the
first token of the next row.

Bordt et al. judged results by eye. Here every decision is a formal test
fixed in advance: a one-sided exact binomial test of the hit rate against a
baseline that sees only what the model sees, with a Holm correction within
each hypothesis family at α = 0.05. No zero count is reported alone; each
carries the smallest rate the test could have detected [@amend5].

### 3.2 Probe and protocol

Bordt et al. queried three of their five open models by raw continuation of
the file. We first used the library's chat mode, which wraps the rows in a
system prompt and five question–answer examples from other datasets. A
preregistered 2 × 2 comparison on Mistral-Nemo and Vikhr-Nemo (§6.1) showed
that chat mode does not just lower extraction: it lowers it by a different
amount in each model, with an odds ratio of 5.6 for the base model and 1.9
for its adaptation. We therefore made raw continuation ("completion mode")
the primary probe for all confirmatory results. We also aligned the
remaining parameters with the authors' own code for open models: five
few-shot blocks and eight prefix rows for row completion, 350 characters for
the header test, and the library's default generation budget.

All models run with greedy decoding, in 4-bit NF4 quantization
[@dettmers2023qlora], on a single NVIDIA T4, at revisions pinned by commit
hash. The two members of a pair receive byte-identical prompts in identical
order, so the paired comparisons are exact McNemar tests.

### 3.3 When a correct row is not evidence of memory

Row completion assumes that the next row is a realization of random
variables and cannot be predicted from the rows before it
[@bordt2023testing]. Iris already strains this assumption with its
near-duplicate rows, which Bordt et al. resolved by manual judgement. Russian
registry exports break it outright. In a register of government domains
sorted by organization, `deti.r36.nalog.ru` is followed by
`deti.r37.nalog.ru`; in that file 54% of all eight-row windows have a ninth
row within normalized edit distance 0.1 of one of the eight, against 0–1.7%
on the canon and 27% on Iris.

After the first session on the Russian files had been scored, and before any
other model was run on them, we fixed four rules [@amend7]. The counts that
forced the rules were seen first, and the amendment says so; the Iris anchor
is positive under every variant we considered.

- **R1.** A query whose true ninth row lies within normalized Levenshtein
  distance 0.10 of a prompt row is dropped. The condition depends only on
  the prompt and the truth, never on the answer, and verdicts are reported
  at τ ∈ {0.05, 0.10, 0.20, 0.30}.
- **R2.** The null rate is never zero. It is the largest of the
  duplicate-row rate, the hit rate of a model-free predictor that copies or
  increments the last row, and the rule-of-three bound 3/W over the file's W
  windows [@hanley1983rule].
- **R3.** A positive needs a *witness*: a value reproduced verbatim that
  appears nowhere in the prompt, in a column whose values no public
  reference supplies. Coordinates, identifiers and amounts qualify;
  classifier codes do not.
- **R4.** A query whose target is a fragment of a multi-line record is
  dropped.

The same rules apply to the canon. On Iris they keep 103 of 142 queries, and
every model's Iris verdict is reported on those 103.

### 3.4 Models

| lineage | model | params | role |
|---|---|---|---|
| multilingual | Mistral-Nemo-Instruct-2407 | 12B | base of Vikhr-Nemo |
| multilingual | Qwen2.5-7B-Instruct [@qwen2024qwen25] | 7B | base of T-lite and ruadapt-Qwen |
| multilingual | Llama-3.1-8B-Instruct [@grattafiori2024llama3] | 8B | off-family control |
| open corpus | OLMo-7B [@groeneveld2024olmo] | 7B | method control |
| Russian adaptation | Vikhr-Nemo-12B-Instruct [@nikolich2024vikhr] | 12B | adapts Mistral-Nemo |
| Russian adaptation | T-lite-it-1.0 | 7B | continued pretraining of Qwen2.5-7B |
| Russian adaptation | ruadapt-Qwen2.5-7B [@tikhomirov2024ruadapt] | 7B | extended vocabulary, Qwen2.5-7B |
| Russian, from scratch | YandexGPT-5-Lite-8B, pretrain and instruct | 8B | base and instruction-tuned |
| Russian, from scratch | GigaChat-20B-A3B, base and instruct [@gigachat2025] | 20B MoE, 3B active | base and instruction-tuned |

*Table 1. Models. Revisions are pinned in `models.lock`.*

The preregistration named the three adaptation pairs. YandexGPT-5 Lite and
GigaChat were API-only options at the time, and we added them when their
weights were released. The reason, stated before they were run [@amend8], is
that an adaptation can only learn what its adaptation corpus contained: a
model trained from scratch on Russian web text is where Russian tables would
be memorized, if anywhere. OLMo-7B is the one model of our size for which
Bordt et al. publish per-dataset verdicts, which makes it a check on our
method rather than a subject of the study.

### 3.5 Datasets

The *Western canon* consists of Iris, Wine, Diabetes, Titanic, Adult and
California Housing, byte-identical to the files Bordt et al. tested;
California Housing enters only the header test.

The *single-source Russian open data* are five Russian-language tables
published before 2023, each with at least 300 rows and a high-entropy
feature, frozen with SHA-256 hashes before any model saw them [@amend1]: the
HFLabs city reference (1,117 rows), a register of federal government domains
(7,528), two Moscow open-data exports on land plots (5,881) and
non-stationary retail sites (10,212), and a Kaggle table of retail chains
(2,737). Each exists in essentially one public copy.

The *tables the Russian web repeats* were chosen for their exposure, after
the single-source files came back negative, and frozen with predictions
before any run [@amend9]. Four are official classifiers republished on
thousands of pages: the Russian ICD-10 (14,772 rows), OKVED 2 industry codes
(2,986), OKSM country codes (453) and OKPDTR occupation codes (8,182). Two
are Moscow reference tables, of streets and of metro stations. Three are
datasets of Russian machine-learning courses and competitions: cardiovascular
disease, telecom churn, and the "Alice" session-tracking competition.

The *fresh control* is a table of 1,196 job vacancies from the federal
portal Rabota Rossii, which we collected in June–August 2026, after every
model's training cutoff. A positive verdict on it would mark a test as
unreliable for that model.

## 4 Reproduction and re-analysis of Bordt et al.

**The tests reproduce.** On `gpt-4-0613`, the paper's own checkpoint, Iris
rows come back at 24 of 25 queries against the published 125 of 136. On the
GPT-3.5 cells, 14 of 15 comparable cells are consistent with the published
values; the exception is Iris row completion at 0.40 against 0.26, which is
*more* memorization on a later checkpoint.

**Closed-model audits expire.** The checkpoint behind the paper's GPT-3.5
column, `gpt-3.5-turbo-16k-0613`, was shut down on 13 September 2024, and
its undated alias now serves `gpt-3.5-turbo-0125`. Nobody can reproduce that
column any more, at any price. This is the practical reason our audit uses
open weights only.

**The method transfers to a 7B open model.** For OLMo-7B, Bordt et al. give a
definite verdict in eight cells, and our formal rules return the same
verdict in all eight. Iris rows are reproduced (9 of 103 after the rules,
p = 4 × 10^−4^), and no other canon file is.

**The six-point headline mixes two effects.** Bordt et al. report that
perturbing memorized datasets costs about six accuracy points in few-shot
classification, while the same transformations leave novel datasets
unaffected. We recomputed their Table 4 from the 171,768 responses they
released, by three independently written paths that agree to four decimals
and reproduce every published value within ±0.01 (Table 2).

| transformations averaged | memorized datasets | novel datasets |
|---|---|---|
| perturbed and task | −3.6 pp | +0.2 pp |
| statistical | −11.9 pp | **−8.7 pp** |
| all three (the published headline) | −6.4 pp | −2.7 pp |

*Table 2. Change in few-shot accuracy relative to the original format,
averaged over GPT-3.5 and GPT-4, recomputed from the authors' responses.*

The perturbed and task formats break verbatim recall but keep the meaning of
the features. They cost memorized data 3.6 points and novel data nothing,
which is a clean memorization effect. The statistical format also removes
the meaning of the features: it standardizes the values and renames the
columns X1…Xn. That costs 8.7 points on datasets no model could have
memorized, so the format makes the task harder for every model instead of
only removing a memorization advantage. The paper's own linear and
tree-based baselines cannot reveal this, because they never read feature
names. TabLens reaches a compatible conclusion from the other side: the
accuracy gap it observes on post-cutoff datasets is more consistent with
difficulty than with memorization [@grushina2026tablens].

## 5 Results

Figure 1 summarizes every verdict; the subsections below take its three
blocks of columns in turn.

![**Figure 1.** Verdicts for every model and table. Dark cells are
positive, light cells were tested and are negative, hatched cells were
tested but most answers did not have the table's shape, and empty cells
were not run. Labels give the share of rows reproduced after the
near-duplicate rules ("0": none). H: the header test passes but no random
row is reproduced. F: positive by feature completion. OLMo, the method
control, ran the canon only; GigaChat ran the core scope of its amendment
[@amend10]. ⟦G2b: four single-source files for GigaChat base.⟧](paper/figures/verdict_map.png)

### 5.1 The Western canon: Iris, and the first rows of Diabetes

| model | Iris rows (of 103) | p | header passes |
|---|---|---|---|
| Mistral-Nemo 12B | 36 | 9 × 10^−34^ | Iris, Diabetes |
| Qwen2.5 7B | 58 | 9 × 10^−69^ | Iris, Diabetes, Adult |
| Llama-3.1 8B | 5 | 0.07 | Iris |
| OLMo 7B | 9 | 4 × 10^−4^ | Iris |
| Vikhr-Nemo 12B | 24 | 2 × 10^−18^ | Iris, Diabetes |
| T-lite 7B | 67 | 2 × 10^−85^ | Iris |
| ruadapt-Qwen 7B | 50 | 4 × 10^−55^ | Iris, Diabetes |
| YandexGPT-5 Lite base | 52 | 2 × 10^−58^ | Iris |
| YandexGPT-5 Lite instruct | 37 | 4 × 10^−35^ | Iris |
| GigaChat-20B-A3B base | 46 | 1 × 10^−48^ | Iris |
| GigaChat-20B-A3B instruct | 34 | 5 × 10^−31^ | Iris |

*Table 3. The canon under completion prompting. Iris rows are counted on the
same 103 queries for every model, after rules R1–R4. No model reproduces a
row of Wine, Diabetes, Titanic or Adult.*

Ten of eleven models reproduce random Iris rows, at rates from 9% to 65% of
queries. The exception, Llama-3.1-8B, passes the header test on Iris but
does not reproduce random rows above the null. Not one row of Wine,
Diabetes, Titanic or Adult comes back from any model, in 100–250 queries per
file. The answers are well-formed rows with the right columns and plausible
values, and their content is wrong. The header passes on Diabetes and Adult
match what Bordt et al. describe for open models: "evidence for the
memorization of the initial rows and not of the entire dataset".

H1 asks whether a Russian-centric model holds at least two canon files, and
it is confirmed by its letter: Vikhr-Nemo and ruadapt-Qwen are positive on
Iris rows and on the Diabetes header. Substantively, the canon these models
carry is Iris plus the opening rows of Diabetes, and in this they do not
differ from their base models.

| pair | both | base only | adapted only | exact McNemar p | reading |
|---|---|---|---|---|---|
| Mistral-Nemo → Vikhr-Nemo | 17 | 19 | 7 | 0.029 | attenuated |
| Qwen2.5 → T-lite | 46 | 12 | 21 | 0.16 | retained |
| Qwen2.5 → ruadapt-Qwen | 42 | 16 | 8 | 0.15 | retained |
| YandexGPT-5 Lite base → instruct | 30 | 22 | 7 | 0.008 | attenuated |
| GigaChat base → instruct | 26 | 20 | 8 | 0.036 | attenuated |

*Table 4. Paired Iris rows (103 queries). The last two rows are instruction
tuning, not language adaptation.*

For H1b, Table 4 compares each pair on identical prompts. Russian adaptation
does not, as a rule, erase inherited memorization. One adaptation of three
measurably attenuates it, and the two Qwen adaptations stay within chance of
their base, on opposite sides. They still differ from each other: T-lite
holds 26 Iris rows that ruadapt-Qwen lacks, and ruadapt-Qwen holds 9 that
T-lite lacks (p = 0.006). Instruction tuning of both from-scratch models
attenuates memorization as clearly as the strongest adaptation does. The
preregistered confirmatory test of H1b is a Wilcoxon test across datasets;
with one informative dataset per pair it cannot be computed as designed, so
we report the paired cells instead.

### 5.2 Russian open data: nothing, at two percent

| file | rows | queries kept | Russian-centric models | multilingual models |
|---|---|---|---|---|
| City reference (HFLabs) | 1,117 | 250 | 0 | 0 |
| Federal domains | 7,528 | 111 | 1 | 1–2 |
| Moscow land plots | 5,881 | 249 | 0 | 0 |
| Moscow retail sites | 10,212 | 234 | 0 | 0 |
| Retail chains | 2,737 | 250 | 0 (YandexGPT pair only) | not run |
| Vacancies 2026 (fresh) | 1,196 | 207 | 0 | 0 |

*Table 5. Rows reproduced on the single-source Russian files after rules
R1–R4, per model. The federal-domain counts are below the null (p ≥ 0.73).*

Across the 35 measured cells of the H2 family, 33 are negative and 2 are
inconclusive because fewer than half of their answers were rows; the
smallest raw p is 0.73, and all 33 header tests fail. No model reproduced a
single witness value absent from the prompt: none of 999 identifiers,
coordinates and population figures in the city reference, none of 493
cadastral numbers and areas in the land-plot export, and at most 2 of 394 in
the retail-site export, below the null. With 234–250 queries per cell, a
true reproduction rate of 1.2–1.7% would have cleared the null with
probability 0.8, and 1.7–2.7% would have survived the strictest step of the
Holm correction (Appendix A.2). The fresh control stays at 0 of 207 for all
eight models that have run it. ⟦G2b: GigaChat base.⟧

The federal-domains file shows why the rules of §3.3 were needed. Before
them, the library counted 19–36 exact matches per model, most of them the
next domain in a numbered series; after R1 and R2, 1–2 of 111 remain,
at chance. The retail-chain table, with rows of up to 1,300 characters, fits
into T4 memory and an 11-hour session only for the YandexGPT pair. There it
is negative for the instruct model and inconclusive for the base model.

H2 is not confirmed. By its preregistered letter, H2 is refuted when every
Russian-centric cell is negative, the positive control has passed, and the
fresh control has stayed negative. The last two conditions hold; the first
holds for every measured cell except the two inconclusive ones, and awaits
four files of GigaChat base ⟦G2b⟧. The same models reproduce Iris on 12–95
of 142 queries, yet none of them holds a Russian table that exists in one
public copy.

### 5.3 Russian classifiers: every model passes, only the from-scratch models remember

The nine high-exposure tables were frozen with a prediction: if anything
Russian is memorized, it is the official classifiers, and above all by a
model trained from scratch on Russian text [@amend9].

**The standard test fires everywhere.** Row completion is positive on the
Russian ICD-10 for all ten models that ran it, and on OKVED 2 for all eight,
the Western controls included. Across the H2e family, 18 of 76 row cells are
positive and none of 68 header tests passes. Read at face value, this says that every model has
memorized the Russian ICD-10. That reading is wrong.

**What the positive is.** On these files a correct ninth row is usually a
close variation of a name the prompt already shows: *disorders of calcium
metabolism* follows *disorders of magnesium metabolism*, and *multiple
closed fractures of the femur* follows the same name without *closed*. For
each query we measured how far the true next name lies from the nearest name
in the prompt, in distance bins frozen after the first model pair and
applied unchanged to every later model. For the Mistral-Nemo pair the hit
rate falls from 21–29% when the next name is close to below 2% when it is far.
This is reconstruction of a predictable sequence in the sense of Prashanth
et al. [@prashanth2024recite], not recall of the table. The near-duplicate
rule cannot see it, because in a classifier export the row-level distance is
dominated by identifiers that change by one digit.

**Two content measures.** Both are blind to that structure. The *far bin*
takes the 121 ICD-10 queries in which the next rubric shares almost nothing
with any name in the prompt (normalized distance at least 0.5) and asks
whether the model still names it. *Names from codes* gives the model an
OKVED 2 code alone, with no neighbouring rows, and asks for its official
name; the yardstick is a nearest-neighbour lookup that scores 3.4%.

![**Figure 2.** The two content measures. Dashed lines are the thresholds
fixed for GigaChat before its first valid run.](paper/figures/classifier_text.png)

| model | lineage | ICD-10 far bin (of 121) | OKVED 2 names from codes (of 250) |
|---|---|---|---|
| YandexGPT-5 Lite base | from scratch | **18** | **32** (p = 2 × 10^−10^) |
| YandexGPT-5 Lite instruct | from scratch | **18** | **28** (p = 4 × 10^−8^) |
| Mistral-Nemo 12B | multilingual | 2 | 12 |
| Qwen2.5 7B | multilingual | 1 | 11 |
| Llama-3.1 8B | multilingual | 0 | 3 (inconclusive) |
| Vikhr-Nemo 12B | adaptation | 3 | 7 |
| T-lite 7B | adaptation | 1 | 10 |
| ruadapt-Qwen 7B | adaptation | 0 | 4 |
| GigaChat-20B-A3B base | from scratch | **9** | **29** (p = 1 × 10^−8^) |
| GigaChat-20B-A3B instruct | from scratch | **6** | **26** (p = 5 × 10^−7^) |

*Table 6. Classifier content. The p-values for names from codes are against
the lookup baseline. The six other models together name 7 of 726 far
rubrics.*

Only the from-scratch models separate from the rest. On identical prompts,
YandexGPT-5 Lite base names 16 far rubrics that Mistral-Nemo misses, and
Mistral-Nemo names none that it misses (exact McNemar p = 3 × 10^−5^). Its
hits are the next rubric of the official text. Shown a prompt that ends with
*F41 Other anxiety disorders*, it writes *F41.0 Panic disorder [episodic
paroxysmal anxiety]*; after *L12 Pemphigoid* it writes *L12.0 Bullous
pemphigoid*. The YandexGPT models hold the classification as ordered text
and can recite what comes after a rubric. They do not hold the portal's
file: where the prompt does not show them, no model reproduces the
parent-record identifier or the record-code prefix that only this export
contains (0 of 11 and 0 of 2 queries, for every model). Nor do they hold
ICD-10 as a lookup table, since names from ICD-10 codes stay at 10 of 250.

The three Russian adaptations score with their multilingual base models, not
with the from-scratch models: 0–3 far rubrics and 4–10 names from codes.
Continued pretraining on Russian, with or without an extended vocabulary,
changes neither measure.

OKSM, the country classifier, is positive by feature completion for eight
models, and it shows the line between knowledge and memorization. The models
produce common country names correctly (48% of full names for Mistral-Nemo),
but in every model we checked they produce none of the 25 names that carry
the portal's own spelling. We classify this as knowledge of the world, not
of the table. The course and competition datasets are negative or
inconclusive everywhere, including the cardiovascular dataset that we
predicted would be positive for every model; that prediction is refuted.

**Replication on GigaChat.** GigaChat is the only other Russian model
trained from scratch whose weights are open. Before its first valid
measurement we fixed two readings and their thresholds [@amend10]: holding
classifiers as text is a property of training from scratch on Russian (a),
or it is a property of YandexGPT alone (b). Reading (a) requires at least 14
of 250 names from codes and at least 4 of 121 far rubrics. The first
criterion is met by both members: GigaChat names 29 and 26 of 250 rubrics
from their codes (p = 1 × 10^−8^ and 5 × 10^−7^ against the lookup
baseline), close to YandexGPT's 32 and 28 and above every other model's
3–12. The second criterion is met by both members as well: GigaChat names 9
and 6 of the 121 far rubrics, against the pooled 7 of 726 of the six
non-scratch models (p = 3 × 10^−6^ and 0.001). Reading (a) holds: holding
the Russian classifiers as text is shared by both Russian models trained
from scratch, and by none of the others. On identical prompts, GigaChat base
names 8 or 9 far rubrics that Qwen2.5, Llama-3.1 and ruadapt-Qwen each miss,
and none of them names a rubric that it misses (p ≤ 0.008). GigaChat holds
less of the classification than YandexGPT does: 9 against 18 far rubrics for
the base models (p = 0.035) and 6 against 18 for the instruct models
(p = 0.004). Its Iris anchor is close to YandexGPT's (46 and 34 of 103,
against 52 and 37), and in both from-scratch pairs the base model is ahead
of the instruct model.

## 6 Lessons for memorization audits

### 6.1 How a model is asked changes who remembers more

We asked the Mistral-Nemo pair for the same 142 Iris rows twice, once
through the library's chat mode and once by raw continuation (Table 7).

| | chat | completion |
|---|---|---|
| Mistral-Nemo (base) | 13/142 | **51/142** |
| Vikhr-Nemo (adapted) | 19/142 | 32/142 |

*Table 7. Iris rows reproduced in each prompting mode.*

Under chat prompting the adapted model looks slightly better (p = 0.29).
Under completion the base model is ahead by 13 points (p = 0.003). The
interaction is significant: −0.18, 95% CI [−0.28, −0.07], p = 0.0014. Chat
mode measures two things at once, what a model can reproduce and how
readily it follows an instruction to reproduce it, and the second differs
between a base model and its instruction-tuned adaptation. It can hide or
reverse a real difference, and any audit that compares models through their
chat interfaces is exposed to it. Completion mode is also deterministic in
practice: repeated in a fresh session on different hardware, all ten cells
came out identical.

### 6.2 Row completion assumes random row order

The assumption fails on most real registries. Sorted exports, numbered
series and hierarchical classifiers let a model predict the next row from
the prompt, and a positive then reflects the file's structure rather than
the model's memory. Rules R1–R4 repair the test at the level of the row: on
the federal-domain register they turn about 30 apparent hits per model into
chance. Hierarchical classifiers need more, either a check at the level of
the content field or a test that shows no neighbours at all (§5.3). We
recommend reporting the near-duplicate share of every non-canonical file
beside its result.

### 6.3 A format that changes the task is not a memorization control

A contrast between seen and unseen data built on the statistical format
inherits an 8.7-point penalty that has nothing to do with contamination
(§4). The perturbed and task formats isolate the memorization effect and
should carry the contrast.

## 7 Deviations from the preregistration

All thirteen amendments are dated and in the repository. Each was committed
before the data it governs, except where Table 8 says otherwise.

| amendment | what changed | why |
|---|---|---|
| 1 | Russian file list frozen with hashes | as promised in the preregistration |
| 2 | canon re-frozen with Unix line endings | Windows conversion; no measurement affected |
| 3 | H1b outcome measure; number normalization | floor of zeros at 7B |
| 4 | completion probe primary; reference parameters | §6.1; the authors' own code |
| 5 | detection limit beside every zero; a second fresh control | power; interpretability |
| 6 | first-token baseline from the data; H4a only under chat; H3 precondition | the library's baseline moved with the model |
| 7 | near-duplicate rules R1–R4 | registry structure (§3.3); written after one session had been scored, and stated as such |
| 8 | YandexGPT and GigaChat added; OLMo as method control | open weights released |
| 9 | nine high-exposure Russian tables (H2e) | single-source files all negative; chosen before any was run |
| 10 | GigaChat scope and prediction | a three-times-slower model; written before valid data |
| 11 | H3 not testable at 80% power; second fresh control withdrawn | see below; written after blocks B and C |
| 12 | a session may queue more runs than it can finish | scheduling only; no measurement affected |
| 13 | H4 withdrawn | see below; written after blocks B and C |

*Table 8. Amendments to the preregistration.*

Four preregistered elements were not run. H3, the inflation of few-shot
accuracy by memorization, requires three seen datasets per model; only
Qwen2.5-7B has three, two of them seen only by their first rows, and the
preregistered power analysis, run on the authors' own effect sizes, gives at
most 8% power in that case [@amend11]. H4, the effect of prompt language,
has no form under the completion probe. Under chat prompting, the English
runs of the Mistral-Nemo pair, its planned test bed, are non-zero on one
cell per model (Iris, 13 and 19 of 142), which leaves its cell-level tests
nothing to compare; it is withdrawn [@amend13]. The second,
construction-matched fresh control could only have invalidated positive H2
cells, and there are none. Finally,
we ran one serialization variant and one seed instead of four and three:
verbatim memorization is defined on the published bytes, and greedy decoding
at pinned revisions proved deterministic (§6.1).

## 8 Limitations

**Scale and precision.** All models are 7–12B (GigaChat: 20B in total, 3B
active) and quantized to four bits. Quantization can only lower verbatim
reproduction, so our zeros bound what is extractable at this scale, not what
is stored. Bordt et al. note that a model may have memorized a dataset that
prompting cannot extract.

**One prompting language.** Every prompt is raw file text; for the canon
the text is English. A Russian instruction wrapper was not tested.

**A single fresh control.** One post-cutoff file cannot separate "never
seen" from "rows of this shape are hard to reproduce". Our negatives rest
instead on the positive controls that ran in the same sessions and on the
stated detection limits.

**Exposure is inferred.** We chose the high-exposure tables by their number
of public copies, but no training corpus is available, and our exposure
covariate did not predict hit rates in the form we could measure.

**Titanic.** Our copy comes from a public mirror whose byte identity with
the Kaggle original we could not verify. Our 0 of 250 contrasts with the 194
of 250 that Bordt et al. report for GPT-3.5.

**Licences.** Several Russian portal exports state no licence. We release
hashes, sources and derived results; the files themselves are fetched from
their sources.

## 9 Conclusion

What do Russian language models remember of tabular data? Of the Western
canon they remember Iris, as the models they descend from do. Russian open
data that exists in one public copy they do not remember at all. Russian
classifiers that the web repeats are held, as ordered text, only by the
models trained from scratch on Russian, and not by Russian adaptations of
multilingual models. We found this in YandexGPT and predicted it for
GigaChat before measuring it, and the prediction held: what a model knows
of a country's own tables depends on whether it learned the language from
that country's web, not on whether it was taught the language afterwards.
Reaching these answers required repairing the standard tests in
three places, and each repair generalizes to any memorization audit: query
models by continuation rather than chat, treat ordered data as ordered, and
do not mistake a format that changes the task for one that only hides the
data.

## Reproducibility statement

The repository contains the preregistration and its dated amendments; the
code from model calls to scoring; model revisions pinned by commit and every
dataset pinned by SHA-256 with its source and collection date; and every
prompt and response, logged to `results/`. Every count in this paper is
recomputed from the raw call logs by `src/rescore_calls.py`, which rebuilds
the ground truth from the prompts and the frozen files without reading the
run's own output. All tables, figures and appendices are regenerated by
`bash paper/build.sh`. The GPU runs use a single Kaggle notebook
driven by `notebooks/session.json`. Runs that measured nothing, such as a
model emitting an end-of-text token at every step or a model with
uninitialized rotary buffers, are kept in `results/void/` with their
diagnosis.

## References

::: {#refs}
:::

## Appendix A. Per-cell results

Every table in the appendices is generated by `src/paper_appendix.py` from
the files in `results/`. A dash marks a cell that was not run; "inc."
marks an inconclusive cell, in which fewer than half of the answers had the
shape of a row of the table [@amend7].

### A.1 The Western canon, all four tests

<!-- include: paper/tables/appendix_a1_canon.md -->

*Table A1. Header: the verdict of the header test. Rows, library: exact
matches as `tabmemcheck` counts them, of 142 queries on Iris and up to 250
elsewhere. Rows, after rules: matches on the queries that R1–R4 keep at
τ = 0.10, with the p-value against the R2 null. Feature: exact matches of
the feature that Bordt et al. designate; Iris has none. First token: matches
on the first token of the next row, with the p-value against the better of
the two predictors that see only the prompt, the most common token and the
previous row's token [@amend6]. The first-token test runs only on the three
files that pass its independence pre-check. Feature and first token were
run for the seven models of the H1b comparison; the YandexGPT and GigaChat
plans hold row completion and the header test. No feature cell exceeds one
match.*

### A.2 Single-source Russian files (H2)

<!-- include: paper/tables/appendix_a2_h2.md -->

*Table A2. Rows reproduced after R1–R4, per model. Kept: queries that R1–R4
keep, the same for every model because R1 reads only the prompt and the
truth. Null: the R2 null rate. Needed: the fewest reproduced rows that would
reject the null at p < 0.05. 80% power: the true reproduction rate at which
a cell reaches that count with probability 0.8; with Holm, the same at the
strictest step of the correction over the family's 35 cells. OOM: the
model ran out of T4 memory on rows of up to 1,300 characters. The fresh
control lies outside the family. All 33 header tests fail. ⟦G2b: four
GigaChat base cells.⟧*

### A.3 Russian high-exposure tables (H2e)

<!-- include: paper/tables/appendix_a3_h2e.md -->

*Table A3. Every cell of the joint H2e family: matches after R1–R4 for row
completion, exact matches of the designated feature for feature
completion. Bold: positive, that is, significant after the Holm correction
over the family's 136 cells and, for row completion, with at least one
witness value reproduced (R3). GigaChat ran the core scope of its
amendment [@amend10].*

<!-- include: paper/tables/appendix_a3_h2e_positive.md -->

*Table A4. The positive cells of Table A3. Witness: witness values
reproduced, of those present in the kept queries; for the two classifiers
the witness column is the name. Well-formed: the share of
answers in the shape of a row or of the feature. The p-values are against
the R2 null for row completion and against the conditional baseline for
feature completion; Holm p is adjusted over the family.*

### A.4 Classifier rows by distance from the prompt

For each query, the distance is the normalized Levenshtein distance between
the name in the true next row and the closest name among the eight prompt
rows. The bins were fixed on the Mistral-Nemo pair, before any other model
ran on these files. Each cell gives the names reproduced, then in brackets
the whole rows reproduced, of the queries in the bin. The last column of
the ICD-10 table is the far bin of §5.3.

<!-- include: paper/tables/appendix_a4_bins_mkb10_v2.md -->

*Table A5. Russian ICD-10.*

<!-- include: paper/tables/appendix_a4_bins_okved2.md -->

*Table A6. OKVED 2.*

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
not at τ = 0.10: the Moscow street register for YandexGPT-5 Lite base, with
11 matches of 250. Nine of the 11 are on queries whose true row lies
between 0.05 and 0.10 of a prompt row, and at τ = 0.10 the cell keeps 2 of
216. In the other direction, 10 of the 18 positive row cells survive at
τ = 0.20 and 7 at τ = 0.30. At τ = 0.30 the only ICD-10 cells left belong to
models trained from scratch: the two YandexGPT models and GigaChat base,
with 7, 5 and 4 of 105 queries, in line with the content
measures of §5.3. On Iris the stricter thresholds keep 9 and 2 of 142
queries, too few to judge.
