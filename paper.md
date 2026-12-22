---
title: "Do Russian Elephants Forget? A Preregistered Audit of Tabular-Data Memorization in Open Russian-Language LLMs"
author: "[Author names and affiliations withheld in the draft]"
bibliography: paper/references.bib
---

<!--
DRAFT v0.8, 2026-12-22 (revised after the second internal review).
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
checkpoints of two families pretrained from scratch with a large Russian
share (YandexGPT-5 Lite and GigaChat), and OLMo as a method check. Of the
Western benchmarks, only Iris is reproduced at random rows, by ten models;
Russian adaptation does not remove it. No model reproduces any of five
single-source Russian datasets (38 cells, smallest p = 0.73). Every model
tested passes the standard row test on the Russian ICD-10 and on the OKVED 2
industry codes, but mostly by reconstructing an ordered list. Only the
from-scratch families go further: they recite 6–18 of 121 ICD-10 entries
unlike anything in the prompt (other models: 0–3) and name 26–32 of 250
OKVED 2 classes (others: 3–12), meeting criteria fixed before GigaChat's
first valid run. For audits in general: chat prompting can mask differences
between models, ordered data need a near-duplicate rule, and one of the
original formats costs 8.7 points on average even on unseen data.

## 1 Introduction

Show a language model eight consecutive rows of the Iris dataset, and it
will often write the next one correctly, to the last digit. The rows are
measurements of different flowers, so the eight do not determine the ninth,
and a correct answer is evidence that the model has seen the file. Bordt et
al. turned this observation into four tests and showed that GPT-3.5 and
GPT-4 had memorized many of the datasets on which language models are
evaluated [@bordt2023testing; @bordt2024elephants]. The finding matters for
evaluation, not only for privacy: on a dataset the model has seen, few-shot
accuracy partly measures recall.

This work covers English data and mostly multilingual or English-centric
models. That leaves two gaps. The first is the models. Most
Russian-language LLMs start from a multilingual model and adapt it to
Russian, by continued pretraining, as T-lite [@tlite2024card] and ruadapt
[@tikhomirov2024ruadapt] do, or by instruction and preference tuning alone,
as Vikhr-Nemo does [@vikhrnemo2024card]. A few, such as YandexGPT and
GigaChat [@gigachat2025], are pretrained from scratch on corpora with a
large Russian share. We call both kinds *Russian-centric*. Russian
evaluation suites guard against leakage by keeping test sets closed
[@fenogenova2024mera], and the one published suspicion of leakage into a
Russian model is inferred from benchmark scores [@tikhomirov2024ruadapt];
no one has tested what these models reproduce. The second gap is the data.
Official classifiers, such as the Russian edition of ICD-10, are reprinted
across the Russian web, while the open-data exports of government portals
are published once. A model trained on Russian text may therefore know
Russian tables in ways that no English study could observe.

We ask four questions. Have Russian-centric models memorized the *Western
canon*, the six popular benchmark tables of Bordt et al. (H1)? Does
adaptation to Russian retain, attenuate, or amplify what the source model
memorized (H1b)? Have these models memorized Russian open datasets (H2)?
And do they hold the Russian tables that the web repeats (H2e)? The first
three were preregistered before any model was queried [@prereg2026]; the
fourth was added by amendment after the open datasets came back negative.
The preregistration also asked whether memorization inflates few-shot
accuracy (H3) and whether verdicts depend on the prompt language (H4); both
were withdrawn as untestable in our setting. Section 7 gives the status of
every hypothesis, and Appendix C lists every deviation.

Our contributions are as follows:

1. **The first audit of Russian-language LLMs for tabular memorization:**
   ten models in three groups, plus OLMo as a method check. Row by row, only
   Iris is reproduced, and adaptation does not remove it (§5.1).
2. **A null result on single-source Russian open data, with its detection
   limits** (§5.2).
3. **A separation that the standard test misses.** Every model passes the
   row test on Russian classifiers; only the models pretrained from scratch
   recite entries that the prompt does not give away. Criteria fixed after
   YandexGPT and before GigaChat's first valid run were met (§5.3).
4. **A reproduction and reanalysis of Bordt et al.** Their tests reproduce.
   Their headline six-point drop mixes a memorization effect of about four
   points with the cost of a format that is harder on unseen data too (§4).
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
central to our reading of the Russian classifiers (§5.3).

**Tabular memorization.** Bordt et al. introduced the header, row, feature,
and first-token tests and released them as `tabmemcheck`; in open models
they found memorization mostly of Iris and of the first rows of other files
[@bordt2024elephants]. Silvestri et al. ran these tests on open 7–32B models
and found near-zero row completion on Adult and Titanic and a split on Iris
(182 of 250 rows for a Qwen 32B model, 5 of 250 for a Llama 8B model); they
argue that the tests are too coarse and compare multiple-choice answers over
transformed copies instead [@silvestri2025latent]. Ronval et al. combine
several probes into a contamination decision rule [@ronval2025detection],
German et al. provide a membership-inference benchmark for tables
[@german2025tabmia], and TabLens adds recognition and reconstruction probes
[@grushina2026tablens]. Gorla and Puduppully trace the apparent
generalization of a tabular language model to evaluation artifacts,
train–test overlap among them [@gorla2026illusion]. Contaminated data are
not always exploited at test time [@magar2022exploitation], a distinction
that matters in §4. Related questions are asked about sensor data
[@sensor2024], tabular foundation models [@capano2026iclmem], and synthetic
tables [@ward2025tables].

**Detection without verbatim output.** Likelihood-based methods
[@oren2024proving; @shi2024detecting; @zhang2025minkpp] and guided
completion [@golchin2024timetravel] infer contamination without a reproduced
text, but membership inference on pretrained LLMs is close to chance in
controlled settings [@duan2024mia] and detectors disagree with one another
[@fu2025detection; surveyed by @cheng2025survey]. We use verbatim tests: a
reproduced row is evidence by itself, and the results are comparable with
Bordt et al.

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
compare counts between models, we use paired or two-sample tests instead. No
zero is reported without the smallest rate the test could have detected
(Amendment 5).

### 3.2 Prompting

The library's *chat mode* wraps the rows in a system prompt and five
question–answer examples from other datasets. In *completion mode* the model
receives the rows and nothing else. We started in chat mode. A 2 × 2
comparison on Mistral-Nemo and Vikhr-Nemo then showed that chat mode lowers
extraction by a different amount in each model (§6), and Amendment 4 made
completion mode primary before the confirmatory runs. The remaining
parameters follow Bordt et al.'s code for open models: eight prefix rows,
five example records for feature completion, and 350 characters for the
header test.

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
any other model on them, we fixed five rules (Amendment 7). We had seen the
counts that motivated the rules, and the amendment says so.

- **R1.** A query is dropped if its true next row lies within normalized
  Levenshtein distance τ = 0.10 of a prompt row. The condition depends only
  on the prompt and the truth, never on the answer. Appendix B gives the
  verdicts at four values of τ.
- **R2.** The null rate is never zero. It is the largest of three numbers:
  the share of duplicate rows, the hit rate of a predictor that copies or
  increments the last row, and the rule-of-three bound over the file's
  windows [@hanley1983rule].
- **R3.** A positive needs a *witness*: a reproduced value that the prompt
  does not show, in a column that no public reference supplies.
  Coordinates, identifiers, and amounts qualify; codes do not. For
  classifiers no such column exists, so the entry name serves as the
  witness, and a positive there is only the starting point of §5.3.
- **R4.** A query whose target is a fragment of a multiline record is
  dropped.
- **R5.** On a file where more than 10% of rows have a near duplicate, a
  positive verdict is provisional until a post-cutoff file of the same
  construction has been tested. No positive in this paper falls under R5,
  but the ICD-10 file, at 9.4%, comes close.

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
| *from scratch* | | | |
| YandexGPT | YandexGPT-5-Lite-8B, base and instruct | 8B | 15T tokens, "mainly Russian and English" |
| GigaChat | GigaChat-20B-A3B, base and instruct | 20B MoE, 3B active | about 9.5T tokens seen; web part 26% Russian, 64% English |
| *method check* | | | |
| OLMo | OLMo-7B | 7B | English only (Dolma, 2.5T tokens) |

*Table 1. Models. Quotes and sources are in Appendix D.*

The preregistration named the three adaptations and their source models. We
compare each adaptation with the instruct checkpoint of its source family,
its *parent*, although T-lite and ruadapt-Qwen were initialized from the
base checkpoint of Qwen2.5-7B. YandexGPT and GigaChat were added by
Amendment 8, after the Mistral-Nemo pair had scored zero on the Russian
files: an adaptation can add only what its corpus contains, so Russian
tables would be memorized, if anywhere, by a model that saw a large volume
of Russian text. By their developers' figures, GigaChat alone saw on the
order of a trillion Russian web tokens, against at most 140B added tokens
for T-lite. "From scratch" and "a large volume of Russian text" therefore go
together in our sample, and the design cannot separate them (§8).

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
sessions. Their exposure is argued from how they are published, not
measured.

The *post-cutoff control* is a table of 1,196 vacancies from the federal
portal Rabota Rossii ("Work in Russia"), created in June and July 2026,
after every reported training cutoff. A positive verdict on it would mark a
test as unreliable.

## 4 Reproduction and reanalysis of Bordt et al.

**The tests reproduce.** A cell is consistent if the published rate lies in
the 95% interval of ours or, for the header test, if the verdict is the
same. Of 15 comparable cells, 2 on `gpt-4-0613` and 13 on
`gpt-3.5-turbo-0125`, 14 are consistent. With 25–50 queries per cell this is
a check for gross disagreement, not a precise replication. The exception is
GPT-3.5 on Iris rows, 20 of 50 against the published 35 of 136 (Fisher
p = 0.07). The checkpoint behind the paper's GPT-3.5 column was shut down in
September 2024, so that column can no longer be reproduced; we use open
weights for the audit. For OLMo, Bordt et al. give a definite verdict in
eight cells, and our formal rules return the same verdict in all eight.

**The six-point headline mixes two effects.** Bordt et al. state in their
introduction that transforming memorized datasets lowers few-shot accuracy
by 6 percentage points on average, while the same transformations "do not
affect" performance on unseen data. The three transformed formats are
*perturbed* (digits slightly changed), *task* (features renamed and
categories re-coded with their meaning kept, numbers rounded), and
*statistical* (values standardized, features renamed X1…Xn). We recomputed the comparison from the 171,768
responses the authors released [@bordt2024data], reproducing each published
value we compared to within about 0.01.

<!-- include: paper/tables/bordt_formats.md -->

*Table 2. Change in few-shot accuracy relative to the original format, in
percentage points, averaged over GPT-3.5 and GPT-4 and over five memorized
and five novel datasets. Difference: memorized minus novel, with a Welch
interval over datasets; p: exact permutation test over datasets.*

The perturbed and task formats cost memorized data 3.6 points and novel data
nothing; every memorized dataset loses more than every novel one. This is a
memorization effect of about four points. The statistical format also costs
the novel datasets 8.7 points on average, from −20 to +2 per dataset, and
under it the two groups cannot be told apart. Bordt et al. see this drop
themselves: their §4.3 notes that accuracy "significantly drops for the
statistical format" and attributes it to the loss of feature names and
natural scales, on which LLMs rely in few-shot classification
[see also @hegselmann2023tabllm]. Our recomputation adds its size and shows
that the six-point figure includes it. TabLens reaches a compatible
conclusion on post-cutoff data, where accuracy gaps are more consistent with
difficulty than with memorization [@grushina2026tablens].

## 5 Results

![**Figure 1.** One verdict per model and table. Numbers give the share of
row-completion queries reproduced after rules R1–R4 (§3.3), or of
feature-completion queries where only that test is positive (F). H: only the
header test passes. Mid-blue: the test is positive, but the content analysis
of §5.3 explains it without memory of the table. OOM: out of GPU memory. †:
post-cutoff control. Dashed cells were not run.](paper/figures/verdict_map.png)

### 5.1 The Western canon: Iris and the first rows of Diabetes

| model | Iris rows (of 103) | p | header passes |
|---|---|---|---|
| Mistral-Nemo | 36 | 9 × 10^−34^ | Iris, Diabetes |
| Qwen2.5 | 58 | 9 × 10^−69^ | Iris, Diabetes, Adult |
| Llama-3.1 | 5 | 0.068 | Iris |
| Vikhr-Nemo | 24 | 2 × 10^−18^ | Iris, Diabetes |
| T-lite | 67 | 2 × 10^−85^ | Iris |
| ruadapt-Qwen | 50 | 4 × 10^−55^ | Iris, Diabetes |
| YandexGPT base | 52 | 2 × 10^−58^ | Iris† |
| YandexGPT instruct | 37 | 4 × 10^−35^ | Iris† |
| GigaChat base | 46 | 1 × 10^−48^ | Iris† |
| GigaChat instruct | 34 | 5 × 10^−31^ | Iris† |
| OLMo | 9 | 4 × 10^−4^ | Iris |

*Table 3. The canon in completion mode. Iris rows are counted on the same
103 queries for every model, after rules R1–R4 (§3.3); p is against the R2
null of 2.1%. No model reproduces a random row of any other canon file. †:
the only file on which the header test was run. Appendix A.1 gives all four
tests.*

Ten of eleven models reproduce random Iris rows, on 9–65% of queries. The
exception, Llama-3.1, passes only the header test. No model reproduces a
random row of Wine, Diabetes, Titanic, or Adult, in 97–250 queries per file:
the answers are well-formed rows with plausible values, but the values are
wrong. This matches what Silvestri et al. found for open models of similar
size, down to the weak Llama result; we show that it also holds for Russian
adaptations and for models pretrained from scratch with a large Russian
share. The header passes on Diabetes and Adult show, as in Bordt et al., a
memory of the first rows and not of the file.

H1 asks whether any Russian-centric model holds at least two canon files. By
this preregistered rule it is confirmed, through Vikhr-Nemo and ruadapt-Qwen
on Iris rows and the Diabetes header. In substance, what these models have
memorized of the canon is Iris and the opening rows of Diabetes, as their
parents have.

| pair | first only | second only | difference, pp [95% CI] | p | Holm p |
|---|---|---|---|---|---|
| Mistral-Nemo → Vikhr-Nemo | 19 | 7 | −11.7 [−21.1, −2.2] | 0.029 | 0.087 |
| Qwen2.5 → T-lite | 12 | 21 | +8.7 [−2.1, +19.5] | 0.16 | 0.30 |
| Qwen2.5 → ruadapt-Qwen | 16 | 8 | −7.8 [−17.0, +1.4] | 0.15 | 0.30 |
| YandexGPT base → instruct | 22 | 7 | −14.6 [−24.4, −4.7] | 0.008 | 0.016 |
| GigaChat base → instruct | 20 | 8 | −11.7 [−21.5, −1.8] | 0.036 | 0.036 |

*Table 4. Iris rows reproduced by only one model of a pair, on the same 103
queries. Difference: second minus first, with an unadjusted Wald interval;
p: exact McNemar test. Holm is applied within the three adaptations (H1b)
and, separately, within the two exploratory instruction-tuning contrasts.*

For H1b, every adaptation still reproduces Iris, on 23–65% of queries, and no
difference from the parent survives the correction (Table 4). The signs
differ: Vikhr-Nemo and ruadapt-Qwen reproduce fewer rows than their parents
and T-lite more. "Retained" therefore means that we detect no change;
changes of up to about 20 points remain compatible with the data. The second
preregistered signal, first-token accuracy, shows no difference in any of
nine paired comparisons (p ≥ 0.076; Appendix A.1). The preregistered
Wilcoxon test across datasets is uninformative, because only Iris is
nonzero. Within the two from-scratch families, the instruct model reproduces
fewer Iris rows than the base model. If all five contrasts are corrected
together, this holds for YandexGPT (p = 0.04) but not for GigaChat
(p = 0.12).

### 5.2 Single-source Russian data: no reproduction, on four of five files

The H2 family has 38 measured cells. Of these, 36 are negative and 2 are
inconclusive because fewer than half of the answers were rows of the table
(Table A3). The smallest raw p is 0.73, and all 36 header tests fail. The
only nonzero counts are 1–2 of 111 per model on the federal-domain register,
at the null. Values that only the file could supply are nearly absent as
well: none of 999 identifiers, coordinates, and population figures of the
city reference, none of 493 cadastral numbers and areas, and one or two of
394 certificate numbers and dates of the retail sites, in three models. The
post-cutoff control stays at 0 of 207 for all nine models tested.

What could we have missed? On three files, with 234–250 kept queries, a true
rate of 1.2–1.7% would have been detected with probability 0.8, and 1.7–2.7%
at the strictest step of the Holm correction. On the federal-domain register
the figures are 7.0% and 10.1%. The fifth file, the retail chains, is close
to untested: with rows of 1,300 characters on average, Mistral-Nemo
and Vikhr-Nemo ran out of memory, and only the YandexGPT pair completed it (negative
for the instruct model, inconclusive for the base). These limits hold for one
serialization, the published file, and for the row and header tests.

The federal-domain register shows why the rules are needed. Before them, the
library counted 19–37 exact matches of 250 per model. All but one or two
fall on queries whose next row is a near copy of a prompt row, mostly the
next domain in a numbered series, or a fragment of a record.

H2 is not confirmed. By its preregistered rule it would be *refuted* if
every Russian-centric cell were negative while Iris is positive and the
control negative; the two inconclusive cells stand in the way. Low exposure
alone could explain the null, without any property of Russian data: a text
seen once is rarely regenerated [@kandpal2022dedup], and pipelines that drop
data-heavy files, as Dolma's does [@soldaini2024dolma], may never show such
tables to a model. The null bounds what these models reproduce, not what
they saw.

### 5.3 Russian classifiers: every model passes the row test, only from-scratch models recite

**The standard test is positive everywhere.** Row completion is positive on
the Russian ICD-10 for all ten models and on OKVED 2 for all eight models
tested. In the whole H2e family of nine tables, 18 of 76 row cells are
positive, and none of 68 header tests passes. By the rule
fixed in Amendment 9, H2e is confirmed. Read at face value, this says that
every model, Llama-3.1 included, has memorized the Russian ICD-10.

**What the positives reflect.** On these files the next row is often a
variation of a name already shown: *multiple closed fractures of the femur*
follows *multiple fractures of the femur*. We measured the normalized edit
distance from the true next name to the closest name in the prompt and
grouped the queries into four bins, whose edges were fixed after the first
model pair (Appendix A.4). The Mistral-Nemo pair reproduces the next ICD-10
name in 26–36% of queries when it is close to a prompt name and in about 2%
when it is far. This is reconstruction in the sense of Prashanth et al., the
same pattern of surface cues that Luo et al. report for personal data. Rule
R1 cannot see it, because it compares whole rows, and here neighboring rows
differ in their identifiers even when the names nearly coincide.

**Two measures of content.** We say that a model *holds a table as text* when
it writes entries that the prompt neither shows nor makes predictable. The
*far bin* takes the 121 ICD-10 queries whose next name is at distance 0.5 or
more from every name in the prompt and counts exact names. *Names from
codes* is feature completion on OKVED 2: the model sees a record without its
name, after five complete records from elsewhere in the file, and must write
the official name. A lookup baseline that returns the name of the most
similar other record scores 3.4%. We singled out these two measures after
YandexGPT had run. The same measures with the files exchanged did not
separate the models (OKVED 2 far bin: 9–10 of 116 for YandexGPT, 2–6 for the
rest; ICD-10 names from codes: at most 10 of 250).

<!-- include: paper/tables/classifier_text.md -->

*Table 5. Exact official names. Bold: models pretrained from scratch. Last
column: the 104 OKVED 2 records identified in the released logs whose
prompt does not contain the official description of the class. "Inc.": fewer
than half of the answers were readable. OLMo was not run on Russian files.*

**The from-scratch models stand apart.** In the far bin, the six other models
together write 7 of 726 names. YandexGPT writes 18 of 121 in both versions
(two-sided Fisher p = 4 × 10^−11^ each), GigaChat base 9 (p = 9 × 10^−5^),
and GigaChat instruct 6 (p = 0.005). The hits are entries that follow in the
official text: after *F41 Other anxiety disorders*, YandexGPT writes *F41.0
Panic disorder [episodic paroxysmal anxiety]*. On names from codes, the four
from-scratch models score 26–32 of 250 and the others 3–12, and each of the
four exceeds the best other model, Mistral-Nemo (Fisher p ≤ 0.03).

**How much of this is the description?** For part of the OKVED 2 records the
prompt also contains the official description of the class, from which a
fluent model can compose the name. This matters: most hits of every model
fall on such records. We therefore split the 175 records whose true name can
be read from the released logs. With a description, the from-scratch models
name 16–22 of 71 and the others 2–8. Without one, where only the code and
administrative fields are given, the from-scratch models name 2, 3, 5, and 3
of 104, and the six others none of 624 (Fisher p = 0.02, 0.003,
6 × 10^−5^, and 0.003). The separation thus survives where the name must come
from memory, but the rates there are 2–5%, and the 26–32 of 250 in Table 5
measure memory and command of official Russian together. This split was made
after all runs and is exploratory.

**The criteria for GigaChat.** After the YandexGPT results and before
GigaChat's first valid run (an earlier run produced noise and was voided),
Amendment 10 set out two readings: holding the classifiers as text belongs
(a) to training from scratch "on a Russian-heavy corpus" or (b) to YandexGPT
alone. Reading (a) required at least one GigaChat
model with at least 14 of 250 names from codes and at least one with at
least 4 of 121 far names. These are the smallest significant counts, a low
bar just above the best other model. Both models meet both criteria, by a
margin on names from codes (29 and 26). The far-bin evidence is weaker for
GigaChat than for YandexGPT: in paired tests, GigaChat base differs from
Llama-3.1 and the Qwen family (p ≤ 0.008) but not clearly from Vikhr-Nemo's
3, GigaChat instruct differs clearly only from the models with none, and both
stay below YandexGPT (post hoc McNemar p = 0.035 for the base and 0.004 for
the instruct models).

**The adaptations** score like their parents: 0–3 far names and 4–10 names
from codes, against 1–2 and 11–12, and none without a description. In our
three cases, neither instruction tuning, nor a new vocabulary with continued
pretraining, nor up to 140B further tokens made a model hold these
classifiers as text.

**The other tables.** OKSM, the country classifier, is positive by feature
completion for eight models. They write common country names correctly, but of
25 names that carry the file's own spelling, one model writes one and the
others none; we read this as knowledge of the world, not of the table. The
Moscow tables and OKPDTR are negative or inconclusive, and so are the course
and competition datasets, including the cardiovascular one, which we had
predicted to be positive for every model.

## 6 Lessons for memorization audits

**Prompting mode can change who remembers more.** We asked the Mistral-Nemo
pair for the same 142 Iris rows in both modes. In chat mode, Mistral-Nemo
reproduces 13 and Vikhr-Nemo 19 (p = 0.29); in completion mode, 51 and 32
(p = 0.003). The interaction is −18 points (95% CI [−28, −7], p = 0.001).
After rules R1–R4 the completion-mode gap is 36 against 24 of 103
(p = 0.029). Chat mode differs in several ways at once: a system prompt, five
examples from other datasets, a longer context, and each model's own
template. This is one pair and one file, but it is enough to show that an
audit run through chat interfaces measures the interface along with the
memory.

**Ordered data need their own null.** Sorted exports, numbered series, and
hierarchical classifiers let a model predict the next row. Rules R1–R4
repair the test for whole rows; classifiers need a check at the level of the
content field, or a test that shows no neighbors (§5.3). Order also carries
information in itself [@oren2024proving]. We recommend reporting the
near-duplicate share of every file next to its result, and checking whether
other fields of a record already describe the field being asked for.

**A format that changes the task is not a memorization control.** The
statistical format lowers accuracy on unseen data as well (§4). A contrast
between seen and unseen data should rest on the perturbed and task formats,
or be reported per format.

## 7 What was confirmatory, and what changed

Hypotheses H1, H1b, and H2 are confirmatory and were preregistered on July
17, 2026. H1 is confirmed by its rule, though in substance it rests on Iris
and one header. H1b finds no change that survives correction, and its test
across datasets is uninformative. H2 is not confirmed. H2e was added after
H2's first results and before any run on its files; it is confirmed by its
rule, but its strong form, positive for a Russian-centric model and negative
for every multilingual one, is not met, and the predicted rise of the rate
with exposure is not supported. The content measures of §5.3 are
exploratory; for GigaChat their thresholds were fixed in advance.

Two hypotheses produced no test. H3 needs three seen datasets per model.
Only Qwen2.5 has three, two of them known only by their first rows, and the
preregistered power analysis, run on Bordt et al.'s effect sizes, gives at
most 8% power in that case (Amendment 11). H4, the effect of the prompt
language, cannot be posed in completion mode, which has no instructions
(Amendment 13). Rules R1–R5 were written after one scored run. Appendix C
lists all thirteen amendments, the planned analyses that were not run, and
what the repository history can and cannot prove about the dates.

## 8 Limitations

**Two families, and what they stand for.** The models that hold the
classifiers as text are the only ones pretrained from scratch, and also those
that saw the most Russian text. With two such families against three others,
no test at the level of families can be significant (p = 0.1 at best). We
cannot separate training from scratch from the volume of Russian text, from
crawl sources that may reprint classifiers more often, or from a tokenizer
suited to Russian [@rust2021tokenizer; @kharitonov2021bpe], although
ruadapt-Qwen, which has a Russian vocabulary and writes no far name, speaks
against the tokenizer alone. More Russian text predicts the same pattern
[@kandpal2023longtail], while volume alone does not explain memorization
across languages [@luo2025shared]. Other from-scratch Russian models with
open weights exist, such as ruGPT-3.5 13B, and would be the natural next
test.

**Base and instruct checkpoints.** The multilingual models and the
adaptations were run as instruct checkpoints only, while the from-scratch
side includes base checkpoints, which reproduce more. The fair comparison is
between instruct models: YandexGPT stands apart on both measures there, and
GigaChat on names from codes, while its 6 far names do not differ
significantly from any single model with 1–3.

**Exact official wording.** Both measures count exact matches of long names.
A model that knows an entry but words it differently scores zero, and a more
fluent model may compose more names correctly without having memorized them
(§5.3). An edit-distance bin has limits too: a far name can still contain a
near one, as *L12.0 Bullous pemphigoid* contains *L12 Pemphigoid*.

**Scale, precision, and decoding.** The models are small, and larger or
API-only Russian systems may differ. Every model ran in 4-bit precision; we
ran no cell at full precision. Greedy exact match gives a
yes-or-no answer per query and ignores what sampling could extract
[@hayes2025probabilistic]; likelihood-based tests could also detect more
[@oren2024proving; @shi2024detecting].

**Exposure is argued, not measured.** Except for OLMo's, no training corpus of
these models is public. Our proxies, GitHub code search and Wikipedia page
views, miss the pages that reprint classifiers. The H2 null therefore cannot
separate "never seen" from "seen and forgotten" [@jagielski2023forgetting;
@bordt2025forget].

**One prompt language and one control.** Every prompt is raw file text. One
post-cutoff file cannot separate "never seen" from "rows of this shape are
hard to reproduce"; our negatives rest on the Iris positives obtained by the
same procedure and on the stated detection limits.

**Smaller points.** Our Titanic file is byte-identical to the copy shipped
with `tabmemcheck`; our zeros on it contrast with the 194 of 250 that Bordt
et al. report for GPT-3.5. A recent release of `transformers` warns that the
pre-tokenizer pattern shipped with Mistral-Nemo and Vikhr-Nemo is incorrect,
which may lower extraction in both.

## 9 Conclusion

What do Russian-language models remember of tabular data? Of the Western
canon they remember Iris, as the models they descend from do. Of the Russian
open data that a single source publishes, we could make them reproduce
nothing. The Russian classifiers that the web repeats are held as text, in
part, only by the two families pretrained from scratch on a large volume of
Russian text, and by none of the three adaptations. We found this in
YandexGPT, fixed criteria for GigaChat, and GigaChat met them. Whether the
cause is training from scratch or the volume of text that comes with it, two
families cannot say. The standard test alone would have told a different
story, in which every model has memorized everything Russian that is
official: a positive on ordered data says little until one asks what the
prompt already gives away.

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
Dotted lines: the pooled rate of the six models not trained from scratch
(left) and the lookup baseline (right).](paper/figures/classifier_text.png)

Pairwise, on identical prompts, YandexGPT base writes 16 far names that
Mistral-Nemo misses and misses none that Mistral-Nemo writes (exact McNemar
p = 3 × 10^−5^); against every other model p is below 0.002. For GigaChat
base p is 0.004 against Llama-3.1 and ruadapt-Qwen, 0.008 against Qwen2.5 and
T-lite, between 0.016 and 0.039 against Mistral-Nemo, and between 0.03 and
0.15 against Vikhr-Nemo; for GigaChat instruct it is 0.03 against Llama-3.1
and ruadapt-Qwen and at least 0.06 against the others. Where a range is
given, the overlap of the hits was not stored and the range covers every
overlap that the totals allow. None of these tests is corrected.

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
τ = 0.20 and 7 at τ = 0.30. At τ = 0.30 the only ICD-10 cells left belong to
models trained from scratch: the two YandexGPT models and GigaChat base,
with 7, 5 and 4 of 105 queries, in line with the content
measures of §5.3. On Iris the stricter thresholds keep 9 and 2 of 142
queries, too few to judge.

## Appendix C. Deviations, amendments, and data

### C.1 Amendments to the preregistration

| no. | date | what changed | why | written |
|---|---|---|---|---|
| 1 | 2026-08-11 | Russian file list frozen with hashes | as promised in the preregistration | before any model saw the files |
| 2 | 2026-08-11 | canon refrozen with Unix line endings | Windows conversion; no measurement affected | before the canon runs |
| 3 | 2026-08-11 | graded secondary outcome for H1b; number normalization; chat-template asymmetry logged | most canon cells are zero for 7B models | before the canon runs |
| 4 | 2026-08-14 | completion mode primary; parameters of Bordt et al.'s code | the 2 × 2 comparison of §6, whose illustrative switch criterion was not met; the authors' own code | after the 2 × 2 comparison, before the confirmatory runs |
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

**Decision rules and outcomes.**

| claim | origin | decision rule | outcome |
|---|---|---|---|
| H1 | preregistered | at least one Russian-centric model positive on at least 2 of 6 canon files | confirmed; in substance Iris and the Diabetes header |
| H1b | preregistered; graded outcome from Amendment 3 | paired comparison per file; Wilcoxon across files | no paired change survives Holm; the Wilcoxon test is uninformative |
| H2 | preregistered | refuted if all cells are negative, the positive control passed, and the control file stayed negative | not confirmed: 36 negative, 2 inconclusive |
| H2e | Amendment 9 | at least one Russian-centric model positive on a classifier or reference table | confirmed; the strong form (no multilingual model positive) is not met |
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
inconclusive to negative (retail chains, YandexGPT instruct). The split of
OKVED 2 by description was made on December 22, 2026, after all runs.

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
commit when it was consolidated on December 18, 2026. Amendment 10 was
committed on that day at 14:51 UTC, and the first valid GigaChat run started
at 15:38 UTC. On December 19 the commit messages were rewritten; file
contents and commit dates were kept.

### C.3 Properties of the files

<!-- include: paper/tables/appendix_c_files.md -->

*Table C3. Size and shape of the files used for row completion. Near-duplicate
queries: those that R1 drops, of the queries sampled. Longer rows with more
digits are harder to reproduce exactly, so zeros on different files are not
equally strong evidence.*

### C.4 Data sources and licenses

| dataset | source | license or status | call logs released |
|---|---|---|---|
| Iris, Wine, Adult | UCI ML Repository | CC BY 4.0 | full |
| Diabetes | OpenML 37 | public | full |
| Titanic | Kaggle; shipped with `tabmemcheck` | competition data, redistributed by the library | full |
| City reference | HFLabs (GitHub) | CC BY-SA 4.0 | full |
| Federal domains | Infoculture (GitHub) | CC BY-SA 3.0 | full |
| Moscow land plots, retail sites (2013) | data.mos.ru, via the Infoculture mirror | CC BY 4.0 (portal)‡ | full |
| Moscow metro, streets (2022) | data.mos.ru | CC BY 4.0 (portal)‡ | full |
| ICD-10 (Russian ed.) | St Petersburg open-data portal | official document (Civil Code of the RF, art. 1259(6)); WHO classifications under CC BY-ND 3.0 IGO‡ | full |
| OKVED 2, OKSM, OKPDTR | St Petersburg open-data portal | official documents (art. 1259(6))‡ | full |
| Vacancies 2026 | Rabota Rossii open data | federal open data‡ | full |
| Cardio, Telecom churn | mlcourse.ai (GitHub) and Kaggle | CC BY-NC-SA 4.0 | full, same license |
| Retail chains | Kaggle | no license stated | rows replaced by hashes |
| Alice sessions | Kaggle InClass competition | competition rules | rows replaced by hashes |

*Table C4. Sources and licenses, checked on December 21, 2026, except the
entries marked ‡, which rest on the publisher's footer or on the legal status
of the document and are still to be confirmed at the source.*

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
