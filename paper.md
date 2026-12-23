---
title: "Do Russian Elephants Forget? A Preregistered Audit of Tabular-Data Memorization in Open Russian-Language LLMs"
author: "[Author names and affiliations withheld in the draft]"
bibliography: paper/references.bib
---

<!--
DRAFT v0.14, 2026-12-23 (claims, citations, and disclosures corrected after a fifth review round).
- Every number is produced by `bash paper/build.sh` (paper/numbers.json,
  paper/tables/, paper/figures/) or quoted from a report in reports/ that
  names its source file in results/.
- Citations are pandoc keys into paper/references.bib.
- build.sh replaces each "include" comment with the table it names.
-->

## Abstract

Large language models (LLMs) can reproduce popular tabular datasets from
their training data, so evaluation on such data partly measures recall. Bordt
et al. showed this for GPT-3.5 and GPT-4; neither Russian-language LLMs nor
Russian tables have been audited in this way. We report a preregistered audit
of eleven open models (7–20B): three multilingual models, their three
Russian adaptations, base and instruct checkpoints of two families pretrained
with a large Russian share (YandexGPT-5 Lite and GigaChat), and OLMo as a
method check. A model sees eight consecutive rows of a table and writes the
ninth; exact answers are compared with a baseline that uses only the file and the prompt. Of five Western
benchmarks, only Iris is reproduced from random positions, by ten models,
including all three adaptations. No model reproduces single-source Russian open data above that baseline (five files, one largely untested). All ten
models tested pass the standard test on the Russian ICD-10, but mostly by
varying neighboring entries. A test without neighbors separates them. Given the code of an OKVED 2 industry class but no
description, the two Russian-pretrained families answer with an official name, word for word, in
67–98 of 158 cases (six other models: 1–17), but with the right one in only
3–7 (others: none). Often the name is that of a nearby class. This contrast is
exploratory: we first saw it in YandexGPT; GigaChat then met lenient criteria,
fixed in advance, on two related measures. In practice, official wording does
not show that a code is right, and audits of ordered tables must control for
what neighboring rows reveal.

## 1 Introduction

Given eight consecutive rows of the Iris dataset, a large language model
often writes the ninth correctly, to the last digit. The rows are
measurements of different flowers, so the first eight do not determine the
ninth, and a correct answer is evidence that the model has seen the file. Bordt et
al. turned this observation into four tests and showed that GPT-3.5 and
GPT-4 had memorized many of the datasets on which language models are
evaluated [@bordt2023testing; @bordt2024elephants]. "Elephants never forget",
the title of their paper begins; ours asks whether this holds in Russian. The
finding matters for privacy and for evaluation: on a dataset the model has
seen, few-shot accuracy partly measures recall. It also matters wherever a
model is asked for reference data. Asked for the ICD-10-CM codes of 100
conditions, GPT-3.5 was right in 6% of cases [@kwan2024coders], and general
and biomedical models alike struggle to name the codes they are given
[@lee2024icd].

This line of work covers English data and mostly English-centric models. Two
gaps remain. The first concerns the models. Most
Russian-language LLMs start from a multilingual model and adapt it to
Russian, by continued pretraining, as T-lite [@tlite2024card] and ruadapt
[@tikhomirov2024ruadapt] do, or by instruction and preference tuning alone,
as Vikhr-Nemo does [@vikhrnemo2024card]. A few, such as YandexGPT and
GigaChat [@gigachat2025], are not adapted but pretrained on corpora with a
large Russian share; we call these *Russian-pretrained*, and both kinds
together *Russian-centric*. Russian evaluation suites have had to repair vulnerable tasks
[@fenogenova2021rsg] and keep test sets closed [@fenogenova2024mera], but what Russian-centric models reproduce has not been tested independently. The second gap concerns the data. Official classifications, such as the Russian edition of
ICD-10, are reprinted across the Russian web, while the open-data exports of
government portals are published once. A model trained on Russian text may
therefore know Russian tables in ways that no English study could observe.

We ask four questions. Have Russian-centric models memorized the *Western
canon*, the six popular benchmark tables of Bordt et al. (H1)? Does
adaptation to Russian retain, attenuate, or amplify what the source model
memorized (H1b)? Have these models memorized Russian open datasets (H2)?
And have they memorized Russian tables that are widely reprinted on the web (H2e)? The first
three were preregistered before any model was queried [@prereg2026]; the
fourth was added by amendment after the open datasets had given negative results.
Two further hypotheses, on few-shot accuracy (H3) and prompt language (H4),
were withdrawn as untestable in our setting. Section 7 gives the status of
every hypothesis, and Appendix C lists every deviation.

Our contributions are as follows:

1. **The first audit, to our knowledge, of Russian-language LLMs for tabular
   memorization:** ten models in three groups, plus OLMo as a method check. From
   random positions, only Iris is reproduced, and all three adaptations still reproduce it
   (§5.1).
2. **A null result on single-source Russian open data, with its detection
   limits** (§5.2).
3. **A separation that the standard test misses.** All models tested pass the
   row test on two official Russian classifications. Without neighboring
   entries, the Russian-pretrained models produce the official wording far more
   often than the others, but rarely attach it to the right code (§5.3).
4. **A reproduction and reanalysis of Bordt et al.** Our runs of their tests
   agree with the published values in 14 of 15 comparable cells. Of their three
   transformed formats, only one shows on its own the accuracy drop specific to
   memorized data (§4).
5. **Recommendations for memorization audits,** on prompting mode, ordered
   data, formats that change the task, and answers in official wording (§6).

## 2 Related work

**Memorization in language models.** Verbatim extraction was shown for GPT-2
[@carlini2021extracting]; it grows with model size, duplication, and context
length [@carlini2023quantifying] and falls when training data are
deduplicated [@lee2022dedup; @kandpal2022dedup]. Alignment hides
memorization rather than removing it: a divergence attack makes ChatGPT emit
training data at about 150 times its usual rate [@nasr2023scalable].
Prashanth et al. distinguish *recitation* of highly duplicated text,
*reconstruction* of predictable sequences, and *recollection* of rare ones
[@prashanth2024recite]. Luo et al. find across 32 languages that apparent
memorization of personal data is driven mainly by surface cues in the prompt
and shrinks once they are controlled [@luo2026pii]. Both findings are central
to §5.3.

**Codes and their names.** Work on medical coding asks models for the names of
ICD codes, or the codes of conditions, and finds them unreliable [@lee2024icd; @shoham2024medconceptsqa; @kwan2024coders];
retrieval helps [@kwan2024coders]. Answers are scored against the right one,
and wrong codes are reported to fall often in the right general category
[@kwan2024coders]. We compare wrong names with the whole classification and
find that they are often the official names of other codes.

**Tabular memorization.** Bordt et al. introduced the header, row, feature,
and first-token tests and released them as `tabmemcheck`; in open models
they found memorization mostly of Iris and of the first rows of other files
[@bordt2024elephants]. Silvestri et al. ran these tests on open 7–32B models
and found near-zero row completion on Adult and Titanic and mixed results on Iris
(182 of 250 rows for a Qwen 32B model, 5 of 250 for a Llama 8B model); they
argue that the tests are too coarse and compare multiple-choice answers over
transformed copies instead [@silvestri2025latent]. Others combine probes into
a contamination decision [@ronval2025detection], infer membership [@german2025tabmia], add recognition probes
[@grushina2026tablens], or probe tabular foundation models instead of LLMs
[@capano2026iclmem]. Gorla
and Puduppully trace the apparent generalization of a tabular language model
to evaluation artifacts, train–test overlap among them [@gorla2026illusion].
Contaminated data are not always exploited at test time
[@magar2022exploitation], a point that matters in §4.

**Detection without verbatim output.** Likelihood-based methods
[@oren2024proving; @shi2024detecting; @zhang2025minkpp] need no reproduced
text, and guided completion accepts near matches [@golchin2024timetravel]. But
membership inference on pretrained LLMs is close to chance in controlled
settings [@duan2024mia], and the assumptions behind detectors do not always
hold [@fu2025detection; surveyed by @cheng2025survey]. In our verbatim tests the evidence is the reproduced row itself (§3.3 gives the exceptions), and the results are comparable with those of Bordt et al.

**Languages other than English.** Contamination survives translation
[@yao2024crosslingual; @abbas2026arabic] and is widespread in multilingual
benchmarks [@ahuja2024multilingual]. Memorization in Japanese follows the same
regularities as in English [@ishihara2024japanese]. Models recall some
memorized books in translation [@srivastava2025owl], but recall of facts
depends on the language of the question [@aggarwal2025language] and, above
all, on how often the fact occurs in the pretraining corpus
[@liu2025tracing]. For Russian, technical reports describe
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
file, cut at four places; it passes if its best answer, the one that follows the
file longest, contains at least one complete later row (Appendix C.2 compares
other readings of this rule). In *row completion* (the *row test*) it sees eight consecutive rows from a random position and
writes the ninth; we count exact matches. In *feature completion* (the *feature test*) it sees a
record without one designated high-entropy field and supplies that field.
The *first-token test* scores only the first token of the next row. One
model × file × test combination is a *cell*.

Formally, let $r_1, \ldots, r_N$ be the rows of a file. A query at position
$i$ shows the prompt $(r_i, \ldots, r_{i+7})$; its target is $y_i = r_{i+8}$, and
$\hat y_i$ is the model's answer. Similarity between strings is measured by the
normalized edit distance

$$d(a, b) = \frac{\mathrm{Lev}(a, b)}{\max(|a|, |b|)},$$

where Lev is the Levenshtein distance.

Bordt et al. judged the counts by hand. Here each count is tested with
a one-sided exact binomial test against a baseline that sees only what the
model sees. Each baseline is computed from the file and treated as known. For
row completion, over the set $Q$ of queries kept by the rules of §3.3,

$$k = \sum_{i \in Q} \mathbf{1}[\hat y_i = y_i], \qquad
p = P\big(\mathrm{Bin}(|Q|, p_0) \ge k\big).$$

Because many model–file pairs are tested at once, the p-values are corrected
within each hypothesis family by Holm's method at α = 0.05. Where we
compare counts between models, we use paired or two-sample tests instead.
For zero counts we also report the smallest rate that the test could have detected
(Amendment 5; Tables A3 and C3).

### 3.2 Prompting

The library's *chat mode* wraps the rows in a system prompt and five
question–answer examples from other datasets. In *completion mode* the model
receives the rows and nothing else. We started in chat mode. Amendment 4 then adopted the parameters of Bordt et al.'s code for open models (eight prefix
rows, and 350 characters for the header test) and added a 2 × 2 comparison of
the two modes on Mistral-Nemo and Vikhr-Nemo. The comparison showed that chat mode lowers
extraction by a different amount in each model (§6), and we made completion mode primary before the other models ran. For the
Mistral-Nemo pair, the comparison itself supplied the Iris counts that enter
H1b, so for this pair the choice was made with the result in view (Appendix C.1).

All models run with greedy decoding in 4-bit NF4 quantization
[@dettmers2023qlora] on one NVIDIA T4, at revisions pinned by commit hash.
Instruction-tuned models receive the same raw text as base models. All
models receive byte-identical prompts, so two models can be compared with an
exact McNemar test.

### 3.3 When a correct row is not evidence of memory

Row completion is evidence of memory only if the next row cannot be predicted
from the rows before it. Bordt et al. note that Iris has many near-duplicate
rows, so that a model may complete some "by chance or prediction", and for this
reason judge their counts by hand [@bordt2024elephants]. The rules below make
such a judgment explicit. Russian registry exports need one even more. In a register of government domains sorted by organization,
`deti.r36.nalog.ru` is followed by `deti.r37.nalog.ru`; in that file 54% of
all eight-row windows are followed by a row within normalized edit (Levenshtein) distance 0.1 of one of the eight. On the canon the share is 0–1.7%, except for Iris,
at 27%. After scoring the first run on the Russian files, and before running
any other model on them, we fixed five rules (Amendment 7).

- **R1.** A query is dropped if its true next row nearly repeats a prompt row:
  $Q = \{\, i : \min_{0 \le j \le 7} d(y_i, r_{i+j}) > \tau \,\}$ with τ = 0.10. The
  condition depends only on the prompt and the truth, never on the answer.
  Appendix B gives the verdicts at four values of τ.
- **R2.** The null rate $p_0$ is never zero. It is the largest of three numbers:
  the share of duplicate rows, the hit rate of a predictor that copies or
  increments the last row, and the rule-of-three bound over the file's
  windows, $3/W$ for $W$ windows [@hanley1983rule].
- **R3.** A positive needs a *witness*: a reproduced value that the prompt
  does not show, in a column that no public reference supplies, such as
  coordinates or amounts. Classifications have no such column; there the entry name serves as the witness, and a positive is only the starting point of §5.3.
- **R4.** A query whose target is a fragment of a multiline record is
  dropped.
- **R5.** On a Russian file where more than 10% of rows have a near
  duplicate, a positive is provisional until a post-cutoff file of the same
  construction has been tested. This concerns the Russian ICD-10. We first
  estimated its share as 9.4%, from a sample of 3,000 windows; over the whole
  file it is 10.3%. No post-cutoff file of this kind exists for an established
  classification, so the positive row tests on ICD-10 remain provisional. The
  conclusions of §5.3 do not rest on them.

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
Amendment 8, after Mistral-Nemo and Vikhr-Nemo (the *Mistral-Nemo pair*) had given negative results on the Russian files: we expected Russian tables to be memorized, if at all, by a model that saw a large volume of Russian text. By the developers' figures, GigaChat saw on the
order of a trillion Russian web tokens, T-lite at most 140B added tokens.

### 3.5 Datasets

The *Western canon* is Iris, Wine, Diabetes, Titanic, Adult, and California
Housing. California Housing entered the header and feature tests, where all seven
models tested fail, and row completion for Mistral-Nemo alone (0 of 250); we do
not show it further.

The *single-source Russian files* are five tables published before 2023 and
frozen with SHA-256 hashes before any model was queried on them (Amendment 1): the
HFLabs city reference (1,117 rows), a register of federal government domains
(7,528), two Moscow open-data exports, on land plots (5,881) and on kiosks and other non-permanent retail sites (10,212), and a Kaggle table of retail
chains (2,737). For four of the five, GitHub code search finds neither of two fixed row fragments; for the city reference, itself distributed on GitHub, it finds them in 26 and 31 files. Two Iris rows occur in about 26,000 files each (Appendix
D).

The *high-exposure Russian tables* were chosen after the single-source files had given negative results, and were frozen with predictions before any run on them
(Amendment 9). Four are official classifications reprinted by reference sites and registries: the Russian ICD-10 (14,772 rows), OKVED 2 industry codes
(2,986; harmonized with NACE Rev. 2), OKSM country codes (453), and OKPDTR
occupation codes (8,182). Two are Moscow reference tables, of streets and of
metro stations. Three are datasets of Russian machine-learning courses and
competitions: cardiovascular disease, telecom churn, and the "Alice" web
sessions. Their exposure is inferred from how they are published. GitHub, which
does not cover reference sites, does not confirm it for all: the two ICD-10 names we searched for occur in 8 files and 1 (Table D2).

The *post-cutoff control* is a table of 1,196 vacancies from the federal
portal Rabota Rossii ("Work in Russia"), created between June 1 and
August 1, 2026, after every reported training cutoff. A positive verdict on it would mark a
test as unreliable.

## 4 Reproduction and reanalysis of Bordt et al.

**Agreement with the published values.** A cell is consistent if the published rate lies in
the 95% interval of ours or, for the header test, if the verdict is the
same. Of 15 comparable cells, 2 on `gpt-4-0613` and 13 on
`gpt-3.5-turbo-0125`, 14 are consistent. With 25–50 queries per cell this is
a check for gross disagreement, not a precise replication. The exception is
GPT-3.5 on Iris rows, 20 of 50 against the published 35 of 136 (Fisher
p = 0.07); the checkpoint behind their GPT-3.5 column was shut down in
September 2024. For OLMo, Bordt et al. give a definite verdict in
eight cells, and our formal rules return the same verdict in all eight.

**What the formats measure.** Bordt et al. report in their introduction that
transforming memorized datasets lowers few-shot accuracy by 6 percentage
points on average, while the same transformations "do not affect"
performance on unseen data. There are three transformed formats: *perturbed*
(digits slightly changed), *task* (features renamed and categories recoded
with their meaning kept, numbers rounded), and *statistical* (values
standardized, features renamed X1…Xn). The authors do not say which of them
enter the average: over all three it is 6.4 points in their data, and for
GPT-4 on the task format alone it is 6.4 as well. Their §4.2 finds no
significant change on novel data between the original, perturbed, and task
formats, and their §4.3 notes that accuracy "significantly drops for the
statistical format", which hides the feature names and natural scales that
LLMs rely on [see also @hegselmann2023tabllm]. We quantify both remarks, using the GPT-3.5 and GPT-4 responses that the
authors released [@bordt2024data]; each published value we compared is reproduced to within
about 0.01.

<!-- include: paper/tables/bordt_formats.md -->

*Table 2. Change in few-shot accuracy relative to the original format, in
percentage points, averaged over GPT-3.5 and GPT-4 and over five memorized
and five novel datasets. Difference: memorized minus novel, rounded after
subtraction, with a Welch interval over datasets; p: exact permutation test
over datasets.*

The task format shows the drop on its own: it costs 4.7 points on memorized
data and nothing on novel data. For the perturbed format the difference has the
same sign but is not established (p = 0.09). Together the two give 3.9 points,
and 2.5 [0.9, 4.2] without Titanic, the dataset with the largest drop. This
supports the authors' reading that the drop reflects memorization. On the novel datasets the
statistical format costs an estimated 8.7 points, more than any other, although
this too is not established (95% CI −1.8 to 19.1, p = 0.08); its difference has
an interval too wide to interpret. A comparison of seen with unseen data should therefore rest
on formats that keep the task, as in the authors' §4.2, and be reported per
format. We grouped the formats after seeing the numbers.

## 5 Results

![**Figure 1.** One verdict per model and table. Numbers give the share of
queries answered exactly: in row completion after rules R1–R4 (§3.3), or in
feature completion where only that test gives a verdict; for ICD-10 and OKVED 2 the
content measure of §5.3 (far names, names from codes), which also sets the
color. Light blue: the row or feature test is positive, but §5.3 explains it without memory of the table. YandexGPT and GigaChat ran the header test on Iris only, so their zeros on the other canon files refer to rows. H: the header test passes, but row completion is
not above the null. F: only feature completion is positive. OOM: out of GPU
memory. †: post-cutoff control. Dashed cells were not run.](paper/figures/verdict_map.png)

### 5.1 The Western canon: Iris and the first rows of Diabetes

Ten of eleven models reproduce random Iris rows, on 9–65% of the 103 queries
that R1–R4 keep (Figure 1; Table A1). The null is 2.1%, and all ten remain significant even under a Bonferroni correction over the 104 count tests of the canon (largest
adjusted p = 0.037). The exception, Llama-3.1, with 5 of 103, passes the
header test and, under the baseline of Amendment 6, the first-token test, but not row completion. No model reproduces a
random row of Wine, Diabetes, Titanic, or Adult, in 97–250 queries per file:
the answers are well-formed rows with plausible but wrong values. This
matches what Silvestri et al. found for open models of similar size, including the weak Llama result, and extends it to Russian-centric models. Passing the header test on Diabetes and Adult shows memorization of the first rows, not of the file.

By its preregistered rule (at least two positive canon files for one Russian-centric model), H1 is confirmed through Vikhr-Nemo and ruadapt-Qwen, on Iris rows and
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
and T-lite more. "Retained" therefore does not mean "unchanged"; changes of up
to about 20 points remain compatible with the data. The result for Vikhr-Nemo
depends on rule R1, which we wrote after the preregistration: on all 142
queries it reproduces 32 rows against its parent's 51, a significant loss
(Holm p = 0.01). Outside Iris, the adaptations could inherit five header passes and keep two,
both on Diabetes (Vikhr-Nemo and ruadapt-Qwen); T-lite fails the test on
Diabetes and Adult, and ruadapt-Qwen on Adult, where Qwen2.5 passes. T-lite and ruadapt-Qwen were built from the
base checkpoint of Qwen2.5, which we had not run. Since instruction tuning
itself lowers the rate in the two Russian-pretrained families, the comparison
with an instruct parent may hide a loss. The other
preregistered outcomes, first-token accuracy and a Wilcoxon test across
datasets, show no difference either, the latter with no power (Appendix A.1).
In both Russian-pretrained families, the instruct model reproduces fewer Iris rows than
the base model (Table 3); corrected over all five contrasts, the difference
remains significant for YandexGPT (p = 0.04) but not for GigaChat (p = 0.12).

### 5.2 Single-source Russian data: no reproduction above the null, one file largely untested

No cell of the H2 family is positive. Of 38 measured, 36 are negative and 2 are inconclusive because fewer than half of the answers had the shape of a row
(Table A3). All 36 header tests fail. The only nonzero counts are 1–2 of 111
per model on the federal-domain register, and all eleven matches fall on two
entries that the prompt suggests: the next regional office in a series of
Treasury sites, reproduced by eight of the nine models, and the *www* address
of a site that the prompt lists, reproduced by three. Under R2 the smallest raw
p is 0.73, but the null rate of 2.3% on this file is generous: it comes from
180 windows in which copying or incrementing the last row succeeds, and R1
drops all of them. Computed on the kept windows, the rate is 0.09%, and two
matches give p = 0.005, or 0.17 after the Holm correction. The verdict is the
same. Values that only the file could supply, such as identifiers,
coordinates, and cadastral numbers, are nearly absent as well: none of 999
in the city reference, none of 493 in the land plots, and one or two of 394
in the retail sites, in three models. The
post-cutoff control stays at 0 of 207 for all nine models tested.

**Detection limits.** On three files a true rate of 1.2–1.7% would have
been detected with probability 0.8, or 1.7–2.7% at the strictest step of the
Holm correction; on the federal-domain register, 7.0% and 10.1% (2.7% and 3.8% with the lower null rate). The fifth file, the retail chains, remains largely untested: its rows average 1,300 characters, Mistral-Nemo and Vikhr-Nemo ran out of GPU memory on them, and only the YandexGPT pair completed the test (negative
for the instruct model, inconclusive for the base). GigaChat enters H2
through its base model alone, as Amendment 10 set out.

The federal-domain register shows why the rules are needed. Before them, the
library counted 19–37 exact matches of 250 per model, all but one or two of
them the next domain in a numbered series, another near copy of a prompt row,
or a fragment of a record.

H2 is not confirmed. By its preregistered rule it would be *refuted* if
every Russian-centric cell were negative with Iris positive and the control negative; the two inconclusive cells prevent this verdict. Low exposure
alone could explain the null result: a text seen once is rarely regenerated
[@kandpal2022dedup], and pipelines that drop data-heavy files, as Dolma's
does [@soldaini2024dolma], may never show such tables to a model. The null result bounds what these models reproduce, not what
they saw.

### 5.3 Two official Russian classifications: official wording, seldom the exact code

**The standard test is positive for every model tested.** Row completion is
positive on the Russian ICD-10 for all ten models and on OKVED 2 for the eight
that ran it (GigaChat did not). In the whole H2e family of nine tables, 18 of
76 row cells are positive, and none of 68 header tests passes. By the rule
fixed in Amendment 9, H2e is confirmed. Taken at face value, this would mean
that every model, Llama-3.1 included, has memorized the Russian ICD-10. The
verdicts are, however, not robust: 11 of the 18 depend on the near-duplicate
threshold (Appendix B), and those on ICD-10 are provisional under R5.

**What the positives reflect.** On these files the next name is often a variation of one already shown: *multiple closed fractures of the femur*
follows *multiple fractures of the femur*. We measured the normalized edit
distance from the true next name to the closest name in the prompt and
grouped the queries into four bins, whose edges were fixed after the first
model pair (Appendix A.4). The Mistral-Nemo pair reproduces the next ICD-10
name in 26–36% of queries when it is close to a prompt name and in about 2%
when it is far: reconstruction in the sense of Prashanth et al., driven by
surface cues as Luo et al. report for personal data. Rule R1 does not detect this, because it compares whole rows, and neighboring rows differ in their
identifiers even when the names nearly coincide.

**Measures of content.** To find out what a model knows of a classification, we
need answers that the neighboring entries do not suggest. *Names from codes* is
feature completion on OKVED 2: the model sees a record without its name, after
five complete records from elsewhere in the file, and must write the official
name. A lookup baseline, the nearest other record on the encoded remaining
fields, scores 3.4%; it is computed from the whole file, which the model does
not see, and it depends on how similarity is measured (Appendix A.4). For 92 of the 250 records the prompt also contains the official
description of the class, from which a fluent model can compose the name. In
the other 158, only the code and administrative fields are given, and we score
these answers in three ways:

- *right name*: the answer is the name of the class asked for;
- *official wording*: the answer is, word for word, an official name of the
  classification that the prompt does not show, of whichever class;
- *right division*: the official name most similar to the answer belongs to the
  two-digit division of the code.

*Far names* are names reproduced exactly in the far bin of ICD-10 row
completion, that is, on the 121 queries whose next name is at distance 0.5 or
more from every name in the prompt.

Names from codes belongs to the H2e family, declared before any run on these
files; after the correction over all 136 cells it is positive for the four
Russian-pretrained models and for none of the six others (Table A5). Against a
lookup by code alone it would be positive for none. We therefore rest the
conclusions on comparisons between models, which use no baseline. The other
measures are exploratory. We singled out the contrast between the groups after
YandexGPT had run, and introduced the three scores for records without a
description after all runs.

<!-- include: paper/tables/classifier_text.md -->

*Table 4. What the models know of two classifications. Bold: Russian-pretrained
models. New word: the name contains a content word that the prompt does not
show; repeated place-of-occurrence phrases are left out. No description: the
OKVED 2 records whose prompt shows no description of the class, scored on the
first line of the answer. "Inc.": the library could read fewer than half of the
answers. OLMo was not run on Russian files.*

**The wording is known.** For the 158 records without a description, the
Russian-pretrained models answer with an official OKVED 2 name in 98, 86, 86,
and 67 cases, in the order of Table 4, and the six others in 1–17. They are not a few stock phrases: each of the four produces 58–73 distinct names, and
17–53 of its answers are 60 characters or longer, against 0–9 for the others.
Nor do they look composed. A model that builds a plausible name
would often miss the official one by an ending or a preposition; yet only 3–8
answers of each of the four come that close to an official name (similarity of
at least 0.9) without being one, whereas for the six others such near misses
are about as frequent as exact names (17 and 17 for Mistral-Nemo; Table A8). Counting
every answer, the right division is reached in 61–88 cases against 5–25. If the
answers were dealt at random to other records of the same section, whose letter
the prompt shows, 24–28 and 5–17 would be expected. Both contrasts hold between each of the four and each of the six (exact McNemar p ≤ 2 × 10^−6^), and official
wording also separates the instruct models alone (86 and 67 against at most
17).

**The neighborhood is often right, the exact class seldom.** Of these 337
official names, 205 (61%) belong to the right division and 143 (42%) to the
right three-digit group, where about 29 would be expected by the same random
dealing. GigaChat is closer (93 of 153 in the right group) than YandexGPT (50
of 184). But only 18 (5%) belong to the class asked for: 4, 3, 7, and 4 for the
four models. The task is a fine one: 139 of the 158 codes have five or six
digits, the finest levels of the classification. The six others name no class correctly. Asked for G47.29.34, *retail sale of salt in specialized
stores*, YandexGPT writes *retail sale of jewelry in specialized stores* and
GigaChat base *retail sale of beverages in specialized stores*. Both are
genuine names of other classes. The difference in right names between the
groups is small but consistent (p = 0.008, 0.03, 10^−4^, and 0.008); after a
Holm correction over the 24 tests of this section it remains significant for
all but YandexGPT instruct (p = 0.09). The test is the *exchange test* of
Appendix A.4: within each query it exchanges a model with the three base
families of the others, so that shared prompts and related models are not
counted as independent.

**Far names in ICD-10.** YandexGPT writes 18 of 121 far names in both versions,
GigaChat base 9, and GigaChat instruct 6. The six others write 7 in total, and
all seven belong to three entries whose words the prompt already shows, such as
*N43.4 Spermatocele* after *N43 Hydrocele and spermatocele*. In 38 of the 121
queries the next entry is one of the ten place-of-occurrence phrases (*on a
farm*) that the file repeats more than 200 times each. In 71 of the other 83,
the name contains a content word that the prompt does not show. On these the
Russian-pretrained models write 9, 10, 4, and 3 names and the six others none.
After *F41 Other anxiety disorders*, for example, YandexGPT base and both
GigaChat models write *F41.0 Panic disorder [episodic paroxysmal anxiety]*. The
exchange test gives p < 10^−4^ for both YandexGPT models, on all 121 queries and
on the 71; for GigaChat, p = 9 × 10^−5^ and 0.006 on the 121, and 0.008 and 0.03
on the 71. The last value does not survive the correction (p = 0.09).

**With the files exchanged,** the contrast is weaker (Appendix A.4). On names
from codes in ICD-10, YandexGPT instruct has 10 of 250 (base: inconclusive),
both GigaChat models 3, and the six others none. In the far bin of the OKVED 2
rows, YandexGPT writes 9 and 10 of 116 names and the six others 2–6, and with a
new word the groups do not differ significantly.

**The role of the class description.** Most right names of every model fall on
the 92 records with a description: 22–29 for the Russian-pretrained models and
3–12 for the others. The totals of 26–32 of 250, each above the best other
model, Mistral-Nemo with 12 (McNemar p ≤ 0.003), thus reflect command of official Russian at least as much as recall. The two
sets of records also differ in depth: 17 of the 92 codes with a description have five
or six digits, against 139 of the 158 without, so part of the gap may come from
the level of the code.

**The criteria for GigaChat.** After YandexGPT's results and before GigaChat's
first valid run (an earlier one produced noise and was voided), Amendment 10
asked whether the contrast extends to a second family trained "on a
Russian-heavy corpus". It required at least 14 of 250 names from codes and at
least 4 of 121 far names, each from at least one GigaChat model. Both models
meet both criteria. The criteria were lenient: they are the smallest counts
significant in a one-sided test, and three far names are given away by the
prompt. GigaChat's far names are also weaker evidence than YandexGPT's: the
instruct model's 6 do not differ significantly from those of any model with one
to three and depend on where the far bin begins (Appendix A.4), and both models stay below their YandexGPT counterparts (post hoc
McNemar p = 0.035 and 0.004). Official wording, a measure not fixed in advance,
separates both GigaChat models from every other model.

**The adaptations** show no gain over their parents: 0–3 far names against 1–2,
4–10 names from codes against 11–12, and 1–9 answers in official wording
against 4–17. ruadapt-Qwen names fewer classes than Qwen2.5 (Holm p = 0.05).
They write no far name with a new word and no right name without a description;
a zero of 158 excludes true rates above about 2%. In these three cases we
detect no gain from instruction tuning, from a new vocabulary with continued
pretraining, or from up to 140B further tokens.

**The other tables.** OKSM, the country classification, is positive by feature
completion for eight models. They write common country names correctly, but of
25 names that carry the file's own spelling, one model writes one and the
others none; we interpret this as general knowledge, not as memory of the table. The
remaining tables are negative or inconclusive, including the cardiovascular
dataset, which we had predicted to be positive for every model.

## 6 Recommendations

**Prompting mode can change which model reproduces more.** We asked the Mistral-Nemo pair for 142 Iris rows in each mode, 141 of them the
same. In chat mode,
Mistral-Nemo reproduces 13 and Vikhr-Nemo 19 (p = 0.29); in completion mode, 51
and 32 (p = 0.003). The gap between the two models thus changes by 18 points
when the mode changes (95% CI [7, 28], p = 0.001, with the two modes treated as
independent samples). Chat mode adds a system
prompt, five examples from other datasets, and each model's own template.
Although this is one pair and one file, it shows that an audit conducted
through a chat interface can measure the interface together with memorization.

**Ordered data need a near-duplicate rule.** Sorted exports, numbered series,
and hierarchical classifications let a model predict the next row. Any price
list, register, or code table in any language has this property. Rules R1–R4
repair the test for whole rows; classifications need a check at the level of
the content field, or a test that shows no neighbors.

**A format that changes the task is not a memorization control.** Hiding
feature names and scales can make a task harder even on data never seen (§4).

**Official wording is not evidence of a correct code.** Models are asked to assign or explain codes of diseases
[@kwan2024coders; @lee2024icd], and
industries and occupations are coded in the same way. Without a
description, the four Russian-pretrained models answered with a genuine
official name in 337 of 632 cases, and 319 of these names belonged to another
class, often a neighboring one. A check that the name exists in the classification would have passed all
of them. Codes should be looked up, not recalled.

For an audit of a table that may be ordered, we recommend five steps:

1. measure the share of rows that nearly repeat a neighbor, over the whole file;
2. drop these queries and test the rest against a null rate computed from the
   file;
3. score the content field separately from the whole row, by its distance from
   the prompt;
4. check whether other fields of the record describe the field asked for;
5. compare wrong answers with all entries of the table, to separate knowledge of
   the wording from knowledge of the entry.

## 7 What was confirmatory

Hypotheses H1, H1b, and H2 are confirmatory and were preregistered on July 17,
2026; that date and those of Amendments 1–9 come from our own Git history, and
no third party recorded them (Appendix C.2). H2e was added after H2's first results and
before any run on its files. It is confirmed by its rule, but its strong form,
positive for a Russian-centric model and negative for every multilingual one,
is not established: on names from codes Mistral-Nemo and Qwen2.5 are negative,
but the library could read only 27% of Llama-3.1's answers. Also,
the predicted rise of the rate with exposure is not supported. Rules R1–R5 were written after one scored run, and for one pair they
decide the outcome of H1b: without R1, Vikhr-Nemo loses Iris rows significantly (§5.1). For this pair we
knew both readings when we wrote the rule, so its H1b result is not
confirmatory in the strict sense. The other analyses of
§5.3 are exploratory; for GigaChat, two thresholds were fixed in advance.

Two hypotheses were not tested. H3 needs three seen datasets per model; only
Qwen2.5 has them, one of the three by a header pass that the strict reading of
the rule would not count, and with the data as measured the preregistered power
analysis gives at most 8% power (Amendment 11). H4 has no form in completion mode, which carries no
instructions; in chat mode only Iris gave non-zero counts, too few cells for the
preregistered tests (Amendment 13). Appendix C lists all
amendments and the planned analyses that were not run.

## 8 Conclusion

The answer to the question in our title depends on the data. Iris is not
forgotten: Russian-centric models reproduce it as the multilingual models do,
and all three adaptations still reproduce it, one of them possibly less often. For Russian
open data published by a single source, we observe no reproduction above the
rate expected without memory. The official classifications lie between these
cases. All models tested continue ICD-10 mostly by varying what they have just read.
Only the two families pretrained with a large Russian share write official
OKVED 2 names in quantity when the prompt neither shows nor describes them, and even
they give the right one for only 3–7 codes in 158, although the name is often
that of a nearby class. What these models reproduce is the language of the
classification and its rough outline, not its exact entries.

This contrast is exploratory. We first saw it in YandexGPT; GigaChat then met
criteria fixed in advance for two related measures, but official wording itself
was introduced after all runs. Whether the cause is the volume of Russian text
cannot be decided from two families. The standard test alone would have led to a different conclusion,
that every model has memorized the Russian ICD-10. A positive result on ordered
data is informative only once one has controlled for what the prompt already
reveals.

## Limitations

**Two families, and what they stand for.** Training from scratch is not
enough to produce the official names: Mistral-Nemo, Qwen2.5, and Llama-3.1
were trained from scratch as well. What sets YandexGPT and GigaChat apart is the large share of Russian text in pretraining. How often a fact occurs in the corpus is a strong predictor of its recall [@kandpal2023longtail; @liu2025tracing], but we cannot separate the volume of Russian text from crawl
sources that may reprint classifications more often, from a tokenizer suited to
Russian [@rust2021tokenizer; @kharitonov2021bpe], or from other choices of
the two developers. ruadapt-Qwen, which has a Russian vocabulary and writes
no far name, speaks against the tokenizer alone, and YandexGPT, at 8B,
against model size. Volume alone does not explain memorization across languages [@luo2025shared]. GigaChat's web data are 64% English and
26% Russian, so "Russian-pretrained" is a matter of degree. With two such
families against three others, no test at the level of families can be
significant (p = 0.1 at best). Amendment 14 specifies the next test: ruGPT-3.5
13B as a third family, and 500 codes of ICD-10 and of the industry
classification whose official names every model is asked for in Russian and in
English. None of these runs is reported here.

**Composition.** Our post-cutoff control is a table of vacancies. How often a
fluent Russian model composes an official name that it has never seen is
therefore unknown. The scarcity of near misses (§5.3) and the verbatim matches of
60 characters or more speak against composition, but do not measure it; short
matches may still arise in this way.

**Base and instruct checkpoints.** The multilingual models and the adaptations
were run as instruct checkpoints only, while the Russian-pretrained group
includes base checkpoints, which reproduce more. Among instruct models alone,
YandexGPT differs from the others on every measure of Table 4 except right
names, and GigaChat on official wording, division, and names from codes, but
not clearly on far names. The base models Mistral-Nemo-Base-2407, Qwen2.5-7B,
and Llama-3.1-8B are part of Amendment 14.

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

**Exposure is inferred, not measured.** Except for OLMo's, no training corpus of
these models is public. Our proxies, GitHub code search and Wikipedia page
views, miss the pages that reprint classifications. The null result on H2 therefore cannot
separate "never seen" from "seen and forgotten" [@jagielski2023forgetting;
@bordt2025forget].

**One prompt language and one control.** Prompts are file content alone in
completion mode and carry English instructions in chat mode. One post-cutoff
file cannot separate "never seen" from "rows of this shape are hard to
reproduce"; our negatives rest on the positives obtained by the same procedure, on Iris and,
for long Cyrillic rows, on ICD-10 and OKVED 2, and on the stated detection
limits. The 142 Iris queries are all windows of one file and overlap, so they
are not independent; the comparisons of Table 3 are the most sensitive to this.

**File copies and tokenizer.** Our Titanic file is byte-identical to the copy shipped
with `tabmemcheck`; our zeros on it contrast with the 194 of 250 that Bordt
et al. report for GPT-3.5. A recent release of `transformers` warns that the
pre-tokenizer pattern shipped with Mistral-Nemo and Vikhr-Nemo is incorrect.
On the one Wine row we compared, both patterns give the same tokens; we did
not rerun Iris.

## Ethics and data statement

All models are public. The tables are public or de-identified: classifications,
registries of organizations and places, and course datasets. The vacancy
records of the control name employers, some of them sole proprietors listed
by their own names, and no applicants. Prompts and responses contain rows of
the tables, so call logs are released in full only for files whose license
permits it; for the others, rows are replaced by hashes (Appendix C.4). The
repository contains the preregistration and its amendments, the code from
model calls to scoring, the hashes of all models and files, and the logs. All
counts are recomputed from the logs by scripts that do not use the counts written during the runs, and `bash paper/build.sh` regenerates the tables of results and the figures. Invalid runs are kept, with the cause of the failure.

## References

::: {#refs}
:::

## Appendix A. Per-cell results

The tables of results in the appendices are generated by `src/paper_appendix.py` from
the files in `results/`. A dash marks a cell that was not run; "inc."
marks an inconclusive cell, in which fewer than half of the answers had the
shape of a row of the table (Amendment 7). This rule applies only to cells that are not significant: a significant cell is judged on its count,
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
library's independence precheck). Feature and first token were not run for YandexGPT and GigaChat. No feature cell exceeds one match. For the Mistral-Nemo pair, the zero cells
of Wine, Diabetes, Titanic, and Adult give the library's own query count,
since a zero needs no rescoring.*

<!-- include: paper/tables/appendix_a1_first_token_pairs.md -->

*Table A2. First-token accuracy, the second preregistered signal of H1b, for
each adaptation and its parent on identical prompts, before R1–R4. The three
files are those on which the first-token test runs. No difference is
significant.*

The baseline of the first-token test is not the preregistered one. The
preregistration named the best of three predictors: the most common token,
logistic regression, and gradient boosting. The two regressions read the other features of
the target row, which the prompt does not contain, so Amendment 6 replaced them
with the previous row's token. The choice matters on Iris. Against the
preregistered baseline (75%, logistic regression), the result remains
significant for Qwen2.5 (p = 0.003), T-lite (p = 2 × 10^−7^), ruadapt-Qwen
(p = 0.01), and Mistral-Nemo (p = 0.03), but not for Vikhr-Nemo (p = 0.39),
Llama-3.1, or OLMo (p = 0.99 each). No hypothesis is decided by this test, and
the paired comparison of Table A2 uses no baseline.

H1b also has a graded secondary outcome (Amendment 3), the mean normalized edit
distance between the answer and the true row, a measure that Ward et al. use to
detect memorized strings [@ward2025tables]. On the 103 Iris queries
it is 0.111 for Mistral-Nemo and 0.174 for Vikhr-Nemo, and 0.085 for
Qwen2.5, 0.060 for T-lite, and 0.082 for ruadapt-Qwen. For the first two
pairs it moves in the direction of the exact matches; ruadapt-Qwen is as
close to the true rows as its parent although it reproduces fewer of them
exactly. The means hide the
distribution: after number normalization, 46, 33, 63, 72, and 58 answers of the
five models, in the same order, are exact, 11, 8, 7, 8, and 10 lie within 0.1 of the true row,
43, 56, 33, 23, and 34 within 0.5, and 3, 6, 0, 0, and 1 farther away. With four or five files per pair, a Wilcoxon test on this outcome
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
on average, and the models marked with a dash were not run on them. The post-cutoff control lies outside the family. All 36 header tests fail.*

### A.3 Russian high-exposure tables (H2e)

<!-- include: paper/tables/appendix_a3_h2e.md -->

*Table A4. Every cell of the joint H2e family: matches after R1–R4 for row
completion, exact matches of the designated feature for feature
completion. Bold: positive, that is, significant after the Holm correction
over the family's 136 cells and, for row completion, with at least one
witness value reproduced (R3). GigaChat was run only on the cells that Amendment 10 selected.*

<!-- include: paper/tables/appendix_a3_h2e_positive.md -->

*Table A5. The positive cells of Table A4. Witness: witness values reproduced, of those that occur in the true rows but not in the prompts, over all record queries before R1; for the two classifications the
witness column is the name. Well-formed: the share of
answers in the shape of a row or of the feature. The p-values are against
the R2 null for row completion and against the conditional baseline for
feature completion, which is the lookup baseline for names from codes; Holm
p is adjusted over the family.*

### A.4 Classification rows by distance from the prompt

For each query, the distance is the normalized Levenshtein distance between
the name in the true next row and the closest name among the eight prompt
rows. The bins were fixed on the Mistral-Nemo pair, before any other model
ran on these files. Each cell gives the names reproduced, then in parentheses the whole rows reproduced, of the queries in the bin. The last column of
the ICD-10 table is the far bin of §5.3.

<!-- include: paper/tables/appendix_a4_bins_mkb10_v2.md -->

*Table A6. Russian ICD-10 row completion by distance bin.*

<!-- include: paper/tables/appendix_a4_bins_okved2.md -->

*Table A7. OKVED 2 row completion by distance bin.*

![**Figure A1.** Far names and names from codes (§5.3) for every model that ran them. Dashed lines: the criteria that Amendment 10 fixed for GigaChat.
Dotted lines: the pooled rate of the six other models
(left) and the lookup baseline (right).](paper/figures/classifier_text.png)

*Shared entries.* The seven far names of the six other models are *N43.4
Spermatocele* (Mistral-Nemo, Vikhr-Nemo, Qwen2.5, T-lite), *E78.5
Hyperlipidemia, unspecified* (Mistral-Nemo, Vikhr-Nemo), and *Q30.8 Other
congenital malformations of nose* (Vikhr-Nemo). In all three every content word of the name already appears in the prompt, and all four Russian-pretrained models write all three. Each Russian-pretrained model thus writes every far name of the six others, which fixes the overlap of every pair and hence the exact McNemar tests. For YandexGPT,
base and instruct alike, p < 10^−4^ against each of the six. For
GigaChat base p is 0.004 against Llama-3.1 and ruadapt-Qwen, 0.008 against
Qwen2.5 and T-lite, 0.016 against Mistral-Nemo, and 0.031 against Vikhr-Nemo;
for GigaChat instruct it is 0.031, 0.063, 0.125, and 0.25 in the same order.
None of these tests is corrected.

*New words.* Content words are the words of three letters or more, without
function words and without *other*, *specified*, *unspecified*, *kind*, and *form*. Two words
count as the same if they share their first letters, all but the last and at
most five, so that a new case ending does not make a word new. The 38 queries
whose next entry is a place-of-occurrence phrase of the external causes are left
out; each of these ten phrases is printed more than 200 times in the file and
names no entry. No model but YandexGPT writes any of them, once in each version.
In 12 of the remaining 83 queries every content word already appears in the
prompt; there YandexGPT base and instruct write 8 and 7 names, GigaChat base and
instruct 5 and 3, and the six others 0–3. The limit of 0.5 was fixed before these models ran, but the result for GigaChat
instruct depends on it: with a limit of 0.40, 0.45, 0.55, or 0.60 its exchange
test gives p = 0.09, 0.22, 0.06, and 0.12, while GigaChat base stays below 0.05 and
YandexGPT below 10^−4^. Without any limit, 131 queries have a name with a new word, and the other models write 3–7 of them,
YandexGPT 30 and 21, and GigaChat 18 and 12. The zeros of the six others
therefore hold only for names that are both new and far.

*The exchange test* of §5.3 treats the three base families of the other
models (Mistral, Qwen, and Llama) as three units; a family scores on a query
if any of its members does. Within each query the model under test is
exchanged with these units, which gives an exact distribution of its count,
and the p-value is twice the upper tail. Formally, let $h_q$ be the number of the
four units that are correct on query $q$; under the null hypothesis the count of
the model is $K = \sum_q \mathrm{Bernoulli}(h_q / 4)$, and with $k$ observed hits
$p = \min(1, 2 P(K \ge k))$. The test treats queries as independent, and it shows
that a checkpoint differs from three families on these queries, not that
pretraining groups differ.

<!-- include: paper/tables/appendix_a4_description.md -->

*Table A8. Names from codes in OKVED 2, split by whether the prompt shows the
official description of the class. Right name, library: names matched under the
library's reading, which skips answers that start with a blank line or omit the
field's name (unread); the last column uses this reading too. The other columns score the first line of every answer
against the 2,702 official names of the file. Official wording, distinct, and
60+ characters: answers that are word for word an official name absent from the
prompt, the number of different names among them, and those of at least 60
characters. Nearest is right: of all official names, the one most similar to
the answer is that of the class asked for. Right division: the most similar
name (similarity of at least 0.6, one minus the normalized edit distance)
belongs to the two-digit division of the code. Official wording, right group:
the answers in official wording that name a class of the same three-digit
group. In parentheses, the counts expected if the answers were dealt at random to other records of
the same section. Near miss: answers that are not an official name but have a
similarity of at least 0.9 to one.*

Similarity to the right name alone would mislead, because many official names
share a template. Of the 87 answers of the Russian-pretrained models that are
similar to the right name (0.6 or more), 53 are word for word the name of
another class. An earlier draft of this paper counted such answers as close
names; we dropped the measure for this reason.

<!-- include: paper/tables/appendix_a4_tests.md -->

*Table A9. Tests of the measures of §5.3 against the six other models. Each cell
gives the p-value of the exchange test, the same after Holm's correction over
the 24 tests of the table, and the largest of the six uncorrected exact McNemar
p-values.*

*The lookup baseline of names from codes.* The value of 3.4% comes from one
nearest neighbor on the encoded remaining columns, cross-validated in five folds, and was fixed before
the first run. Other definitions give more, partly because 159 of the 2,986 records share their
name with one of their own subclasses: 5.6% for the record with the smallest edit distance over all remaining
fields, 9.4% for the longest common prefix of the code, and 12.3% for the
smallest edit distance between codes. At 5.6%,
three of the four models remain positive after the Holm correction (GigaChat
instruct does not); at 9.4% or 12.3%, none does. Such a lookup reads the whole file, so
these are not rates that a model without memory could reach from a prompt of five records. But
they show that a count of 26–32 of 250 is not large in itself. What the baseline
cannot explain is the difference between models that received the same prompts.

*The measures with the files exchanged.* On names from codes in ICD-10,
YandexGPT instruct names 10 of 250, GigaChat base and instruct 3 each, and
the six others none; the library could read none of YandexGPT base's answers.
On far names in OKVED 2, YandexGPT writes 9 and 10 of 116 and the six others
2–6 (Table A7; exchange test p = 0.09 and 0.03). With a new word the counts are 6
and 7 of 104 against 2–4 (p = 0.33 and 0.11; here the far bin has 115 queries,
because one name lies at 0.49 or 0.50 depending on how its row is parsed); of the 16 such names that the six
others write, 11 consist of words that stand elsewhere in the prompt, for
example in the descriptions of neighboring classes. GigaChat did not run that row
test.

Nothing suggests that the models saw this particular export of ICD-10: no
model reproduces the identifier of the higher-level record or the code
prefix that only the export contains. But the prompt omits them in only 11
and 2 queries, too few to rule out that the models saw it.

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
moves the verdicts as §3.3 predicts. At τ = 0.05, one row cell that fails the correction at τ = 0.10 clears it: the Moscow street register for YandexGPT base, with
11 matches of 250. Nine of the 11 are on queries whose true row lies
between 0.05 and 0.10 of a prompt row, and at τ = 0.10 the cell keeps 2 of
216. In the other direction, 10 of the 18 positive row cells survive at
τ = 0.20 and 7 at τ = 0.30; by Amendment 7 the 11 that do not hold over the
whole range are threshold-dependent. At τ = 0.30 the only ICD-10 cells left
belong to Russian-pretrained models, the two YandexGPT models and GigaChat base,
with 7, 5, and 4 of 105 queries, in line with the far names of §5.3. On OKVED 2,
however, Qwen2.5 and T-lite survive beside YandexGPT. On Iris the stricter thresholds keep 9 and 2 of 142
queries, too few to judge.

## Appendix C. Deviations, amendments, and data

### C.1 Amendments to the preregistration

| no. | date | what changed | why | written |
|---|---|---|---|---|
| 1 | 2026-08-11 | Russian file list frozen with hashes | as promised in the preregistration | before any model was queried on the files |
| 2 | 2026-08-11 | canon refrozen with Unix line endings | Windows conversion; no measurement affected | before the canon runs |
| 3 | 2026-08-11 | graded secondary outcome for H1b; number normalization; chat-template asymmetry logged | most canon cells were zero in the validation run of a 7B model | after that validation run, before the main canon runs |
| 4 | 2026-08-14 | parameters of Bordt et al.'s code for open models; the 2 × 2 comparison of prompting modes, with a rule for switching | weak results in chat mode; the authors' own code | after the chat-mode pilot, before the 2 × 2 comparison |
| 5 | 2026-08-15 | detection limit beside every zero; a second post-cutoff control | power; interpretability | before the Russian runs |
| 6 | 2026-09-07 | first-token baseline from the data; H4a only under chat; H3 precondition | the library's baseline depended on the model | after six first-token cells had been scored |
| 7 | 2026-09-09 | rules R1–R5, witness columns | registry structure (§3.3) | after one session on the Russian files had been scored |
| 8 | 2026-09-09 | YandexGPT and GigaChat added; OLMo as method check | open weights released | before these models ran |
| 9 | 2026-09-18 | nine high-exposure Russian tables (H2e) with predictions | single-source files negative | before any H2e run |
| 10 | 2026-12-18 | GigaChat scope; prediction with thresholds | a three-times-slower model | before GigaChat's first valid run |
| 11 | 2026-12-18 | H3 not testable at the preregistered power; second post-cutoff control withdrawn | power analysis; no positive H2 cell | after the canon and Russian runs |
| 12 | 2026-12-19 | a session may queue more runs than it can finish | scheduling only; no measurement affected | — |
| 13 | 2026-12-19 | H4 withdrawn | cannot be posed in completion mode | after the canon and Russian runs |
| 14 | 2026-12-23 | three multilingual base checkpoints and ruGPT-3.5; official names asked for in Russian and in English | two families and no base checkpoints among the others | before any of these runs; not reported here |

*Table C1. Amendments, in the repository under `amendments/`.*

*The switch to completion mode.* Amendment 4 set the rule before the 2 × 2
comparison ran: completion mode becomes primary if it lifts row completion
"materially above chat mode (any dataset moving from ≤0.05 to ≥0.20)". Iris
rose from 9% to 36% for Mistral-Nemo (Fisher p = 7 × 10^−8^) and from 13% to
23% for Vikhr-Nemo (p = 0.06). We read the condition as met, although not by the numbers in parentheses, since chat mode already stood at 9%. The
report on the comparison records this reading.

**Decision rules and outcomes.**

| claim | origin | decision rule | outcome |
|---|---|---|---|
| H1 | preregistered | at least one Russian-centric model positive on at least 2 of 6 canon files | confirmed; in substance Iris and the Diabetes header |
| H1b | preregistered; graded outcome from Amendment 3 | paired comparison per file; Wilcoxon across files | no paired change survives Holm; the Wilcoxon test is uninformative |
| H2 | preregistered | refuted if all cells are negative, the positive control passes, and the control file stays negative | not confirmed: 36 negative, 2 inconclusive |
| H2e | Amendment 9 | at least one Russian-centric model positive on a classification or reference table | confirmed; the strong form (every multilingual model negative) is not established, because one cell is inconclusive |
| H2e, exposure | Amendment 9, prediction | the rate rises with exposure | not supported |
| official wording, right division and group, new words | introduced after all runs | — | exploratory |
| GigaChat | Amendment 10, exploratory with fixed criteria | at least 14 of 250 names from codes and at least 4 of 121 far names, each significant, by at least one model each | met by both models |
| H3 | preregistered | difference in differences of at least 3 points, permutation p < 0.05 | withdrawn: at most 8% power in the case as measured (Amendment 11) |
| H4 | preregistered | McNemar over verdicts, or Wilcoxon with a median drop of at least 25% | withdrawn (Amendment 13) |

*Table C2. Status of every hypothesis and claim.*

### C.2 Other departures from the plan

**Not run.**

- The multiple-choice probes of Silvestri et al. on transformed copies of the
  Russian files, the knowledge-level heuristics of `tabmemcheck`, and the
  planned classification of every positive by the taxonomy of Gorla and
  Puduppully.
- Feature completion on the five single-source files, which Amendment 6
  deferred to cells where row completion was positive; and the first-token
  test, whose precheck none of these files passed.
- Row completion on California Housing, except for Mistral-Nemo (0 of 250).
- Few-shot accuracy by prompt language (H4b), and the reporting of
  majority-class lift planned for H3.
- The rank correlation between exposure and hit rate announced in Amendment
  9: with nearly all rates at zero we report the comparison in words only.
- The second post-cutoff control, a twin built like the registry files. It was meant to validate positive H2 cells, and there are none (Amendment
  11). R5 would also have required one for ICD-10; none exists (§3.3).

**Reduced.** One serialization of each file and one seed instead of four and
three. Verbatim memorization is defined on the published file, and greedy
decoding at pinned revisions proved deterministic: the ten row-completion
cells of the Mistral-Nemo pair on the canon, repeated four days later, gave
identical counts.

**The rule of the header test.** The preregistration asked for a verbatim
continuation of at least one full *next* row, in the best of four splits. We
counted any complete later row in the best split, the criterion we had written when reproducing
Bordt et al. Under the strict wording one pass is lost: Qwen2.5 on Adult.
If every split counted instead of the best one, four passes would be added:
Titanic for Mistral-Nemo, Qwen2.5, and T-lite, and the Russian ICD-10 for YandexGPT base.
All eleven passes on Iris and all four on Diabetes hold under each reading, and so does H1.

**Added without an amendment.** The lookup baseline of names from codes was
fixed before the first OKVED 2 feature run, but only in a report. The check that
an answer has the shape of a row was changed from counting delimiters to
parsing CSV after quoted fields broke the count; this moved one cell from
inconclusive to negative (retail chains, YandexGPT instruct). The split of OKVED 2 by description, its three scores, and the count of far names
with a new word were made on December 22–23, 2026, after all runs reported here;
the right three-digit group and the near misses were added on December 23 in
response to a review of the draft. Amendment 8 planned to report the contrasts
between base and instruct checkpoints without a test; the tests in Table 3 were
added later.

**A rule applied late.** R5 refers to files in which more than 10% of rows have
a near duplicate. We had judged ICD-10 by a sample of 3,000 windows (9.4%) and
found only while checking this paper that the share over the whole file is 10.3%
(1,518 of 14,764 windows). For OKVED 2 it is 6.2%.

**Written after seeing data.** Amendment 7 (rules R1–R5) followed one scored
run on the Russian files; its witness columns for the city reference were
chosen after that run had shown the models reproducing 10–23% of the public
address and territorial codes but none of the file's own identifiers.
Amendment 6 replaced the preregistered first-token baseline after six cells had
been scored; on Iris the two baselines disagree for three models (Appendix
A.1).

**A recovered result file.** In the last session two GigaChat runs started in
the same second and wrote to the same file names. The call log kept every
call of both, but the result file of one run was overwritten. Its counts
were rebuilt from that run's console log and checked against an independent
rescoring of the call log; the script is in the repository.

**Dates.** The preregistration and Amendments 1–9 entered the present
repository in one commit on December 13, 2026. Their earlier history is in a
repository kept on the first author's computer. There the preregistration was
committed on July 17, 2026, at 11:52 (UTC+3), two weeks before the first query
to any model on July 31, and the copy of the file kept there is identical to
the released one (SHA-256 `9150c644…a325`). Commits that name the dataset
freeze and the later changes of protocol run from August 1 to September 18, and
the last of them, Amendment 9, precedes the first run on its files by two days.
Up to September 9 the commits to these files appear there twice with identical
times, so this earlier history, too, seems to have been rewritten once; what the
rewriting changed is not recorded.
Git takes these times from the committing computer, so they are our own
evidence and not a third party's. Amendment 10 was committed on December 18 at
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
before any correction. The share for ICD-10 is that of the sampled queries; over the whole file it is 10.3%, the figure that R5 uses.*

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
entries marked ‡, whose terms we read on December 23, 2026, in a search engine's copy of the publisher's page.*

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
fragments of the file (whole rows, or for the classifications the name field
alone; the two kinds are not comparable), and of files carrying the file's name where the
name is distinctive (generic names such as `city.csv` are not counted),
measured on September 18, 2026, before any H2e run (Amendment 9). Wikipedia:
2025 page views of the Russian Wikipedia article on the table's subject. A
dash: not counted.*
