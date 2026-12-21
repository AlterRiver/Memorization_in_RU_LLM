---
title: "Do Russian Elephants Forget? A Preregistered Audit of Tabular Data Memorization in Open Russian-Language LLMs"
author: "[Author names and affiliations withheld in the draft]"
bibliography: paper/references.bib
---

<!--
DRAFT v0.7, 2026-12-21 (revised after the first internal review).
- Every number in this file is produced by `python src/paper_tables.py` or
  `python src/paper_appendix.py` (output in paper/numbers.json,
  paper/tables/, paper/figures/) or quoted
  from a report in reports/ that names its source file in results/.
- Every measurement is in: the last GigaChat session (G2b) ran on
  2026-12-21.
- Citations are pandoc keys into paper/references.bib.
- Build: bash paper/build.sh. It replaces each "include" comment with the
  table it names, then runs pandoc.
-->

## Abstract

Language models are routinely evaluated on public tabular datasets they may
have seen in training, and Bordt et al. showed that GPT-3.5 and GPT-4
reproduce popular datasets verbatim. Neither Russian-language LLMs nor
Russian tables have been audited this way. We report a preregistered audit
of eleven open-weight models of 7–20B parameters: three multilingual
models, three Russian adaptations of them, the base and instruct
checkpoints of two families pretrained from scratch with a large share of
Russian text (YandexGPT-5 Lite and GigaChat), and OLMo as a method check.
They are tested on 21 tables: the Western canon, five single-source Russian
open datasets, nine Russian tables that the web repeats, and a control
collected after every model's training cutoff. At this scale the canon
reduces to Iris: ten of eleven models reproduce random Iris rows, none
reproduces a random row of any other canon file, and no Russian adaptation
removes the Iris memory. No model reproduces any single-source Russian
dataset (38 cells, smallest raw p = 0.73). Every model that ran them passes
the standard row-completion test on the Russian ICD-10 and the OKVED 2
industry classifier, but this is reconstruction of an ordered list from the
prompt. Only the two from-scratch families hold these classifiers as text:
they name 6–18 of 121 distant ICD-10 rubrics against 0–3 for the other
models, and 26–32 of 250 OKVED 2 names from codes against 3–12, as we
predicted for GigaChat before its first valid run. We also show that chat
prompting can mask a difference between models, that row completion needs
a near-duplicate rule on ordered data, and that one of the original
paper's formats costs 8.7 accuracy points even on unseen data.

## 1 Introduction

Ask a language model to continue the first eight rows of the Iris dataset
and it will often write the ninth row correctly, to the last digit. The
rows are measurements of different flowers, so the eight do not determine
the ninth, and a correct answer is evidence that the model has seen the
file. (Section 3.3 deals with the exceptions, rows that nearly repeat.)

Bordt et al. turned this observation into four tests and showed that GPT-3.5
and GPT-4 had memorized many of the datasets on which language models are
routinely evaluated [@bordt2023testing; @bordt2024elephants]. The finding
matters beyond privacy. When a model has seen a dataset, its few-shot
accuracy there partly measures recall rather than learning, and Bordt et
al. reported an average six-point drop in accuracy when memorized datasets
were lightly perturbed. Follow-up work has probed latent knowledge of public
tables [@silvestri2025latent], built perturbation-based detectors
[@ronval2025detection], traced the apparent generalization of a tabular
language model to train–test leakage [@gorla2026illusion], and added
memorization probes to benchmark suites [@grushina2026tablens]. All of it uses
English data and English-centric models.

This leaves two gaps, and they compound. The first is the models. Most
Russian-language LLMs start from a multilingual model and adapt it to
Russian, by continued pretraining with or without a new vocabulary, as
T-lite and ruadapt do [@tikhomirov2024ruadapt], or by instruction tuning
alone, as Vikhr-Nemo does [@nikolich2024vikhr]. A few, YandexGPT and
GigaChat [@gigachat2025], are pretrained from scratch on corpora with a
large Russian share. Russian evaluation suites guard against leakage by
keeping their test sets closed [@fenogenova2024mera], but nobody has
checked what the models already know. The second gap is the data. Russian
tables are different objects from the Western canon. Official classifiers
such as the Russian edition of ICD-10 or the OKVED 2 industry codes are
reprinted across the Russian web, while the open-data exports of government
portals are published by a single source. A model trained on Russian text
may therefore know Russian tables in ways that no English study could
observe.

We ask four questions. Have Russian-centric models memorized the Western
canon (H1)? Does adaptation to Russian retain, attenuate or amplify what the
parent model memorized (H1b)? Have they memorized Russian open datasets
(H2)? And do they hold the Russian tables that the web repeats (H2e)? The
first three, with their decision rules and corrections, were preregistered
before any model was queried [@prereg2026]; the fourth was added by
amendment after the open datasets came back negative. Every deviation is a
dated amendment, Section 7 gives the status of every hypothesis, and
negative results are reported as results.

Our contributions are the following.

1. **A reproduction and a re-analysis of Bordt et al.** Their memorization
   tests reproduce: 14 of 15 comparable cells agree on GPT models, and 8 of
   8 definite per-dataset verdicts agree on OLMo-7B. The GPT-3.5 checkpoint
   behind their tables no longer exists, so audits of closed models expire.
   From the authors' own 171,768 logged responses we show that the
   memorization effect in their few-shot experiment is three to four points
   under every format, and that the six-point headline adds to it the cost
   of one format that makes the task harder for every dataset (§4).
2. **The first audit of Russian-language LLMs for tabular memorization.**
   Eleven models in three lineages and a method check, each adaptation
   queried on prompts identical to its parent's. At 7–20B, verbatim
   memorization of the canon reduces to Iris, and Russian adaptation does
   not remove it (§5.1).
3. **A null result on Russian open data, with its power stated.** No model
   reproduces any single-source Russian dataset; on four of the five files a
   true rate of 1.2–2.7% of queries would have been detected, and the
   post-cutoff control stays at zero for all nine models that ran it
   (§5.2).
4. **A separation that the standard test misses.** Row completion is
   positive on Russian classifiers for every model that ran it. Two content
   measures show that only the models pretrained from scratch with a large
   Russian share hold the classifiers as text, and that adapting a
   multilingual model to Russian does not confer this. A prediction with
   numeric thresholds, written after YandexGPT and before GigaChat's first
   valid run, held (§5.3).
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
on Russian classifiers must be read (§5.3). Aligned chat interfaces suppress
extraction that the underlying model still permits [@nasr2023scalable], which
bears on how models are prompted (§6.1). What a model knows about an entity
grows with how often the entity occurs in pretraining data
[@kandpal2023longtail], and contamination seen only a few times can be
forgotten over the course of large-scale training [@bordt2025forget].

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
[@ward2025tables]. LLMs exploit the meaning of feature names in few-shot
classification [@hegselmann2023tabllm], which matters for any format that
removes them (§4). All of this work uses English data and English-centric
models.

**Detecting training data without verbatim output.** A second family of
methods asks whether a text was in the training data from the model's
probabilities rather than its generations: the likelihood of the canonical
order of a benchmark against shuffled orders [@oren2024proving], the
probability of the least likely tokens [@shi2024detecting], or guided
completion [@golchin2024timetravel]; Cheng et al. survey the field
[@cheng2025survey]. Membership inference against pretrained LLMs is close to
chance in controlled settings [@duan2024mia]. We stay with the verbatim
tests: they need no access to probabilities, they compare across model
families on identical prompts, and a reproduced row is evidence by itself.
Section 8 discusses what this choice cannot see.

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
on the published bytes of each file. In the *header test* the model sees the
first rows of a file and continues it; the test passes if at least one
complete following row is reproduced verbatim. In *row completion* the
model sees eight consecutive rows taken from a random position and produces
the ninth; we count exact matches. In *feature completion* the model sees a
record without one designated high-entropy field and supplies its value. The
*first-token test* is row completion scored on the first token of the next
row. We keep the library's prompts and matching rules. We change how the
prompts reach a model (§3.2), add rules that decide which correct answers
count as evidence (§3.3), and replace the library's baselines with ones
that see only what the model sees.

Bordt et al. judged results by eye. Here every decision is a formal test
fixed in advance: a one-sided exact binomial test of the hit rate against
such a baseline, with a Holm correction within each hypothesis family at
α = 0.05. The baseline rate is treated as known, because it is computed
from the file or from a model-free predictor rather than estimated from a
sample of answers; where a comparison between two estimated rates matters,
we say so and report the two-sample test as well. No zero count is
reported alone: each carries the smallest rate the test could have detected
(Amendment 5).

### 3.2 Probe and protocol

Bordt et al. queried three of their five open models by raw continuation of
the file. We first used the library's chat mode, which wraps the rows in a
system prompt and five question–answer examples from other datasets. A
preregistered 2 × 2 comparison on Mistral-Nemo and Vikhr-Nemo (§6.1) showed
that chat mode does not just lower extraction: it lowers it by a different
amount in each model, with an odds ratio of 5.6 for the parent model and 1.9
for its adaptation. We therefore made raw continuation ("completion mode")
the primary probe (Amendment 4). We also aligned the remaining parameters
with Bordt et al.'s own code for open models: eight prefix rows for row
completion, five example records before the incomplete one for feature
completion, 350 characters for the header test, and the library's default
generation budget. A row-completion prompt is the eight rows and nothing
else.

All models run with greedy decoding, in 4-bit NF4 quantization
[@dettmers2023qlora], on a single NVIDIA T4, at revisions pinned by commit
hash. Instruction-tuned models receive the same raw text as base models,
without their chat template. The two members of a pair receive
byte-identical prompts in identical order, so the paired comparisons are
exact McNemar tests.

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
other model was run on them, we fixed four rules (Amendment 7). The counts
that forced the rules were seen first, and the amendment says so. Two
choices in it bear on the canon. Every model is positive on Iris at
τ = 0.05, and every model except Llama-3.1 at τ = 0.10, the threshold we
use; the stricter thresholds leave 9 and 2 of 142 Iris queries, too few to
judge (Appendix B). An alternative null that the amendment considered and
rejected, the file's whole near-duplicate share, would have made even
Vikhr-Nemo's Iris cell negative (p = 0.89).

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
  classifier codes do not. On the two classifiers of §5.3 the witness is
  the name. The witness columns of the city reference were designated after
  the first session, which had shown the models reproducing 10–23% of the
  public classifier codes (KLADR, OKATO, OKTMO) absent from the prompt and
  none of its FIAS identifiers, coordinates or population figures.
- **R4.** A query whose target is a fragment of a multi-line record is
  dropped.

The same rules apply to the canon. On Iris they keep 103 of 142 queries, and
every model's Iris verdict is reported on those 103.

### 3.4 Models

| lineage | model | params | what the developers report about Russian in training |
|---|---|---|---|
| multilingual | Mistral-Nemo-Instruct-2407 | 12B | "a large proportion of multilingual and code data"; share not disclosed |
| multilingual | Qwen2.5-7B-Instruct [@qwen2024qwen25] | 7B | 18T tokens; Russian one of 29+ languages; share not disclosed |
| multilingual | Llama-3.1-8B-Instruct [@grattafiori2024llama3] | 8B | about 15T tokens, 8% of them in all non-English languages together |
| method check | OLMo-7B [@groeneveld2024olmo] | 7B | 2.5T tokens of Dolma [@soldaini2024dolma], English |
| Russian adaptation | Vikhr-Nemo-12B-Instruct [@nikolich2024vikhr] | 12B | Mistral-Nemo-Instruct plus instruction tuning (150k instructions) and preference tuning; no added pretraining |
| Russian adaptation | T-lite-it-1.0 | 7B | Qwen2.5-7B plus continued pretraining, 100B then 40B tokens, mainly Russian (web, books, code) |
| Russian adaptation | ruadapt-Qwen2.5-7B [@tikhomirov2024ruadapt] | 7B | Qwen2.5-7B with a new Russian vocabulary and continued pretraining on a curated Russian corpus |
| from scratch | YandexGPT-5-Lite-8B, base and instruct | 8B | 15T tokens, "mainly Russian and English" |
| from scratch | GigaChat-20B-A3B, base and instruct [@gigachat2025] | 20B MoE, 3B active | about 9.5T tokens seen; web part 26% Russian, 64% English |

*Table 1. Models. Revisions are pinned in `models.lock`. The last column
quotes model cards and technical reports; Appendix D gives the sources.*

We call the adaptations and the from-scratch models *Russian-centric*; we
call the multilingual model an adaptation starts from its *parent*, and
keep *base* for checkpoints without instruction tuning. The preregistration
named the three adaptation pairs. YandexGPT-5 Lite and GigaChat had been
API-only, and we added them when their weights were released (Amendment 8).
The reason, stated before they were run, is that an adaptation can only add
what its adaptation corpus contained, so Russian tables would be memorized,
if anywhere, by a model that saw a large volume of Russian web text in
pretraining. Table 1 shows that "from scratch" and "a large volume of
Russian text" go together in our sample: by its developers' figures,
GigaChat alone saw on the order of a trillion Russian web tokens, against
140B mostly Russian tokens added to T-lite and none added to Vikhr-Nemo. Our
design cannot separate the two (§8). OLMo-7B is the one model of our size
for which Bordt et al. publish per-dataset verdicts, which makes it a check
on our method rather than a subject of the study.

### 3.5 Datasets

The *Western canon* consists of Iris, Wine, Diabetes, Titanic, Adult and
California Housing, byte-identical to the files Bordt et al. tested except
Titanic, whose identity we could not verify (§8). California Housing enters
only the header and feature tests; both fail for all seven models that ran
them, and it is not shown further.

The *single-source Russian open data* are five Russian-language tables
published before 2023, each with at least 300 rows and a high-entropy
feature, frozen with SHA-256 hashes before any model saw them
(Amendment 1): the HFLabs city reference (1,117 rows), a register of federal
government domains (7,528), two Moscow open-data exports on land plots
(5,881) and non-stationary retail sites (10,212), and a Kaggle table of
retail chains (2,737). Each is published by one source. GitHub code search
finds two row fragments of four of them in no file at all, and of the city
reference, which is itself distributed as a GitHub repository, in 26 and 31
files; two Iris rows occur in about 26,000 files each (Appendix D).

The *tables the Russian web repeats* were chosen for their exposure, after
the single-source files came back negative, and frozen with predictions
before any run (Amendment 9). Four are official classifiers that the state
publishes and that reference sites, registries and company profiles reprint:
the Russian ICD-10 (14,772 rows), OKVED 2 industry codes (2,986), OKSM
country codes (453) and OKPDTR occupation codes (8,182). Two are Moscow
reference tables, of streets and of metro stations. Three are datasets of
Russian machine-learning courses and competitions: cardiovascular disease,
telecom churn, and the "Alice" session-tracking competition. GitHub is a
poor proxy for the web pages that reprint a classifier, so for these tables
the exposure is argued from how they are published rather than measured.

The *fresh control* is a table of 1,196 job vacancies from the federal
portal Rabota Rossii, created between 1 June and 1 August 2026 and
downloaded on 1 August, after every model's reported training cutoff. A
positive verdict on it would mark a test as unreliable for that model.

## 4 Reproduction and re-analysis of Bordt et al.

**The tests reproduce.** We call a cell consistent when the published rate
lies in the 95% confidence interval of ours, or, for the header test, when
the verdict is the same. Of 15 comparable cells, two on `gpt-4-0613` (the
paper's own checkpoint) and 13 on GPT-3.5, 14 are consistent. On GPT-4, Iris
rows come back at 24 of 25 queries against the published 125 of 136. The
exception is GPT-3.5 Iris row completion at 20 of 50 against 35 of 136, more
memorization on a later checkpoint, though a two-sample test does not
separate the two (Fisher p = 0.07).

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
released. One path covers every cell and reproduces every published value
within ±0.01; two independently written partial paths agree with it to four
decimals on the cells they cover (Table 2).

| transformations averaged | memorized datasets | novel datasets | difference |
|---|---|---|---|
| perturbed and task | −3.6 pp | +0.2 pp | −3.9 pp |
| statistical | −11.9 pp | **−8.7 pp** | −3.3 pp |
| all three (the published headline) | −6.4 pp | −2.7 pp | −3.7 pp |

*Table 2. Change in few-shot accuracy relative to the original format,
averaged over GPT-3.5 and GPT-4, recomputed from Bordt et al.'s responses.
The memorized and novel columns contain different datasets, five each.*

The perturbed and task formats break verbatim recall but keep the meaning of
the features. They cost memorized data 3.6 points and novel data nothing,
which is a clean memorization effect. The statistical format also removes
the meaning of the features: it standardizes the values and renames the
columns X1…Xn, and LLMs rely on feature names in few-shot classification
[@hegselmann2023tabllm]. It costs 8.7 points on the novel datasets, on
four of the five (from −20.1 to +1.9 points per dataset). Read as a
difference between memorized and novel data, the memorization effect is
3.3–3.9 points under every format, and the six-point headline adds to it the
cost of a format that makes the task harder for every dataset. Bordt et
al.'s Table 4 shows the novel-data drop; their summary sentence does not
carry it, and their linear and tree-based baselines cannot reveal it,
because they never read feature names. TabLens reaches a compatible
conclusion from the other side: the accuracy gap it observes on post-cutoff
datasets is more consistent with difficulty than with memorization
[@grushina2026tablens].

## 5 Results

Figure 1 summarizes every verdict; the subsections below take its three
blocks of columns in turn.

![**Figure 1.** One verdict per model and table. Dark: positive; light:
tested and negative; hatched: inconclusive, because fewer than half of the
answers had the table's shape; dashed outline: not run (OOM: ran out of
memory). Labels give the share of row-completion queries reproduced after
the near-duplicate rules, or of feature-completion queries where only that
test ran (0: none; <1%: below one percent). H: the header
test passes, while random rows are not reproduced above the null. F:
positive by feature completion only. A cell is positive if any of its tests
is positive and is labelled with its row share when row completion is the
positive test. YandexGPT and GigaChat ran the header test on Iris only, OLMo
ran the canon only, and GigaChat ran the core scope of Amendment 10.
†: the post-cutoff control. \*: the two classifiers of §5.3, where a positive
row cell does not by itself mean memory.](paper/figures/verdict_map.png)

### 5.1 The Western canon: Iris, and the first rows of Diabetes

| model | Iris rows (of 103) | p | header passes |
|---|---|---|---|
| Mistral-Nemo 12B | 36 | 9 × 10^−34^ | Iris, Diabetes |
| Qwen2.5 7B | 58 | 9 × 10^−69^ | Iris, Diabetes, Adult |
| Llama-3.1 8B | 5 | 0.068 | Iris |
| OLMo 7B | 9 | 4 × 10^−4^ | Iris |
| Vikhr-Nemo 12B | 24 | 2 × 10^−18^ | Iris, Diabetes |
| T-lite 7B | 67 | 2 × 10^−85^ | Iris |
| ruadapt-Qwen 7B | 50 | 4 × 10^−55^ | Iris, Diabetes |
| YandexGPT-5 Lite base | 52 | 2 × 10^−58^ | Iris (only file tested) |
| YandexGPT-5 Lite instruct | 37 | 4 × 10^−35^ | Iris (only file tested) |
| GigaChat-20B-A3B base | 46 | 1 × 10^−48^ | Iris (only file tested) |
| GigaChat-20B-A3B instruct | 34 | 5 × 10^−31^ | Iris (only file tested) |

*Table 3. The canon under completion prompting. Iris rows are counted on the
same 103 queries for every model, after rules R1–R4; p is against the R2
null of 2.1%. No model reproduces a random row of Wine, Diabetes, Titanic or
Adult. Appendix A.1 gives all four tests.*

Ten of eleven models reproduce random Iris rows, at rates from 9% to 65% of
queries. The exception, Llama-3.1-8B, passes the header test on Iris but
does not reproduce random rows above the null. Not one random row of Wine,
Diabetes, Titanic or Adult comes back from any model, in 100–250 queries per
file. The answers are well-formed rows with the right columns and plausible
values, and their content is wrong. The header passes on Diabetes and Adult
match what Bordt et al. describe for open models: "evidence for the
memorization of the initial rows and not of the entire dataset".

H1 asks whether a Russian-centric model holds at least two canon files, and
it is confirmed by its letter: Vikhr-Nemo and ruadapt-Qwen are positive on
Iris rows and on the Diabetes header. The Holm correction over the H1 family
changes no verdict, since every Russian-centric p-value outside Iris is at
least 0.35. Substantively, the canon these models carry is Iris plus the
opening rows of Diabetes, and in this they do not differ from their parents.

| pair | both | first only | second only | difference, pp [95% CI] | exact McNemar p | Holm p |
|---|---|---|---|---|---|---|
| Mistral-Nemo → Vikhr-Nemo | 17 | 19 | 7 | −11.7 [−21.1, −2.2] | 0.029 | 0.087 |
| Qwen2.5 → T-lite | 46 | 12 | 21 | +8.7 [−2.1, +19.5] | 0.16 | 0.30 |
| Qwen2.5 → ruadapt-Qwen | 42 | 16 | 8 | −7.8 [−17.0, +1.4] | 0.15 | 0.30 |
| YandexGPT-5 Lite base → instruct | 30 | 22 | 7 | −14.6 [−24.4, −4.7] | 0.008 | 0.016 |
| GigaChat base → instruct | 26 | 20 | 8 | −11.7 [−21.5, −1.8] | 0.036 | 0.036 |

*Table 4. Paired Iris rows, on the same 103 queries. Holm is applied within
the three adaptations (H1b) and within the two instruction-tuning contrasts,
which Amendment 8 adds as exploratory.*

For H1b, Table 4 compares each adaptation with its parent on identical
prompts. Russian adaptation does not remove inherited memorization: every
adaptation still reproduces Iris at 23–65% of queries. Its direction is not
common to the three. Vikhr-Nemo holds fewer rows than its parent, by 11.7
points, which does not survive the correction over the three pairs
(p = 0.087); the two Qwen adaptations lie on opposite sides of theirs, and
each confidence interval includes zero. "Retained" is therefore the absence
of a detectable change, with changes of up to about 20 points still
compatible with the data. The two Qwen adaptations do differ from each
other: T-lite holds 26 Iris rows that ruadapt-Qwen lacks, and ruadapt-Qwen
holds 9 that T-lite lacks (p = 0.006, exploratory). Instruction tuning
attenuates memorization in both from-scratch families, and both contrasts
survive their correction. The confirmatory test that the preregistration
named for H1b, a Wilcoxon test across datasets, has one informative dataset
per pair, because the other canon files are zero for every model. The
graded secondary outcome added by Amendment 3, the mean normalized edit
distance between answer and truth, agrees on Iris (Vikhr-Nemo farther from
the true rows, T-lite closer) and is flat on the other files; with four or
five files per pair its Wilcoxon test cannot reach p < 0.05 (p ≥ 0.125 for
the adaptations).

### 5.2 Russian open data: nothing, at detection limits of one to three percent

| file | rows | queries kept | Russian-centric models | multilingual models |
|---|---|---|---|---|
| City reference (HFLabs) | 1,117 | 250 | 0 | 0 |
| Federal domains | 7,528 | 111 | 1 | 1–2 |
| Moscow land plots | 5,881 | 249 | 0 | 0 |
| Moscow retail sites | 10,212 | 234 | 0 | 0 |
| Retail chains | 2,737 | 250 | 0 (YandexGPT pair only) | out of memory |
| Vacancies 2026 (fresh) | 1,196 | 207 | 0 | 0 |

*Table 5. Rows reproduced on the single-source Russian files after rules
R1–R4, per model. The federal-domain counts are at the null (p ≥ 0.73).
GigaChat enters through its base model only (see text).*

Across the 38 measured cells of the H2 family, 36 are negative and 2 are
inconclusive because fewer than half of their answers were rows; the
smallest raw p is 0.73, and all 36 header tests fail. Values that only
memory of the file could supply are absent too. No model reproduces any of
the 999 identifiers, coordinates and population figures of the city
reference that its prompts do not show, or any of the 493 cadastral numbers
and areas of the land-plot export. In the retail-site export three models
reproduce one or two of 394 certificate numbers and dates, in cells whose
row counts are zero. With 234–250 queries per cell, a true reproduction rate of
1.2–1.7% would have cleared the null with probability 0.8, and 1.7–2.7%
would have survived the strictest step of the Holm correction (Appendix
A.2). The federal-domain file, with 111 kept queries and a higher null, is
less sensitive: 7.0% and 10.1%. The fresh control stays at 0 of 207 for all
nine models that ran it.

The federal-domains file shows why the rules of §3.3 were needed. Before
them, the library counted 19–37 exact matches of 250 per model. All but one
or two fall on the 139 queries whose next row is a near-copy of a prompt row
or a fragment of a record, mostly the next domain in a numbered series;
on the 111 queries that remain, 1–2 per model match, at the null. The
retail-chain table, with rows of up to 1,300 characters, fits into T4
memory and an 11-hour session only for the YandexGPT pair. There it is
negative for the instruct model and inconclusive for the base model.

H2 is not confirmed. By its preregistered letter, H2 is refuted when every
Russian-centric cell is negative, the positive control has passed, and the
fresh control has stayed negative. The last two conditions hold; the first
holds for every measured cell except the two inconclusive ones. GigaChat
enters through its base model: Amendment 10 ran the instruct model only on
files where the base model is not negative, and there were none. In the
same sessions, ten of the eleven models reproduce Iris, yet none of them
holds a Russian table that one source publishes. Exposure explains this
without any property of Russian data: a text seen once is rarely
regenerated [@kandpal2022dedup], and a pipeline that drops data-heavy files
such as CSV, as Dolma's does [@soldaini2024dolma], may never show such
tables to a model at all.
The null therefore bounds what these models reproduce, not what they saw.

### 5.3 Russian classifiers: every model passes, only the from-scratch models hold them as text

The nine high-exposure tables were frozen with a prediction: if anything
Russian is memorized, it is the official classifiers, and above all by a
model pretrained on a large volume of Russian text (Amendment 9).

**The standard test fires everywhere.** Row completion is positive on the
Russian ICD-10 for all ten models that ran it, and on OKVED 2 for all eight,
the multilingual models included. Across the H2e family, 18 of 76 row cells
are positive and none of 68 header tests passes. Read at face value, this
says that every model has memorized the Russian ICD-10. That reading is
wrong.

**What the positive is.** On these files a correct ninth row is usually a
close variation of a name the prompt already shows: *disorders of calcium
metabolism* follows *disorders of magnesium metabolism*, and *multiple
closed fractures of the femur* follows the same name without *closed*. For
each query we measured the normalized edit distance from the true next name
to the closest name in the prompt, in four bins frozen after the first model
pair and applied unchanged to every later model (Appendix A.4). For the
Mistral-Nemo pair, the next name is reproduced in 26–36% of queries when it
is close to a prompt name and in about 2% when it is far. This is
reconstruction of a predictable sequence in the sense of Prashanth et al.
[@prashanth2024recite], not recall of the table. Rule R1 cannot see it,
because it compares whole rows, and in a classifier export the rest of the
row (record identifiers, dates, status fields) differs between neighbours
even when the names are near-copies.

**Two content measures.** Both ask for the official Russian name in a
setting where the prompt does not supply it. The *far bin* takes the 121
ICD-10 row queries in which the next name is at normalized distance 0.5 or
more from every name in the prompt, and counts the queries in which the
model writes that name exactly. *Names from codes* is the feature-completion
test of the H2e family on OKVED 2: the model sees five records of the file
as examples and then one record with every field except its name, and must
write the official name. Its yardstick is a lookup: a one-nearest-neighbour
predictor that, fitted on the rest of the file, returns the name of the
most similar record. It scores 3.4%. We computed
the same two measures for the other classifier as well. Those two did not
separate the models (OKVED 2 far bin: 9–10 of 116 for YandexGPT against 2–6
for the rest; ICD-10 names from codes: at most 10 of 250 for any model,
Appendix A), and Table 6 shows the two that did. They were singled out
after YandexGPT had run, so for YandexGPT they are exploratory; for GigaChat
they were fixed in advance, with thresholds (below).

![**Figure 2.** The two content measures for every model that ran them.
Dashed lines: the thresholds that Amendment 10 fixed for GigaChat before its
first valid run. Dotted lines: the pooled rate of the six models not trained
from scratch (left) and the lookup baseline (right).](paper/figures/classifier_text.png)

| model | lineage | ICD-10 far bin (of 121) | OKVED 2 names from codes (of 250) |
|---|---|---|---|
| YandexGPT-5 Lite base | from scratch | **18** | **32** (p = 2 × 10^−10^) |
| YandexGPT-5 Lite instruct | from scratch | **18** | **28** (p = 4 × 10^−8^) |
| GigaChat-20B-A3B base | from scratch | **9** | **29** (p = 1 × 10^−8^) |
| GigaChat-20B-A3B instruct | from scratch | **6** | **26** (p = 5 × 10^−7^) |
| Mistral-Nemo 12B | multilingual | 2 | 12 |
| Qwen2.5 7B | multilingual | 1 | 11 |
| Llama-3.1 8B | multilingual | 0 | 3 (inconclusive) |
| Vikhr-Nemo 12B | adaptation | 3 | 7 |
| T-lite 7B | adaptation | 1 | 10 |
| ruadapt-Qwen 7B | adaptation | 0 | 4 |

*Table 6. Classifier content. The p-values for names from codes are against
the lookup baseline. The six models not trained from scratch together name
7 of 726 far rubrics.*

**YandexGPT.** Both YandexGPT models separate from every other model on
both measures. On identical prompts, YandexGPT-5 Lite base names 16 far
rubrics that Mistral-Nemo misses, and Mistral-Nemo names none that it misses
(exact McNemar p = 3 × 10^−5^); against every other model the paired p is
below 0.002 however the hits overlap. Its hits are the next rubric of the
official text. Shown a prompt that ends with *F41 Other anxiety disorders*,
it writes *F41.0 Panic disorder [episodic paroxysmal anxiety]*; after *L12
Pemphigoid* it writes *L12.0 Bullous pemphigoid*, a case that also shows the
limit of an edit-distance bin, since the true name contains the prompt's.
The YandexGPT models hold the classification as ordered text and can recite
what comes after a rubric. Nothing points to the portal's file: where the
prompt does not show them, no model reproduces the parent-record identifier
or the record-code prefix that only this export contains, though these are
0 of 11 and 0 of 2 queries for every model, too few to exclude it. Nor do
the models hold ICD-10 as a lookup from codes: the best score is 10 of 250.

**The adaptations.** The three Russian adaptations score with their
multilingual parents, not with the from-scratch models: 0–3 far rubrics and
4–10 names from codes, against 1–2 and 11–12 for their parents. Neither 140B
tokens of continued pretraining (T-lite), nor a new vocabulary with
continued pretraining on a curated corpus (ruadapt-Qwen), nor instruction
tuning alone (Vikhr-Nemo) changes either measure.

**OKSM**, the country classifier, is positive by feature completion for
eight models, and it shows the line between knowledge and memorization. The
models produce common country names correctly (48% of full names for
Mistral-Nemo), but of the 25 names that carry the portal's own
parenthetical spelling, selected by a pattern on the true name, one model
produces one and the others none. We classify this as knowledge of the
world, not of the table. The course and competition datasets are negative
or inconclusive everywhere, including the cardiovascular dataset that we
predicted would be positive for every model; that prediction is refuted.

**A prediction for GigaChat.** GigaChat is the only other Russian model
pretrained from scratch whose weights are open. After the YandexGPT results
and before GigaChat's first valid measurement (an earlier session had
produced noise and was voided), Amendment 10 fixed two readings and their
thresholds: holding the classifiers as text is a property of pretraining on
a large volume of Russian text (a), or of YandexGPT alone (b). Reading (a)
required at least 14 of 250 names from codes and at least 4 of 121 far
rubrics, each significant. The amendment labels the prediction exploratory,
and its thresholds sit just above the best score of any other model (12 and
3), so it tests whether GigaChat separates from the other lineages, not how
large the effect is. Both members meet both criteria. GigaChat names 29 and
26 of 250 rubrics from their codes (p = 1 × 10^−8^ and 5 × 10^−7^ against
the lookup baseline; against the best other model, Mistral-Nemo's 12, Fisher
p = 0.008 and 0.027), close to YandexGPT's 32 and 28. It names 9 and 6 of the
121 far rubrics, against the pooled 7 of 726 of the six other models
(p = 3 × 10^−6^ and 0.001; a two-sample Fisher test gives 9 × 10^−5^ and
0.006). Reading (a) holds.

The far bin separates GigaChat less sharply than YandexGPT. Pairwise, the
base model names 8 or 9 far rubrics that Qwen2.5, Llama-3.1 and ruadapt-Qwen
each miss, and none of them names one that it misses (p ≤ 0.008); against
T-lite's 1 the paired p lies between 0.008 and 0.02, and against
Mistral-Nemo's 2 and Vikhr-Nemo's 3 between 0.016 and 0.15. For these three
pairs the overlap of the hits was not computed, and the ranges cover every
overlap that the totals allow. The instruct model's 6 cannot
separate pairwise from any model with 1–3 far rubrics, whatever the overlap.
GigaChat also holds less of the classification than YandexGPT: 9 against 18
far rubrics for the base models (p = 0.035) and 6 against 18 for the
instruct models (p = 0.004). Its Iris anchor is close to YandexGPT's (46 and
34 of 103, against 52 and 37), and in both from-scratch families the base
model is ahead of the instruct model.

## 6 Lessons for memorization audits

### 6.1 How a model is asked changes who remembers more

We asked the Mistral-Nemo pair for the same 142 Iris rows twice, once
through the library's chat mode and once by raw continuation (Table 7).

| | chat | completion |
|---|---|---|
| Mistral-Nemo (parent) | 13/142 | **51/142** |
| Vikhr-Nemo (adaptation) | 19/142 | 32/142 |

*Table 7. Iris rows reproduced in each prompting mode, before the rules of
§3.3 (the comparison was run before they existed).*

Under chat prompting the adaptation is slightly ahead, by a margin that
does not separate the two (p = 0.29). Under completion the parent is ahead
by 13 points (p = 0.003). The interaction is significant: −0.18, 95% CI
[−0.28, −0.07], p = 0.0014. Chat mode thus hid a difference that completion
reveals. It differs from completion in several ways at once: a system
prompt, five examples from other datasets, a context about six times as
long, and each model's own chat template, and Mistral-Nemo's template moves
the system prompt to the last user turn while Vikhr-Nemo's keeps it first
(Amendment 3). Any of these may weigh differently on a parent and on its
instruction-tuned adaptation, which is consistent with the finding that
aligned chat interfaces suppress extraction [@nasr2023scalable]. The
evidence is one pair on one file, but the lesson does not need more: an
audit that compares models through their chat interfaces measures their
interfaces along with their memory. Completion mode is also deterministic
in practice: repeated in a fresh session on different hardware, all ten
cells came out identical.

### 6.2 Row completion assumes random row order

The assumption fails on most real registries. Sorted exports, numbered
series and hierarchical classifiers let a model predict the next row from
the prompt, and a positive then reflects the file's structure rather than
the model's memory. Rules R1–R4 repair the test at the level of the row: on
the federal-domain register they turn 19–37 apparent hits per model into
chance. They do not repair it on classifiers, whose neighbouring names are
near-copies inside rows that differ elsewhere; there, a check at the level
of the content field or a test that shows no neighbours at all is needed
(§5.3). Order is also a signal in its own right: Oren et al. detect
benchmark contamination from the likelihood of a dataset's canonical order
[@oren2024proving]. We recommend reporting the near-duplicate share of
every non-canonical file beside its result.

### 6.3 A format that changes the task is not a memorization control

A contrast between seen and unseen data built on the statistical format
inherits an 8.7-point penalty that has nothing to do with contamination
(§4). The perturbed and task formats isolate the memorization effect and
should carry the contrast, or the contrast should be reported as a
difference between seen and unseen data within each format.

## 7 What was confirmatory, and what changed

The preregistration was written on 17 July 2026, before any model was
queried; thirteen dated amendments followed (Appendix C). Table 8 gives the
status of every claim in this paper.

| claim | origin | status | decision rule | outcome |
|---|---|---|---|---|
| H1: Russian-centric models hold the canon | preregistration | confirmatory | ≥ 1 model positive on ≥ 2 canon files | confirmed by its letter; substantively Iris and the Diabetes header only |
| H1b: adaptation changes inherited memory | preregistration; graded outcome, Amendment 3 | confirmatory, direction open | paired test per file, Wilcoxon across files | not computable as designed (one informative file); no paired change survives Holm |
| H2: Russian-centric models hold single-source Russian data | preregistration | confirmatory | refuted if all cells negative, Iris positive, fresh control negative | not confirmed: 36 negative, 2 inconclusive |
| H2e: they hold Russian tables the web repeats | Amendment 9, after H2's first results, before any H2e run | confirmatory | ≥ 1 Russian-centric model positive on a classifier or reference table | confirmed by its letter; strong form (no multilingual model positive) not met |
| H2e: rate rises with exposure | Amendment 9 | prediction | — | not supported |
| content measures of §5.3 | far-bin edges fixed on the first pair; both measures singled out after YandexGPT | exploratory | — | separate the from-scratch models from all others |
| GigaChat holds the classifiers as text | Amendment 10, before GigaChat's first valid run | exploratory, thresholds fixed in advance | ≥ 14 of 250 names, ≥ 4 of 121 far rubrics, each significant | met by both members |
| instruction tuning attenuates memory | Amendment 8 | exploratory | — | in both from-scratch families |
| H3: memorization inflates few-shot accuracy | preregistration | confirmatory | — | withdrawn: at most 8% power (Amendment 11) |
| H4: verdicts depend on prompt language | preregistration | confirmatory | — | withdrawn (Amendment 13) |

*Table 8. Status of every hypothesis and claim.*

The study set out to answer two questions: what Russian-language models
memorized, and whether that memory distorts their few-shot evaluation. The
second half produced no test. H3 requires three seen datasets per model;
only Qwen2.5-7B has three, two of them seen only by their first rows, and
the power analysis that the preregistration required, run on Bordt et al.'s
own effect sizes, gives at most 8% power in that case. H4, the effect of
prompt language, has no form under the completion probe; under chat
prompting its planned test bed, the Mistral-Nemo pair, is non-zero on one
cell per model, which leaves its cell-level tests nothing to compare.

Other preregistered elements were not run or were changed:

- **Not run.** The multiple-choice probes of Silvestri et al. on transformed
  copies of the Russian files, which the preregistration planned as a check
  of knowledge against memorization; the feature and first-token tests on
  the five single-source Russian files, deferred by Amendment 6 to cells
  where row completion found something, which never happened; H4b; and the
  second, construction-matched fresh control, which could only have
  invalidated positive H2 cells, of which there are none (Amendment 11).
- **Reduced.** One serialization of each file and one seed instead of four
  and three: verbatim memorization is defined on the published bytes, and
  greedy decoding at pinned revisions proved deterministic (§6.1).
- **Added without an amendment.** The lookup baseline of names from codes
  was fixed before the first OKVED 2 feature run, but in a report rather
  than an amendment. The measure of whether an answer has the table's shape
  was changed from a count of delimiters to a CSV parse after quoted fields
  were found to break the count; this moved one cell from inconclusive to
  negative (retail chains, YandexGPT instruct).
- **Written after data.** Amendment 7 (rules R1–R4) followed one scored
  session on the Russian files, and Amendment 6 fixed the first-token
  baseline after six cells had been scored with the library's; both say so.

**Timestamps.** For Amendments 10–13 the public commit history shows each
committed before the data it governs. The preregistration and Amendments
1–9 entered the public history in one commit when the repository was
consolidated in December 2026, so their dates rest on the dates written in
them and on the order of the dated reports.

## 8 Limitations

**Two from-scratch families, and what they stand for.** The models that hold
the classifiers as text are the only ones pretrained from scratch, and also
the ones that saw by far the most Russian web text (Table 1). With two such
families we cannot tell training from scratch from the volume of Russian
text, from crawl sources that may reprint classifiers more often, or from a
tokenizer suited to Russian [@rust2021tokenizer]; the ordering of the far
bin (YandexGPT 18, GigaChat 6–9, all others 0–3) follows the Russian volume
as well as the lineage. A counts-based view [@kandpal2023longtail] predicts
the same pattern. Deciding between these readings needs models the study
does not contain: a from-scratch model with little Russian, or an
adaptation with a trillion Russian tokens of continued pretraining.

**Base and instruct checkpoints.** The multilingual models and the
adaptations were run as instruct checkpoints, while the from-scratch side
includes base checkpoints, and instruction tuning lowers recall in both
from-scratch families (Table 4). The instruct members still lead
(YandexGPT 18 far rubrics against at most 3; GigaChat 26 names from codes
against at most 12), but GigaChat instruct's far-bin lead is not
significant against any single model with 1–3 far rubrics. The base
checkpoints of the multilingual parents were not run.

**Exact official wording.** Both content measures count exact matches of
long official names. A model that knows a rubric but names it in other
words scores zero, so the measures bound what is held as text, not what is
known about the classification. They also inherit the limits of an
edit-distance bin, in which a far name can contain a near one (§5.3).

**Scale, precision and decoding.** The models are small and open: 7–12B
parameters, and GigaChat with 20B in total and 3B active. Larger and
API-only Russian systems may differ. Every model ran in four-bit precision
with greedy decoding; quantization can change individual outputs in either
direction, and we ran no cell at full precision. Greedy exact match is one
point on the extraction curve, and likelihood-based tests
[@oren2024proving; @shi2024detecting] could detect what generation misses.
Bordt et al. note that a model may have memorized a dataset that prompting
cannot extract. Our zeros bound what these models reproduce under this
probe, not what they store.

**Exposure is argued, not measured.** No training corpus of these models is
available. Our exposure proxies are GitHub code search and Wikipedia page
views, which miss the web pages that reprint classifiers, and the exposure
covariate did not predict hit rates in the form we could measure. The H2
null therefore cannot separate "never seen" from "seen too rarely to be
reproduced" [@bordt2025forget].

**One prompting language and one fresh control.** Every prompt is raw file
text; for the canon the text is English, and a Russian instruction wrapper
was not tested. One post-cutoff file cannot separate "never seen" from
"rows of this shape are hard to reproduce"; our negatives rest instead on
the positive controls that ran in the same sessions and on the stated
detection limits.

**Smaller points.** Our copy of Titanic comes from a public mirror whose
byte identity with the Kaggle original we could not verify; our 0 of 250
contrasts with the 194 of 250 that Bordt et al. report for GPT-3.5. A
recent release of `transformers` warns that the pre-tokenizer pattern
shipped with Mistral-Nemo and Vikhr-Nemo is incorrect. Both members of the
pair share it, so it cannot create a difference between them, but it may
lower the extraction of both.

## 9 Conclusion

What do Russian language models remember of tabular data? Of the Western
canon they remember Iris, as the models they descend from do. Russian open
data that one source publishes they do not reproduce at all. Russian
classifiers that the web repeats are held, as ordered text, only by the two
families pretrained from scratch on a large volume of Russian text, and by
none of the Russian adaptations of multilingual models. We found this in
YandexGPT and predicted it, with thresholds, for GigaChat before its first
valid measurement; the prediction held. In our sample, holding a country's
own tables goes with having learned the language from that country's web,
not with being taught it afterwards; whether the cause is training from
scratch or the volume of text that comes with it, two families cannot say.
Reaching these answers required repairing the standard tests in three
places, and each repair applies to any memorization audit: query models by
continuation rather than chat, treat ordered data as ordered, and do not
mistake a format that changes the task for one that only hides the data.

## Ethics and data statement

All models are public. The datasets are public tables of non-personal data:
classifiers, registries of organizations and places, and course datasets.
The vacancy records of the fresh control name employers, not applicants.
The repository releases code, hashes, sources and derived results for every
file. Prompts and responses contain rows of the tables, so the call logs
are released in full only for files whose licence permits redistribution;
for the others they are released with rows replaced by their hashes, and
the files are fetched from their sources (Appendix C.2).

## Reproducibility statement

The repository contains the preregistration and its dated amendments; the
code from model calls to scoring; model revisions pinned by commit and every
dataset pinned by SHA-256 with its source and collection date; and the call
logs described above. Every count in this paper is recomputed from the raw
call logs by `src/rescore_calls.py`, which rebuilds the ground truth from
the prompts and the frozen files without reading the run's own output. All
tables, figures and appendices are regenerated by `bash paper/build.sh`.
The GPU runs use a single Kaggle notebook driven by
`notebooks/session.json`. Runs that measured nothing, such as a model
emitting an end-of-text token at every step or a model with uninitialized
rotary buffers, are kept in `results/void/` with their diagnosis.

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

*Table A1. Header: the verdict of the header test. Rows, library: exact
matches as `tabmemcheck` counts them, of 142 queries on Iris and up to 250
elsewhere. Rows, after rules: matches on the queries that R1–R4 keep at
τ = 0.10, with the p-value against the R2 null. Feature: exact matches of
the feature that Bordt et al. designate; Iris has none. First token: matches
on the first token of the next row, with the p-value against the better of
the two predictors that see only the prompt, the most common token and the
previous row's token (Amendment 6). The first-token test runs only on the three
files that pass its independence pre-check. Feature and first token were
run for the three multilingual models, the three adaptations and OLMo; the
YandexGPT and GigaChat plans hold row completion and, on Iris, the header
test. No feature cell exceeds one match. For the Nemo pair, the zero cells
of Wine, Diabetes, Titanic and Adult give the library's own query count,
since a zero needs no rescoring.*

### A.2 Single-source Russian files (H2)

<!-- include: paper/tables/appendix_a2_h2.md -->

*Table A2. Rows reproduced after R1–R4, per model. Kept: queries that R1–R4
keep, the same for every model because R1 reads only the prompt and the
truth. Null: the R2 null rate. Needed: the fewest reproduced rows that would
reject the null at p < 0.05. 80% power: the true reproduction rate at which
a cell reaches that count with probability 0.8; with Holm, the same at the
strictest step of the correction over the family's 38 cells. OOM: the
model ran out of T4 memory on rows of up to 1,300 characters. The fresh
control lies outside the family. All 36 header tests fail.*

### A.3 Russian high-exposure tables (H2e)

<!-- include: paper/tables/appendix_a3_h2e.md -->

*Table A3. Every cell of the joint H2e family: matches after R1–R4 for row
completion, exact matches of the designated feature for feature
completion. Bold: positive, that is, significant after the Holm correction
over the family's 136 cells and, for row completion, with at least one
witness value reproduced (R3). GigaChat ran the core scope of its
amendment (Amendment 10).*

<!-- include: paper/tables/appendix_a3_h2e_positive.md -->

*Table A4. The positive cells of Table A3. Witness: witness values
reproduced, of those that the true rows of all record queries contain and
their prompts do not show, counted before R1; for the two classifiers the
witness column is the name. Well-formed: the share of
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

## Appendix C. Amendments and data licences

### C.1 Amendments to the preregistration

| no. | date | what changed | why | written |
|---|---|---|---|---|
| 1 | 2026-08-11 | Russian file list frozen with hashes | as promised in the preregistration | before any model saw the files |
| 2 | 2026-08-11 | canon re-frozen with Unix line endings | Windows conversion; no measurement affected | before block B |
| 3 | 2026-08-11 | graded secondary outcome for H1b; number normalization; chat-template asymmetry logged | floor of zeros at 7B | before block B |
| 4 | 2026-08-14 | completion probe primary; parameters of Bordt et al.'s code | the 2 × 2 comparison of §6.1; the authors' own code | after the 2 × 2 pilot, before the confirmatory runs |
| 5 | 2026-08-15 | detection limit beside every zero; a second fresh control | power; interpretability | before block C |
| 6 | 2026-09-07 | first-token baseline from the data; H4a only under chat; H3 precondition | the library's baseline moved with the model | after six first-token cells had been scored |
| 7 | 2026-09-09 | near-duplicate rules R1–R4, witness columns | registry structure (§3.3) | after one session on the Russian files had been scored |
| 8 | 2026-09-09 | YandexGPT and GigaChat added; OLMo as method check | open weights released | before these models ran |
| 9 | 2026-09-18 | nine high-exposure Russian tables (H2e) with predictions | single-source files negative | before any H2e run |
| 10 | 2026-12-18 | GigaChat scope; prediction with thresholds | a three-times-slower model | before GigaChat's first valid run |
| 11 | 2026-12-18 | H3 not testable at the preregistered power; second fresh control withdrawn | power analysis; no positive H2 cell | after blocks B and C |
| 12 | 2026-12-19 | a session may queue more runs than it can finish | scheduling only; no measurement affected | — |
| 13 | 2026-12-19 | H4 withdrawn | no form under the completion probe | after blocks B and C |

*Table C1. Amendments, in the repository under `amendments/`.*

### C.2 Data sources and licences

| dataset | source | licence or status | call logs released |
|---|---|---|---|
| Iris, Wine, Adult | UCI ML Repository | CC BY 4.0 | full |
| Diabetes | OpenML 37 | public | full |
| Titanic | Kaggle; shipped with `tabmemcheck` | competition data, redistributed by the library | full |
| City reference | HFLabs (GitHub) | CC BY-SA 4.0 | full |
| Federal domains | Infoculture (GitHub) | CC BY-SA 3.0 | full |
| Moscow land plots, retail sites (2013) | data.mos.ru, via the Infoculture mirror | CC BY 4.0 (portal) | full |
| Moscow metro, streets (2022) | data.mos.ru | CC BY 4.0 (portal) | full |
| ICD-10 (Russian ed.) | St Petersburg open-data portal | official document (Civil Code of the RF, art. 1259(6)); WHO classifications under CC BY-ND 3.0 IGO | full |
| OKVED 2, OKSM, OKPDTR | St Petersburg open-data portal | official documents (art. 1259(6)) | full |
| Vacancies 2026 | Rabota Rossii open data | federal open data | full |
| Cardio, Telecom churn | mlcourse.ai (GitHub) and Kaggle | CC BY-NC-SA 4.0 | full, same licence |
| Retail chains | Kaggle | no licence stated | rows replaced by hashes |
| Alice sessions | Kaggle InClass competition | competition rules | rows replaced by hashes |

*Table C2. Sources and licences, checked on 21 December 2026.*

## Appendix D. Training data and exposure

### D.1 What the developers report about training data

| model | source of Table 1's last column |
|---|---|
| Mistral-Nemo | model card of Mistral-Nemo-Base-2407 (Hugging Face) |
| Qwen2.5 | model card of Qwen2.5-7B-Instruct; Qwen2.5 technical report [@qwen2024qwen25] |
| Llama-3.1 | The Llama 3 Herd of Models [@grattafiori2024llama3] |
| OLMo | model card of OLMo-7B; Dolma [@soldaini2024dolma] |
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
