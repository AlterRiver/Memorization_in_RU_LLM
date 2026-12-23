# Amendment 14: base checkpoints, a third Russian family, and the mirror set

Date: 2026-12-23, revised the same day after an internal review (§7).
Committed before any model named here, and before any model on the mirror set,
produced an output. Everything below is exploratory: no
verdict of H1, H1b, H2, or H2e changes, and no model joins their Holm families.

## 1. Why

§5.3 of the paper finds that the four Russian-pretrained checkpoints
(YandexGPT-5 Lite and GigaChat-20B-A3B, base and instruct) name entries of
ICD-10 and OKVED 2 that the six other models do not. Internal review left
three open alternatives:

1. **Instruction tuning.** The six others were run as instruct checkpoints
   only. Base checkpoints may recall more.
2. **Two families are not a group.** With two families against three, no test
   at the level of families can reach p = 0.05.
3. **Recall in general, or recall of Russian text?** The Russian-pretrained
   models may recall classifiers better in any language, or compose official
   Russian better. No measurement so far separates these.

## 2. Models

Added on the same terms as every other model (nf4, one T4, greedy decoding,
raw text), pinned in `models.lock`:

| model | revision | group |
|---|---|---|
| mistralai/Mistral-Nemo-Base-2407 | a4477a2f | multilingual |
| Qwen/Qwen2.5-7B | d1497293 | multilingual |
| meta-llama/Llama-3.1-8B | d04e592b | multilingual |
| ai-forever/ruGPT-3.5-13B | 64b11537 | Russian-pretrained |

ruGPT-3.5 is a third family but not a third developer: Sber built both it and
GigaChat. It is also older (2023), trained on far less text (300 billion
tokens, three epochs, by its card), and deduplicated by document hash. A
negative result would therefore not refute the reading for the other two
families; a positive one would show that it does not depend on their recipe.

## 3. Part A: the measures of §5.3 on the four new models

Cells: `iris:row` (anchor), `mkb10_v2:row`, `okved2:feature`, with the prompts
every other model received.

**Leading measure: official wording without a hint.** On the 158 OKVED 2
records whose prompt shows no description, count the answers that are, word
for word, an official name of the classification, of whichever code, that the
prompt does not show. In the existing logs (counted on 2026-12-23, post hoc)
this is 98, 86, 86, and 67 for YandexGPT base and instruct and GigaChat base
and instruct, and 1 to 17 for the six others.

**Test.** Each new base checkpoint is compared with YandexGPT base and with
GigaChat base by an exact McNemar test on the 158 prompts, with Holm's
correction over the six pairs.

| outcome | reading |
|---|---|
| all three multilingual base models are below both Russian-pretrained base models | instruction tuning does not explain the contrast |
| one is not below at least one of them | the contrast holds between Russian-pretrained models and *instruct* multilingual models only; the abstract and §5.3 are restated |
| ruGPT-3.5 is above all three multilingual base models (McNemar, Holm over three) | the finding extends to a third family |
| ruGPT-3.5 is not | it does not; the paper names the two families only |

**Secondary, reported beside it:** names of the right code (158 records and
all 250); far names of ICD-10 with a word the prompt does not show; and the
criteria of Amendment 10 §4 (14 of 250, 4 of 121). The latter are lenient: a
gain like that of GigaChat from instruct to base would carry Mistral-Nemo past
both, so they decide nothing here.

## 4. Part B: the mirror set

**Items.** `data/mirror/mirror_items.json`, built by `src/build_mirror.py`
(SHA-256 `5a845cc03d1b6bb9d571117d7cdccbafc1e1a5257bc669ad79b8f6fcdf69adba`):
250 ICD-10 codes (125 categories, 125 subcategories) and 250 industry codes,
each with its official name in Russian and in English, plus 43 country codes
(G20 and EU states) as a control. English names come from the WHO edition of
2019 and from Eurostat's NACE Rev. 2, Russian names from the frozen files.

**Prompt.** The title of the classification, five `code: name` lines from
other branches, and the code asked for. The codes and the examples are the
same in both languages; only the language differs. No description and no
neighboring entry is shown. An answer ends at its first line break or at 240
characters, more than the longest official name (231). The limit is counted in
characters because one in tokens would cut Russian names shorter in the models
whose tokenizers split Russian words into more pieces.

**Models.** All fourteen models that have run or will run on Russian files.

**Measures.** Each answer is compared with the complete list of official
names in its language: 12,007 ICD-10 codes and 962 industry codes present in
both editions, built by `src/mirror_names.py` (SHA-256 of the lists
`03dae955044db38807a631aa3d1519506e6b43d53ea46f4b44f4990e9a2ae7c6`).

- *Wording* (leading): the answer is, word for word, an official name that
  the prompt does not show, of whichever code.
- *Binding* (second): of all official names, the one nearest to the answer is
  that of the code asked for.
- Reported, not tested: right branch, exact names, close names.

A model that names fewer than 80% of the countries in a language is
inconclusive in that language; full forms and other current names of a country
(Turkey, Czech Republic, США) count, by a list fixed in the script. Fourteen
industry codes repeat the names of a shorter code (11 and 11.0) and are left
out of the analysis, which leaves 486 codes.

**Analysis**, in `src/mirror_analysis.py`, committed with this amendment. G is
the rate in Russian minus the rate in English. The leading comparison sets
YandexGPT and GigaChat against Mistral-Nemo, Qwen2.5, and Llama-3.1. The
criterion is *separation*: every Russian-pretrained family above every
multilingual one. With five families the exact one-sided permutation p-value
cannot fall below 1/10, so separation is read together with the 95% interval
over codes and is not called significant at the level of families. The
comparison is repeated with ruGPT-3.5 as a sixth family (smallest p 1/20) if
it passes the control; if it does not separate, this is reported and the
leading comparison stands. A comparison is made only if every checkpoint in it
is complete and passes the control in the languages it uses; if only the
English side fails this, the Russian contrast is reported and the table below
is not applied. The three adaptations are compared with their
instruct parents by McNemar tests, with Holm's correction within each
language and measure.

**Prediction.** If the contrast of §5.3 comes from exposure to Russian text,
the Russian-pretrained families separate in Russian and in G, and not in
English.

"Better in English" means that the 95% interval over codes of the English
contrast lies above zero. Every outcome falls in exactly one row, for wording
and, separately, for binding:

| separated in Russian | separated in G | better in English | reading |
|---|---|---|---|
| no | – | – | the contrast of §5.3 does not carry over to bare codes; the paper says so |
| yes | yes | no | specific to Russian: what a model has memorized depends on the language of its training text |
| yes | yes | yes | both: better recall in general, and more so in Russian |
| yes | no | yes | better recall in general; the language reading is withdrawn |
| yes | no | no | undecided |

## 5. Test of the code

`src/run_mirror.py` was tested on Qwen2.5-0.5B, which is not a model of this
study, on part of the items. `src/mirror_analysis.py` recovers all five rows
of the table above on synthetic answers. `src/convert_checkpoint.py` now also reads
`.bin` checkpoints; it was tested on a miniature of ruGPT-3.5.

## 6. Order and limits

The session runs Part A first, then the mirror set, except that Qwen2.5 base
and Mistral-Nemo base answer the mirror set right after their Part A cells, so
that their weights can be deleted before the large models are downloaded. A run that does not start
or is cut off is completed later with the same command, and the paper reports
no family comparison until the five leading families are complete.

## 7. What the revision changed

The first version of this day used *close names* (similarity to the right name
of 0.6 or more) as the measure of part B and the criteria of Amendment 10 for
part A. Two reviewers of the paper showed independently that a close name is
mostly the official name of another code built on the same template, which we
confirmed on the existing logs: of the 87 close answers without a description,
53 are the verbatim name of another class. They also showed that two rows of the
first reading table could hold at once. A third reviewer, who audited the
code before launch, found that the limit on the length of an answer, 16 tokens
above the length of the true name, was tighter in Russian for the multilingual
tokenizers; that a missing checkpoint went unnoticed; and that the country
control counted "Turkey" and "США" as errors. All three are corrected above.
None of the four new models had
answered any prompt, and no model of the study a mirror prompt; the prompts and
items are unchanged.
