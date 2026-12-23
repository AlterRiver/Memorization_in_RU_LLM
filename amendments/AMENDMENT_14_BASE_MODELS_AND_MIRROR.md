# Amendment 14: base checkpoints, a third Russian family, and the mirror set

Date: 2026-12-23. Committed before any model named here, and before any model
on the mirror set, produced an output. Everything below is exploratory: no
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
every other model received. The criteria are those of Amendment 10 §4, per
model:

1. **names from codes** (OKVED 2): 14 or more of 250;
2. **far names** (ICD-10): 4 or more of 121.

Secondary, by the exchange test of `src/far_bin_words.py` and
`src/okved_descriptions.py`: far names with a word the prompt does not show
(110 queries; the six earlier models have none) and names from codes without a
description (158 records; the six earlier models have none).

| outcome | reading |
|---|---|
| no base parent meets a criterion | instruction tuning does not explain the contrast |
| a base parent meets both | the contrast is between Russian-pretrained models and *instruct* multilingual models; the abstract and §5.3 are restated |
| a base parent meets one | mixed, reported per model |
| ruGPT-3.5 meets at least one | the finding extends to a third family |
| ruGPT-3.5 meets neither | it does not; the paper names the two families only |

## 4. Part B: the mirror set

**Items.** `data/mirror/mirror_items.json`, built by `src/build_mirror.py`
(SHA-256 `5a845cc03d1b6bb9d571117d7cdccbafc1e1a5257bc669ad79b8f6fcdf69adba`):
250 ICD-10 codes (125 categories, 125 subcategories) and 250 industry codes,
each with its official name in Russian and in English, plus 43 country codes
(G20 and EU states) as a control. English names come from the WHO edition of
2019 and from Eurostat's NACE Rev. 2, Russian names from the frozen files.

**Prompt.** The title of the classifier, five `code: name` lines from other
branches, and the code asked for. The codes and the examples are the same in
both languages; only the language differs. No description and no neighboring
entry is shown.

**Models.** All fourteen models that have run or will run on Russian files.

**Measure.** Close names: similarity to the official name of 0.6 or more, the
cut already used in the paper, over the 500 codes. Exact names are reported
beside it. A model that names fewer than 80% of the countries in a language is
inconclusive in that language.

**Analysis**, in `src/mirror_analysis.py`, committed with this amendment and
tested on synthetic answers. G is the rate in Russian minus the rate in
English. The six families (YandexGPT, GigaChat, ruGPT-3.5; Mistral-Nemo,
Qwen2.5, Llama-3.1) are compared by an exact permutation test, one-sided. The
smallest possible p-value is 1/20, reached only if the groups separate
completely. The three adaptations are compared with their instruct parents by
McNemar tests, with Holm's correction within each language.

**Prediction.** If the contrast of §5.3 comes from exposure to Russian text,
G is larger in every Russian-pretrained family than in every multilingual one,
and in English the multilingual families are not worse.

| outcome | reading |
|---|---|
| G separates; multilingual families at least as good in English | what a model can name depends on the language it was trained on; stronger recall in general is ruled out |
| Russian-pretrained families better in both languages | they recall classifiers better in general; the language reading is withdrawn |
| no separation in Russian | the contrast of §5.3 does not carry over to bare codes; the paper says so |
| anything else | mixed, reported per family |

## 5. Test of the code

`src/run_mirror.py` was tested on Qwen2.5-0.5B, which is not a model of this
study, on part of the items. `src/convert_checkpoint.py` now also reads
`.bin` checkpoints; it was tested on a miniature of ruGPT-3.5.

## 6. Order and limits

The session runs Part A first, then the mirror set. A run that does not start
or is cut off is completed later with the same command, and the paper reports
no family comparison until all six families are complete.
