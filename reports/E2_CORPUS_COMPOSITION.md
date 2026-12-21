# E2 — what each model's developers say about its training data

Compiled 2026-12-21 from model cards on Hugging Face and the developers' own
reports (arXiv, Habr). Each line quotes the source; nothing is inferred
beyond what the quote says. "Not disclosed" means the card and the report
were read and give no figure. The author spot-checks 2–3 rows against the
links before the table goes into the paper.

## Summary table

| model | lineage | pretraining tokens | Russian in pretraining | data up to | sources |
|---|---|---|---|---|---|
| Mistral-Nemo 12B | Mistral AI and NVIDIA, trained from scratch | not disclosed | "large proportion of multilingual and code data"; share not disclosed | not disclosed | [1] |
| Qwen2.5 7B | Alibaba, trained from scratch | 18T | Russian among "over 29 languages"; share not disclosed | not disclosed | [2], [3] |
| Llama-3.1 8B | Meta, trained from scratch | about 15T | 8% of tokens are multilingual (all non-English languages together) | end of 2023 | [4] |
| OLMo 7B | AI2, trained from scratch on Dolma | 2.5T | none: the model's language is English | Feb./Mar. 2023 | [5] |
| Vikhr-Nemo 12B | Mistral-Nemo-Instruct-2407, then SFT (150k synthetic instructions) and SMPO | none added | instruction data, Russian and English | as the base | [6] |
| T-lite 7B | Qwen2.5-7B, continued pretraining | +100B, then +40B | stage 1: "diverse Russian data from Common Crawl, books, code, and proprietary datasets", mixed with replayed English | not disclosed | [7] |
| ruadapt-Qwen 7B | Qwen2.5-7B, new tokenizer, continued pretraining, LEP | not stated in the card | Russian corpus: Wikipedia, Habr, Pikabu, fiction, news, educational texts (the method paper) | not disclosed | [8], [9] |
| YandexGPT-5 Lite 8B | Yandex, random initialization | 15T, then 320B ("Powerup") | "mainly Russian and English"; in one main web component English rose from 14% to 30% | not disclosed | [10], [11] |
| GigaChat 20B-A3B | Sber, trained from scratch, MoE | about 9.5T seen | web part (4.4T unique tokens): English 63.76%, Russian 26.49% | Common Crawl dumps 2017–2023 | [12], [13] |

## What this changes in the paper

1. **"Trained from scratch on Russian" is too strong for GigaChat.** Its
   own report says the web part of the corpus is 64% English and 26%
   Russian. YandexGPT says "mainly Russian and English", with English at
   most 30% in one main component. The accurate wording is "trained from
   scratch, with a large Russian share" (YandexGPT: Russian majority;
   GigaChat: about a quarter of the web data).
2. **The two from-scratch models still see far more Russian web text than
   any adaptation.** GigaChat: about 26% of 5.6T seen web tokens, i.e. on
   the order of 1.5T Russian web tokens. Llama-3.1: 8% of 15T for all
   non-English languages together. T-lite adds 100B mostly Russian tokens;
   Vikhr-Nemo adds no pretraining at all.
3. **An ordering consistent with the result, not a test of it.** The far
   bin of ICD-10 is 18 (YandexGPT), 9 and 6 (GigaChat), 0–3 (the rest).
   The Russian share follows the same order: YandexGPT > GigaChat >
   multilingual models. With two from-scratch families this is an
   observation, not a dose-response estimate. It also suggests the
   operative variable is the volume of Russian web text, of which "from
   scratch" is a proxy.

## Quotes and links

[1] Mistral-Nemo-Base-2407, model card,
https://huggingface.co/mistralai/Mistral-Nemo-Base-2407 — "a pretrained
generative text model of 12B parameters trained jointly by Mistral AI and
NVIDIA"; "Trained on a large proportion of **multilingual and code data**".

[2] Qwen2.5-7B-Instruct, model card,
https://huggingface.co/Qwen/Qwen2.5-7B-Instruct — "Multilingual support
for over 29 languages, including Chinese, English, French, Spanish,
Portuguese, German, Italian, Russian, Japanese, Korean, …".

[3] Qwen2.5 Technical Report, arXiv:2412.15115 — "we have scaled the
high-quality pre-training datasets from the previous 7 trillion tokens to
18 trillion tokens."

[4] The Llama 3 Herd of Models, arXiv:2407.21783 — "We pre-train Llama 3
on a corpus of about 15T multilingual tokens"; "data sources containing
knowledge until the end of 2023"; "Our final data mix contains roughly 50%
of tokens corresponding to general knowledge, 25% of mathematical and
reasoning tokens, 17% code tokens, and 8% multilingual tokens." (The
Llama-3.1 card is gated and was not read.)

[5] OLMo-7B-hf, model card, https://huggingface.co/allenai/OLMo-7B-hf —
Training Tokens "2.5 Trillion"; "The OLMo models are trained on the Dolma
dataset"; "Language(s) (NLP): English"; "Date cutoff: Feb./March 2023
based on Dolma dataset version."

[6] Vikhr-Nemo-12B-Instruct-R-21-09-24, model card,
https://huggingface.co/Vikhrmodels/Vikhr-Nemo-12B-Instruct-R-21-09-24 —
"улучшенную версию mistralai/Mistral-Nemo-Instruct-2407 … Для ее обучения
мы использовали несколько этапов включающих в себя SFT и SMPO"; "Для SFT
этапа обучения модели мы подготовили большой (150к инструкций)
инструктивный синтетический датасет". No continued pretraining is listed.

[7] T-lite-it-1.0, model card, https://huggingface.co/t-tech/T-lite-it-1.0
— "Pre-training Stage 1: 100B tokens, consisting of diverse Russian data
from Common Crawl, books, code, and proprietary datasets, mixed with
re-played English data (English added as it is the primary language of
the base model). Pre-training Stage 2: 40B tokens, a mix of instruction
and pre-training data."

[8] ruadapt_qwen2.5_7B_ext_u48_instruct, model card,
https://huggingface.co/RefalMachine/ruadapt_qwen2.5_7B_ext_u48_instruct —
"В модели был заменен токенизатор, затем произведено дообучение
(Continued pretraining) на русскоязычном корпусе, после чего была
применена техника LEP".

[9] Tikhomirov and Chernyshev, Facilitating large language model Russian
adaptation with Learned Embedding Propagation, arXiv:2412.21140 —
"Training dataset for tokenization and continued pre-training consists of
documents from the following domains: Russian Wikipedia, English
Wikipedia, Habrahabr, Pikabu, Fiction, News, Educational literature." (The
paper adapts Mistral-7B and LLaMa-3-8B; the card applies the method to
Qwen2.5.)

[10] YandexGPT-5-Lite-8B-pretrain, model card,
https://huggingface.co/yandex/YandexGPT-5-Lite-8B-pretrain — "модель
обучалась преимущественно на русскоязычных и англоязычных текстах общим
объёмом 15T токенов … Состав датасета: 60% — веб-страницы, 15% — код,
10% — математика"; "На втором этапе … 320B токенов".

[11] Yandex, Habr, https://habr.com/ru/companies/yandex/articles/885218/ —
"модель инициализировалась случайными весами, т. е. без использования
весов каких-либо других моделей"; "Так мы увеличили долю отбираемых
английских веб-данных. Например, в одном из основных компонентов нашего
датасета доля английского увеличилась с 14 до 30%."

[12] GigaChat-20B-A3B-base, model card,
https://huggingface.co/ai-sage/GigaChat-20B-A3B-base — "обучена специально
под русский язык **с нуля**".

[13] GigaChat Family, arXiv:2506.09440 — "we leverage Common Crawl web
dumps from 2017-2023 … resulting in 4.4T tokens of curated data. The
dataset is predominantly English (63.76%) and Russian (26.49%), with
Portuguese (7.80%) and Arabic (1.90%)"; Table 3: web 4.4T unique / 5.6T
seen, high-quality sources 630B / 1.3T, code 230B / 1.3T, synthetic 9B /
81B; "accumulated 9.5 trillion tokens across 8k pre-training steps". The
report covers the GigaChat family; the open 20B-A3B is one of its models.
