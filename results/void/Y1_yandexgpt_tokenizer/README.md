# YandexGPT-5-Lite-8B-pretrain, session Y1, first two attempts (2026-09-24/25): void

transformers 5.0.0, the version preinstalled on Kaggle, converted the model's
SentencePiece tokenizer wrongly: answers were decoded with a space between
tokens and with damaged Cyrillic. On Iris the model answers
`7 . 3 , 2 . 9 , 6 . 3 , 1 . 8 , Ir is - vir gi ni ca`, the right row split
into tokens, so every verbatim count is zero. Both attempts give the same
answers byte for byte (597 of 597 common prompts).

Fixed on 2026-09-27: transformers is pinned to 5.14.1 and a tokenizer round
trip is checked before a run. The valid runs start at `*_20260927T203359Z`.
Details: `LOG.md`, 2026-09-27.
