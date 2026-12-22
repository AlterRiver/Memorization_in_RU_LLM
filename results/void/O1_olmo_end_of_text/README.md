# OLMo-7B-hf, session O1 (2026-10-05): void, not a measurement

Plans `probe` and `h1b_rest`, 19 cells. The tokenizer of OLMo-7B-hf appends
its end-of-text token to every text it encodes. A completion prompt that ends
in end-of-text tells a base model that the document is over, so the answers
are ` .  .  .  .` and no answer has the shape of a row.

Fixed on 2026-10-06: the loader detects such a tokenizer (`appends_eos` in the
load report) and sends completion prompts without the token. The valid runs
are `*_OLMo-7B-hf_*_20261023T132159Z` and `*_20261023T141400Z` in `results/`.
Details: `LOG.md`, 2026-10-06; `reports/RESULTS_CANON.md` §5.
