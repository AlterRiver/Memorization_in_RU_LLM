# Memorization of Tabular Data in Russian-Language LLMs

Do Russian-centric and Russian-adapted LLMs (T-lite/T-pro, Vikhr, ruadapt) memorize
(a) the Western canon of tabular datasets (Adult, Titanic, California Housing, Iris, Wine, Diabetes) and
(b) open Russian-language tabular datasets — and how does this contamination distort the evaluation of their few-shot abilities in Russian?

Builds on the memorization tests of Bordt et al. (COLM 2024, [arXiv:2404.06209](https://arxiv.org/abs/2404.06209)) and the [`tabmemcheck`](https://github.com/interpretml/LLM-Tabular-Memorization-Checker) tool, adapted to HuggingFace models and Russian-language prompts.

## Hypotheses

Preregistered before any experiments — see [PREREGISTRATION.md](PREREGISTRATION.md).

- **H1.** Russian-centric models memorized the Western tabular canon (their pretraining includes the English web).
- **H2.** Russian-centric models additionally memorized open Russian tabular datasets unknown to multilingual controls.
- **H3.** Memorization inflates few-shot performance: the gap between seen and post-cutoff datasets is significant.
- **H4.** Memorization test outcomes depend on the prompt language (Russian vs English) for the same model.

## Repository layout

```
NOVELTY_CHECK.md    novelty protocol results (search queries, findings, verdict)
PREREGISTRATION.md  frozen hypotheses, metrics, and decision criteria
amendments/         dated amendments to the preregistration, never rewritten in place
reports/            results documents, one per experiment block
LOG.md              lab journal
TODO.md             roadmap, one block per session
paper.md            the paper (English draft; build with paper/build.sh)
paper/              its numbers, tables, figures, references and the built PDF
src/                adapted tests and experiment code
data/               dataset registry with provenance and hashes; files are refetched by script
notebooks/          the Kaggle notebook (a bootstrap) and session.json, the session it runs
results/            raw call logs and per-run outputs backing every reported number;
                    results/void/ keeps runs that measured nothing, with the reason
```

A GPU session is defined in `notebooks/session.json` and carried out by
`src/session_driver.py`, both read from the checkout at `main`: the notebook on
Kaggle only installs, clones the repository outside `/kaggle/working`, and calls
the driver. Everything a session produces is copied into
`/kaggle/working/<session_id>`, the one folder to download.

Every new amendment goes to `amendments/`, every new results document to `reports/`;
the root holds only the documents that frame the study.

## Reproducing

Without a GPU, from the committed results (Python 3.13):

```
pip install -r requirements-analysis.txt
bash paper/build.sh            # every number, table and figure of the paper; then pandoc and Chromium
bash src/check_families.sh     # both Holm families, compared with the committed ones
```

`paper/build.sh` reads derived files (`results/README.md` says which script
made each one and from which call logs). To go back to the raw answers:

```
python src/fetch_data.py --all    # fetches the dataset files that can be fetched, checks their hashes
python src/rescore_calls.py results/calls_<run>.jsonl --results results/gateA_<run>.json   # library counts
python src/prefix_baseline.py results/calls_<run>.jsonl --out <file>                        # rules R1-R4
```

Four files cannot be fetched again (the fresh vacancies, the Moscow metro and
street releases of 2022, the Alice sessions); the registry holds their hashes.
Decoding is greedy at revisions pinned in `models.lock`, so a repeated run gives
identical counts (`reports/RESULTS_PROMPTING_PROBE.md` §6). Seeds only choose
which rows are sampled, and the seed (42) is fixed. The GPU runs use
`requirements.txt`.
