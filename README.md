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

Every number, table and figure of the paper is regenerated from `results/` by one
command:

```
bash paper/build.sh     # src/paper_tables.py, then pandoc (and Chromium for the PDF)
```

Each count is recomputed from the raw call logs by `src/rescore_calls.py`, which
rebuilds the ground truth from the prompts and the frozen files. Decoding is greedy
at revisions pinned in `models.lock`, so a repeated run gives identical counts
(`reports/RESULTS_PROMPTING_PROBE.md` §6); seeds matter only for which rows are
sampled, and the seed (42) is fixed. Dependencies are pinned in `requirements.txt`.
