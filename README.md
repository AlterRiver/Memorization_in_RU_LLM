# Memorization of Tabular Data in Russian-Language LLMs

A preregistered audit of eleven open-weight models: which tables can they
reproduce verbatim? Three multilingual models, three Russian adaptations of
them (Vikhr-Nemo, T-lite, ruadapt), two families that Russian developers
pretrained with a large Russian share (YandexGPT-5 Lite, GigaChat-20B-A3B), and OLMo as a
method check, on 21 tables: the Western canon, single-source Russian open
data, Russian tables that the web reprints, and a post-cutoff control.

**Status:** the preregistered measurements are complete; one added session
(Amendment 14: base models and a two-language test) is running. The paper is a
draft (`paper.md`, PDF in `paper/build/paper_draft.pdf`).

Builds on the memorization tests of Bordt et al. (COLM 2024, [arXiv:2404.06209](https://arxiv.org/abs/2404.06209)) and the [`tabmemcheck`](https://github.com/interpretml/LLM-Tabular-Memorization-Checker) tool, adapted to HuggingFace models and Russian-language prompts.

## Hypotheses and outcomes

Preregistered before any experiment ([PREREGISTRATION.md](PREREGISTRATION.md));
every change is a dated file in [amendments/](amendments).

| hypothesis | outcome |
|---|---|
| **H1.** Russian-centric models memorized the Western canon | confirmed by its rule; in substance Iris and the first rows of Diabetes |
| **H1b.** Adaptation to Russian changes inherited memory | no change survives correction |
| **H2.** They memorized single-source Russian open data | not confirmed: 36 of 38 cells negative, 2 inconclusive |
| **H2e.** They hold Russian tables that the web reprints (Amendment 9) | confirmed by its rule; only the Russian-pretrained models also name entries that the prompt does not suggest |
| **H3.** Memorization inflates few-shot accuracy | withdrawn: not testable with adequate power (Amendment 11) |
| **H4.** Verdicts depend on the prompt language | withdrawn (Amendment 13) |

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
which rows are sampled, and the seed (42) is fixed.

The GPU runs used Kaggle's Python 3.12.13 with torch 2.10.0+cu128,
transformers 5.0.0 (earliest runs) and 5.14.1, bitsandbytes 0.50.1-0.51.0,
accelerate 1.13.0 and tabmemcheck 0.1.6. Each `results/gateA_*.json` records
the versions of its own run under `versions`. `requirements.txt` pins a local
environment, not the Kaggle one.

## License

The code is under the MIT license ([LICENSE](LICENSE)). The license does not
cover the manuscript (`paper.md`, `paper/`) or the third-party table rows
quoted in `results/`: those rows keep the terms of their sources, listed in
[DATA_LICENCES.md](DATA_LICENCES.md).
