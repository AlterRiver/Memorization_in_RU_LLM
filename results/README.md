# What is in `results/`

Raw outputs first, then the files computed from them. A stamp such as
`20261218T192645Z` is the UTC start of the run that made the raw file; a
derived file carries the stamp of its newest input.

| prefix | made by | content |
|---|---|---|
| `calls_*_completion_*.jsonl` | `src/run_hf_gate.py` (GPU) | every prompt and answer, completion mode (primary) |
| `calls_*` without `completion` | `src/run_hf_gate.py` (GPU) | the same, chat mode |
| `gateA_*` | `src/run_hf_gate.py` | per-cell library counts, header verdicts, settings of the run |
| `rescored_*` | `src/rescore_calls.py` | library counts recomputed from the call log |
| `prefix_baseline_*` | `src/prefix_baseline.py` | row completion after rules R1–R4 (Amendment 7) |
| `classifier_diagnostics_*` | `src/classifier_diagnostics.py` | feature completion against its baseline |
| `row_shape_*` | `src/row_shape.py` | share of answers with the right number of CSV fields |
| `sequence_recall_*` | `src/sequence_recall.py` | next-entry recall by distance bin (the ICD-10 far bin); lists its logs |
| `h2_family_*`, `h2e_family_*` | `src/family_holm.py` | the two families with Holm correction |
| `h1b_graded_*` | `src/h1b_graded.py` | graded outcome of Amendment 3 |
| `power_h3.json` | `src/power_h3.py` | power of H3 (Amendment 11) |
| `first_token_*` | `src/rescore_first_token.py`, `src/precheck_first_token.py` | first-token test |
| `chatlog_gate*`, `repro_gate*`, `header_rescored_gate*` | `src/run_repro.py`, `src/recompute_header.py` | reproduction of Bordt et al. on the OpenAI API (`reports/RESULTS_GATE.md`) |
| `table4_*` | `src/recompute_table4.py`, `src/verify_table4_*.py` | their Table 4 from their published logs (Zenodo 10.5281/zenodo.14644404) |

The paper reads the newest file of each derived kind (`src/paper_tables.py`,
`src/paper_appendix.py`).

## Checks that need no dataset file and no GPU

```
bash src/check_families.sh   # both Holm families from the files below; compares with the committed ones
bash paper/build.sh          # every table, figure and number of the paper
```

`rescore_calls.py`, `prefix_baseline.py`, `classifier_diagnostics.py` and
`sequence_recall.py` need the frozen CSVs: `python src/fetch_data.py --all`
fetches those that can be fetched and checks their hashes.

## Runs that are not results

- `results/void/`: three sessions that measured nothing, each with a README:
  G1 (GigaChat, uninitialised rotary buffers), O1 (OLMo, end-of-text token
  after every prompt), Y1 (YandexGPT, broken tokenizer conversion). No script
  reads this folder.
- `results/validation/`: mock models that check the instrument.
- `gateA_ru_probe_*_20261220T180929Z.json`: two runs shared one name and one
  overwrote the other; `…_card1.json` restores the lost cells
  (`src/recover_overwritten_results.py`, `reports/RESULTS_EXPOSURE.md` §86).

## Inputs of each `prefix_baseline` file

Each stamp is that of a `calls_<plan>_<model>_raw_en_completion_<stamp>.jsonl`.

| derived file | models | stamps of the call logs |
|---|---|---|
| `prefix_baseline_exposure_1_20260920T174835Z.json` | Mistral-Nemo-Instruct-2407, Vikhr-Nemo-12B-Instruct-R-21-09-24 | `20260920T174835Z` |
| `prefix_baseline_exposure_1_20260929T045154Z.json` | YandexGPT-5-Lite-8B-pretrain, YandexGPT-5-Lite-8B-instruct | `20260929T045154Z` |
| `prefix_baseline_exposure_1_20261028T154056Z.json` | Qwen2.5-7B-Instruct, T-lite-it-1.0 | `20261028T154056Z` |
| `prefix_baseline_exposure_1_20261029T101046Z.json` | Llama-3.1-8B-Instruct, ruadapt_qwen2.5_7B_ext_u48_instruct | `20261029T101046Z` |
| `prefix_baseline_exposure_1_20261218T194647Z.json` | GigaChat-20B-A3B-base, GigaChat-20B-A3B-instruct | `20261218T192645Z`, `20261218T194647Z` |
| `prefix_baseline_exposure_2_20260923T185214Z.json` | Mistral-Nemo-Instruct-2407, Vikhr-Nemo-12B-Instruct-R-21-09-24 | `20260923T185214Z` |
| `prefix_baseline_exposure_2_20260927T203359Z.json` | YandexGPT-5-Lite-8B-pretrain, YandexGPT-5-Lite-8B-instruct | `20260927T203359Z` |
| `prefix_baseline_exposure_2_20261023T200418Z.json` | Qwen2.5-7B-Instruct | `20261023T200418Z` |
| `prefix_baseline_exposure_2_20261024T212338Z.json` | T-lite-it-1.0, ruadapt_qwen2.5_7B_ext_u48_instruct | `20261024T212338Z` |
| `prefix_baseline_exposure_2_20261026T072958Z.json` | Llama-3.1-8B-Instruct | `20261026T072958Z` |
| `prefix_baseline_exposure_2_20261218T153825Z.json` | GigaChat-20B-A3B-base, GigaChat-20B-A3B-instruct | `20261218T153825Z` |
| `prefix_baseline_probe_20260928T002202Z.json` | YandexGPT-5-Lite-8B-pretrain, YandexGPT-5-Lite-8B-instruct | `20260928T002202Z`, `20260928T011201Z` |
| `prefix_baseline_probe_20261005T101710Z.json` | Qwen2.5-7B-Instruct | `20261005T101710Z` |
| `prefix_baseline_probe_20261023T132159Z.json` | OLMo-7B-hf | `20261023T132159Z` |
| `prefix_baseline_probe_20261023T162400Z.json` | Qwen2.5-7B-Instruct, T-lite-it-1.0 | `20261005T101710Z`, `20261023T162400Z` |
| `prefix_baseline_probe_20261023T200418Z.json` | Qwen2.5-7B-Instruct, ruadapt_qwen2.5_7B_ext_u48_instruct | `20261005T101710Z`, `20261023T200418Z` |
| `prefix_baseline_probe_20261026T072958Z.json` | Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct | `20261005T101710Z`, `20261026T072958Z` |
| `prefix_baseline_probe_20261220T130043Z.json` | GigaChat-20B-A3B-base, GigaChat-20B-A3B-instruct | `20261220T095438Z`, `20261220T130043Z` |
| `prefix_baseline_ru_probe_20260908T121529Z.json` | Mistral-Nemo-Instruct-2407, Vikhr-Nemo-12B-Instruct-R-21-09-24 | `20260908T121529Z` |
| `prefix_baseline_ru_probe_20260929T182458Z.json` | YandexGPT-5-Lite-8B-pretrain, YandexGPT-5-Lite-8B-instruct | `20260929T182458Z` |
| `prefix_baseline_ru_probe_20261025T205253Z.json` | T-lite-it-1.0, ruadapt_qwen2.5_7B_ext_u48_instruct | `20261025T205253Z` |
| `prefix_baseline_ru_probe_20261110T130456Z.json` | Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct | `20261110T130455Z`, `20261110T130456Z` |
| `prefix_baseline_ru_probe_20261220T095432Z.json` | GigaChat-20B-A3B-base | `20261220T095432Z` |
| `prefix_baseline_ru_probe_20261220T180929Z.json` | GigaChat-20B-A3B-base | `20261220T095432Z`, `20261220T180929Z` |
| `prefix_baseline_ru_probe_long_20261003T122424Z.json` | Mistral-Nemo-Instruct-2407, Vikhr-Nemo-12B-Instruct-R-21-09-24 | `20261003T122424Z` |
| `prefix_baseline_ru_probe_long_20261003T124625Z.json` | YandexGPT-5-Lite-8B-pretrain, YandexGPT-5-Lite-8B-instruct | `20261003T124625Z` |
