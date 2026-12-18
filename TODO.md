# Roadmap — Project 1: Memorization of tabular data in Russian-language LLMs

Coarse-grained task list. Each block is meant to be picked up in its own session:
read the linked artefacts, do the block, tick the boxes, commit. Detailed decisions
live in the documents referenced from each block, not here.

Status: **week 8 of the plan** — block A closed. Block B has the full four-test
battery on the Mistral-Nemo ↔ Vikhr-Nemo pair in the completion probe; the two
Qwen pairs and the Llama control are still to run. Block C session C1 has run
on that pair (2026-09-08): anchor fired, fresh control at zero, and the one
Russian dataset that fires (govdomains) does so through rows that are
near-duplicates of their own prompt — the near-duplicate half of §5's baseline
has to be operationalised in an amendment before any H2 verdict is stated. H4a
and H3 were re-scoped by `AMENDMENT_6` before any Russian dataset was measured.

---

## Done

- [x] **Novelty protocol** (plan §1.1, all five steps) — verdict: niche free, with
      positioning constraints. → `NOVELTY_CHECK.md`
- [x] **Preregistration** committed before any experiment. → `PREREGISTRATION.md`
- [x] **Reproduction of Bordt et al.** — 14/15 comparable cells consistent with
      Tables 2/5/6; GPT-4-0613 (the paper's own checkpoint) reproduces iris row
      completion 24/25 vs 125/136 published. → `RESULTS_GATE.md`
- [x] **Table 4 verified** from the authors' released chatlogs by three independent
      paths; headline effect recomputes to −6.41 pp. → `RESULTS_TABLE4.md`
- [x] **Measurement code validated** in both directions before spending money
      (perfect-memorizer mock ≈100%, format-echo mock ≈0%). → `src/mock_llm.py`
- [x] **Dataset collection** — 12 datasets registered with provenance, hashes and
      serialisation variants. → `AMENDMENT_1_DATASETS.md`, `data/registry.json`
- [x] **Kaggle/Colab notebook** built from a reviewable .py source.
      → `notebooks/kaggle_memorization_run.ipynb`

---

## Closed: block A — the adapted pipeline is validated (§8, gate passed 2026-08-11)

The HF/Russian pipeline had to reproduce the English result of the unmodified
pipeline before it could be used for any hypothesis. It does, on iris, by three of
the four tests. The decision rule was written into `RESULTS_GATE.md` §6 before the
run and the verdict was printed by the runner, not chosen afterwards.

- [x] Pin the model revisions. → `models.lock`
- [x] Make the datasets rebuildable on a clean machine and hash-verified there.
      → `src/fetch_data.py` (12/12 restored byte-exact after deletion)
- [x] Test the canon on the *published* bytes, not on pandas round-trips of them
      (the `raw` variant; wine differs in 99.4% of rows otherwise).
- [x] Validate the instrument over the whole block A plan, both directions:
      perfect memorizer 20/20 cells at 100%, echo mock zero everywhere.
      → `results/validation/gateA_gate_hf_*`
- [x] Run the HF backend end to end (Qwen2.5-0.5B on CPU) — chat template, greedy
      decoding, per-call JSONL log. → `src/smoke_hf_header.py`
- [x] State the gate rule before seeing any number: PASS / FAIL_ADAPTER /
      FAIL_NO_SIGNAL, with the adapter case separated from the model case by the
      share of answers that even have the shape of a CSV row.
- [x] First Kaggle attempt (2026-08-11) stopped at the data step: five canon hashes
      did not match. Root cause was a Windows line-ending conversion of the freeze
      itself, not the run. Fixed and re-frozen. → `AMENDMENT_2_LINE_ENDINGS.md`
- [x] **Run the notebook on Kaggle with `Qwen/Qwen2.5-7B-Instruct`.** 599 calls,
      20/20 cells, 1 h 12 min, no errors.
- [x] Both artefacts returned and committed: counts and the full call log.
- [x] Every countable cell recomputed from the raw log by an independent path.
      → `src/rescore_calls.py`, 11/11 reproduce exactly.
- [x] **GATE PASSED** — iris row completion 13/50 (p=1.3e-11), iris header pass,
      iris first token 0.78 vs 0.36. → `RESULTS_GATE.md` §6

## Block B — H1 and H1b: does the Western canon survive Russian adaptation

**Decision taken 2026-08-11: amendment first, then a 12B diagnostic.**
→ `AMENDMENT_3_H1B_OUTCOMES.md` (secondary outcome, chat-template policy, and the
branch below committed in advance). Next action: run the notebook with the two 12B
models already set in it. ~2 h each on a T4x2.

- [x] Promote mean normalized Levenshtein to a secondary H1b outcome, with number
      format canonicalisation implemented, not just described. → `src/metrics.py`
- [x] Probe and record where each model's chat template puts the system prompt.
      Mistral-Nemo moves it to the last user turn; Qwen and Vikhr do not.
- [x] First 12B attempt (2026-08-12) died of CUDA OOM on load: `device_map="auto"`
      planned a two-card placement that the transformers 5 loader materialised in
      bfloat16, so 9 GB of nf4 weights tried to occupy 29 GB. Fixed — single-device
      placement, explicit float16, and the run now aborts if quantization was
      requested and not applied. A 1 GB preflight settles it before any large
      download. → `src/check_quantization.py`
- [x] **Run `mistralai/Mistral-Nemo-Instruct-2407` and
      `Vikhrmodels/Vikhr-Nemo-12B-Instruct-R-21-09-24`** on canon/raw/EN.
      Quantization confirmed (8.14 GB, nf4, one card). 15/20 cells each; five lost
      to OOM in both, the same five. -> `RESULTS_12B_DIAGNOSTIC.md`
- [x] Apply the branch of `AMENDMENT_3_H1B_OUTCOMES.md` §4: criterion met (Vikhr
      passes header on 2), so block B proceeds as preregistered — but the floor is
      **not** a scale effect. The 7B model shows the strongest signal of the three.
- [x] **Audit our protocol against the authors' own code**, not against memory.
      Five deviations found, all from library defaults where they chose otherwise
      for open models — including `chat_mode`, which changes the probe entirely.
      Corrected. -> `AMENDMENT_4_PROTOCOL_ALIGNMENT.md`
- [x] **Power analysis for H1b** (`src/power_h1b.py`): the observed effect needs
      210 queries per arm, and iris tops out at 142, so exhausting the dataset
      still gives only 64% power. Seeds cannot fix a dataset-bounded ceiling.
- [x] **Run the 2x2**: base and adapted × chat and completion prompting, plan
      `probe`, reference protocol. Completion extracts about four times more and
      is the primary probe. → `RESULTS_PROMPTING_PROBE.md`
- [x] The rest of the battery in the completion probe (`h1b_rest`: header, first
      token, feature; 1836 calls per model, 4 h 20 min for the pair on two T4s).
      Header passes on iris and diabetes for both models; feature is at the floor
      for both.
- [x] First token re-measured with the seed bound on the completion branch, so
      that the pair answers the same rows, and scored offline against
      data-derived baselines. Iris positive for both, base ahead on 18 vs 10
      discordant rows (McNemar p = 0.19); diabetes and adult negative for both.
      → `AMENDMENT_6` §1, `src/rescore_first_token.py`,
      `results/first_token_corrected.json`
- [ ] Write the block B results document from the result files by script
      (`src/report_run.py` plus the paired contrasts) once the pair is complete.

**The floor problem, for reference.** The gate found extractable memorization on iris
and nowhere else. `Qwen2.5-7B-Instruct` is the base of two of the three pairs, so on
five of six canon datasets H1b would be comparing zero against zero. This is a design
decision, it changes what the study can claim, and it belongs in an amendment before
any run — not in a results file afterwards. The options, none of them free:

- **(a) Run the pairs as preregistered and report the floor.** Cheapest and most
  honest; H1b then rests on iris plus whatever the adapted models add. A null on four
  of five datasets is publishable under §10 but is a weak contribution.
- **(b) Add a larger confirmatory model.** Vikhr-Nemo-12B ↔ Mistral-Nemo-12B is
  already in `models.lock` and is 12B rather than 7B; running that pair *first* tests
  whether the floor is a size effect before committing the rest of the compute.
- **(c) Move to the more sensitive instruments.** First token fired on iris where row
  completion was weakest relative to GPT-4, and the near-match rate separates iris
  (38%) from adult (4%) from the rest (0%) where exact-match counts are all zero.
  Making near-match a preregistered secondary outcome for H1b would give the paired
  comparison a graded quantity instead of a binary one. Requires an amendment.
- **(d) Reconsider the surface.** Titanic is the paper's strongest row-completion
  signal (194/250) and gave zero here; our copy is a mirror whose byte-identity with
  Kaggle's original is unverified (see `AMENDMENT_1_DATASETS.md`). Worth resolving
  before concluding anything about titanic specifically.

- [x] Pin revisions for the base↔adapted pairs: Qwen2.5-7B ↔ T-lite,
      Mistral-Nemo ↔ Vikhr-Nemo, Qwen2.5-7B ↔ ruadapt-Qwen, plus Llama-3.1-8B.
      → `models.lock`. Note: Llama-3.1-8B is gated (manual approval) and needs an
      accepted licence plus `HF_TOKEN` in the session — arrange before, not during.
- [x] First-token baselines implemented offline (`src/rescore_first_token.py`):
      mode and previous-row decide, LR/GBT reported as the row-conditional bound
      (`AMENDMENT_6` §1).
- [ ] Feature-completion baselines: best of mode / LR / GBT (§5), offline over the
      counts. Needed before any feature verdict; the feature cells measured so far
      are at the floor for both models, so no verdict waits on it yet.

- [ ] The two Qwen pairs (Qwen2.5-7B ↔ T-lite, Qwen2.5-7B ↔ ruadapt-Qwen) and the
      Llama-3.1-8B control on `probe` + `h1b_rest` in the completion probe. Llama
      is gated: licence accepted and `HF_TOKEN` in the session before, not during.
- [ ] Apply the preregistered decision rules (binomial tests against the stated
      baselines, Holm within the H1 family).
- [ ] H1b is the contribution: paired base vs adapted comparison per dataset
      (McNemar on the same rows), Wilcoxon across datasets. Retained, attenuated,
      or amplified? On the one pair measured so far: iris retained with the base
      ahead on every test, nothing significant, everything else at the floor for
      both — the power ceiling of `src/power_h1b.py` is binding.

## Block C — H2: Russian datasets (next GPU session)

Defined in `AMENDMENT_6` §2, §3 and §7 before any Russian file was measured. The
session itself is `notebooks/session.json`.

- [x] Preflight on the six Russian files: all decode and prompt under UTF-8 mode,
      first-token digits build, every prompt fits the context. The runner refuses
      Cyrillic files under any other default encoding; the notebook sets UTF-8 mode.
- [x] Instrument check on the Russian plans: perfect memorizer 100% on every
      applicable cell, echo mock zero. → `results/validation/gateA_ru_probe_*`
- [x] Plans priced from a cost model fitted to the logged queries
      (`src/price_plan.py`): `ru_probe` ≈ 7 h per model on a T4 by the conservative
      estimate, `ru_probe_long` ≈ 4 h — two sessions, not one.
- [x] **Session C1** (2026-09-08): `ru_probe` — iris anchor, hflabs_city, govdomains,
      mos_zemelnye_uchastki, mos_torgovye_obekty, trudvsem (fresh control); header
      and row completion; `raw`; completion probe; Mistral-Nemo and Vikhr-Nemo in
      parallel, same seed. 1416 calls per model, 12/12 cells each, 7 h 25 min,
      quantization confirmed, instrument check 10/10 and 0/10. Iris anchor fired
      for both (51/142 and 32/142 — byte-identical to the August runs, all 142
      responses). Every count recomputed from the raw log by `src/rescore_calls.py`.
- [x] Fresh control at zero for both models on both tests (row 0/250, header
      fail; minimum detectable rate 0.6%). The validity gate holds for row
      completion and header on this pair.
- [x] **The near-duplicate rule** → `AMENDMENT_7_NEAR_DUPLICATE_RULE.md`
      (2026-09-09): near-duplicate queries excluded with a τ-curve, the null
      never ε (duplicate / prefix-predictor / rule of three), witness columns
      per dataset (`data/witness_columns.json`), fragment queries excluded, the
      fresh twin a precondition for registry-style cells. Scored by
      `src/prefix_baseline.py`; runner and `detectability.py` use the same null;
      mocks re-validated. **C1 under the rule: iris positive for both, every
      Russian cell negative, H2 not confirmed on the Nemo pair.**
- [x] **Model set widened** → `AMENDMENT_8_MODEL_SET_AND_EXPEDITIONS.md`:
      YandexGPT-5-Lite-8B pretrain and instruct, GigaChat-20B-A3B base and
      instruct (both from scratch, Russian-centric, enter H1 and H2, not H1b),
      OLMo-7B-hf as the published-verdict and open-corpus control. Pinned in
      `models.lock`. Hypothesis stated before any run: the H2 null is exposure,
      not adaptation.
- [ ] **E1, duplication covariate**: public copies of two distinctive rows per
      dataset (GitHub code search, web, infini-gram over Dolma v1.7). First
      probe done: iris rows 310 and 212 hits in Dolma, Russian rows 0 (Dolma is
      English-heavy; the GitHub/web count is the one that matters). GitHub code
      search works through the authenticated `gh` CLI (2026-09-18): iris row
      47,104 files, govdomains row 2; the fragment rule (which fields, how many)
      is fixed in the next amendment before any count enters a table.
- [x] **High-exposure tables frozen** → `amendments/AMENDMENT_9_HIGH_EXPOSURE_TABLES.md`
      (2026-09-18): nine files in registry group `ru_exposure` with hashes
      (`src/prepare_exposure_datasets.py`), witness columns in two tiers
      (file / content), the exposure covariate measured by one rule for all
      21 datasets (`src/exposure_counts.py` → `data/exposure_counts.json`),
      hypothesis H2e and its predictions written before any run, plans
      `exposure_1` (6.0 h) and `exposure_2` (4.9 h) priced and validated on
      both mocks. Re-fetch sources verified against the frozen hashes for the
      six re-fetchable files; the Moscow releases and the Kaggle competition
      file travel with the run.
- [x] **Session E1** (2026-09-20): `exposure_1` on the Nemo pair, 1416 calls per
      model, 11/11 cells, 6 h 38 m and 7 h 27 m, quantization confirmed, mocks
      10/10 and 0/10, every cell reproduced from the raw log. **МКБ-10 and
      ОКВЭД 2 are positive for both models under `AMENDMENT_7` — the first
      positive Russian cells in the study; H2e is confirmed.** cardio_train is a
      clean negative at a 99% well-formed rate; the Moscow metro cell produced
      no well-formed answer at all and is inconclusive, not negative. The
      exposure covariate did not predict the outcome in the form it was
      measured. → `reports/RESULTS_EXPOSURE.md`
- [x] **Session E2** (2026-09-23): `exposure_2` on the Nemo pair, 16/16 cells,
      every cell reproduced from the raw log. **Feature completion is negative
      on the classifiers** (МКБ-10 0/250 both; ОКВЭД 12 and 7 of 250 against a
      3.4% lookup baseline): the models cannot name a code. The E1 row positive
      is sequence reconstruction — the match rate falls from 29% to 2% as the
      next name moves away from the prompt's names. ОКСМ feature is positive as
      world knowledge (0/25 portal-specific names). Rows ending with the
      delimiter leave row completion undefined (metro, streets, ОКСМ:
      inconclusive). H2e family with Holm: confirmed by its letter, strong form
      not. → `reports/RESULTS_EXPOSURE.md` Parts II–III
- [x] Read the YandexGPT licence in full (2026-09-24, LOG.md): research use
      free and unrestricted for this study; name the model with its copyright
      notice in the paper.
- [x] **Session Y1** (2026-09-27/28, third attempt; the 09-24/25 attempts are
      void — transformers 5.0.0 broke the tokenizer, LOG.md 2026-09-27): the
      YandexGPT-5-Lite-8B pair, `exposure_2` then `probe`, 32/32 cells, 5 h 41
      min, every cell reproduced from the raw log, estimates exact with the
      model's own tokenizer. **ОКВЭД 2 is named by code by both members: 32
      and 28 of 250 against the 3.4% lookup baseline (p 1.6e-10, 4.1e-8),
      where the Nemo pair reached 12 and 7** — the first content positive on a
      Russian classifier, prediction 2 of `AMENDMENT_9` met for ОКВЭД. МКБ-10
      is not named (10/250 instruct, raw p 0.004). iris 76/142 and 53/142,
      pretrain > instruct (McNemar p 0.008). The pretrain model answers the
      feature prompt with a new record on four files — the FAIL_ADAPTER floor
      now covers feature cells, which re-labels two Vikhr cells of E2
      inconclusive (no count changed). → `reports/RESULTS_EXPOSURE.md` Part IV
- [x] **Session Y2** (2026-09-29): `exposure_1` on the YandexGPT pair, 11/11
      cells each, 5 h 09 and 5 h 18 against 5.7 h, all reproduced. МКБ-10 row
      46/223 and 34/223, ОКВЭД 2 row 19/240 and 22/240 — positive; cardio and
      metro negative, alice inconclusive. **The frozen distance bins separate
      the lineages: far from every prompt name the Yandex models name the next
      МКБ-10 rubric 18/121, the Nemo models 2 and 3 (McNemar p 3e-5, 6e-5)**;
      no model reproduces a file-specific field the prompt hides (0/11, 0/2) —
      the classification as ordered text, not the file. H2e family of the pair
      and joint family of four models: same verdicts; **H2e confirmed for a
      from-scratch Russian model**; strong form holds so far only for ОКВЭД
      feature. → `reports/RESULTS_EXPOSURE.md` Part V,
      `src/sequence_recall.py`
- [x] **Session Y3** (2026-09-29/30): `ru_probe` on the YandexGPT pair, 12/12
      cells each, 5 h 19 min against 6.1 h, all reproduced, iris 76 and 53.
      **Every `AMENDMENT_1` file negative for both members, as for the Nemo
      pair in C1**: hflabs, land plots, trade objects 0; govdomains 36 and 31
      by the library, 1/111 after R1+R4 (near-duplicates again); fresh control
      at zero. Outcome (iii) of `AMENDMENT_8` §3 so far; prediction 3 of
      `AMENDMENT_9` holds. → `reports/RESULTS_EXPOSURE.md` Part VI
- [x] **Session C2** (2026-10-03): `ru_probe_long` on four models, about
      10 h against 7.5 h priced. The Nemo pair lost russian_retail to CUDA out
      of memory (full attention matrix on a T4) — not measurable for 12B on
      this hardware, and about 20 h if it were; the Yandex pair ran it in
      9.7 h: 0/250, instruct negative, pretrain inconclusive. Nemo iris
      answers byte-identical on transformers 5.14.1. H2 family of four models
      written: 18 p-values, all negative or inconclusive. Two corrections, no
      verdict changed: row shape read as CSV (`src/row_shape.py`), and
      `src/price_plan.py` rebuilt on the library's real answer budget
      (validated on 26 runs). → `reports/RESULTS_EXPOSURE.md` Part VII
- [x] **Session O1** (2026-10-05): Qwen2.5-7B-Instruct `probe` — iris
      84/142, the strongest of any model, the rest of the canon zero. OLMo-7B-hf
      void: its tokenizer appends `<|endoftext|>` to every prompt, the model
      started a new document every time; fixed in `src/hf_llm.py`
      (`encode_prompt`, no other tokenizer affected). Cost families of Qwen and
      OLMo added to `price_plan.py`. → `reports/RESULTS_CANON.md`
- [x] **Session B1** (2026-10-23): OLMo-7B-hf valid now (`appends_eos`
      true, 98–100% row-shaped). It matches Bordt et al. Table 3 in all eight
      definite cells (iris row positive, 9/103 after the rules), so the method
      control passes. Qwen ↔ T-lite: iris 58/103 against 67/103, McNemar
      p = 0.16, so the pair retains (the Nemo pair attenuated). Feature
      negative everywhere; OLMo wine inconclusive (78/170 answered). The
      longer card took 5 h 09 min against 6.8 h planned. →
      `reports/RESULTS_CANON.md` §4–7
- [x] **Session B2** (2026-10-23):
      - Qwen2.5-7B `exposure_2`: ОКВЭД feature 11/250, p = 0.23, negative.
        The strong form of H2e holds against two of the three controls;
        Llama decides it.
      - The joint H2e family covers five models, 70 p-values; no verdict
        changed.
      - ruadapt-Qwen: iris 50/103 against Qwen's 58, p = 0.15, retains.
      - H1b over three pairs: one attenuation (Nemo), two retentions.
      - Qwen's borrowed context slope priced exposure_2 at 0.75, so no refit.

      → `reports/RESULTS_EXPOSURE.md` Part VIII, `reports/RESULTS_CANON.md`
      §7–8
- [x] **Session B3** (2026-10-24): T-lite and ruadapt on `exposure_2`.
      - ОКВЭД feature: 10 and 4 of 250 against Qwen's 11 and Yandex's 28–32.
        МКБ-10: 0 for all three. Russian adaptation of Qwen adds no
        classifier names.
      - ОКСМ: world knowledge for T-lite; inconclusive for ruadapt, which
        writes the key "ОКОМ".
      - Joint H2e family: 7 models, 90 p-values, no verdict changed.

      → `reports/RESULTS_EXPOSURE.md` Part IX
- [x] **Session B4** (2026-10-25): T-lite and ruadapt on `ru_probe`.
      - H2 is negative for both. govdomains is only near-duplicates
        (31 and 22 become 1/111).
      - ruadapt's torgovye cell is inconclusive: its answers begin with a
        line break.
      - H2 family: six models, 26 p-values, none below 0.73, no verdict
        changed.

      → `reports/RESULTS_EXPOSURE.md` Part X
- [x] **Session B5** (2026-10-26): Llama-3.1-8B-Instruct.
      - ОКВЭД feature is inconclusive: it answers without the field name, so
        68/250 are read. The strong form of H2e is not established by its
        letter (2 controls negative, 1 inconclusive, none positive). Read
        exploratorily it is 9/250, p = 0.47.
      - iris row is negative (5/103 after the rules), the first such model;
        header and first token on iris are positive.
      - Joint H2e family: 8 models, 100 p-values, no verdict changed.
      - Llama stays priced as 12B (the 8B family would under-price it).

      → `reports/RESULTS_EXPOSURE.md` Part XI, `reports/RESULTS_CANON.md` §9
- [x] **Session B6** (2026-10-28): Qwen and T-lite on `exposure_1`.
      - МКБ-10 and ОКВЭД 2 rows are positive by the rules (11 and 14 of 223;
        19 and 17 of 240).
      - They are reconstruction: МКБ-10 far bin 1/121 for both, against
        Yandex 18/121 (p = 1.5 × 10⁻⁵).
      - T-lite is identical to its base.
      - Joint family: 110 p-values, no verdict changed. `family_holm.py`
        refuses duplicates.

      → `reports/RESULTS_EXPOSURE.md` Part XII
- [x] **Session B7** (2026-10-29): ruadapt and Llama on `exposure_1`.
      - Rows are positive for all eight models, controls included.
      - The МКБ-10 far bin is 0/121 for both new models. Only YandexGPT
        holds the classifiers as text (18/121 far bin; ОКВЭД codes 28–32).
      - Joint family: 120 p-values, final for eight models, no verdict
        changed.

      → `reports/RESULTS_EXPOSURE.md` Part XIII
- [x] **Session B8** (2026-11-10): Llama and Qwen on `ru_probe`.
      - The fresh control is 0/207 for both; the gate now holds for all
        eight models that ran it.
      - Both are negative on the four H2 files.
      - H2 family: 34 p-values over eight models, 32 negative and 2
        inconclusive, no verdict changed. H2 waits only for GigaChat.

      → `reports/RESULTS_EXPOSURE.md` Part XIV
- [x] Then: decide the next block (2026-12-13, LOG.md): GigaChat first, then
      H4a on the Nemo pair; H3 closes under its own precondition
      (`AMENDMENT_6` §5) unless GigaChat brings three positive datasets; E3 is
      proposed for withdrawal by amendment (no registry file is positive).
- [x] **Session G1** (2026-12-18): **void.** GigaChat's rotary frequencies
      were uninitialised memory after the meta-device load of its own code,
      and every answer was noise. `--stop-if-malformed` stopped each run
      after the iris anchor, so the session cost about 1.5 h.
      - Fixed: `hf_llm.restore_rotary_buffers`, a preflight that reloads
        through `from_pretrained`, and a refusal on missing keys.
      - Measured: 0.21 s per token, about 3× Nemo; `price_plan`
        `gigachat-moe`.
      - Files: `results/void/G1_rotary_uninitialised/` (README). Details in
        LOG.md 2026-12-18.
- [x] Repository flattened to the root; history re-authored; the notebook
      became a bootstrap for `src/session_driver.py`. Outputs now go to
      `/kaggle/working/<session_id>`, with the checkout outside it. The
      notebook is re-imported once more.
- [x] **GigaChat scope decided by the author (2026-12-18): core.**
      → `amendments/AMENDMENT_10_GIGACHAT_SCOPE.md`, committed before any
      valid GigaChat data. What it fixes:
      - the session ceiling is now 11 h conservative, with
        `--finish-by-hours 11.5`: a cell starts only if its price ends in
        time;
      - `ru_probe` runs on base only; instruct joins on any `AMENDMENT_1`
        file where base is not negative;
      - the cells that separate no model are not run;
      - an exploratory prediction (§4): ОКВЭД 2 ≥ 14/250 and МКБ-10 far bin
        ≥ 4/121 for at least one member.
- [ ] **Session G1b** (`notebooks/session.json`): GigaChat base and instruct,
      one per card, two runs each, about 11.0 h for the later card:
      1. `exposure_2`: iris row; feature on mkb10_v2, okved2, oksm, okpdtr.
      2. `exposure_1`: iris, mkb10_v2 and cardio_train, header and row.

      After it:
      - regenerate the joint H2e family, `prefix_baseline`,
        `sequence_recall` (far bin) and `classifier_diagnostics`;
      - evaluate `AMENDMENT_10` §4;
      - add a part to `RESULTS_EXPOSURE.md`;
      - commit the results into `results/` (the G3 `exposure_2` run resumes
        from them).
- [ ] **G2**: GigaChat base `ru_probe`, in two subsets on the two cards:
      - iris header and row, plus hflabs_city and govdomains (9.3 h);
      - iris row, plus mos_zemelnye_uchastki and trudvsem (8.1 h).
- [ ] **G3**:
      - base `ru_probe`: iris row and mos_torgovye_obekty (4.2 h);
      - `probe` on both members (3.9 h each);
      - `exposure_2` feature on cardio_train and telecom_churn, both
        members (2.7 h each).

      Then the H2 family with GigaChat. If base is not negative on an
      `AMENDMENT_1` file, instruct runs that file (`AMENDMENT_10` §3).
- [ ] **D1**: H4a, chat prompting in Russian on the Nemo pair against the chat-EN
      probe runs of 2026-08-24/27; check the H4 implementation against §6 of
      the preregistration first. Exploratory in the same session: the Nemo
      iris cell with the tokenizer's pre-tokenizer regex fixed
      (`fix_mistral_regex`, warned by transformers 5.14.1).
- [ ] Amendment: withdraw E3; record H3 as not run under its precondition.
- [ ] Paper: results section, lineage table (adapted from Qwen/Mistral vs
      trained from scratch by Yandex and Sber), exposure figure.
- [ ] Then GigaChat after its smoke test (add its instruct name to
      `family_holm.ADAPTED_MARKERS`); T-lite and ruadapt-Qwen (block B, and
      H2/H2e as Russian-centric models); Llama-3.1-8B (gated). Price every
      plan with `src/price_plan.py` before queueing; regenerate the joint H2e
      and the H2 family after every model.
- [ ] Then both plans on the YandexGPT and GigaChat pairs and on the controls,
      so that the exposure figure has every model on the same files. The strong
      form of H2e is already ruled out on these two files: the multilingual base
      is positive on them too, so they cannot distinguish a Russian-centric
      model by presence alone — only by rate.
- [ ] **If the streets cell also returns no well-formed answer**: both Moscow
      files are reported inconclusive under `raw`, and running them in a
      registered secondary serialisation needs a dated amendment (that text was
      never published; `AMENDMENT_6` §2).
- [ ] **E2, corpus composition** from the technical reports and model cards
      of every model (delegated 2026-09-09, verify personally): table in the
      block C results document.
- [ ] **E3, the fresh registry twin** (`AMENDMENT_5` §4, `AMENDMENT_7` R5):
      candidates found 2026-09-09 (LOG.md): FNS register of disqualified persons
      (CSV, weekly, sequential record number, per-record dates, but personal
      data of individuals), FNS unified SME register (XML, monthly,
      `ДатаВклМСП`, legal entities), and a data.mos.ru set via a free API key,
      to be checked from a Russian address. Author chooses; register source,
      schema, collection date and hash before any model runs on it.
- [x] Read the GigaChat custom code (2026-11-11, LOG.md). The architecture is
      DeepSeek-MoE v1 with GQA attention, and transformers 5.14.1 has no native
      class for it. Before a smoke test:
      - two compatibility shims: `transformers.utils.LossKwargs` is gone, and
        `ROPE_INIT_FUNCTIONS["default"]` is missing;
      - `trust_remote_code` in `hf_llm.py`;
      - the weights are fp32, 82.4 GB per model: convert them to fp16 shard by
        shard, 41.2 GB, the same tensors the loader casts to;
      - the instruct tokenizer drops `[` and `]` under `skip_special_tokens`;
      - pass `num_logits_to_keep=1`;
      - nf4 is about 11.4 GB, leaving about 4 GB of headroom on a T4.
- [x] Everything the code reading asked for is in place and exercised
      locally without running the model's own code (2026-12-13, LOG.md):
      shims, `trust_remote_code` gated by `models.lock`, the float16 copy
      (`src/convert_checkpoint.py`), bracket-safe decoding,
      `num_logits_to_keep`, and a preflight that runs the code on a
      miniature and checks the key-value cache before any weights are
      downloaded.
- [x] GigaChat smoke test at full size on a T4 (session G1, 2026-12-18):
      memory 11.5 GB at the peak, 0.21 s per token. The answer shape was
      broken by the uninitialised rotary buffers, now fixed; G1b is the
      first valid measurement.
- [ ] Write the block C1 results document (`src/report_run.py`,
      `src/prefix_baseline.py`, `src/compare_pair.py`, E2 table).
- [x] First token on the Russian datasets: the library's own pre-check (the
      first feature predicted from the preceding rows, which `first_token_test`
      refuses to run past) rejects mos_zemelnye_uchastki, mos_torgovye_obekty and
      trudvsem on every seed and cannot run on hflabs_city, govdomains and
      russian_retail (near-unique string first feature). Iris passes. **Not
      scheduled on any Russian file** — a consequence of the preregistered rule,
      recorded, not amended. → `src/precheck_first_token.py`,
      `results/first_token_precheck.json`
- [ ] **Sessions, in the order of `AMENDMENT_8` §5**, with E1 and E2 slotted
      first on each pair and every session planned at ≤ 10 h by the
      conservative estimate (`AMENDMENT_9` §7): C2 `ru_probe_long` on the
      Nemo pair; YandexGPT pretrain + instruct on `probe` and `ru_probe`;
      OLMo-7B-hf on the canon (`probe`, `h1b_rest`) with the cell-by-cell
      comparison to Bordt Table 3; GigaChat base + instruct after the smoke
      test; then the Qwen pairs and Llama-3.1-8B (block B); the twin last, on
      every model that ran on the file it mirrors. Secondary serialisations of
      govdomains are no longer queued: the cell is negative under `raw`.
- [ ] Secondary serialisations (`utf8_semicolon`, decimal comma where its text
      differs), cells positive under `raw` first.
- [ ] Strong form: the dataset is positive for a Russian-centric model and negative
      for every multilingual control — needs the Qwen pairs and Llama on the same
      plans.
- [ ] Every Russian zero reported with its minimum detectable rate, digits per row
      and the iris anchor of the same session (`AMENDMENT_5` §1–2).

## Block D — H4: prompt language

- [ ] H4a runs under chat prompting only — the completion probe has no instruction
      to translate (`AMENDMENT_6` §4). Every cell positive under either probe, plus
      the full canon, is re-run under Russian instructions.
- [ ] Number-format normalisation before string comparison (Ward's caveat) — without
      it a decimal-comma artefact masquerades as a language effect.
- [ ] McNemar over paired verdicts; Wilcoxon over per-cell rates.
- [ ] Exploratory arbiter: on `obfuscated` probes an instruction-driven gap should
      collapse.

## Block E — H3: few-shot inflation

- [ ] **Precondition** (`AMENDMENT_6` §5): H3 runs for a model only if blocks B
      and C give it at least three datasets with a positive verbatim verdict. The
      one pair measured so far has iris, plus diabetes by the header test only.
- [ ] **Power analysis first** (preregistered, and it is not a formality). The honest
      target effect is the difference-in-differences of ≈3.9 pp measured from the
      authors' data, not the 6 pp headline, and our confirmation threshold is 3 pp.
      If power < 80%, add datasets rather than seeds — the test permutes over
      datasets.
- [ ] Write transform configs per Russian dataset (renames and recodes in Russian,
      so the format manipulation does not confound with the language factor).
- [ ] Run original / perturbed / task on seen and fresh datasets, 20-shot,
      temperature 0, 3 seeds, LR and GBT baselines alongside.
- [ ] Report lift over majority and Cohen's κ per dataset, not raw accuracy.
- [ ] `statistical` format runs as a difficulty control and is reported separately.

## Block F — writing and release

**Status of the paper (2026-12-18).** The analysis is almost complete. The
text is not.
- `paper.md` has one section in prose (§3.x, dataset formats); every other
  section is a bracketed outline.
- Six results documents hold everything a paper needs, at lab-notebook
  length (about 3,400 lines), session by session.
- No figures exist, and there is no one-command reproduction script.

Analysed and documented (→ the source of each section):
- [x] Reproduction of Bordt et al. (`RESULTS_GATE.md`).
- [x] Table 4 from the authors' raw data, and the statistical-format
      finding (`RESULTS_TABLE4.md`; already in `paper.md` §3.x).
- [x] The adapted pipeline's gate (`RESULTS_GATE.md` §6).
- [x] The prompting probe, completion against chat
      (`RESULTS_PROMPTING_PROBE.md`).
- [x] The 12B diagnostic (`RESULTS_12B_DIAGNOSTIC.md`).
- [x] H1 and H1b on three pairs, OLMo against Table 3, the Llama control
      (`RESULTS_CANON.md`).
- [x] H2 on the `AMENDMENT_1` files, eight models, with the fresh control at
      zero (`RESULTS_EXPOSURE.md` Parts X, XIV).
- [x] H2e on the nine exposure tables, eight models, and the from-scratch
      vs adapted contrast (Parts I–VI, XII–XIII, §70).
- [x] The predictions of `AMENDMENT_9` §2 checked (Part III §5), the
      instrument corrections (near-duplicate rule, feature floor, delimiter).

Still to obtain before the final text:
- [ ] GigaChat: G1b, G2, G3 (`AMENDMENT_10`).
- [ ] E3: withdraw by amendment, or collect the twin (author's decision);
      record H3 as not run under its precondition.
- [ ] D1 (H4a) or its withdrawal (author's decision).
- [ ] E2 corpus-composition table, verified personally (delegated
      2026-09-09).
- [ ] E1: fix the fragment rule and report the covariate as a limitation
      (prediction 4 not supported in its written form).

Writing, in order. The first four do not depend on GigaChat and can start
now.
- [ ] One script that regenerates every number and table of the paper from
      `results/` (the analysis scripts exist; nothing calls them together).
- [ ] Methods and Experiments: tests, adaptation, protocols, models with
      revisions, datasets in three groups, scoring rules (`AMENDMENT_7`),
      floors.
- [ ] Results I: the reproduction, Table 4, the canon (H1/H1b), the
      prompting probe.
- [ ] Related work from `NOVELTY_CHECK.md`; Introduction.
- [ ] Results II: H2 and H2e with GigaChat; the lineage table (from scratch
      vs adapted vs Western); figures for exposure and the far bin.
- [ ] Discussion, Limitations, Conclusion, Abstract.
- [ ] Rerun the novelty protocol (plan §5 requires it within a week of
      submission).
- [ ] Limitations: retired checkpoints, sample sizes, licence gaps on two
      datasets, the Titanic mirror caveat, the statistical-format finding.
- [ ] Reproducibility statement, negative results included. The README's
      "≥3 seeds" line is stale: seeds apply to H3's few-shot selection
      (`AMENDMENT_4`).
- [ ] arXiv endorsement — start early, it is not same-day (plan §4).

---

## Standing rules

- Nothing is measured before its instrument is validated (mocks, then the gate).
- Every reported number regenerates from raw logs by a committed script.
- Discrepancies are published, not smoothed: the iris 0.40 vs 0.26 gap is in the
  results file with its explanation.
- Dataset files are pinned by hash; a run against an unmatched hash is void.
- Negative results ship.
