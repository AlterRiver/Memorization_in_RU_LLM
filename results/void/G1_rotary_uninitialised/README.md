# Session G1 (2026-12-18): void, not a measurement

GigaChat-20B-A3B base and instruct, plans `exposure_2` then `probe`, Kaggle
T4 ×2. **None of these files measures GigaChat.** The model ran with
uninitialised rotary position frequencies, so every answer is noise. The
files are kept as the record of the failure and of the guard that stopped
it. They sit outside `results/` on purpose: `--resume` and the family
scripts glob `results/gateA_*.json` and `results/calls_*.jsonl`
non-recursively and never see this folder.

| file | calls | what ran |
|---|---|---|
| `gateA_exposure_2_…-base_…T104803Z.json` | — | 2 of 16 cells; `stopped_by`: iris row 1% well-formed |
| `calls_exposure_2_…-base_…T104803Z.jsonl` | 146 | iris header ×4, iris row ×142 |
| `calls_exposure_2_…-instruct_…T104803Z.jsonl` | 146 | the same |
| `calls_probe_…-base_…T113204Z.jsonl` | 142 | iris row |
| `calls_probe_…-instruct_…T113204Z.jsonl` | 142 | iris row |

The instruct gate files and the console logs did not come back; the call
logs above are complete.

## What went wrong

- **Symptom.** Iris row completion was 0.7% well-formed (1 of 142) for the
  base model. Both models answered with fluent-looking noise:
  `) 333339966860;%&&` and `") 999999's stor69666%%%`. Two separate loads
  (the two plans) gave byte-identical noise on all 142 shared prompts, so
  the uninitialised memory was the same each time, most likely near zero:
  a position-blind model. The weights
  had loaded intact (5,466 tensors, all sha256-verified; the model's 86
  float16 + 5,380 quantized parameters account for every one).
- **Cause.** transformers 5.14.1 builds a model on the meta device and then
  fills it from the checkpoint. A buffer registered with `persistent=False`
  is in no checkpoint. The loader gives it `torch.empty_like` storage and
  relies on the model's `_init_weights` to compute it. The native classes
  have a rotary-embedding branch there. GigaChat's own code (written for
  4.4x) has an `_init_weights` that knows only `Linear` and `Embedding`. So
  `inv_freq` in all 29 rotary modules (28 attention-level, 1 model-level)
  held whatever the allocator returned, and every position was scrambled.
- **Why the preflight passed.** The preflight built its miniature with
  `from_config`, which runs `__init__` normally and computes `inv_freq`.
  Only the `from_pretrained` path skips it.
- **Reproduced** on this machine without running GigaChat's code: a model
  written here with the same two properties (an `inv_freq` buffer computed
  in `__init__`, an `_init_weights` that skips it) loads through
  `from_pretrained` with `inv_freq = [1e-15, 0, 0, 0]` instead of
  `[1.0, 0.316, 0.1, 0.0316]`.

## What changed (`src/hf_llm.py`)

1. `restore_rotary_buffers` recomputes every 4.4x-style `inv_freq` with the
   module's own `rope_init_fn` and checks it against
   `1/θ^(2i/d)`. At GigaChat's θ = 1.4·10⁶ the shim's values differ from the
   float64 formula by 7.8·10⁻⁸ (tolerance 10⁻⁶). The count of restored
   buffers goes into `load.remote_code.buffers`.
2. The preflight now saves the random miniature to disk and reloads it with
   `from_pretrained`, the path the run takes. The reloaded logits must match
   the in-memory ones (tolerance 10⁻⁴ of the logit scale).
3. A load of remote code that reports missing keys refuses to measure.

Controls: a native tiny Llama reloads with difference 0. The model written
here is caught without the restore (difference 0.17) and passes with it
(difference 0, formula error 6·10⁻⁸). A missing weight raises.

## What the session did teach

- Speed: about 0.21 s per generated token (the four 1,000-token header
  calls took 197–221 s), about 3× Mistral-Nemo. `src/price_plan.py` now has
  a `gigachat-moe` cost family fitted to this.
- Download + float16 copy: 775 s; the second card waited 14.8 min for the
  conversion lock. Peak GPU memory 11.5 GB, footprint 11.09 GB.
- `--stop-if-malformed` worked as designed: each run stopped after the iris
  anchor. The whole session cost about 1.5 hours of quota, not 10.
- The session clock fell back to "this run": the hosted kernel's command
  line matched none of the markers. The notebook now sets
  `SESSION_STARTED_AT` itself.

LOG.md, 2026-12-18.
