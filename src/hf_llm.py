"""HuggingFace backend for tabmemcheck (stage 1 of the adaptation plan).

Implements tabmemcheck.LLM_Interface for local HF models so that all
memorization tests run without any OpenAI/Anthropic API. Test logic and
success criteria in tabmemcheck are untouched — this is a backend only.

Design constraints (see PREREGISTRATION.md §2, §3, §9):
- temperature 0 maps to greedy decoding (deterministic on fixed hardware);
- model revisions are pinned by the caller (models.lock), and the commit hash
  actually loaded is read back from the model config and logged, because a
  pinned name is not evidence of the weights that ran;
- chat templates without a system role get the system message merged into
  the first user turn (several Russian models need this fallback);
- every call is written to a JSONL log. A confirmatory run happens on rented or
  free compute that we do not get to keep; if only the counts came back, a
  scoring rule could never be revised without paying for the run again.

Version note. `apply_chat_template` returns a plain tensor under transformers 4
and a BatchEncoding under transformers 5 (`return_dict` defaults to True there),
and `torch_dtype` became `dtype`. Both are handled, because Kaggle and Colab
images move faster than our pins do.
"""

import json
import os
import time
from dataclasses import dataclass, field
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import tabmemcheck

# What every answer has to survive on its way back from the model: digits,
# punctuation, Latin, Cyrillic, a decimal, a newline. If the tokenizer cannot
# carry this string through encode and decode unchanged, no verbatim count
# taken through it means anything.
ROUNDTRIP_PROBE = "\n7.3,2.9,6.3,1.8,Iris-virginica\n494,460,Малайзийская,МАЛАЙЗИЙСКАЯ,MY,MYS,,1963-01-01"


def roundtrip(tokenizer, decode=None, probe=ROUNDTRIP_PROBE) -> tuple:
    ids = tokenizer(probe, add_special_tokens=False)["input_ids"]
    text = decode(ids) if decode else tokenizer.decode(ids, skip_special_tokens=True)
    return text == probe, text


def appends_eos(tokenizer) -> bool:
    """Does encoding a text put the end-of-text token after it?

    OLMo-7B-hf's tokenizer does, on every call (session O1, 2026-10-05). A
    completion prompt that ends in end-of-text tells a base model that the
    document is over, and it starts a new one: all 912 of OLMo's row answers
    began "The first thing you need to do is to find a good and reliable
    online casino", whatever the table. None of the other models' tokenizers
    does it (checked on all six: they end on the last character's token).
    """
    eos = tokenizer.eos_token_id
    if eos is None:
        return False
    ids = tokenizer("a,b\n1,2")["input_ids"]
    return bool(ids) and ids[-1] == eos


def encode_prompt(tokenizer, prompt, strip_eos):
    """Tokenize a completion prompt; drop a trailing end-of-text the tokenizer
    added on its own. Leaves every other tokenizer's ids untouched."""
    encoded = tokenizer(prompt, return_tensors="pt")
    if strip_eos and encoded["input_ids"].shape[1] > 1 \
            and int(encoded["input_ids"][0, -1]) == tokenizer.eos_token_id \
            and not prompt.endswith(str(tokenizer.eos_token)):
        encoded = {key: value[:, :-1] for key, value in encoded.items()}
    return encoded


# Characters of ordinary text that a tokenizer may nonetheless flag as special.
# GigaChat-20B-A3B-instruct marks `[` and `]` special (its chat template uses
# them for a function list), so `decode(..., skip_special_tokens=True)` deletes
# every bracket from an answer: "arr[0]" comes back "arr0" (LOG.md 2026-11-11).
# The round-trip probe above has no brackets, which is why it did not see this.
TEXT_PROBE = "arr[0],[A00]"


def special_tokens_drop_text(tokenizer) -> bool:
    """Does skipping special tokens on decode delete characters of ordinary text?"""
    ids = tokenizer(TEXT_PROBE, add_special_tokens=False)["input_ids"]
    return (tokenizer.decode(ids, skip_special_tokens=True) != TEXT_PROBE
            and tokenizer.decode(ids, skip_special_tokens=False) == TEXT_PROBE)


def make_decoder(tokenizer, control_ids_only: bool):
    """The function that turns generated ids into the answer text.

    For every tokenizer where skipping special tokens deletes no ordinary text
    this is exactly `decode(ids, skip_special_tokens=True)`, the decoding every
    run before 2026-12-13 used, so no earlier answer can change. Where it does
    delete text, only the control tokens the tokenizer itself declares (begin,
    end, pad, unknown: `all_special_ids`) are removed, and everything else is
    decoded as text.
    """
    if not control_ids_only:
        return lambda ids: tokenizer.decode(ids, skip_special_tokens=True)
    control = set(tokenizer.all_special_ids)
    return lambda ids: tokenizer.decode([int(i) for i in ids if int(i) not in control],
                                        skip_special_tokens=False)


def apply_remote_code_shims() -> list:
    """Two names that 4.4x-era remote modelling code imports and transformers 5 removed.

    Only GigaChat-20B-A3B in this study runs on its own code (DeepSeek-MoE v1
    with grouped-query attention; transformers 5.14.1 has no native class for
    it). Read against 5.14.1 on 2026-11-11 and 2026-12-13, it needs exactly
    these two, and neither changes a computation:

    - `transformers.utils.LossKwargs` — used only to type `**kwargs` of the
      training loss. Restored as the TypedDict it was in 4.47.
    - `ROPE_INIT_FUNCTIONS["default"]` — the plain rotary frequencies. 5.x
      computes them inside each native model and dropped the key; the remote
      code looks it up by name, because 5.x also rewrites its `rope_scaling`
      (null in the checkpoint) into `{"rope_type": "default", "rope_theta": ...}`.
      Restored as 4.47's `_compute_default_rope_parameters`, term for term.

    Both are added only if missing and touch no native model: no class of
    5.14.1 reads either name. Returns what was added, for the load report.
    """
    import typing
    import transformers.utils
    from transformers import modeling_rope_utils

    added = []
    if not hasattr(transformers.utils, "LossKwargs"):
        class LossKwargs(typing.TypedDict, total=False):
            num_items_in_batch: Optional[int]
        transformers.utils.LossKwargs = LossKwargs
        added.append("transformers.utils.LossKwargs")

    if "default" not in modeling_rope_utils.ROPE_INIT_FUNCTIONS:
        def _compute_default_rope_parameters(config=None, device=None, seq_len=None, **rope_kwargs):
            if rope_kwargs:
                base, dim = rope_kwargs["base"], rope_kwargs["dim"]
            else:
                parameters = getattr(config, "rope_parameters", None) or {}
                base = parameters.get("rope_theta", getattr(config, "rope_theta", None))
                factor = parameters.get("partial_rotary_factor",
                                        getattr(config, "partial_rotary_factor", 1.0))
                head_dim = (getattr(config, "head_dim", None)
                            or config.hidden_size // config.num_attention_heads)
                dim = int(head_dim * factor)
            inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).float().to(device) / dim))
            return inv_freq, 1.0
        modeling_rope_utils.ROPE_INIT_FUNCTIONS["default"] = _compute_default_rope_parameters
        added.append('modeling_rope_utils.ROPE_INIT_FUNCTIONS["default"]')
    return added


# Sizes of the miniature that `preflight` builds; a key the configuration does
# not have is left out, every other field (routing, rotary base, vocabulary,
# which layers are dense) is the checkpoint's own.
MINIATURE = {"num_hidden_layers": 3, "hidden_size": 64, "intermediate_size": 128,
             "moe_intermediate_size": 32, "n_routed_experts": 8, "num_experts_per_tok": 2,
             "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16}


def logits_kwargs_for(model) -> dict:
    """`num_logits_to_keep` for remote code written for transformers 4.4x; nothing otherwise."""
    import inspect
    parameters = set(inspect.signature(model.forward).parameters)
    if "num_logits_to_keep" in parameters and "logits_to_keep" not in parameters:
        return {"num_logits_to_keep": 1}
    return {}


def non_persistent_buffers(model) -> list:
    """Names of the buffers a checkpoint does not carry (`persistent=False`)."""
    names = []
    for module_name, module in model.named_modules():
        for buffer_name in getattr(module, "_non_persistent_buffers_set", ()):
            names.append(f"{module_name}.{buffer_name}" if module_name else buffer_name)
    return names


def restore_rotary_buffers(model) -> dict:
    """Recompute the rotary frequencies a meta-device load leaves as uninitialised memory.

    transformers 5 builds a model on the meta device and fills it from the
    checkpoint. A buffer registered with `persistent=False` is in no checkpoint:
    the loader gives it `torch.empty_like` storage and relies on the model's
    `_init_weights` to compute it. The native classes do (a branch for every
    rotary embedding); remote code written for 4.4x has its own `_init_weights`
    that knows only Linear and Embedding, so its `inv_freq` stays whatever the
    allocator returned. Session G1 measured GigaChat in that state: every
    position scrambled, every answer noise (LOG.md 2026-12-18). Reproduced here
    on a model of our own with the same two properties.

    Every module of the 4.4x pattern (an `inv_freq` buffer computed in
    `__init__` by `self.rope_init_fn(self.config, device, **self.rope_kwargs)`)
    gets the value its own `__init__` would have computed, and each is checked
    against the textbook formula from the configuration. Returns a report;
    raises if a recomputed value disagrees with the formula.
    """
    restored, worst = [], 0.0
    for name, module in model.named_modules():
        if "inv_freq" not in getattr(module, "_non_persistent_buffers_set", ()):
            continue
        if not (hasattr(module, "rope_init_fn") and hasattr(module, "config")):
            continue
        device = module.inv_freq.device
        inv_freq, scaling = module.rope_init_fn(module.config, device, **getattr(module, "rope_kwargs", {}))
        module.register_buffer("inv_freq", inv_freq.to(device), persistent=False)
        module.original_inv_freq = module.inv_freq
        module.attention_scaling = scaling
        config = module.config
        parameters = getattr(config, "rope_parameters", None) or {}
        theta = parameters.get("rope_theta", getattr(config, "rope_theta", None))
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        if theta is not None and getattr(module, "rope_type", "default") == "default":
            expected = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
            worst = max(worst, float(((module.inv_freq.double().cpu() - expected).abs()
                                      / expected).max()))
        restored.append(f"{name}.inv_freq" if name else "inv_freq")
    if worst > 1e-6:
        raise RuntimeError(f"recomputed rotary frequencies differ from the formula by {worst:.3g}")
    return {"restored": len(restored), "max_relative_error": worst,
            "non_persistent_buffers": len(non_persistent_buffers(model))}


def preflight(model_name, revision, trust_remote_code=False, new_tokens=12, seed=0):
    """Run a model's code end to end on a miniature, before any weights are downloaded.

    GigaChat's float32 checkpoint is 82 GB per model, and its own modelling code
    is not native to transformers 5.14.1; a failure found after the download
    costs the better part of an hour per run. This takes the pinned revision's
    configuration, code and tokenizer (a few megabytes), builds the same
    architecture at toy size with random weights in float32 on the CPU —
    routing, rotary base, vocabulary and the dense first layer are the
    checkpoint's own — writes it to disk as a checkpoint and loads it back with
    `from_pretrained`, the path the real weights take, then generates greedily
    through the same call `_generate` makes.

    It checks what a reading of the code cannot:
      - the code imports and the model builds under the installed version, with
        the shims of `apply_remote_code_shims`;
      - the model loaded from disk computes what the model in memory computes.
        Session G1 passed a check built without this step and then measured a
        model whose rotary frequencies were never computed: building in memory
        and loading from a checkpoint are different code paths in transformers
        5, and only the second is the one a run takes;
      - every step of generation with the key-value cache gives the logits of
        a pass over the whole sequence without a cache. A cache the remote code
        fills in a way the installed `generate` does not expect would not
        crash; it would return fluent nonsense, every count would be zero, and
        the zero would read as "no memorization";
      - the logits are limited to the last position when the code asks for
        `num_logits_to_keep`.
    Raises on any failure; returns a report for the results file.
    """
    import glob
    import shutil
    import tempfile
    from huggingface_hub import snapshot_download
    from safetensors.torch import save_file
    from transformers import AutoConfig

    started = time.time()
    shims = apply_remote_code_shims() if trust_remote_code else []
    local = snapshot_download(model_name, revision=revision,
                              allow_patterns=["*.py", "*.json", "*.model", "*.txt", "*.tiktoken"])
    present = AutoConfig.from_pretrained(local, trust_remote_code=trust_remote_code)
    overrides = {k: v for k, v in MINIATURE.items() if getattr(present, k, None) is not None}
    config = AutoConfig.from_pretrained(local, trust_remote_code=trust_remote_code, **overrides)
    config.use_cache = True
    attention, memory = None, None
    for attention in ("sdpa", "eager"):  # the order HFLLM asks for
        try:
            memory = AutoModelForCausalLM.from_config(
                config, trust_remote_code=trust_remote_code, attn_implementation=attention)
            break
        except (ValueError, ImportError):
            if attention == "eager":
                raise
    # float32, not float64: the dtype paths of the code (casts in the router,
    # the norms, the rotary tables) are then the ones a float16 run takes, so a
    # failure here is one the real run would meet
    memory = memory.to(torch.float32).eval()
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in memory.parameters():
            # the initialiser's scale (0.006) leaves logits too flat to tell a
            # wrong cache from a right one
            p.copy_(torch.randn(p.shape, generator=generator, dtype=p.dtype) * 0.2)

    # the miniature as a checkpoint: its configuration, the code beside it, and
    # every persistent tensor; then loaded the way the run loads the real one
    folder = tempfile.mkdtemp(prefix="memorization-preflight-")
    try:
        config.save_pretrained(folder)
        for code in glob.glob(os.path.join(local, "*.py")):
            shutil.copy(code, folder)
        save_file({k: v.detach().clone().contiguous() for k, v in memory.state_dict().items()},
                  os.path.join(folder, "model.safetensors"), metadata={"format": "pt"})
        model = AutoModelForCausalLM.from_pretrained(
            folder, trust_remote_code=trust_remote_code, dtype=torch.float32,
            attn_implementation=attention).eval()
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    buffers = restore_rotary_buffers(model) if trust_remote_code else {}

    tokenizer = AutoTokenizer.from_pretrained(local, trust_remote_code=trust_remote_code)
    encoded = tokenizer("sepal_length,sepal_width,petal_length,petal_width,species\n"
                        "5.1,3.5,1.4,0.2,Iris-setosa\n", return_tensors="pt")
    extra = logits_kwargs_for(model)
    common = dict(max_new_tokens=new_tokens, min_new_tokens=new_tokens, do_sample=False,
                  temperature=None, top_p=None, top_k=None,
                  pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id, **extra)
    prompt_length = encoded["input_ids"].shape[1]
    with torch.no_grad():
        generated = model.generate(**encoded, use_cache=True, output_logits=True,
                                   return_dict_in_generate=True, **common)
        cached = generated.sequences
        uncached = model.generate(**encoded, use_cache=False, **common)
        # the logits each cached step produced, against one forward pass over
        # the whole sequence without a cache: tokens alone are a blunt test,
        # because at toy size the current token dominates the residual stream
        # and a cache that is half wrong can leave every argmax unchanged.
        # use_cache=False on direct calls: 4.4x-era code asked for a cache
        # without being given one converts it to the legacy tuple format on
        # return, and 5.x's DynamicCache no longer has `to_legacy_cache`.
        # generate always passes a Cache object, so the runs never take that path
        stepwise = torch.stack([step[0] for step in generated.logits])
        context = cached[:, :-1]
        mask = torch.ones_like(context)
        whole = model(input_ids=context, attention_mask=mask, use_cache=False).logits
        in_memory = memory(input_ids=context, attention_mask=mask, use_cache=False).logits
        logits = model(**encoded, use_cache=False, **extra).logits
    scale = float(in_memory.abs().max())
    reload_difference = float((whole - in_memory).abs().max())
    whole = whole[0, prompt_length - 1:]
    difference = float((stepwise - whole).abs().max())
    report = {
        "model": model_name, "revision": revision, "shims": shims,
        "miniature": overrides, "attn_implementation": attention,
        "generate_kwargs": extra, "prompt_tokens": int(prompt_length),
        "new_tokens": int(cached.shape[1] - prompt_length),
        "reload_max_logit_difference": reload_difference,
        "buffers": buffers,
        "tokens_equal_without_cache": bool(torch.equal(cached, uncached)),
        "max_logit_difference": difference, "logit_scale": scale,
        "logits_positions": int(logits.shape[1]),
        "seconds": round(time.time() - started, 1),
    }
    if report["new_tokens"] != new_tokens:
        raise RuntimeError(f"preflight: generated {report['new_tokens']} tokens, asked for {new_tokens}")
    # Measured 2026-12-13 on ten miniatures of two native architectures (Llama,
    # Qwen2) at logit scale 1.3-2.3: a correct cache agrees to at most 1.1e-6;
    # cached values off by 0.1% disagree by 7e-4 or more, by 1% by 7e-3 or
    # more. The threshold sits between, 1e-4 of the scale; the reload is held
    # to the same. Tokens are reported, not tested: a near-tie may break
    # either way within rounding.
    tolerance = 1e-4 * max(1.0, scale)
    if reload_difference > tolerance:
        raise RuntimeError(
            "preflight: the miniature loaded from disk computes different logits from the "
            f"same miniature in memory (largest difference {reload_difference:.3g} at scale "
            f"{scale:.3g}); a tensor the checkpoint does not carry was left uninitialised or "
            f"re-initialised by the loader (non-persistent buffers: "
            f"{non_persistent_buffers(model)[:6]}...)")
    if difference > tolerance:
        raise RuntimeError(
            "preflight: generation with the key-value cache disagrees with generation without "
            f"it (largest logit difference {difference:.3g} at scale {scale:.3g}; tokens "
            f"{cached[0, prompt_length:].tolist()} vs {uncached[0, prompt_length:].tolist()}); "
            "the model's code and the installed transformers disagree about the cache, and "
            "every answer would be wrong without any error")
    if extra and report["logits_positions"] != 1:
        raise RuntimeError(f"preflight: {extra} was ignored, logits for "
                           f"{report['logits_positions']} positions")
    return report


def load_tokenizer(model_name, revision, trust_remote_code=False):
    """Load the tokenizer and prove it round-trips, or refuse to run.

    Session Y1 (2026-09-24, transformers 5.0.0 on Kaggle) loaded
    YandexGPT-5-Lite's SentencePiece tokenizer into something that decoded
    every answer with a space between tokens and mangled Cyrillic — "7 . 3 ,
    2 . 9 , … Ir is - vir gi ni ca" for a correct iris row — so 622 calls
    counted zero and the same tokenizer on this machine under 5.14.1 decoded
    them exactly. The load itself raises nothing in either case. So the
    tokenizer is tested here on a probe string; if the default load fails the
    test, the slow SentencePiece class is tried (`use_fast=False`), and if
    that fails too the run stops before a single query, with both decodings in
    the message. What was loaded, and that it passed, is written into the load
    report of every results file.
    """
    tried = []
    extra = {"trust_remote_code": True} if trust_remote_code else {}
    for label, kwargs in (("default", {}), ("slow", {"use_fast": False})):
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, **kwargs, **extra)
        except Exception as error:  # noqa: BLE001 — recorded, then the next path
            tried.append({"load": label, "error": f"{type(error).__name__}: {error}"[:300]})
            continue
        # a tokenizer that deletes ordinary characters when it skips special
        # tokens is decoded by dropping control ids only, and the round trip is
        # then proved with that decoding, on a probe that contains the
        # characters in question as well as the usual one
        control_only = special_tokens_drop_text(tokenizer)
        decode = make_decoder(tokenizer, control_only)
        ok, text = roundtrip(tokenizer, decode)
        if ok and control_only:
            ok, text = roundtrip(tokenizer, decode, probe=ROUNDTRIP_PROBE + "\n" + TEXT_PROBE)
        entry = {"load": label, "class": type(tokenizer).__name__,
                 "is_fast": bool(getattr(tokenizer, "is_fast", False)), "roundtrip": ok,
                 "decode": "control_ids_only" if control_only else "skip_special_tokens"}
        tried.append(entry)
        if ok:
            print(f"[model] tokenizer {entry['class']} ({label}) round-trips the probe", flush=True)
            if control_only:
                print("[model] skipping special tokens deletes ordinary text with this tokenizer "
                      f"({TEXT_PROBE!r} -> {tokenizer.decode(tokenizer(TEXT_PROBE, add_special_tokens=False)['input_ids'], skip_special_tokens=True)!r}); "
                      "answers are decoded dropping control ids only", flush=True)
            entry["appends_eos"] = appends_eos(tokenizer)
            if entry["appends_eos"]:
                print("[model] tokenizer appends the end-of-text token to every prompt; "
                      "completion prompts are sent without it", flush=True)
            return tokenizer, {"attempts": tried, **entry}
        entry["decoded_probe"] = text[:200]
        print(f"[model] tokenizer {entry['class']} ({label}) does NOT round-trip: {text[:120]!r}",
              flush=True)
    raise RuntimeError(f"no tokenizer of {model_name} round-trips the probe string; "
                       f"a verbatim count through it would be void. Attempts: {tried}")


@dataclass
class HFLLM(tabmemcheck.LLM_Interface):
    model_name: str = ""
    revision: Optional[str] = None
    device: str = "cpu"
    dtype: Optional[torch.dtype] = None
    chat_mode: bool = True
    quantization_config: object = None
    device_map: object = None
    system_prompt_placement: str = "template"   # template | first_user
    log_path: Optional[str] = None
    # the model's own modelling code from its repository (models.lock marks the
    # models that need it); the compatibility shims are applied first
    trust_remote_code: bool = False
    # a local copy made by src/convert_checkpoint.py from the pinned revision;
    # `model_name` stays the repository id in every record
    weights_dir: Optional[str] = None
    conversion: Optional[dict] = None

    model: object = field(default=None, repr=False)
    tokenizer: object = field(default=None, repr=False)
    loaded_revision: Optional[str] = None
    attn_implementation: Optional[str] = None
    load_report: dict = field(default_factory=dict)
    n_calls: int = 0
    context: dict = field(default_factory=dict)  # tags written into every log line
    _decode: object = field(default=None, repr=False)
    _logits_kwargs: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        shims = apply_remote_code_shims() if self.trust_remote_code else []
        source = self.weights_dir or self.model_name
        source_revision = None if self.weights_dir else self.revision
        self.tokenizer, self.load_report["tokenizer"] = load_tokenizer(
            source, source_revision, trust_remote_code=self.trust_remote_code)
        self._decode = make_decoder(
            self.tokenizer, self.load_report["tokenizer"].get("decode") == "control_ids_only")
        kwargs = {"revision": source_revision}
        if self.trust_remote_code:
            # and the loader's own account of which tensors it did not find: a
            # parameter missing from the checkpoint is filled by the model's
            # _init_weights, i.e. random, and would be measured as if trained
            kwargs.update(trust_remote_code=True, output_loading_info=True)
        requested_dtype = self.dtype if self.dtype is not None else "auto"
        if self.quantization_config is not None:
            # `device_map` decides where the loader *plans* to put each module,
            # and planning across two GPUs is how a 12B model that occupies 9 GB
            # in nf4 came to fill 29 GB and die: the plan was made in one dtype
            # and the tensors materialised in another. bitsandbytes itself
            # defaults to a single device (`quantizer_bnb_4bit.update_device_map`),
            # and a single device is also the honest test of whether quantization
            # happened at all — a quantized 12B fits on one 16 GB card and an
            # unquantized one cannot, so a wrong configuration fails loudly here
            # instead of silently measuring a model in a precision we did not choose.
            kwargs.update(quantization_config=self.quantization_config,
                          device_map=self.device_map or {"": 0})
            # T4s are Turing and have no bfloat16. "auto" reads the checkpoint's
            # own dtype, which for these models is bfloat16, and that is both
            # slower and twice the memory of what we asked for.
            if requested_dtype == "auto":
                requested_dtype = torch.float16
        elif self.device_map:
            kwargs.update(device_map=self.device_map)
        # Scaled dot-product attention never materialises the [heads, seq, seq]
        # score matrix; eager attention does, and at the prompt lengths these
        # tests reach that matrix alone is gigabytes. The header and
        # row-completion prompts run to 3-4.5k tokens because tabmemcheck sends
        # ten prefix rows plus seven few-shot blocks, and on a 12B model in nf4
        # there is only ~6 GB left on the card after the weights: five cells of
        # the 2026-08-13 run died on single 3-4 GiB allocations. Requested
        # explicitly rather than left to the library default, and recorded,
        # because the default has changed between versions.
        for attention in ("sdpa", "eager"):
            try:
                try:  # transformers >= 5
                    self.model = AutoModelForCausalLM.from_pretrained(
                        source, dtype=requested_dtype,
                        attn_implementation=attention, **kwargs)
                except TypeError:  # transformers 4
                    self.model = AutoModelForCausalLM.from_pretrained(
                        source, torch_dtype=requested_dtype,
                        attn_implementation=attention, **kwargs)
                self.attn_implementation = attention
                break
            except (ValueError, ImportError) as e:
                if attention == "eager":
                    raise
                print(f"[model] {attention} attention unavailable ({e}); "
                      "falling back to eager, which needs far more memory")
        loading = None
        if isinstance(self.model, tuple):  # output_loading_info
            self.model, info = self.model
            loading = {k: sorted(map(str, v))[:20] for k, v in info.items() if v}
            if info.get("missing_keys"):
                raise RuntimeError(
                    f"{len(info['missing_keys'])} parameters are not in the checkpoint and were "
                    f"initialised at random, e.g. {sorted(info['missing_keys'])[:5]}. Refusing to "
                    "measure a model that is partly untrained.")
        if self.quantization_config is None and not self.device_map:
            self.model = self.model.to(self.device)
        self.model.eval()
        # remote code under transformers 5: the rotary frequencies are not in the
        # checkpoint and its own _init_weights does not compute them
        # (`restore_rotary_buffers`); native classes compute their own
        buffers = restore_rotary_buffers(self.model) if self.trust_remote_code else None
        self.loaded_revision = getattr(self.model.config, "_commit_hash", None)
        if self.weights_dir and self.conversion:
            # a local copy carries no commit of its own: the revision is the one
            # its every shard was downloaded at and hash-checked against
            self.loaded_revision = self.conversion.get("revision")
        # Remote code written for transformers 4.4x calls the argument that
        # limits the logits to the last position `num_logits_to_keep`; 5.x's
        # generate only fills in `logits_to_keep`. Without it the prefill
        # computes logits for every prompt position (128k vocabulary: 1.3 GB
        # at 5k tokens on a card with ~4 GB to spare). The last position's
        # logits are the same either way. Native models are untouched.
        self._logits_kwargs = logits_kwargs_for(self.model)
        # keep the tokenizer's round-trip report from __post_init__: session Y1's
        # retry ran the test but the results files did not show it, because this
        # assignment replaced the dict
        self.load_report = {**self._describe_load(), "tokenizer": self.load_report.get("tokenizer")}
        if self.trust_remote_code:
            self.load_report["remote_code"] = {"shims": shims,
                                               "generate_kwargs": dict(self._logits_kwargs),
                                               "buffers": buffers,
                                               "loading_info": loading}
        if self.conversion:
            self.load_report["conversion"] = {k: v for k, v in self.conversion.items()
                                              if k != "shards"}
        if self.quantization_config is not None and not self.load_report["quantized"]:
            raise RuntimeError(
                "quantization was requested but the loaded model is not quantized "
                f"({self.load_report}). Refusing to continue: the run would silently "
                "measure a different precision than the one recorded.")
        if self.log_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)

    def _describe_load(self) -> dict:
        """What actually got loaded, in what precision, and how big it is.

        Recorded because the alternative is inferring it from a crash. The block A
        run claimed 4-bit in its filename and its arguments, and nothing in its
        output could confirm or deny that the weights were ever quantized.
        """
        report = {"quantized": bool(getattr(self.model, "hf_quantizer", None)),
                  "requested_quantization": self.quantization_config is not None,
                  "attn_implementation": getattr(
                      self.model.config, "_attn_implementation", self.attn_implementation),
                  "system_prompt_placement": self.system_prompt_placement}
        try:
            report["memory_footprint_gb"] = round(
                self.model.get_memory_footprint() / 1e9, 2)
        except Exception:
            report["memory_footprint_gb"] = None
        dtypes, devices = {}, set()
        for name, parameter in self.model.named_parameters():
            dtypes[str(parameter.dtype)] = dtypes.get(str(parameter.dtype), 0) + 1
            devices.add(str(parameter.device))
        report["parameter_dtypes"] = dtypes
        report["devices"] = sorted(devices)
        return report

    def chat_template_report(self) -> dict:
        """Where this model's template actually puts the system prompt.

        Not a formality. Mistral-Nemo's template moves the system message to
        immediately before the *final* user turn, while Qwen and Vikhr-Nemo put it
        first — and it does so silently, without raising, so the merge fallback
        below never fires and nothing in the counts would reveal it. Since H1b
        compares a base model against its Russian adaptation, and an adaptation
        can ship a different template than its base, a difference in where the
        instruction sits is a difference between the two arms that is not the
        thing under study. We do not force a common template — querying a model
        through the interface it was built for is the more faithful measurement —
        but the choice has to be visible in the record, so it is probed once at
        load and written into every results file.
        """
        probe = [{"role": "system", "content": "SYSTEM_MARKER"},
                 {"role": "user", "content": "USER_ONE"},
                 {"role": "assistant", "content": "ASSISTANT_ONE"},
                 {"role": "user", "content": "USER_TWO"}]
        report = {"accepts_system_role": None, "system_position": None}
        try:
            text = self.tokenizer.apply_chat_template(
                probe, add_generation_prompt=True, tokenize=False)
            report["accepts_system_role"] = True
        except Exception as e:
            report.update(accepts_system_role=False, error=f"{type(e).__name__}: {e}")
            return report
        where, first_user = text.find("SYSTEM_MARKER"), text.find("USER_ONE")
        report["system_position"] = ("before_first_user" if 0 <= where < first_user
                                     else "moved_to_last_user_turn" if where >= 0
                                     else "dropped")
        report["rendered"] = text
        return report

    # ------------------------------------------------------------------ logging

    def _log(self, kind, payload, response, temperature, max_tokens, n_input, seconds):
        self.n_calls += 1
        if not self.log_path:
            return
        record = {
            "i": self.n_calls,
            "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model": self.model_name,
            "revision_requested": self.revision,
            "revision_loaded": self.loaded_revision,
            "kind": kind,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "n_input_tokens": n_input,
            "seconds": round(seconds, 2),
            kind: payload,
            "response": response,
            **self.context,
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # --------------------------------------------------------------- generation

    def free_memory(self):
        """Drop cached blocks between cells.

        A cell that ends near the limit leaves the allocator fragmented, and the
        next cell then fails on an allocation that would otherwise have fitted.
        """
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    def peak_memory_gb(self):
        if not torch.cuda.is_available():
            return None
        return round(torch.cuda.max_memory_allocated() / 1e9, 2)

    def _generate(self, encoded, temperature: float, max_tokens: int) -> tuple:
        """Greedy at temperature 0. Returns (text, n_input_tokens)."""
        # transformers 5 returns a BatchEncoding here, transformers 4 a bare
        # tensor. BatchEncoding is a UserDict, so `isinstance(..., dict)` is
        # False for it — duck-type on the mapping instead.
        if hasattr(encoded, "keys") and "input_ids" in encoded:
            input_ids = encoded["input_ids"]
            attention_mask = encoded.get("attention_mask")
        else:
            input_ids = encoded
            attention_mask = torch.ones_like(input_ids)
        input_ids = input_ids.to(self.model.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.model.device)

        do_sample = temperature > 0
        with torch.no_grad():
            out = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_tokens,
                do_sample=do_sample,
                # the model's own generation_config carries sampling defaults
                # (Qwen ships temperature 0.7 / top_p 0.8); override them rather
                # than rely on them being ignored when do_sample is False
                temperature=temperature if do_sample else None,
                top_p=None,
                top_k=None,
                pad_token_id=self.tokenizer.pad_token_id
                or self.tokenizer.eos_token_id,
                **self._logits_kwargs,
            )
        new_tokens = out[0][input_ids.shape[1]:]
        return self._decode(new_tokens), int(input_ids.shape[1])

    def completion(self, prompt, temperature, max_tokens):
        started = time.time()
        encoded = encode_prompt(self.tokenizer, prompt,
                                bool((self.load_report.get("tokenizer") or {}).get("appends_eos")))
        text, n_input = self._generate(encoded, temperature, max_tokens)
        self._log("prompt", prompt, text, temperature, max_tokens, n_input,
                  time.time() - started)
        return text

    @staticmethod
    def _merge_system_into_first_user(messages):
        """Put the system prompt at the front of the first user turn."""
        merged, system = [], ""
        for m in messages:
            if m["role"] == "system":
                system = m["content"]
            elif m["role"] == "user" and system:
                merged.append({"role": "user", "content": system + "\n\n" + m["content"]})
                system = ""
            else:
                merged.append(m)
        return merged

    def chat_completion(self, messages, temperature, max_tokens):
        started = time.time()
        if self.system_prompt_placement == "first_user":
            # The control for AMENDMENT_3 §3: Mistral-Nemo's template relocates the
            # system prompt to the last user turn while its Russian adaptation puts
            # it first, so a difference between the two arms may be placement
            # rather than weights. Merging it into the first user turn gives both
            # arms the same placement, at the cost of querying one of them through
            # something other than its own template — which is why this is a
            # control run and not the default.
            messages = self._merge_system_into_first_user(messages)
        try:
            encoded = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors="pt"
            )
        except Exception:
            # chat template rejects the system role: merge it into the first
            # user message and retry
            encoded = self.tokenizer.apply_chat_template(
                self._merge_system_into_first_user(messages),
                add_generation_prompt=True, return_tensors="pt"
            )
        text, n_input = self._generate(encoded, temperature, max_tokens)
        self._log("messages", messages, text, temperature, max_tokens, n_input,
                  time.time() - started)
        return text


def hf_setup(model_name: str, revision: Optional[str] = None,
             device: str = "cpu", chat_mode: bool = True,
             log_path: Optional[str] = None) -> HFLLM:
    return HFLLM(model_name=model_name, revision=revision, device=device,
                 chat_mode=chat_mode, log_path=log_path)
