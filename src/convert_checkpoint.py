"""A float16 copy of a float32 checkpoint, made shard by shard from the pinned revision.

GigaChat-20B-A3B base and instruct are published in float32: 17 shards, 82.4 GB
per model (LOG.md 2026-11-11; the low 16 bits are not zero, so it is real
float32, not bfloat16 in a wrapper). A hosted session's disk holds neither
model whole in that form, let alone two. The runner loads every model in
float16 before nf4 quantization (`hf_llm.py`: Turing cards have no bfloat16),
so the loader would cast each float32 tensor to float16 anyway. Casting it here,
one shard at a time, gives the loader the very tensors it would have produced
itself — `Tensor.to(torch.float16)`, round to nearest even, in both places —
at half the disk: 41.2 GB, about 46 GB at the peak (one float32 shard beside
the copy).

The official `GigaChat-20B-A3B-instruct-bf16` repository is not a substitute:
it is not bit-identical to the pinned revision, a bfloat16 -> float16 cast is a
different rounding from float32 -> float16, and there is no such repository for
the base model.

What is checked, and recorded in `conversion.json` beside the copy and in the
load report of every results file:
  - the revision: the Hub answers for the pinned commit and nothing else;
  - every shard's SHA-256 against the Hub's LFS metadata for that commit,
    before it is read;
  - every float32 tensor cast, nothing else touched (integer tensors would be
    copied unchanged; this checkpoint has none);
  - values beyond float16 range (they would become inf): counted, expected 0.

A checkpoint published only as `pytorch_model-*.bin` (ruGPT-3.5-13B: six files,
52.6 GB, float32) goes the same way: each file is read with
`torch.load(weights_only=True)`, which executes no code from it, and written as
safetensors with a new index. The causal-mask buffers that old GPT-2
checkpoints carry (`attn.bias`, `attn.masked_bias`) are constants the library
builds itself; they are left out and counted.

Two models converting at once would need twice the disk, so the copy is made
under a lock that the runner holds until the model is on its card and the copy
deleted (`conversion_lock`).

Usage (a local check on a small repository):
  python src/convert_checkpoint.py --repo hf-internal-testing/tiny-random-LlamaForCausalLM \
      --revision <sha> --out /tmp/copy
"""

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import sys
import time

DEFAULT_ROOT = os.path.join(os.path.expanduser("~"), ".cache", "memorization_converted")
LOCK_PATH = os.path.join("/tmp", "memorization-convert.lock")
FP16_MAX = 65504.0
MASK_BUFFERS = (".attn.bias", ".attn.masked_bias")


@contextlib.contextmanager
def conversion_lock(path=LOCK_PATH):
    """Exclusive across processes: one model is downloaded, converted and loaded at a time."""
    import fcntl
    handle = open(path, "w")
    started = time.time()
    print(f"[convert] waiting for the conversion lock {path}", flush=True)
    fcntl.flock(handle, fcntl.LOCK_EX)
    waited = time.time() - started
    print(f"[convert] lock acquired after {waited / 60:.1f} min", flush=True)
    try:
        yield waited
    finally:
        fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()


def sha256_file(path, chunk=1 << 24):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def target_dir(repo, revision, root=DEFAULT_ROOT):
    """A directory name unique per model and revision. The remote-code loader
    names its module cache after this directory, so base and instruct differ."""
    return os.path.join(root, f"{repo.replace('/', '--')}-{revision[:8]}-fp16")


def read_shard(path):
    """Tensors and metadata of one published file, safetensors or torch zip."""
    import torch
    if path.endswith(".safetensors"):
        from safetensors import safe_open
        with safe_open(path, framework="pt") as f:
            for key in f.keys():
                yield key, f.get_tensor(key), f.metadata()
        return
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    for key in list(state):
        yield key, state.pop(key), None


def convert(repo, revision, out_dir=None, root=DEFAULT_ROOT, token=None):
    """Make the float16 copy and return its manifest. Idempotent: a complete
    copy with a matching manifest is reused, a partial one is removed first."""
    import torch
    from huggingface_hub import HfApi, hf_hub_download
    from safetensors.torch import save_file

    # downloads of tens of gigabytes must not leave a second copy in the
    # transfer backend's chunk cache
    os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")
    out_dir = out_dir or target_dir(repo, revision, root)
    manifest_path = os.path.join(out_dir, "conversion.json")
    if os.path.exists(manifest_path):
        manifest = json.load(open(manifest_path, encoding="utf-8"))
        if manifest.get("complete") and manifest.get("revision") == revision:
            print(f"[convert] reusing the complete copy in {out_dir}", flush=True)
            return out_dir, manifest
    shutil.rmtree(out_dir, ignore_errors=True)
    scratch = out_dir + ".fp32-download"
    shutil.rmtree(scratch, ignore_errors=True)
    os.makedirs(out_dir)
    started = time.time()

    info = HfApi().model_info(repo, revision=revision, files_metadata=True, token=token)
    if info.sha != revision:
        raise RuntimeError(f"the Hub answered {info.sha} for {repo}@{revision}")
    files = {s.rfilename: s for s in info.siblings}
    shards = sorted(name for name in files if name.endswith(".safetensors"))
    from_bin = not shards
    if from_bin:
        shards = sorted(name for name in files if name.endswith(".bin") and "/" not in name)
    if not shards:
        raise RuntimeError(f"{repo}@{revision} has neither safetensors nor .bin weights")
    # configuration, code and tokenizer files; never a second copy of the
    # weights in another format
    small = [name for name in files
             if not name.endswith((".safetensors", ".bin", ".pt", ".pth", ".onnx", ".gguf", ".h5", ".msgpack"))
             and name not in (".gitattributes", "README.md")
             and not (from_bin and name.endswith(".bin.index.json"))
             and (files[name].size or 0) < 64e6]

    total = sum(files[s].size or 0 for s in shards)
    largest = max(files[s].size or 0 for s in shards)
    need = total / 2 + largest + 2e9
    free = shutil.disk_usage(os.path.dirname(out_dir)).free
    print(f"[convert] {repo}@{revision[:12]}: {len(shards)} shards, {total / 1e9:.1f} GB as "
          f"published; the copy needs about {need / 1e9:.1f} GB, {free / 1e9:.1f} GB free", flush=True)
    if free < need:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise RuntimeError(f"not enough disk for the float16 copy: {free / 1e9:.1f} GB free, "
                           f"{need / 1e9:.1f} GB needed")

    for name in small:
        hf_hub_download(repo, name, revision=revision, local_dir=out_dir, token=token)

    manifest = {"repo": repo, "revision": revision, "source_dtype": None,
                "target_dtype": "float16", "method": "Tensor.to(torch.float16), shard by shard",
                "shards": [], "tensors": 0, "tensors_cast": 0, "values_beyond_float16": 0,
                "bytes_published": total, "complete": False}
    source_dtypes, weight_map, left_out = set(), {}, 0
    for i, shard in enumerate(shards, 1):
        t0 = time.time()
        path = hf_hub_download(repo, shard, revision=revision, local_dir=scratch, token=token)
        expected = files[shard].lfs.sha256 if files[shard].lfs else None
        actual = sha256_file(path)
        if expected and actual != expected:
            raise RuntimeError(f"{shard}: sha256 {actual} does not match the Hub's {expected}")
        tensors, cast, beyond, metadata = {}, 0, 0, None
        for key, tensor, metadata in read_shard(path):
            if from_bin and key.endswith(MASK_BUFFERS):
                left_out += 1
                continue
            source_dtypes.add(str(tensor.dtype))
            if tensor.dtype == torch.float32:
                beyond += int((tensor.abs() > FP16_MAX).sum())
                tensor = tensor.to(torch.float16)
                cast += 1
            tensors[key] = tensor.contiguous()
        written = shard if not from_bin else \
            shard.replace("pytorch_model", "model").replace(".bin", ".safetensors")
        save_file(tensors, os.path.join(out_dir, written), metadata=metadata or {"format": "pt"})
        weight_map.update({key: written for key in tensors})
        os.remove(path)
        manifest["shards"].append({"file": shard, "sha256": actual, "sha256_verified": bool(expected),
                                   "tensors": len(tensors), "cast": cast, "beyond_float16": beyond})
        manifest["tensors"] += len(tensors)
        manifest["tensors_cast"] += cast
        manifest["values_beyond_float16"] += beyond
        del tensors
        print(f"[convert] {i:2d}/{len(shards)} {shard}: sha256 "
              f"{'verified' if expected else 'not published'}, {cast} tensors cast, "
              f"{time.time() - t0:5.0f}s", flush=True)
    shutil.rmtree(scratch, ignore_errors=True)
    if from_bin:
        manifest["mask_buffers_left_out"] = left_out
        if len(shards) > 1:
            with open(os.path.join(out_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
                json.dump({"metadata": {}, "weight_map": weight_map}, f, indent=1)
    manifest.update(source_dtype=sorted(source_dtypes), complete=True,
                    seconds=round(time.time() - started, 1),
                    bytes_copy=sum(os.path.getsize(os.path.join(out_dir, s))
                                   for s in sorted(set(weight_map.values()))))
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    print(f"[convert] done in {manifest['seconds'] / 60:.1f} min: {manifest['tensors_cast']} of "
          f"{manifest['tensors']} tensors cast, {manifest['values_beyond_float16']} values beyond "
          f"float16 range, copy {manifest['bytes_copy'] / 1e9:.1f} GB", flush=True)
    return out_dir, manifest


def remove(out_dir):
    """Delete a copy (after its model is on the card, or after a failure)."""
    if out_dir and os.path.isdir(out_dir):
        shutil.rmtree(out_dir, ignore_errors=True)
        shutil.rmtree(out_dir + ".fp32-download", ignore_errors=True)
        print(f"[convert] removed {out_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out_dir, manifest = convert(args.repo, args.revision, out_dir=args.out)
    print(json.dumps({k: v for k, v in manifest.items() if k != "shards"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
