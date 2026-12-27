#!/usr/bin/env python3
"""Score and VAE-encode an extracted one-image-per-prompt Pick-a-Pic dataset.

Input: a prepare_pickapic_dataset.py output (train.txt, source.json, manifest.jsonl).
Each manifest row holds the selected original image or none; this tool never
substitutes images or pads candidates. The reward scorers and the VAE see the same
RGB 512-pixel center crop. Output shard_XXXXX.pt files (XXXXX = prompt index) follow
the {prompt, latents, R} pool contract of dualheads.util.load_paired_pool.

    python tools/build_pickapic_pool.py --dataset PRIMARY --out POOL --model SD35_DIR \
        --reward_fn '{"hpsv2":1}' --batch 4 --reward_batch_size 4

--start/--stop encode a prompt-index range; rerunning validates and reuses shards.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA = "dualhead.pickapic.original_image_pool.v1"
PREPROCESS = "exif-rgb-shortest512-bicubic-centercrop512-mode-shift-scale.v1"
DEFAULT_REWARD = '{"pickscore":1,"clipscore":1,"hpsv2":1}'
REWARD_SOURCES = {"pickscore": "pickscore_scorer.py", "clipscore": "clip_scorer.py",
                  "hpsv2": "hpsv2_scorer.py", "hpsv3": "hpsv3_scorer.py"}
# Upstream HPSv3 code whose inference contract flow_grpo/hpsv3_scorer.py follows.
HPSV3_CODE_REVISION = "bd0c5fcb5f587617b0169c07222ab78d01e2f3c2"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode()).hexdigest()


def atomic_json(path, value):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def image_path(dataset, image):
    relative = Path(image["path"])
    path = (dataset / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(dataset):
        raise ValueError(f"image path escapes dataset: {relative}")
    return path


def read_dataset(dataset):
    """Validate prompt identity and sparse coverage without importing ML libraries."""
    paths = {name: dataset / name for name in ("train.txt", "manifest.jsonl", "source.json")}
    prompts = paths["train.txt"].read_text(encoding="utf-8").splitlines()
    if not prompts or any(not p.strip() or p != p.strip() for p in prompts):
        raise ValueError("train.txt must contain nonempty, trimmed prompt lines")
    if len(prompts) != len(set(prompts)):
        raise ValueError("duplicate training prompts cannot form distinct paired-pool entries")
    source = json.loads(paths["source.json"].read_text(encoding="utf-8"))
    if not isinstance(source, dict) or not source:
        raise ValueError("source.json must contain extraction provenance")
    records = {}
    with paths["manifest.jsonl"].open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            index = row.get("index")
            if type(index) is not int or not 0 <= index < len(prompts) or index in records:
                raise ValueError(f"manifest line {line_number}: invalid or duplicate index {index!r}")
            if row.get("prompt") != prompts[index]:
                raise ValueError(f"manifest index {index}: prompt does not match train.txt")
            images = row.get("images")
            if not isinstance(images, list) or len(images) > 1:
                raise ValueError(f"manifest index {index}: expected zero or one image")
            for image in images:
                if (not isinstance(image, dict) or not isinstance(image.get("image_uid"), str)
                        or not image["image_uid"] or not isinstance(image.get("path"), str)
                        or not image["path"] or not isinstance(image.get("sha256"), str)
                        or not re.fullmatch(r"[0-9a-f]{64}", image["sha256"])):
                    raise ValueError(f"manifest index {index}: incomplete image identity")
                image_path(dataset, image)
            records[index] = row
    return prompts, records, source, {name: sha256_file(path) for name, path in paths.items()}


def select_indices(prompt_count, start, stop=None, max_prompts=0):
    stop = prompt_count if stop is None else stop
    if not 0 <= start <= stop <= prompt_count or max_prompts < 0:
        raise ValueError("invalid prompt-index range")
    if max_prompts:
        stop = min(stop, start + max_prompts)
    return list(range(start, stop))


def verify_image(dataset, image):
    path = image_path(dataset, image)
    actual = sha256_file(path)
    if actual != image["sha256"]:
        raise ValueError(f"{path}: image SHA256 mismatch")
    return path


def preprocess_image(path):
    from PIL import Image, ImageOps

    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        width, height = image.size
        if min(width, height) != 512:
            if width <= height:
                size = (512, max(512, int(height * 512 / width)))
            else:
                size = (max(512, int(width * 512 / height)), 512)
            image = image.resize(size, resample=Image.Resampling.BICUBIC)
        left = (image.width - 512) // 2
        top = (image.height - 512) // 2
        return image.crop((left, top, left + 512, top + 512))


def zimage_pool_model_identity(model):
    """The trainer's pool identity from local configs and a meta-device VAE.

    AutoencoderKL fills constructor defaults before its config is hashed, exactly as
    from_pretrained does in the trainer. No weights are allocated or loaded.
    """
    from accelerate import init_empty_weights
    from diffusers import AutoencoderKL
    from dualheads.backends import _config_identity

    model = Path(model).resolve()
    pipeline_config = json.loads((model / "model_index.json").read_text())
    if pipeline_config.get("_class_name") != "ZImagePipeline":
        raise ValueError("--model_backend zimage requires a local ZImagePipeline model")
    config = AutoencoderKL.load_config(str(model / "vae"), local_files_only=True)
    with init_empty_weights(include_buffers=True):
        vae = AutoencoderKL.from_config(config)
    downsample = 2 ** (len(vae.config.block_out_channels) - 1)
    if int(vae.config.latent_channels) != 16 or downsample != 8:
        raise ValueError("this pool format requires 16-channel, 8x-downsampled Z-Image latents")
    return {
        "model_backend": "zimage", "model": str(model),
        "revision": model.name if model.parent.name == "snapshots" else None,
        "latent": {"layout": "BCHW", "channels": int(vae.config.latent_channels),
                   "downsample": downsample,
                   "scaling_factor": float(vae.config.scaling_factor),
                   "shift_factor": float(vae.config.shift_factor),
                   "vae_config": _config_identity(vae)},
    }


def hpsv3_checkpoint_identity(asset_root=None):
    """Pin the HPSv3 scorer by the SHA256 of its checkpoint and every processor file."""
    from tools import prepare_hpsv3_assets as assets

    root = Path(asset_root) if asset_root is not None else assets.DEFAULT_ROOT
    hashes = assets.verify(root)
    prefix = assets.PROCESSOR + "/"
    return {"hpsv3": {
        "repo_id": "MizzenAI/HPSv3", "revision": assets.REVISIONS["MizzenAI/HPSv3"],
        "checkpoint": str((root / assets.CHECKPOINT).resolve()),
        "checkpoint_sha256": hashes[assets.CHECKPOINT],
        "processor_repo_id": "Qwen/Qwen2-VL-7B-Instruct",
        "processor_revision": assets.REVISIONS["Qwen/Qwen2-VL-7B-Instruct"],
        "processor": str((root / assets.PROCESSOR).resolve()),
        "processor_sha256": {name[len(prefix):]: value for name, value in hashes.items()
                             if name.startswith(prefix)},
        "score": "raw_mu", "upstream_code_revision": HPSV3_CODE_REVISION,
    }}


def build_identity(dataset_hashes, source, model, reward_config, model_backend="sd3"):
    """Pin the dataset, local encoder weights and reward sources for safe resumption."""
    from dualheads.rewards import reward_metadata

    vae_dir = model / "vae"
    if not vae_dir.is_dir():
        raise ValueError("--model must be a local model directory containing vae/")
    weights = sorted({*vae_dir.glob("*.safetensors"), *vae_dir.glob("*.bin")})
    if not weights:
        raise ValueError(f"no local VAE weights in {vae_dir}")
    config = json.loads((vae_dir / "config.json").read_text())
    if config.get("latent_channels") != 16:
        raise ValueError("expected a 16-channel VAE")
    source_paths = [ROOT / "dualheads/rewards.py", ROOT / "flow_grpo/rewards.py",
                    Path(__file__).resolve()]
    source_paths.extend(ROOT / "flow_grpo" / REWARD_SOURCES[name] for name in reward_config)
    reward_sources = {str(path.relative_to(ROOT)): sha256_file(path) for path in source_paths}
    identity = {
        "schema": SCHEMA, "dataset_sha256": dataset_hashes, "source": source,
        "encoding": {"model": str(model), "preprocessing": PREPROCESS,
                     "vae_config_sha256": sha256_file(vae_dir / "config.json"),
                     "vae_weight_sha256": {p.name: sha256_file(p) for p in weights},
                     "vae_dtype": "torch.float32", "latent_storage_dtype": "torch.float16",
                     "normalization": "pixel/127.5-1", "posterior": "mode",
                     "shift_factor": float(config["shift_factor"]),
                     "scaling_factor": float(config["scaling_factor"])},
        **reward_metadata(reward_config), "reward_source_sha256": object_hash(reward_sources),
        "reward_source_files": reward_sources,
    }
    # SD3 pools stay unmarked: the trainer treats pools without model_identity as SD3.
    if model_backend == "zimage":
        identity["model_identity"] = zimage_pool_model_identity(model)
    elif model_backend != "sd3":
        raise ValueError(f"unsupported model backend: {model_backend}")
    if "hpsv3" in reward_config:
        identity["reward_checkpoint_identity"] = hpsv3_checkpoint_identity()
    return identity


@contextmanager
def output_lock(out):
    import fcntl

    out.mkdir(parents=True, exist_ok=True)
    with (out / ".build.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"another builder is writing {out}") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def check_output_identity(out, identity):
    if any(out.glob("packed_*.pt")):
        raise ValueError("packed files would override per-prompt shards; use a new --out directory")
    marker = out / "pool_identity.json"
    if marker.exists():
        if json.loads(marker.read_text()) != identity:
            raise ValueError("existing pool identity differs; use a new --out directory")
    elif any(out.glob("shard_*.pt")):
        raise ValueError("existing pool has no identity; use a new --out directory")
    else:
        atomic_json(marker, identity)


def validate_shard(data, record, identity):
    """Reject stale, corrupted, or differently scored shards instead of overwriting."""
    import torch

    expected_meta = {**identity, "index": record["index"], "images": record["images"]}
    if (data.get("schema") != SCHEMA or data.get("prompt") != record["prompt"]
            or data.get("meta") != expected_meta):
        raise ValueError("shard provenance does not match the requested input/encoder/reward")
    if identity.get("model_identity", {}).get("model_backend") == "zimage":
        if not re.fullmatch(r"[0-9a-f]{64}", data.get("processed_image_sha256", "")):
            raise ValueError("Z-Image shard requires the SHA256 of the processed RGB pixels")
    tensors = {"latents": (data.get("latents"), (1, 16, 64, 64), torch.float16),
               "R": (data.get("R"), (1,), torch.float32)}
    components = data.get("reward_components", {})
    if set(components) != set(identity["reward_fn"]):
        raise ValueError("shard reward components differ from reward_fn")
    tensors.update({name: (value, (1,), torch.float32) for name, value in components.items()})
    for name, (value, shape, dtype) in tensors.items():
        if (not torch.is_tensor(value) or tuple(value.shape) != shape or value.dtype != dtype
                or not bool(torch.isfinite(value).all())):
            raise ValueError(f"invalid shard {name}: expected finite {shape} {dtype}")
    combined = sum(components[name] * weight for name, weight in identity["reward_fn"].items())
    if not torch.allclose(data["R"], combined, rtol=1e-5, atol=1e-6):
        raise ValueError("stored R does not match the weighted reward components")


def make_shards(records, images, vae, scorer, identity, device):
    """Score precisely the processed pixels that are subsequently VAE-encoded."""
    import numpy as np
    import torch

    scores = scorer.score(images, [record["prompt"] for record in records])
    pixels = torch.from_numpy(np.stack([np.asarray(image, dtype=np.float32) for image in images]))
    pixels = (pixels.permute(0, 3, 1, 2).contiguous() / 127.5 - 1).to(device, torch.float32)
    latents = vae.encode(pixels).latent_dist.mode()
    latents = ((latents - vae.config.shift_factor) * vae.config.scaling_factor).to(
        device="cpu", dtype=torch.float16)
    for offset, record in enumerate(records):
        data = {"schema": SCHEMA, "prompt": record["prompt"],
                "latents": latents[offset:offset + 1].clone(),
                "R": scores["avg"][offset:offset + 1].detach().cpu().float().clone(),
                "reward_components": {
                    name: scores[name][offset:offset + 1].detach().cpu().float().clone()
                    for name in identity["reward_fn"]},
                "meta": {**identity, "index": record["index"], "images": record["images"]}}
        if identity.get("model_identity", {}).get("model_backend") == "zimage":
            data["processed_image_sha256"] = hashlib.sha256(images[offset].tobytes()).hexdigest()
        validate_shard(data, record, identity)
        yield record["index"], data


def atomic_torch_save(path, value):
    import torch

    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", required=True, help="local model root containing vae/")
    parser.add_argument("--model_backend", choices=("sd3", "zimage"), default="sd3")
    parser.add_argument("--reward_fn", default=DEFAULT_REWARD)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--reward_batch_size", type=int, default=2)
    parser.add_argument("--start", type=int, default=0, help="inclusive prompt index")
    parser.add_argument("--stop", type=int, default=None, help="exclusive prompt index")
    parser.add_argument("--max_prompts", type=int, default=0, help="cap prompt indexes visited, 0 = all")
    parser.add_argument("--validate-only", action="store_true",
                        help="check manifests and selected image hashes without loading models")
    args = parser.parse_args(argv)
    if args.batch < 1 or args.reward_batch_size < 1:
        parser.error("batch sizes must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    from dualheads.rewards import create_reward_scorer, parse_reward_config

    config = parse_reward_config(args.reward_fn)
    if set(config) - REWARD_SOURCES.keys():
        raise ValueError("this builder supports pickscore, clipscore, hpsv2, and hpsv3")
    dataset, out, model = (Path(value).resolve() for value in (args.dataset, args.out, args.model))
    if out == dataset or dataset.is_relative_to(out):
        raise ValueError("--out must not overwrite the source dataset directory")
    prompts, by_index, source, dataset_hashes = read_dataset(dataset)
    selected = select_indices(len(prompts), args.start, args.stop, args.max_prompts)
    records = [by_index[index] for index in selected if by_index.get(index, {}).get("images")]
    paths = {record["index"]: verify_image(dataset, record["images"][0]) for record in records}
    missing = [index for index in selected if not by_index.get(index, {}).get("images")]
    available_count = sum(bool(record["images"]) for record in by_index.values())
    summary = {"schema": SCHEMA, "dataset": str(dataset), "dataset_sha256": dataset_hashes,
               "requested_prompt_count": len(prompts), "available_prompt_count": available_count,
               "unmatched_prompt_count": len(prompts) - available_count,
               "selected_index_count": len(selected), "selected_available_count": len(records),
               "selected_missing_indices": missing, "start": args.start,
               "stop": selected[-1] + 1 if selected else args.start,
               "candidate_count_histogram": dict(Counter(len(r["images"]) for r in by_index.values())),
               "reward_fn": config, "images_verified_sha256": len(paths)}
    print(json.dumps({key: value for key, value in summary.items()
                      if key != "selected_missing_indices"}, ensure_ascii=False), flush=True)
    if args.validate_only:
        print("[validated] no models loaded and no output files written", flush=True)
        return
    if not records:
        raise ValueError("no matched images in the selected prompt range")
    identity = build_identity(dataset_hashes, source, model, config, args.model_backend)
    import torch
    from diffusers import AutoencoderKL

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for reward scoring and VAE encoding")
    with output_lock(out):
        check_output_identity(out, identity)
        pending, reused = [], 0
        for record in records:
            path = out / f"shard_{record['index']:05d}.pt"
            if path.exists():
                validate_shard(torch.load(path, map_location="cpu", weights_only=True), record, identity)
                reused += 1
            else:
                pending.append(record)
        summary.update(status="building", reused=reused, written=0, model_backend=args.model_backend)
        if "model_identity" in identity:
            summary["model_identity"] = identity["model_identity"]
        atomic_json(out / "summary.json", summary)
        if pending:
            device = "cuda"
            vae = AutoencoderKL.from_pretrained(str(model), subfolder="vae", torch_dtype=torch.float32,
                                               local_files_only=True).to(device).eval()
            vae.requires_grad_(False)
            scorer = create_reward_scorer(config, device, micro_batch=args.reward_batch_size).initialize()
            with torch.inference_mode():
                for start in range(0, len(pending), args.batch):
                    batch_records = pending[start:start + args.batch]
                    images = [preprocess_image(paths[record["index"]]) for record in batch_records]
                    for index, data in make_shards(batch_records, images, vae, scorer, identity, device):
                        atomic_torch_save(out / f"shard_{index:05d}.pt", data)
                        summary["written"] += 1
                    atomic_json(out / "summary.json", summary)
                    print(f"[build] written={summary['written']}/{len(pending)} reused={reused}", flush=True)
        summary.update(status="completed_requested_range", selected_verified_shards=len(records),
                       all_requested_prompts_encoded=(len(records) == len(prompts)),
                       complete_available_dataset=(len(records) == available_count))
        atomic_json(out / "summary.json", summary)
        atomic_json(out / f"build_{summary['start']:05d}_{summary['stop']:05d}.json", summary)
        print(f"[done] verified={len(records)} written={summary['written']} reused={reused} "
              f"missing_in_range={len(missing)} available_in_dataset={available_count}/{len(prompts)} "
              f"-> {out}", flush=True)


if __name__ == "__main__":
    main()
