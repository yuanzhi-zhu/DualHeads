# -*- coding: utf-8 -*-
"""Reward evaluation of a checkpoint on a test prompt file: 4-step LCM sampling, no CFG.

Batch i (rows i..i+batch-1) is seeded with seed + i, so any batch-aligned subset reproduces the
full run's images exactly.

  python -m dualheads.evaluate --dataset dataset/ocr/test.txt --ckpt <run>/checkpoints/checkpoint-N --ema
  python -m dualheads.evaluate --dataset dataset/ocr/test.txt --init <tdm_sd3-5_lora.ckpt>
  python -m dualheads.evaluate --dataset dataset/ocr/test.txt --ckpt <released adapter folder, e.g. sd35m-ocr>

Z-Image needs --model_backend zimage and a local --model.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import util as U
from .metadata import validate_backend_family, validate_model_metadata
from .backends import create_backend
from .rewards import (
    create_reward_scorer, load_prompt_records, parse_reward_config, reward_metadata,
)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="stabilityai/stable-diffusion-3.5-medium")
ap.add_argument("--model_backend", choices=("sd3", "zimage"), default="sd3",
                help="Z-Image requires an explicit --model")
ap.add_argument("--dataset", required=True, help="evaluation prompt file")
ap.add_argument("--ckpt", default="")
ap.add_argument("--init", default="", help="an initialization (e.g. the TDM EMA .ckpt) instead of a trained ckpt")
ap.add_argument("--base", action="store_true", help="evaluate the base model with no adapter")
ap.add_argument("--ema", action="store_true",
                help="evaluate the checkpoint's lora_ema/ instead of lora/ (the paper reports EMA weights)")
ap.add_argument("--n", type=int, default=0, help="first n prompts; 0 = all")
ap.add_argument("--steps", type=int, default=4)
ap.add_argument("--sampler", choices=("lcm", "euler"), default="lcm",
                help="LCM/backsim (unchanged default) or deterministic flow Euler on the same sigma grid")
ap.add_argument("--shift", type=float, default=3.0)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--res", type=int, default=512)
ap.add_argument("--reward_fn", default=None,
                help='JSON reward weights; omitted: checkpoint run setting, or {"ocr":1}')
ap.add_argument("--reward_batch_size", type=int, default=0,
                help="scoring micro-batch; 0 uses the generation batch")
ap.add_argument("--image_dir", default="", help="optional directory for the generated images (NNN.jpg)")
ap.add_argument("--save_json", default="", help="optional per-prompt rewards and reward components")
a = ap.parse_args()
backend_name = a.model_backend
if backend_name == "zimage" and a.model == "stabilityai/stable-diffusion-3.5-medium":
    ap.error("--model_backend zimage requires an explicit Z-Image --model")
assert bool(a.ckpt) + bool(a.init) + a.base == 1, "pass exactly one of --ckpt / --init / --base"
if a.reward_batch_size < 0:
    ap.error("--reward_batch_size must be non-negative")
if a.steps < 1 or a.shift <= 0 or a.batch < 1 or a.n < 0:
    ap.error("--steps, --shift and --batch must be positive")
sampling_info = {"sampler": a.sampler, "steps": a.steps, "shift": a.shift,
                 "sigmas": U.sigma_grid(a.steps, a.shift), "batch_size": a.batch,
                 "guidance_scale": 1.0, "seed": a.seed, "resolution": a.res,
                 "dataset": str(Path(a.dataset).resolve())}
print(f"[sampling] {json.dumps(sampling_info, sort_keys=True)}", flush=True)
image_dir = Path(a.image_dir) if a.image_dir else None
if image_dir is not None:
    image_dir.mkdir(parents=True, exist_ok=True)
reward_setting = a.reward_fn
checkpoint_metadata = []
if a.ckpt:
    checkpoint_path = Path(a.ckpt).resolve()
    for filename, kind in (("trainer_state.pt", "resume"), ("heads.pt", "head")):
        path = checkpoint_path / filename
        if path.is_file():
            saved = torch.load(path, map_location="cpu", weights_only=False)
            meta = saved.get("meta", {}) if kind == "head" else saved
            checkpoint_metadata.append(({"model_identity": meta["model_identity"]}
                                        if "model_identity" in meta else {}, str(path), kind))
            del saved
    for directory in (checkpoint_path, checkpoint_path.parent, checkpoint_path.parent.parent):
        run_args = directory / "args.json"
        if run_args.is_file():
            run_settings = json.loads(run_args.read_text())
            if reward_setting is None:
                reward_setting = run_settings.get("reward_fn")
            checkpoint_metadata.append((run_settings, str(run_args), "resume"))
            break
    # A released adapter folder has no run metadata; --model_backend names its model.
    if not checkpoint_metadata and not (checkpoint_path / "adapter_config.json").is_file():
        checkpoint_metadata.append(({}, str(checkpoint_path), "resume"))
for meta, source, _kind in checkpoint_metadata:
    validate_backend_family(meta, backend_name, source=source)
reward_config = parse_reward_config(reward_setting)
reward_info = reward_metadata(reward_config)
ocr_only = reward_config == {"ocr": 1.0}
records = load_prompt_records(a.dataset)[:a.n or None]
if not records:
    ap.error("evaluation prompt file is empty")
pairs = [record["prompt"] for record in records]

backend = create_backend(backend_name, a.model, "cuda", init_ckpt=a.init, resume_dir=a.ckpt or None,
                         lora_subdir="lora_ema" if a.ema else "lora", trainable=False)
model_identity = backend.identity()
for meta, source, kind in checkpoint_metadata:
    validate_model_metadata(meta, model_identity, source=source, kind=kind)
sampling_info["model_identity"] = model_identity
precision = {"text_encoders": "bf16", "transformer_parameters": "fp32",
             "transformer_autocast": "bf16", "vae_decode": "fp32"}
backend.transformer.eval()
scorer = create_reward_scorer(reward_config, "cuda", micro_batch=a.reward_batch_size)
scorer.initialize()

R = []
components = {name: [] for name in reward_config}
with torch.no_grad():
    for i in range(0, len(pairs), a.batch):
        bp = pairs[i:i + a.batch]
        torch.manual_seed(a.seed + i)
        pe, pooled = backend.encode(bp)
        x0 = backend.rollout(pe, pooled, steps=a.steps, shift=a.shift,
                             resolution=a.res, sampler=a.sampler)
        imgs = backend.decode_to_pil(x0)
        scores = scorer.score(imgs, bp, [record["metadata"] for record in records[i:i + a.batch]],
                              only_strict=False)
        R.extend(scores["avg"].tolist())
        # Keep every per-image component: GenEval's benchmark score is computed from them.
        for name, values in scores.items():
            if name == "avg":
                continue
            components.setdefault(name, []).extend(values.tolist())
        if image_dir is not None:
            for offset, image in enumerate(imgs):
                image.save(image_dir / f"{i + offset:03d}.jpg", quality=95)
        if (i // a.batch) % 4 == 0:
            print(f"[{i+len(bp)}/{len(pairs)}] running mean R = {np.mean(R):.3f}", flush=True)
R = np.asarray(R, dtype=np.float64)
mean = float(R.mean())
std = float(R.std())
ci = 1.96 * std / max(1, len(R)) ** 0.5
frac_perfect = float(np.mean(R >= 0.999)) if ocr_only else None
rewards = R.tolist()
tag = (os.path.basename(a.ckpt or a.init) or "base") + ("+ema" if a.ckpt and a.ema else "")
print(f"==== DH {tag}  N={len(R)} ====")
suffix = f", frac_perfect {frac_perfect:.3f}" if ocr_only else ""
print(f"mean R = {mean:.3f} +/- {ci:.3f}  (std {std:.3f}{suffix})")
if a.save_json:
    os.makedirs(os.path.dirname(os.path.abspath(a.save_json)), exist_ok=True)
    with open(a.save_json, "w", encoding="utf-8") as f:
        json.dump({"tag": tag, "prompts": pairs, "rewards": rewards,
                   "precision": precision, **reward_info, **sampling_info,
                   "prompt_metadata": [record["metadata"] for record in records],
                   "reward_components": components}, f, indent=1)
    print(f"[eval] per-prompt rewards saved to {a.save_json}", flush=True)
