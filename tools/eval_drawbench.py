# -*- coding: utf-8 -*-
"""DrawBench quality and preference scores of one SD3.5-M or Z-Image model.

Protocol of the paper tables: the 200 unique prompts of dataset/drawbench/test.txt in
first-occurrence order, one image per prompt from a fresh CUDA generator seeded 42 + prompt index,
the DualHeads LCM sampler (4 steps, shift 3) at 512px without CFG, EMA weights.
Scores use the tables' units: HPSv3 (native mu), Aesthetic (LAION predictor), ImageReward,
PickScore and CLIPScore (CLIP logits, i.e. flow_grpo's values x26 and x100), HPSv2.1.

  python -m tools.eval_drawbench --ckpt <run>/checkpoints/checkpoint-N --ema --save_json db.json
  python -m tools.eval_drawbench --init <tdm_sd3-5_lora.ckpt> --save_json init.json
  python -m tools.eval_drawbench --model_backend zimage --model <Z-Image-Turbo> --ckpt ... --ema
  python -m tools.eval_drawbench --images <image_dir> --save_json db.json   # rescore saved images
  python -m tools.eval_drawbench --compare db.json init.json  # paired bootstrap; CPU only

--sampler native samples Z-Image with its diffusers pipeline in BF16 (the Z-Image reference rows):
--base for Z-Image-Turbo, --init <tdmr1_zimage_ema.ckpt> for TDM-R1, and --transformer <Z-Image>
for the undistilled model, whose repository ships only transformer/ and scheduler/.
Reward checkpoints are read from reward_ckpts/ (flow_grpo.reward_ckpt_path).
"""
import argparse
import gc
import json
import os
from pathlib import Path

import numpy as np
import torch

from dualheads.rewards import load_prompt_records

ROOT = Path(__file__).resolve().parents[1]
DEVICE = "cuda"
METRICS = ("hpsv3", "aesthetic", "imagereward", "pickscore", "clipscore", "hpsv2")
# Scoring batch sizes of the paper runs; HPSv3 pads its captions per batch.
BATCH = {"hpsv3": 2, "aesthetic": 16, "imagereward": 1, "pickscore": 16, "clipscore": 16, "hpsv2": 16}


def drawbench_prompts(path, n=0):
    """Unique prompts in first-occurrence order (test.txt lists each one five times)."""
    return list(dict.fromkeys(record["prompt"] for record in load_prompt_records(path)))[:n or None]


def image_name(index, seed):
    return f"p{index:03d}_seed{seed}.png"


def open_rgb(path):
    from PIL import Image
    with Image.open(path) as image:
        return image.convert("RGB")


def _pixels(images):
    """uint8 RGB images -> float NCHW in [0, 1], the input of the CLIPScore and HPSv2 scorers."""
    return torch.from_numpy(np.stack([np.asarray(image) for image in images])).permute(0, 3, 1, 2).float() / 255


def load_metric(name, device):
    """A scorer (images, prompts) -> per-image scores in the paper's units."""
    from flow_grpo.reward_ckpt_path import CKPT_PATH
    ckpts = Path(CKPT_PATH)
    if name == "hpsv3":
        from flow_grpo.hpsv3_scorer import HPSv3Scorer
        return HPSv3Scorer(device=device)
    if name == "aesthetic":
        # LAION improved-aesthetic-predictor MLP on normalized OpenAI CLIP ViT-L/14 image features.
        from torch import nn
        from transformers import CLIPModel, CLIPProcessor
        clip_dir = str(ckpts / "clip-vit-large-patch14")
        clip = CLIPModel.from_pretrained(clip_dir, local_files_only=True).eval().to(device)
        processor = CLIPProcessor.from_pretrained(clip_dir, local_files_only=True)
        mlp = nn.Sequential(nn.Linear(768, 1024), nn.Dropout(0.2), nn.Linear(1024, 128), nn.Dropout(0.2),
                            nn.Linear(128, 64), nn.Dropout(0.1), nn.Linear(64, 16), nn.Linear(16, 1))
        state = torch.load(ckpts / "sac+logos+ava1-l14-linearMSE.pth", map_location="cpu", weights_only=True)
        mlp.load_state_dict({key.removeprefix("layers."): value for key, value in state.items()})
        mlp.eval().to(device)

        def aesthetic(images, prompts):
            pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
            features = clip.get_image_features(pixel_values=pixels).float()
            return mlp(features / torch.linalg.vector_norm(features, dim=-1, keepdim=True)).squeeze(-1)
        return aesthetic
    if name == "imagereward":
        import ImageReward
        local = ckpts / "ImageReward"
        model = (ImageReward.load(str(local / "ImageReward.pt"), device=device,
                                  med_config=str(local / "med_config.json"))
                 if (local / "ImageReward.pt").is_file() else ImageReward.load("ImageReward-v1.0", device=device))
        return lambda images, prompts: [model.score(prompt, image) for prompt, image in zip(prompts, images)]
    if name == "pickscore":
        from flow_grpo.pickscore_scorer import PickScoreScorer
        model = PickScoreScorer(device=device)
        return lambda images, prompts: 26 * model(prompts, images)
    if name == "clipscore":
        from flow_grpo.clip_scorer import ClipScorer
        model = ClipScorer(device)
        return lambda images, prompts: 100 * model(_pixels(images), prompts)
    if name == "hpsv2":
        from flow_grpo.hpsv2_scorer import HPSv2Scorer
        model = HPSv2Scorer(dtype=torch.float32, device=device)
        return lambda images, prompts: model(_pixels(images), prompts)
    raise ValueError(f"unknown metric {name!r}")


def score_images(images, prompts, metrics):
    """Load, run and free one metric model at a time."""
    scores = {}
    for name in metrics:
        scorer = load_metric(name, DEVICE)
        values = []
        with torch.inference_mode():
            for start in range(0, len(images), BATCH[name]):
                batch = scorer(images[start:start + BATCH[name]], prompts[start:start + BATCH[name]])
                values.extend(torch.as_tensor(batch).detach().float().cpu().reshape(-1).tolist())
        if len(values) != len(images) or not np.isfinite(values).all():
            raise ValueError(f"{name} returned {len(values)} scores for {len(images)} images, or nonfinite ones")
        scores[name] = values
        del scorer
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[scored] {name}: mean {np.mean(values):.4f}", flush=True)
    return scores


def load_backend(a):
    from dualheads.backends import create_backend
    from dualheads.metadata import validate_backend_family, validate_model_metadata

    run_args = None
    if a.ckpt:
        checkpoint = Path(a.ckpt).resolve()
        run_args = next((d / "args.json" for d in (checkpoint, checkpoint.parent, checkpoint.parent.parent)
                         if (d / "args.json").is_file()), None)
    settings = json.loads(run_args.read_text()) if run_args else {}
    if run_args:
        validate_backend_family(settings, a.model_backend, source=str(run_args))
    backend = create_backend(a.model_backend, a.model, DEVICE, init_ckpt=a.init, resume_dir=a.ckpt or None,
                             lora_subdir="lora_ema" if a.ema else "lora", trainable=False)
    if run_args:
        validate_model_metadata(settings, backend.identity(), source=str(run_args), kind="resume")
    return backend


def native_pipeline(a):
    """Z-Image's own diffusers pipeline and scheduler, all in BF16."""
    from diffusers import FlowMatchEulerDiscreteScheduler, ZImagePipeline, ZImageTransformer2DModel
    from dualheads.backends import _init_zimage_lora

    parts = {}
    if a.transformer:
        parts = {"transformer": ZImageTransformer2DModel.from_pretrained(
                     Path(a.transformer) / "transformer", torch_dtype=torch.bfloat16, local_files_only=True),
                 "scheduler": FlowMatchEulerDiscreteScheduler.from_pretrained(
                     Path(a.transformer) / "scheduler", local_files_only=True)}
    pipe = ZImagePipeline.from_pretrained(a.model, torch_dtype=torch.bfloat16, local_files_only=True, **parts)
    if a.init:
        pipe.transformer = _init_zimage_lora(pipe.transformer, a.init)
    pipe.to(DEVICE)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def generate(a, prompts, seeds):
    if a.sampler == "native":
        pipe = native_pipeline(a)

        def sample(prompt, generator):
            return pipe(prompt=prompt, height=a.res, width=a.res, num_inference_steps=a.steps,
                        guidance_scale=a.guidance, generator=generator).images[0]
    else:
        backend = load_backend(a)

        def sample(prompt, generator):
            pe, pooled = backend.encode([prompt])
            latents = backend.rollout(pe, pooled, steps=a.steps, shift=a.shift, resolution=a.res,
                                      generator=generator, sampler=a.sampler)
            return backend.decode_to_pil(latents)[0]
    images = []
    with torch.inference_mode():
        for index, (prompt, seed) in enumerate(zip(prompts, seeds)):
            # One image per prompt from its own generator: any subset or order reproduces it.
            images.append(sample(prompt, torch.Generator(device=DEVICE).manual_seed(seed)).convert("RGB"))
            if a.image_dir:
                images[-1].save(Path(a.image_dir) / image_name(index, seed))
            if index % 50 == 0:
                print(f"[generated] {index + 1}/{len(prompts)}", flush=True)
    return images


def paired_bootstrap(deltas, resamples=10000, seed=20260923):
    """95% percentile interval of the mean paired difference, resampling prompts."""
    deltas = np.asarray(deltas, dtype=np.float64)
    index = np.random.default_rng(seed).integers(0, len(deltas), size=(resamples, len(deltas)))
    return np.quantile(deltas[index].mean(axis=1), [0.025, 0.975])


def compare(candidate, reference):
    a, b = (json.loads(Path(path).read_text(encoding="utf-8")) for path in (candidate, reference))
    if a["prompts"] != b["prompts"] or a["seeds"] != b["seeds"]:
        raise ValueError("a paired comparison needs the same prompts and seeds")
    print(f"==== {a['tag']} minus {b['tag']}  N={len(a['prompts'])}: mean [95% bootstrap CI], win rate ====")
    for name in METRICS:
        if name in a["scores"] and name in b["scores"]:
            delta = np.subtract(a["scores"][name], b["scores"][name])
            low, high = paired_bootstrap(delta)
            print(f"{name:<12}{delta.mean():+9.4f} [{low:+.4f}, {high:+.4f}]  win {np.mean(delta > 0):.2f}")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="stabilityai/stable-diffusion-3.5-medium")
    ap.add_argument("--model_backend", choices=("sd3", "zimage"), default="sd3",
                    help="Z-Image requires an explicit local --model")
    ap.add_argument("--dataset", default=str(ROOT / "dataset" / "drawbench" / "test.txt"))
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--init", default="", help="an initialization (e.g. the TDM EMA .ckpt) instead of a trained ckpt")
    ap.add_argument("--base", action="store_true", help="the base model with no adapter")
    ap.add_argument("--ema", action="store_true", help="the checkpoint's lora_ema/ (the paper reports EMA weights)")
    ap.add_argument("--images", default="", help="score images saved by --image_dir instead of generating")
    ap.add_argument("--compare", nargs=2, metavar=("CANDIDATE", "REFERENCE"),
                    help="paired difference of two --save_json files")
    ap.add_argument("--n", type=int, default=0, help="first n prompts; 0 = all")
    ap.add_argument("--steps", type=int, default=4, help="sampling steps (native: num_inference_steps)")
    ap.add_argument("--shift", type=float, default=3.0)
    ap.add_argument("--sampler", choices=("lcm", "euler", "native"), default="lcm")
    ap.add_argument("--guidance", type=float, default=0.0, help="native sampler only")
    ap.add_argument("--transformer", default="", help="native sampler only: snapshot with transformer/, scheduler/")
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--metrics", default=",".join(METRICS))
    ap.add_argument("--image_dir", default="", help="optional directory for the generated PNGs")
    ap.add_argument("--save_json", default="", help="optional per-prompt scores")
    a = ap.parse_args(argv)
    a.metrics = a.metrics.split(",")
    if not set(a.metrics) <= set(METRICS):
        ap.error(f"--metrics must be a subset of {','.join(METRICS)}")
    if a.compare or a.images:
        if a.ckpt or a.init or a.base:
            ap.error("--compare and --images take no model")
        return a
    if bool(a.ckpt) + bool(a.init) + a.base != 1:
        ap.error("pass exactly one of --ckpt / --init / --base")
    if a.model_backend == "zimage" and a.model == ap.get_default("model"):
        ap.error("--model_backend zimage requires an explicit Z-Image --model")
    if a.sampler == "native" and (a.model_backend != "zimage" or a.ckpt):
        ap.error("--sampler native samples the Z-Image references (--base or --init) only")
    if a.sampler != "native" and (a.guidance or a.transformer):
        ap.error("--guidance and --transformer apply to --sampler native only")
    if a.steps < 1 or a.shift <= 0 or a.n < 0:
        ap.error("--steps and --shift must be positive, --n nonnegative")
    return a


def main(argv=None):
    a = parse_args(argv)
    if a.compare:
        compare(*a.compare)
        return
    prompts = drawbench_prompts(a.dataset, a.n)
    seeds = [a.seed + index for index in range(len(prompts))]
    if a.images:
        images = [open_rgb(Path(a.images) / image_name(i, seed)) for i, seed in enumerate(seeds)]
        tag, setting = Path(a.images).name, {"images": str(Path(a.images).resolve())}
    else:
        if a.image_dir:
            Path(a.image_dir).mkdir(parents=True, exist_ok=True)
        tag = (os.path.basename(a.ckpt or a.init) or "base") + ("+ema" if a.ckpt and a.ema else "")
        setting = {"model_backend": a.model_backend, "model": a.model, "weights": a.ckpt or a.init or "base",
                   "ema": a.ema, "sampler": a.sampler, "steps": a.steps, "resolution": a.res,
                   **({"guidance_scale": a.guidance, "transformer": a.transformer} if a.sampler == "native"
                      else {"shift": a.shift, "guidance_scale": 1.0})}
        print(f"[sampling] {json.dumps(setting, sort_keys=True)}", flush=True)
        images = generate(a, prompts, seeds)
        gc.collect()
        torch.cuda.empty_cache()
    scores = score_images(images, prompts, a.metrics)
    print(f"==== DrawBench {tag}  N={len(prompts)}, mean +/- std ====")
    for name, values in scores.items():
        print(f"{name:<12}{np.mean(values):9.4f} +/- {np.std(values, ddof=1) if len(values) > 1 else 0.0:.4f}")
    if a.save_json:
        Path(a.save_json).resolve().parent.mkdir(parents=True, exist_ok=True)
        Path(a.save_json).write_text(json.dumps(
            {"tag": tag, **setting, "dataset": str(Path(a.dataset).resolve()), "seed": a.seed,
             "prompts": prompts, "seeds": seeds, "means": {k: float(np.mean(v)) for k, v in scores.items()},
             "scores": scores}, indent=1), encoding="utf-8")
        print(f"[eval] per-prompt scores saved to {a.save_json}", flush=True)


if __name__ == "__main__":
    main()
