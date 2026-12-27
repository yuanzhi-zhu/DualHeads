# -*- coding: utf-8 -*-
"""Best-of-N teacher pool: SD3.5-M samples per prompt, scored by the training reward.

Shard i holds the draws for prompt i of --prompts:

    shard_{i:05d}.pt = {"latents": (N,16,64,64) fp16, "prompt": str, "R": (N,) float32, "meta": dict}

the layout read by dualheads.util.load_paired_pool (discriminator references: best R per prompt)
and tools/pretrain_reward_head.py. R is scores["avg"] of the --reward_fn scorer, the trainer's
reward API, on the stored fp16 latent decoded by an FP32 VAE. The teacher (no LoRA) samples in
BF16 at --steps/--cfg/--res. meta records the reward identity, the model identity and, per pass,
the scheduler, CFG, steps and generator seeds.

Noise: one CUDA generator per forward batch of --batch draws, seeded seed + 1000*s + k (k = index
of the batch's first draw among this pass's draws); with --per_image_seeds one generator per draw,
seeded seed + n*s + j for draw j of n. s is the prompt index i, or i mod --seed_period.

Shards are written atomically. Existing shards are skipped, so ranged jobs (--lo/--hi) can run in
parallel on one --out and be resubmitted.

Top-up (--topup_below T): every shard whose best R over its first --per_prompt draws is below T
gets --extra new draws appended. s is the shard's rank among the selected shards of the whole
pool, so seeds do not depend on --lo/--hi, and a topped-up shard is never selected twice.

Paper recipes (SD3.5-M teacher, 20 steps, CFG 4.5, 512 px, 8 draws per prompt):

  # OCR, pass 1: DPM-Solver++; prompts i, i+1250, i+2500, i+3750 share noise
  python tools/build_teacher_pool.py --prompts dataset/ocr/train5k.txt --reward_fn ocr \\
      --scheduler dpm --seed 8000 --seed_period 1250 --out data/teacher_pool_ocr5k
  # OCR, top-up: +24 Euler draws for each prompt without a draw at R >= 0.999
  python tools/build_teacher_pool.py --prompts dataset/ocr/train5k.txt --reward_fn ocr \\
      --scheduler euler --seed 910000 --topup_below 0.999 --extra 24 --out data/teacher_pool_ocr5k
  # GenEval, 10k prompts = train5k + train5k_b; each half reuses seed indices 0..4999
  python tools/build_teacher_pool.py --prompts dataset/geneval/train10k_metadata.jsonl \\
      --reward_fn geneval --scheduler euler --seed 1234 --per_image_seeds --seed_period 5000 \\
      --out data/teacher_pool_geneval10k

Each command accepts --lo/--hi to split prompts over jobs (one GPU each).
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dualheads.metadata import validate_model_metadata
from dualheads.rewards import (create_reward_scorer, load_prompt_records, parse_reward_config,
                               reward_metadata, validate_reward_head_metadata)

# DPM-Solver++ (2nd order, midpoint) on shift-3 flow sigmas. Equals the Sana-1600M scheduler
# config, whose remaining values are the diffusers defaults.
DPM_CONFIG = dict(algorithm_type="dpmsolver++", solver_order=2, solver_type="midpoint",
                  prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=3.0,
                  lower_order_final=True, final_sigmas_type="zero", timestep_spacing="linspace",
                  num_train_timesteps=1000)
BATCH_SEED_STRIDE = 1000


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--prompts", required=True, help=".txt or .jsonl; shard i = prompt i")
    ap.add_argument("--out", required=True, help="pool directory")
    ap.add_argument("--reward_fn", type=parse_reward_config, default=parse_reward_config("ocr"),
                    help="reward name or JSON weights; R = scores['avg']")
    ap.add_argument("--model", default="stabilityai/stable-diffusion-3.5-medium")
    ap.add_argument("--lo", type=int, default=0)
    ap.add_argument("--hi", type=int, default=None, help="exclusive; default all prompts")
    ap.add_argument("--per_prompt", type=int, default=8, help="pass-1 draws per prompt")
    ap.add_argument("--batch", type=int, default=8, help="draws per forward (one prompt)")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--cfg", type=float, default=4.5)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--scheduler", choices=("euler", "dpm"), default="euler",
                    help="euler: SD3.5 FlowMatchEuler (shift 3); dpm: DPM-Solver++ 2M")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed_period", type=int, default=0, help="seed index = prompt index mod this; 0 = no wrap")
    ap.add_argument("--per_image_seeds", action="store_true", help="one generator per draw")
    ap.add_argument("--topup_below", type=float, default=None,
                    help="top-up mode: shards whose best pass-1 R is below this get --extra draws")
    ap.add_argument("--extra", type=int, default=24, help="top-up draws per selected shard")
    a = ap.parse_args(argv)
    for name in ("per_prompt", "batch", "steps", "extra"):
        if getattr(a, name) <= 0:
            ap.error(f"--{name} must be positive")
    if a.lo < 0 or a.seed_period < 0:
        ap.error("--lo and --seed_period cannot be negative")
    draws = a.extra if a.topup_below is not None else a.per_prompt
    if not a.per_image_seeds and draws > BATCH_SEED_STRIDE:
        ap.error(f"more than {BATCH_SEED_STRIDE} draws per prompt would reuse other prompts' seeds")
    return a


def draw_plan(seed, s, n, batch, per_image):
    """[(generator seeds, draw count)] per forward batch for n draws at seed index s."""
    plan = []
    for k in range(0, n, batch):
        m = min(batch, n - k)
        seeds = [seed + n * s + k + j for j in range(m)] if per_image else [seed + BATCH_SEED_STRIDE * s + k]
        plan.append((seeds, m))
    return plan


def draw(record, plan, generate, score):
    """Sample and score one prompt's draws; R is the score of the stored fp16 latent."""
    latents, rewards = [], []
    for seeds, m in plan:
        x = generate(record["prompt"], seeds, m).to(torch.float16)
        r = torch.as_tensor(score(x, record["prompt"], record["metadata"]), dtype=torch.float32)
        latents.append(x.cpu())
        rewards.append(r.reshape(m).cpu())
    return torch.cat(latents), torch.cat(rewards)


def pass_meta(a, plan):
    return {"scheduler": a.scheduler, "steps": a.steps, "cfg": a.cfg, "draws": sum(m for _, m in plan),
            "per_image_seeds": a.per_image_seeds, "generator_seeds": [x for seeds, _ in plan for x in seeds]}


def shard_path(out, i):
    return Path(out) / f"shard_{i:05d}.pt"


def save_shard(path, shard):
    """Atomic: a shard on disk is always complete. Temporaries do not match shard_*.pt."""
    fd, tmp = tempfile.mkstemp(prefix=".shard_", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(shard, stream)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def load_shard(path, record, a, meta):
    """Load a shard that must belong to this prompt, reward and model."""
    d = torch.load(path, map_location="cpu", mmap=True)
    if d["prompt"] != record["prompt"]:
        raise ValueError(f"{path}: prompt {d['prompt']!r} != {record['prompt']!r}; wrong --prompts or --out")
    validate_reward_head_metadata(d.get("meta", {}), a.reward_fn)       # unlabelled shards are OCR
    if "model_identity" in meta:
        validate_model_metadata(d.get("meta", {}), meta["model_identity"], source=str(path), kind="pool")
    return d


def build(out, records, lo, hi, a, generate, score, meta):
    """Pass 1: --per_prompt draws for every prompt in [lo, hi) without a shard."""
    done = 0
    for i in range(lo, hi):
        path = shard_path(out, i)
        if path.exists():
            try:
                d = load_shard(path, records[i], a, meta)
            except (RuntimeError, EOFError):     # truncated by a non-atomic writer: redraw
                d = None
            if d is not None:
                if d["R"].numel() < a.per_prompt:
                    raise ValueError(f"{path}: {d['R'].numel()} draws < --per_prompt {a.per_prompt}")
                continue
        plan = draw_plan(a.seed, i % a.seed_period if a.seed_period else i, a.per_prompt, a.batch,
                         a.per_image_seeds)
        lat, R = draw(records[i], plan, generate, score)
        save_shard(path, {"latents": lat, "prompt": records[i]["prompt"], "R": R,
                          "meta": {**meta, "passes": [pass_meta(a, plan)]}})
        done += 1
        if done % 25 == 1:
            print(f"[pool] shard {i} best R {R.max():.3f} mean {R.mean():.3f} ({done} new)", flush=True)
    print(f"[pool] prompts {lo}..{hi}: {done} new shards in {out}", flush=True)


def topup_selection(out, n_prompts, per_prompt, below):
    """Indices of shards whose best R over the first per_prompt draws is below `below`."""
    paths = sorted(Path(out).glob("shard_*.pt"))
    if sorted(int(p.stem[6:]) for p in paths) != list(range(n_prompts)):
        raise ValueError(f"top-up needs a complete pass 1: {len(paths)}/{n_prompts} shards in {out}")
    return [int(p.stem[6:]) for p in paths
            if float(torch.load(p, map_location="cpu", mmap=True)["R"][:per_prompt].max()) < below]


def topup(out, records, lo, hi, a, generate, score, meta):
    """Append --extra draws to each selected shard in [lo, hi) that has only its pass-1 draws."""
    selected = topup_selection(out, len(records), a.per_prompt, a.topup_below)
    print(f"[topup] {len(selected)}/{len(records)} shards have best R < {a.topup_below}", flush=True)
    done = 0
    for rank, i in enumerate(selected):
        if not lo <= i < hi:
            continue
        path = shard_path(out, i)
        d = load_shard(path, records[i], a, meta)
        n = d["R"].numel()
        if n == a.per_prompt + a.extra:
            continue
        if n != a.per_prompt:
            raise ValueError(f"{path}: {n} draws, expected {a.per_prompt} or {a.per_prompt + a.extra}")
        plan = draw_plan(a.seed, rank, a.extra, a.batch, a.per_image_seeds)
        lat, R = draw(records[i], plan, generate, score)
        old = d.get("meta", {})
        save_shard(path, {"latents": torch.cat([d["latents"].to(torch.float16), lat]),
                          "prompt": d["prompt"], "R": torch.cat([d["R"].float(), R]),
                          "meta": {**old, **meta,
                                   "passes": (old.get("passes") or [{"draws": n}]) + [pass_meta(a, plan)]}})
        done += 1
        if done % 25 == 1:
            print(f"[topup] shard {i} best R {d['R'].max():.3f} -> {R.max():.3f} ({done} new)", flush=True)
    print(f"[topup] prompts {lo}..{hi}: {done} shards topped up", flush=True)


def load_teacher(model, scheduler, device):
    from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, StableDiffusion3Pipeline

    # BF16 teacher from the 16-bit release weights; the scoring VAE in FP32, as in the trainer.
    vae = AutoencoderKL.from_pretrained(model, subfolder="vae", torch_dtype=torch.float32)
    pipe = StableDiffusion3Pipeline.from_pretrained(model, variant="fp16", torch_dtype=torch.bfloat16, vae=vae)
    if scheduler == "dpm":
        pipe.scheduler = DPMSolverMultistepScheduler(**DPM_CONFIG)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


def main(argv=None):
    a = parse_args(argv)
    from dualheads.backends import SD3Backend

    records = load_prompt_records(a.prompts)
    hi = len(records) if a.hi is None else min(a.hi, len(records))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    pipe = load_teacher(a.model, a.scheduler, dev)
    backend = SD3Backend(pipe, a.model, dev)
    scorer = create_reward_scorer(a.reward_fn, dev).initialize()
    meta = {**reward_metadata(a.reward_fn), "model_identity": backend.identity(),
            "source": "teacher", "res": a.res}

    def generate(prompt, seeds, m):
        gens = [torch.Generator(dev).manual_seed(x) for x in seeds]
        return pipe([prompt] * m, num_inference_steps=a.steps, guidance_scale=a.cfg, height=a.res,
                    width=a.res, output_type="latent",
                    generator=gens if a.per_image_seeds else gens[0]).images

    def score(latents, prompt, metadata):
        images = backend.decode_to_pil(latents)
        return scorer.score(images, [prompt] * len(images), [metadata] * len(images))["avg"]

    with torch.no_grad():
        (build if a.topup_below is None else topup)(out, records, a.lo, hi, a, generate, score, meta)


if __name__ == "__main__":
    main()
