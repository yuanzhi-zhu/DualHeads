# -*- coding: utf-8 -*-
"""Multi-GPU trainer for reward-tilted few-step distillation: the group is split across ranks.

WHAT IS DISTRIBUTED. --group is images per sampled prompt occurrence. By default that group is
split across every rank. With --local_batch_size, a prompt's group
is split across group//local_batch_size consecutive ranks, while the remaining ranks run other
prompts in the same slot. Slices are rejoined on the sample axis (all_gather dim=1), and the
stat tracker merges equal full prompt strings across the cycle before computing advantages.
--batches_per_epoch is the number of sampling slots per cycle on every rank. A slot contains
world_size//(group//local_batch_size) prompt groups when --local_batch_size is set, so a cycle
can cover more prompt occurrences without changing the rank-local (group, pass) cadence.

This uses deterministic k-repeat prompt slots with contiguous rank assignments at every world
size; it does not apply upstream sample-level shuffling. The default --local_batch_size=0 uses
the all-ranks-per-prompt layout.

HOW IT SYNCHRONISES. There is no DistributedDataParallel. Gradients are averaged explicitly by
average_gradients() immediately before each of the THREE optimizer steps -- opt_g over the LoRA,
opt_d over the discriminator head, opt_v over the value head. The head optimizers share a
conditioner whose gradients are synchronized once. Head passes use requires_grad_ toggling and
tf.disable_adapter() on the shared backbone. DDP
assumes one wrapped module whose parameters all participate in every backward, which none of
that satisfies; a presence-vector collective instead distinguishes a globally unused parameter
(left as None, so AdamW does not decay it) from one used only on some ranks (averaged with a
zero contribution where coverage skipped its branch).

TWO INVARIANTS A FUTURE EDIT MUST NOT BREAK.
  1. GROUP-LEVEL SCALARS COME FROM SHARED STREAMS. Slot prompt IDs are derived identically on
     every rank; the shared CPU generator supplies the backsim timestep si. All ranks must draw
     from the shared generator the same number of times in the same order -- guaranteed today
     because every rank uses the same loop bounds, gstep advances in lockstep, and
     average_gradients' return value is itself a collective. Everything rank-local (rollout
     noise, renoise, sig_d, sig_g) is per-sample and must stay that way.
  2. EVERY COLLECTIVE MUST BE REACHED BY EVERY RANK. No dist.* call may sit inside a rank-gated
     block; only pure side effects (checkpoint writes, wandb, prints) are gated on
     rank 0.
Violating either produces plausible numbers rather than an error: a desynced prompt stream
splices images of different prompts into one "group", and an unreached collective hangs.

world_size == 1 uses the same prompt-slot sampler and the default torch RNG for sample and
timestep draws. Distributed ranks use separate sample streams and a shared timestep stream.
"""
import argparse
from contextlib import contextmanager
import glob
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist

from flow_grpo.ema import EMAModuleWrapper
from flow_grpo.stat_tracking import PerPromptStatTracker

from . import util as U
from .backends import create_backend
from .metadata import validate_model_metadata
from .rewards import (create_reward_scorer, load_prompt_records, parse_reward_config,
                      reward_metadata, validate_reward_head_metadata)


DIFFNFT_ADV_CLIP = 2.5   # default advantage clip C; override per run with --reward_adv_clip
DIFFNFT_EPS = 1e-4
# Staged schedules may change these on resume (the GenEval run raises reward_weight 25 -> 50 at step 1840).
RESUME_MAY_CHANGE = {"reward_weight"}


def _resolve_resume_dir(path):
    """A checkpoint-N directory, or a run directory whose newest checkpoint-N is used."""
    if not path:
        return None
    if os.path.isfile(os.path.join(path, "trainer_state.pt")):
        return path
    found = glob.glob(os.path.join(path, "checkpoints", "checkpoint-*", "trainer_state.pt"))
    if not found:
        raise FileNotFoundError(f"{path}: no trainer_state.pt here or under checkpoints/checkpoint-N")
    return os.path.dirname(max(found, key=lambda f: int(f.split("checkpoint-")[-1].split(os.sep)[0])))


def _rng_state(sample_cuda_rng, prompt_rng, dev):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(dev),
        "sample_cuda": None if sample_cuda_rng is None else sample_cuda_rng.get_state(),
        "prompt_cpu": None if prompt_rng is None else prompt_rng.get_state(),
    }


def _restore_rng_state(state, sample_cuda_rng, prompt_rng, dev):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state(state["torch_cuda"], device=dev)
    if sample_cuda_rng is not None:
        sample_cuda_rng.set_state(state["sample_cuda"])
    if prompt_rng is not None:
        prompt_rng.set_state(state["prompt_cpu"])


def setup_distributed():
    """Initialize torchrun's NCCL process group, or return a single-process fallback."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size == 1:
        return rank, world_size, local_rank, torch.device("cuda"), False
    if not 0 <= local_rank < torch.cuda.device_count():
        raise RuntimeError(f"LOCAL_RANK={local_rank} is outside the {torch.cuda.device_count()} visible GPUs")
    torch.cuda.set_device(local_rank)
    # Bind the group to this rank's device. set_device alone leaves the rank-to-device mapping
    # implicit, and torch then warns that barrier() will guess from the current device -- which
    # is right only while nothing changes it, and a wrong guess hangs the collective rather than
    # erroring. Passing device_id makes the binding explicit and eager.
    dist.init_process_group(backend="nccl", init_method="env://",
                            device_id=torch.device("cuda", local_rank))
    return rank, world_size, local_rank, torch.device("cuda", local_rank), True


@torch.no_grad()
def broadcast_parameters(parameters, distributed):
    """Give every rank rank 0's trainable initialization."""
    if not distributed:
        return
    for p in list(dict.fromkeys(parameters)):
        dist.broadcast(p, src=0)


@torch.no_grad()
def average_gradients(parameters, world_size, distributed, bucket_mb=25):
    """Average existing gradients, treating a rank-local missing gradient as zero.

    A single presence-vector collective first distinguishes a globally unused parameter from
    one used only on some ranks. The former stays ``None`` (so AdamW does not decay it); the
    latter participates with a zero contribution on ranks where coverage skipped its branch.
    """
    parameters = list(dict.fromkeys(parameters))
    if not distributed:
        return any(p.grad is not None for p in parameters)
    if not parameters:
        return False

    present = torch.tensor([p.grad is not None for p in parameters], device=parameters[0].device, dtype=torch.int32)
    dist.all_reduce(present, op=dist.ReduceOp.MAX)
    active = [p for p, used in zip(parameters, present.tolist()) if used]
    if not active:
        return False

    # Keep temporary communication buffers bounded for the large head gradients.
    # Buckets are also separated by dtype so concatenation is well-defined.
    cap_bytes = bucket_mb * 1024 * 1024
    bucket = []
    bucket_bytes = 0
    bucket_dtype = None

    def flush():
        nonlocal bucket, bucket_bytes, bucket_dtype
        if not bucket:
            return
        flat = torch.cat([p.grad.reshape(-1) for p in bucket])
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat.div_(world_size)
        offset = 0
        for p in bucket:
            n = p.numel()
            p.grad.copy_(flat[offset:offset + n].view_as(p))
            offset += n
        bucket = []
        bucket_bytes = 0
        bucket_dtype = None

    for p in active:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        nbytes = p.numel() * p.element_size()
        if bucket and (p.dtype != bucket_dtype or bucket_bytes + nbytes > cap_bytes):
            flush()
        bucket.append(p)
        bucket_bytes += nbytes
        bucket_dtype = p.dtype
    flush()
    return True


def gather_equal_tensor(tensor, world_size, distributed, dim=0):
    """Concatenate the same-shaped tensor from every rank in rank order along ``dim``.

    dim=1 is what reassembles split groups: ranks hold contiguous slices of prompt groups, so the
    sample axis is what has to be joined before reshaping into (slot, prompt, group).
    """
    if not distributed:
        return tensor
    gathered = [torch.empty_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered, tensor.contiguous())
    return torch.cat(gathered, dim=dim)


def k_repeat_slot_prompts(num_prompts, prompts_per_slot, seed):
    """Return distinct prompt IDs for one deterministic distributed sampling slot."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randperm(num_prompts, generator=generator)[:prompts_per_slot].tolist()


# A pool-gated meter can be present on one rank and absent on another once ranks hold different
# prompts. Distributed logging must therefore reduce this fixed vector on every rank.
METER_KEYS = ("dh_disc_loss", "dh_gan_g", "reward_g", "reward_head_bce", "reward_head_prob", "reward_head_rank", "sft_loss")


def configure_schedule(a, world_size):
    """Derive rank-local accumulation from a rollout-cycle configuration."""
    if world_size < 1:
        raise ValueError(f"world_size must be positive, got {world_size}")
    a.world_size = world_size
    a.local_group = a.local_batch_size or a.group // world_size
    if a.local_group < 1 or a.group % a.local_group:
        raise ValueError(f"--group={a.group} must be a positive multiple of the images per rank "
                         f"({a.local_group}: --local_batch_size, or --group//world_size when unset)")
    a.ranks_per_prompt = a.group // a.local_group
    if world_size % a.ranks_per_prompt:
        raise ValueError(f"--group={a.group} spans {a.ranks_per_prompt} ranks at {a.local_group} "
                         f"images per rank, which must divide world_size={world_size}")
    a.prompts_per_slot = world_size // a.ranks_per_prompt
    # local_group == 1 is legal: the advantage needs --group >= 2 GLOBALLY (asserted in
    # train()), and the group is rejoined on the sample axis before any statistic. One image
    # per rank only means a batch-1 forward, which is inefficient, not wrong.
    if a.batches_per_epoch < 1:
        raise ValueError(f"--batches_per_epoch must be positive, got {a.batches_per_epoch}")
    a.prompts_per_cycle = a.batches_per_epoch * a.prompts_per_slot
    # --micro_batch caps the rank-local slice.
    a.forward_width = min(a.micro_batch or a.local_group, a.local_group)
    if a.local_group % a.forward_width:
        raise ValueError(f"--micro_batch={a.micro_batch} must divide the rank-local slice "
                         f"({a.local_group} images)")
    a.pieces_per_slice = a.local_group // a.forward_width
    global_microbatches = a.prompts_per_cycle * a.passes_per_batch
    local_microbatches = a.batches_per_epoch * a.passes_per_batch
    for name, steps in (("gradient_steps_per_epoch", a.gradient_steps_per_epoch),
                        ("head_gradient_steps_per_epoch", a.head_gradient_steps_per_epoch)):
        if not 1 <= steps <= local_microbatches:
            raise ValueError(f"{name}={steps} must be in [1, {local_microbatches}]")
        if local_microbatches % steps:
            raise ValueError(f"{name}={steps} must divide {local_microbatches} "
                             "local microbatches per cycle exactly")
    a.accum = local_microbatches // a.gradient_steps_per_epoch
    a.head_accum = local_microbatches // a.head_gradient_steps_per_epoch
    a.head_div = a.head_accum * a.pieces_per_slice
    a.gen_div = a.accum * a.pieces_per_slice
    a.head_step_order = "heads_phase_then_generator_phase"
    return global_microbatches, local_microbatches


def _prompt_advantages(rewards, prompts, stat_tracker, metrics=None):
    """Compute one cycle's advantages and optional diagnostics from the same groups."""
    # Row-major labels follow the gathered samples, including repeated prompt occurrences.
    sample_prompts = np.repeat(prompts, rewards.shape[1])
    sample_rewards = rewards.detach().float().cpu().numpy().reshape(-1)
    try:
        advantage = stat_tracker.update(sample_prompts, sample_rewards, type="grpo")
        if metrics is not None:
            std = np.array([values.std() for values in stat_tracker.stats.values()])
            per_prompt, seen = stat_tracker.get_stats()
            metrics.update({"reward_group_std_mean": float(std.mean()),
                            "reward_zero_group_frac": float((std <= DIFFNFT_EPS).mean()),
                            "reward_unique_prompts": len(stat_tracker.stats),
                            "reward_samples_per_prompt_mean": per_prompt,
                            "reward_seen_prompts": seen})
        return advantage
    finally:
        stat_tracker.clear()


def diffnft_optimality_targets(rewards, std_mode="global", adv_clip=DIFFNFT_ADV_CLIP,
                              *, prompts=None, stat_tracker=None, metrics=None):
    """Per-prompt advantages as BCE targets for one rollout cycle: rows are prompt
    occurrences, columns the ranks' gathered samples, and equal prompt strings share
    statistics. Omitting ``prompts``/``stat_tracker`` builds per-row defaults; ``metrics``
    receives this cycle's prompt statistics before the tracker is cleared.
    """
    if rewards.ndim != 2 or rewards.shape[0] == 0 or rewards.shape[1] < 2:
        raise ValueError("rewards must have shape (num_groups, group_size>=2)")
    if std_mode not in ("global", "per_prompt"):
        raise ValueError(f"reward std mode must be global or per_prompt, got {std_mode!r}")
    prompts = [str(i) for i in range(rewards.shape[0])] if prompts is None else prompts
    global_std = std_mode == "global"
    if stat_tracker is None:
        stat_tracker = PerPromptStatTracker(global_std=global_std)
    advantage = torch.as_tensor(_prompt_advantages(rewards, prompts, stat_tracker, metrics),
                                device=rewards.device, dtype=torch.float32).reshape(rewards.shape)
    return (0.5 + 0.5 * (advantage / adv_clip).clamp(-1, 1)).detach()


def reward_bce_head_loss(logits, targets, beta=1.0):
    targets = targets[:, None, None, None].expand_as(logits)
    return torch.nn.functional.binary_cross_entropy_with_logits(beta * logits.float(), targets.detach().float()) / beta


def generator_logit_loss(logits, loss_type="non_saturating"):
    """Elementwise generator loss; reduce patches before applying per-image GAN weights."""
    logits = logits.float()
    if loss_type == "JS":
        return torch.nn.functional.logsigmoid(-logits)
    if loss_type == "non_saturating":
        return torch.nn.functional.softplus(-logits)
    if loss_type == "KL":
        return -logits
    raise ValueError(f"unknown generator loss type: {loss_type!r}")


def reward_generator_loss(logits, beta=1.0, loss_type="non_saturating"):
    return generator_logit_loss(beta * logits.float(), loss_type).mean() / beta


def pair_rank_acc(logit, reward):
    """Within-prompt pairwise ranking accuracy between head output and measured reward.

    0.5 = chance, 1.0 = a perfect ranker. Both inputs are (groups, samples). Pairs tied in the
    measured reward carry no ordering information and are dropped, so an all-tied group returns
    nan -- callers skip those rather than scoring them as chance.
    """
    dl = logit.unsqueeze(2) - logit.unsqueeze(1)
    dr = reward.unsqueeze(2) - reward.unsqueeze(1)
    mask = dr.abs() > 1e-6
    total = int(mask.sum())
    if total == 0:
        return float("nan")
    return float((((dl > 0) == (dr > 0)) & mask).sum()) / total


def load_reward_head(heads, path, std_mode, adv_clip, reward_fn=None, reward_beta=1.0,
                     *, model_identity=None):
    """Restore the reward head, and its conditioner, from a heads.pt written by this trainer.

    Only the reward side. Fit one offline with tools/pretrain_reward_head.py.
    Return the loaded state so a full resume can also restore the discriminator without rereading.
    """
    sd = torch.load(path, map_location="cpu")
    meta = sd.get("meta", {})
    validate_model_metadata(meta, model_identity or {"model_backend": "sd3"}, source=path, kind="head")
    if reward_fn is not None:
        validate_reward_head_metadata(meta, reward_fn)
    saved_beta = meta.get("reward_beta", 1.0)
    if saved_beta != reward_beta:
        raise ValueError(f"{path}: reward_beta mismatch: checkpoint has {saved_beta:g}, "
                         f"requested {reward_beta:g}; use matching beta or fresh heads")
    if meta.get("reward_head_output") != "patch":
        raise ValueError(f"{path}: need a patch reward head, got "
                         f"{meta.get('reward_head_output')!r}")
    heads.t_embed.load_state_dict(sd["t_embed"])
    heads.pooled_proj.load_state_dict(sd["pooled_proj"])
    heads.value_heads.load_state_dict(sd["value"])
    print(f"[heads] init conditioner+reward from {path}", flush=True)
    # A normalisation mismatch is trainable but it is a provenance difference, so say so rather
    # than overriding silently. An absent key means the file predates it -- nothing to report.
    for key, now in (("reward_std_mode", std_mode), ("reward_adv_clip", adv_clip)):
        if meta.get(key, now) != now:
            print(f"[heads] WARNING loaded heads were fitted with {key}={meta[key]}, "
                  f"this run uses {now}", flush=True)
    return sd


def split_training_batch(batch, width, backend):
    """Split local samples and their model conditions; keep global rewards whole."""
    n = batch["x0"].shape[0]
    if width >= n:
        return [dict(batch)]
    parts = []
    for start in range(0, n, width):
        stop = start + width
        part = {key: (value[start:stop] if torch.is_tensor(value)
                     and key not in {"R_full", "pe", "pooled"} else value)
                for key, value in batch.items()}
        part["pe"], part["pooled"] = backend.slice_condition(batch["pe"], batch["pooled"], start, stop)
        parts.append(part)
    return parts


@contextmanager
def hpsv3_rollout_device(enabled, device):
    """Keep the frozen HPSv3 scorer on GPU only during a complete rollout cycle."""
    if not enabled:
        yield
        return
    from flow_grpo.rewards import _get_hpsv3_scorer
    scorer = _get_hpsv3_scorer()
    try:
        scorer._move_to(device)
        yield
    finally:
        # Scores are already detached CPU tensors. Release scorer allocations
        # before retaining the generator and teacher-feature autograd graphs.
        scorer._move_to("cpu")
        torch.cuda.empty_cache()


def positive_float(value):
    value = float(value)
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError(f"must be finite and positive, got {value}")
    return value


def build_parser():
    """Defaults are the paper's training recipe; a --config JSON overrides them per experiment."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="", help="JSON of argument defaults, e.g. configs/sd35_ocr.json; "
                    "command-line flags override it")
    # model and data
    ap.add_argument("--model", default="stabilityai/stable-diffusion-3.5-medium")
    ap.add_argument("--model_backend", choices=("sd3", "zimage"), default="sd3")
    ap.add_argument("--init", default="", help="student LoRA to start from: the TDM EMA .ckpt, a diffusers "
                    ".safetensors LoRA, or the official Z-Image TDM-R1 EMA; '' = zero-delta LoRA on --model")
    ap.add_argument("--dataset", help="prompt .txt (one per line) or .jsonl with prompt and metadata")
    ap.add_argument("--out", help="run directory: args.json, checkpoints/, samples/")
    ap.add_argument("--resume", default="", help="checkpoint-N directory, or a run directory (latest "
                    "checkpoint); restores LoRA, heads, optimizers, EMA, step count and RNG state")
    ap.add_argument("--seed", type=int, default=42)
    # rollout
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--shift", type=float, default=3.0)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--group", type=int, default=24, help="images per prompt; advantages are computed "
                    "within each prompt across the whole cycle")
    ap.add_argument("--local_batch_size", type=int, default=0, help="images per rank per slot; 0 = "
                    "group//world_size, every rank on the same prompt")
    ap.add_argument("--micro_batch", type=int, default=8, help="cap on images per training forward; "
                    "does not change any optimizer step")
    ap.add_argument("--batches_per_epoch", type=int, default=48, help="prompt slots per cycle on each rank")
    # schedule
    ap.add_argument("--passes_per_batch", type=int, default=2, help="renoise draws per rollout batch")
    ap.add_argument("--gradient_steps_per_epoch", type=int, default=4, help="generator updates per cycle")
    ap.add_argument("--head_gradient_steps_per_epoch", type=int, default=16, help="head updates per cycle")
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--lr_d", type=float, default=1e-4)
    ap.add_argument("--lr_v", type=float, default=1e-4)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--max_steps", type=int, default=10 ** 9, help="generator updates; default = until stopped")
    ap.add_argument("--ema_decay", type=float, default=0.99, help="generator LoRA EMA, saved as lora_ema/; 0 = off")
    ap.add_argument("--save_freq", type=int, default=40)
    ap.add_argument("--ema_save_every", type=int, default=40, help="per-checkpoint lora_ema/ every N steps; "
                    "lora_ema_latest/ is refreshed at every save")
    ap.add_argument("--save_images_every", type=int, default=200, help="write rollout images every N steps; 0 = off")
    ap.add_argument("--save_images_per_group", type=int, default=8)
    ap.add_argument("--save_images_prompts", type=int, default=2)
    # discriminator: paired reference pool
    ap.add_argument("--pool", default="", help="reference pool directory; '' disables the discriminator")
    ap.add_argument("--pool_r_min", type=float, default=0.0, help="drop prompts whose best reference "
                    "scores below this; they get no discriminator loss")
    ap.add_argument("--gan_weight", type=float, default=0.5)
    # reward head
    ap.add_argument("--reward_fn", type=parse_reward_config, default=parse_reward_config(None),
                    help="reward name or JSON weights, e.g. '{\"ocr\": 1.0}'; the reward head learns the weighted sum")
    ap.add_argument("--reward_weight", type=float, default=1.0)
    ap.add_argument("--reward_batch_size", type=int, default=0, help="images per reward call; 0 = rank-local group")
    ap.add_argument("--reward_std_mode", default="global", choices=["global", "per_prompt"],
                    help="divide prompt-centered rewards by the cycle's std or each prompt's std")
    ap.add_argument("--reward_adv_clip", type=float, default=DIFFNFT_ADV_CLIP,
                    help="advantage C at which the head's BCE target saturates to 0/1")
    ap.add_argument("--reward_beta", type=positive_float, default=1.0, help="inverse temperature of the reward-head logits")
    ap.add_argument("--generator_loss_type", default="non_saturating", choices=["JS", "non_saturating", "KL"],
                    help="generator loss on both heads' logits u: JS = logsigmoid(-u), "
                         "non_saturating = softplus(-u), KL = -u; heads always train with BCE")
    ap.add_argument("--head_sig_lo", type=float, default=0.25, help="noise range at which the heads read latents")
    ap.add_argument("--head_sig_hi", type=float, default=0.98)
    ap.add_argument("--init_heads", default="", help="heads.pt from tools/pretrain_reward_head.py: restores "
                    "the reward head and the shared conditioner; the discriminator always starts fresh")
    ap.add_argument("--hpsv3_cpu_offload", action="store_true",
                    help="single HPSv3 reward: keep the scorer on CPU outside rollouts")
    # controls (paper appendix)
    ap.add_argument("--freeze_reward_head", action="store_true",
                    help="use --init_heads as a fixed reward model: no reward-head or conditioner updates")
    ap.add_argument("--pool_pick", choices=("best", "random"), default="best",
                    help="per-prompt reference: highest-reward draw, or a seeded random draw (uncurated pool)")
    ap.add_argument("--sft_weight", type=float, default=0.0,
                    help="SFT control: regress the student's x-prediction from the noised reference onto "
                         "it; needs --pool, --reward_weight 0 and --gan_weight 0")
    ap.add_argument("--profile", action="store_true",
                    help="log synchronised wall time and peak memory per phase")
    return ap


def parse_args(argv=None):
    ap = build_parser()
    pre, _ = ap.parse_known_args(argv)
    if pre.config:
        with open(pre.config) as f:
            config = json.load(f)
        unknown = set(config) - {action.dest for action in ap._actions}
        if unknown:
            raise ValueError(f"{pre.config}: unknown keys {sorted(unknown)}")
        ap.set_defaults(**config)
    a = ap.parse_args(argv)
    if not a.dataset or not a.out:
        ap.error("--dataset and --out are required")
    return a


def train(a, rank, world_size, dev, distributed):
    is_main = rank == 0
    backend_name = a.model_backend
    use_sft = a.sft_weight > 0
    if use_sft and not (a.pool and a.reward_weight == 0 and a.gan_weight == 0):
        raise ValueError("--sft_weight needs --pool, --reward_weight 0 and --gan_weight 0")
    use_disc = bool(a.pool) and not use_sft
    if a.reward_weight <= 0 and not use_sft and not (use_disc and a.gan_weight != 0):
        raise ValueError("training requires --reward_weight > 0 or an active GAN loss with --pool")
    use_reward = a.reward_weight > 0
    if a.freeze_reward_head and not (use_reward and a.init_heads):
        raise ValueError("--freeze_reward_head needs --reward_weight > 0 and --init_heads")
    resume_dir = _resolve_resume_dir(a.resume)
    if resume_dir and a.init_heads:
        raise ValueError("--resume and --init_heads are mutually exclusive")
    resume_state = None if resume_dir is None else torch.load(os.path.join(resume_dir, "trainer_state.pt"), map_location="cpu", weights_only=False)
    # The first return counts global prompt-group passes; accumulation uses the rank-local count.
    _, microbatches_per_epoch = configure_schedule(a, world_size)
    a.reward_fn = parse_reward_config(a.reward_fn)
    hpsv3_offload = a.hpsv3_cpu_offload
    if hpsv3_offload and set(a.reward_fn) != {"hpsv3"}:
        raise ValueError("--hpsv3_cpu_offload requires a single hpsv3 reward")
    # What a resumed run must keep: compared against the checkpoint here, written into it below.
    run_config = {key: getattr(a, key) for key in (
        "group", "local_batch_size", "batches_per_epoch", "passes_per_batch",
        "gradient_steps_per_epoch", "head_gradient_steps_per_epoch", "lr", "lr_d", "lr_v",
        "reward_weight", "ema_decay", "reward_std_mode", "reward_adv_clip",
        "generator_loss_type")}
    run_config.update(world_size=world_size, use_disc=bool(a.pool), model_backend=backend_name,
                      steps=a.steps, shift=a.shift, res=a.res, hpsv3_cpu_offload=hpsv3_offload)
    if resume_state is not None:
        for key, current in run_config.items():
            if key in RESUME_MAY_CHANGE:
                continue
            # Checkpoints without generator_loss_type used the non-saturating loss.
            saved = resume_state["config"].get(key, "non_saturating" if key == "generator_loss_type" else current)
            if saved != current:
                raise ValueError(f"resume {key} mismatch: checkpoint has {saved!r}, "
                                 f"current run uses {current!r}")
    reward_info = reward_metadata(a.reward_fn)
    reward_info.update({
        "reward_advantage_backend": "flow_grpo.stat_tracking.PerPromptStatTracker",
        "reward_grouping": "prompt_text_per_cycle",
    })
    vars(a).update(reward_info)
    records = load_prompt_records(a.dataset)
    prompts_all = [record["prompt"] for record in records]
    a.distributed_group_mode = "k_repeat_contiguous" if a.local_batch_size else "split_group_per_rank"
    a.trajectory_equivalent_to_single_gpu = not distributed and not a.local_batch_size
    a.reward_head_loss = "diffnft_bce"
    a.reward_eps = DIFFNFT_EPS
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    snapshot_dir = os.path.join(a.out, "codes")
    if is_main:
        U.save_code_snapshot(snapshot_dir)
        print(f"[provenance] source snapshot={snapshot_dir}", flush=True)
        os.makedirs(os.path.join(a.out, "checkpoints"), exist_ok=True)
        with open(os.path.join(a.out, "args.json"), "w") as f:
            json.dump(vars(a), f, indent=1)
        print(f"[distributed] world_size={world_size} backend="
              f"{'nccl' if distributed else 'none'}", flush=True)
        print(f"[distributed] {a.prompts_per_slot} prompts/slot, {a.ranks_per_prompt} ranks/prompt, "
              f"{a.local_group} images/rank"
              + (" -- rank-local sample noise differs, so not equivalent to 1 GPU"
                 if distributed else ""), flush=True)
        print(f"[schedule] microbatches/cycle={microbatches_per_epoch} (same on every rank) "
              f"generator_steps/cycle={a.gradient_steps_per_epoch} accum/rank={a.accum} "
              f"head_steps/cycle={a.head_gradient_steps_per_epoch} head_accum/rank={a.head_accum} "
              f"head_step_order={a.head_step_order} "
              f"prompts/cycle={a.prompts_per_cycle} (global occurrences) slots/rank={a.batches_per_epoch} "
              f"group={a.group} group/rank={a.local_group} forward_width={a.forward_width} "
              f"pieces/slice={a.pieces_per_slice}", flush=True)
    if distributed:
        dist.barrier()

    # ---- model ------------------------------------------------------------
    backend = create_backend(backend_name, a.model, dev, init_ckpt=a.init, resume_dir=resume_dir)
    pipe = backend.pipe
    model_identity = backend.identity()
    latent_shape = backend.latent_shape(a.res)
    if resume_state is not None:
        validate_model_metadata(resume_state, model_identity, source=resume_dir, kind="resume")
    if is_main:
        print(f"[model] backend={backend_name} steps={a.steps} latent_shape={latent_shape}", flush=True)
    tf = pipe.transformer
    gen_params = [p for p in tf.parameters() if p.requires_grad]
    opt_g = torch.optim.AdamW(gen_params, lr=a.lr, betas=(0.9, 0.999), weight_decay=1e-4)
    if is_main:
        print(f"[gen] trainable {sum(p.numel() for p in gen_params)/1e6:.1f}M", flush=True)

    opt_d = opt_v = None
    pool = None
    heads = backend.build_heads().to(dev)
    if a.init_heads:
        load_reward_head(heads, a.init_heads, a.reward_std_mode, a.reward_adv_clip,
                         reward_beta=a.reward_beta, model_identity=model_identity)
    value_opt_params = list(heads.value_parameters())
    if a.freeze_reward_head:
        # Fixed reward model: reward head and shared conditioner stay at their loaded values,
        # so the discriminator trains its own convs only.
        for p in value_opt_params:
            p.requires_grad_(False)
        disc_opt_params = list(heads.disc_heads.parameters())
    else:
        disc_opt_params = list(heads.disc_parameters())
    if use_disc:
        opt_d = torch.optim.AdamW(disc_opt_params, lr=a.lr_d)
    if a.pool:
        pool = U.load_paired_pool(a.pool, pipe.tokenizer, r_min=a.pool_r_min, pick=a.pool_pick, seed=a.seed,
                                  model_identity=model_identity, latent_shape=latent_shape,
                                  key_fn=backend.prompt_key)
    if use_reward and not a.freeze_reward_head:
        opt_v = torch.optim.AdamW(value_opt_params, lr=a.lr_v)
    optimizers = {name: opt for name, opt in (("g", opt_g), ("d", opt_d), ("v", opt_v)) if opt is not None}
    if resume_dir:
        heads_path = os.path.join(resume_dir, "heads.pt")
        head_state = load_reward_head(heads, heads_path, a.reward_std_mode, a.reward_adv_clip, a.reward_fn,
                                      reward_beta=a.reward_beta, model_identity=model_identity)
        heads.disc_heads.load_state_dict(head_state["disc"])
        del head_state
        for name, opt in optimizers.items():
            opt.load_state_dict(resume_state["optimizers"][name])
    head_params = [p for p in heads.head_parameters() if p.requires_grad]
    broadcast_parameters(gen_params + head_params, distributed)

    # Both head optimizers intentionally contain the shared conditioner. In the original step
    # order opt_v owns that update when it exists: opt_v.zero_grad clears its gradients before
    # opt_d.step. Mirror that ownership by reducing it with value_params exactly once.
    if opt_v is not None:
        value_ids = {id(p) for p in value_opt_params}
        disc_sync_params = [p for p in disc_opt_params if id(p) not in value_ids]
    else:
        disc_sync_params = disc_opt_params
    if is_main:
        print(f"[heads] conditioning=film, out=zero-init, "
              f"trainable={sum(p.numel() for p in head_params)/1e6:.1f}M", flush=True)
        print(f"[generator] loss_type={a.generator_loss_type} (discriminator+reward)", flush=True)

    if opt_v is not None:
        assert a.group >= 2, "DiffusionNFT normalization requires --group >= 2"
        if is_main:
            print(f"[reward_head] DiffusionNFT-BCE {a.reward_std_mode}_std "
                  f"C={a.reward_adv_clip:g} "
                  f"eps={DIFFNFT_EPS:g} output=patch beta={a.reward_beta:g} "
                  f"loss_normalization=1/beta (head+generator)", flush=True)

    # Initialization is synchronized above. Distributed ranks use independent sample randomness
    # and a shared CPU generator for group-level timestep draws; one process uses the default RNG.
    shared_rng = sample_cuda_rng = None
    if distributed:
        rank_seed = a.seed + 1_000_003 * (rank + 1)
        shared_rng = torch.Generator(device="cpu").manual_seed(a.seed)
        sample_cuda_rng = torch.Generator(device=dev).manual_seed(rank_seed)
        torch.manual_seed(rank_seed)
        np.random.seed(rank_seed % (2 ** 32))
    prompt_seed = a.seed * 1_000_003 + 982_451_653
    my_group, my_pos = divmod(rank, a.ranks_per_prompt)

    scorer = create_reward_scorer(a.reward_fn, "cpu" if hpsv3_offload else dev,
                                  micro_batch=a.reward_batch_size).initialize()
    if a.pool:
        covered_prompts = sum(backend.prompt_key(p) in pool for p in prompts_all)
        if not use_reward and covered_prompts == 0:
            raise ValueError(
                "the generator has no active loss on any dataset prompt: reward is "
                "disabled, and the discriminator pool has zero coverage")
        if not use_reward and covered_prompts < len(prompts_all) and rank == 0:
            missing = len(prompts_all) - covered_prompts
            print(f"[data] WARNING {missing}/{len(prompts_all)} prompts "
                  f"({missing / len(prompts_all):.1%}) are outside the discriminator pool; with "
                  f"--reward_weight 0 they carry no loss and their rollouts are skipped", flush=True)
    if is_main:
        print(f"[data] {len(prompts_all)} prompts", flush=True)
        print(f"[reward] flow_grpo weighted sum={a.reward_fn} "
              f"batch_size={a.reward_batch_size or a.local_group}", flush=True)
        if hpsv3_offload:
            print("[reward] HPSv3 placement=GPU during rollouts, CPU during updates", flush=True)
        if a.pool:
            print(f"[data] discriminator coverage={covered_prompts}/{len(prompts_all)}", flush=True)

    wandb = None
    if is_main:
        import wandb as _wandb
        wandb = _wandb
        wandb.init(project="DualHeads", mode=os.environ.get("WANDB_MODE", "offline"),
                   config=vars(a), dir=os.environ.get("WANDB_DIR", a.out))

    def encode(prompt):
        return backend.encode(prompt)

    def save_rollout_images(imgs, rewards, prompt, prompt_i, step, rank_id, write_prompt):
        """Write a prompt's rollout images, each named with the reward it scored.

        Every rank writes its own (already capped) slice, so the files are a prefix of the
        occurrence's group, and the rank in the filename keeps slices from colliding. Only the
        first rank owning a prompt appends prompts.txt: concurrent appends would interleave.
        """
        d = os.path.join(a.out, "samples", f"step-{step:06d}")
        os.makedirs(d, exist_ok=True)
        for k, (im, r) in enumerate(zip(imgs, rewards)):
            im.save(os.path.join(d, f"p{prompt_i:05d}_r{rank_id}_{k:02d}_R{float(r):.3f}.png"))
        if write_prompt:
            with open(os.path.join(d, "prompts.txt"), "a") as fh:
                fh.write(f"p{prompt_i:05d}\t{prompt}\n")

    def decode_to_pil(x0):
        return backend.decode_to_pil(x0)

    def heads_on(x, pe, pooled, sig, want_d, want_v):
        xt = U.renoise(x, sig, generator=sample_cuda_rng)
        with torch.autocast("cuda", torch.bfloat16):
            with tf.disable_adapter():
                d, h = heads(xt.to(torch.bfloat16), pe, pooled, sig * 1000.0, compute_disc=want_d, compute_value=want_v)
        return d, h

    def split_batch(b):
        """Split a scored group into smaller forwards while preserving its targets and gradient."""
        n = b["x0"].shape[0]
        if a.forward_width >= n:
            return [dict(b)]
        # R_full is the whole group's rewards (length --group, not local_group), so it is not
        # aligned with the sample axis being split; pass it through whole rather than slicing it
        # into meaningless fragments. Everything else here is length local_group.
        return split_training_batch(b, a.forward_width, backend)

    grid = U.sigma_grid(a.steps, a.shift)[:-1]

    # EMA of the generator LoRA, kept beside the raw weights (which resuming needs).
    # Only rank 0 logs and saves the EMA.
    ema = EMAModuleWrapper(gen_params, decay=a.ema_decay, device=dev) if a.ema_decay > 0 and is_main else None
    if ema is not None:
        if is_main:
            print(f"[ema] generator EMA on, decay={a.ema_decay:g}, per-checkpoint copy every "
                  f"{a.ema_save_every} steps", flush=True)
        if resume_state is not None:
            ema.load_state_dict({"ema_parameters": resume_state["ema_params"]})

    def save_ema_lora(path):
        """Write the EMA as an ordinary LoRA dir: swap it in, save, swap the raw weights back."""
        ema.copy_ema_to(gen_params)
        os.makedirs(path, exist_ok=True)
        tf.save_pretrained(path)
        ema.copy_temp_to(gen_params)

    gstep = micro = head_micro = cycle = 0
    if resume_state is not None:
        # A checkpoint is written after a generator step, possibly mid-cycle; the rest of that
        # cycle is not serialized, so continue from the next cycle with clean accumulation.
        gstep = int(resume_state["gstep"])
        cycle = int(resume_state.get("cycle", gstep // a.gradient_steps_per_epoch - 1)) + 1
        _restore_rng_state(resume_state["rng_by_rank"][rank], sample_cuda_rng, shared_rng, dev)
        if is_main:
            print(f"[resume] {resume_dir} at generator step {gstep}; starting cycle {cycle}", flush=True)
    del resume_state   # optimizer, EMA, and RNG restoration no longer need the CPU checkpoint
    opt_g.zero_grad(set_to_none=True)
    if opt_v is not None:
        opt_v.zero_grad(set_to_none=True)
    if opt_d is not None:
        opt_d.zero_grad(set_to_none=True)
    t0 = time.time()

    stats = {}               # diagnostics accumulated since the previous log, then cleared
    reward_stat_tracker = PerPromptStatTracker(global_std=(a.reward_std_mode == "global"))

    def meter(k, v):
        """Average equal-width forwards between logs. Gated metrics reflect covered forwards, not the last one."""
        assert k in METER_KEYS, f"unregistered meter key {k!r}: add it to METER_KEYS"
        total, n = stats.get(k, (0.0, 0))
        stats[k] = (total + v, n + 1)

    prof_time, prof_mem, prof_gstep = {}, {}, 0

    @contextmanager
    def phase(name):
        """With --profile, accumulate synchronised wall time and the peak memory of a phase."""
        if not a.profile:
            yield
            return
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        start = time.perf_counter()
        yield
        torch.cuda.synchronize(dev)
        prof_time[name] = prof_time.get(name, 0.0) + time.perf_counter() - start
        prof_mem[name] = max(prof_mem.get(name, 0.0), torch.cuda.max_memory_allocated(dev) / 2 ** 30)

    if is_main:
        print("[precision] text_encoders=BF16 vae=FP32 vae_decode=FP32 "
              "transformer_lora_heads=FP32 compute=BF16_autocast placement=GPU_resident", flush=True)

    while gstep < a.max_steps:
        # ================= rollout phase (no grad) ==========================
        batches = []
        component_scores = {name: [] for name in sorted(a.reward_fn)}
        # slot -> group -> prompt, drawn identically on every rank. Slots are numbered by cycle,
        # not by gstep, which skips (several slots per update) and stalls (empty generator grad).
        cycle_slots = [k_repeat_slot_prompts(len(prompts_all), a.prompts_per_slot, prompt_seed + cycle * a.batches_per_epoch + slot)
                       for slot in range(a.batches_per_epoch)]
        with hpsv3_rollout_device(hpsv3_offload, dev):
            for local_i, slot_prompt_ids in enumerate(cycle_slots):
                prompt_i = slot_prompt_ids[my_group]
                prompt = prompts_all[prompt_i]
                pe1, pooled1 = encode(prompt)
                pe, pooled = backend.repeat_condition(pe1, pooled1, a.local_group)
                with phase("rollout"):
                    x0 = backend.rollout(pe, pooled, steps=a.steps, shift=a.shift,
                                         resolution=a.res, generator=sample_cuda_rng, sampler="lcm")
                # the scorer needs pixels anyway, so hold the decoded batch and reuse it
                with phase("score"):
                    imgs = decode_to_pil(x0)
                    scores = scorer.score(imgs, [prompt] * a.local_group, [records[prompt_i]["metadata"]] * a.local_group)
                R = scores["avg"]
                for name in component_scores:
                    component_scores[name].append(scores[name])
                if (a.save_images_every > 0
                        and gstep % a.save_images_every < a.gradient_steps_per_epoch
                        and local_i * a.prompts_per_slot + my_group < a.save_images_prompts):
                    # Cap the GROUP, not the rank: this rank holds positions [my_pos*local_group,
                    # (my_pos+1)*local_group), so the union is a prefix of the group.
                    pos = my_pos * a.local_group
                    keep = max(0, min(a.local_group, a.save_images_per_group - pos))
                    if keep:
                        save_rollout_images(imgs[:keep], R[:keep], prompt, prompt_i, gstep, rank, write_prompt=(my_pos == 0))
                del imgs
                batches.append({"prompt": prompt, "pe": pe, "pooled": pooled,
                                "x0": x0, "R": R.to(device=dev, dtype=torch.float32),
                                "key": backend.prompt_key(prompt)})
        reward_groups = torch.stack([b["R"] for b in batches])
        # Rank-major all_gather followed by reshape rebuilds rows in (slot, prompt-group) order.
        global_reward_groups = gather_equal_tensor(reward_groups, world_size, distributed, dim=1)
        global_reward_groups = global_reward_groups.reshape(-1, a.group)
        cycle_prompts = [prompts_all[prompt_i] for slot_prompt_ids in cycle_slots for prompt_i in slot_prompt_ids]
        logs = {}
        component_means = torch.stack([torch.cat(component_scores[name]).mean() for name in component_scores]).to(dev)
        if distributed:
            dist.all_reduce(component_means, op=dist.ReduceOp.SUM)
            component_means /= world_size

        if opt_v is not None:
            global_targets = diffnft_optimality_targets(
                global_reward_groups, a.reward_std_mode, a.reward_adv_clip,
                prompts=cycle_prompts, stat_tracker=reward_stat_tracker,
                metrics=logs if is_main else None)
            # This rank owns one group's positions [my_pos*local_group, (my_pos+1)*local_group).
            pos = my_pos * a.local_group
            targets = global_targets.reshape(a.batches_per_epoch, a.prompts_per_slot, a.group)
            targets = targets[:, my_group, pos:pos + a.local_group]
            for b, target in zip(batches, targets):
                b["reward_target"] = target
        elif is_main:
            # With no reward head, keep diagnostics without building BCE targets.
            _prompt_advantages(global_reward_groups, cycle_prompts, reward_stat_tracker, logs)
        # The original occurrence's reward vector: ranking predictions are gathered per row,
        # whereas targets above also include other occurrences of the same prompt.
        # Kept so the ranking metric needs no extra collective
        # in the training loop: one gather per cycle instead of one per (group, pass).
        for b, row in zip(batches, global_reward_groups[my_group::a.prompts_per_slot]):
            b["R_full"] = row

        # ================= training phase ===================================
        if is_main:
            logs["reward_avg"] = float(global_reward_groups.mean())
            logs["reward_group_max_mean"] = float(global_reward_groups.amax(dim=1).mean())
            logs["reward_gt_0_9_frac"] = float((global_reward_groups > 0.9).float().mean())
            logs["reward_gt_0_95_frac"] = float((global_reward_groups > 0.95).float().mean())
            logs.update({f"reward_{name}": float(value) for name, value in zip(component_scores, component_means)})
        if is_main and opt_v is not None:
            logs.update({
                # kept deliberately: the mean is 0.5 only while nothing clips, so a drift
                # off it is the signal that a low C is biasing the targets asymmetrically.
                "reward_target_mean": float(global_targets.mean()),
                "reward_target_std": float(global_targets.std(correction=0)),
                "reward_target_min": float(global_targets.min()),
                "reward_target_max": float(global_targets.max()),
                "reward_target_zero_frac": float((global_targets <= 0.0).float().mean()),
                "reward_target_one_frac": float((global_targets >= 1.0).float().mean()),
            })
        # ================= phase 1: heads only ==============================
        # Every head update for the cycle is applied before the generator reads the heads,
        # so no generator accumulation window can straddle two head versions and the
        # head:generator ordering stops depending on head_accum. prepared carries each
        # (group, pass) into phase 2: si and xt must be REUSED, not redrawn, or the
        # discriminator would score one noised latent while the generator optimises another.
        prepared = []
        for b in batches:
            for _ in range(a.passes_per_batch):
                # si is the one group-level scalar: a whole group shares one backsim timestep per
                # pass, so it comes from the SHARED generator (identically seeded on every rank),
                # and every rank draws the complete slot list to keep that stream in sync.
                # Every other draw below is per-sample and rank-local.
                slot_sis = [
                    grid[int(torch.randint(0, len(grid), (1,), generator=shared_rng).item())]
                    for _ in range(a.prompts_per_slot)
                ]
                si = slot_sis[my_group]         # backsim geometry: renoise the scored final
                # --micro_batch splits the group into forward-width pieces. A piece is the unit
                # of a FORWARD; each (group, pass) advances the accumulation counters once.
                pieces = split_batch(b)
                for sb in pieces:            # renoise once per piece: the fake branch and the
                    sb["sig"] = torch.full((sb["x0"].shape[0],), si, device=dev)  # generator
                    sb["xt"] = U.renoise(sb["x0"], sb["sig"], generator=sample_cuda_rng)            # must agree

                covered = not a.pool or b["key"] in pool
                prepared.append((pieces, si, covered))

                # ---- heads backward pass. The generator has not moved yet this cycle, so every
                # no-grad x0_hat_h below comes from one and the same generator version.
                hv_mean = []             # per-sample logit means, for the group-wide metric
                for sb in pieces:
                    x0, pe, pooled = sb["x0"], sb["pe"], sb["pooled"]
                    xt, sig_i, nb = sb["xt"], sb["sig"], sb["x0"].shape[0]
                    # The heads step must not coexist with the student graph, so the fake branch
                    # trains on a no-grad x0_hat; the grad x0_hat is built in phase 2.
                    if use_disc and covered:
                        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                            v_h = backend.velocity(xt, pe, pooled, sig_i)
                        x0_hat_h = xt - si * v_h
                    sig_d = (torch.rand(nb, device=dev, generator=sample_cuda_rng) * (a.head_sig_hi - a.head_sig_lo) + a.head_sig_lo)
                    # One backbone graph alive at a time: reward, fake and real each get their own
                    # forward and immediate backward (gradients accumulate in disjoint head params).
                    if opt_v is not None:      # reward-head step on scored rollout finals
                        with phase("reward_head"):
                            _, hv = heads_on(x0, pe, pooled, sig_d, want_d=False, want_v=True)
                            Lv = reward_bce_head_loss(hv, sb["reward_target"], beta=a.reward_beta)
                            meter("reward_head_bce", float(Lv.detach()))
                            meter("reward_head_prob", float(torch.sigmoid(a.reward_beta * hv.float()).mean()))
                            hv_mean.append(hv.detach().float().flatten(1).mean(1))
                            (Lv / a.head_div).backward()
                            del hv, Lv
                    if use_disc and covered:   # fake = the SAME object the G-term pushes
                        with phase("disc_head"):
                            Ld_log = 0.0
                            df, _ = heads_on(x0_hat_h, pe, pooled, sig_d, want_d=True, want_v=False)
                            f_per = torch.nn.functional.softplus(df.float()).mean(dim=(1, 2, 3))
                            Lf = 0.5 * f_per.mean()
                            (Lf / a.head_div).backward()
                            Ld_log += float(Lf.detach())
                            del df, Lf
                            # real branch: this prompt's reference from the paired pool
                            rlat = U.draw_real(pool[sb["key"]], nb, dev)
                            dr, _ = heads_on(rlat, pe, pooled, sig_d, want_d=True, want_v=False)
                            Lr = 0.5 * torch.nn.functional.softplus(-dr.float()).mean()
                            (Lr / a.head_div).backward()
                            Ld_log += float(Lr.detach())
                            del dr, Lr
                            meter("dh_disc_loss", Ld_log)
                            del x0_hat_h
                if hv_mean:
                    # Pairwise ranking is a WHOLE-group statistic and hv_mean holds only this
                    # rank's slice, so join the sample axis before scoring. The reward side was
                    # assembled once per cycle in the rollout phase (b["R_full"]).
                    full_hv = gather_equal_tensor(torch.cat(hv_mean)[None], world_size, distributed, dim=1)
                    group_begin = my_group * a.group
                    full_hv = full_hv[:, group_begin:group_begin + a.group]
                    acc = pair_rank_acc(full_hv, b["R_full"][None])
                    if acc == acc:            # nan when every reward in the group ties
                        meter("reward_head_rank", acc)

                # A due head update lands here, still inside phase 1. Nothing has read the heads
                # for a generator loss yet, so this cannot split a generator window.
                head_micro += 1
                if head_micro % a.head_accum == 0:
                    if opt_v is not None:
                        average_gradients(value_opt_params, world_size, distributed)
                    if opt_d is not None:
                        average_gradients(disc_sync_params, world_size, distributed)
                    if opt_v is not None:
                        opt_v.step()
                        opt_v.zero_grad(set_to_none=True)
                    if opt_d is not None:
                        opt_d.step()
                        opt_d.zero_grad(set_to_none=True)

        # ================= phase 2: generator only ==========================
        # The heads are fixed for this whole phase and have already seen the entire cycle.
        for p in head_params:
            p.requires_grad_(False)
        for pieces, si, covered in prepared:
            # ---- generator pass: build the grad x0_hat now (heads graphs are freed).
            # This is the ONLY place two backbone graphs coexist -- the student's v_s and the
            # heads' pass over the x0_hat that depends on it -- so it sets the memory ceiling,
            # and it is bounded because sb is at most --micro_batch images wide.
            for sb in pieces:
                # Without a reward term an uncovered slot has no loss at all, so its backward
                # never runs and the backbone graph below survives into the next forward --
                # two live graphs where the ceiling above assumes one. Skip it: the slot
                # contributes zero gradient either way, and the forward is pure waste.
                # `covered` is constant across this group, so every slot in it is skipped;
                # the outer `micro += 1` below still runs, leaving accum boundaries untouched.
                if not use_reward and not covered:
                    continue
                x0, pe, pooled = sb["x0"], sb["pe"], sb["pooled"]
                xt, sig_i = sb["xt"], sb["sig"]
                terms = {}
                with phase("generator"):
                    if use_disc or use_reward:
                        with torch.autocast("cuda", torch.bfloat16):
                            v_s = backend.velocity(xt, pe, pooled, sig_i)
                        x0_hat = xt - si * v_s

                        # ---- generator loss on x0_hat, summed from the enabled terms
                        sig_g = (torch.rand(x0.shape[0], device=dev, generator=sample_cuda_rng) * (a.head_sig_hi - a.head_sig_lo) + a.head_sig_lo)
                        dg, hg = heads_on(x0_hat, pe, pooled, sig_g, want_d=use_disc and covered, want_v=use_reward)
                        if use_disc and covered:
                            g_per = generator_logit_loss(dg, a.generator_loss_type).mean(dim=(1, 2, 3))
                            g_gan = g_per.mean()
                            terms["gan"] = a.gan_weight * g_gan
                            meter("dh_gan_g", float(g_gan.detach()))
                        if use_reward:
                            reward_g = reward_generator_loss(hg, beta=a.reward_beta, loss_type=a.generator_loss_type)
                            terms["reward"] = a.reward_weight * reward_g
                            meter("reward_g", float(reward_g.detach()))

                    if use_sft and covered:
                        # SFT control: x-prediction from the noised reference, at the same grid time.
                        xr = U.draw_real(pool[sb["key"]], x0.shape[0], dev)
                        xtr = U.renoise(xr, sig_i, generator=sample_cuda_rng)
                        with torch.autocast("cuda", torch.bfloat16):
                            v_r = backend.velocity(xtr, pe, pooled, sig_i)
                        sft = torch.nn.functional.mse_loss(xtr - si * v_r, xr)
                        terms["sft"] = a.sft_weight * sft
                        meter("sft_loss", float(sft.detach()))
                    loss = sum(terms.values()) if terms else torch.zeros((), device=dev)
                    if loss.requires_grad:
                        (loss / a.gen_div).backward()
            micro += 1
            if micro % a.accum == 0:
                if not average_gradients(gen_params, world_size, distributed):
                    opt_g.zero_grad(set_to_none=True)
                    continue
                torch.nn.utils.clip_grad_norm_(gen_params, a.max_grad_norm)
                opt_g.step()
                opt_g.zero_grad(set_to_none=True)
                gstep += 1
                if ema is not None:
                    ema.step(gen_params, gstep)   # warm-up decay min((1+g)/(10+g), decay)
                if gstep % 5 == 0:
                    local_logs = dict(logs)
                    if is_main and ema is not None:
                        with torch.no_grad():
                            num = sum(float((p - e).square().sum()) for p, e in zip(gen_params, ema.ema_parameters))
                            den = sum(float(p.square().sum()) for p in gen_params)
                        local_logs["ema_drift"] = (num / den) ** 0.5 if den else 0.0
                    local_logs["_step"] = gstep
                    local_logs["hours"] = (time.time() - t0) / 3600
                    local_logs["mem_gb"] = (torch.cuda.max_memory_allocated(dev) / 2 ** 30)
                    if a.profile:   # per generator step since the last log; rank 0's view
                        n = max(1, gstep - prof_gstep)
                        local_logs.update({f"time_{k}": v / n for k, v in prof_time.items()})
                        local_logs.update({f"mem_{k}": v for k, v in prof_mem.items()})
                        prof_time.clear(); prof_mem.clear(); prof_gstep = gstep
                    # Only rank 0 owns cycle diagnostics. Ranks can have different covered
                    # prompts, so reduce a fixed meter vector and omit keys with zero count.
                    if distributed:
                        meter_sums = torch.tensor([stats.get(k, (0.0, 0.0)) for k in METER_KEYS], device=dev, dtype=torch.float64)
                        peak = torch.tensor([local_logs["mem_gb"]], device=dev, dtype=torch.float64)
                        dist.all_reduce(meter_sums, op=dist.ReduceOp.SUM)
                        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
                        local_logs["mem_gb"] = float(peak[0])
                        local_logs.update({k: float(total / count) for k, (total, count) in zip(METER_KEYS, meter_sums.tolist()) if count})
                    else:
                        local_logs.update({k: t / n for k, (t, n) in stats.items()})
                    torch.cuda.reset_peak_memory_stats(dev)  # window peak, not the run's
                    stats.clear()      # each log covers the work since the previous one
                    if is_main:
                        wandb.log(local_logs, step=gstep)
                        print(f"[{gstep}] R={local_logs['reward_avg']:.3f} " +
                              " ".join(f"{k}={v:.3f}" for k, v in local_logs.items()
                                       if isinstance(v, float)), flush=True)
                if gstep % a.save_freq == 0:
                    # Model and optimizer states are identical on every rank; the RNG streams are
                    # not, so every rank contributes its own snapshot to the state rank 0 writes.
                    local_rng = _rng_state(sample_cuda_rng, shared_rng, dev)
                    if distributed:
                        rng_by_rank = [None] * world_size
                        dist.all_gather_object(rng_by_rank, local_rng)
                    else:
                        rng_by_rank = [local_rng]
                    if is_main:
                        root = os.path.join(a.out, "checkpoints", f"checkpoint-{gstep}")
                        os.makedirs(os.path.join(root, "lora"), exist_ok=True)
                        tf.save_pretrained(os.path.join(root, "lora"))
                        if ema is not None:
                            if a.ema_save_every > 0 and gstep % a.ema_save_every == 0:
                                save_ema_lora(os.path.join(root, "lora_ema"))
                            save_ema_lora(os.path.join(a.out, "lora_ema_latest"))
                        head_state = {k: v.state_dict() for k, v in
                                      (("disc", heads.disc_heads),
                                       ("value", heads.value_heads))}
                        head_state.update({
                            "t_embed": heads.t_embed.state_dict(),
                            "pooled_proj": heads.pooled_proj.state_dict(),
                            "meta": {
                                **reward_info,
                                "model_identity": model_identity,
                                "reward_head_loss": "diffnft_bce",
                                "reward_head_output": "patch",
                                "reward_adv_clip": a.reward_adv_clip,
                                "reward_beta": a.reward_beta,
                                "reward_std_mode": a.reward_std_mode,
                                "reward_eps": DIFFNFT_EPS,
                            },
                        })
                        torch.save(head_state, os.path.join(root, "heads.pt"))
                        torch.save({"config": run_config, "gstep": gstep, "cycle": cycle,
                                    "model_identity": model_identity,
                                    "optimizers": {name: opt.state_dict() for name, opt in optimizers.items()},
                                    "ema_params": None if ema is None else ema.ema_parameters,
                                    "rng_by_rank": rng_by_rank},
                                   os.path.join(root, "trainer_state.pt"))
                        print(f"[save] {root}", flush=True)
                    if distributed:
                        dist.barrier()
                if gstep >= a.max_steps:
                    break
        for p in head_params:
            p.requires_grad_(True)
        del prepared          # the cycle's cached xt is the largest thing still alive
        cycle += 1
        if gstep >= a.max_steps:
            break

    if distributed:
        dist.barrier()
    if is_main:
        wandb.finish()
        print("[done]", gstep, "steps", flush=True)


def main():
    a = parse_args()
    try:
        rank, world_size, _, dev, distributed = setup_distributed()
        train(a, rank, world_size, dev, distributed)
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
