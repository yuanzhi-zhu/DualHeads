# -*- coding: utf-8 -*-
"""Warm up the reward head offline on a scored reference pool (no student, no live reward model).

The head learns from the rewards already stored in the pool shards,

    shard_*.pt = {latents (n,16,64,64), prompt: str, R (n,)}

so a step needs no rollout, VAE decode or reward call, and the autograd graph starts inside the
head (the backbone is frozen). Groups are the n draws of one prompt; targets are the same
within-prompt advantage targets as in training (dualheads.train.diffnft_optimality_targets).
The output is a heads.pt in the trainer's layout:

    python tools/pretrain_reward_head.py --pool data/pools/ocr_teacher --out data/heads/ocr.pt \
        --group 8 --groups_per_step 8 --steps 2000 --n_shards 0 --val_shards 200 --seed 0
    python -m dualheads.train ... --init_heads data/heads/ocr.pt

--reward_fn must match the reward stored in the shards (meta.reward_fn; unlabelled shards are
OCR). --micro_batch bounds GPU memory without changing the optimizer batch or targets.
--resume <out-dir>/training_state.pt continues a run; --steps is the total number of updates.
Z-Image heads use --model_backend zimage --model <local Z-Image-Turbo> on a Z-Image pool.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
import uuid
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dualheads import util as U
from dualheads.metadata import validate_backend_family, validate_model_metadata
from dualheads.backends import create_backend
from dualheads.rewards import (
    parse_reward_config,
    reward_metadata,
    validate_reward_head_metadata,
)
from dualheads.train import (
    DIFFNFT_ADV_CLIP,
    DIFFNFT_EPS,
    diffnft_optimality_targets,
    pair_rank_acc,
    reward_bce_head_loss,
)


def positive_finite_reward_beta(value):
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("reward_beta must be positive and finite")
    return result


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="stabilityai/stable-diffusion-3.5-medium")
    ap.add_argument("--model_backend", choices=("sd3", "zimage"), default=argparse.SUPPRESS,
                    help="model family; defaults to SD3. Z-Image requires an explicit --model")
    ap.add_argument("--pool", required=True, help="scored teacher pool dir (shard_*.pt)")
    ap.add_argument("--out", required=True, help="heads.pt to write")
    ap.add_argument("--group", type=int, default=8,
                    help="samples per prompt group; shards with more are subsampled, shards "
                         "with fewer are skipped (the pool mixes 8 and 32)")
    ap.add_argument("--groups_per_step", type=int, default=8,
                    help="prompt groups per optimizer step; group*groups_per_step must match the "
                         "target run's rollout batch for the global-std normalisation to agree")
    ap.add_argument("--micro_batch", type=int, default=0,
                    help="images per forward/backward; 0 keeps the original full-batch path. "
                         "Targets are always normalized across the whole optimizer batch")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=1e-4, help="matches the trainer's --lr_v")
    ap.add_argument("--head_sig_lo", type=float, default=0.1)
    ap.add_argument("--head_sig_hi", type=float, default=0.8)
    ap.add_argument("--reward_fn", default="ocr",
                    help="reward name or JSON weight mapping identifying the STORED R labels; "
                         "does not score images (unlabelled legacy shards are OCR)")
    ap.add_argument("--stored_reward_fn", default=None,
                    help="explicit identity attestation for otherwise unlabelled stored R; "
                         "requires --stored_reward_provenance and must match --reward_fn")
    ap.add_argument("--stored_reward_provenance", type=Path,
                    help="JSON pool audit with status PASS, pool path and reward_key R; "
                         "record its hash without claiming a live scorer generated stored labels")
    ap.add_argument("--reward_std_mode", default="global", choices=["global", "per_prompt"])
    ap.add_argument("--reward_adv_clip", type=float, default=DIFFNFT_ADV_CLIP)
    ap.add_argument("--reward_beta", type=positive_finite_reward_beta, default=1.0,
                    help="head loss BCE(beta*h,y)/beta; must match downstream training beta")
    ap.add_argument("--n_shards", type=int, default=0, help="0 = all")
    ap.add_argument("--val_shards", type=int, default=200,
                    help="held-out shards, never trained on; 0 trains on all shards without validation")
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--save_step_checkpoints", action="store_true",
                    help="also retain heads_step-NNNNN.pt beside --out and the latest optimizer/RNG state")
    ap.add_argument("--resume", type=Path,
                    help="resume a verified training_state.pt; --steps is the TOTAL target, not extra steps")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if (getattr(a, "model_backend", "sd3") == "zimage"
            and a.model == "stabilityai/stable-diffusion-3.5-medium"):
        ap.error("--model_backend zimage requires an explicit Z-Image --model")
    for name in ("group", "groups_per_step", "steps", "eval_every", "save_every"):
        if getattr(a, name) <= 0:
            ap.error(f"--{name} must be positive")
    for name in ("micro_batch", "n_shards", "val_shards"):
        if getattr(a, name) < 0:
            ap.error(f"--{name} cannot be negative")
    if not (0 <= a.head_sig_lo < a.head_sig_hi <= 1):
        ap.error("head sigma bounds must satisfy 0 <= low < high <= 1")
    if not math.isfinite(a.lr) or a.lr <= 0:
        ap.error("--lr must be positive and finite")
    if bool(a.stored_reward_fn) != bool(a.stored_reward_provenance):
        ap.error("--stored_reward_fn and --stored_reward_provenance must be supplied together")
    if a.resume and not a.save_step_checkpoints:
        ap.error("--resume requires --save_step_checkpoints")
    return a


def cache_condition(pe, pooled, *, cpu=False):
    """Own cached embeddings without padding variable-length Z-Image token sequences."""
    def cache(tensor):
        tensor = tensor.detach()
        return (tensor.cpu() if cpu else tensor).clone()
    return ([cache(item) for item in pe] if isinstance(pe, list) else cache(pe),
            cache(pooled))


def collate_conditions(conditions, *, device=None):
    """Concatenate prompt batches while retaining the backend's conditioning format."""
    if not conditions:
        raise ValueError("Cannot collate an empty conditioning batch")
    list_condition = isinstance(conditions[0][0], list)
    if any(isinstance(pe, list) != list_condition for pe, _ in conditions):
        raise ValueError("Cannot mix tensor and variable-length prompt conditioning")
    if list_condition:
        pe = [item for embeddings, _ in conditions for item in embeddings]
        if device is not None:
            pe = [item.to(device) for item in pe]
    else:
        pe = torch.cat([embeddings for embeddings, _ in conditions]).contiguous()
        if device is not None:
            pe = pe.to(device)
    pooled = torch.cat([item for _, item in conditions]).contiguous()
    if device is not None:
        pooled = pooled.to(device)
    return pe, pooled


def microbatch_head_loss(forward, targets, micro_batch, beta=1.0, backward=True):
    """Accumulate one full-batch mean loss; normalization precedes all microbatches.

    ``forward(start, end)`` materializes only those images. The last microbatch can
    be shorter, so weighting uses its actual image count, not the number of pieces.
    Return detached loss and per-image mean logits without retaining forward graphs.
    """
    if targets.ndim != 1 or targets.numel() == 0 or micro_batch <= 0:
        raise ValueError("Need nonempty flattened targets and a positive micro_batch")
    if not bool(torch.isfinite(targets).all()):
        raise RuntimeError("Nonfinite reward targets")
    total = targets.numel()
    losses, predictions = [], []
    for start in range(0, total, micro_batch):
        end = min(start + micro_batch, total)
        h = forward(start, end)
        if h.shape[0] != end - start:
            raise RuntimeError("Microbatch image and target counts differ")
        loss = reward_bce_head_loss(h, targets[start:end], beta=beta)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Nonfinite reward-head loss")
        weighted = loss * ((end - start) / total)
        if backward:
            weighted.backward()
        losses.append(weighted.detach())
        predictions.append(h.detach().float().flatten(1).mean(1))
    return torch.stack(losses).sum(), torch.cat(predictions)


def finite_reward_gradients(parameters):
    """Reject invalid gradients before an optimizer can corrupt a checkpoint."""
    gradients = [p.grad for p in parameters if p.grad is not None]
    if not gradients or not bool(torch.stack([torch.isfinite(g).all() for g in gradients]).all()):
        raise RuntimeError("Missing or nonfinite reward-head gradients")


def atomic_torch_save(state, path):
    """Do not expose a partially written checkpoint as a completed checkpoint."""
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(state, stream)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


RESUME_SCHEMA = "dualhead.reward_head_pretrain.resume.v1"


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resume_config(args, reward_config, attestation):
    """Canonical settings that affect data, targets, updates or the random sequence."""
    keys = ("group", "groups_per_step", "micro_batch", "lr", "head_sig_lo", "head_sig_hi",
            "reward_std_mode", "reward_adv_clip", "reward_beta", "n_shards", "val_shards",
            "eval_every", "seed")
    model = Path(args.model).expanduser()
    source_paths = ("tools/pretrain_reward_head.py", "dualheads/heads_sd3.py",
                    "dualheads/util.py", "dualheads/train.py",
                    "dualheads/rewards.py", "flow_grpo/stat_tracking.py",
                    "dualheads/backends.py", "dualheads/metadata.py")
    if getattr(args, "model_backend", "sd3") == "zimage":
        source_paths += ("dualheads/heads_zimage.py",)
    return {**{key: getattr(args, key) for key in keys},
            **({"model_backend": args.model_backend} if hasattr(args, "model_backend") else {}),
            "pool": str(Path(args.pool).resolve()),
            "model": str(model.resolve()) if model.exists() else args.model,
            "reward_fn": reward_config, "stored_attestation": attestation,
            "source_sha256": {path: file_sha256(REPO_ROOT / path) for path in source_paths}}


def load_resume_state(path, expected_config, target_steps, expected_identity=None):
    """Load only trusted local checkpoints; refuse old or mismatched resume contracts."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved.get("schema") != RESUME_SCHEMA:
        raise ValueError("Resume state lacks the exact pool/config identity required for safe resume")
    if saved.get("config") != expected_config:
        keys = sorted(key for key in set(saved.get("config", {})) | set(expected_config)
                      if saved.get("config", {}).get(key) != expected_config.get(key))
        raise ValueError(f"Resume settings differ: {', '.join(keys)}")
    step = saved.get("step")
    if not isinstance(step, int) or step < 1 or step > target_steps:
        raise ValueError("Resume step must be positive and no larger than total --steps")
    head_path = Path(saved["heads_path"])
    if file_sha256(head_path) != saved.get("heads_sha256"):
        raise ValueError("Resume head checkpoint hash differs from its optimizer/RNG state")
    head = torch.load(head_path, map_location="cpu", weights_only=False)
    if expected_identity is not None:
        validate_model_metadata(saved, expected_identity, source=str(path), kind="resume")
        validate_model_metadata(head.get("meta", {}), expected_identity,
                                source=str(head_path), kind="head")
    if (head.get("meta", {}).get("pretrain_steps") != step
            or not saved.get("checkpoint_id")
            or head.get("meta", {}).get("checkpoint_id") != saved["checkpoint_id"]):
        raise ValueError("Resume head and optimizer checkpoint versions do not match")
    required = ("optimizer", "torch_rng", "cuda_rng", "python_rng", "pool_selection",
                "train_indices", "validation_indices", "best_val_rank")
    if any(key not in saved for key in required):
        raise ValueError("Resume state is missing optimizer, RNG or data-selection information")
    optimizer_steps = [int(value["step"]) for value in saved["optimizer"].get("state", {}).values()
                       if "step" in value]
    if not optimizer_steps or any(value != step for value in optimizer_steps):
        raise ValueError("Resume AdamW update counters do not match the checkpoint step")
    return saved, head


def restore_training_rng(saved):
    """Restore only after model construction, data selection and optimizer loading."""
    if len(saved["cuda_rng"]) != torch.cuda.device_count():
        raise ValueError("Resume CUDA device count differs from the saved random states")
    torch.set_rng_state(saved["torch_rng"])
    torch.cuda.set_rng_state_all(saved["cuda_rng"])
    random.setstate(saved["python_rng"])


def validate_resume_split(saved, train_indices, validation_indices):
    if (saved["train_indices"] != train_indices
            or saved["validation_indices"] != validation_indices):
        raise ValueError("Resume train/validation split differs from the saved split")



def stored_score_metadata(shard, reward_config, source, attestation=None):
    """Validate score identity and retain declared provenance without inventing a scorer hash."""
    meta = shard.get("meta", {})
    if not isinstance(meta, dict):
        raise ValueError(f"{source}: shard meta must be a dictionary")
    declarations = [block for block in (meta, shard) if "reward_fn" in block]
    if not declarations and attestation is not None:
        declarations = [attestation]
    for declaration in declarations or [{}]:
        try:
            validate_reward_head_metadata(declaration, reward_config)
        except ValueError as exc:
            raise ValueError(f"{source}: stored reward labels do not match --reward_fn: {exc}") from exc
    # Keep both declarations when a producer stored nested and top-level provenance. Missing
    # provenance remains explicitly unknown; the currently installed scorer did not produce R.
    sources = []
    for declaration in declarations or [{}]:
        item = {"reward_backend": declaration.get("reward_backend"),
                "reward_source_sha256": declaration.get("reward_source_sha256")}
        if declaration is attestation:
            item["stored_identity_attestation"] = dict(attestation)
        sources.append(item)
    return sources


def read_stored_reward_attestation(path, pool, stored_reward_fn, reward_config):
    """Accept only an explicit, pool-scoped identity for a reviewed unlabelled pool."""
    config = parse_reward_config(stored_reward_fn)
    if config != reward_config:
        raise ValueError("--stored_reward_fn must match --reward_fn exactly")
    payload = Path(path).read_bytes()
    audit = json.loads(payload)
    if (audit.get("status") != "PASS" or audit.get("reward_key") != "R"
            or Path(audit.get("pool", "")).resolve() != Path(pool).resolve()):
        raise ValueError("Stored reward provenance must be a PASS audit for this pool's R field")
    return {"reward_fn": config, "reward_backend": "explicit_stored_pool_identity",
            "reward_source_sha256": None, "pool": str(Path(pool).resolve()), "reward_key": "R",
            "provenance_path": str(Path(path).resolve()),
            "provenance_sha256": hashlib.sha256(payload).hexdigest()}


def pool_reward_metadata(reward_config, score_sources):
    """Describe fitted labels separately from the currently installed live scorer."""
    return {**reward_metadata(reward_config),
            "reward_backend": "stored_pool_scores",
            "reward_source_sha256": None,
            "reward_pool_score_sources": list(score_sources)}


def load_pool(pool_dir, group, n_shards, reward_config=None, score_sources=None, attestation=None,
              selection=None, expected_selection=None, expected_identity=None):
    """Preload latents/prompt/R into RAM. ~55 ms/shard, so the full 5k pool is ~5 min."""
    reward_config = parse_reward_config(reward_config)
    shards = sorted(glob.glob(os.path.join(pool_dir, "shard_*.pt")))
    assert shards, f"no shards under {pool_dir}"
    if n_shards:
        shards = shards[:n_shards]
    if expected_selection is not None and [Path(path).name for path in shards] != [
            item["name"] for item in expected_selection]:
        raise ValueError("Resume pool shard inventory/order differs from the saved pool")
    lat, prompts, rew, skipped = [], [], [], 0
    t0 = time.time()
    for i, sp in enumerate(shards):
        expected = expected_selection[i] if expected_selection is not None else None
        record = ({"name": Path(sp).name, "sha256": file_sha256(sp)}
                  if selection is not None or expected is not None else None)
        if expected is not None and (record is None or record["sha256"] != expected["sha256"]):
            raise ValueError(f"{sp}: resume pool content changed")
        d = torch.load(os.path.realpath(sp), map_location="cpu")
        declared_sources = stored_score_metadata(d, reward_config, sp, attestation)
        if expected_identity is not None:
            validate_model_metadata(d.get("meta", {}), expected_identity, source=sp, kind="pool")
        if not bool(torch.isfinite(d["R"]).all()):
            raise ValueError(f"{sp}: nonfinite stored R values")
        n = d["R"].numel()
        if n < group:
            if selection is not None:
                record["indices"] = None
                selection.append(record)
            if expected is not None and expected["indices"] is not None:
                raise ValueError(f"{sp}: resume candidate count changed")
            skipped += 1
            continue
        # Resume reuses the actual original choice, independently of initialization RNG.
        idx = (torch.tensor(expected["indices"], dtype=torch.long) if expected is not None
               else torch.randperm(n)[:group])
        if idx.numel() != group or idx.unique().numel() != group or bool((idx < 0).any()) or bool((idx >= n).any()):
            raise ValueError(f"{sp}: invalid saved candidate selection")
        if selection is not None:
            record["indices"] = idx.tolist()
            selection.append(record)
        lat.append(d["latents"][idx].to(torch.float16).clone())
        rew.append(d["R"][idx].float().clone())
        prompts.append(d["prompt"])
        if score_sources is not None:
            for source in declared_sources:
                if source not in score_sources:
                    score_sources.append(source)
        if (i + 1) % 500 == 0:
            print(f"[pool] {i+1}/{len(shards)} shards ({time.time()-t0:.0f}s)", flush=True)
    print(f"[pool] kept {len(lat)} groups of {group}, skipped {skipped} too-small "
          f"in {time.time()-t0:.0f}s", flush=True)
    R = torch.stack(rew)
    print(f"[pool] mean R={R.mean():.3f} global_sd={R.std(correction=0):.3f} "
          f"within_group_sd={R.std(dim=1, correction=0).mean():.3f} "
          f"dead_groups={(R.std(dim=1, correction=0) < 1e-6).float().mean()*100:.1f}%", flush=True)
    return lat, prompts, rew


def main():
    a = parse_args()
    backend_name = getattr(a, "model_backend", "sd3")
    reward_config = parse_reward_config(a.reward_fn)
    attestation = (read_stored_reward_attestation(
        a.stored_reward_provenance, a.pool, a.stored_reward_fn, reward_config)
        if a.stored_reward_fn else None)
    config = resume_config(a, reward_config, attestation) if a.save_step_checkpoints else None
    resumed, resumed_heads = (load_resume_state(a.resume, config, a.steps)
                              if a.resume else (None, None))
    if resumed:
        validate_backend_family(resumed, backend_name, source=str(a.resume))
        validate_backend_family(resumed_heads.get("meta", {}), backend_name,
                                source=resumed["heads_path"])
        latest_path = Path(a.out).parent / "training_state.pt"
        if latest_path.exists() and latest_path.resolve() != a.resume.resolve():
            latest = torch.load(latest_path, map_location="cpu", weights_only=False)
            if latest.get("checkpoint_id") != resumed["checkpoint_id"]:
                raise ValueError("Output directory contains another committed state; resume its latest state")
            del latest
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    dev = "cuda"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)

    backend = create_backend(backend_name, a.model, dev, trainable=False)
    pipe = backend.pipe
    model_identity = backend.identity()
    if resumed:
        validate_model_metadata(resumed, model_identity, source=str(a.resume), kind="resume")
        validate_model_metadata(resumed_heads.get("meta", {}), model_identity,
                                source=resumed["heads_path"], kind="head")
    if a.micro_batch:
        for name in ("text_encoder", "text_encoder_2", "text_encoder_3"):
            te = getattr(pipe, name, None)
            if te is None:
                continue
            te.requires_grad_(False)
            te.eval()
    tf = backend.transformer
    tf.requires_grad_(False)
    tf.eval()
    del pipe.vae                                  # never decode here

    # No LoRA is loaded: these are the raw teacher features that the trainer's heads
    # see under tf.disable_adapter(). Cache the identity before releasing the VAE.
    heads = backend.build_heads()
    if a.micro_batch:
        heads.disc_heads.requires_grad_(False)
    train_params = list(heads.value_parameters())
    opt = torch.optim.AdamW(train_params, lr=a.lr)
    print(f"[heads] out=zero-init, reward-side trainable="
          f"{sum(p.numel() for p in train_params)/1e6:.1f}M", flush=True)
    print(f"[targets] {a.reward_std_mode}_std C={a.reward_adv_clip:g} beta={a.reward_beta:g} "
          f"loss_normalization=1/beta eps={DIFFNFT_EPS:g} "
          f"batch={a.groups_per_step}x{a.group}", flush=True)
    if a.micro_batch:
        print(f"[microbatch] images={a.micro_batch} optimizer_batch={a.groups_per_step*a.group} "
              f"sigma=[{a.head_sig_lo:g},{a.head_sig_hi:g}) embeddings=cpu", flush=True)

    score_sources = []
    pool_selection = [] if a.save_step_checkpoints else None
    lat, prompts, rew = load_pool(
        a.pool, a.group, a.n_shards, reward_config, score_sources, attestation,
        selection=pool_selection,
        expected_selection=resumed["pool_selection"] if resumed else None,
        expected_identity=model_identity)
    fitted_reward_metadata = pool_reward_metadata(reward_config, score_sources)
    print(f"[reward] stored pool labels reward_fn={reward_config}", flush=True)
    n = len(lat)
    assert n >= a.val_shards + a.groups_per_step, "pool too small for this split"
    val = list(range(n - a.val_shards, n))
    trn = list(range(0, n - a.val_shards))
    if resumed:
        validate_resume_split(resumed, trn, val)
        for key, module in (("disc", heads.disc_heads), ("value", heads.value_heads),
                            ("t_embed", heads.t_embed), ("pooled_proj", heads.pooled_proj)):
            module.load_state_dict(resumed_heads[key], strict=True)
        opt.load_state_dict(resumed["optimizer"])
        del resumed["optimizer"]
        # Initialization and data loading may consume RNG; restore it only now.
        restore_training_rng(resumed)
        del resumed_heads
        print(f"[resume] verified {a.resume}: step {resumed['step']} -> total {a.steps}", flush=True)
    print(f"[split] train groups={len(trn)} val groups={len(val)}", flush=True)

    embed_cache = {}

    def prompt_embedding(gi):
        if gi not in embed_cache:
            with torch.no_grad():
                pe, pooled = backend.encode([prompts[gi]])
            embed_cache[gi] = cache_condition(pe, pooled, cpu=bool(a.micro_batch))
        return embed_cache[gi]

    def encode(idxs):
        """Prompt embeds for a list of group indices, expanded to `group` rows each."""
        return collate_conditions([
            backend.repeat_condition(*prompt_embedding(gi), a.group) for gi in idxs])

    def batch(idxs):
        x = torch.cat([lat[i] for i in idxs]).to(dev, dtype=torch.float32)
        R = torch.stack([rew[i] for i in idxs]).to(dev)              # (G, group)
        pe, pooled = encode(idxs)
        return x, R, pe, pooled

    def micro_forward(idxs, start, end):
        # Every selected prompt contributes each saved sample exactly once per update.
        positions = [(idxs[index // a.group], index % a.group) for index in range(start, end)]
        x = torch.stack([lat[gi][sample] for gi, sample in positions]).to(dev, dtype=torch.float32)
        embeddings = [prompt_embedding(gi) for gi, _ in positions]
        pe, pooled = collate_conditions(embeddings, device=dev)
        return head_logits(x, pe, pooled)

    def micro_step(idxs, backward):
        R = torch.stack([rew[i] for i in idxs]).to(dev)
        # Global normalization must see all images, not each small forward batch.
        tg = diffnft_optimality_targets(
            R, a.reward_std_mode, a.reward_adv_clip, prompts=[prompts[i] for i in idxs])
        loss, per = microbatch_head_loss(
            lambda start, end: micro_forward(idxs, start, end),
            tg.reshape(-1), a.micro_batch, beta=a.reward_beta, backward=backward)
        return loss, per.reshape(len(idxs), a.group), R

    def head_logits(x, pe, pooled):
        """Per-sample mean patch logit. The pool latents do not require grad and the backbone is
        frozen, so no backbone activation is stored -- the graph starts inside the head."""
        sig = (torch.rand(x.shape[0], device=dev) * (a.head_sig_hi - a.head_sig_lo)
               + a.head_sig_lo)
        xt = U.renoise(x, sig)
        with torch.autocast("cuda", torch.bfloat16):
            _, h = heads(xt.to(torch.bfloat16), pe, pooled, sig * 1000.0,
                         compute_disc=False, compute_value=True)
        return h

    @torch.no_grad()
    def evaluate(idx_pool, n_groups):
        heads.eval()
        accs, losses = [], []
        for s in range(0, min(n_groups, len(idx_pool)), a.groups_per_step):
            idxs = idx_pool[s:s + a.groups_per_step]
            if len(idxs) < 2:
                break
            if a.micro_batch:
                loss, per, R = micro_step(idxs, backward=False)
                losses.append(float(loss))
            else:
                x, R, pe, pooled = batch(idxs)
                h = head_logits(x, pe, pooled)
                tg = diffnft_optimality_targets(
                    R, a.reward_std_mode, a.reward_adv_clip,
                    prompts=[prompts[i] for i in idxs])
                losses.append(float(reward_bce_head_loss(h, tg.reshape(-1), beta=a.reward_beta)))
                per = h.float().reshape(len(idxs), a.group, -1).mean(dim=2)
            accs.append(pair_rank_acc(per, R))
        heads.train()
        if a.micro_batch:
            tf.eval()
        ok = [v for v in accs if v == v]
        return (sum(ok) / len(ok) if ok else float("nan"),
                sum(losses) / len(losses) if losses else float("nan"))

    heads.train()
    if a.micro_batch:
        tf.eval()
    t0 = time.time()
    start_step = resumed["step"] if resumed else 0
    best = resumed["best_val_rank"] if resumed else -1.0
    for step in range(start_step + 1, a.steps + 1):
        idxs = random.sample(trn, a.groups_per_step)
        if a.micro_batch:
            loss, per, R = micro_step(idxs, backward=True)
            finite_reward_gradients(train_params)
            if any(p.grad is not None for p in tf.parameters()) or any(
                    p.grad is not None for p in heads.disc_heads.parameters()):
                raise RuntimeError("Frozen backbone or discriminator received gradients")
        else:
            x, R, pe, pooled = batch(idxs)
            h = head_logits(x, pe, pooled)
            # Merge shards with the same prompt within this batch, as online training does per cycle.
            tg = diffnft_optimality_targets(
                R, a.reward_std_mode, a.reward_adv_clip,
                prompts=[prompts[i] for i in idxs])
            loss = reward_bce_head_loss(h, tg.reshape(-1), beta=a.reward_beta)
            loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

        if step % a.eval_every == 0 or step == 1:
            with torch.no_grad():
                if not a.micro_batch:
                    per = h.float().reshape(len(idxs), a.group, -1).mean(dim=2)
                tr_acc = pair_rank_acc(per, R)
            va_acc, va_loss = evaluate(val, 8 * a.groups_per_step) if val else (float("nan"), float("nan"))
            validation_log = f"val_rank={va_acc:.3f} val_bce={va_loss:.4f}" if val else "validation=disabled"
            print(f"[{step}] bce={float(loss):.4f} train_rank={tr_acc:.3f} "
                  f"{validation_log} "
                  f"({(time.time()-t0)/60:.1f} min, {(step-start_step)/(time.time()-t0):.2f} it/s)", flush=True)
            if va_acc == va_acc and va_acc > best:
                best = va_acc

        if step % a.save_every == 0 or step == a.steps:
            state = {
                "disc": heads.disc_heads.state_dict(),
                "value": heads.value_heads.state_dict(),
                "t_embed": heads.t_embed.state_dict(),
                "pooled_proj": heads.pooled_proj.state_dict(),
                "meta": {
                    **fitted_reward_metadata,
                    "model_identity": model_identity,
                    "reward_head_loss": "diffnft_bce",
                    "reward_head_output": "patch",
                    "reward_adv_clip": a.reward_adv_clip,
                    "reward_beta": a.reward_beta,
                    "reward_std_mode": a.reward_std_mode,
                    "reward_eps": DIFFNFT_EPS,
                    "reward_advantage_backend": "flow_grpo.stat_tracking.PerPromptStatTracker",
                    "reward_grouping": "prompt_text_per_batch",
                    # The discriminator is untrained and retains its zero-initialized output.
                    "source": "pool_pretrain",
                    "pool": os.path.abspath(a.pool),
                    "pretrain_steps": step,
                    "group": a.group,
                    "groups_per_step": a.groups_per_step,
                    "head_sig": [a.head_sig_lo, a.head_sig_hi],
                    "disc_trained": False,
                    "micro_batch": a.micro_batch,
                    "optimizer_batch_images": a.group * a.groups_per_step,
                    "train_groups": len(trn), "validation_groups": len(val),
                    "seed": a.seed, "lr": a.lr,
                    "architecture": {"value_min_ch": 320, "disc_min_ch": 320,
                                     "taps": list(heads.taps), "cond_dim": 256},
                },
            }
            if a.save_step_checkpoints:
                step_path = Path(a.out).parent / f"heads_step-{step:05d}.pt"
                if step_path.exists() and not resumed:
                    raise FileExistsError(f"Refusing to overwrite retained checkpoint {step_path}")
                if step_path.exists():
                    # A crash may publish the next head before publishing its matching state.
                    # Resumption from the last committed state recomputes this orphaned step.
                    if step <= start_step or step_path.resolve() == Path(resumed["heads_path"]).resolve():
                        raise FileExistsError(f"Refusing to overwrite committed checkpoint {step_path}")
                    if step_path.parent.resolve() != Path(resumed["heads_path"]).parent.resolve():
                        raise FileExistsError(f"Refusing to overwrite a checkpoint from another run {step_path}")
                    print(f"[resume] replacing uncommitted later checkpoint {step_path}", flush=True)
                if any(not bool(torch.isfinite(value).all())
                       for component in ("disc", "value", "t_embed", "pooled_proj")
                       for value in state[component].values()):
                    raise RuntimeError("Refusing to save nonfinite head parameters")
                checkpoint_id = uuid.uuid4().hex
                state["meta"]["checkpoint_id"] = checkpoint_id
                atomic_torch_save(state, step_path)
                atomic_torch_save(state, a.out)
                # Publish the commit record LAST: head and optimizer/RNG cannot be mixed.
                atomic_torch_save({"schema": RESUME_SCHEMA, "checkpoint_id": checkpoint_id,
                    "model_identity": model_identity,
                    "step": step, "heads_path": str(step_path.resolve()),
                    "heads_sha256": file_sha256(step_path), "config": config,
                    "pool_selection": pool_selection, "train_indices": trn,
                    "validation_indices": val, "best_val_rank": best,
                    "optimizer": opt.state_dict(), "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all(), "python_rng": random.getstate(),
                    "args": {key: str(value) if isinstance(value, Path) else value
                             for key, value in vars(a).items()}},
                    Path(a.out).parent / "training_state.pt")
                print(f"[snapshot] {step_path} (step {step})", flush=True)
            else:
                torch.save(state, a.out)
            print(f"[save] {a.out} (step {step})", flush=True)

    validation_log = f"best val_rank={best:.3f}" if val else "validation=disabled"
    print(f"[done] total={a.steps} steps, session={a.steps-start_step} "
          f"in {(time.time()-t0)/60:.1f} min, {validation_log}",
          flush=True)
    trainer_module = ("dualheads.train" if backend_name == "zimage"
                      else "dualheads.train")
    print(f"[next] python -m {trainer_module} ... "
          f"{('--model_backend zimage --model ' + repr(a.model) + ' ') if backend_name == 'zimage' else ''}"
          f"--reward_fn {a.reward_fn!r} --reward_beta {a.reward_beta:g} "
          f"--init_heads {a.out}", flush=True)


if __name__ == "__main__":
    main()
