# -*- coding: utf-8 -*-
"""Sampler, paired reference pool, LoRA initialization and checkpoint loading.

Conventions shared with TDM-R1 so numbers stay comparable: the shift-3 sigma grid, the
512px/4-step protocol, and the checkpoint layout checkpoints/checkpoint-N/lora/tdm.
"""
import glob
import os
import shutil
import subprocess

import torch


# ---------------------------------------------------------------- code snapshot
def get_file_list():
    """Tracked and untracked-but-not-ignored files, without the prompt datasets."""
    tracked = subprocess.check_output('git ls-files -- ":!:dataset/*"', shell=True).splitlines()
    others = subprocess.check_output("git ls-files --others --exclude-standard", shell=True).splitlines()
    return [b.decode() for b in set(tracked) | set(others)]


def save_code_snapshot(model_path):
    """Copy the git-visible source tree into the run directory (skipped outside a git checkout)."""
    try:
        files = get_file_list()
    except (OSError, subprocess.CalledProcessError):
        print("[provenance] not a git checkout: no source snapshot", flush=True)
        return
    os.makedirs(model_path, exist_ok=True)
    for filename in files:
        if not os.path.exists(filename) or os.path.isdir(filename):
            continue
        destination = os.path.join(model_path, filename)
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        shutil.copyfile(filename, destination)


# ---------------------------------------------------------------- sigma grid & rollout
def sigma_grid(steps=4, shift=3.0):
    """Flow-shifted sigmas, descending, plus the terminal 0.
    u uniform in (0,1]: sigma = shift*u / (1 + (shift-1)*u).  steps=4, shift=3 gives
    [1.0, 0.9, 0.75, 0.5, 0.0], i.e. timesteps [999, 899, 749, 499]."""
    us = [(steps - i) / steps for i in range(steps)]
    sig = [shift * u / (1.0 + (shift - 1.0) * u) for u in us]
    return sig + [0.0]


@torch.no_grad()
def rollout(transformer, pe, pooled, *, steps=4, shift=3.0,
            generator=None, device="cuda", latent_shape=(16, 64, 64)):
    """Grouped few-step rollout. No CFG, no log-probs, no scheduler object.

    Predict x0-hat, then renoise toward the next sigma with FRESH noise (backsim) -- the same
    geometry training uses. Returns the final x0 latents (fp32)."""
    sig = sigma_grid(steps, shift)
    bsz = pe.shape[0]
    x = torch.randn((bsz, *latent_shape), device=device, dtype=torch.float32,
                    generator=generator)
    for i in range(steps):
        s = sig[i]
        t = torch.full((bsz,), s * 1000.0, device=device)
        with torch.autocast("cuda", torch.bfloat16):
            v = transformer(hidden_states=x.to(torch.bfloat16), timestep=t,
                            encoder_hidden_states=pe, pooled_projections=pooled,
                            return_dict=False)[0].float()
        x0 = x - s * v
        s_next = sig[i + 1]
        if s_next <= 0.0:
            x = x0
        else:
            eps = torch.randn(x.shape, device=device, dtype=torch.float32, generator=generator)
            x = (1.0 - s_next) * x0 + s_next * eps
    return x


def renoise(x0, sigma, generator=None):
    """Forward-diffuse a clean latent to noise level sigma (the backsim step used in training)."""
    sb = sigma.view(-1, 1, 1, 1)
    return (1.0 - sb) * x0 + sb * torch.randn(x0.shape, device=x0.device,
                                              dtype=x0.dtype, generator=generator)


# ---------------------------------------------------------------- paired real pool
def prompt_key(tokenizer, prompt):
    ids = tokenizer([prompt], padding="max_length", max_length=256, truncation=True,
                    return_tensors="pt").input_ids[0]
    return ids.numpy().tobytes()


def load_paired_pool(pool_dir, tokenizer, r_min=0.0, *, model_identity=None, latent_shape=None, key_fn=None,
                     pick="best", seed=0):
    """One reference latent per prompt from a reference pool, keyed by ``key_fn(prompt)``.

    The highest-reward draw is kept for each prompt (``pick="random"``: a uniformly random
    draw, seeded, i.e. an uncurated pool). ``r_min`` filters on the kept draw;
    prompts below it are simply absent (strict/coverage = caller masking on membership).

    In addition to the original one-prompt ``shard_*.pt`` files, accept compact
    ``packed_*.pt`` files containing parallel ``prompts``, ``latents`` and ``R`` arrays.
    """
    make_key = key_fn if key_fn is not None else lambda prompt: prompt_key(tokenizer, prompt)
    assert pick in ("best", "random"), pick
    g = torch.Generator().manual_seed(seed)

    def validate(shard, source):
        if model_identity is not None:
            from .metadata import validate_model_metadata
            validate_model_metadata(shard.get("meta", {}), model_identity,
                                    source=source, kind="pool")
        if latent_shape is not None:
            actual = tuple(shard["latents"].shape[1:])
            if actual != tuple(latent_shape):
                raise ValueError(f"{source}: pool latent shape {actual} != expected {tuple(latent_shape)}; "
                                 "encode the original images with the selected backend and resolution")

    packed = sorted(glob.glob(os.path.join(pool_dir, "packed_*.pt")))
    if packed:
        best, n_seen = {}, 0
        cands = {}
        for sp in packed:
            d = torch.load(os.path.realpath(sp), map_location="cpu", weights_only=True)
            validate(d, sp)
            assert d.get("schema") == "orthrus.paired_pool.packed.v1", \
                f"{sp}: unknown packed-pool schema {d.get('schema')!r}"
            latents, prompts, rewards = d["latents"], d["prompts"], d["R"].reshape(-1)
            assert len(prompts) == latents.shape[0] == rewards.numel(), \
                f"{sp}: prompts/latents/R length mismatch"
            for j, prompt in enumerate(prompts):
                n_seen += 1
                reward = float(rewards[j])
                key = make_key(prompt)
                if pick == "random":
                    cands.setdefault(key, []).append((reward, latents[j]))
                elif key not in best or reward > best[key][0]:
                    best[key] = (reward, latents[j].to(torch.float32))
        for key, cs in cands.items():
            reward, latent = cs[int(torch.randint(len(cs), (1,), generator=g))]
            best[key] = (reward, latent.to(torch.float32))
        pool = {key: latent for key, (reward, latent) in best.items() if reward >= r_min}
        assert pool, "r_min filtered out the whole packed pool"
        print(f"[pool] paired packed: kept {len(pool)}/{len(best)} prompts "
              f"from {n_seen} images ({pick}, R>={r_min})", flush=True)
        return pool

    shards = sorted(glob.glob(os.path.join(pool_dir, "shard_*.pt")))
    assert shards, f"no shards under {pool_dir}"
    pool, n_seen = {}, 0
    for sp in shards:
        d = torch.load(os.path.realpath(sp), map_location="cpu")
        validate(d, sp)
        assert "prompt" in d and "R" in d, f"{sp}: need per-prompt scored shards"
        n_seen += 1
        best = (int(torch.argmax(d["R"]).item()) if pick == "best"
                else int(torch.randint(len(d["R"]), (1,), generator=g)))
        if float(d["R"][best]) < r_min:
            continue
        k = make_key(d["prompt"])
        pool[k] = d["latents"][best].to(torch.float32)
    assert pool, "r_min filtered out the whole pool"
    print(f"[pool] paired: kept {len(pool)}/{n_seen} prompts "
          f"({pick}, R>={r_min})", flush=True)
    return pool


def draw_real(entry, n, device):
    """Repeat the prompt's reference latent ``n`` times."""
    return entry.to(device).unsqueeze(0).expand(n, -1, -1, -1).contiguous()


# ---------------------------------------------------------------- LoRA init
NARROW_TARGETS = ["attn.add_k_proj", "attn.add_q_proj", "attn.add_v_proj", "attn.to_add_out",
                  "attn.to_k", "attn.to_out.0", "attn.to_q", "attn.to_v"]


def _all_linear_names(model):
    return [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)
            and "lora" not in n]


def _canon(name):
    while name.startswith("base_model.model."):
        name = name[len("base_model.model."):]
    return name


def assert_loaded(transformer, tag):
    b = sum(p.abs().sum().item() for n, p in transformer.named_parameters() if "lora_B" in n)
    print(f"{tag}: sum|lora_B| = {b:.1f}", flush=True)
    assert b > 1.0, f"{tag}: adapter load was a silent no-op (lora_B all zero)!"


def _init_named_lora(transformer, path, r=32, alpha=64):
    """Start the wide `tdm` adapter from a diffusers-format LoRA (.safetensors, keys
    transformer.<module>.lora_{A,B}.weight, no alpha keys, i.e. applied at scale 1), e.g. the
    Tensorart SD3.5-M 4-step (PCM) LoRA. Targets are all linears plus every other module the file
    adapts (that LoRA also adapts the pos_embed conv); B is scaled by r/alpha so the initial
    delta equals the file's under our alpha."""
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file
    sd = {k.removeprefix("transformer."): v for k, v in load_file(path).items()}
    assert not any("alpha" in k for k in sd), f"{path}: per-module alpha keys are not handled"
    mods = {k.rsplit(".lora_", 1)[0] for k in sd}
    cfg = LoraConfig(r=r, lora_alpha=alpha, init_lora_weights="gaussian",
                     target_modules=sorted(set(_all_linear_names(transformer)) | mods))
    transformer = get_peft_model(transformer, cfg, adapter_name="tdm")
    hit = 0
    with torch.no_grad():
        for name, module in transformer.named_modules():
            n = _canon(name)
            if n not in mods:
                continue
            A, B = module.lora_A["tdm"].weight, module.lora_B["tdm"].weight
            src_a, src_b = sd[f"{n}.lora_A.weight"], sd[f"{n}.lora_B.weight"]
            assert src_a.shape == A.shape and src_b.shape == B.shape, (n, src_a.shape, A.shape)
            A.copy_(src_a.to(A.dtype))
            B.copy_(src_b.to(B.dtype) * (r / alpha))
            hit += 1
    assert hit == len(mods), f"{path}: matched {hit}/{len(mods)} modules"
    print(f"[lora] named init {os.path.basename(path)}: copied={hit} modules, B x {r / alpha:g}", flush=True)
    assert_loaded(transformer, "DH init (named LoRA)")
    return transformer


def init_lora(transformer, tdm_ckpt=""):
    """Build the trainable all-linear r=32 `tdm` adapter. tdm_ckpt: the TDM EMA .ckpt to start from
    (its narrow 8-projection LoRA is copied into the wide one), a diffusers-format .safetensors LoRA
    (see _init_named_lora), or "" for a fresh adapter with zero delta (the base model)."""
    from peft import LoraConfig, get_peft_model, PeftModel
    if tdm_ckpt.endswith(".safetensors"):
        return _init_named_lora(transformer, tdm_ckpt)
    cached = None
    if tdm_ckpt:
        narrow = LoraConfig(r=32, lora_alpha=64, init_lora_weights="gaussian",
                            target_modules=NARROW_TARGETS)
        transformer = get_peft_model(transformer, narrow, adapter_name="tdm")
        tp = [p for n, p in transformer.named_parameters() if p.requires_grad]
        ema = torch.load(tdm_ckpt, map_location="cpu")["ema_parameters"]
        assert len(tp) == len(ema), (len(tp), len(ema))
        with torch.no_grad():
            for p, e in zip(tp, ema):
                p.copy_(e.to(p.device, dtype=p.dtype))
        cached = {_canon(n): p.detach().clone()
                  for n, p in transformer.named_parameters() if "lora_" in n}
        while isinstance(transformer, PeftModel):
            transformer = transformer.unload()
    cfg = LoraConfig(r=32, lora_alpha=64, init_lora_weights="gaussian",
                     target_modules=_all_linear_names(transformer))
    transformer = get_peft_model(transformer, cfg, adapter_name="tdm")
    if cached is not None:
        hit = miss = 0
        with torch.no_grad():
            for n, p in transformer.named_parameters():
                if "lora_" not in n:
                    continue
                src = cached.get(_canon(n))
                if src is not None and src.shape == p.shape:
                    p.data.copy_(src.to(p.device, dtype=p.dtype))
                    hit += 1
                else:
                    miss += 1
        print(f"[lora] wide remap: copied={hit} kept_default={miss}", flush=True)
        assert_loaded(transformer, "DH init (wide remap)")
    return transformer


def load_trained(transformer, ckpt_dir, subdir="lora"):
    """Load a checkpoints/checkpoint-N written by dualheads.train, where ``subdir`` selects the LoRA
    ("lora": raw weights, "lora_ema": their EMA), or a released adapter folder holding
    adapter_config.json and adapter_model.safetensors directly."""
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    adir = ckpt_dir if os.path.exists(os.path.join(ckpt_dir, "adapter_config.json")) else os.path.join(ckpt_dir, subdir, "tdm")
    assert os.path.exists(os.path.join(adir, "adapter_config.json")), adir
    lcfg = LoraConfig.from_pretrained(adir)
    lcfg.inference_mode = False   # saved configs carry inference_mode=true, which would freeze the adapter
    transformer = get_peft_model(transformer, lcfg, adapter_name="tdm")
    sd = load_file(os.path.join(adir, "adapter_model.safetensors"))
    fixed = {}
    for k, v in sd.items():
        while k.startswith("base_model.model.base_model.model."):
            k = k[len("base_model.model."):]
        fixed[k] = v
    set_peft_model_state_dict(transformer, fixed, adapter_name="tdm")
    assert_loaded(transformer, f"ckpt {os.path.basename(ckpt_dir)}")
    return transformer
