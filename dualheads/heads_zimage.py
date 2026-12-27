"""Patch discriminator and value heads on the frozen Z-Image teacher.

The 30-layer Turbo backbone uses main-layer taps (7, 14, 21, 29), spanning
approximately quarter depth through the final layer. Widths come from its config
(3840 hidden channels and 2560 Qwen channels for the released model).

This wraps the basic single-image path of diffusers' ZImageTransformer2DModel:
each joint sequence is [image patches, image padding, caption, caption padding,
batch padding]. Only the first (latent H / patch_size) * (latent W / patch_size)
tokens form the head grid. The attention mask includes internal padding tokens,
so counting its nonzero entries would incorrectly retain padding and captions.

The caller controls the teacher's ``disable_adapter()`` context. Freezing weights
does not disable autograd: generator losses must differentiate through the raw
teacher into their latent input. Checkpointing is disabled during this feature
pass because backward can run after the caller has re-enabled the student LoRA.
The original checkpointing flag is restored even when a forward fails.
"""

from collections.abc import Sequence
import math

import torch
import torch.nn as nn


DEFAULT_TAPS = (7, 14, 21, 29)
HEAD_SCHEMA = "zimage_dualheads_v1"


def _backbone(transformer):
    """Obtain the raw model without depending on PEFT being installed."""
    get_base_model = getattr(transformer, "get_base_model", None)
    return get_base_model() if callable(get_base_model) else transformer


def default_taps(transformer):
    """Four roughly equally spaced main layers, or every layer in tiny models."""
    n_layers = len(_backbone(transformer).layers)
    if n_layers < 1:
        raise ValueError("Z-Image heads require at least one main transformer layer")
    if n_layers <= 4:
        return tuple(range(n_layers))
    start = n_layers // 4
    return tuple(start + i * (n_layers - 1 - start) // 3 for i in range(4))


def _dimensions(transformer):
    model = _backbone(transformer)
    config = model.config
    # Use the official basic-mode patch pair explicitly rather than relying on
    # a future change to the transformer's forward defaults.
    patch_size, f_patch_size = 2, 1
    pairs = zip(config.all_patch_size, config.all_f_patch_size)
    if (patch_size, f_patch_size) not in pairs:
        raise ValueError("Z-Image heads require the basic patch_size=2, f_patch_size=1 path")
    return int(config.dim), int(config.cap_feat_dim), patch_size, f_patch_size


def _validate_taps(transformer, taps):
    taps = tuple(default_taps(transformer) if taps is None else taps)
    n_layers = len(_backbone(transformer).layers)
    if not taps or len(set(taps)) != len(taps):
        raise ValueError("Z-Image taps must be nonempty and unique")
    if any(isinstance(tap, bool) or not isinstance(tap, int) or not 0 <= tap < n_layers for tap in taps):
        raise ValueError(f"Z-Image taps must be integer layer indices in [0, {n_layers})")
    return taps


def head_schema(transformer, taps=None, disc_min_ch=320, value_min_ch=320, cond_dim=256):
    """JSON-serializable identity used to reject incompatible head checkpoints."""
    hidden_dim, cap_dim, patch_size, f_patch_size = _dimensions(transformer)
    return {
        "schema": HEAD_SCHEMA,
        "hidden_dim": hidden_dim,
        "caption_dim": cap_dim,
        "in_channels": int(_backbone(transformer).config.in_channels),
        "n_layers": len(_backbone(transformer).layers),
        "taps": list(_validate_taps(transformer, taps)),
        "patch_size": patch_size,
        "f_patch_size": f_patch_size,
        "disc_min_ch": int(disc_min_ch),
        "value_min_ch": int(value_min_ch),
        "cond_dim": int(cond_dim),
        "conditioning": "sigma_and_mean_unpadded_qwen",
        "image_tokens": "basic_image_prefix_without_padding",
        "output": "sum_of_patch_logits",
    }


def _gn(channels):
    # Equal to the existing SD3 head normalization for its standard widths;
    # gcd also supports reduced widths and arbitrary valid models.
    return nn.GroupNorm(math.gcd(32, channels), channels)


class FiLM(nn.Module):
    def __init__(self, cond_dim, channels):
        super().__init__()
        self.to_ss = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 2 * channels))

    def forward(self, x, cond):
        scale, shift = self.to_ss(cond).chunk(2, dim=-1)
        return x * (1 + scale[..., None, None]) + shift[..., None, None]


class DiscTapHead(nn.Module):
    """Same head state-dict structure as SD3, with a configurable input width."""

    def __init__(self, hidden_dim, cond_dim, min_ch=320):
        super().__init__()
        self.in_norm = _gn(hidden_dim)
        self.film = FiLM(cond_dim, hidden_dim)
        self.trunk = nn.Sequential(
            nn.Conv2d(hidden_dim, 2 * min_ch, 3, 1, 1), _gn(2 * min_ch), nn.SiLU(),
            nn.Conv2d(2 * min_ch, min_ch, 3, 1, 1), _gn(min_ch), nn.SiLU(),
        )
        self.out = nn.Conv2d(min_ch, 1, 1, 1, 0)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, cond):
        if not torch.is_autocast_enabled(x.device.type):
            x = x.to(self.in_norm.weight.dtype)
            cond = cond.to(self.in_norm.weight.dtype)
        return self.out(self.trunk(self.film(self.in_norm(x), cond)))


class ValueTapHead(DiscTapHead):
    """Independent reward logits with the discriminator head architecture."""


class ZImageDualHeads(nn.Module):
    """Drop-in head interface using normalized sigma * 1000 as ``timestep``.

    ``prompt_embeds`` is a list of unpadded Qwen token matrices; ``pooled`` is
    their per-sample mean. Inputs are BCHW latents, outputs are B1(H/2)(W/2)
    patch logits. Disabled heads return None. The raw transformer's time is
    ``1 - sigma``, while FiLM explicitly conditions on ``sigma``.
    """

    def __init__(self, transformer, taps: Sequence[int] | None = None,
                 freeze_backbone=True, disc_min_ch=320, value_min_ch=320, cond_dim=256):
        super().__init__()
        from .backends import prepare_zimage_autocast

        # Standalone heads need the same installed-diffusers padding dtype fix
        # as the backend's student path; the helper is idempotent on raw models.
        prepare_zimage_autocast(transformer)
        self.tf = transformer
        self.schema = head_schema(transformer, taps, disc_min_ch, value_min_ch, cond_dim)
        if min(disc_min_ch, value_min_ch, cond_dim) < 1:
            raise ValueError("Head channel and conditioning widths must be positive")
        if freeze_backbone:
            self.tf.requires_grad_(False)
            self.tf.eval()
        self.taps = self.schema["taps"]
        self.hidden_dim = self.schema["hidden_dim"]
        self.cap_dim = self.schema["caption_dim"]
        self.patch_size = self.schema["patch_size"]
        self.f_patch_size = self.schema["f_patch_size"]
        self.t_embed = nn.Sequential(nn.Linear(1, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))
        self.pooled_proj = nn.Linear(self.cap_dim, cond_dim)
        self.disc_heads = nn.ModuleList([
            DiscTapHead(self.hidden_dim, cond_dim, disc_min_ch) for _ in self.taps
        ])
        self.value_heads = nn.ModuleList([
            ValueTapHead(self.hidden_dim, cond_dim, value_min_ch) for _ in self.taps
        ])

    def _cond(self, timestep, pooled):
        dtype = self.pooled_proj.weight.dtype
        sigma = timestep.to(dtype).reshape(-1, 1) / 1000.0
        return self.t_embed(sigma) + self.pooled_proj(pooled.to(dtype))

    @staticmethod
    def _to_grid(tokens, height, width):
        """Trim the basic-mode image prefix, excluding all padding and text."""
        n_image = height * width
        if tokens.ndim != 3 or tokens.shape[1] < n_image:
            raise ValueError("Z-Image tap output does not contain the expected image token grid")
        return tokens[:, :n_image].transpose(1, 2).reshape(tokens.shape[0], tokens.shape[2], height, width)

    def forward(self, latents, prompt_embeds, pooled, timestep,
                compute_disc=True, compute_value=True):
        if not compute_disc and not compute_value:
            return None, None
        if latents.ndim != 4 or latents.shape[0] < 1:
            raise ValueError("Z-Image heads expect a nonempty BCHW latent tensor")
        batch, channels, height, width = latents.shape
        if channels != self.schema["in_channels"]:
            raise ValueError("Z-Image latent channel count does not match the transformer")
        if height < self.patch_size or width < self.patch_size or height % self.patch_size or width % self.patch_size:
            raise ValueError("Z-Image latent height and width must be positive multiples of patch_size")
        if not isinstance(prompt_embeds, (list, tuple)) or len(prompt_embeds) != batch:
            raise ValueError("Z-Image prompt_embeds must contain one unpadded Qwen matrix per sample")
        if any(p.ndim != 2 or p.shape[0] < 1 or p.shape[1] != self.cap_dim for p in prompt_embeds):
            raise ValueError("Z-Image captions must have shape (nonzero token count, caption_dim)")
        if tuple(pooled.shape) != (batch, self.cap_dim):
            raise ValueError("Z-Image pooled conditioning must be the per-caption mean Qwen embedding")
        timestep = torch.as_tensor(timestep, device=latents.device, dtype=torch.float32).reshape(-1)
        if timestep.numel() == 1:
            timestep = timestep.expand(batch)
        elif timestep.numel() != batch:
            raise ValueError("Z-Image timestep must be scalar or contain one sigma * 1000 per sample")

        model = _backbone(self.tf)
        dtype = model.all_x_embedder[f"{self.patch_size}-{self.f_patch_size}"].weight.dtype
        latents = latents.to(dtype=dtype)
        # Match the native pipeline/backend caption input under autocast. In
        # particular, Qwen's BF16 embeddings need not be promoted with the FP32
        # latent input. Outside autocast, support standalone mixed-dtype callers.
        caption_dtype = None if torch.is_autocast_enabled(latents.device.type) else dtype
        captions = [p.to(device=latents.device, dtype=caption_dtype) for p in prompt_embeds]
        features, handles = {}, []
        checkpointing = model.gradient_checkpointing
        try:
            # Hook tensors stay attached to autograd. No checkpoint recomputation
            # may escape the caller's disabled-adapter teacher context.
            model.gradient_checkpointing = False
            for tap in self.taps:
                def capture(_module, _inputs, output, index=tap):
                    features[index] = output
                handles.append(model.layers[tap].register_forward_hook(capture))
            self.tf(
                x=list(latents.unsqueeze(2).unbind(0)),
                # Keep the native pipeline's FP32 subtraction order; 1-sigma
                # can round differently at nonbinary values such as sigma=.9.
                t=(1000.0 - timestep) / 1000.0,
                cap_feats=captions,
                patch_size=self.patch_size,
                f_patch_size=self.f_patch_size,
                return_dict=False,
            )
        finally:
            for handle in handles:
                handle.remove()
            model.gradient_checkpointing = checkpointing

        cond = self._cond(timestep, pooled.to(device=latents.device))
        disc_logits = 0.0 if compute_disc else None
        reward_logit = 0.0 if compute_value else None
        for index, tap in enumerate(self.taps):
            grid = self._to_grid(features.pop(tap), height // self.patch_size, width // self.patch_size)
            if compute_disc:
                disc_logits = disc_logits + self.disc_heads[index](grid, cond)
            if compute_value:
                reward_logit = reward_logit + self.value_heads[index](grid, cond)
        return disc_logits, reward_logit

    def cond_parameters(self):
        for module in (self.t_embed, self.pooled_proj):
            yield from module.parameters()

    def disc_parameters(self):
        yield from self.cond_parameters()
        yield from self.disc_heads.parameters()

    def value_parameters(self):
        yield from self.cond_parameters()
        yield from self.value_heads.parameters()

    def head_parameters(self):
        for module in (self.t_embed, self.pooled_proj, self.disc_heads, self.value_heads):
            yield from module.parameters()
