"""The two heads on the frozen SD3.5-M MMDiT: a discriminator and a reward head.

The frozen teacher MMDiT is the shared feature backbone (LADD-style taps). The image-token hidden
states after a few joint blocks are reshaped to the 32x32 grid, and each tap feeds two small conv
heads:

  - discriminator  d_phi   logit of reference vs. student sample (trained with BCE)
  - reward head    h_psi   logit of the reward-optimality probability (soft-label BCE)

Per-tap logits are summed. Each head input is GroupNorm'd, since activation scale grows with depth.
Every tap is FiLM-conditioned on the noise level and the pooled CLIP embedding. The output conv of
every tap head is zero-initialized, so a fresh head is inert.

Default taps {6, 12, 18, 22}: evenly spaced, all retaining text tokens (block 23 is image-only).
"""
from typing import List

import torch
import torch.nn as nn

HIDDEN = 1536          # MMDiT joint hidden dim (SD3.5-medium)
DEFAULT_TAPS = (6, 12, 18, 22)


def _gn(ch: int) -> nn.GroupNorm:
    return nn.GroupNorm(min(32, ch), ch)


class FiLM(nn.Module):
    """Per-channel scale/shift from a conditioning vector (timestep + pooled CLIP)."""

    def __init__(self, cond_dim: int, ch: int):
        super().__init__()
        self.to_ss = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 2 * ch))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.to_ss(cond).chunk(2, dim=-1)
        return x * (1 + scale[..., None, None]) + shift[..., None, None]


class DiscTapHead(nn.Module):
    """LADD-style disc head: GN(input)->FiLM->convs (keep spatial)->1x1 to per-patch logit."""

    def __init__(self, cond_dim: int, min_ch: int = 320):
        super().__init__()
        self.in_norm = _gn(HIDDEN)
        self.film = FiLM(cond_dim, HIDDEN)
        self.trunk = nn.Sequential(
            nn.Conv2d(HIDDEN, 2 * min_ch, 3, 1, 1), _gn(2 * min_ch), nn.SiLU(),
            nn.Conv2d(2 * min_ch, min_ch, 3, 1, 1), _gn(min_ch), nn.SiLU(),
        )
        self.out = nn.Conv2d(min_ch, 1, 1, 1, 0)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = self.film(self.in_norm(x), cond)
        return self.out(self.trunk(x))            # (B,1,H,W) per-patch logits


class ValueTapHead(DiscTapHead):
    """OCR reward head: the discriminator tap architecture with independent parameters."""


class DualHeads(nn.Module):
    """Wraps a frozen MMDiT; hooks tap blocks; produces discriminator and reward logits.

    forward(latents, prompt_embeds, pooled, timestep) ->
        disc_logits (B,1,H,W) summed over taps,
        reward_logit (B,1,H,W) summed over taps.
    """

    def __init__(self, transformer, taps: List[int] = DEFAULT_TAPS,
                 freeze_backbone: bool = True, disc_min_ch: int = 320,
                 value_min_ch: int = 320, cond_dim: int = 256):
        super().__init__()
        self.tf = transformer                       # shared feature backbone
        if freeze_backbone:
            # standalone use: freeze the raw teacher. When sharing a LoRA-wrapped
            # transformer with the generator, pass freeze_backbone=False (peft already
            # froze the base; the disc pass disables the adapter for teacher features).
            self.tf.requires_grad_(False)
            self.tf.eval()
        self.taps = list(taps)
        # conditioning: learned noise-level embedding + pooled CLIP projection -> cond vector
        self.t_embed = nn.Sequential(nn.Linear(1, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))
        self.pooled_proj = nn.Linear(2048, cond_dim)   # pooled CLIP dim = 2048
        self.disc_heads = nn.ModuleList([DiscTapHead(cond_dim, disc_min_ch) for _ in self.taps])
        self.value_heads = nn.ModuleList([ValueTapHead(cond_dim, value_min_ch) for _ in self.taps])
        self._feats = {}

    def _register(self):
        handles = []
        tapset = set(self.taps)
        for i, blk in enumerate(self.tf.transformer_blocks):
            if i in tapset:
                def hook(_m, _inp, out, idx=i):
                    hid = out[1] if isinstance(out, (tuple, list)) else out
                    self._feats[idx] = hid
                handles.append(blk.register_forward_hook(hook))
        return handles

    def _cond(self, timestep, pooled):
        dt = self.pooled_proj.weight.dtype
        t = timestep.to(dt).view(-1, 1) / 1000.0
        return self.t_embed(t) + self.pooled_proj(pooled.to(dt))

    @staticmethod
    def _to_grid(tokens: torch.Tensor) -> torch.Tensor:
        b, n, c = tokens.shape
        h = w = int(n ** 0.5)
        return tokens.transpose(1, 2).reshape(b, c, h, w)   # (B,C,H,W)

    def forward(self, latents, prompt_embeds, pooled, timestep,
                compute_disc=True, compute_value=True):
        latents = latents.to(next(self.tf.parameters()).dtype)   # autocast controls compute precision
        self._feats = {}
        handles = self._register()
        try:
            self.tf(hidden_states=latents, encoder_hidden_states=prompt_embeds,
                    pooled_projections=pooled, timestep=timestep, return_dict=False)
        finally:
            for h in handles:
                h.remove()
        cond = self._cond(timestep, pooled).to(latents.dtype)
        disc_logits, reward_logit = (0.0 if compute_disc else None), (0.0 if compute_value else None)
        for k, tap in enumerate(self.taps):
            grid = self._to_grid(self._feats[tap])
            if compute_disc:
                disc_logits = disc_logits + self.disc_heads[k](grid, cond)
            if compute_value:
                reward_logit = reward_logit + self.value_heads[k](grid, cond)
        return disc_logits, reward_logit

    def cond_parameters(self):
        for m in (self.t_embed, self.pooled_proj):
            yield from m.parameters()

    def disc_parameters(self):
        yield from self.cond_parameters()
        yield from self.disc_heads.parameters()

    def value_parameters(self):
        yield from self.cond_parameters()
        yield from self.value_heads.parameters()

    def head_parameters(self):
        for m in (self.t_embed, self.pooled_proj, self.disc_heads, self.value_heads):
            yield from m.parameters()
