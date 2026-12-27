"""Evaluation-only sampler alternatives; training continues to use util.rollout."""
import torch

from .util import sigma_grid


@torch.no_grad()
def rollout_euler(transformer, pe, pooled, *, steps=4, shift=3.0,
                  generator=None, device="cuda", latent_shape=(16, 64, 64)):
    """Flow-matching Euler ODE on the existing shifted grid, without CFG.

    Matches the LCM rollout's initial noise, precision, and model timesteps.
    Only the transition changes: x_next = x + (sigma_next - sigma) * velocity.
    No fresh noise is drawn after initialization.
    """
    if steps < 1 or shift <= 0:
        raise ValueError("steps and shift must be positive")
    sigmas = sigma_grid(steps, shift)
    batch_size = pe.shape[0]
    x = torch.randn((batch_size, *latent_shape), device=device, dtype=torch.float32,
                    generator=generator)
    for sigma, sigma_next in zip(sigmas, sigmas[1:]):
        timestep = torch.full((batch_size,), sigma * 1000.0, device=device)
        with torch.autocast("cuda", torch.bfloat16, enabled=x.device.type == "cuda"):
            velocity = transformer(
                hidden_states=x.to(torch.bfloat16), timestep=timestep,
                encoder_hidden_states=pe, pooled_projections=pooled,
                return_dict=False,
            )[0].float()
        x = x + (sigma_next - sigma) * velocity
    return x
