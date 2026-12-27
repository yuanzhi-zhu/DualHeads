"""Model-specific loading and flow conventions for the shared DualHead loop.

SD3 keeps the original helper calls and precision. Z-Image exposes the same BCHW
latent and noise-to-clean flow interface, while its transformer receives C1HW
lists, unpadded Qwen captions, and the opposite time/output conventions.
"""
from functools import partial
import hashlib
import json
from pathlib import Path
from types import MethodType

import torch

from . import util as U


ZIMAGE_LORA_TARGETS = ["to_q", "to_k", "to_v", "to_out.0", "add_k_proj", "add_v_proj"]
ZIMAGE_EMA_SHA256 = "9bbf1c6860a6fc89f9a52b28c5453259c3a225b33599626042ea1e6d202d3a53"


def _base_transformer(transformer):
    """Access configuration without making its identity depend on PEFT wrapping."""
    return transformer.get_base_model() if hasattr(transformer, "get_base_model") else transformer


def _prepare_zimage_sequence(self, feats, pos_ids, inner_pad_mask, pad_token,
                            noise_mask=None, device=None):
    # Native indexed assignment does not autocast its source: the embedded
    # features are BF16 under autocast, while the frozen pad parameter is FP32.
    # Cast this argument only, keeping all stored parameters and gradients intact.
    return self._dualhead_original_prepare_sequence(
        feats, pos_ids, inner_pad_mask, pad_token.to(dtype=feats[0].dtype), noise_mask, device)


def prepare_zimage_autocast(transformer):
    """Idempotent, instance-local compatibility for FP32 Z-Image with autocast.

    The installed diffusers implementation assigns an FP32 padding parameter to
    BF16 feature slices without casting it. Wrap only that argument boundary;
    this changes neither package files nor parameter storage precision.
    """
    model = _base_transformer(transformer)
    original = getattr(model, "_prepare_sequence", None)
    if original is not None and not hasattr(model, "_dualhead_original_prepare_sequence"):
        model._dualhead_original_prepare_sequence = original
        model._prepare_sequence = MethodType(_prepare_zimage_sequence, model)
    return transformer


def _config_identity(module):
    config = module.config
    config = config.to_dict() if hasattr(config, "to_dict") else dict(config)
    # Loader bookkeeping changes when a model is moved or PEFT is installed;
    # these fields do not describe the architecture or latent representation.
    config = {k: v for k, v in config.items() if not k.startswith("_")}
    serialized = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return {"class": type(module).__name__,
            "sha256": hashlib.sha256(serialized.encode()).hexdigest()}


def _model_location(model, transformer):
    path = Path(model).expanduser()
    revision = None
    if path.exists():
        path = path.resolve()
        canonical = str(path)
        if path.parent.name == "snapshots":
            revision = path.name
    else:
        canonical = str(model)
        # Resolve a cached repository name without fetching any files. The same
        # snapshot then has one identity whether selected by repo ID or path.
        try:
            from huggingface_hub import snapshot_download
            path = Path(snapshot_download(str(model), local_files_only=True)).resolve()
            canonical = str(path)
            if path.parent.name == "snapshots":
                revision = path.name
        except (OSError, ValueError):
            pass
    revision = revision or getattr(transformer.config, "_commit_hash", None)
    return canonical, revision


def _sigma_batch(sigma, x):
    sigma = torch.as_tensor(sigma, device=x.device, dtype=torch.float32)
    if sigma.numel() == 1:
        return sigma.reshape(1).expand(x.shape[0])
    if sigma.numel() != x.shape[0]:
        raise ValueError(f"Expected one sigma per latent, got {sigma.numel()} for {x.shape[0]}")
    return sigma.reshape(x.shape[0])


def _init_zimage_lora(transformer, checkpoint=""):
    """Official rank/targets and EMA traversal order, under the shared `tdm` name."""
    from peft import LoraConfig, get_peft_model

    if checkpoint:
        digest = hashlib.sha256()
        with open(checkpoint, "rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != ZIMAGE_EMA_SHA256:
            raise ValueError("Z-Image init must be the verified official tdmr1_zimage_ema.ckpt; "
                             "use resume_dir for a trained DualHead checkpoint")
    config = LoraConfig(r=32, lora_alpha=64, init_lora_weights="gaussian",
                        target_modules=ZIMAGE_LORA_TARGETS)
    transformer = get_peft_model(transformer, config, adapter_name="tdm")
    transformer.set_adapter("tdm")
    if checkpoint:
        parameters = [(name, p) for name, p in transformer.named_parameters()
                      if ".tdm." in name and p.requires_grad]
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        ema = state.get("ema_parameters")
        if not isinstance(ema, (list, tuple)) or not parameters or len(parameters) != len(ema):
            raise ValueError("Official Z-Image EMA adapter parameter count mismatch")
        # Validate everything before the first mutation; tensors are positional
        # in the official checkpoint, matching named_parameters traversal order.
        for (name, parameter), value in zip(parameters, ema):
            if (not torch.is_tensor(value) or parameter.shape != value.shape
                    or not torch.isfinite(value).all()):
                raise ValueError(f"Official Z-Image EMA shape/nonfinite mismatch at {name}")
        with torch.no_grad():
            for (_, parameter), value in zip(parameters, ema):
                parameter.copy_(value.to(device=parameter.device, dtype=parameter.dtype))
        U.assert_loaded(transformer, "DH init (official Z-Image EMA)")
    return transformer


class SD3Backend:
    name = "sd3"

    def __init__(self, pipe, model, device):
        self.pipe = pipe
        self.transformer = pipe.transformer
        self.device = torch.device(device)
        self.model = str(model)
        self._latent_channels = int(pipe.vae.config.latent_channels)
        self._downsample = int(pipe.vae_scale_factor)
        self._identity = None

    @torch.no_grad()
    def encode(self, prompts):
        pe, _, pooled, _ = self.pipe.encode_prompt(
            prompt=prompts, prompt_2=None, prompt_3=None,
            do_classifier_free_guidance=False, max_sequence_length=128, device=self.device)
        return pe, pooled

    @staticmethod
    def repeat_condition(pe, pooled, n):
        if len(pe) != 1 or pooled.shape[0] != 1:
            raise ValueError("repeat_condition expects one encoded prompt")
        return pe.expand(n, -1, -1).contiguous(), pooled.expand(n, -1).contiguous()

    @staticmethod
    def slice_condition(pe, pooled, start, end):
        return pe[start:end], pooled[start:end]

    def prompt_key(self, prompt):
        return U.prompt_key(self.pipe.tokenizer, prompt)

    def latent_shape(self, resolution):
        resolution = int(resolution)
        patch_size = int(_base_transformer(self.transformer).config.patch_size)
        if resolution <= 0 or resolution % (self._downsample * patch_size):
            raise ValueError(f"Resolution must be positive and divisible by "
                             f"{self._downsample * patch_size}")
        edge = resolution // self._downsample
        return self._latent_channels, edge, edge

    def velocity(self, x, pe, pooled, sigma):
        timestep = _sigma_batch(sigma, x) * 1000.0
        return self.transformer(
            hidden_states=x.to(torch.bfloat16), timestep=timestep,
            encoder_hidden_states=pe, pooled_projections=pooled,
            return_dict=False)[0].float()

    @torch.no_grad()
    def rollout(self, pe, pooled, steps=4, shift=3.0, resolution=512,
                generator=None, sampler="lcm"):
        if sampler == "lcm":
            rollout = U.rollout
        elif sampler == "euler":
            from .sampling import rollout_euler
            rollout = rollout_euler
        else:
            raise ValueError(f"Unknown sampler: {sampler}")
        return rollout(self.transformer, pe, pooled, steps=steps, shift=shift,
                       generator=generator, device=self.device,
                       latent_shape=self.latent_shape(resolution))

    @torch.no_grad()
    def decode_to_pil(self, x):
        vae = self.pipe.vae
        image = vae.decode(x.to(vae.dtype) / vae.config.scaling_factor
                           + vae.config.shift_factor, return_dict=False)[0]
        return self.pipe.image_processor.postprocess(image.float(), output_type="pil")

    def build_heads(self):
        from .heads_sd3 import DEFAULT_TAPS, DualHeads
        return DualHeads(self.transformer, taps=DEFAULT_TAPS, freeze_backbone=False,
                         disc_min_ch=320, value_min_ch=320).to(self.device)

    def _head_schema(self):
        from .heads_sd3 import DEFAULT_TAPS, HIDDEN
        return {"version": "dualhead.sd3.heads.v1", "taps": list(DEFAULT_TAPS),
                "hidden_dim": HIDDEN, "pooled_dim": 2048, "cond_dim": 256,
                "disc_min_ch": 320, "value_min_ch": 320,
                "conditioning": "sigma_and_pooled_clip", "token_layout": "image_only"}

    def _conditioning_identity(self):
        return {"max_sequence_length": 128, "prompt_key": "token_ids256",
                "pooled": "clip"}

    def identity(self):
        if self._identity is None:
            transformer = _base_transformer(self.transformer)
            model, revision = _model_location(self.model, transformer)
            vae = self.pipe.vae
            self._identity = {
                "model_backend": self.name, "model": model, "revision": revision,
                "transformer_config": _config_identity(transformer),
                "latent": {"layout": "BCHW", "channels": self._latent_channels,
                           "downsample": self._downsample,
                           "scaling_factor": float(vae.config.scaling_factor),
                           "shift_factor": float(vae.config.shift_factor),
                           "vae_config": _config_identity(vae)},
                "head_schema": self._head_schema(),
                "conditioning": self._conditioning_identity(),
            }
        # Callers may add sampling metadata to their copy, never to the identity.
        return json.loads(json.dumps(self._identity))


class ZImageBackend(SD3Backend):
    name = "zimage"

    def __init__(self, pipe, model, device):
        super().__init__(pipe, model, device)
        prepare_zimage_autocast(self.transformer)

    @torch.no_grad()
    def encode(self, prompts):
        # The installed official encoder applies Qwen's chat template and masks
        # padding before returning captions. Copy lists because it edits them.
        prompts = [prompts] if isinstance(prompts, str) else list(prompts)
        pe, _ = self.pipe.encode_prompt(
            prompt=prompts, device=self.device, do_classifier_free_guidance=False,
            max_sequence_length=512)
        if not pe or any(cap.ndim != 2 or cap.shape[0] == 0 for cap in pe):
            raise ValueError("Z-Image must return nonempty, unpadded caption tensors")
        pooled = torch.stack([cap.float().mean(dim=0) for cap in pe])
        return pe, pooled

    @staticmethod
    def repeat_condition(pe, pooled, n):
        if len(pe) != 1 or pooled.shape[0] != 1:
            raise ValueError("repeat_condition expects one encoded prompt")
        return list(pe) * n, pooled.repeat(n, 1)

    def prompt_key(self, prompt):
        # The official encoder admits 512 tokens including its chat template.
        # A 256-token SD3 key would silently merge distinct long Z-Image prompts.
        return str(prompt).encode("utf-8")

    def _conditioning_identity(self):
        return {"max_sequence_length": 512, "prompt_key": "full_utf8",
                "prompt_template": "qwen_chat_user_generation_thinking",
                "hidden_state": -2, "pooled": "mean_unpadded_qwen_float32",
                "implementation": "zimage_fp32_autocast_pad_argument_v1"}

    def latent_shape(self, resolution):
        # Installed Z-Image forward defaults to spatial patch size 2 and one
        # frame. Reject rounding rather than silently changing pool geometry.
        resolution = int(resolution)
        if resolution <= 0 or resolution % (self._downsample * 2):
            raise ValueError(f"Z-Image resolution must be positive and divisible by "
                             f"{self._downsample * 2}")
        edge = resolution // self._downsample
        return self._latent_channels, edge, edge

    def velocity(self, x, pe, pooled, sigma):
        if x.ndim != 4 or len(pe) != x.shape[0]:
            raise ValueError("Z-Image velocity needs BCHW latents and one caption per latent")
        # FP32 parameters with BF16 autocast is the training policy. Match the
        # installed pipeline's latent cast; captions retain encoder precision.
        typed = x.to(next(self.transformer.parameters()).dtype).unsqueeze(2)
        # Algebraically 1 - sigma; use the native pipeline's operation order so
        # float32 rounding also matches (notably at sigma=0.9).
        time = (1000.0 - _sigma_batch(sigma, x) * 1000.0) / 1000.0
        raw = self.transformer(
            list(typed.unbind(dim=0)), time, pe,
            return_dict=False)[0]
        return -torch.stack([value.float() for value in raw], dim=0).squeeze(2)

    @torch.no_grad()
    def rollout(self, pe, pooled, steps=4, shift=3.0, resolution=512,
                generator=None, sampler="lcm"):
        if steps < 1 or shift <= 0:
            raise ValueError("steps and shift must be positive")
        if sampler not in ("lcm", "euler"):
            raise ValueError(f"Unknown sampler: {sampler}")
        # The native scheduler subtracts float32 sigmas. Preserve that rounding
        # for exact Euler parity; Python-float subtraction can differ by an ULP.
        sigmas = torch.tensor(U.sigma_grid(steps, shift), device=self.device, dtype=torch.float32)
        x = torch.randn((len(pe), *self.latent_shape(resolution)), device=self.device,
                        dtype=torch.float32, generator=generator)
        # Use exactly `steps` transformer calls: the terminal sigma is a target,
        # never an extra model evaluation on an already completed sample.
        for sigma, sigma_next in zip(sigmas, sigmas[1:]):
            with torch.autocast("cuda", torch.bfloat16, enabled=x.device.type == "cuda"):
                velocity = self.velocity(x, pe, pooled, sigma)
            if sampler == "euler":
                x = x + (sigma_next - sigma) * velocity
                continue
            x0 = x - sigma * velocity
            if sigma_next <= 0.0:
                x = x0
            else:
                noise = torch.randn(x.shape, device=self.device, dtype=torch.float32,
                                    generator=generator)
                x = (1.0 - sigma_next) * x0 + sigma_next * noise
        return x

    def build_heads(self):
        from .heads_zimage import ZImageDualHeads
        return ZImageDualHeads(self.transformer, freeze_backbone=False,
                               disc_min_ch=320, value_min_ch=320,
                               cond_dim=256).to(self.device)

    def _head_schema(self):
        from .heads_zimage import head_schema
        return head_schema(self.transformer, disc_min_ch=320, value_min_ch=320, cond_dim=256)


def create_backend(name, model, device, *, init_ckpt="", resume_dir=None, lora_subdir="lora", trainable=True,
                   gradient_checkpointing=False):
    """Load with FP32 transformer/LoRA/VAE and BF16 text; Z assets must be local.

    A frozen backend with neither initialization nor resume loads the raw teacher
    for head pretraining. Other cases install the shared `tdm` adapter. Checkpoint
    model metadata must be validated by the caller before selecting resume_dir.
    """
    if name not in ("sd3", "zimage"):
        raise ValueError(f"Unknown model backend: {name!r}")
    # Resume overrides initialization, as in the original trainer; existing job
    # scripts replay the original --init argument when adding --resume.
    if name == "sd3" and init_ckpt and not resume_dir and not init_ckpt.endswith(".safetensors"):
        # Legacy TDM EMA files predate backend metadata. New identified files
        # must never pass through that legacy path with the wrong architecture.
        initialization = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        if isinstance(initialization, dict):
            identity = initialization.get("model_identity") or {}
            if not isinstance(identity, dict):
                raise ValueError("SD3 initialization model_identity must be a dictionary")
            family = identity.get("model_backend", initialization.get("model_backend", "sd3"))
            if family != "sd3":
                raise ValueError(f"SD3 initialization has incompatible model_backend={family!r}")
        del initialization
    if name == "sd3":
        from diffusers import StableDiffusion3Pipeline
        pipe = StableDiffusion3Pipeline.from_pretrained(model, variant="fp16")
        encoders = (pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3)
        backend_class = SD3Backend
    else:
        from diffusers import ZImagePipeline
        pipe = ZImagePipeline.from_pretrained(model, torch_dtype=torch.float32,
                                             local_files_only=True)
        encoders = (pipe.text_encoder,)
        backend_class = ZImageBackend
    for encoder in encoders:
        encoder.to(dtype=torch.bfloat16)
    pipe.to(device)
    pipe.vae.requires_grad_(False)
    if trainable or name == "zimage":
        # The existing SD3 trainer slices decode batches, while eval does not.
        pipe.vae.enable_slicing()
    for encoder in encoders:
        encoder.requires_grad_(False)
    pipe.transformer.requires_grad_(False)
    if resume_dir:
        pipe.transformer = U.load_trained(pipe.transformer, resume_dir, subdir=lora_subdir)
    elif trainable or init_ckpt:
        pipe.transformer = (U.init_lora(pipe.transformer, tdm_ckpt=init_ckpt)
                            if name == "sd3" else _init_zimage_lora(pipe.transformer, init_ckpt))
    if not trainable:
        pipe.transformer.requires_grad_(False)
        pipe.transformer.eval()
    if gradient_checkpointing:
        from torch.utils.checkpoint import checkpoint
        # Reentrant checkpointing loses gradients when the teacher's feature
        # inputs are frozen. ZImageDualHeads additionally handles adapter state.
        pipe.transformer.enable_gradient_checkpointing(
            gradient_checkpointing_func=partial(checkpoint, use_reentrant=False))
    return backend_class(pipe, model, device)
