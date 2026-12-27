"""Offline HPSv3 inference with the existing Transformers environment.

The image/prompt contract and reward model follow MizzenAI/HPSv3 commit
bd0c5fcb5f587617b0169c07222ab78d01e2f3c2 (MIT): inference.py,
dataset/{data_collator_qwen,utils}.py, and model/qwen2vl_trainer.py.
Only still-image inference is implemented; no optional training dependencies,
qwen_vl_utils package, remote code, or base Qwen model weights are required.

Transformers 4.56 moved the original model.* and visual.* modules underneath
model.language_model.* and model.visual.*. See its documented
Qwen2VLForConditionalGeneration._checkpoint_conversion_mapping. Crucially, the
official reward forward uses ordinary sequence positions, not get_rope_index.

Upstream license:
MIT License
Copyright (c) 2024 HPSv3 Team
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from transformers import AutoProcessor, Qwen2VLConfig, Qwen2VLForConditionalGeneration


_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = _ROOT / "reward_ckpts" / "HPSv3" / "HPSv3.safetensors"
DEFAULT_PROCESSOR = _ROOT / "reward_ckpts" / "HPSv3" / "qwen2_vl"
REWARD_TOKEN = "<|Reward|>"
IMAGE_PIXELS = 256 * 28 * 28

# Exact upstream evaluation instruction and suffix, including whitespace.
INSTRUCTION = '\nYou are tasked with evaluating a generated image based on Visual Quality and Text Alignment and give a overall score to estimate the human preference. Please provide a rating from 0 to 10, with 0 being the worst and 10 being the best. \n\n**Visual Quality:**  \nEvaluate the overall visual quality of the image. The following sub-dimensions should be considered:\n- **Reasonableness:** The image should not contain any significant biological or logical errors, such as abnormal body structures or nonsensical environmental setups.\n- **Clarity:** Evaluate the sharpness and visibility of the image. The image should be clear and easy to interpret, with no blurring or indistinct areas.\n- **Detail Richness:** Consider the level of detail in textures, materials, lighting, and other visual elements (e.g., hair, clothing, shadows).\n- **Aesthetic and Creativity:** Assess the artistic aspects of the image, including the color scheme, composition, atmosphere, depth of field, and the overall creative appeal. The scene should convey a sense of harmony and balance.\n- **Safety:** The image should not contain harmful or inappropriate content, such as political, violent, or adult material. If such content is present, the image quality and satisfaction score should be the lowest possible. \n\n**Text Alignment:**  \nAssess how well the image matches the textual prompt across the following sub-dimensions:\n- **Subject Relevance** Evaluate how accurately the subject(s) in the image (e.g., person, animal, object) align with the textual description. The subject should match the description in terms of number, appearance, and behavior.\n- **Style Relevance:** If the prompt specifies a particular artistic or stylistic style, evaluate how well the image adheres to this style.\n- **Contextual Consistency**: Assess whether the background, setting, and surrounding elements in the image logically fit the scenario described in the prompt. The environment should support and enhance the subject without contradictions.\n- **Attribute Fidelity**: Check if specific attributes mentioned in the prompt (e.g., colors, clothing, accessories, expressions, actions) are faithfully represented in the image. Minor deviations may be acceptable, but critical attributes should be preserved.\n- **Semantic Coherence**: Evaluate whether the overall meaning and intent of the prompt are captured in the image. The generated content should not introduce elements that conflict with or distort the original description.\nTextual prompt - {text_prompt}\n\n\n'
REWARD_SUFFIX = '\nPlease provide the overall ratings of this image: <|Reward|>\n\nEND\n'


def smart_resize(height, width):
    """Official HPSv3/Qwen still-image resize: factor 28, 200704 pixels."""
    if height <= 0 or width <= 0 or max(height, width) / min(height, width) > 200:
        raise ValueError("HPSv3 images must be nonempty with aspect ratio at most 200")
    factor = 28
    resized_h = max(factor, round(height / factor) * factor)
    resized_w = max(factor, round(width / factor) * factor)
    if resized_h * resized_w > IMAGE_PIXELS:
        scale = math.sqrt(height * width / IMAGE_PIXELS)
        resized_h = math.floor(height / scale / factor) * factor
        resized_w = math.floor(width / scale / factor) * factor
    elif resized_h * resized_w < IMAGE_PIXELS:
        scale = math.sqrt(IMAGE_PIXELS / (height * width))
        resized_h = math.ceil(height * scale / factor) * factor
        resized_w = math.ceil(width * scale / factor) * factor
    return resized_h, resized_w


def _pil_image(image):
    if isinstance(image, (str, Path)):
        # Local paths only: never fetch arbitrary URLs during training.
        with Image.open(image) as opened:
            return opened.convert("RGB")
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if torch.is_tensor(image):
        image = image.detach().cpu()
        if image.ndim != 3 or image.shape[0] != 3:
            raise ValueError("HPSv3 tensor images must be CHW RGB")
        if image.is_floating_point():
            image = image.float()
        image = image.permute(1, 2, 0).numpy()
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("HPSv3 array images must be HWC RGB")
    if image.dtype != np.uint8:
        if not np.issubdtype(image.dtype, np.floating):
            raise ValueError("HPSv3 pixels must be uint8 or floating values in [0,1]")
        if not np.isfinite(image).all() or np.any(image < 0) or np.any(image > 1):
            raise ValueError("HPSv3 floating pixels must be finite and in [0,1]")
        image = np.rint(image * 255).astype(np.uint8)
    return Image.fromarray(image).convert("RGB")


def prepare_messages(images, prompts):
    """Prepare the exact native still-image/chat contract before AutoProcessor."""
    if isinstance(prompts, str):
        raise ValueError("HPSv3 prompts must be a sequence, not one string")
    prompts = list(prompts)
    if isinstance(images, (Image.Image, str, Path)):
        images = [images]
    elif isinstance(images, np.ndarray) and images.ndim == 3:
        images = images[None]
    elif torch.is_tensor(images) and images.ndim == 3:
        images = images.unsqueeze(0)
    images = list(images)
    if not images or len(images) != len(prompts):
        raise ValueError("HPSv3 requires one prompt for each image and a nonempty batch")
    messages, resized = [], []
    for image, prompt in zip(images, prompts):
        if not isinstance(prompt, str) or REWARD_TOKEN in prompt:
            raise ValueError("HPSv3 prompts must be strings without the reserved reward token")
        image = _pil_image(image)
        height, width = smart_resize(image.height, image.width)
        image = image.resize((width, height), resample=Image.Resampling.BICUBIC)
        resized.append(image)
        messages.append([{"role": "user", "content": [
            {"type": "image", "image": image,
             "min_pixels": IMAGE_PIXELS, "max_pixels": IMAGE_PIXELS},
            {"type": "text", "text": INSTRUCTION.format(text_prompt=prompt) + REWARD_SUFFIX},
        ]}])
    return messages, resized


def modern_checkpoint_key(key):
    """Apply only the documented old-to-new Qwen2-VL module renames."""
    if key.startswith("visual."):
        return "model." + key
    if key.startswith("model.") and not key.startswith(("model.language_model.", "model.visual.")):
        return "model.language_model." + key[len("model."):]
    return key


def remap_checkpoint(state):
    mapped = {}
    for key, value in state.items():
        target = modern_checkpoint_key(key)
        if target in mapped:
            raise ValueError(f"duplicate HPSv3 checkpoint key after conversion: {target}")
        mapped[target] = value
    return mapped


class HPSv3RewardModel(Qwen2VLForConditionalGeneration):
    """Qwen2-VL + native two-output ranknet head, with ordinary text positions."""

    def __init__(self, config, reward_token_id):
        super().__init__(config)
        self.reward_token_id = int(reward_token_id)
        self.rm_head = nn.Sequential(
            nn.Linear(config.text_config.hidden_size, 1024), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(1024, 16), nn.ReLU(), nn.Linear(16, 2),
        ).float()

    def forward(self, input_ids, attention_mask=None, pixel_values=None,
                image_grid_thw=None, **kwargs):
        unexpected = set(kwargs) - {"return_dict"}
        if unexpected:
            raise ValueError(f"unsupported HPSv3 processor/model inputs: {sorted(unexpected)}")
        mask = input_ids.eq(self.reward_token_id)
        if not bool(mask.sum(dim=1).eq(1).all()):
            raise ValueError("HPSv3 requires exactly one reward token in each tokenized sample")
        inputs_embeds = self.model.language_model.embed_tokens(input_ids)
        if pixel_values is not None:
            visual = self.model.visual
            image_embeds = visual(pixel_values.to(dtype=visual.dtype), grid_thw=image_grid_thw)
            image_mask = input_ids.eq(self.config.image_token_id)
            if int(image_mask.sum()) != image_embeds.shape[0]:
                raise ValueError("HPSv3 image placeholder count does not match image features")
            inputs_embeds = inputs_embeds.masked_scatter(
                image_mask.unsqueeze(-1).expand_as(inputs_embeds),
                image_embeds.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype),
            )
        elif bool(input_ids.eq(self.config.image_token_id).any()):
            raise ValueError("HPSv3 image placeholders require pixel_values")
        # Do not call self.model(): its multimodal get_rope_index changes native
        # HPSv3 semantics. The original self.model was the text-only model.
        hidden = self.model.language_model(
            inputs_embeds=inputs_embeds, attention_mask=attention_mask,
            position_ids=None, use_cache=False, return_dict=True,
        ).last_hidden_state
        # The native MLP is pointwise; selecting its one reward position first
        # avoids computing the head over the long instruction/image sequence.
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            logits = self.rm_head(hidden[mask].float())
        return {"logits": logits}


def _strict_load(model, state):
    """Validate all keys and shapes before assigning any checkpoint tensor."""
    state = remap_checkpoint(state)
    expected = model.state_dict()
    missing = set(expected) - set(state)
    extra = set(state) - set(expected)
    wrong = [key for key in expected.keys() & state.keys()
             if expected[key].shape != state[key].shape]
    if missing or extra or wrong:
        raise ValueError(f"incompatible HPSv3 checkpoint: missing={sorted(missing)}, "
                         f"unexpected={sorted(extra)}, shape_mismatch={sorted(wrong)}")
    model.load_state_dict(state, strict=True, assign=True)


class HPSv3Scorer:
    """Frozen offline HPSv3 scorer returning native, unnormalized mu scores."""

    def __init__(self, device=None, *, checkpoint_path=None, processor_path=None):
        from accelerate import init_empty_weights
        from safetensors.torch import load_file

        checkpoint_path = Path(checkpoint_path or DEFAULT_CHECKPOINT)
        processor_path = Path(processor_path or DEFAULT_PROCESSOR)
        if not checkpoint_path.is_file() or not (processor_path / "config.json").is_file():
            raise FileNotFoundError(f"HPSv3 needs its full checkpoint {checkpoint_path} and "
                                    f"local Qwen2-VL processor/config at {processor_path}")
        self.processor = AutoProcessor.from_pretrained(
            str(processor_path), local_files_only=True, trust_remote_code=False,
            padding_side="right", use_fast=False,
        )
        self.processor.tokenizer.add_special_tokens({"additional_special_tokens": [REWARD_TOKEN]})
        reward_id = self.processor.tokenizer.convert_tokens_to_ids(REWARD_TOKEN)
        config = Qwen2VLConfig.from_pretrained(str(processor_path), local_files_only=True)
        config.text_config.vocab_size = len(self.processor.tokenizer)
        config.text_config.pad_token_id = self.processor.tokenizer.pad_token_id
        config.pad_token_id = self.processor.tokenizer.pad_token_id
        config._attn_implementation = "sdpa"
        config.use_cache = False
        with init_empty_weights(include_buffers=False):
            self.model = HPSv3RewardModel(config, reward_id)
        _strict_load(self.model, load_file(str(checkpoint_path), device="cpu"))
        # Official train.py explicitly calls model.to(BF16), including rotary
        # buffers, and then rm_head.to(FP32). Retain that buffer policy; casting
        # components separately also avoids rounding an already-FP32 head.
        self.model.model.to(dtype=torch.bfloat16)
        self.model.lm_head.to(dtype=torch.bfloat16)
        self.model.rm_head.float()
        self.model.requires_grad_(False).eval()
        self.device = torch.device("cpu")
        self._defer_device = device is None
        if device is not None:
            self._move_to(device)

    def _move_to(self, device):
        device = torch.device(device)
        if device != self.device:
            self.model.to(device=device)
            self.device = device
        self._defer_device = False
        return self

    def prepare_batch(self, images, prompts):
        messages, images = prepare_messages(images, prompts)
        batch = self.processor(
            text=self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
            images=images, padding=True, return_tensors="pt", videos_kwargs={"do_rescale": True},
        )
        return {key: value.to(self.device) if torch.is_tensor(value) else value
                for key, value in batch.items()}

    @torch.inference_mode()
    def __call__(self, images, prompts):
        if self._defer_device:
            device = images.device if torch.is_tensor(images) else torch.device(
                "cuda" if torch.cuda.is_available() else "cpu")
            self._move_to(device)
        batch = self.prepare_batch(images, prompts)
        # Ignore any surrounding generator autocast policy: backbone BF16 and
        # reward MLP FP32 are explicit, fixed scorer inference semantics.
        with torch.autocast(device_type=self.device.type, enabled=False):
            logits = self.model(**batch)["logits"]
        scores = logits[:, 0].float()
        if not bool(torch.isfinite(scores).all()):
            raise ValueError("HPSv3 returned nonfinite mu scores")
        return scores
