# SPDX-License-Identifier: Apache-2.0
"""DiffusionNFT CLIPScore with an explicit offline checkpoint path.

Source: https://github.com/NVlabs/DiffusionNFT/blob/main/flow_grpo/clip_scorer.py
Keep the upstream tensor preprocessing and logit / 100 score convention.
The image-similarity method serves the existing Flow-GRPO reward interface.
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from transformers import CLIPModel, CLIPProcessor

from flow_grpo.reward_ckpt_path import CKPT_PATH


def get_size(size):
    if isinstance(size, int):
        return (size, size)
    if "height" in size and "width" in size:
        return (size["height"], size["width"])
    if "shortest_edge" in size:
        return size["shortest_edge"]
    raise ValueError(f"Invalid size: {size}")


def get_image_transform(processor):
    config = processor.to_dict()
    resize = T.Resize(get_size(config.get("size"))) if config.get("do_resize") else nn.Identity()
    crop = T.CenterCrop(get_size(config.get("crop_size"))) if config.get("do_center_crop") else nn.Identity()
    normalize = (
        T.Normalize(mean=processor.image_mean, std=processor.image_std)
        if config.get("do_normalize") else nn.Identity()
    )
    return T.Compose([resize, crop, normalize])


class ClipScorer(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device
        model_path = os.path.join(CKPT_PATH, "clip-vit-large-patch14")
        self.model = CLIPModel.from_pretrained(model_path, local_files_only=True).to(device)
        self.processor = CLIPProcessor.from_pretrained(model_path, local_files_only=True)
        self.tform = get_image_transform(self.processor.image_processor)
        self.eval()

    def _process(self, pixels):
        dtype = pixels.dtype
        return self.tform(pixels).to(dtype=dtype)

    @torch.no_grad()
    def forward(self, pixels, prompts, return_img_embedding=False):
        texts = self.processor(
            text=prompts, padding="max_length", truncation=True, return_tensors="pt"
        ).to(self.device)
        pixels = self._process(pixels).to(self.device)
        outputs = self.model(pixel_values=pixels, **texts)
        scores = outputs.logits_per_image.diagonal() / 100
        if return_img_embedding:
            return scores, outputs.image_embeds
        return scores

    @torch.no_grad()
    def image_similarity(self, images, ref_images):
        """Return one cosine similarity per aligned image/reference pair."""
        if len(images) != len(ref_images):
            raise ValueError("Image and reference batches must have the same length")
        images = self._process(images).to(self.device)
        ref_images = self._process(ref_images).to(self.device)
        features = F.normalize(self.model.get_image_features(pixel_values=images), dim=-1)
        ref_features = F.normalize(self.model.get_image_features(pixel_values=ref_images), dim=-1)
        return (features * ref_features).sum(dim=-1)
