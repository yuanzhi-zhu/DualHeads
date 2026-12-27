"""Weighted sums of the flow_grpo reward scorers (OCR, GenEval, PickScore, CLIP, HPSv2/v3, ...).

Importing this module, reading prompts, and recording reward provenance use only
the standard library. Scorer dependencies and weights load on the first score.
"""
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
import importlib
import json
import math
from numbers import Real
import os
from pathlib import Path
import threading


DEFAULT_REWARD_CONFIG = {"ocr": 1.0}
_ROOT = Path(__file__).resolve().parents[1]
# Rewards available through flow_grpo.rewards.multi_score, and the scorer module each needs.
_REWARD_MODULES = {
    "ocr": "ocr.py",
    "imagereward": "imagereward_scorer.py",
    "pickscore": "pickscore_scorer.py",
    "jpeg_compressibility": None,
    "geneval": "gen_eval.py",
    "clipscore": "clip_scorer.py",
    "image_similarity": "clip_scorer.py",
    "hpsv2": "hpsv2_scorer.py",
    "hpsv3": "hpsv3_scorer.py",
}


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_reward_config(config=None):
    """Read a reward name or JSON/mapping of finite weights; omit zero weights."""
    if config is None:
        config = DEFAULT_REWARD_CONFIG
    elif isinstance(config, str):
        value = config.strip()
        if value in _REWARD_MODULES:
            config = {value: 1.0}
        else:
            try:
                config = json.loads(value, object_pairs_hook=_unique_json_object)
            except (ValueError, TypeError) as exc:
                raise ValueError("reward config must be a reward name or a JSON object of weights") from exc
    if not isinstance(config, Mapping):
        raise ValueError("reward config must be a mapping of reward names to finite weights")
    parsed = {}
    for name, weight in config.items():
        if not isinstance(name, str) or name not in _REWARD_MODULES:
            raise ValueError(f"unknown reward {name!r}; registered rewards: {', '.join(_REWARD_MODULES)}")
        if isinstance(weight, bool) or not isinstance(weight, Real):
            raise ValueError(f"reward weight for {name!r} must be a finite number")
        try:
            weight = float(weight)
        except (OverflowError, ValueError) as exc:
            raise ValueError(f"reward weight for {name!r} must be finite") from exc
        if not math.isfinite(weight):
            raise ValueError(f"reward weight for {name!r} must be finite")
        if weight:
            parsed[name] = weight
    if not parsed:
        raise ValueError("reward config must contain at least one nonzero weight")
    return parsed


def reward_metadata(config=None):
    """Describe the selected objective and reward backend."""
    return {
        "reward_fn": parse_reward_config(config),
        "reward_backend": "flow_grpo",
    }


def validate_reward_head_metadata(meta, config=None):
    """Prevent using labels/heads from another reward; legacy heads mean OCR."""
    if meta is None:
        meta = {}
    if not isinstance(meta, Mapping):
        raise ValueError("reward-head metadata must be a mapping")
    expected = parse_reward_config(config)
    if "reward_fn" in meta and meta["reward_fn"] is None:
        raise ValueError("declared checkpoint reward_fn must not be null")
    saved = parse_reward_config(meta.get("reward_fn", DEFAULT_REWARD_CONFIG))
    if saved != expected:
        raise ValueError(f"reward objective mismatch: checkpoint has {saved}, requested {expected}; "
                         "legacy checkpoints without reward_fn use OCR")


def load_prompt_records(path):
    """Load text lines or JSONL records, retaining TDM-style structured metadata."""
    path = Path(path)
    if path.suffix.lower() not in (".txt", ".jsonl"):
        raise ValueError(f"prompt dataset must be .txt or .jsonl: {path}")
    records = []
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            if path.suffix.lower() == ".txt":
                records.append({"prompt": line.strip(), "metadata": {}})
                continue
            try:
                item = json.loads(line, object_pairs_hook=_unique_json_object)
            except ValueError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(item, dict) or not isinstance(item.get("prompt"), str) or not item["prompt"].strip():
                raise ValueError(f"expected a nonempty string prompt at {path}:{line_number}")
            metadata = item.get("metadata", item)
            if not isinstance(metadata, dict):
                raise ValueError(f"metadata must be an object at {path}:{line_number}")
            records.append({"prompt": item["prompt"].strip(), "metadata": dict(metadata)})
    if not records:
        raise ValueError(f"no nonempty prompts in {path}")
    return records


@contextmanager
def _ocr_startup():
    # Keep cluster-specific import order and multi-process cache locking outside
    # the frozen upstream package. Paddle's predictor also has its own call lock.
    import fcntl

    for key, value in (("FLAGS_use_mkldnn", "0"), ("OMP_NUM_THREADS", "1"), ("MKL_NUM_THREADS", "1")):
        os.environ.setdefault(key, value)
    importlib.import_module("pyclipper")
    lock_path = Path.home() / ".paddleocr.init.lock"
    with lock_path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _make_backend(config, device):
    try:
        with _ocr_startup() if "ocr" in config else nullcontext():
            module = importlib.import_module("flow_grpo.rewards")
            # An already-imported package from another checkout must not silently
            # substitute its reward implementation for this repository's scorer.
            if Path(module.__file__).resolve() != (_ROOT / "flow_grpo" / "rewards.py").resolve():
                raise RuntimeError(f"flow_grpo resolved outside the frozen snapshot: {module.__file__}")
            return module.multi_score(device, config)
    except Exception as exc:
        raise RuntimeError(f"cannot initialize frozen flow_grpo rewards {list(config)}: {exc}. "
                           "See README.md (Setup) for the required packages and checkpoints.") from exc


def create_ocr_scorer():
    """Expose the frozen OCR object for diagnostics that also need transcriptions.

    Training uses multi_score instead. This narrowly scoped diagnostic entry point
    preserves the same import-order/cache-locking protection without inspecting
    implementation details of multi_score's closures.
    """
    try:
        with _ocr_startup():
            module = importlib.import_module("flow_grpo.ocr")
            if Path(module.__file__).resolve() != (_ROOT / "flow_grpo" / "ocr.py").resolve():
                raise RuntimeError(f"OCR module resolved outside the frozen snapshot: {module.__file__}")
            return module.OcrScorer()
    except Exception as exc:
        raise RuntimeError(f"cannot initialize frozen flow_grpo OCR: {exc}") from exc


def _images_tensor(images):
    """Preserve floating NCHW tensors; normalize PIL/uint8 images once."""
    import numpy as np
    from PIL import Image
    import torch

    if torch.is_tensor(images):
        value = images.detach()
        if value.ndim == 3:
            value = value.unsqueeze(0)
        if value.dtype == torch.uint8 and value.ndim == 4 and value.shape[1] != 3 and value.shape[-1] == 3:
            value = value.permute(0, 3, 1, 2)
        if value.ndim != 4 or value.shape[1] != 3:
            raise ValueError("image tensors must have shape [B,3,H,W]")
    else:
        if isinstance(images, Image.Image):
            images = [images]
        if isinstance(images, np.ndarray):
            array = images
            if array.ndim == 3:
                array = array[None]
        else:
            try:
                array = np.stack([np.asarray(image.convert("RGB") if isinstance(image, Image.Image) else image)
                                  for image in images])
            except (TypeError, ValueError) as exc:
                raise ValueError("images must be a batch of equally sized RGB images") from exc
        if array.ndim != 4 or array.shape[-1] != 3:
            raise ValueError("array images must have shape [B,H,W,3]")
        value = torch.from_numpy(np.array(array, copy=True)).permute(0, 3, 1, 2)
    if value.shape[0] == 0 or value.shape[2] == 0 or value.shape[3] == 0:
        raise ValueError("images must be nonempty")
    if value.dtype == torch.uint8:
        value = value.to(dtype=torch.float32).div(255.0)
    elif not value.is_floating_point():
        raise ValueError("images must be uint8 pixels or floating pixels in [0,1]")
    if not bool(torch.isfinite(value).all()) or not bool(((value >= 0) & (value <= 1)).all()):
        raise ValueError("floating image pixels must be finite and in [0,1]")
    return value.detach()


def _score_vector(value, count, name):
    import torch

    try:
        if torch.is_tensor(value):
            result = value.detach().to(device="cpu", dtype=torch.float32)
        elif isinstance(value, (list, tuple)) and any(torch.is_tensor(item) for item in value):
            result = torch.stack([torch.as_tensor(item).detach().to(device="cpu", dtype=torch.float32)
                                  for item in value])
        else:
            result = torch.as_tensor(value, device="cpu", dtype=torch.float32)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"reward {name!r} must contain one numeric score per image") from exc
    if result.ndim != 1 or len(result) != count:
        raise ValueError(f"reward {name!r} must have shape [{count}], got {tuple(result.shape)}")
    if not bool(torch.isfinite(result).all()):
        raise ValueError(f"reward {name!r} contains nonfinite scores")
    return result.detach()


class FlowRewardScorer:
    def __init__(self, config, device, micro_batch=0):
        self.config = parse_reward_config(config)
        if isinstance(micro_batch, bool) or not isinstance(micro_batch, int) or micro_batch < 0:
            raise ValueError("reward micro_batch must be a nonnegative integer")
        for name in self.config:
            module = _REWARD_MODULES[name]
            if module and not (_ROOT / "flow_grpo" / module).is_file():
                raise ValueError(f"reward {name!r} is registered upstream but its implementation "
                                 f"flow_grpo/{module} is absent from the frozen snapshot")
        self.device = device
        self.micro_batch = micro_batch
        self._backend = None
        self._lock = threading.Lock()

    def initialize(self):
        """Optionally load the scorer before rollout; construction remains lazy."""
        with self._lock:
            if self._backend is None:
                self._backend = _make_backend(self.config, self.device)
        return self

    def score(self, images, prompts, metadata=None, *, only_strict=True, ref_images=None):
        import torch

        if isinstance(prompts, str):
            raise ValueError("prompts must be a sequence with one string per image")
        prompts = list(prompts)
        pixels = _images_tensor(images)
        count = len(pixels)
        if len(prompts) != count or any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts):
            raise ValueError("provide one nonempty string prompt per image")
        if metadata is None:
            metadata = [{} for _ in prompts]
        elif isinstance(metadata, Mapping):
            metadata = [dict(metadata) for _ in prompts]
        else:
            metadata = list(metadata)
        if len(metadata) != count or any(not isinstance(item, Mapping) for item in metadata):
            raise ValueError("provide one metadata dictionary per image")
        metadata = [dict(item) for item in metadata]
        if "ocr" in self.config:
            for index, prompt in enumerate(prompts):
                quoted = prompt.split('"')
                if len(quoted) < 3 or not quoted[1].replace(" ", ""):
                    raise ValueError(f"OCR requires nonempty double-quoted target text in prompt {index}")
        if "geneval" in self.config:
            for index, item in enumerate(metadata):
                if not isinstance(item.get("tag"), str) or not item["tag"].strip():
                    raise ValueError(f"GenEval requires structured metadata with a tag for image {index}; "
                                     "use a GenEval JSONL dataset")
                include = item.get("include")
                if not isinstance(include, (list, tuple)) or not include:
                    raise ValueError(f"GenEval requires a nonempty include list for image {index}")
                for requirement_index, requirement in enumerate(include):
                    if not isinstance(requirement, Mapping):
                        raise ValueError(f"GenEval include[{requirement_index}] must be an object "
                                         f"for image {index}")
                    classname, expected_count = requirement.get("class"), requirement.get("count")
                    if not isinstance(classname, str) or not classname.strip():
                        raise ValueError(f"GenEval include[{requirement_index}] requires a nonempty "
                                         f"class string for image {index}")
                    if isinstance(expected_count, bool) or not isinstance(expected_count, int) or expected_count <= 0:
                        raise ValueError(f"GenEval include[{requirement_index}] requires a positive "
                                         f"integer count for image {index}")
                item.setdefault("prompt", prompts[index])
        reference = None if ref_images is None else _images_tensor(ref_images)
        if reference is not None and len(reference) != count:
            raise ValueError("provide one reference image per generated image")
        if "image_similarity" in self.config and reference is None:
            raise ValueError("image_similarity requires ref_images")
        required = ["avg", *self.config]
        chunks = []
        width = self.micro_batch or count
        with self._lock, torch.no_grad():
            if self._backend is None:
                self._backend = _make_backend(self.config, self.device)
            for start in range(0, count, width):
                stop = min(start + width, count)
                details, _ = self._backend(
                    pixels[start:stop], prompts[start:stop], metadata[start:stop],
                    only_strict=only_strict,
                    ref_images=None if reference is None else reference[start:stop],
                )
                if not isinstance(details, Mapping):
                    raise ValueError("flow_grpo must return a dictionary of per-image rewards")
                missing = set(required) - set(details)
                if missing:
                    raise ValueError(f"flow_grpo did not return required rewards: {sorted(missing)}")
                chunk = {name: _score_vector(details[name], stop - start, name) for name in required}
                for name in set(details) - set(required):
                    try:
                        chunk[name] = _score_vector(details[name], stop - start, name)
                    except ValueError:
                        pass  # Optional summaries are not per-image reward components.
                chunks.append(chunk)
        keys = set.intersection(*(set(chunk) for chunk in chunks))
        return {name: torch.cat([chunk[name] for chunk in chunks]) for name in sorted(keys)}

    def __call__(self, images, prompts, metadata=None, *, only_strict=True, ref_images=None):
        return self.score(images, prompts, metadata, only_strict=only_strict, ref_images=ref_images)["avg"]


def create_reward_scorer(config, device, micro_batch=0):
    return FlowRewardScorer(config, device, micro_batch)
