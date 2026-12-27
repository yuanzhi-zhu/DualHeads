#!/usr/bin/env python3
"""Pair each primary Pick-a-Pic image with its counterpart for reward-head pretraining.

Inputs are two build_pickapic_pool.py pools (HPSv2 or HPSv3, weight 1) over the same
prompts, encoded and scored identically. A pair is emitted only from the same source
comparison row with different image UIDs and original-image SHA256; nothing is padded.
Each output shard keeps the prompt index and the order (primary, counterpart).

    python tools/merge_pickapic_pairs.py --primary POOL --counterpart COUNTERPART_POOL --out PAIRS
"""
import argparse
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.build_pickapic_pool import (
    SCHEMA as INPUT_SCHEMA, atomic_json, atomic_torch_save, object_hash,
    output_lock, sha256_file, validate_shard,
)

SCHEMA = "dualhead.pickapic.hps_original_pairs.v1"
REWARDS = ({"hpsv2": 1.0}, {"hpsv3": 1.0})
HEX = re.compile(r"[0-9a-f]{64}")
ROW_KEYS = ("source_file", "source_revision", "source_lfs_sha256", "row_group",
            "row", "row_in_file", "caption", "image_0_uid", "image_1_uid")
SCORER_KEYS = ("reward_fn", "reward_backend", "reward_source_sha256", "reward_source_files")
OPTIONAL_IDENTITY_KEYS = ("model_identity", "reward_checkpoint_identity")


def shared_identity(identity):
    """Encoder and scorer identity shared by both candidates; backend pins only when present."""
    return {key: identity[key] for key in ("encoding", *SCORER_KEYS, *OPTIONAL_IDENTITY_KEYS)
            if key in identity}


def validate_reward_checkpoint(identity, source):
    """An HPSv3 pool must identify its exact scorer checkpoint and processor files."""
    checkpoint_identity = identity.get("reward_checkpoint_identity")
    if checkpoint_identity is None and identity["reward_fn"] == {"hpsv2": 1.0}:
        return
    if not isinstance(checkpoint_identity, dict) or set(checkpoint_identity) != set(identity["reward_fn"]):
        raise ValueError(f"{source}: missing or inconsistent reward_checkpoint_identity")
    for reward, checkpoint in checkpoint_identity.items():
        if not isinstance(checkpoint, dict):
            raise ValueError(f"{source}: invalid {reward} checkpoint identity")
        if reward == "hpsv3":
            for key in ("repo_id", "revision", "checkpoint", "processor_repo_id",
                        "processor_revision", "processor", "upstream_code_revision"):
                if not isinstance(checkpoint.get(key), str) or not checkpoint[key]:
                    raise ValueError(f"{source}: missing HPSv3 checkpoint field {key}")
            if (not isinstance(checkpoint.get("checkpoint_sha256"), str)
                    or not HEX.fullmatch(checkpoint["checkpoint_sha256"])):
                raise ValueError(f"{source}: invalid HPSv3 checkpoint SHA256")
            processor = checkpoint.get("processor_sha256")
            if (not isinstance(processor, dict) or not processor
                    or any(not isinstance(name, str) or not name
                           or not isinstance(value, str) or not HEX.fullmatch(value)
                           for name, value in processor.items())):
                raise ValueError(f"{source}: invalid HPSv3 processor fingerprints")
            if checkpoint.get("score") != "raw_mu":
                raise ValueError(f"{source}: expected raw HPSv3 mu scores")


def load_identity(pool):
    identity = json.loads((pool / "pool_identity.json").read_text(encoding="utf-8"))
    if identity.get("schema") != INPUT_SCHEMA or identity.get("reward_fn") not in REWARDS:
        raise ValueError(f"{pool}: expected an original-image HPS-only pool with weight 1")
    for key in ("encoding", "source", "dataset_sha256", *SCORER_KEYS):
        if key not in identity:
            raise ValueError(f"{pool}: missing identity field {key}")
    if identity["reward_source_sha256"] != object_hash(identity["reward_source_files"]):
        raise ValueError(f"{pool}: inconsistent reward-source fingerprint")
    if identity["reward_fn"] == {"hpsv3": 1.0} and "model_identity" not in identity:
        raise ValueError(f"{pool}: HPSv3 pools require explicit model_identity")
    if "model_identity" in identity:
        model = identity["model_identity"]
        if (not isinstance(model, dict) or model.get("model_backend") not in ("sd3", "zimage")
                or any(key not in model for key in ("model", "revision", "latent"))):
            raise ValueError(f"{pool}: incomplete model_identity")
    validate_reward_checkpoint(identity, pool)
    if any(pool.glob("packed_*.pt")):
        raise ValueError(f"{pool}: packed files are not supported")
    return identity


def check_identities(primary, counterpart, prompt_sha256):
    for key in ("encoding", *SCORER_KEYS):
        if primary[key] != counterpart[key]:
            raise ValueError(f"input {key} differs; both candidates must use identical encoding/scoring")
    for key in OPTIONAL_IDENTITY_KEYS:
        if ((key in primary) != (key in counterpart)
                or primary.get(key) != counterpart.get(key)):
            raise ValueError(f"input {key} differs; both candidates must use identical encoding/scoring")
    for key in ("dataset", "revision", "split", "prompts_sha256", "prompt_count"):
        if key not in primary["source"] or primary["source"][key] != counterpart["source"].get(key):
            raise ValueError(f"input source.{key} differs or is absent")
    if primary["source"]["split"] != "train":
        raise ValueError("only source training records may enter this pool")
    for identity in (primary, counterpart):
        if (identity["source"]["prompts_sha256"] != prompt_sha256
                or identity["dataset_sha256"].get("train.txt") != prompt_sha256):
            raise ValueError("--prompts does not match input prompt fingerprints")


def shard_paths(pool, count):
    result = {}
    for path in pool.glob("shard_*.pt"):
        match = re.fullmatch(r"shard_([0-9]{5,})\.pt", path.name)
        if not match or not 0 <= int(match[1]) < count or int(match[1]) in result:
            raise ValueError(f"{path}: invalid or duplicate prompt index")
        result[int(match[1])] = path
    return result


def load_candidate(path, index, prompt, identity):
    import torch

    content = path.read_bytes()
    data = torch.load(io.BytesIO(content), map_location="cpu", weights_only=True)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: shard must be a mapping")
    images = data.get("meta", {}).get("images")
    if not isinstance(images, list) or len(images) != 1 or not isinstance(images[0], dict):
        raise ValueError(f"{path}: expected exactly one original image")
    image = images[0]
    if (not isinstance(image.get("image_uid"), str) or not image["image_uid"]
            or not isinstance(image.get("sha256"), str) or not HEX.fullmatch(image["sha256"])):
        raise ValueError(f"{path}: missing original image identity")
    if (image.get("source_revision") != identity["source"]["revision"]
            or not isinstance(image.get("caption"), str) or image["caption"].strip() != prompt
            or not isinstance(image.get("source_lfs_sha256"), str)
            or not HEX.fullmatch(image["source_lfs_sha256"])):
        raise ValueError(f"{path}: image provenance differs from the pinned source/prompt")
    for key in ("row_group", "row", "row_in_file"):
        if type(image.get(key)) is not int or image[key] < 0:
            raise ValueError(f"{path}: invalid source row coordinate {key}")
    validate_shard(data, {"index": index, "prompt": prompt, "images": images}, identity)
    return data, hashlib.sha256(content).hexdigest()


def pair_status(first, second):
    """Validate pair lineage; duplicate candidates are ineligible, never padded."""
    for key in ROW_KEYS:
        if key not in first or first[key] != second.get(key):
            raise ValueError(f"candidates do not identify the same source pair: {key}")
    for image in (first, second):
        side = image.get("source_image_index")
        if (type(side) is not int or side not in (0, 1)
                or image.get("source_image_column") != f"jpg_{side}"
                or image["image_uid"] != image[f"image_{side}_uid"]):
            raise ValueError("candidate image UID/column does not match its source pair side")
    if first["source_image_index"] == second["source_image_index"]:
        raise ValueError("candidates refer to the same side of the original pair")
    if first["image_uid"] == second["image_uid"]:
        return "identical_image_uid"
    if first["sha256"] == second["sha256"]:
        return "identical_image_bytes"
    return "eligible"


def merged_shard(first, second, index, parent_hashes, input_hashes, identity):
    import torch

    if ("processed_image_sha256" in first) != ("processed_image_sha256" in second):
        raise ValueError("both candidates must record the same processed-image provenance fields")
    processed = ({"processed_image_sha256": [first["processed_image_sha256"],
                                             second["processed_image_sha256"]]}
                 if "processed_image_sha256" in first else {})
    return {
        "schema": SCHEMA, "prompt": first["prompt"],
        "latents": torch.cat((first["latents"], second["latents"]), dim=0),
        "R": torch.cat((first["R"], second["R"]), dim=0),
        "reward_components": {
            name: torch.cat((first["reward_components"][name], second["reward_components"][name]), dim=0)
            for name in identity["reward_fn"]},
        "meta": {
            "schema": SCHEMA, "index": index, "candidate_order": ["primary", "counterpart"],
            "images": [first["meta"]["images"][0], second["meta"]["images"][0]],
            "parent_identity_sha256": parent_hashes, "input_shard_sha256": input_hashes,
            "pool_identity_sha256": object_hash(identity),
            **shared_identity(identity),
            **processed,
        },
    }


def validate_existing(data, expected):
    import torch

    if (not isinstance(data, dict) or data.get("schema") != SCHEMA
            or data.get("prompt") != expected["prompt"] or data.get("meta") != expected["meta"]):
        raise ValueError("existing pair shard has different provenance")
    pairs = [(name, data.get(name), expected[name]) for name in ("latents", "R")]
    components = data.get("reward_components", {})
    if not isinstance(components, dict) or set(components) != set(expected["reward_components"]):
        raise ValueError("existing pair shard has different reward components")
    pairs.extend((name, components[name], wanted) for name, wanted in expected["reward_components"].items())
    for name, actual, wanted in pairs:
        if (not torch.is_tensor(actual) or actual.dtype != wanted.dtype
                or actual.shape != wanted.shape or not torch.equal(actual, wanted)):
            raise ValueError(f"existing pair shard has changed or corrupted {name}")


def merge(primary, counterpart, out, prompt_file):
    import torch

    primary, counterpart, out, prompt_file = (Path(p).resolve() for p in
                                             (primary, counterpart, out, prompt_file))
    for path in (primary, counterpart):
        if out == path or out.is_relative_to(path) or path.is_relative_to(out):
            raise ValueError("output must be separate from both input pools")
    if primary == counterpart:
        raise ValueError("primary and counterpart pools must differ")
    prompts = prompt_file.read_text(encoding="utf-8").splitlines()
    if not prompts or len(set(prompts)) != len(prompts) or any(not p or p != p.strip() for p in prompts):
        raise ValueError("--prompts must contain unique, nonempty trimmed lines")
    identities = {"primary": load_identity(primary), "counterpart": load_identity(counterpart)}
    prompt_hash = sha256_file(prompt_file)
    check_identities(identities["primary"], identities["counterpart"], prompt_hash)
    if identities["primary"]["source"]["prompt_count"] != len(prompts):
        raise ValueError("input source prompt_count differs from --prompts")
    hashes = {name: object_hash(value) for name, value in identities.items()}
    identity = {
        "schema": SCHEMA, "prompts_sha256": prompt_hash, "requested_prompt_count": len(prompts),
        "candidate_policy": "Complementary original pair images; distinct UID and original JPEG SHA256",
        "parent_pools": {"primary": str(primary), "counterpart": str(counterpart)},
        "parent_identity_sha256": hashes, "parent_identities": identities,
        "scorer_identity_limit": (
            "Scorer checkpoint and processor assets are pinned in reward_checkpoint_identity"
            if "reward_checkpoint_identity" in identities["primary"] else
            "Input identities hash scorer code but not scorer checkpoints"),
        "merge_source_sha256": sha256_file(Path(__file__)),
        **shared_identity(identities["primary"]),
    }
    paths = {"primary": shard_paths(primary, len(prompts)),
             "counterpart": shard_paths(counterpart, len(prompts))}
    counts = Counter({name: 0 for name in (
        "eligible", "missing_both", "missing_counterpart", "missing_primary",
        "identical_image_uid", "identical_image_bytes", "exact_zero_reward_gap",
        "reward_gap_at_most_1e-6")})
    written = reused = 0
    gap_sum = within_std_sum = 0.0
    reward_min, reward_max = float("inf"), -float("inf")
    emitted = set()
    with output_lock(out):
        marker = out / "pool_identity.json"
        if any(out.glob("packed_*.pt")):
            raise ValueError("packed output shards would override pair shards")
        if marker.exists():
            if json.loads(marker.read_text()) != identity:
                raise ValueError("output identity differs; use a new directory")
        elif any(out.glob("shard_*.pt")):
            raise ValueError("existing output shards lack pool_identity.json")
        else:
            atomic_json(marker, identity)
        temporary_paths = [out / f".{name}.{os.getpid()}.tmp" for name in
                           ("manifest.jsonl", "ineligible.jsonl", "train_available.txt")]
        try:
            with temporary_paths[0].open("w", encoding="utf-8") as manifest, \
                    temporary_paths[1].open("w", encoding="utf-8") as rejected, \
                    temporary_paths[2].open("w", encoding="utf-8") as available:
                for index, prompt in enumerate(prompts):
                    presence = [index in paths[name] for name in ("primary", "counterpart")]
                    if not all(presence):
                        reason = ("missing_both" if not any(presence) else
                                  "missing_counterpart" if presence[0] else "missing_primary")
                        counts[reason] += 1
                        rejected.write(json.dumps({"index": index, "reason": reason}) + "\n")
                        continue
                    first, first_hash = load_candidate(paths["primary"][index], index, prompt,
                                                       identities["primary"])
                    second, second_hash = load_candidate(paths["counterpart"][index], index, prompt,
                                                         identities["counterpart"])
                    reason = pair_status(first["meta"]["images"][0], second["meta"]["images"][0])
                    counts[reason] += 1
                    if reason != "eligible":
                        rejected.write(json.dumps({"index": index, "reason": reason}) + "\n")
                        continue
                    input_hashes = {"primary": first_hash, "counterpart": second_hash}
                    data = merged_shard(first, second, index, hashes, input_hashes, identity)
                    path = out / f"shard_{index:05d}.pt"
                    if path.exists():
                        validate_existing(torch.load(path, map_location="cpu", weights_only=True), data)
                        reused += 1
                    else:
                        atomic_torch_save(path, data)
                        written += 1
                    emitted.add(index)
                    gap = abs(float(data["R"][0]) - float(data["R"][1]))
                    gap_sum += gap
                    within_std_sum += gap / 2
                    counts["exact_zero_reward_gap"] += int(gap == 0)
                    counts["reward_gap_at_most_1e-6"] += int(gap <= 1e-6)
                    reward_min = min(reward_min, float(data["R"].min()))
                    reward_max = max(reward_max, float(data["R"].max()))
                    manifest.write(json.dumps({"index": index, "prompt": prompt, "shard": path.name,
                        "images": data["meta"]["images"], "R": data["R"].tolist(),
                        **({"processed_image_sha256": data["meta"]["processed_image_sha256"]}
                           if "processed_image_sha256" in data["meta"] else {}),
                        "input_shard_sha256": input_hashes, "shard_sha256": sha256_file(path)},
                        ensure_ascii=False) + "\n")
                    available.write(prompt + "\n")
                    if len(emitted) % 1000 == 0:
                        print(f"[merge] verified={len(emitted)} written={written} reused={reused}", flush=True)
            stale = set(shard_paths(out, len(prompts))) - emitted
            if stale:
                raise ValueError(f"existing output contains {len(stale)} shards no longer supported by inputs")
            if not emitted:
                raise ValueError("no eligible image pairs; output is not usable for BCE pretraining")
            for temporary, name in zip(temporary_paths, ("manifest.jsonl", "ineligible.jsonl", "train_available.txt")):
                os.replace(temporary, out / name)
            summary = {
                "status": "completed", "schema": SCHEMA, "requested_prompt_count": len(prompts),
                "input_shard_counts": {key: len(value) for key, value in paths.items()},
                "eligible_prompt_count": len(emitted), "candidate_count": 2 * len(emitted),
                "candidate_count_per_shard": 2, "counts": dict(counts), "written": written, "reused": reused,
                "complete_primary_coverage": len(emitted) == len(paths["primary"]),
                "mean_absolute_reward_gap": gap_sum / len(emitted),
                "mean_within_prompt_population_std": within_std_sum / len(emitted),
                "reward_min": reward_min, "reward_max": reward_max,
                "reward_fn": identity["reward_fn"], "pool_identity_sha256": object_hash(identity),
                "manifest_sha256": sha256_file(out / "manifest.jsonl"),
                "available_prompts_sha256": sha256_file(out / "train_available.txt"),
                "ineligible_sha256": sha256_file(out / "ineligible.jsonl"),
            }
            atomic_json(out / "summary.json", summary)
            print(json.dumps(summary, ensure_ascii=False), flush=True)
            return summary
        finally:
            for temporary in temporary_paths:
                temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--primary", required=True, help="one-image pool of the primary images")
    parser.add_argument("--counterpart", required=True, help="one-image pool of the counterpart images")
    parser.add_argument("--out", required=True, help="new two-candidate pool")
    parser.add_argument("--prompts", default=str(ROOT / "dataset/pickscore/train.txt"),
                        help="complete prompt list defining the shard indices")
    args = parser.parse_args(argv)
    merge(args.primary, args.counterpart, args.out, args.prompts)


if __name__ == "__main__":
    main()
