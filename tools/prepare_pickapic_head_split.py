#!/usr/bin/env python3
"""Create an image-disjoint train/validation symlink view of a merged pair pool.

The final --val-shards pair groups (by prompt index) are held out. Earlier groups
sharing an image UID or original-image SHA256 with them are removed; nothing else
changes. Shard names sort by prompt index, so tools/pretrain_reward_head.py with
--val_shards N --n_shards 0 holds out exactly these validation groups.

    python tools/prepare_pickapic_head_split.py --pool PAIRS --out PAIRS_PRETRAIN --val-shards 512
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.build_pickapic_pool import object_hash, output_lock, sha256_file
from tools.merge_pickapic_pairs import REWARDS, SCHEMA as SOURCE_SCHEMA

SCHEMA = "dualhead.pickapic.image_disjoint_head_split.v1"
HEX = re.compile(r"[0-9a-f]{64}")
OUTPUT_FILES = {"pool_identity.json", "manifest.jsonl", "train_available.txt",
                "summary.json", "split_report.json", ".build.lock"}


def read_verified_manifest(pool):
    summary = json.loads((pool / "summary.json").read_text(encoding="utf-8"))
    identity = json.loads((pool / "pool_identity.json").read_text(encoding="utf-8"))
    if (summary.get("status") != "completed" or summary.get("schema") != SOURCE_SCHEMA
            or summary.get("candidate_count_per_shard") != 2
            or summary.get("reward_fn") not in REWARDS
            or identity.get("reward_fn") != summary.get("reward_fn")
            or identity.get("schema") != SOURCE_SCHEMA):
        raise ValueError("source must be a completed two-candidate HPS pair pool")
    if summary.get("pool_identity_sha256") != object_hash(identity):
        raise ValueError("source pool identity fingerprint differs from its summary")
    if any(summary.get("counts", {}).get(name, -1) != 0 for name in
           ("missing_primary", "missing_counterpart")):
        raise ValueError("source pool still has missing primary/counterpart shards")
    if any(pool.glob("packed_*.pt")):
        raise ValueError("packed files would override pair shards")
    manifest_hash = sha256_file(pool / "manifest.jsonl")
    if manifest_hash != summary.get("manifest_sha256"):
        raise ValueError("source manifest fingerprint differs from its summary")
    rows, indices, prompts = [], set(), set()
    with (pool / "manifest.jsonl").open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            index, prompt = row.get("index"), row.get("prompt")
            if (type(index) is not int or index < 0 or index in indices
                    or not isinstance(prompt, str) or not prompt or prompt != prompt.strip()
                    or prompt in prompts or "\n" in prompt or "\r" in prompt
                    or row.get("shard") != f"shard_{index:05d}.pt"):
                raise ValueError(f"manifest line {line_number}: invalid/duplicate prompt or shard identity")
            images, rewards = row.get("images"), row.get("R")
            if not isinstance(images, list) or len(images) != 2:
                raise ValueError(f"manifest index {index}: expected two image identities")
            for image in images:
                if (not isinstance(image, dict) or not isinstance(image.get("image_uid"), str)
                        or not image["image_uid"] or not isinstance(image.get("sha256"), str)
                        or not HEX.fullmatch(image["sha256"])):
                    raise ValueError(f"manifest index {index}: invalid image UID/SHA256")
            if (images[0]["image_uid"] == images[1]["image_uid"]
                    or images[0]["sha256"] == images[1]["sha256"]):
                raise ValueError(f"manifest index {index}: duplicate candidates")
            if (not isinstance(rewards, list) or len(rewards) != 2
                    or any(type(r) not in (float, int) or not math.isfinite(r) for r in rewards)):
                raise ValueError(f"manifest index {index}: expected two finite HPS labels")
            fingerprint = row.get("shard_sha256")
            if not isinstance(fingerprint, str) or not HEX.fullmatch(fingerprint):
                raise ValueError(f"manifest index {index}: missing shard SHA256")
            indices.add(index)
            prompts.add(prompt)
            rows.append(row)
    rows.sort(key=lambda row: row["index"])
    names = [row["shard"] for row in rows]
    if names != sorted(names):
        raise ValueError("prompt-index order does not match the pretrainer's sorted shard filenames")
    if len(rows) != summary.get("eligible_prompt_count") or summary.get("candidate_count") != 2 * len(rows):
        raise ValueError("source manifest coverage differs from its summary")
    if {path.name for path in pool.glob("shard_*.pt")} != set(names):
        raise ValueError("source shard inventory differs from its manifest")
    for offset, row in enumerate(rows, 1):
        if sha256_file(pool / row["shard"]) != row["shard_sha256"]:
            raise ValueError(f"{row['shard']}: source shard fingerprint differs from its manifest")
        if offset % 5000 == 0:
            print(f"[verify] source_shards={offset}/{len(rows)}", flush=True)
    return rows, summary, identity, manifest_hash


def identities(rows, key):
    return {image[key] for row in rows for image in row["images"]}


def choose_split(rows, val_shards):
    if type(val_shards) is not int or not 0 < val_shards < len(rows):
        raise ValueError("--val-shards must reserve at least one group and leave training groups")
    validation = rows[-val_shards:]
    validation_uids = identities(validation, "image_uid")
    validation_hashes = identities(validation, "sha256")
    train, excluded = [], []
    for row in rows[:-val_shards]:
        shared_uids = sorted(identities([row], "image_uid") & validation_uids)
        shared_hashes = sorted(identities([row], "sha256") & validation_hashes)
        if shared_uids or shared_hashes:
            excluded.append({"index": row["index"], "shard": row["shard"],
                "reasons": (["image_uid_overlap"] if shared_uids else [])
                           + (["image_sha256_overlap"] if shared_hashes else []),
                "shared_image_uids": shared_uids, "shared_image_sha256": shared_hashes})
        else:
            train.append(row)
    if not train:
        raise ValueError("all training groups overlap validation images; no clean training pool remains")
    return train, validation, excluded


def atomic_text(path, text):
    temporary = path.with_name(f".headsplit-{path.name}-{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def prepare(pool, out, val_shards=512):
    pool, out = Path(pool).resolve(), Path(out).resolve()
    if out == pool or out.is_relative_to(pool) or pool.is_relative_to(out):
        raise ValueError("output must be separate from the source pool")
    rows, source_summary, source_identity, manifest_hash = read_verified_manifest(pool)
    train, validation, excluded = choose_split(rows, val_shards)
    kept = train + validation
    overlap_uids = sorted(identities(train, "image_uid") & identities(validation, "image_uid"))
    overlap_hashes = sorted(identities(train, "sha256") & identities(validation, "sha256"))
    if overlap_uids or overlap_hashes:
        raise AssertionError("internal split failure: training/validation image overlap remains")
    identity = {
        "schema": SCHEMA, "source_pool": str(pool), "source_manifest_sha256": manifest_hash,
        "source_pool_identity_sha256": object_hash(source_identity),
        "source_pool_identity": source_identity, "validation_shards": val_shards,
        "policy": "Reserve final validation groups; exclude earlier training groups sharing image UID or image SHA256",
        "prepare_source_sha256": sha256_file(Path(__file__)), "reward_fn": source_identity["reward_fn"],
    }
    for key in ("model_identity", "reward_checkpoint_identity"):
        if key in source_identity:
            identity[key] = source_identity[key]
    report = {
        "status": "PASS", "schema": SCHEMA, "source_pool": str(pool),
        "source_manifest_sha256": manifest_hash, "source_pool_identity_sha256": object_hash(source_identity),
        "source_eligible_prompt_count": len(rows), "eligible_prompt_count": len(kept),
        "training_prompt_count": len(train), "validation_prompt_count": len(validation),
        "training_original_indices": [row["index"] for row in train],
        "validation_original_indices": [row["index"] for row in validation],
        "excluded_training_count": len(excluded), "excluded_training_groups": excluded,
        "final_image_uid_overlap_count": len(overlap_uids),
        "final_image_sha256_overlap_count": len(overlap_hashes),
        "loader_training_positions_half_open": [0, len(train)],
        "loader_validation_positions_half_open": [len(train), len(kept)],
        "required_pretrainer_val_shards": val_shards,
        "required_pretrainer_n_shards": 0,
    }
    counts = dict(source_summary["counts"])
    counts.update({"eligible": len(kept), "excluded_training_image_overlap": len(excluded),
                  "exact_zero_reward_gap": sum(row["R"][0] == row["R"][1] for row in kept),
                  "reward_gap_at_most_1e-6": sum(abs(row["R"][0] - row["R"][1]) <= 1e-6 for row in kept)})
    gaps = [abs(float(row["R"][0]) - float(row["R"][1])) for row in kept]
    manifest_text = "".join(json.dumps({**row, "split": "train" if i < len(train) else "validation"},
                                     ensure_ascii=False) + "\n" for i, row in enumerate(kept))
    available_text = "".join(row["prompt"] + "\n" for row in kept)
    summary = {
        "status": "completed", "schema": SCHEMA, "requested_prompt_count": source_summary["requested_prompt_count"],
        "eligible_prompt_count": len(kept), "candidate_count": len(kept) * 2, "candidate_count_per_shard": 2,
        "training_prompt_count": len(train), "validation_prompt_count": len(validation), "counts": counts,
        "mean_absolute_reward_gap": sum(gaps) / len(gaps),
        "mean_within_prompt_population_std": sum(gaps) / (2 * len(gaps)),
        "reward_min": min(min(row["R"]) for row in kept), "reward_max": max(max(row["R"]) for row in kept),
        "reward_fn": source_identity["reward_fn"], "pool_identity_sha256": object_hash(identity),
        "manifest_sha256": hashlib.sha256(manifest_text.encode()).hexdigest(),
        "available_prompts_sha256": hashlib.sha256(available_text.encode()).hexdigest(),
        "source_pool": str(pool), "source_manifest_sha256": manifest_hash,
        "excluded_training_image_overlap_count": len(excluded),
        "final_image_uid_overlap_count": 0, "final_image_sha256_overlap_count": 0,
        "required_pretrainer_val_shards": val_shards, "required_pretrainer_n_shards": 0,
    }
    with output_lock(out):
        expected_links = {row["shard"]: pool / row["shard"] for row in kept}
        marker = out / "pool_identity.json"
        existing = list(out.iterdir())
        if marker.is_symlink():
            raise ValueError("output identity must be an owned regular file")
        if marker.exists():
            if json.loads(marker.read_text()) != identity:
                raise ValueError("output input identity/split differs; use a new directory")
        elif any(path.name != ".build.lock" for path in existing):
            raise ValueError("output contains files without this view's identity; refusing foreign files")
        for path in existing:
            if path.name in expected_links:
                if not path.is_symlink() or path.resolve() != expected_links[path.name].resolve():
                    raise ValueError(f"{path}: existing shard is not the expected source symlink")
            elif path.name in OUTPUT_FILES:
                if not path.is_file() or path.is_symlink():
                    raise ValueError(f"{path}: metadata must be owned regular files")
            elif path.name.startswith(".headsplit-") and path.name.endswith(".tmp"):
                if not path.is_file() or path.is_symlink():
                    raise ValueError(f"{path}: unexpected temporary artifact")
            else:
                raise ValueError(f"{path}: foreign or stale file in output view")
        if not marker.exists():
            write_json(marker, identity)
        for path in existing:
            if path.name.startswith(".headsplit-") and path.name.endswith(".tmp"):
                path.unlink()
        for name, source in expected_links.items():
            link = out / name
            if not link.is_symlink():
                # A symlink publishes one complete directory entry atomically.
                link.symlink_to(source)
        atomic_text(out / "manifest.jsonl", manifest_text)
        atomic_text(out / "train_available.txt", available_text)
        write_json(out / "split_report.json", report)
        summary["split_report_sha256"] = sha256_file(out / "split_report.json")
        write_json(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pool", required=True, help="merged two-image pool from merge_pickapic_pairs.py")
    parser.add_argument("--out", required=True, help="new image-disjoint symlink view")
    parser.add_argument("--val-shards", type=int, default=512)
    args = parser.parse_args(argv)
    prepare(args.pool, args.out, args.val_shards)


if __name__ == "__main__":
    main()
