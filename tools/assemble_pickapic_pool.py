#!/usr/bin/env python3
"""Join range-partitioned build_pickapic_pool.py outputs into one pool.

Parallel workers encode disjoint --start/--stop ranges into separate directories.
Every part must have completed its range, carry byte-identical pool identities from
the current builder and scorer sources, and the parts must cover the whole dataset.
The output contains symlinks to the verified part shards; parts stay unchanged.

    python tools/assemble_pickapic_pool.py --dataset PRIMARY --parts PART_0 PART_1 --out POOL
"""
import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import build_pickapic_pool as B
from tools.merge_pickapic_pairs import shard_paths

SCHEMA = "dualhead.pickapic.partition_assembly.v1"
METADATA = {".build.lock", "pool_identity.json", "assembly_identity.json",
            "manifest.jsonl", "train_available.txt", "summary.json"}


def atomic_bytes(path, content):
    temporary = path.with_name(f".assembly-{path.name}-{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(content)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def part_locks(parts):
    """Prevent a builder from changing any input while it is assembled."""
    import fcntl

    with ExitStack() as stack:
        for part in sorted(set(Path(p).resolve() for p in parts)):
            handle = stack.enter_context((part / ".build.lock").open("rb"))
            try:
                fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(f"worker is still writing {part}") from exc
        yield


def load_part_identity(part, source, dataset_hashes):
    identity = json.loads((part / "pool_identity.json").read_text(encoding="utf-8"))
    if identity.get("schema") != B.SCHEMA:
        raise ValueError(f"{part}: not a build_pickapic_pool.py output")
    if identity["source"] != source or identity["dataset_sha256"] != dataset_hashes:
        raise ValueError(f"{part}: current source dataset fingerprints differ")
    files = identity["reward_source_files"]
    if identity["reward_source_sha256"] != B.object_hash(files):
        raise ValueError(f"{part}: inconsistent reward-source fingerprint")
    for name, fingerprint in files.items():
        if B.sha256_file(ROOT / name) != fingerprint:
            raise ValueError(f"{part}: current builder/scorer source fingerprint differs: {name}")
    return identity


def _assemble(parts, dataset, out):
    import torch

    parts = [Path(p).resolve() for p in parts]
    dataset, out = Path(dataset).resolve(), Path(out).resolve()
    if not parts or len(set(parts)) != len(parts):
        raise ValueError("worker parts must be a nonempty list of distinct directories")
    for source_path in [dataset, *parts]:
        if out == source_path or out.is_relative_to(source_path) or source_path.is_relative_to(out):
            raise ValueError("assembled output must be separate from the dataset and worker parts")
    prompts, records, source, dataset_hashes = B.read_dataset(dataset)
    available = {index for index, row in records.items() if row["images"]}
    if not available:
        raise ValueError("source dataset has no available images")
    identity = identity_bytes = None
    selected, paths, rows, part_provenance = set(), {}, {}, []
    for part in sorted(parts):
        candidate_identity = load_part_identity(part, source, dataset_hashes)
        candidate_bytes = (part / "pool_identity.json").read_bytes()
        if identity is None:
            identity, identity_bytes = candidate_identity, candidate_bytes
        elif candidate_bytes != identity_bytes:
            raise ValueError("worker parts have different pool identity bytes")
        summary_path = part / "summary.json"
        summary = json.loads(summary_path.read_text())
        start, stop = summary.get("start"), summary.get("stop")
        if (type(start) is not int or type(stop) is not int
                or not 0 <= start < stop <= len(prompts)
                or summary.get("status") != "completed_requested_range"
                or summary.get("schema") != B.SCHEMA
                or summary.get("dataset") != str(dataset)
                or summary.get("dataset_sha256") != dataset_hashes
                or summary.get("reward_fn") != identity["reward_fn"]):
            raise ValueError(f"{part}: incomplete or mismatched worker summary")
        indices = set(range(start, stop))
        expected = indices & available
        if selected & indices:
            raise ValueError("worker prompt ranges overlap")
        checks = {"requested_prompt_count": len(prompts), "available_prompt_count": len(available),
                  "selected_index_count": stop - start, "selected_available_count": len(expected),
                  "selected_verified_shards": len(expected), "images_verified_sha256": len(expected)}
        if (any(summary.get(key) != value for key, value in checks.items())
                or summary.get("selected_missing_indices") != sorted(indices - available)
                or summary.get("model_identity") != identity.get("model_identity")):
            raise ValueError(f"{part}: worker range coverage or metadata differs")
        found = shard_paths(part, len(prompts))
        if set(found) != expected:
            raise ValueError(f"{part}: shard inventory differs from completed worker range")
        selected.update(indices)
        part_provenance.append({"path": str(part), "start": start, "stop": stop,
                                "summary_sha256": B.sha256_file(summary_path),
                                "pool_identity_sha256": hashlib.sha256(candidate_bytes).hexdigest()})
        for index, path in sorted(found.items()):
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"{path}: worker shard must be an owned regular file")
            content = path.read_bytes()
            data = torch.load(io.BytesIO(content), map_location="cpu", weights_only=True)
            B.validate_shard(data, records[index], identity)
            paths[index] = path
            rows[index] = {"index": index, "prompt": prompts[index], "shard": path.name,
                           "images": records[index]["images"], "R": data["R"].tolist(),
                           **({"processed_image_sha256": data["processed_image_sha256"]}
                              if "processed_image_sha256" in data else {}),
                           "shard_sha256": hashlib.sha256(content).hexdigest(),
                           "source_shard": str(path)}
            if len(rows) % 1000 == 0:
                print(f"[assemble] {out.name}: verified={len(rows)}/{len(available)}", flush=True)
    if selected != set(range(len(prompts))) or set(paths) != available:
        raise ValueError("incomplete worker coverage of the original dataset")
    ordered_rows = [rows[index] for index in sorted(rows)]
    manifest = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ordered_rows).encode()
    prompt_text = "".join(row["prompt"] + "\n" for row in ordered_rows).encode()
    assembly_identity = {"schema": SCHEMA, "dataset": str(dataset), "dataset_sha256": dataset_hashes,
                         "parts": part_provenance, "builder_identity_sha256": B.object_hash(identity),
                         "assemble_source_sha256": B.sha256_file(Path(__file__)),
                         "manifest_sha256": hashlib.sha256(manifest).hexdigest()}
    summary = {"status": "completed_requested_range", "schema": B.SCHEMA, "assembly_schema": SCHEMA,
               "dataset": str(dataset), "dataset_sha256": dataset_hashes,
               "requested_prompt_count": len(prompts), "available_prompt_count": len(available),
               "selected_verified_shards": len(paths), "complete_available_dataset": True,
               "reward_fn": identity["reward_fn"], "pool_identity_sha256": B.object_hash(identity),
               "manifest_sha256": assembly_identity["manifest_sha256"],
               "available_prompts_sha256": hashlib.sha256(prompt_text).hexdigest(),
               "assembly_identity_sha256": B.object_hash(assembly_identity),
               "reward_min": min(row["R"][0] for row in ordered_rows),
               "reward_max": max(row["R"][0] for row in ordered_rows)}
    if "model_identity" in identity:
        summary["model_identity"] = identity["model_identity"]
    with B.output_lock(out):
        marker = out / "assembly_identity.json"
        entries = list(out.iterdir())
        if marker.is_symlink():
            raise ValueError("assembly identity must be an owned regular file")
        if marker.exists():
            if json.loads(marker.read_text()) != assembly_identity:
                raise ValueError("assembly identity or source fingerprint changed; use a new output")
        elif any(path.name != ".build.lock" for path in entries):
            raise ValueError("foreign files exist without an assembly identity")
        expected_links = {path.name: path for path in paths.values()}
        for path in entries:
            if path.name in expected_links:
                if not path.is_symlink() or path.resolve() != expected_links[path.name]:
                    raise ValueError(f"{path}: not the expected source symlink")
            elif path.name in METADATA:
                if path.is_symlink() or not path.is_file():
                    raise ValueError(f"{path}: metadata must be an owned regular file")
            elif path.name.startswith(".assembly-") and path.name.endswith(".tmp"):
                if path.is_symlink() or not path.is_file():
                    raise ValueError(f"{path}: invalid assembly temporary")
            else:
                raise ValueError(f"{path}: foreign file in assembled pool")
        identity_path = out / "pool_identity.json"
        if identity_path.exists() and identity_path.read_bytes() != identity_bytes:
            raise ValueError("assembled pool identity differs from its workers")
        if not marker.exists():
            B.atomic_json(marker, assembly_identity)
        for path in entries:
            if path.name.startswith(".assembly-") and path.name.endswith(".tmp"):
                path.unlink()
        if not identity_path.exists():
            atomic_bytes(identity_path, identity_bytes)
        for name, path in expected_links.items():
            link = out / name
            if not link.is_symlink():
                link.symlink_to(path)
        atomic_bytes(out / "manifest.jsonl", manifest)
        atomic_bytes(out / "train_available.txt", prompt_text)
        B.atomic_json(out / "summary.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "model_identity"},
                     ensure_ascii=False), flush=True)
    return summary


def assemble(parts, dataset, out):
    with part_locks(parts):
        return _assemble(parts, dataset, out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="the dataset all parts were built from")
    parser.add_argument("--parts", nargs="+", required=True, help="completed worker output directories")
    parser.add_argument("--out", required=True, help="new pool directory")
    args = parser.parse_args(argv)
    assemble(args.parts, args.dataset, args.out)


if __name__ == "__main__":
    main()
