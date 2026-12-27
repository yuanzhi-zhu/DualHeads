#!/usr/bin/env python3
"""Select one original Pick-a-Pic v1 image per training prompt, and its counterpart.

Only the metadata columns of the pinned train shards are read (exact HTTP ranges,
cached per shard under OUT/metadata); no image bytes and no reward model. Rows whose
stripped caption equals a prompt are candidates, each offering both of its images.
Per prompt the candidate with the smallest key is selected:

    (caption differs from the stripped prompt, preference, source file, row in file, side, UID)
    preference: labelled winner < labelled tie < unlabelled < labelled loser

The counterpart is the other image of the selected comparison. For the shipped
prompt list both outputs must equal the published indices byte for byte.

    python tools/select_pickapic_images.py --out SELECTION

Writes SELECTION/selected.jsonl, SELECTION/counterpart.jsonl and selection_summary.json.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.prepare_pickapic_dataset import (
    DATA, DATASET, PROMPTS, REVISION, RangeClient, RemoteParquet, atomic_json, digest, read_prompts,
)

COLUMNS = ("are_different", "best_image_uid", "caption", "has_label", "image_0_uid",
           "image_1_uid", "label_0", "label_1", "model_0", "model_1")
PREFERENCE = {"human_preferred": 0, "human_tie": 1, "unlabeled": 2, "human_dispreferred": 3}
# sha256 of the prompt file -> sha256 of (selected.jsonl, counterpart.jsonl) behind the paper pools
PUBLISHED = {"2f425adcbb9a6d0feee7c6c448e1cb83a1f71deca9434b803907e2578eca837f": (
    "3535f8384aad70d16688d23ff65ea580843b768653b8ef5758513ef934634942",
    "df7736dab680de1a58f1daa248fd10d4e92408ecb4b9b13dbb292b421532bf84")}


def shard_rows(item, targets, client):
    """Metadata rows of one train shard whose stripped caption is a target prompt."""
    import requests

    rows = []
    with requests.Session() as session:
        parquet = RemoteParquet(client, session, item)
        offset = 0
        for group_index in range(parquet.metadata.num_row_groups):
            table = parquet.read_row_group(group_index, COLUMNS).to_pydict()
            count = parquet.metadata.row_group(group_index).num_rows
            for row in range(count):
                caption = table["caption"][row]
                if caption is not None and caption.strip() in targets:
                    rows.append({"source_file": item["path"], "source_revision": REVISION,
                                 "source_lfs_sha256": item["lfs"]["oid"], "row_group": group_index,
                                 "row": row, "row_in_file": offset + row,
                                 **{name: table[name][row] for name in COLUMNS}})
            offset += count
    return rows


def index_metadata(items, prompts, prompts_sha256, cache, client, workers):
    """Fill the per-shard cache, then return all cached rows in source-file order."""
    cache.mkdir(parents=True, exist_ok=True)
    marker = cache / "prompts.sha256"
    if marker.exists() and marker.read_text().strip() != prompts_sha256:
        raise ValueError(f"{cache} was built for other prompts; use a new --out")
    marker.write_text(prompts_sha256 + "\n")
    targets = set(prompts)
    paths = {item["path"]: cache / (Path(item["path"]).stem + ".jsonl") for item in items}
    pending = [item for item in items if not paths[item["path"]].exists()]

    def fetch(item):
        rows = shard_rows(item, targets, client)
        path = paths[item["path"]]
        tmp = path.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        tmp.replace(path)

    errors = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(fetch, item): item["path"] for item in pending}
        for done, future in enumerate(as_completed(futures), 1):
            try:
                future.result()
            except Exception as exc:
                errors.append(futures[future])
                print(f"[error] {futures[future]}: {type(exc).__name__}: {exc}", flush=True)
            if done % 10 == 0 or done == len(futures):
                print(f"[metadata] shards {done}/{len(futures)}, network {client.bytes / 1e6:.1f} MB",
                      flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} shards failed; rerun to resume")
    # Selection always reads the JSON cache, so fresh and resumed runs see identical values.
    rows = []
    for path in sorted(paths.values()):
        with path.open(encoding="utf-8") as stream:
            rows.extend(json.loads(line) for line in stream)
    return rows


def select(prompts, rows):
    best, candidates = {}, defaultdict(set)
    for d in rows:
        p = d["caption"].strip()
        for side in (0, 1):
            uid, label, other = d.get(f"image_{side}_uid"), d.get(f"label_{side}"), d.get(f"label_{1 - side}")
            if not uid:
                continue
            candidates[p].add(uid)
            labeled = bool(d.get("has_label")) and label is not None and other is not None
            preference = ("human_preferred" if labeled and label > other else
                          "human_tie" if labeled and label == other else
                          "unlabeled" if not labeled else "human_dispreferred")
            key = (int(d["caption"] != p), PREFERENCE[preference], d["source_file"], d["row_in_file"], side, uid)
            if p not in best or key < best[p][0]:
                best[p] = (key, {**d, "prompt": p, "image_uid": uid, "source_image_index": side,
                                 "source_image_column": f"jpg_{side}", "selected_model": d.get(f"model_{side}"),
                                 "selected_label": label, "other_label": other,
                                 "selection_reason": preference,
                                 "caption_match": "exact" if d["caption"] == p else "stripped"})
    missing = sum(p not in best for p in prompts)
    if missing:
        raise ValueError(f"{missing} prompts match no train-split caption")
    return [{"prompt_index": i, "id": i, **best[p][1]} for i, p in enumerate(prompts)], candidates


def counterparts(primary, primary_sha256, excluded):
    """The other image of each selected comparison; excluded prompts are kept for indexing."""
    rows = []
    for record in primary:
        side = 1 - record["source_image_index"]
        uid = record[f"image_{side}_uid"]
        if record["prompt_index"] not in excluded and uid == record["image_uid"]:
            raise ValueError(f"no distinct counterpart UID at index {record['prompt_index']}")
        rows.append({**record, "source_image_index": side, "source_image_column": f"jpg_{side}",
                     "image_uid": uid, "selected_model": record[f"model_{side}"],
                     "selected_label": record[f"label_{side}"], "other_label": record[f"label_{1 - side}"],
                     "selection_reason": "other_image_from_primary_comparison",
                     "paired_primary_image_uid": record["image_uid"],
                     "paired_primary_selection_sha256": primary_sha256})
    return rows


def jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, default=PROMPTS)
    parser.add_argument("--source-tree", type=Path, default=DATA / "source_tree.json")
    parser.add_argument("--exclusions", type=Path, default=DATA / "exclusions.json")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-network-gb", type=float, default=1)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out = args.out.resolve()
    prompts = read_prompts(args.prompts)
    if len(set(prompts)) != len(prompts):
        raise ValueError("training prompts must be unique")
    prompts_sha256 = digest(args.prompts)
    excluded = {row["index"] for row in json.loads(args.exclusions.read_text())}
    items = sorted((item for item in json.loads(args.source_tree.read_text())
                    if item.get("type") == "file" and item["path"].startswith("data/train-")),
                   key=lambda item: item["path"])
    client = RangeClient(int(args.max_network_gb * 1_000_000_000))
    rows = index_metadata(items, prompts, prompts_sha256, out / "metadata", client, args.workers)
    primary, candidates = select(prompts, rows)
    primary_bytes = jsonl(primary)
    primary_sha256 = hashlib.sha256(primary_bytes).hexdigest()
    paired = counterparts(primary, primary_sha256, excluded)
    counterpart_bytes = jsonl(paired)
    hashes = (primary_sha256, hashlib.sha256(counterpart_bytes).hexdigest())
    if prompts_sha256 in PUBLISHED and hashes != PUBLISHED[prompts_sha256]:
        raise ValueError(f"selection {hashes} differs from the published indices {PUBLISHED[prompts_sha256]}")
    for name, content in (("selected.jsonl", primary_bytes), ("counterpart.jsonl", counterpart_bytes)):
        tmp = out / (name + ".tmp")
        tmp.write_bytes(content)
        tmp.replace(out / name)
    counts = sorted(len(uids) for uids in candidates.values())
    active = [row["image_uid"] for row in paired if row["prompt_index"] not in excluded]
    summary = {
        "source_dataset": DATASET, "source_revision": REVISION, "source_split": "train",
        "prompts_sha256": prompts_sha256, "prompt_count": len(prompts), "matched_rows": len(rows),
        "selection_reasons": dict(Counter(row["selection_reason"] for row in primary)),
        "strict_caption_selected": sum(row["caption_match"] == "exact" for row in primary),
        "source_shards_needed": len({row["source_file"] for row in primary}),
        "distinct_image_uids": len({row["image_uid"] for row in primary}),
        "candidate_uid_distribution": {"min": counts[0], "median": counts[len(counts) // 2],
                                       "p90": counts[int(len(counts) * .9)], "max": counts[-1],
                                       "total": sum(counts)},
        "excluded_prompts": len(excluded), "unique_counterpart_uids": len(set(active)),
        "repeated_counterpart_uids": sum(n > 1 for n in Counter(active).values()),
        "selected_sha256": hashes[0], "counterpart_sha256": hashes[1],
        "matches_published": prompts_sha256 in PUBLISHED,
        "metadata_network_bytes_this_invocation": client.bytes,
    }
    atomic_json(out / "selection_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
