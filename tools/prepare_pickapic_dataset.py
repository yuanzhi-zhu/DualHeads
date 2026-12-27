#!/usr/bin/env python3
"""Extract the selected original Pick-a-Pic v1 image of every training prompt.

Only the parquet column chunks that hold selected images are read, through exact
HTTP ranges of the pinned revision; image bytes are stored unchanged (preprocessing
happens at encoding). Only train-split rows are accepted. Verified downloads are
reused and no image is duplicated to fill a missing prompt. No model is loaded.

    python tools/prepare_pickapic_dataset.py --index SELECTION/selected.jsonl --out PRIMARY
    python tools/prepare_pickapic_dataset.py --index SELECTION/counterpart.jsonl --out COUNTERPART --counterpart

Writes train.txt, manifest.jsonl (one row per prompt with zero or one image),
train_available.txt (prompts that have an image), source.json and provenance/.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import struct
import threading
import time


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "pickapic"
PROMPTS = ROOT / "dataset" / "pickscore" / "train.txt"
DATASET = "pickapic-anonymous/pickapic_v1"
REVISION = "8e69b58d729339cb7771133c70ee18b527fd4ae3"
POLICY = {False: "Earliest exact-caption human winner; fixed fallback when unlabelled",
          True: "Other image in the same original comparison as the primary selection"}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_prompts(path):
    return [line.strip() for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def shard_url(path):
    return f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{path}?download=1"


class Regions(io.RawIOBase):
    """Seekable parquet view which fails on any unrequested byte range."""

    def __init__(self, size, regions):
        self.size, self.regions, self.pos = size, regions, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        if whence not in (0, 1, 2):
            raise ValueError("invalid whence")
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        if self.pos < 0:
            raise ValueError("negative seek")
        return self.pos

    def tell(self):
        return self.pos

    def read(self, size=-1):
        if size < 0:
            size = self.size - self.pos
        if size == 0:
            return b""
        for offset, block in self.regions:
            if offset <= self.pos and self.pos + size <= offset + len(block):
                result = block[self.pos - offset:self.pos - offset + size]
                self.pos += size
                return result
        raise ValueError(f"unexpected parquet read at {self.pos}, length {size}")

    def readinto(self, buffer):
        result = self.read(len(buffer))
        buffer[:len(result)] = result
        return len(result)


class RangeClient:
    def __init__(self, max_bytes):
        self.bytes = 0
        self.max_bytes = max_bytes
        self.lock = threading.Lock()

    def get(self, session, url, start, end, file_size):
        """Require exact HTTP ranges, rejecting accidental full-file responses."""
        expected = end - start + 1
        for attempt in range(4):
            try:
                with session.get(url, headers={"Range": f"bytes={start}-{end}",
                                               "Accept-Encoding": "identity"},
                                 stream=True, timeout=(20, 120)) as response:
                    if (response.status_code != 206 or response.headers.get("Content-Range")
                            != f"bytes {start}-{end}/{file_size}"):
                        raise ValueError(f"invalid range response: {response.status_code}, "
                                         f"{response.headers.get('Content-Range')}")
                    with self.lock:
                        if self.bytes + expected > self.max_bytes:
                            raise RuntimeError("download byte budget exceeded")
                        self.bytes += expected
                    data = response.raw.read(expected + 1)
                    if len(data) != expected:
                        raise ValueError(f"short range: {len(data)} != {expected}")
                    return data
            except RuntimeError:
                raise
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(attempt + 1)


class RemoteParquet:
    """Footer and selected column chunks of one remote parquet file."""

    def __init__(self, client, session, item):
        import pyarrow.parquet as pq

        self.client, self.session = client, session
        self.url, self.size = shard_url(item["path"]), item["size"]
        tail = client.get(session, self.url, self.size - 8, self.size - 1, self.size)
        if tail[4:] != b"PAR1":
            raise ValueError("invalid parquet magic")
        footer_size = struct.unpack("<I", tail[:4])[0] + 8
        footer = client.get(session, self.url, self.size - footer_size, self.size - 1, self.size)
        self.metadata = pq.read_metadata(io.BytesIO(b"PAR1" + footer))
        self.base = [(0, b"PAR1"), (self.size - footer_size, footer)]

    def read_row_group(self, group_index, columns):
        import pyarrow.parquet as pq

        group, names = self.metadata.row_group(group_index), self.metadata.schema.names
        regions = list(self.base)
        for name in columns:
            column = group.column(names.index(name))
            start = column.dictionary_page_offset
            if start is None:
                start = column.data_page_offset
            end = start + column.total_compressed_size - 1
            regions.append((start, self.client.get(self.session, self.url, start, end, self.size)))
        reader = pq.ParquetFile(Regions(self.size, regions), metadata=self.metadata, pre_buffer=False)
        return reader.read_row_group(group_index, columns=list(columns), use_threads=False)


def validate_selection(rows, prompts, tree):
    if len(rows) != len(prompts):
        raise ValueError("selection must contain exactly one row per requested prompt")
    for index, row in enumerate(rows):
        if row["prompt_index"] != index or row["prompt"] != prompts[index]:
            raise ValueError(f"selection prompt/index mismatch: {index}")
        path = row["source_file"]
        if not re.fullmatch(r"data/train-[\w-]+\.parquet", path) or path not in tree:
            raise ValueError(f"not a pinned train shard: {path}")
        if (row["source_revision"] != REVISION or
                row["source_lfs_sha256"] != tree[path]["lfs"]["oid"]):
            raise ValueError("source revision/hash mismatch")
        side = row["source_image_index"]
        if side not in (0, 1) or row["source_image_column"] != f"jpg_{side}":
            raise ValueError("invalid selected image side")
        uid = row["image_uid"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", uid) or uid != row[f"image_{side}_uid"]:
            raise ValueError("invalid image UID")
        if row["caption"].strip() != prompts[index]:
            raise ValueError("source caption mismatch")


def validate_cached_record(record, target, out):
    """Verify cached correspondence as well as bytes before reuse or publication."""
    if (record.get("index") != target["prompt_index"] or
            record.get("prompt") != target["prompt"] or len(record.get("images", [])) != 1):
        raise ValueError("cached prompt/index mismatch")
    image = record["images"][0]
    for key, value in target.items():
        if key not in {"prompt_index", "prompt", "id"} and image.get(key) != value:
            raise ValueError(f"cached source mismatch: {key}")
    relative = Path(image["path"])
    path = (out / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(out.resolve()):
        raise ValueError("cached image path escapes dataset")
    if not path.is_file() or digest(path) != image["sha256"]:
        raise ValueError("cached image missing or SHA256 mismatch")


def extract_source(item, selected, out, client, indexed_filenames=False):
    import requests
    from PIL import Image

    record_path = out / "records" / (Path(item["path"]).stem + ".json")
    existing = {}
    targets_by_index = {row["prompt_index"]: row for row in selected}
    if record_path.exists():
        for row in json.loads(record_path.read_text(encoding="utf-8")):
            try:
                validate_cached_record(row, targets_by_index[row["index"]], out)
                existing[row["index"]] = row
            except (KeyError, ValueError, OSError, TypeError):
                pass
    pending = [s for s in selected if s["prompt_index"] not in existing]
    if not pending:
        return list(existing.values())
    with requests.Session() as session:
        parquet = RemoteParquet(client, session, item)
        grouped = {}
        for row in pending:
            grouped.setdefault((row["row_group"], row["source_image_index"]), []).append(row)
        for (group_index, side), targets in sorted(grouped.items()):
            table = parquet.read_row_group(group_index, ["caption", f"image_{side}_uid", f"jpg_{side}"])
            for target in targets:
                row = target["row"]
                if (table["caption"][row].as_py() != target["caption"] or
                        table[f"image_{side}_uid"][row].as_py() != target["image_uid"]):
                    raise ValueError(f"image provenance mismatch at prompt {target['prompt_index']}")
                data = table[f"jpg_{side}"][row].as_py()
                with Image.open(io.BytesIO(data)) as image:
                    width, height = image.size
                    fmt = image.format
                    image.verify()
                extension = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}.get(fmt)
                if extension is None:
                    raise ValueError(f"unsupported original image format: {fmt}")
                uid = target["image_uid"]
                # Counterpart UIDs can repeat across prompts; the index suffix keeps paths unique.
                suffix = f"_{target['prompt_index']:05d}" if indexed_filenames else ""
                relative = Path("images") / uid[:2] / (uid + suffix + extension)
                destination = out / relative
                destination.parent.mkdir(exist_ok=True)
                tmp = destination.with_suffix(destination.suffix + ".tmp")
                tmp.write_bytes(data)
                tmp.replace(destination)
                original = {k: v for k, v in target.items() if k not in {"prompt_index", "prompt", "id"}}
                original.update(path=relative.as_posix(), sha256=hashlib.sha256(data).hexdigest(),
                                bytes=len(data), width=width, height=height, format=fmt)
                index = target["prompt_index"]
                existing[index] = {"index": index, "prompt": target["prompt"], "images": [original]}
            atomic_json(record_path, [existing[i] for i in sorted(existing)])
            del table
    return list(existing.values())


def source_record(args, prompt_count):
    """source.json; its SHA256 enters every pool identity built from this dataset."""
    source = {"schema": "dualhead.pickapic.originals.v1", "dataset": DATASET,
              "revision": REVISION, "split": "train", "prompt_count": prompt_count,
              "prompts_sha256": digest(args.prompts), "selection_sha256": digest(args.index),
              "exclusions_sha256": digest(args.exclusions), "max_images_per_prompt": 1,
              "selection_policy": POLICY[args.counterpart],
              "image_processing": "Original embedded bytes, unchanged; preprocessing happens during encoding"}
    if args.counterpart:
        source["image_filename_policy"] = "uid_promptindex"
    return source


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", type=Path, required=True,
                        help="selected.jsonl or counterpart.jsonl from select_pickapic_images.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--counterpart", action="store_true",
                        help="the index holds counterpart images, whose UIDs may repeat across prompts")
    parser.add_argument("--prompts", type=Path, default=PROMPTS)
    parser.add_argument("--source-tree", type=Path, default=DATA / "source_tree.json")
    parser.add_argument("--exclusions", type=Path, default=DATA / "exclusions.json",
                        help="JSON list of {index, reason}; an empty list is accepted")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--max-network-gb", type=float, default=250)
    args = parser.parse_args(argv)
    if args.workers not in (1, 2) or (args.max_files is not None and args.max_files < 1):
        parser.error("use 1 or 2 workers, and a positive max-files")
    return args


def main(argv=None):
    args = parse_args(argv)
    out = args.out.resolve()
    for folder in (out, out / "images", out / "records", out / "provenance"):
        folder.mkdir(parents=True, exist_ok=True)
    with (out / ".prepare.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prompts = read_prompts(args.prompts)
        rows = [json.loads(line) for line in args.index.read_text(encoding="utf-8").splitlines()]
        tree = {item["path"]: item for item in json.loads(args.source_tree.read_text())
                if item.get("type") == "file"}
        validate_selection(rows, prompts, tree)
        exclusions_list = json.loads(args.exclusions.read_text())
        exclusions = {item["index"]: item["reason"] for item in exclusions_list}
        if len(exclusions) != len(exclusions_list) or any(i not in range(len(prompts)) for i in exclusions):
            raise ValueError("invalid exclusion indices")
        source = source_record(args, len(prompts))
        source_path = out / "source.json"
        if source_path.exists() and json.loads(source_path.read_text()) != source:
            raise ValueError("existing dataset source differs; use a new output directory")
        atomic_json(source_path, source)
        for path, name in ((args.prompts, "train.txt"), (args.index, "provenance/selected.jsonl"),
                           (args.source_tree, "provenance/source_tree.json"),
                           (args.exclusions, "provenance/exclusions.json")):
            destination = out / name
            if path.resolve() != destination.resolve():
                shutil.copyfile(path, destination)
        grouped = {}
        for row in rows:
            if row["prompt_index"] not in exclusions:
                grouped.setdefault(row["source_file"], []).append(row)
        files = sorted(grouped)
        if args.max_files is not None:
            files = files[:args.max_files]
        client = RangeClient(int(args.max_network_gb * 1_000_000_000))
        extracted, errors = {}, []
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(extract_source, tree[name], grouped[name], out, client,
                                       args.counterpart): name
                       for name in files}
            for completed, future in enumerate(as_completed(futures), 1):
                try:
                    for row in future.result():
                        extracted[row["index"]] = row
                except Exception as exc:
                    errors.append({"source_file": futures[future], "error": str(exc)})
                    print(f"[error] {futures[future]}: {type(exc).__name__}: {exc}", flush=True)
                print(f"[download] files {completed}/{len(files)}, images {len(extracted)}, "
                      f"network {client.bytes / 1e9:.3f} GB, elapsed {time.monotonic() - started:.0f}s",
                      flush=True)
        # Re-read all completed records so partial/resumed invocations retain earlier work.
        for record in sorted((out / "records").glob("*.json")):
            for row in json.loads(record.read_text(encoding="utf-8")):
                if row["index"] not in exclusions:
                    try:
                        validate_cached_record(row, rows[row["index"]], out)
                        extracted[row["index"]] = row
                    except (KeyError, ValueError, OSError, TypeError, IndexError):
                        extracted.pop(row["index"], None)
        manifest_tmp = out / "manifest.jsonl.tmp"
        with manifest_tmp.open("w", encoding="utf-8") as stream:
            for index, prompt in enumerate(prompts):
                row = extracted.get(index, {"index": index, "prompt": prompt, "images": [],
                                           "missing_reason": exclusions.get(index, "not_downloaded")})
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest_tmp.replace(out / "manifest.jsonl")
        # Training prompts: only those with an image, so every sampled prompt has a GAN reference.
        available_tmp = out / "train_available.txt.tmp"
        available_tmp.write_text("".join(prompts[i] + "\n" for i in sorted(extracted)), encoding="utf-8")
        available_tmp.replace(out / "train_available.txt")
        missing = [i for i in range(len(prompts)) if i not in extracted and i not in exclusions]
        summary = {"status": "COMPLETE" if not missing and not errors else "INCOMPLETE",
                   "requested_prompts": len(prompts), "images": len(extracted),
                   "excluded_prompts": len(exclusions), "missing_images": len(missing),
                   "missing_indices": missing, "errors": errors,
                   "network_bytes_this_invocation": client.bytes,
                   "elapsed_seconds": time.monotonic() - started,
                   "manifest_sha256": digest(out / "manifest.jsonl")}
        atomic_json(out / "download_summary.json", summary)
        print(json.dumps({k: v for k, v in summary.items() if k not in {"missing_indices", "errors"}}), flush=True)
        if errors or (missing and args.max_files is None):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
