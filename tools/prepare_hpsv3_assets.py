#!/usr/bin/env python3
"""Download the pinned official HPSv3 scorer into reward_ckpts/HPSv3 and verify it.

    HPSv3.safetensors   MizzenAI/HPSv3: the complete fine-tuned Qwen2-VL reward model
    qwen2_vl/           Qwen/Qwen2-VL-7B-Instruct config, tokenizer and processor only

The original Qwen backbone weights are not needed. The architecture comes from the
pinned Qwen2-VL config, never from MizzenAI/HPSv3/config.json (it declares Qwen2.5-VL,
unlike the official HPSv3 code and this checkpoint). Every file is SHA256-checked.

    python tools/prepare_hpsv3_assets.py [--root reward_ckpts/HPSv3] [--verify-only]
"""
import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / "reward_ckpts" / "HPSv3"
REVISIONS = {"MizzenAI/HPSv3": "4f81e3e09edd82fe3c5f636444c721b592a735ca",
             "Qwen/Qwen2-VL-7B-Instruct": "eed13092ef92e448dd6875b2a00151bd3f7db0ac"}
CHECKPOINT, PROCESSOR = "HPSv3.safetensors", "qwen2_vl"
# path under the asset root -> (repository, bytes, sha256)
FILES = {
    "HPSv3.safetensors": ("MizzenAI/HPSv3", 16584387300,
                          "a13d7ff5a07b7ffa0f7824e60d62e6ae144541ceefd5224b4c08fda7ab39f353"),
    "qwen2_vl/LICENSE": ("Qwen/Qwen2-VL-7B-Instruct", 11343,
                         "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"),
    "qwen2_vl/README.md": ("Qwen/Qwen2-VL-7B-Instruct", 17731,
                           "9d30300f11d64f1b424c3d07d85139c24d5382e18ba6a3705739e9a36fe0b651"),
    "qwen2_vl/chat_template.json": ("Qwen/Qwen2-VL-7B-Instruct", 1050,
                                    "ad60d90252ed0b0705ba14e2d0ad0fec0beac1ea955642b54059b36052d8bc96"),
    "qwen2_vl/config.json": ("Qwen/Qwen2-VL-7B-Instruct", 1197,
                             "4745aaba24756172765cb804b86512792202df6c65ac28989355971bbb27649c"),
    "qwen2_vl/generation_config.json": ("Qwen/Qwen2-VL-7B-Instruct", 244,
                                        "85fb0349cef993fe7d1cab4baa61c81a42326c3a549dc220fcecb43e6eea3413"),
    "qwen2_vl/merges.txt": ("Qwen/Qwen2-VL-7B-Instruct", 1671839,
                            "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"),
    "qwen2_vl/preprocessor_config.json": ("Qwen/Qwen2-VL-7B-Instruct", 347,
                                          "b5eaad0c2815f07631535dcc58f3c462b0d73693638ad21d19f3c50820eae1cc"),
    "qwen2_vl/tokenizer.json": ("Qwen/Qwen2-VL-7B-Instruct", 7029741,
                                "cb63a0a23eef3d5b01063a9880a1925a65aaf4d1591d519910ee3527852950a0"),
    "qwen2_vl/tokenizer_config.json": ("Qwen/Qwen2-VL-7B-Instruct", 4190,
                                       "ff5c4fd898fe8c39591eb70e5d39d2782802d4204d6ae9ba1223252f354842a0"),
    "qwen2_vl/vocab.json": ("Qwen/Qwen2-VL-7B-Instruct", 2776833,
                            "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root=DEFAULT_ROOT):
    """Return {path under root: sha256}; raise unless every pinned file matches."""
    root = Path(root)
    for name, (_, size, expected) in FILES.items():
        path = root / name
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"missing or incomplete HPSv3 asset: {path}")
        if sha256_file(path) != expected:
            raise ValueError(f"HPSv3 asset SHA256 mismatch: {path}")
    return {name: expected for name, (_, _, expected) in FILES.items()}


def download(root=DEFAULT_ROOT):
    from huggingface_hub import hf_hub_download

    root = Path(root)
    for name, (repo, size, _) in FILES.items():
        path = root / name
        if not path.is_file() or path.stat().st_size != size:
            print(f"[download] {repo} {path.name}", flush=True)
            hf_hub_download(repo, path.name, revision=REVISIONS[repo], local_dir=path.parent)
    return verify(root)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    (verify if args.verify_only else download)(args.root)
    print(f"[verified] {len(FILES)} pinned HPSv3 files under {args.root}", flush=True)


if __name__ == "__main__":
    main()
