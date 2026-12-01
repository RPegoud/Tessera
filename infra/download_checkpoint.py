"""Download the base checkpoint into the local HF cache and print its path.

uv run python infra/download_checkpoint.py [--repo Qwen/Qwen3-0.6B-Base]
"""

from __future__ import annotations

import argparse

from huggingface_hub import snapshot_download


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--revision", default=None, help="pin a commit for reproducibility")
    args = ap.parse_args()
    path = snapshot_download(
        args.repo,
        revision=args.revision,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*"],
    )
    print(path)


if __name__ == "__main__":
    main()
