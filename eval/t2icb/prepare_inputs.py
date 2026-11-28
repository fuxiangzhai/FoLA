#!/usr/bin/env python3
"""Prepare T2I-CompBench++ 8x300 validation metadata and frozen 8-image batch plan.

Example:
  python eval/t2icb/prepare_inputs.py --dataset /path/to/T2I-CompBench/examples/dataset --out inputs/t2icb
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

CATEGORIES = ("color", "shape", "texture", "spatial", "non_spatial", "complex", "3d_spatial", "numeracy")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    rows, files = [], {}
    for c in CATEGORIES:
        f = a.dataset / f"{c}_val.txt"
        prompts = [l.strip() for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        files[c] = dict(file=str(f), sha256=hashlib.sha256(f.read_bytes()).hexdigest(), prompts=len(prompts))
        rows += [
            dict(id=f"{c}_{i:06d}", prompt=t, category=f"t2icb_{c}", t2i_category=c, prompt_index=i)
            for i, t in enumerate(prompts)
        ]

    (a.out / "t2icb2400.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    batches = [[[j, 0] for j in range(i, min(i + 8, len(rows)))] for i in range(0, len(rows), 8)]
    (a.out / "t2icb_batches.json").write_text(json.dumps(dict(single_prompt_indices=[], frozen_batches=batches)))
    (a.out / "inputs.json").write_text(
        json.dumps(dict(categories=CATEGORIES, files=files, prompts=len(rows), batches=len(batches)), indent=2)
    )
    print(json.dumps(dict(prompts=len(rows), batches=len(batches), per_category={c: v["prompts"] for c, v in files.items()})))


if __name__ == "__main__":
    main()
