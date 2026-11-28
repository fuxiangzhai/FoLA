#!/usr/bin/env python3
"""Export FoLA generator outputs into the official T2I-CompBench++ evaluator layout (1 image/prompt)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re


def prompt_key(prompt: str) -> str:
    k = prompt.strip().split(".", 1)[0].lower().replace("/", " ").replace("\\", " ").replace("_", " ")
    return re.sub(r"\s+", " ", k).strip()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--meta", type=Path, required=True, help="t2icb2400.jsonl")
    p.add_argument("--gen", type=Path, required=True, help="FoLA generator output directory")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    rows = [json.loads(l) for l in a.meta.read_text().splitlines() if l.strip()]
    missing, n = [], 0
    for i, r in enumerate(rows):
        src = a.gen / "images" / f"{i:05d}" / "samples" / "00000.png"
        if not src.is_file():
            missing.append(str(src))
            continue
        d = a.out / r["t2i_category"] / "samples"
        d.mkdir(parents=True, exist_ok=True)
        dst = d / f"{prompt_key(r['prompt'])}_{r['prompt_index']:06d}.png"
        if dst.exists():
            dst.unlink()
        os.link(src, dst)
        n += 1
    if missing:
        raise SystemExit(f"{len(missing)} images missing, e.g. {missing[:3]}")
    (a.out / "export.json").write_text(json.dumps(dict(gen=str(a.gen), meta=str(a.meta), images=n)))
    print(json.dumps(dict(images=n, out=str(a.out))))


if __name__ == "__main__":
    main()
