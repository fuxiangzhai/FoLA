#!/usr/bin/env python3
"""Export Hugging Face FuxiangZhai/FoLA-14K into images + JSONL for Stage-1 SFT and Stage-2 OPSD.

Example:
  python scripts/prepare_fola14k.py --dataset FuxiangZhai/FoLA-14K --out data/fola14k
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import Image as HFImage, load_dataset


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="FuxiangZhai/FoLA-14K", help="HF dataset ID or local directory")
    p.add_argument("--out", type=Path, required=True, help="Output directory for images/ and JSONL files")
    args = p.parse_args()

    img_dir = args.out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(args.dataset, split="train").cast_column("image", HFImage(decode=False))
    sft_rows, opsd_rows = [], []

    for row in ds:
        img_info = row["image"]
        out_img = img_dir / f"{row['id']}.jpg"
        if not out_img.exists():
            if img_info.get("bytes") is not None:
                out_img.write_bytes(img_info["bytes"])
            else:
                out_img.write_bytes(Path(img_info["path"]).read_bytes())
        base = dict(
            id=row["id"],
            prompt=row["prompt"],
            checks=row["checks"],
            check_text=row["check_text"],
        )
        sft_rows.append(dict(base, image_path=str(out_img.resolve())))
        opsd_rows.append(base)

    (args.out / "fola14k_sft.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sft_rows), encoding="utf-8"
    )
    (args.out / "fola14k_checklists.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in opsd_rows), encoding="utf-8"
    )
    print(f"Exported {len(sft_rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
