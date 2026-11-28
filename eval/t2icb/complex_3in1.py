#!/usr/bin/env python3
"""Official T2I-CompBench++ 3-in-1 formula for the complex category with configurable ``--num_images``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--outpath", type=Path, required=True)
    p.add_argument("--data_path", type=Path, required=True)
    p.add_argument("--num_images", type=int, default=1)
    a = p.parse_args()

    o, num = a.outpath, a.num_images
    ans = lambda f: [float(r["answer"]) for r in json.loads((o / f).read_text())]
    attr = ans("annotation_blip/vqa_result.json")
    spat = ans("labels/annotation_obj_detection_2d/vqa_result.json")
    act = ans("annotation_clip/vqa_result.json")

    lines = lambda f: [l.strip("\n").split(".")[0].lower() for l in (a.data_path / f).read_text().splitlines(True)]
    spatial = lines("complex_val_spatial.txt")
    action = lines("complex_val_action.txt")
    data = [d for d in lines("complex_val.txt") if d]
    assert len(attr) == len(spat) == len(act) == num * len(data), (len(attr), len(spat), len(act), len(data))

    total = []
    for i, d in enumerate(data):
        for j in range(i * num, (i + 1) * num):
            if d in spatial:
                total.append((spat[j] + attr[j]) * 0.5)
            elif d in action:
                total.append((act[j] + attr[j]) * 0.5)
            else:
                total.append((attr[j] + spat[j] + act[j]) / 3.0)

    (o / "annotation_3_in_1").mkdir(exist_ok=True)
    (o / "annotation_3_in_1/vqa_result.json").write_text(
        json.dumps([dict(question_id=i, answer=s) for i, s in enumerate(total)])
    )
    (o / "annotation_3_in_1/vqa_score.txt").write_text(f"score avg:{sum(total) / len(total)}")
    print(f"complex 3-in-1 ({num} per prompt): {sum(total) / len(total):.4f} over {len(total)} images")


if __name__ == "__main__":
    main()
