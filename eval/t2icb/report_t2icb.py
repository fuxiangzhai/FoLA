#!/usr/bin/env python3
"""T2I-CompBench++ category summaries and paired bootstrap comparisons (1 image per prompt).

Note: ``overall`` is the unweighted mean of the 8 category means (reported as our summary
aggregate alongside the 8 official per-category scores).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re

CATS = ("color", "shape", "texture", "spatial", "non_spatial", "complex", "3d_spatial", "numeracy")
PER_IMAGE = {
    "color": "annotation_blip/vqa_result.json",
    "shape": "annotation_blip/vqa_result.json",
    "texture": "annotation_blip/vqa_result.json",
    "spatial": "labels/annotation_obj_detection_2d/vqa_result.json",
    "non_spatial": "annotation_clip/vqa_result.json",
    "complex": "annotation_3_in_1/vqa_result.json",
    "3d_spatial": "labels/annotation_obj_detection_3d/vqa_result.json",
    "numeracy": "annotation_num/vqa_result.json",
}
OFFICIAL = {
    "color": ("annotation_blip/blip_vqa_score.txt", r"score:\s*([0-9.eE+-]+)"),
    "shape": ("annotation_blip/blip_vqa_score.txt", r"score:\s*([0-9.eE+-]+)"),
    "texture": ("annotation_blip/blip_vqa_score.txt", r"score:\s*([0-9.eE+-]+)"),
    "spatial": ("labels/annotation_obj_detection_2d/avg_score.txt", r"score avg:\s*([0-9.eE+-]+)"),
    "non_spatial": ("annotation_clip/score_avg.txt", r"score avg:\s*([0-9.eE+-]+)"),
    "complex": ("annotation_3_in_1/vqa_score.txt", r"score avg:\s*([0-9.eE+-]+)"),
    "3d_spatial": ("labels/annotation_obj_detection_3d/avg_result.txt", r"avg score is\s*([0-9.eE+-]+)"),
    "numeracy": ("annotation_num/score.txt", r"avg:\s*([0-9.eE+-]+)"),
}


def cmd_summary(a):
    a.out.mkdir(parents=True, exist_ok=True)
    out, scores = dict(categories={}), {}
    for c in CATS:
        f = a.official / c / PER_IMAGE[c]
        if not f.exists():
            out["categories"][c] = None
            continue
        rows = json.loads(f.read_text())
        s = {int(r["question_id"]): float(r["answer"]) for r in rows}
        scores[c] = s
        mean = sum(s.values()) / len(s)
        off = a.official / c / OFFICIAL[c][0]
        m = re.search(OFFICIAL[c][1], off.read_text()) if off.exists() else None
        out["categories"][c] = dict(n=len(s), mean=round(mean, 4), official=float(m.group(1)) if m else None)
    done = [v["mean"] for v in out["categories"].values() if v]
    out["overall"] = round(sum(done) / len(done), 4) if len(done) == len(CATS) else None
    out["overall_note"] = "unweighted mean of the 8 category means"
    (a.out / "per_image.json").write_text(json.dumps({c: {str(k): v for k, v in s.items()} for c, s in scores.items()}))
    (a.out / "summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({c: (v["mean"] if v else None) for c, v in out["categories"].items()} | dict(overall=out["overall"])))


def cmd_compare(a):
    load = lambda label: json.loads((a.scores / label / "per_image.json").read_text())
    print("| Pair | " + " | ".join(CATS) + " | Mean of 8 [95% CI] |")
    print("|---|" + "---|" * (len(CATS) + 1))
    for pair in a.pairs:
        x, y = pair.split(":")
        if not ((a.scores / x / "per_image.json").exists() and (a.scores / y / "per_image.json").exists()):
            continue
        X, Y = load(x), load(y)
        diffs = {c: [X[c][k] - Y[c][k] for k in sorted(set(X[c]) & set(Y[c]), key=int)] for c in CATS if c in X and c in Y}
        cells = [f"{sum(d) / len(d) * 100:+.2f}" if d else "-" for d in (diffs.get(c, []) for c in CATS)]
        rng, bs = random.Random(0), []
        for _ in range(4000):
            bs.append(sum(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for d in diffs.values()) / len(diffs))
        bs.sort()
        est = sum(sum(d) / len(d) for d in diffs.values()) / len(diffs) * 100
        lo, hi = bs[100] * 100, bs[3899] * 100
        print(f"| {x} - {y} | " + " | ".join(cells) + f" | {est:+.2f} [{lo:+.2f}, {hi:+.2f}] |")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summary")
    s.add_argument("--official", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("compare")
    c.add_argument("--scores", type=Path, required=True)
    c.add_argument("--pairs", nargs="+", required=True)
    a = p.parse_args()
    dict(summary=cmd_summary, compare=cmd_compare)[a.cmd](a)


if __name__ == "__main__":
    main()
