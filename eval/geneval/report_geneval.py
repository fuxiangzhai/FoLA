#!/usr/bin/env python3
"""Aggregate GenEval detector JSONL outputs (official 6-task mean) and paired bootstrap comparisons.

Example:
  python eval/geneval/report_geneval.py \
      --metadata geneval_metadata.jsonl \
      --scores outputs/geneval_scores \
      --labels bagel fola_sft fola \
      --pairs fola:bagel fola:fola_sft \
      --out outputs/geneval_report.md
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import re


def read_jsonl(path: Path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def load_scores(path: Path):
    d = {}
    for row in read_jsonl(path):
        m = re.search(r"/(\d+)/samples/(\d+)\.png$", row["filename"])
        if not m:
            raise ValueError(f"Cannot parse prompt/sample index from {row['filename']}")
        d[(int(m.group(1)), int(m.group(2)))] = bool(row["correct"])
    return d


def overall(scores: dict, keys, tags):
    """Official GenEval aggregate: unweighted mean of the 6 per-task accuracies."""
    by_task = defaultdict(list)
    for k in keys:
        by_task[tags[k[0]]].append(scores[k])
    per_task = {c: sum(v) / len(v) for c, v in by_task.items()}
    return sum(per_task.values()) / len(per_task), per_task


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metadata", type=Path, required=True, help="GenEval metadata JSONL with 'tag' field (553 lines)")
    p.add_argument("--scores", type=Path, required=True, help="Directory containing <label>.jsonl detector results")
    p.add_argument("--labels", nargs="+", required=True)
    p.add_argument("--pairs", nargs="*", default=[], help="Paired comparisons formatted as cand:ref")
    p.add_argument("--num-images", type=int, default=2, help="Samples per prompt to include (default 2)")
    p.add_argument("--bootstrap", type=int, default=4000)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    tags = [r["tag"] for r in read_jsonl(args.metadata)]
    cats = sorted(set(tags))
    loaded = {k: load_scores(args.scores / f"{k}.jsonl") for k in args.labels if (args.scores / f"{k}.jsonl").exists()}

    lines = [
        f"# GenEval Results ({len(tags)} prompts x {args.num_images} images)",
        "",
        "GenEval overall = official unweighted mean of the 6 per-task accuracies.",
        "",
        "| Model | Images | **GenEval** | " + " | ".join(cats) + " |",
        "|---|---|---|" + "---|" * len(cats),
    ]
    for label, d in loaded.items():
        keys = [k for k in d if k[1] < args.num_images]
        ov, per = overall(d, keys, tags)
        lines.append(
            f"| {label} | {len(keys)} | **{ov * 100:.2f}** | "
            + " | ".join(f"{per[c] * 100:.1f}" if c in per else "-" for c in cats)
            + " |"
        )

    if args.pairs:
        lines += [
            "",
            "| Comparison | Images | GenEval diff [95% CI] | Fix / Break | Per task |",
            "|---|---|---|---|---|",
        ]
        for pair in args.pairs:
            x, y = pair.split(":")
            if x not in loaded or y not in loaded:
                continue
            keys = sorted(k for k in set(loaded[x]) & set(loaded[y]) if k[1] < args.num_images)
            by_prompt = defaultdict(list)
            for k in keys:
                by_prompt[k[0]].append(int(loaded[x][k]) - int(loaded[y][k]))
            strata = defaultdict(list)
            for idx in sorted(by_prompt):
                strata[tags[idx]].append(idx)

            def calc_diff(draw):
                return sum(
                    sum(sum(by_prompt[i]) for i in ps) / sum(len(by_prompt[i]) for i in ps)
                    for ps in draw.values()
                ) / len(draw)

            rng = random.Random(0)
            bs = sorted(
                calc_diff({c: [rng.choice(ps) for _ in ps] for c, ps in strata.items()})
                for _ in range(args.bootstrap)
            )
            lo = bs[int(0.025 * len(bs))] * 100
            hi = bs[int(0.975 * len(bs)) - 1] * 100
            est = calc_diff(strata) * 100
            fix = sum(1 for k in keys if loaded[x][k] and not loaded[y][k])
            brk = sum(1 for k in keys if loaded[y][k] and not loaded[x][k])
            per_str = ", ".join(
                f"{c} {sum(sum(by_prompt[i]) for i in strata[c]) / sum(len(by_prompt[i]) for i in strata[c]) * 100:+.1f}"
                for c in cats
                if c in strata
            )
            lines.append(f"| {x} - {y} | {len(keys)} | {est:+.2f} [{lo:+.2f}, {hi:+.2f}] | {fix} / {brk} | {per_str} |")

    text = "\n".join(lines) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
