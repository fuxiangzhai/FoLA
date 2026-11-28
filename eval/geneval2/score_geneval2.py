#!/usr/bin/env python3
"""GenEval 2 (Soft-TIFA GM with Qwen3-VL-8B-Instruct) input preparation and sharded scoring.

Commands:
  inputs  --data <geneval2_data.jsonl> --out <out_dir>
  score   --gen <gen_dir> --data <geneval2_data.jsonl> --meta <geneval2_800.jsonl> \
          --vendor <official evaluation.py> --model <Qwen3-VL-8B-Instruct dir> \
          --python <python_bin> --gpus 0,1,2,3 --out <score_dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


SKILLS = ("object", "count", "position", "verb", "attribute")


def read_jsonl(path: Path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def cmd_inputs(a):
    data = read_jsonl(a.data)
    assert len({d["prompt"] for d in data}) == len(data), "GenEval 2 prompts must be unique"
    a.out.mkdir(parents=True, exist_ok=True)
    out = [dict(id=f"g2_{k:03d}", prompt=d["prompt"]) for k, d in enumerate(data)]
    (a.out / "geneval2_800.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    print(json.dumps(dict(prompts=len(out), data_sha256=sha256_file(a.data))))


def cmd_score(a):
    from scipy.stats import gmean

    data = read_jsonl(a.data)
    meta = read_jsonl(a.meta)
    assert [m["prompt"] for m in meta] == [d["prompt"] for d in data], "metadata order differs from GenEval 2 data"
    a.out.mkdir(parents=True, exist_ok=True)

    vendor = a.out.parent / "_evaluation_local.py"
    src = Path(a.vendor).read_text()
    assert src.count('"Qwen/Qwen3-VL-8B-Instruct"') == 2, "unexpected official evaluation.py"
    vendor.write_text(
        src.replace('"Qwen/Qwen3-VL-8B-Instruct"', 'os.environ["GENEVAL2_QWEN"]').replace(
            "import re\n", "import os\nimport re\n", 1
        )
    )

    gpus = a.gpus.split(",")
    procs, shards = [], []
    for k, g in enumerate(gpus):
        idx = list(range(k, len(data), len(gpus)))
        bench = a.out / f"bench.shard{k}.jsonl"
        images = a.out / f"images.shard{k}.json"
        result = a.out / f"score_lists.shard{k}.json"
        shards.append((idx, result))
        if result.exists():
            continue
        bench.write_text("".join(json.dumps(data[i]) + "\n" for i in idx))
        mapping = {}
        for i in idx:
            img = a.gen / "images" / f"{i:05d}" / "samples" / "00000.png"
            if not img.is_file():
                raise SystemExit(f"missing generated image: {img}")
            mapping[data[i]["prompt"]] = str(img.resolve())
        images.write_text(json.dumps(mapping))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, GENEVAL2_QWEN=str(a.model), HF_HUB_OFFLINE="1")
        log = open(a.out / f"eval.shard{k}.log", "w")
        procs.append(
            subprocess.Popen(
                [
                    a.python,
                    str(vendor),
                    "--benchmark_data",
                    str(bench),
                    "--image_filepath_data",
                    str(images),
                    "--method",
                    "soft_tifa_gm",
                    "--output_file",
                    str(result),
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        )

    bad = [p.wait() for p in procs]
    assert not any(bad), f"evaluation shards failed: {bad}; see {a.out}/eval.shard*.log"

    lists = {}
    for idx, result in shards:
        for i, s in zip(idx, json.loads(result.read_text())):
            lists[i] = s
    assert len(lists) == len(data)

    items, skill = [], {s: [0.0, 0] for s in SKILLS}
    for i, d in enumerate(data):
        s = lists[i]
        items.append(
            dict(
                item_id=meta[i]["id"],
                prompt=d["prompt"],
                score=float(gmean(s)),
                am=sum(s) / len(s),
                atoms=s,
                atom_count=d["atom_count"],
            )
        )
        for v, k in zip(s, d["skills"]):
            skill[k][0] += v
            skill[k][1] += 1

    (a.out / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items))
    summary = dict(
        images=len(items),
        soft_tifa_gm=100.0 * sum(r["score"] for r in items) / len(items),
        soft_tifa_am=100.0 * sum(r["am"] for r in items) / len(items),
        per_skill_am={k: 100.0 * v / n for k, (v, n) in skill.items() if n},
        gen=str(a.gen),
        model=str(a.model),
        vendor_sha256=sha256_file(a.vendor),
    )
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("inputs")
    i.add_argument("--data", type=Path, required=True)
    i.add_argument("--out", type=Path, required=True)

    s = sub.add_parser("score")
    s.add_argument("--gen", type=Path, required=True, help="FoLA generator output directory")
    s.add_argument("--data", type=Path, required=True, help="Official GenEval 2 benchmark JSONL")
    s.add_argument("--meta", type=Path, required=True, help="geneval2_800.jsonl from 'inputs'")
    s.add_argument("--vendor", type=Path, required=True, help="Path to official GenEval 2 evaluation.py")
    s.add_argument("--model", type=Path, required=True, help="Local Qwen3-VL-8B-Instruct directory")
    s.add_argument("--python", default="python")
    s.add_argument("--gpus", default="0")
    s.add_argument("--out", type=Path, required=True)

    a = p.parse_args()
    dict(inputs=cmd_inputs, score=cmd_score)[a.cmd](a)


if __name__ == "__main__":
    main()
