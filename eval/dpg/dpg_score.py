#!/usr/bin/env python3
"""DPG-Bench scoring reproducing ELLA's official ``dpg_bench/compute_dpg_bench.py`` protocol.

Splits GPU VQA inference (mPLUG-large via ModelScope) from offline dependency-propagated
scoring and paired bootstrap comparison.

Commands:
  export   --inputs dpg1065.jsonl --gen <gen_dir> --out <flat_dir> [--pic-num 1|4]
  answer   --inputs dpg1065.jsonl --csv dpg_bench.csv --images <flat_dir> --out <score_dir> \
           --model <mplug_dir> --shard 0 --shards 1
  summary  --inputs dpg1065.jsonl --csv dpg_bench.csv --out <score_dir>
  compare  --csv dpg_bench.csv --candidate <score_dir> --reference <score_dir> [--out report.md]
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from math import comb
from pathlib import Path
import random
import sys

OFFICIAL_DROPPED = ("partiprompts97",)


def install_fairseq_stand_in():
    """Import-time stand-in for fairseq when running ModelScope mPLUG on Python >= 3.11."""
    import importlib.abc
    import importlib.machinery
    import types

    class Placeholder(type):
        def __call__(cls, *args, **kwargs):
            if len(args) == 1 and not kwargs and callable(args[0]):
                return args[0]
            raise RuntimeError(f"fairseq stand-in: {cls.__module__}.{cls.__qualname__} is not available")

    class StubModule(types.ModuleType):
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            value = Placeholder(name, (), {"__module__": self.__name__})
            setattr(self, name, value)
            return value

    class Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, fullname, path, target=None):
            if fullname == "fairseq" or fullname.startswith("fairseq."):
                return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
            return None

        def create_module(self, spec):
            return StubModule(spec.name)

        def exec_module(self, module):
            module.__path__ = []

    sys.meta_path.insert(0, Finder())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path: Path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_atomic(path: Path, text: str):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def load_questions(csv_path: Path):
    """Load official ``dpg_bench.csv`` preserving CSV order (and official row-0 skip)."""
    with Path(csv_path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    items = {}
    for i, r in enumerate(rows):
        if i == 0:
            continue
        qid = int(r["proposition_id"])
        deps = [int(d.strip()) for d in r["dependency"].split(",")]
        q = items.setdefault(r["item_id"], dict(qid2tuple={}, qid2dependency={}, qid2question={}))
        q["qid2tuple"][qid] = r["tuple"]
        q["qid2dependency"][qid] = deps
        q["qid2question"][qid] = r["question_natural_language"]
    return items


def score_item(q, crops):
    scores, orig = [], None
    for answers in crops:
        s = {qid: float(answers[qid] == "yes") for qid in q["qid2question"]}
        orig = dict(s)
        for qid, parents in q["qid2dependency"].items():
            if any(p != 0 and s[p] == 0 for p in parents):
                s[qid] = 0
        scores.append(sum(s.values()) / len(s))
    return sum(scores) / len(scores), orig


def summarize(questions, answers):
    item_scores, failed, l2 = {}, [], defaultdict(list)
    for item, crops in answers.items():
        q = questions[item]
        try:
            score, orig = score_item(q, crops)
        except KeyError:
            failed.append(item)
            continue
        item_scores[item] = score
        for qid, tup in q["qid2tuple"].items():
            l2[tup.split("(")[0].strip()].append(orig[qid])
    l1 = defaultdict(list)
    for cat, vals in l2.items():
        l1[cat.split("-")[0].strip()].extend(vals)
    mean = lambda v: 100.0 * sum(v) / len(v)
    return (
        dict(
            dpg=mean(list(item_scores.values())),
            items=len(item_scores),
            failed=sorted(failed),
            l1={k: mean(v) for k, v in sorted(l1.items())},
            l2={k: mean(v) for k, v in sorted(l2.items())},
        ),
        item_scores,
    )


def mplug_vqa(model_dir: Path, device: str):
    import importlib.util

    if importlib.util.find_spec("fairseq") is None:
        install_fairseq_stand_in()
    import torch
    from modelscope.models.multi_modal import MPlugForAllTasks
    from modelscope.pipelines.base import Pipeline
    from modelscope.preprocessors import MPlugPreprocessor
    from modelscope.utils.constant import Tasks

    class MPlugVQAPipeline(Pipeline):
        group_key = Tasks.visual_question_answering

        def __init__(self, model, **kwargs):
            super().__init__(model=model, preprocessor=None, **kwargs)
            assert isinstance(self.model, MPlugForAllTasks), type(self.model)
            self.preprocessor = MPlugPreprocessor(self.model.model_dir)
            self.model.eval()

        def forward(self, inputs, **forward_params):
            with torch.no_grad():
                return super().forward(inputs, **forward_params)

        def postprocess(self, inputs, **postprocess_params):
            return inputs

    return MPlugVQAPipeline(model=str(model_dir), device=device)


def cmd_export(a):
    from PIL import Image

    meta = read_jsonl(a.inputs)
    a.out.mkdir(parents=True, exist_ok=True)
    for idx, m in enumerate(meta):
        folder = a.gen / "images" / f"{idx:05d}"
        files = [folder / "samples" / f"{s:05d}.png" for s in range(a.pic_num)]
        for f in files:
            if not f.is_file():
                raise SystemExit(f"missing image {f}")
        target = a.out / f'{m["id"]}.png'
        if target.is_symlink() or target.exists():
            target.unlink()
        if a.pic_num == 1:
            target.symlink_to(files[0].resolve())
            continue
        tiles = [Image.open(f).convert("RGB") for f in files]
        r = tiles[0].size[0]
        grid = Image.new("RGB", (2 * r, 2 * r))
        for t, xy in zip(tiles, ((0, 0), (r, 0), (0, r), (r, r))):
            grid.paste(t, xy)
        grid.save(target)
    write_atomic(
        a.out / "export.json",
        json.dumps(dict(gen=str(a.gen.resolve()), images=len(meta), pic_num=a.pic_num), indent=2),
    )
    print(f"exported {len(meta)} images ({a.pic_num} per item) to {a.out}")


def cmd_answer(a):
    from PIL import Image

    export = json.loads((a.images / "export.json").read_text())
    pic_num = export["pic_num"]
    questions = load_questions(a.csv)
    items = [m["id"] for m in read_jsonl(a.inputs)][a.shard :: a.shards]
    out = a.out / "answers"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"shard{a.shard:02d}.jsonl"
    done = {r["item_id"] for r in read_jsonl(path)} if path.exists() else set()
    vqa = mplug_vqa(a.model, a.device)
    with path.open("a") as f:
        for item in items:
            if item in done:
                continue
            q = questions.get(item)
            image_path = a.images / f"{item}.png"
            image = Image.open(image_path)
            r = image.size[0] // (2 if pic_num == 4 else 1)
            boxes = [(0, 0, r, r), (r, 0, 2 * r, r), (0, r, r, 2 * r), (r, r, 2 * r, 2 * r)][:pic_num]
            crops = []
            qs = dict(q["qid2question"]) if q else {}
            for box in boxes:
                crop = image if pic_num == 1 else image.crop(box)
                crops.append({str(qid): vqa({"image": crop, "question": text})["text"] for qid, text in qs.items()})
            f.write(json.dumps(dict(item_id=item, image=str(image_path.resolve()), resolution=r, crops=crops)) + "\n")
            f.flush()
    print(f"shard {a.shard}/{a.shards}: {len(items)} items answered in {path}")


def load_answers(score_dir: Path):
    answers = {}
    for path in sorted((score_dir / "answers").glob("shard*.jsonl")):
        for r in read_jsonl(path):
            answers[r["item_id"]] = [{int(k): v for k, v in c.items()} for c in r["crops"]]
    return answers


def cmd_summary(a):
    questions = load_questions(a.csv)
    expected = [m["id"] for m in read_jsonl(a.inputs)]
    answers = load_answers(a.out)
    missing = [i for i in expected if i not in answers]
    if missing:
        raise SystemExit(f"{len(missing)} items not answered yet, e.g. {missing[:3]}")
    summary, item_scores = summarize(questions, answers)
    if tuple(summary["failed"]) != OFFICIAL_DROPPED:
        raise SystemExit(f'unexpected failed items {summary["failed"]} (official drops {OFFICIAL_DROPPED})')
    write_atomic(
        a.out / "items.jsonl",
        "".join(json.dumps(dict(item_id=k, score=v)) + "\n" for k, v in item_scores.items()),
    )
    write_atomic(a.out / "summary.json", json.dumps(summary, indent=2))
    print(
        f"{a.out.name}: DPG {summary['dpg']:.2f} over {summary['items']} items; "
        + ", ".join(f"{k} {v:.1f}" for k, v in summary["l1"].items())
    )


def sign_test(b: int, c: int) -> float:
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def cmd_compare(a):
    questions = load_questions(a.csv)
    runs = []
    for d in (a.candidate, a.reference):
        s, items = summarize(questions, load_answers(d))
        runs.append((d.name, s, items))
    (cn, cs, ci), (rn, rs, ri) = runs
    common = sorted(set(ci) & set(ri))
    diffs = [ci[k] - ri[k] for k in common]
    rng = random.Random(0)
    boots = sorted(100.0 * sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(a.bootstrap))
    lo, hi = boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]
    better, worse = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    head = "| Comparison | DPG diff [95% CI] | Better vs Worse (sign test) | " + " | ".join(cs["l1"]) + " |"
    row = (
        f"| {cn} - {rn} | {cs['dpg'] - rs['dpg']:+.2f} [{lo:+.2f}, {hi:+.2f}] | {better} vs {worse} "
        f"(p = {sign_test(better, worse):.3f}) | "
        + " | ".join(f"{cs['l1'][k] - rs['l1'].get(k, float('nan')):+.1f}" for k in cs["l1"])
        + " |"
    )
    text = f"{head}\n|{'---|' * (3 + len(cs['l1']))}\n{row}\n\n{cn}: {cs['dpg']:.2f}, {rn}: {rs['dpg']:.2f}\n"
    print(text)
    if a.out:
        write_atomic(a.out, text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("export")
    e.add_argument("--inputs", type=Path, required=True)
    e.add_argument("--gen", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--pic-num", type=int, choices=(1, 4), default=1)

    s = sub.add_parser("answer")
    s.add_argument("--inputs", type=Path, required=True)
    s.add_argument("--csv", type=Path, required=True, help="Official ELLA dpg_bench.csv")
    s.add_argument("--images", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--model", type=Path, required=True, help="Local mPLUG-large VQA model directory")
    s.add_argument("--device", default="gpu")
    s.add_argument("--shard", type=int, default=0)
    s.add_argument("--shards", type=int, default=1)

    m = sub.add_parser("summary")
    m.add_argument("--inputs", type=Path, required=True)
    m.add_argument("--csv", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)

    c = sub.add_parser("compare")
    c.add_argument("--csv", type=Path, required=True)
    c.add_argument("--candidate", type=Path, required=True)
    c.add_argument("--reference", type=Path, required=True)
    c.add_argument("--bootstrap", type=int, default=10000)
    c.add_argument("--out", type=Path)

    a = p.parse_args()
    dict(export=cmd_export, answer=cmd_answer, summary=cmd_summary, compare=cmd_compare)[a.cmd](a)


if __name__ == "__main__":
    main()
