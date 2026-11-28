# Evaluation Protocol

All four benchmarks use the same deterministic sampling protocol: 50 flow timesteps (49 Euler steps), timestep shift 3.0, text guidance 4.0 (global renorm), resolution 1024×1024, and per-`(seed, prompt, sample)` CPU Gaussian noise.

| Benchmark | Prompts | Images / Prompt | Master Seed | Batch Size | Official Evaluator |
|---|---|---|---|---|---|
| **GenEval** | 553 | 2 | `2026110501` | 2 | Mask2Former (Swin-S) + ViT-L-14 |
| **DPG-Bench** | 1,065 (1,064 scored) | 1 | `20261013` | 8 | mPLUG-large VQA (ELLA protocol) |
| **GenEval 2** | 800 | 1 | `20261013` | 4 | Soft-TIFA GM (Qwen3-VL-8B-Instruct) |
| **T2I-CompBench++** | 2,400 (8 × 300) | 1 | `20261013` | 8 | BLIP-VQA / UniDet 2D & 3D / CLIP / 3-in-1 |

> **Reproducibility note:** Image noise is strictly independent of batching and GPU count. However, BF16 matrix multiplications vary slightly with batch size, so use the same `--batch-size` (or a frozen `--batch-plan`) for bit-exact reproduction.

## 1. GenEval

1. Generate images with `inference/generate.py`:
   ```bash
   python inference/generate.py \
     --model-path /path/to/FoLA \
     --metadata /path/to/geneval_metadata.jsonl \
     --num-images 2 --seed 2026110501 --batch-size 2 \
     --output outputs/geneval/fola
   ```
2. Score with the official [GenEval](https://github.com/djghosh13/geneval) detector (`eval/geneval/score_geneval.sh`), then aggregate:
   ```bash
   python eval/geneval/report_geneval.py \
     --metadata /path/to/geneval_metadata.jsonl \
     --scores outputs/geneval/scores \
     --labels bagel fola_sft fola \
     --pairs fola:bagel fola:fola_sft
   ```

## 2. DPG-Bench

1. Generate 1 image per prompt (`--num-images 1 --seed 20261013 --batch-size 8`).
2. Export, answer with mPLUG-large (`damo/mplug_visual-question-answering_coco_large_en`, tag `v1.0.0`), and summarize using `eval/dpg/dpg_score.py`:
   ```bash
   python eval/dpg/dpg_score.py export  --inputs dpg1065.jsonl --gen outputs/dpg/fola --out outputs/dpg/flat/fola --pic-num 1
   python eval/dpg/dpg_score.py answer  --inputs dpg1065.jsonl --csv /path/to/ELLA/dpg_bench/dpg_bench.csv \
     --images outputs/dpg/flat/fola --out outputs/dpg/scores/fola --model /path/to/mplug_vqa --shard 0 --shards 1
   python eval/dpg/dpg_score.py summary --inputs dpg1065.jsonl --csv /path/to/ELLA/dpg_bench/dpg_bench.csv \
     --out outputs/dpg/scores/fola
   ```

## 3. GenEval 2

1. Prepare inputs from the official GenEval 2 benchmark JSONL:
   ```bash
   python eval/geneval2/score_geneval2.py inputs --data /path/to/geneval2_data.jsonl --out inputs/geneval2
   ```
2. Generate 1 image per prompt (`--num-images 1 --seed 20261013 --batch-size 4`).
3. Score with local `Qwen/Qwen3-VL-8B-Instruct`:
   ```bash
   python eval/geneval2/score_geneval2.py score \
     --gen outputs/geneval2/fola --data /path/to/geneval2_data.jsonl \
     --meta inputs/geneval2/geneval2_800.jsonl \
     --vendor /path/to/geneval2/evaluation.py \
     --model /path/to/Qwen3-VL-8B-Instruct \
     --gpus 0,1,2,3 --out outputs/geneval2/scores/fola
   ```

## 4. T2I-CompBench++

1. Prepare the 8 × 300 validation prompts from [T2I-CompBench++](https://github.com/Karine-Huang/T2I-CompBench):
   ```bash
   python eval/t2icb/prepare_inputs.py --dataset /path/to/T2I-CompBench/examples/dataset --out inputs/t2icb
   ```
2. Generate 1 image per prompt (`--metadata inputs/t2icb/t2icb2400.jsonl --batch-plan inputs/t2icb/t2icb_batches.json --num-images 1 --seed 20261013 --batch-size 8`).
3. Export to the official folder layout (`eval/t2icb/flatten_images.py`), run the official T2I-CompBench++ evaluators (using `eval/t2icb/complex_3in1.py --num_images 1` for the `complex` category), and summarize:
   ```bash
   python eval/t2icb/report_t2icb.py summary --official outputs/t2icb/official/fola --out outputs/t2icb/scores/fola
   ```
   The reported `overall` figure is the unweighted mean of the 8 category means.
