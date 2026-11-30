<div align="center">

<h2 align="center">FoLA: Latent Forethought Guides Unified Image Generation</h2>

<p align="center"><a href="https://fuxiangzhai.github.io/">Fuxiang Zhai</a><sup>1</sup>, &nbsp;<a href="https://ephemeral182.github.io/">Sixiang Chen</a><sup>1</sup>, &nbsp;Tengjun Huang<sup>1</sup>, &nbsp;<a href="https://yingjinli.github.io/">Yingjin Li</a><sup>1</sup>, &nbsp;<a href="https://sites.google.com/site/indexlzhu/home?authuser=0">Lei Zhu</a><sup>1,2,*</sup></p>

<p align="center"><sup>1</sup>The Hong Kong University of Science and Technology (Guangzhou)<br><sup>2</sup>The Hong Kong University of Science and Technology</p>

<p align="center"><sup>*</sup>Corresponding author</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.36426"><img src="https://img.shields.io/badge/arXiv-2611.36426-b31b1b.svg" alt="arXiv"></a>
  <a href="https://fuxiangzhai.github.io/FoLA/"><img src="https://img.shields.io/badge/Project-Page-2A6F97.svg" alt="Project Page"></a>
  <a href="https://huggingface.co/FuxiangZhai/FoLA"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-FoLA-FFD21E.svg" alt="Model"></a>
  <a href="https://huggingface.co/datasets/FuxiangZhai/FoLA-14K"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-FoLA--14K-FF9D00.svg" alt="Dataset"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green.svg" alt="License: Apache-2.0"></a>
</p>

<p align="center"><a href="#results">Results</a> · <a href="#installation">Installation</a> · <a href="#inference--evaluation">Inference &amp; Evaluation</a> · <a href="#training">Training</a> · <a href="#citation">Citation</a></p>

</div>

<br>

<p align="center">
  <img src="docs/static/images/teaser.jpg" width="94%" alt="FoLA overview">
</p>

**FoLA (Forethought with Latent Actions)** distills the effect of prompt-derived checklists into compact latent guidance for unified image generation. At inference, a lightweight latent policy writes latent tokens once from the prompt, enabling single-pass generation without decoding explicit text.

---

## Results

BAGEL, FoLA-SFT, and FoLA are evaluated under a matched protocol (49 Euler steps, timestep shift 3.0, text guidance 4.0, 1024×1024). **Bold**: best; <u>underline</u>: second best.

<table>
  <thead>
    <tr>
      <th align="left">Model</th>
      <th align="center">GenEval</th>
      <th align="center">DPG-Bench</th>
      <th align="center">GenEval 2</th>
      <th align="center">T2I-CompBench++</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="5" align="center" style="text-align:center;"><div align="center"><b><i>Closed-source</i></b></div></td>
    </tr>
    <tr>
      <td>GPT Image 2</td>
      <td align="center"><b>89.0</b></td>
      <td align="center">85.98</td>
      <td align="center">—</td>
      <td align="center">—</td>
    </tr>
    <tr>
      <td>Nano Banana 2</td>
      <td align="center">83.0</td>
      <td align="center"><u>86.90</u></td>
      <td align="center">—</td>
      <td align="center">—</td>
    </tr>
    <tr>
      <td colspan="5" align="center" style="text-align:center;"><div align="center"><b><i>Unified models</i></b></div></td>
    </tr>
    <tr>
      <td>Janus-Pro-7B</td>
      <td align="center">80.0</td>
      <td align="center">84.19</td>
      <td align="center">—</td>
      <td align="center">—</td>
    </tr>
    <tr>
      <td>OmniGen2</td>
      <td align="center">80.0</td>
      <td align="center">83.57</td>
      <td align="center">—</td>
      <td align="center">—</td>
    </tr>
    <tr>
      <td colspan="5" align="center" style="text-align:center;"><div align="center"><b><i>Reasoning-enhanced</i></b></div></td>
    </tr>
    <tr>
      <td>IRG</td>
      <td align="center">85.0</td>
      <td align="center">—</td>
      <td align="center">—</td>
      <td align="center">—</td>
    </tr>
    <tr>
      <td>Uni-CoT</td>
      <td align="center">83.0</td>
      <td align="center">—</td>
      <td align="center">—</td>
      <td align="center">—</td>
    </tr>
    <tr>
      <td colspan="5" align="center" style="text-align:center;"><div align="center"><b><i>Ours</i></b></div></td>
    </tr>
    <tr>
      <td>BAGEL (reproduced)</td>
      <td align="center">77.40</td>
      <td align="center">85.54</td>
      <td align="center">22.07</td>
      <td align="center">51.02</td>
    </tr>
    <tr>
      <td>FoLA-SFT</td>
      <td align="center">79.79</td>
      <td align="center">86.87</td>
      <td align="center"><u>25.25</u></td>
      <td align="center"><u>52.99</u></td>
    </tr>
    <tr>
      <td><b>FoLA</b></td>
      <td align="center"><u>86.36</u></td>
      <td align="center"><b>88.05</b></td>
      <td align="center"><b>31.21</b></td>
      <td align="center"><b>55.04</b></td>
    </tr>
  </tbody>
</table>

---

## Installation

Tested with Python 3.10, PyTorch 2.5.1 (CUDA 12.4), `transformers==4.49.0`, and `flash-attn==2.7.4.post1`.

```bash
conda create -n fola python=3.10 -y
conda activate fola
pip install -r requirements.txt
pip install flash-attn==2.7.4.post1 --no-build-isolation
```

### Checkpoints

Released on Hugging Face at [`FuxiangZhai/FoLA`](https://huggingface.co/FuxiangZhai/FoLA):

| File | &nbsp;&nbsp;Size&nbsp;&nbsp; | Description |
|---|:---:|---|
| `model.safetensors` | 28.7&nbsp;GB | Full FoLA model (BAGEL-7B-MoT + LoRA + latent policy + end embedding) |
| `fola_adapter.safetensors` | 388&nbsp;MB | FoLA-only adapter to load on top of `ByteDance-Seed/BAGEL-7B-MoT` |
| `fola_sft_adapter.safetensors` | 283&nbsp;MB | Optional Stage-1 FoLA-SFT EMA generation LoRA |

```python
from huggingface_hub import snapshot_download

# Option A: Full self-contained FoLA model (~29 GB)
model_dir = snapshot_download("FuxiangZhai/FoLA")

# Option B: FoLA adapter only (on top of ByteDance-Seed/BAGEL-7B-MoT)
adapter_dir = snapshot_download(
    "FuxiangZhai/FoLA",
    allow_patterns=["fola_adapter.safetensors", "config.json"],
)
```

---

## Inference & Evaluation

### Single Prompt

```bash
# Using the full FoLA download
python inference/generate.py \
  --model-path /path/to/FoLA \
  --prompt "a photo of three red apples next to a blue ceramic mug on a wooden table" \
  --out demo.png

# Or using official BAGEL-7B-MoT + FoLA adapter
python inference/generate.py \
  --model-path /path/to/BAGEL-7B-MoT \
  --adapter /path/to/fola_adapter.safetensors \
  --prompt "a photo of three red apples next to a blue ceramic mug on a wooden table" \
  --out demo.png
```

Pass `--no-forethought` (with `--adapter fola_sft_adapter.safetensors`) to run prompt-only FoLA-SFT, or `--base-only` for plain BAGEL-7B-MoT.

### Benchmark Generation & Evaluation

```bash
CUDA_VISIBLE_DEVICES=0 python inference/generate.py \
  --model-path /path/to/FoLA \
  --metadata /path/to/geneval_metadata.jsonl \
  --num-images 2 --seed 2026110501 --batch-size 2 \
  --workers 1 --worker-index 0 \
  --output outputs/geneval/fola
```

Scoring scripts and setup instructions for all four benchmarks (**GenEval**, **DPG-Bench**, **GenEval 2**, and **T2I-CompBench++**) are provided in [eval/README.md](eval/README.md).

---

## Training

<p align="center">
  <img src="docs/static/images/pipeline.jpg" width="82%" alt="FoLA training and inference pipeline">
</p>

FoLA is trained in two stages from `ByteDance-Seed/BAGEL-7B-MoT` on [`FuxiangZhai/FoLA-14K`](https://huggingface.co/datasets/FuxiangZhai/FoLA-14K) (reference hardware: 14×A100-40GB, ~30–32 GB/GPU; Stage 1 ~3.6 h, Stage 2 ~7.5 h).

### 1. Prepare Data

```bash
python scripts/prepare_fola14k.py --dataset FuxiangZhai/FoLA-14K --out data/fola14k
```

### 2. Stage 1 — FoLA-SFT

```bash
BAGEL_PATH=/path/to/BAGEL-7B-MoT \
DATA_PATH=data/fola14k/fola14k_sft.jsonl \
OUTPUT_DIR=outputs/fola_sft \
NPROC_PER_NODE=8 \
bash scripts/train_fola_sft.sh
```

### 3. Stage 2 — FoLA (On-Policy Self-Distillation)

```bash
BAGEL_PATH=/path/to/BAGEL-7B-MoT \
SFT_ADAPTER=outputs/fola_sft/checkpoints/0003054/ema \
DATA_PATH=data/fola14k/fola14k_checklists.jsonl \
OUTPUT_DIR=outputs/fola_opsd \
NPROC_PER_NODE=8 \
bash scripts/train_fola.sh
```

---

## Acknowledgements

This codebase builds on [BAGEL](https://github.com/ByteDance-Seed/Bagel) (Apache-2.0). Evaluation scripts interface with [GenEval](https://github.com/djghosh13/geneval), [ELLA / DPG-Bench](https://github.com/TencentQQGYLab/ELLA), [GenEval 2](https://arxiv.org/abs/2512.16853), and [T2I-CompBench++](https://github.com/Karine-Huang/T2I-CompBench).

## License

Apache License 2.0 (see [LICENSE](LICENSE)). Derived from [BAGEL](https://github.com/ByteDance-Seed/Bagel) (Apache-2.0) and the [FLUX](https://github.com/black-forest-labs/flux) autoencoder (Apache-2.0).

## Citation

```bibtex
@article{zhai2026fola,
  title   = {FoLA: Latent Forethought Guides Unified Image Generation},
  author  = {Zhai, Fuxiang and Chen, Sixiang and Huang, Tengjun and Li, Yingjin and Zhu, Lei},
  journal = {arXiv preprint arXiv:2611.36426},
  year    = {2026}
}
```
