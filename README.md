# FoLA: Latent Forethought Guides Unified Image Generation

Fuxiang Zhai<sup>1</sup>, Sixiang Chen<sup>1</sup>, Tengjun Huang<sup>1</sup>, Yingjin Li<sup>1</sup>, Lei Zhu<sup>1,2</sup>

<sup>1</sup>The Hong Kong University of Science and Technology (Guangzhou) &nbsp; <sup>2</sup>The Hong Kong University of Science and Technology

[Project page](https://fuxiangzhai.github.io/FoLA/) · Paper (arXiv, coming soon) · Dataset: FoLA-14K (Hugging Face, coming soon)

FoLA distills the effect of explicit checklists into latent guidance for unified image generation. A fixed teacher predicts denoising velocities with and without a prompt-derived checklist; their difference supervises a latent policy and a generation LoRA on the student's own trajectories. At inference, the policy writes latent tokens once from the prompt, and the generator uses them in a single generation pass.

Code and checkpoints will be released in this repository.

## Citation

```bibtex
@article{zhai2026fola,
  title   = {FoLA: Latent Forethought Guides Unified Image Generation},
  author  = {Zhai, Fuxiang and Chen, Sixiang and Huang, Tengjun and Li, Yingjin and Zhu, Lei},
  journal = {arXiv preprint},
  year    = {2026}
}
```
