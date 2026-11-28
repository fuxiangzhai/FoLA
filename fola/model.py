"""Model construction and checkpoint loading for FoLA and BAGEL-7B-MoT.

Supports:
  1. Full FoLA release directory (e.g. downloaded from Hugging Face ``FuxiangZhai/FoLA``),
     containing ``model.safetensors``, ``ae.safetensors``, ``config.json``, and tokenizer files.
  2. Base ``ByteDance-Seed/BAGEL-7B-MoT`` directory + a FoLA / FoLA-SFT adapter checkpoint
     (``fola_adapter.safetensors`` or training ``checkpoint.json`` / ``adapter.safetensors``).
  3. Base ``ByteDance-Seed/BAGEL-7B-MoT`` alone (for baseline inference or fresh Stage-1 SFT init).
"""
from contextlib import contextmanager
import gc
import json
from pathlib import Path
from typing import Optional, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from fola.checkpoint import END_EMBED_KEY, is_delta_parameter, load_adapter_weights
from fola.data_utils import add_special_tokens
from fola.lora import apply_gen_lora
from fola.modeling.autoencoder import load_ae
from fola.modeling.bagel import Bagel, BagelConfig, Qwen2Config, Qwen2ForCausalLM
from fola.modeling.qwen2 import Qwen2Tokenizer

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "fola_bagel7b.json"
BAGEL_IGNORED_PREFIXES = ("vit_model.", "connector.", "vit_pos_embed.")


@contextmanager
def fast_model_init():
    """Skip slow random initialization of large backbone weights overwritten from checkpoints."""
    from transformers.modeling_utils import no_init_weights

    dtype = torch.get_default_dtype()
    linear_reset = torch.nn.Linear.reset_parameters
    embedding_reset = torch.nn.Embedding.reset_parameters
    try:
        torch.set_default_dtype(torch.bfloat16)
        torch.nn.Linear.reset_parameters = lambda self: None
        torch.nn.Embedding.reset_parameters = lambda self: None
        with no_init_weights():
            yield
    finally:
        torch.nn.Linear.reset_parameters = linear_reset
        torch.nn.Embedding.reset_parameters = embedding_reset
        torch.set_default_dtype(dtype)


def load_fola_config(config_path: Optional[Path] = None, model_dir: Optional[Path] = None) -> dict:
    if config_path is not None:
        return json.loads(Path(config_path).read_text())
    if model_dir is not None and (Path(model_dir) / "config.json").is_file():
        try:
            cfg = json.loads((Path(model_dir) / "config.json").read_text())
            if cfg.get("model_type") == "fola":
                return cfg
        except json.JSONDecodeError:
            pass
    return json.loads(DEFAULT_CONFIG_PATH.read_text())


def _build_llm_config(fola_cfg: dict, vocab_size: Optional[int] = None) -> Qwen2Config:
    llm_dict = dict(fola_cfg["llm_config"])
    llm = Qwen2Config(**llm_dict)
    llm.qk_norm = bool(llm_dict.get("qk_norm", True))
    llm.tie_word_embeddings = bool(llm_dict.get("tie_word_embeddings", False))
    llm.layer_module = llm_dict.get("layer_module", "Qwen2MoTDecoderLayer")
    llm.freeze_und = False
    if vocab_size is not None:
        llm.vocab_size = vocab_size
    return llm


def _peek_vocab_size(safetensors_path: Path) -> int:
    with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
        return int(f.get_slice("language_model.model.embed_tokens.weight").get_shape()[0])


def build_bagel_model(
    fola_cfg: dict,
    vae_config,
    enable_lora: bool = True,
    enable_forethought: bool = True,
    lora_dropout: float = 0.0,
    vocab_size: Optional[int] = None,
    init_seed: Optional[int] = None,
) -> Bagel:
    """Instantiate the BAGEL-7B-MoT generator with optional FoLA GEN LoRA and latent policy."""
    llm = _build_llm_config(fola_cfg, vocab_size=vocab_size)
    vae_meta = fola_cfg.get("vae", {})
    policy_meta = fola_cfg.get("latent_policy", {})

    cfg = BagelConfig(
        visual_gen=True,
        visual_und=False,
        llm_config=llm,
        vit_config=None,
        vae_config=vae_config,
        latent_patch_size=vae_meta.get("latent_patch_size", 2),
        max_latent_size=vae_meta.get("max_latent_size", 64),
        enable_latent_reasoning=enable_forethought,
        latent_reasoning_intermediate_size=policy_meta.get("hidden_dim", 2048),
        latent_reasoning_deterministic=False,
        latent_reasoning_embeds_std=policy_meta.get("latent_scale", 0.02),
    )

    with fast_model_init():
        model = Bagel(Qwen2ForCausalLM(llm), None, cfg)

    if enable_lora:
        lora_meta = fola_cfg.get("generation_lora", {})
        if init_seed is not None:
            torch.manual_seed(init_seed)
        apply_gen_lora(
            model,
            rank=int(lora_meta.get("rank", 32)),
            alpha=float(lora_meta.get("alpha", 32.0)),
            dropout=float(lora_dropout),
        )

    if enable_forethought and init_seed is not None:
        torch.manual_seed(init_seed + 1)
        with torch.no_grad():
            for sub in model.latent_policy.modules():
                if hasattr(sub, "reset_parameters"):
                    sub.reset_parameters()
            model.latent_reasoning_end_embed.copy_(
                torch.randn_like(model.latent_reasoning_end_embed.float()) * 0.02
            )

    return model


def _cast_for_execution(model: Bagel, device: torch.device) -> Bagel:
    """Keep GEN LoRA and latent_policy in FP32 masters; move everything else (incl. buffers) to BF16."""
    masters = {
        n: p.detach().float().cpu().clone()
        for n, p in model.named_parameters()
        if is_delta_parameter(n)
    }
    model.to(device=device, dtype=torch.bfloat16)
    for name, param in model.named_parameters():
        if name in masters:
            param.data = masters[name].to(device=param.device, dtype=torch.float32)
    return model.eval().requires_grad_(False)


def _find_base_weights(model_dir: Path) -> Tuple[Path, bool]:
    """Return ``(weights_path, is_full_fola_checkpoint)``."""
    model_dir = Path(model_dir)
    if model_dir.is_file():
        return model_dir, True
    if (model_dir / "model.safetensors").is_file():
        return model_dir / "model.safetensors", True
    if (model_dir / "ema.safetensors").is_file():
        return model_dir / "ema.safetensors", False
    raise FileNotFoundError(
        f"Expected model.safetensors (FoLA) or ema.safetensors (BAGEL-7B-MoT) inside {model_dir}"
    )


def load_fola_bundle(
    model_path: Path,
    adapter_path: Optional[Path] = None,
    config_path: Optional[Path] = None,
    enable_lora: bool = True,
    enable_forethought: bool = True,
    lora_dropout: float = 0.0,
    init_seed: Optional[int] = None,
    device: str | torch.device = "cuda",
):
    """Load ``(model, vae, tokenizer, special_tokens, config)`` ready for inference or training.

    ``model_path`` may be either:
      - a FoLA release directory containing ``model.safetensors``, ``ae.safetensors``,
        ``config.json``, and tokenizer files; or
      - a ``ByteDance-Seed/BAGEL-7B-MoT`` directory containing ``ema.safetensors``,
        ``ae.safetensors``, and tokenizer files (optionally paired with ``adapter_path``).
    """
    model_path = Path(model_path)
    device = torch.device(device)
    fola_cfg = load_fola_config(config_path=config_path, model_dir=model_path)

    vae_path = model_path / fola_cfg.get("vae", {}).get("file", "ae.safetensors")
    vae, vae_config = load_ae(str(vae_path))
    vae = vae.eval().requires_grad_(False).to(device)

    weights_path, is_full_fola = _find_base_weights(model_path)
    vocab_size = _peek_vocab_size(weights_path)

    model = build_bagel_model(
        fola_cfg=fola_cfg,
        vae_config=vae_config,
        enable_lora=enable_lora,
        enable_forethought=enable_forethought,
        lora_dropout=lora_dropout,
        vocab_size=vocab_size,
        init_seed=init_seed,
    )

    state = load_file(str(weights_path), device="cpu")
    # Drop understanding ViT / connector weights not used by image generation.
    filtered = {k: v for k, v in state.items() if not k.startswith(BAGEL_IGNORED_PREFIXES)}
    del state

    if is_full_fola and adapter_path is None and enable_lora and enable_forethought:
        model.load_state_dict(filtered, strict=True)
    else:
        msg = model.load_state_dict(filtered, strict=False)
        if msg.unexpected_keys:
            raise RuntimeError(f"Unexpected keys in {weights_path}: {msg.unexpected_keys[:5]}")
        allowed_missing = (
            (lambda k: is_delta_parameter(k) or k == END_EMBED_KEY)
            if (enable_lora or enable_forethought)
            else (lambda k: False)
        )
        bad_missing = [k for k in msg.missing_keys if not allowed_missing(k)]
        if bad_missing:
            raise RuntimeError(f"Missing backbone keys in {weights_path}: {bad_missing[:5]}")
    del filtered
    gc.collect()

    adapter_info = None
    if adapter_path is not None:
        adapter_info = load_adapter_weights(
            model,
            Path(adapter_path),
            require_policy=False,
            require_end_embed=False,
        )

    model = _cast_for_execution(model, device=device)

    tokenizer = Qwen2Tokenizer.from_pretrained(str(model_path))
    tokenizer, special_tokens, _ = add_special_tokens(tokenizer)

    return model, vae, tokenizer, special_tokens, fola_cfg, adapter_info
