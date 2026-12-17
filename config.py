"""
1:1 Llama-Style Dense Transformer Baseline Configuration & Presets
==================================================================

Exact parameter-matched presets for controlled iso-parameter / iso-FLOP
comparisons against CerebroSpheroid V5 (v5_micro, ~100M, v5_small, v5_compact, v5_base).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple


def resolve_long_context_rope_theta(
    max_seq_len: int,
    base_theta: float = 500000.0,
) -> float:
    """Returns RoPE base frequency with ABF scaling above 32,768 tokens."""
    seq = max(1, int(max_seq_len))
    base = float(base_theta)
    if seq <= 32768:
        return base
    scale = float(seq) / 32768.0
    return round(base * (scale ** 1.1), 1)


@dataclass
class TransformerConfig:
    """Hyperparameters for the 1:1 Llama-style dense Transformer baseline."""

    vocab_size: int = 32000
    hidden_dim: int = 1024
    num_layers: int = 24
    num_heads: int = 8
    num_kv_heads: int = 0          # 0 = MHA (equal to num_heads); >0 = GQA
    intermediate_dim: int = 2816   # SwiGLU FFN hidden dim
    max_seq_len: int = 2048
    rope_theta: float = 500000.0
    rms_norm_eps: float = 1e-6
    use_tied_embeddings: bool = True
    z_loss_weight: float = 1e-4


TRANSFORMER_PRESETS: Dict[str, Dict[str, Any]] = {
    # Matches v5_test (~3.34M) for fast unit tests
    "llama_test": {
        "vocab_size": 2048,
        "hidden_dim": 192,
        "num_layers": 6,
        "num_heads": 4,
        "num_kv_heads": 4,
        "intermediate_dim": 512,
        "max_seq_len": 512,
        "use_tied_embeddings": True,
    },
    # Matches v5_micro (~41.3M vs ~40.7M)
    "llama_micro": {
        "hidden_dim": 512,
        "num_layers": 8,
        "num_heads": 8,
        "num_kv_heads": 8,
        "intermediate_dim": 1344,
        "use_tied_embeddings": True,
    },
    # ~100M scaling-law anchor (~102.5M total / ~77.9M non-emb)
    "llama_100m": {
        "hidden_dim": 768,
        "num_layers": 12,
        "num_heads": 12,
        "num_kv_heads": 12,
        "intermediate_dim": 1792,
        "use_tied_embeddings": True,
    },
    # 1:1 match to v5_small (~341.1M total / ~308.3M non-emb, head_dim=128, MXU-aligned)
    "llama_small": {
        "hidden_dim": 1024,
        "num_layers": 24,
        "num_heads": 8,
        "num_kv_heads": 8,
        "intermediate_dim": 2816,
        "use_tied_embeddings": True,
    },
    # 1:1 match to v5_compact (~1.18B total / ~1.11B non-emb, head_dim=128, MXU-aligned)
    "llama_compact": {
        "hidden_dim": 2048,
        "num_layers": 22,
        "num_heads": 16,
        "num_kv_heads": 16,
        "intermediate_dim": 5504,
        "use_tied_embeddings": True,
    },
    # 1:1 match to v5_base (~3.81B total)
    "llama_base": {
        "hidden_dim": 3072,
        "num_layers": 36,
        "num_heads": 24,
        "num_kv_heads": 8,
        "intermediate_dim": 8448,
        "use_tied_embeddings": True,
    },
}

SPHEROID_TO_TRANSFORMER_PRESET: Dict[str, str] = {
    "v5_test": "llama_test",
    "v5_micro": "llama_micro",
    "v5_small": "llama_small",
    "tpu_v5e_1": "llama_small",
    "tpu_v6e_1": "llama_small",
    "tpu_v6e": "llama_small",
    "v5_compact": "llama_compact",
    "v5_base": "llama_base",
}


def resolve_transformer_preset(preset_name: str) -> Dict[str, Any]:
    """Resolves either a Transformer preset ('llama_small') or Spheroid preset ('v5_small')."""
    key = str(preset_name).strip().lower()
    if key in TRANSFORMER_PRESETS:
        return dict(TRANSFORMER_PRESETS[key])
    mapped = SPHEROID_TO_TRANSFORMER_PRESET.get(key)
    if mapped and mapped in TRANSFORMER_PRESETS:
        return dict(TRANSFORMER_PRESETS[mapped])
    raise KeyError(f"Unknown preset '{preset_name}'. Available: {sorted(TRANSFORMER_PRESETS.keys())}")


def infer_transformer_config_from_state_dict(
    state_dict: Dict[str, Any],
    base_config: Optional[TransformerConfig] = None,
) -> TransformerConfig:
    """Infers TransformerConfig dimensions from a flat JAX/safetensors state dict."""
    cfg = dataclasses.replace(base_config) if base_config is not None else TransformerConfig()
    if not isinstance(state_dict, dict):
        return cfg
    if "model_state" in state_dict and isinstance(state_dict["model_state"], dict):
        state_dict = state_dict["model_state"]

    def _shape(k: str) -> Optional[Tuple[int, ...]]:
        v = state_dict.get(k)
        return tuple(int(s) for s in v.shape) if (v is not None and hasattr(v, "shape")) else None

    emb_s = _shape("transformer.tok_embeddings.weight")
    if emb_s and len(emb_s) == 2:
        cfg.vocab_size, cfg.hidden_dim = emb_s
    q_s = _shape("layers.attn.q_proj.weight")
    if q_s and len(q_s) == 3:
        cfg.num_layers = q_s[0]
    k_s = _shape("layers.attn.k_proj.weight")
    if k_s and len(k_s) == 3 and q_s and len(q_s) == 3 and cfg.num_heads > 0:
        head_d = max(1, cfg.hidden_dim // cfg.num_heads)
        cfg.num_kv_heads = max(1, k_s[1] // head_d)
    gate_s = _shape("layers.ffn.fc_gate.weight")
    if gate_s and len(gate_s) == 3:
        cfg.intermediate_dim = gate_s[1]
    cfg.use_tied_embeddings = "transformer.lm_head.weight" not in state_dict
    return cfg
