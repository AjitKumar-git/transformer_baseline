"""
1:1 Llama-Style Dense Transformer Baseline (Pure JAX)
=====================================================

Standard Llama-style causal dense Transformer in pure JAX:
  - Pre-RMSNorm
  - Rotary Position Embeddings (RoPE, theta=500,000 + ABF scaling)
  - Causal Multi-Head / Grouped-Query Attention (GQA)
  - SwiGLU FFN
  - Scanned 3D layer weights (`lax.scan`) with optional `jax.checkpoint` remat
  - KV-cached autoregressive generation
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple, Union

import jax
import jax.numpy as jnp
from jax import lax

from config import TransformerConfig, TRANSFORMER_PRESETS, resolve_long_context_rope_theta


def _resolve_dims(config: TransformerConfig) -> Tuple[int, int, int, int, int, int]:
    vocab_size = int(config.vocab_size)
    hidden_dim = int(config.hidden_dim)
    num_layers = max(1, int(config.num_layers))
    num_heads = max(1, int(config.num_heads))
    num_kv_heads = int(config.num_kv_heads) if int(config.num_kv_heads) > 0 else num_heads
    if num_heads % num_kv_heads != 0:
        raise ValueError(f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})")
    if hidden_dim % num_heads != 0:
        raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})")
    intermediate_dim = (
        int(config.intermediate_dim)
        if int(config.intermediate_dim) > 0
        else ((int(8 * hidden_dim / 3) + 127) // 128) * 128
    )
    return vocab_size, hidden_dim, num_layers, num_heads, num_kv_heads, intermediate_dim


def rms_norm(x: jnp.ndarray, weight: jnp.ndarray, eps: float = 1e-6) -> jnp.ndarray:
    x_f32 = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True) + eps)
    return (x_f32 * inv_rms).astype(x.dtype) * weight.astype(x.dtype)


def apply_rope(
    x: jnp.ndarray,
    pos_offset: Union[int, jnp.ndarray] = 0,
    rope_theta: float = 500000.0,
    max_seq_len: int = 2048,
) -> jnp.ndarray:
    seq_len = x.shape[2]
    head_dim = x.shape[3]
    eff_theta = resolve_long_context_rope_theta(max_seq_len, rope_theta)
    half_dim = head_dim // 2
    inv_freq = 1.0 / (eff_theta ** (jnp.arange(0, half_dim, dtype=jnp.float32) * 2.0 / head_dim))
    positions = jnp.arange(seq_len, dtype=jnp.float32) + jnp.asarray(pos_offset, dtype=jnp.float32)
    freqs = jnp.outer(positions, inv_freq)
    cos = jnp.cos(freqs)[None, None, :, :]
    sin = jnp.sin(freqs)[None, None, :, :]

    x_f32 = x.astype(jnp.float32)
    x1 = x_f32[..., :half_dim]
    x2 = x_f32[..., half_dim : 2 * half_dim]
    rotated = jnp.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)
    if 2 * half_dim < head_dim:
        rotated = jnp.concatenate([rotated, x_f32[..., 2 * half_dim :]], axis=-1)
    return rotated.astype(x.dtype)


def init_params_transformer(
    key: jax.random.PRNGKey,
    config: TransformerConfig,
) -> Dict[str, jnp.ndarray]:
    """Initializes scanned 3D parameters for the Llama-style dense Transformer."""
    vocab_size, D, L, H, H_kv, I = _resolve_dims(config)
    d_h = D // H
    keys = jax.random.split(key, 10)
    std_d = 1.0 / math.sqrt(D)
    std_out = 1.0 / math.sqrt(2.0 * L * D)
    std_down = 1.0 / math.sqrt(2.0 * L * I)

    params: Dict[str, jnp.ndarray] = {
        "transformer.tok_embeddings.weight": jax.random.normal(keys[0], (vocab_size, D), dtype=jnp.float32) * std_d,
        "layers.attn_norm.weight": jnp.ones((L, D), dtype=jnp.float32),
        "layers.attn.q_proj.weight": jax.random.normal(keys[1], (L, H * d_h, D), dtype=jnp.float32) * std_d,
        "layers.attn.k_proj.weight": jax.random.normal(keys[2], (L, H_kv * d_h, D), dtype=jnp.float32) * std_d,
        "layers.attn.v_proj.weight": jax.random.normal(keys[3], (L, H_kv * d_h, D), dtype=jnp.float32) * std_d,
        "layers.attn.out_proj.weight": jax.random.normal(keys[4], (L, D, H * d_h), dtype=jnp.float32) * std_out,
        "layers.ffn_norm.weight": jnp.ones((L, D), dtype=jnp.float32),
        "layers.ffn.fc_gate.weight": jax.random.normal(keys[5], (L, I, D), dtype=jnp.float32) * std_d,
        "layers.ffn.fc_val.weight": jax.random.normal(keys[6], (L, I, D), dtype=jnp.float32) * std_d,
        "layers.ffn.fc_down.weight": jax.random.normal(keys[7], (L, D, I), dtype=jnp.float32) * std_down,
        "transformer.norm.weight": jnp.ones((D,), dtype=jnp.float32),
    }
    if not bool(config.use_tied_embeddings):
        params["transformer.lm_head.weight"] = (
            jax.random.normal(keys[8], (vocab_size, D), dtype=jnp.float32) * std_d
        )
    return params


def _repeat_kv(x: jnp.ndarray, n_rep: int) -> jnp.ndarray:
    if n_rep == 1:
        return x
    B, H_kv, T, d_h = x.shape
    return jnp.repeat(x[:, :, None, :, :], n_rep, axis=2).reshape(B, H_kv * n_rep, T, d_h)


def _causal_attention(
    q: jnp.ndarray,
    k: jnp.ndarray,
    v: jnp.ndarray,
    is_causal: bool = True,
    attn_mask: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    B, H, T_q, d_h = q.shape
    T_k = k.shape[2]
    scale = 1.0 / math.sqrt(d_h)

    if attn_mask is None and hasattr(jax.nn, "dot_product_attention"):
        q_btnh = jnp.swapaxes(q, 1, 2)
        k_btnh = jnp.swapaxes(k, 1, 2)
        v_btnh = jnp.swapaxes(v, 1, 2)
        out_btnh = jax.nn.dot_product_attention(q_btnh, k_btnh, v_btnh, scale=scale, is_causal=is_causal)
        return jnp.swapaxes(out_btnh, 1, 2)

    scores = jnp.einsum("bhqd,bhkd->bhqk", q.astype(jnp.float32), k.astype(jnp.float32)) * scale
    if is_causal:
        q_idx = jnp.arange(T_q)[:, None]
        k_idx = jnp.arange(T_k)[None, :]
        scores = jnp.where((k_idx <= (q_idx + (T_k - T_q)))[None, None, :, :], scores, -1e9)
    if attn_mask is not None:
        scores = jnp.where(attn_mask, scores, -1e9)
    probs = jax.nn.softmax(scores, axis=-1).astype(q.dtype)
    return jnp.einsum("bhqk,bhkd->bhqd", probs, v)


def transformer_hidden(
    params: Dict[str, jnp.ndarray],
    input_ids: jnp.ndarray,
    config: TransformerConfig,
    pos_offset: Union[int, jnp.ndarray] = 0,
    use_remat: Union[bool, str] = False,
) -> jnp.ndarray:
    """Full causal forward pass returning final hidden states `[B, T, D]`."""
    _, D, _, H, H_kv, _ = _resolve_dims(config)
    d_h = D // H
    n_rep = H // H_kv
    eps = float(config.rms_norm_eps)
    rope_theta = float(config.rope_theta)
    max_seq_len = int(config.max_seq_len)

    emb_w = params["transformer.tok_embeddings.weight"]
    compute_dtype = emb_w.dtype if emb_w.dtype in (jnp.bfloat16, jnp.float16) else jnp.float32
    h = emb_w[jnp.maximum(input_ids, 0)].astype(compute_dtype)
    B, T, _ = h.shape

    remat_mode = use_remat if isinstance(use_remat, str) else ("full" if use_remat else "none")

    # Precompute RoPE cos/sin once outside lax.scan across all layers
    eff_theta = resolve_long_context_rope_theta(max_seq_len, rope_theta)
    half_dim = d_h // 2
    inv_freq = 1.0 / (eff_theta ** (jnp.arange(0, half_dim, dtype=jnp.float32) * 2.0 / d_h))
    positions = jnp.arange(T, dtype=jnp.float32) + jnp.asarray(pos_offset, dtype=jnp.float32)
    freqs = jnp.outer(positions, inv_freq)
    rope_cos = jnp.cos(freqs)[None, None, :, :]
    rope_sin = jnp.sin(freqs)[None, None, :, :]

    def _apply_precomputed_rope(x: jnp.ndarray) -> jnp.ndarray:
        x_f32 = x.astype(jnp.float32)
        x1 = x_f32[..., :half_dim]
        x2 = x_f32[..., half_dim : 2 * half_dim]
        rot = jnp.concatenate([x1 * rope_cos - x2 * rope_sin, x1 * rope_sin + x2 * rope_cos], axis=-1)
        if 2 * half_dim < d_h:
            rot = jnp.concatenate([rot, x_f32[..., 2 * half_dim :]], axis=-1)
        return rot.astype(x.dtype)

    def _layer_block(x: jnp.ndarray, lp: Dict[str, jnp.ndarray]) -> jnp.ndarray:
        h_norm = rms_norm(x, lp["attn_norm"], eps=eps)
        q = jnp.swapaxes(jnp.einsum("btd,hd->bth", h_norm, lp["q_proj"].astype(compute_dtype)).reshape(B, T, H, d_h), 1, 2)
        k = jnp.swapaxes(jnp.einsum("btd,hd->bth", h_norm, lp["k_proj"].astype(compute_dtype)).reshape(B, T, H_kv, d_h), 1, 2)
        v = jnp.swapaxes(jnp.einsum("btd,hd->bth", h_norm, lp["v_proj"].astype(compute_dtype)).reshape(B, T, H_kv, d_h), 1, 2)

        q = _apply_precomputed_rope(q)
        k = _apply_precomputed_rope(k)

        def _attn_fn(qb, kb, vb):
            return _causal_attention(qb, _repeat_kv(kb, n_rep), _repeat_kv(vb, n_rep), is_causal=True)

        attn_out = (jax.checkpoint(_attn_fn) if remat_mode == "attn" else _attn_fn)(q, k, v)
        attn_out = jnp.swapaxes(attn_out, 1, 2).reshape(B, T, H * d_h)
        x = x + jnp.einsum("bth,dh->btd", attn_out, lp["out_proj"].astype(compute_dtype))

        f_norm = rms_norm(x, lp["ffn_norm"], eps=eps)
        gate = jnp.einsum("btd,id->bti", f_norm, lp["fc_gate"].astype(compute_dtype))
        val = jnp.einsum("btd,id->bti", f_norm, lp["fc_val"].astype(compute_dtype))
        ffn_hidden = jax.nn.silu(gate.astype(jnp.float32)).astype(compute_dtype) * val
        return x + jnp.einsum("bti,di->btd", ffn_hidden, lp["fc_down"].astype(compute_dtype))

    if remat_mode == "full":
        _layer_block = jax.checkpoint(_layer_block)

    xs = {
        "attn_norm": params["layers.attn_norm.weight"],
        "q_proj": params["layers.attn.q_proj.weight"],
        "k_proj": params["layers.attn.k_proj.weight"],
        "v_proj": params["layers.attn.v_proj.weight"],
        "out_proj": params["layers.attn.out_proj.weight"],
        "ffn_norm": params["layers.ffn_norm.weight"],
        "fc_gate": params["layers.ffn.fc_gate.weight"],
        "fc_val": params["layers.ffn.fc_val.weight"],
        "fc_down": params["layers.ffn.fc_down.weight"],
    }
    h, _ = lax.scan(lambda c, x: (_layer_block(c, x), None), h, xs)
    return rms_norm(h, params["transformer.norm.weight"], eps=eps)


def transformer_forward(
    params: Dict[str, jnp.ndarray],
    input_ids: jnp.ndarray,
    config: TransformerConfig,
    pos_offset: Union[int, jnp.ndarray] = 0,
    use_remat: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Full causal forward pass returning `(logits, final_hidden)`."""
    h = transformer_hidden(params, input_ids, config, pos_offset=pos_offset, use_remat=use_remat)
    emb_w = params["transformer.tok_embeddings.weight"]
    compute_dtype = emb_w.dtype if emb_w.dtype in (jnp.bfloat16, jnp.float16) else jnp.float32
    head_w = params.get("transformer.lm_head.weight", emb_w).astype(compute_dtype)
    logits = jnp.einsum("btd,vd->btv", h, head_w).astype(jnp.float32)
    return logits, h


def _step_with_kv_cache(
    params: Dict[str, jnp.ndarray],
    token_ids: jnp.ndarray,
    kv_cache: Tuple[jnp.ndarray, jnp.ndarray],
    pos_idx: jnp.ndarray,
    config: TransformerConfig,
) -> Tuple[jnp.ndarray, Tuple[jnp.ndarray, jnp.ndarray]]:
    _, D, _, H, H_kv, _ = _resolve_dims(config)
    d_h = D // H
    n_rep = H // H_kv
    eps = float(config.rms_norm_eps)
    rope_theta = float(config.rope_theta)
    max_seq_len = int(config.max_seq_len)

    emb_w = params["transformer.tok_embeddings.weight"]
    compute_dtype = emb_w.dtype if emb_w.dtype in (jnp.bfloat16, jnp.float16) else jnp.float32
    h = emb_w[jnp.maximum(token_ids, 0)].astype(compute_dtype)
    B = h.shape[0]
    k_cache, v_cache = kv_cache
    valid_mask = (jnp.arange(k_cache.shape[3], dtype=jnp.int32) <= pos_idx)[None, None, None, :]

    def _layer_step(x: jnp.ndarray, xs: Dict[str, jnp.ndarray]) -> Tuple[jnp.ndarray, Tuple[jnp.ndarray, jnp.ndarray]]:
        h_norm = rms_norm(x, xs["attn_norm"], eps=eps)
        q = jnp.swapaxes(jnp.einsum("btd,hd->bth", h_norm, xs["q_proj"].astype(compute_dtype)).reshape(B, 1, H, d_h), 1, 2)
        k = jnp.swapaxes(jnp.einsum("btd,hd->bth", h_norm, xs["k_proj"].astype(compute_dtype)).reshape(B, 1, H_kv, d_h), 1, 2)
        v = jnp.swapaxes(jnp.einsum("btd,hd->bth", h_norm, xs["v_proj"].astype(compute_dtype)).reshape(B, 1, H_kv, d_h), 1, 2)

        q = apply_rope(q, pos_offset=pos_idx, rope_theta=rope_theta, max_seq_len=max_seq_len)
        k = apply_rope(k, pos_offset=pos_idx, rope_theta=rope_theta, max_seq_len=max_seq_len)

        k_layer = lax.dynamic_update_slice(xs["k_cache"], k.astype(xs["k_cache"].dtype), (0, 0, pos_idx, 0))
        v_layer = lax.dynamic_update_slice(xs["v_cache"], v.astype(xs["v_cache"].dtype), (0, 0, pos_idx, 0))

        attn_out = _causal_attention(
            q, _repeat_kv(k_layer.astype(compute_dtype), n_rep), _repeat_kv(v_layer.astype(compute_dtype), n_rep),
            is_causal=False, attn_mask=valid_mask,
        )
        attn_out = jnp.swapaxes(attn_out, 1, 2).reshape(B, 1, H * d_h)
        x = x + jnp.einsum("bth,dh->btd", attn_out, xs["out_proj"].astype(compute_dtype))

        f_norm = rms_norm(x, xs["ffn_norm"], eps=eps)
        gate = jnp.einsum("btd,id->bti", f_norm, xs["fc_gate"].astype(compute_dtype))
        val = jnp.einsum("btd,id->bti", f_norm, xs["fc_val"].astype(compute_dtype))
        ffn_hidden = jax.nn.silu(gate.astype(jnp.float32)).astype(compute_dtype) * val
        x = x + jnp.einsum("bti,di->btd", ffn_hidden, xs["fc_down"].astype(compute_dtype))
        return x, (k_layer, v_layer)

    xs = {
        "attn_norm": params["layers.attn_norm.weight"],
        "q_proj": params["layers.attn.q_proj.weight"],
        "k_proj": params["layers.attn.k_proj.weight"],
        "v_proj": params["layers.attn.v_proj.weight"],
        "out_proj": params["layers.attn.out_proj.weight"],
        "ffn_norm": params["layers.ffn_norm.weight"],
        "fc_gate": params["layers.ffn.fc_gate.weight"],
        "fc_val": params["layers.ffn.fc_val.weight"],
        "fc_down": params["layers.ffn.fc_down.weight"],
        "k_cache": k_cache,
        "v_cache": v_cache,
    }
    h, (new_k_cache, new_v_cache) = lax.scan(_layer_step, h, xs)
    h = rms_norm(h, params["transformer.norm.weight"], eps=eps)
    head_w = params.get("transformer.lm_head.weight", emb_w).astype(compute_dtype)
    logits = jnp.einsum("btd,vd->btv", h, head_w).astype(jnp.float32)
    return logits[:, 0, :], (new_k_cache, new_v_cache)


def compute_loss(
    params: Dict[str, jnp.ndarray],
    prompts: jnp.ndarray,
    targets: jnp.ndarray,
    config: TransformerConfig,
    feedback_tokens: Optional[jnp.ndarray] = None,
    feedback_is_shifted: bool = True,
    pad_id: int = 0,
    remat: Union[bool, str] = False,
    target_weights: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Computes causal next-token cross-entropy loss matching V5 pretrain & SFT batch formats."""
    B, prompt_len = prompts.shape
    target_len = targets.shape[1]

    if feedback_tokens is None:
        bos_pad = jnp.full((B, 1), -100, dtype=targets.dtype)
        prev_tokens = jnp.concatenate([bos_pad, targets[:, : target_len - 1]], axis=1) if target_len > 1 else bos_pad
    else:
        fb_slice = feedback_tokens[:, :target_len]
        if feedback_is_shifted:
            prev_tokens = fb_slice
        else:
            bos_pad = jnp.full((B, 1), -100, dtype=fb_slice.dtype)
            prev_tokens = jnp.concatenate([bos_pad, fb_slice[:, : target_len - 1]], axis=1) if target_len > 1 else bos_pad

    if prompt_len == 1:
        input_ids = jnp.where(prev_tokens >= 0, prev_tokens, jnp.maximum(prompts[:, -1:], 0))
        hidden = transformer_hidden(params, input_ids, config, pos_offset=0, use_remat=remat)
    else:
        resp_in = (
            jnp.where(prev_tokens[:, 1:] >= 0, prev_tokens[:, 1:], pad_id)
            if target_len > 1
            else jnp.zeros((B, 0), dtype=prompts.dtype)
        )
        full_in = jnp.concatenate([jnp.maximum(prompts, 0), resp_in], axis=1)
        full_hidden = transformer_hidden(params, full_in, config, pos_offset=0, use_remat=remat)
        hidden = full_hidden[:, prompt_len - 1 : prompt_len - 1 + target_len, :]

    emb_w = params["transformer.tok_embeddings.weight"]
    compute_dtype = emb_w.dtype if emb_w.dtype in (jnp.bfloat16, jnp.float16) else jnp.float32
    head_w = params.get("transformer.lm_head.weight", emb_w).astype(compute_dtype)
    valid_mask = (targets >= 0) & (targets != -100)
    weights = (
        jnp.where(valid_mask, target_weights[:, :target_len].astype(jnp.float32), 0.0)
        if target_weights is not None
        else valid_mask.astype(jnp.float32)
    )
    z_w = float(config.z_loss_weight)

    # Chunked vocab cross-entropy along sequence axis so [B, T, V] logits never materialize in HBM
    chunk_sz = 256 if target_len >= 256 and target_len % 256 == 0 else target_len
    n_chunks = target_len // chunk_sz
    h_chunks = hidden.reshape(B, n_chunks, chunk_sz, hidden.shape[-1]).swapaxes(0, 1)  # [N, B, C, D]
    t_chunks = jnp.maximum(targets, 0).reshape(B, n_chunks, chunk_sz).swapaxes(0, 1)
    w_chunks = weights.reshape(B, n_chunks, chunk_sz).swapaxes(0, 1)

    @jax.checkpoint
    def _vocab_ce_chunk(carry_sum, xs):
        h_c, t_c, w_c = xs
        logits_c = jnp.einsum("bcd,vd->bcv", h_c, head_w).astype(jnp.float32)
        log_z_c = jax.nn.logsumexp(logits_c, axis=-1)
        tgt_logits_c = jnp.take_along_axis(logits_c, t_c[:, :, None], axis=-1)[..., 0]
        ce_c = (log_z_c - tgt_logits_c) * w_c
        if z_w > 0.0:
            ce_c = ce_c + z_w * jnp.square(log_z_c) * w_c
        return carry_sum + jnp.sum(ce_c), None

    total_ce, _ = lax.scan(_vocab_ce_chunk, jnp.array(0.0, dtype=jnp.float32), (h_chunks, t_chunks, w_chunks))
    denom = jnp.maximum(jnp.sum(weights), 1.0)
    return total_ce / denom


def generate(
    params: Dict[str, jnp.ndarray],
    prompts: jnp.ndarray,
    max_new_tokens: int,
    config: TransformerConfig,
    temperature: float = 0.0,
    key: Optional[jax.Array] = None,
) -> jnp.ndarray:
    """KV-cached autoregressive generation returning `[B, max_new_tokens]`."""
    B, prompt_len = prompts.shape
    _, D, L, H, H_kv, _ = _resolve_dims(config)
    d_h = D // H
    emb_dtype = params["transformer.tok_embeddings.weight"].dtype
    cache_dtype = emb_dtype if emb_dtype in (jnp.bfloat16, jnp.float16) else jnp.float32
    k_cache = jnp.zeros((L, B, H_kv, prompt_len + max_new_tokens, d_h), dtype=cache_dtype)
    v_cache = jnp.zeros((L, B, H_kv, prompt_len + max_new_tokens, d_h), dtype=cache_dtype)

    def _prefill(carry, pos_i):
        c_kv, _ = carry
        logits_i, next_kv = _step_with_kv_cache(params, prompts[:, pos_i][:, None], c_kv, pos_i, config)
        return (next_kv, logits_i), None

    init_logits = jnp.zeros((B, int(config.vocab_size)), dtype=jnp.float32)
    (kv_cache, last_logits), _ = lax.scan(_prefill, ((k_cache, v_cache), init_logits), jnp.arange(prompt_len, dtype=jnp.int32))

    rng = key if key is not None else jax.random.PRNGKey(0)

    def _decode(carry, step_i):
        c_kv, prev_logits, c_rng = carry
        c_rng, step_key = jax.random.split(c_rng)
        tok = (
            jnp.argmax(prev_logits, axis=-1).astype(jnp.int32)
            if temperature <= 0.0
            else jax.random.categorical(step_key, prev_logits / temperature, axis=-1).astype(jnp.int32)
        )
        next_logits, next_kv = _step_with_kv_cache(params, tok[:, None], c_kv, jnp.asarray(prompt_len + step_i, dtype=jnp.int32), config)
        return (next_kv, next_logits, c_rng), tok

    _, gen_seq = lax.scan(_decode, (kv_cache, last_logits, rng), jnp.arange(max_new_tokens, dtype=jnp.int32))
    return jnp.swapaxes(gen_seq, 0, 1)
