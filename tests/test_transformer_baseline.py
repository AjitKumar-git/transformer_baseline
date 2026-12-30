"""Unit tests for the standalone 1:1 Llama-style dense Transformer baseline."""

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from config import (
    TransformerConfig,
    TRANSFORMER_PRESETS,
    infer_transformer_config_from_state_dict,
    resolve_transformer_preset,
)
from model import compute_loss, generate, init_params_transformer, transformer_forward


def _count_params_eval_shape(cfg: TransformerConfig) -> int:
    params_shape = jax.eval_shape(lambda k: init_params_transformer(k, cfg), jax.random.PRNGKey(0))
    return int(sum(int(np.prod(v.shape)) for v in params_shape.values()))


def test_transformer_presets_1to1_param_parity():
    """Verifies 1:1 parameter counts across scaling tiers (~100M, ~341M v5_small, ~1.18B v5_compact)."""
    assert resolve_transformer_preset("v5_small") == TRANSFORMER_PRESETS["llama_small"]
    assert resolve_transformer_preset("v5_compact") == TRANSFORMER_PRESETS["llama_compact"]

    n_test = _count_params_eval_shape(TransformerConfig(**TRANSFORMER_PRESETS["llama_test"]))
    n_micro = _count_params_eval_shape(TransformerConfig(**TRANSFORMER_PRESETS["llama_micro"]))
    n_100m = _count_params_eval_shape(TransformerConfig(**TRANSFORMER_PRESETS["llama_100m"]))
    n_small = _count_params_eval_shape(TransformerConfig(**TRANSFORMER_PRESETS["llama_small"]))
    n_compact = _count_params_eval_shape(TransformerConfig(**TRANSFORMER_PRESETS["llama_compact"]))

    assert 3_000_000 <= n_test <= 4_500_000
    assert 39_000_000 <= n_micro <= 43_000_000
    assert 95_000_000 <= n_100m <= 115_000_000
    assert 335_000_000 <= n_small <= 350_000_000
    assert 1_140_000_000 <= n_compact <= 1_210_000_000


def test_pretrain_forward_backward_and_remat():
    """Verifies pretrain loss and finite non-zero gradients with remat=True."""
    cfg = TransformerConfig(**TRANSFORMER_PRESETS["llama_test"])
    params = init_params_transformer(jax.random.PRNGKey(0), cfg)

    B, T = 2, 16
    prompts = jnp.full((B, 1), 1, dtype=jnp.int32)
    targets = jax.random.randint(jax.random.PRNGKey(1), (B, T), 2, cfg.vocab_size, dtype=jnp.int32)
    fb = jnp.concatenate([jnp.full((B, 1), -100, dtype=jnp.int32), targets[:, :-1]], axis=1)

    def loss_fn(p):
        return compute_loss(p, prompts, targets, cfg, feedback_tokens=fb, feedback_is_shifted=True, remat=True)

    loss, grads = jax.value_and_grad(loss_fn)(params)
    assert jnp.isfinite(loss) and float(loss) > 0.0
    for k, g in grads.items():
        assert jnp.all(jnp.isfinite(g)), f"Non-finite gradient for {k}"
        assert float(jnp.sum(jnp.abs(g))) > 0.0, f"Zero gradient for {k}"


def test_sft_prompt_response_and_masking():
    """Verifies multi-token prompt + response causal alignment and -100 masking."""
    cfg = TransformerConfig(**TRANSFORMER_PRESETS["llama_test"])
    params = init_params_transformer(jax.random.PRNGKey(7), cfg)

    B, P, T = 2, 6, 10
    prompts = jax.random.randint(jax.random.PRNGKey(2), (B, P), 1, cfg.vocab_size, dtype=jnp.int32)
    targets = jax.random.randint(jax.random.PRNGKey(3), (B, T), 1, cfg.vocab_size, dtype=jnp.int32)
    targets_masked = targets.at[:, :4].set(-100)

    loss_full = compute_loss(params, prompts, targets, cfg)
    loss_masked = compute_loss(params, prompts, targets_masked, cfg)
    assert jnp.isfinite(loss_full) and jnp.isfinite(loss_masked)
    assert float(jnp.abs(loss_full - loss_masked)) > 1e-5


def test_gqa_and_kv_cache_generation_parity():
    """Verifies GQA (num_kv_heads < num_heads) and KV-cached generation matching full forward."""
    cfg = TransformerConfig(
        vocab_size=256,
        hidden_dim=64,
        num_layers=3,
        num_heads=4,
        num_kv_heads=2,
        intermediate_dim=128,
        max_seq_len=64,
        use_tied_embeddings=False,
    )
    params = init_params_transformer(jax.random.PRNGKey(11), cfg)
    assert "transformer.lm_head.weight" in params

    prompts = jnp.array([[5, 12, 23, 34]], dtype=jnp.int32)
    gen_tokens = generate(params, prompts, max_new_tokens=4, config=cfg, temperature=0.0)
    assert gen_tokens.shape == (1, 4)

    logits_full, _ = transformer_forward(params, prompts, cfg)
    assert int(gen_tokens[0, 0]) == int(jnp.argmax(logits_full[0, -1]))

    seq1 = jnp.concatenate([prompts, gen_tokens[:, :1]], axis=1)
    logits_full_1, _ = transformer_forward(params, seq1, cfg)
    assert int(gen_tokens[0, 1]) == int(jnp.argmax(logits_full_1[0, -1]))


def test_config_inference_from_state_dict():
    """Verifies infer_transformer_config_from_state_dict recovers architecture dimensions."""
    cfg = TransformerConfig(**TRANSFORMER_PRESETS["llama_test"])
    params = init_params_transformer(jax.random.PRNGKey(0), cfg)
    inferred = infer_transformer_config_from_state_dict(params)
    assert inferred.vocab_size == cfg.vocab_size
    assert inferred.hidden_dim == cfg.hidden_dim
    assert inferred.num_layers == cfg.num_layers
    assert inferred.intermediate_dim == cfg.intermediate_dim
    assert inferred.use_tied_embeddings is True


def test_safetensors_checkpoint_resume_roundtrip(tmp_path):
    """Verifies save_checkpoint -> maybe_load_checkpoint unwraps model_state and restores exact weights."""
    import train as tb_train

    cfg = TransformerConfig(**TRANSFORMER_PRESETS["llama_test"])
    params_orig = init_params_transformer(jax.random.PRNGKey(123), cfg)
    params_tmpl = init_params_transformer(jax.random.PRNGKey(999), cfg)

    meta = {"step": 42, "loss": 3.14, "tokens": 123456, "preset": "llama_test", "model": "llama_test"}
    tb_train.save_checkpoint(str(tmp_path), "llama_test", params_orig, meta, n_devices=1, slot="latest")
    tb_train.save_checkpoint(str(tmp_path), "llama_test", params_orig, meta, n_devices=1, slot="best")

    restored, step, tokens = tb_train.maybe_load_checkpoint(str(tmp_path), "llama_test", params_tmpl, cloud_sync=False)
    assert restored is not None
    assert step == 42
    assert tokens == 123456
    for k in params_orig:
        # 2D+ weights are saved in bfloat16; verify restored weights match orig and NOT random template
        orig_arr = np.asarray(params_orig[k].astype(jnp.bfloat16) if params_orig[k].ndim >= 2 else params_orig[k], dtype=np.float32)
        rest_arr = np.asarray(restored[k], dtype=np.float32)
        tmpl_arr = np.asarray(params_tmpl[k], dtype=np.float32)
        assert np.allclose(rest_arr, orig_arr, atol=1e-4, rtol=1e-3), f"Mismatch restoring {k}"
        if orig_arr.size > 16 and not np.allclose(orig_arr, tmpl_arr):
            assert not np.allclose(rest_arr, tmpl_arr), f"Key {k} stayed at random template!"

    seeded_best = tb_train._seed_best_loss(str(tmp_path), "llama_test", cloud_sync=False)
    assert abs(seeded_best - 3.14) < 1e-4
