"""
1:1 Llama-Style Dense Transformer Baseline Trainer (Pure JAX / TPU & GPU)
=======================================================================

Trains a matched Llama-style dense Transformer on the exact same LLaMA-32k
tokenizer and 100% loss-bearing SmolLM2 4-stage data stream (`RectifiedContiguousPretrainStreamer`)
used by CerebroSpheroid V5.

Supports:
  - Single-device GPU / TPU (`v5e-1`, `v6e-1`, `L4`, `A100`, `T4`)
  - Multi-device `pmap` data-parallelism (`v2-8`, `v3-8`, `v5e-8`)
  - Local checkpointing (`/content/checkpoints/` or `./checkpoints/`) with `--resume`
  - Periodic held-out evaluation & JSON loss-history logging
"""

from __future__ import annotations

import argparse
from functools import partial
import json
import math
import os
import shutil
import sys
import time
import zipfile
from typing import Any, Dict, Optional

# Add sibling cerebro_spheroid_v5 repo to sys.path (read-only) for exact tokenizer & data stream parity
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_V5_CANDIDATES = [
    os.path.abspath(os.path.join(_THIS_DIR, "..", "cerebro_spheroid_v5")),
    "/kaggle/working/cerebro_spheroid_v5",
    "/content/cerebro_spheroid_v5",
]
_V5_REPO = next((p for p in _V5_CANDIDATES if os.path.exists(p)), _V5_CANDIDATES[0])
if os.path.exists(_V5_REPO) and _V5_REPO not in sys.path:
    sys.path.insert(0, _V5_REPO)

# Configure NCCL / XLA environment BEFORE importing jax to prevent dual-T4 clique hangs
try:
    import importlib.util as _imp_util
    _rdv_path = os.path.join(_V5_REPO, "src", "jax", "rendezvous.py")
    if os.path.exists(_rdv_path):
        _rdv_spec = _imp_util.spec_from_file_location("baseline_prejax_rendezvous", _rdv_path)
        if _rdv_spec and _rdv_spec.loader:
            _rdv_mod = _imp_util.module_from_spec(_rdv_spec)
            _rdv_spec.loader.exec_module(_rdv_mod)
            _nccl_info = _rdv_mod.configure_multidevice_nccl_env(verbose=False)
            if _nccl_info.get("is_pcie_t4_cluster") or (
                _nccl_info.get("gpu_count", 0) >= 2 and not _nccl_info.get("has_nvlink", False)
            ):
                os.environ.setdefault("NCCL_SHM_DISABLE", "1")
except Exception:
    pass

import jax
import jax.numpy as jnp
from jax import lax
import numpy as np
import optax

from config import TransformerConfig, resolve_transformer_preset
from model import compute_loss, init_params_transformer


def parse_args(args_list=None):
    parser = argparse.ArgumentParser(description="1:1 Llama-Style Dense Transformer Baseline Trainer")
    parser.add_argument("--preset", type=str, default="llama_small", help="Preset: llama_test, llama_micro, llama_100m, llama_small, llama_compact, llama_base (or v5_small, etc.)")
    parser.add_argument("--total_steps", "--total-steps", type=int, default=100_000)
    parser.add_argument("--target_tokens", "--target-tokens", type=int, default=25_000_000_000, help="Curriculum token budget (default: 25B to match v5_small)")
    parser.add_argument("--global_batch_size", "--global-batch-size", type=int, default=64, help="Target global batch size across all devices + grad_accum (default: 64)")
    parser.add_argument("--batch_size", "--batch-size", type=int, default=0, help="Per-device micro-batch size (0 = auto: 16 on TPU, 4 on T4/V100 GPU, 8 on Ampere+ GPU)")
    parser.add_argument("--grad_accum", "--grad-accum", type=int, default=0, help="Gradient accumulation steps per optimizer update (0 = auto from global_batch_size)")
    parser.add_argument("--seq_len", "--seq-len", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--min_lr", "--min-lr", type=float, default=1.5e-5)
    parser.add_argument("--warmup_steps", "--warmup-steps", type=int, default=2000)
    parser.add_argument("--resume_warmup_steps", "--resume-warmup-steps", type=int, default=100, help="Linear LR re-warmup steps after resuming bare weights without optimizer state")
    parser.add_argument("--weight_decay", "--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad_clip", "--grad-clip", type=float, default=1.0)
    parser.add_argument("--remat", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--remat_mode", "--remat-mode", type=str, default="full", choices=["attn", "full", "none"], help="Remat granularity: 'full' (fits 15.75GB TPU v5e-1 at BS=16), 'attn' (recompute attention only, needs >32GB HBM at BS=16), 'none'")
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "bfloat16", "float16", "float32"], help="Compute dtype ('auto' selects float16 on T4/V100/P100 GPUs and bfloat16 on TPU/Ampere+)")
    parser.add_argument("--opt_dtype", "--opt-dtype", type=str, default="float32", choices=["float32", "bfloat16"], help="Optimizer first-moment dtype (default: float32; use bfloat16 on <=4GB GPUs)")
    parser.add_argument("--dataset_source", "--dataset-source", type=str, default="pretrain", help="Data stream: pretrain, deepweb, deepcode, deepmath, deepsynth")
    _default_save = (
        "/kaggle/working/checkpoints/transformer_baseline"
        if os.path.exists("/kaggle/working")
        else ("/content/checkpoints/transformer_baseline" if os.path.exists("/content") else os.path.join(_THIS_DIR, "checkpoints"))
    )
    parser.add_argument("--save_dir", "--save-dir", type=str, default=_default_save)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True, help="Resume from latest checkpoint in save_dir if present")
    parser.add_argument("--cloud_sync", "--cloud-sync", action=argparse.BooleanOptionalAction, default=True, help="Upload bare bfloat16 weights and telemetry to bioflo.in")
    parser.add_argument("--cloud_model", "--cloud-model", type=str, default=None, help="bioflo.in model namespace (defaults to --preset, e.g. llama_small)")
    parser.add_argument("--cloud_save_minutes", "--cloud-save-minutes", type=float, default=5.0, help="Minutes between periodic checkpoint + telemetry uploads to bioflo.in (default: 5.0; 0 disables time-based trigger)")
    parser.add_argument("--log_every", "--log-every", type=int, default=20)
    parser.add_argument("--save_every", "--save-every", type=int, default=5000)
    parser.add_argument("--max_hours", "--max-hours", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(args_list)


def get_cosine_lr(step: int, total_steps: int, warmup_steps: int, peak_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return peak_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def save_checkpoint(
    save_dir: str,
    preset: str,
    params: Dict[str, Any],
    meta: Dict[str, Any],
    n_devices: int,
    slot: str = "latest",
) -> str:
    os.makedirs(save_dir, exist_ok=True)
    cpu_dev = jax.devices("cpu")[0]
    host_params = {}
    for k, x in params.items():
        arr = jax.device_get(x)
        if arr.ndim >= 2 and str(arr.dtype) != "bfloat16":
            arr = jax.device_put(arr, cpu_dev).astype(jnp.bfloat16)
        host_params[k] = arr
    sf_path = os.path.join(save_dir, f"{preset}_{slot}.safetensors")
    try:
        from src.jax.checkpoint import save_jax_safetensors
        empty_buf = (np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int32))
        save_jax_safetensors(host_params, empty_buf, sf_path, meta=meta, bare_bf16=True)
        zip_path = sf_path + ".zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
            zf.write(sf_path, arcname=os.path.basename(sf_path))
        with open(os.path.join(save_dir, f"{preset}_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        return zip_path
    except Exception:
        np.savez(os.path.join(save_dir, f"{preset}_{slot}.npz"), **host_params)
    with open(os.path.join(save_dir, f"{preset}_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return sf_path


def _to_jnp_dtype(arr: Any, target_dtype: Any) -> jnp.ndarray:
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().float().numpy()
    elif isinstance(arr, np.ndarray) and arr.dtype == np.dtype("V2"):
        arr = (arr.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    return jnp.asarray(arr).astype(target_dtype)


def _read_safetensors_meta(sf_path: str) -> Dict[str, Any]:
    try:
        from safetensors import safe_open
        with safe_open(sf_path, framework="numpy") as f:
            return dict(f.metadata() or {})
    except Exception:
        return {}


def maybe_load_checkpoint(
    save_dir: str,
    preset: str,
    params_template: Dict[str, Any],
    cloud_model: Optional[str] = None,
    cloud_sync: bool = False,
):
    sf_path = os.path.join(save_dir, f"{preset}_latest.safetensors")
    npz_path = os.path.join(save_dir, f"{preset}_latest.npz")
    meta_path = os.path.join(save_dir, f"{preset}_meta.json")

    local_step = 0
    local_tokens = 0
    if os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            meta = json.load(f)
        local_step = int(meta.get("step", 0))
        local_tokens = int(meta.get("tokens", 0))
    elif os.path.exists(sf_path):
        sf_meta = _read_safetensors_meta(sf_path)
        local_step = int(float(sf_meta.get("step", 0) or 0))
        local_tokens = int(float(sf_meta.get("tokens", 0) or 0))

    # Check bioflo.in for a newer checkpoint if cloud_sync is enabled
    if cloud_sync and cloud_model:
        try:
            from src.cloud_sync import (
                check_remote_manifest,
                fetch_remote_token_tracker,
                pull_checkpoint,
                select_highest_step_slot,
            )
            manifest = check_remote_manifest(model=cloud_model)
            candidates = []
            for t_type in ("latest", "best"):
                s_mod, r_step, _ = select_highest_step_slot(manifest, cloud_model, target_type=t_type)
                if r_step > local_step:
                    candidates.append((r_step, t_type, s_mod))
            candidates.sort(reverse=True)
            for remote_step, t_type, slot_model in candidates:
                print(f"🌐 [cloud_sync] Found newer '{t_type}' checkpoint on bioflo.in: step={remote_step:,} > local={local_step:,}. Downloading...")
                zip_dest = os.path.join(save_dir, f"{preset}_latest.safetensors.zip")
                pulled = pull_checkpoint(zip_dest, target_type=t_type, model=slot_model)
                if not pulled:
                    print(f"⚠️ [cloud_sync] Retrying '{t_type}' download with num_workers=1...")
                    pulled = pull_checkpoint(zip_dest, target_type=t_type, model=slot_model, num_workers=1)
                if pulled and zipfile.is_zipfile(zip_dest):
                    with zipfile.ZipFile(zip_dest, "r") as zf:
                        sf_members = [n for n in zf.namelist() if n.endswith(".safetensors")]
                        if sf_members:
                            with zf.open(sf_members[0]) as src_f, open(sf_path, "wb") as dst_f:
                                dst_f.write(src_f.read())
                    sf_meta = _read_safetensors_meta(sf_path)
                    embedded_step = int(float(sf_meta.get("step", 0) or 0))
                    local_step = embedded_step if embedded_step > 0 else remote_step
                    local_tokens = int(float(sf_meta.get("tokens", 0) or 0))
                    if local_tokens <= 0:
                        tracker = fetch_remote_token_tracker(model=cloud_model)
                        if isinstance(tracker, dict):
                            local_tokens = int(tracker.get("cumulative_tokens", 0) or 0)
                    with open(meta_dest := meta_path, "w") as f:
                        json.dump({"step": local_step, "tokens": local_tokens, "preset": preset, "model": cloud_model}, f, indent=2)
                    print(f"✓ Restored '{t_type}' checkpoint from bioflo.in (step={local_step:,}, tokens={local_tokens/1e9:.4f}B)")
                    break
        except Exception as e:
            print(f"⚠️ [cloud_sync] Remote resume check failed: {e}")

    if os.path.exists(sf_path):
        from src.jax.checkpoint import load_raw_checkpoint_dict
        loaded = load_raw_checkpoint_dict(sf_path)
        src_path = sf_path
    elif os.path.exists(npz_path):
        loaded = dict(np.load(npz_path))
        src_path = npz_path
    else:
        return None, 0, 0

    state_dict = loaded["model_state"] if isinstance(loaded, dict) and isinstance(loaded.get("model_state"), dict) else loaded
    missing_keys = [k for k in params_template if k not in state_dict]
    matched_count = len(params_template) - len(missing_keys)
    if missing_keys:
        raise RuntimeError(
            f"Checkpoint {src_path} is missing {len(missing_keys)}/{len(params_template)} parameter keys "
            f"(matched={matched_count}). First missing: {missing_keys[:5]}. "
            f"Refusing to silently fall back to random initialization."
        )
    print(f"Loaded checkpoint weights: {matched_count}/{len(params_template)} keys from {src_path}")

    restored = {
        k: _to_jnp_dtype(state_dict[k], v.dtype)
        for k, v in params_template.items()
    }
    return restored, local_step, local_tokens


def _seed_best_loss(save_dir: str, preset: str, cloud_model: Optional[str] = None, cloud_sync: bool = False) -> float:
    best_loss = float("inf")
    best_sf = os.path.join(save_dir, f"{preset}_best.safetensors")
    if os.path.exists(best_sf):
        sf_meta = _read_safetensors_meta(best_sf)
        raw = sf_meta.get("loss")
        if raw is not None:
            try:
                val = float(raw)
                if math.isfinite(val) and val > 0.0:
                    best_loss = min(best_loss, val)
            except (TypeError, ValueError):
                pass
    if cloud_sync and cloud_model:
        try:
            from src.cloud_sync import check_remote_manifest
            manifest = check_remote_manifest(model=cloud_model)
            entry = (manifest.get("manifest") or {}).get(f"{cloud_model}_best") if isinstance(manifest, dict) else None
            if isinstance(entry, dict) and entry.get("loss") is not None:
                val = float(entry["loss"])
                if math.isfinite(val) and val > 0.0:
                    best_loss = min(best_loss, val)
        except Exception:
            pass
    return best_loss


def main(args_list=None):
    args = parse_args(args_list)
    devices = jax.devices()
    if len(devices) > 1:
        try:
            from jax.sharding import Mesh
            from src.jax.rendezvous import acquire_multidevice_clique_or_fallback
            rdv = acquire_multidevice_clique_or_fallback(
                devices,
                requested_mode="spmd",
                mesh_factory=lambda devs: Mesh(np.asarray(list(devs)), ("data",)),
                allow_single_device_fallback=True,
                verbose=True,
            )
            devices = list(rdv["active_devices"])
        except Exception as e:
            print(f"⚠️ [Rendezvous] Multi-device barrier check skipped: {e}")
    n_devices = len(devices)
    backend = devices[0].platform.upper()
    dev_kind = str(devices[0].device_kind)
    print(f"Accelerator          : {backend} x{n_devices} ({dev_kind})")

    cfg_dict = resolve_transformer_preset(args.preset)
    cfg_dict["max_seq_len"] = max(int(cfg_dict.get("max_seq_len", 2048)), int(args.seq_len))
    cfg = TransformerConfig(**cfg_dict)

    if args.dtype == "auto":
        use_fp16 = backend == "GPU" and any(tag in dev_kind.upper() for tag in ("T4", "V100", "P100", "K80"))
        compute_dtype = jnp.float16 if use_fp16 else jnp.bfloat16
    elif args.dtype == "float16":
        compute_dtype = jnp.float16
    elif args.dtype == "bfloat16":
        compute_dtype = jnp.bfloat16
    else:
        compute_dtype = jnp.float32
    # On float16 GPUs (T4/V100), keep float32 master weights and cast to float16 inside _loss
    # so gradients accumulate in float32 without float16 overflow/underflow.
    param_dtype = jnp.float32 if compute_dtype == jnp.float16 else compute_dtype
    if int(args.batch_size) <= 0:
        if backend == "TPU":
            args.batch_size = 16
        elif compute_dtype == jnp.float16:
            args.batch_size = 4
        else:
            args.batch_size = 8
    elif compute_dtype == jnp.float16 and int(args.batch_size) > 4:
        print(f"⚠️ Capping micro batch_size from {args.batch_size} -> 4 for {dev_kind} 15GB VRAM")
        args.batch_size = 4
    if int(args.grad_accum) <= 0:
        per_step_global = max(1, args.batch_size * n_devices)
        args.grad_accum = max(1, (int(args.global_batch_size) + per_step_global - 1) // per_step_global)
    eff_global_bs = args.batch_size * n_devices * args.grad_accum
    print(f"Compute Dtype        : {compute_dtype} (master={param_dtype}) | MicroBatch/Dev={args.batch_size} | GradAccum={args.grad_accum} | GlobalBatch={eff_global_bs}")
    raw_params = init_params_transformer(jax.random.PRNGKey(args.seed), cfg)
    params = {
        k: (v.astype(param_dtype) if v.ndim >= 2 else v.astype(jnp.float32))
        for k, v in raw_params.items()
    }

    start_step = 0
    tokens_seen = 0
    cloud_model = args.cloud_model or args.preset
    if args.resume:
        restored, r_step, r_tok = maybe_load_checkpoint(
            args.save_dir,
            args.preset,
            params,
            cloud_model=cloud_model,
            cloud_sync=args.cloud_sync,
        )
        if restored is not None:
            params, start_step, tokens_seen = restored, r_step, r_tok
            print(f"Resumed checkpoint   : step={start_step:,} | tokens={tokens_seen/1e9:.4f}B")

    total_params = sum(int(v.size) for v in params.values())
    non_emb_params = sum(int(v.size) for k, v in params.items() if "tok_embeddings" not in k)
    print(f"Transformer Baseline : {args.preset} | Layers={cfg.num_layers} | D={cfg.hidden_dim} | Heads={cfg.num_heads} | I={cfg.intermediate_dim}")
    print(f"Total Parameters     : {total_params:,} ({total_params/1e6:.2f}M) | Non-Emb={non_emb_params:,} ({non_emb_params/1e6:.2f}M)")

    # Exact LLaMA-32k tokenizer & 100% loss-bearing SmolLM2 4-stage stream from cerebro_spheroid_v5
    from src.corpus import build_tokenizer
    from src.rectified_streamer import RectifiedContiguousPretrainStreamer

    tok_dir = os.path.join(_V5_REPO, "data", "tokenizer")
    tokenizer = build_tokenizer(tok_dir if os.path.exists(tok_dir) else "llama")
    pad_id = getattr(tokenizer, "pad_token_id", None) or getattr(tokenizer, "eos_token_id", 2) or 0

    global_micro_bs = args.batch_size * n_devices
    step_ref = [start_step]
    tok_ref = [tokens_seen]
    _single_map = {
        "deepweb": {"edu_academic": 1.0},
        "deepcode": {"code": 1.0},
        "deepmath": {"math": 1.0},
        "deepsynth": {"cosmopedia": 1.0},
    }
    streamer = RectifiedContiguousPretrainStreamer(
        tokenizer=tokenizer,
        batch_size=global_micro_bs,
        block_size=args.seq_len,
        stage="pretrain",
        target_shares=_single_map.get(args.dataset_source.lower()),
        queue_size=16,
        progress_getter=lambda: step_ref[0],
        total_steps=args.total_steps,
        tokens_getter=lambda: tok_ref[0],
        target_tokens=int(args.target_tokens),
    )

    opt_mu_dtype = jnp.bfloat16 if args.opt_dtype == "bfloat16" else jnp.float32
    grad_accum_dtype = jnp.bfloat16 if (args.opt_dtype == "bfloat16" and param_dtype == jnp.bfloat16) else jnp.float32
    optimizer = optax.chain(
        optax.clip_by_global_norm(args.grad_clip),
        optax.adamw(
            learning_rate=1.0,
            b1=0.9,
            b2=0.95,
            eps=1e-8,
            weight_decay=args.weight_decay,
            mu_dtype=opt_mu_dtype,
        ),
    )
    opt_state = optimizer.init(params)
    print(f"Optimizer            : AdamW (mu_dtype={opt_mu_dtype}, grad_accum_dtype={grad_accum_dtype})")

    eff_remat = args.remat_mode if args.remat else "none"

    use_fp16_scaling = (compute_dtype == jnp.float16)
    init_loss_scale = jnp.asarray(32768.0 if use_fp16_scaling else 1.0, dtype=jnp.float32)

    def _loss_and_grad(p, q_b, r_b, w_b, loss_scale):
        def _loss(param_dict):
            if compute_dtype != param_dtype:
                param_dict = {
                    k: (v.astype(compute_dtype) if v.ndim >= 2 else v)
                    for k, v in param_dict.items()
                }
            raw_loss = compute_loss(
                param_dict, q_b, r_b, cfg,
                feedback_tokens=None, pad_id=pad_id,
                remat=eff_remat, target_weights=w_b,
            )
            return raw_loss * loss_scale if use_fp16_scaling else raw_loss
        scaled_l, scaled_g = jax.value_and_grad(_loss)(p)
        if use_fp16_scaling:
            return scaled_l / loss_scale, scaled_g
        return scaled_l, scaled_g

    def _accum_loss_and_grad(p, q_acc, r_acc, w_acc, loss_scale):
        """Accumulates loss and gradients over `grad_accum` micro-batches `[G, micro_bs, T]`."""
        init_grads = jax.tree_util.tree_map(lambda x: jnp.zeros_like(x, dtype=grad_accum_dtype), p)
        init_loss = jnp.array(0.0, dtype=jnp.float32)

        def _micro_step(carry, xs):
            l_acc, g_acc = carry
            q_m, r_m, w_m = xs
            l_m, g_m = _loss_and_grad(p, q_m, r_m, w_m, loss_scale)
            next_l = l_acc + l_m.astype(jnp.float32)
            next_g = jax.tree_util.tree_map(lambda a, b: a + b.astype(grad_accum_dtype), g_acc, g_m)
            return (next_l, next_g), None

        (total_l, total_g), _ = lax.scan(_micro_step, (init_loss, init_grads), (q_acc, r_acc, w_acc))
        inv_g = jnp.asarray(1.0 / float(args.grad_accum), dtype=grad_accum_dtype)
        inv_scale = jnp.asarray(1.0, dtype=grad_accum_dtype) / jnp.maximum(loss_scale.astype(grad_accum_dtype), 1.0)
        mean_l = total_l * jnp.asarray(1.0 / float(args.grad_accum), dtype=jnp.float32)
        mean_g = jax.tree_util.tree_map(lambda g, pv: (g * inv_g * inv_scale).astype(pv.dtype), total_g, p)
        return mean_l, mean_g

    def _safe_opt_step(p, opt_s, grads, loss_val, cur_lr):
        g_norm = optax.global_norm(grads)
        is_valid = jnp.isfinite(loss_val) & jnp.isfinite(g_norm)
        updates, next_opt_s = optimizer.update(grads, opt_s, p)
        updates = jax.tree_util.tree_map(lambda u: cur_lr * u, updates)
        cand_p = optax.apply_updates(p, updates)
        safe_p = jax.tree_util.tree_map(lambda np_, op_: jnp.where(is_valid, np_, op_), cand_p, p)
        safe_opt_s = jax.tree_util.tree_map(lambda ns_, os_: jnp.where(is_valid, ns_, os_), next_opt_s, opt_s)
        return safe_p, safe_opt_s, loss_val, is_valid

    if n_devices > 1:
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        try:
            from jax import shard_map as _shard_map
        except ImportError:
            from jax.experimental.shard_map import shard_map as _shard_map

        _spmd_mesh = Mesh(np.asarray(devices), ("data",))
        _rep_sharding = NamedSharding(_spmd_mesh, P())
        _dp_sharding = NamedSharding(_spmd_mesh, P("data"))
        params = jax.device_put(params, _rep_sharding)
        opt_state = jax.device_put(opt_state, _rep_sharding)

        @partial(jax.jit, donate_argnums=(0, 1))
        def train_step(p, opt_s, q_b, r_b, w_b, cur_lr, loss_scale):
            def _local_step(p_loc, opt_loc, q_loc, r_loc, w_loc, lr_loc, ls_loc):
                loss_val, grads = _accum_loss_and_grad(p_loc, q_loc[0], r_loc[0], w_loc[0], ls_loc)
                loss_val = jax.lax.pmean(loss_val, axis_name="data")
                grads = jax.lax.pmean(grads, axis_name="data")
                return _safe_opt_step(p_loc, opt_loc, grads, loss_val, lr_loc)

            return _shard_map(
                _local_step,
                mesh=_spmd_mesh,
                in_specs=(P(), P(), P("data"), P("data"), P("data"), P(), P()),
                out_specs=(P(), P(), P(), P()),
                check_vma=False,
            )(p, opt_s, q_b, r_b, w_b, cur_lr, loss_scale)
    else:
        @partial(jax.jit, donate_argnums=(0, 1))
        def train_step(p, opt_s, q_b, r_b, w_b, cur_lr, loss_scale):
            loss_val, grads = _accum_loss_and_grad(p, q_b, r_b, w_b, loss_scale)
            return _safe_opt_step(p, opt_s, grads, loss_val, cur_lr)

    t0 = None
    t_prev_log = None
    prev_log_tokens = tokens_seen
    session_start_tokens = tokens_seen
    history_path = os.path.join(args.save_dir, f"{args.preset}_loss_history.jsonl")
    os.makedirs(args.save_dir, exist_ok=True)
    last_loss_scalar = 0.0
    cloud_model = args.cloud_model or args.preset
    best_loss = _seed_best_loss(args.save_dir, args.preset, cloud_model=cloud_model, cloud_sync=args.cloud_sync) if args.resume else float("inf")
    if math.isfinite(best_loss):
        print(f"Seeded best_loss     : {best_loss:.6f}")
    run_id = f"{cloud_model}_{int(time.time())}"
    loss_records = []
    last_cloud_save_time = time.time()
    cloud_save_interval_sec = max(0.0, float(args.cloud_save_minutes) * 60.0)

    if args.cloud_sync:
        try:
            from src.cloud_sync import (
                detect_source_environment,
                is_upload_in_flight,
                push_checkpoint_async,
                push_remote_loss_history_async,
                push_remote_token_tracker_async,
                wait_for_in_flight_uploads,
                wait_for_telemetry_uploads,
            )
            _has_cloud_sync = True
            print(f"Cloud Sync           : Enabled -> bioflo.in (model={cloud_model}, every {args.cloud_save_minutes:.1f} min, bare bfloat16 weights only)")
        except Exception as e:
            _has_cloud_sync = False
            print(f"Cloud Sync           : Disabled ({e})")
    else:
        _has_cloud_sync = False

    loss_scale = float(init_loss_scale)
    good_fp16_steps = 0
    resume_warmup = max(0, int(args.resume_warmup_steps)) if start_step > 0 else 0
    if resume_warmup > 0:
        print(f"Resume LR Re-Warmup  : Linear ramp over {resume_warmup} steps (bare weights without opt_state)")

    try:
        for step in range(start_step, args.total_steps):
            if args.max_hours is not None and t0 is not None and (time.time() - t0) / 3600.0 >= args.max_hours:
                print(f"Reached --max_hours={args.max_hours}; saving and exiting.")
                break

            step_ref[0] = step
            cur_lr = get_cosine_lr(step, args.total_steps, args.warmup_steps, args.lr, args.min_lr)
            if resume_warmup > 0 and (step - start_step) < resume_warmup:
                cur_lr *= float(step - start_step + 1) / float(resume_warmup)
            t_data0 = time.time()
            q_list, r_list, w_list = [], [], []
            step_tokens = 0
            for _ in range(args.grad_accum):
                q_m, r_m, w_m = streamer.get_batch(return_weights=True)
                q_list.append(q_m)
                r_list.append(r_m)
                w_list.append(w_m)
                step_tokens += int(r_m.size)
            q_np = np.stack(q_list, axis=0)  # [G, global_micro_bs, T]
            r_np = np.stack(r_list, axis=0)
            w_np = np.stack(w_list, axis=0)
            data_ms = (time.time() - t_data0) * 1000.0

            t_step0 = time.time()
            if n_devices > 1:
                # [G, n_devices, micro_bs, T] -> [n_devices, G, micro_bs, T] sharded on "data"
                q_b = jax.device_put(q_np.reshape(args.grad_accum, n_devices, args.batch_size, -1).swapaxes(0, 1).astype(np.int32), _dp_sharding)
                r_b = jax.device_put(r_np.reshape(args.grad_accum, n_devices, args.batch_size, -1).swapaxes(0, 1).astype(np.int32), _dp_sharding)
                w_b = jax.device_put(w_np.reshape(args.grad_accum, n_devices, args.batch_size, -1).swapaxes(0, 1).astype(np.float32), _dp_sharding)
                lr_arg = jax.device_put(jnp.asarray(cur_lr, dtype=jnp.float32), _rep_sharding)
                ls_arg = jax.device_put(jnp.asarray(loss_scale, dtype=jnp.float32), _rep_sharding)
                params, opt_state, loss_val, is_valid = train_step(params, opt_state, q_b, r_b, w_b, lr_arg, ls_arg)
            else:
                q_b = jnp.asarray(q_np, dtype=jnp.int32)
                r_b = jnp.asarray(r_np, dtype=jnp.int32)
                w_b = jnp.asarray(w_np, dtype=jnp.float32)
                params, opt_state, loss_val, is_valid = train_step(params, opt_state, q_b, r_b, w_b, cur_lr, jnp.asarray(loss_scale, dtype=jnp.float32))

            # Only block host on device sync at log/save intervals so XLA pipelines async steps
            now_chk = time.time()
            time_due = (
                cloud_save_interval_sec > 0.0
                and step > start_step
                and (now_chk - last_cloud_save_time) >= cloud_save_interval_sec
            )
            need_log = (step % args.log_every == 0)
            need_save = time_due or (args.save_every > 0 and step > start_step and step % args.save_every == 0)
            if need_log or need_save:
                loss_scalar = float(loss_val)
                valid_step = bool(is_valid)
                if use_fp16_scaling:
                    if not valid_step:
                        loss_scale = max(1.0, loss_scale * 0.5)
                        good_fp16_steps = 0
                    else:
                        good_fp16_steps += 1
                        if good_fp16_steps >= 200:
                            loss_scale = min(65536.0, loss_scale * 2.0)
                            good_fp16_steps = 0
                last_loss_scalar = loss_scalar
                step_ms = (time.time() - t_step0) * 1000.0
            else:
                loss_scalar = last_loss_scalar
                step_ms = 0.0

            tokens_seen += step_tokens
            tok_ref[0] = tokens_seen

            if need_log:
                now = time.time()
                if t0 is None:
                    # Exclude step=0 XLA compilation from steady-state tok/s
                    t0 = now
                    t_prev_log = now
                    session_start_tokens = tokens_seen
                    prev_log_tokens = tokens_seen
                    tps = 0.0
                else:
                    dt_inst = max(1e-3, now - (t_prev_log or now))
                    tps = (tokens_seen - prev_log_tokens) / dt_inst
                    t_prev_log = now
                    prev_log_tokens = tokens_seen
                ppl = math.exp(min(loss_scalar, 20.0))
                print(
                    f"step={step:7d} | loss={loss_scalar:.4f} | ppl={ppl:7.2f} | "
                    f"lr={cur_lr:.2e} | tok/s={tps:,.0f} | data={data_ms:.0f}ms | step={step_ms:.0f}ms | tokens={tokens_seen/1e9:.4f}B"
                )
                rec = {"step": step, "loss": loss_scalar, "ppl": ppl, "tokens": tokens_seen, "lr": cur_lr, "timestamp": now}
                loss_records.append(rec)
                with open(history_path, "a") as hf:
                    hf.write(json.dumps(rec) + "\n")
                if _has_cloud_sync and step > start_step and (step % (args.log_every * 5) == 0):
                    push_remote_loss_history_async(model=cloud_model, records=loss_records[-200:])
                    push_remote_token_tracker_async(
                        model=cloud_model,
                        cumulative_tokens=tokens_seen,
                        target_tokens=args.target_tokens,
                        effective_batch_size=eff_global_bs,
                        step=step,
                        loss=loss_scalar,
                        tok_per_sec=tps,
                        run_id=run_id,
                    )

            if need_save:
                last_cloud_save_time = time.time()
                meta_dict = {"step": step + 1, "loss": loss_scalar, "tokens": tokens_seen, "preset": args.preset, "model": cloud_model}
                sf_path = save_checkpoint(args.save_dir, args.preset, params, meta_dict, n_devices=n_devices, slot="latest")
                is_best = math.isfinite(loss_scalar) and loss_scalar > 0.0 and loss_scalar < best_loss
                if is_best:
                    best_loss = loss_scalar
                    bf_path = save_checkpoint(args.save_dir, args.preset, params, meta_dict, n_devices=n_devices, slot="best")
                if _has_cloud_sync and sf_path.endswith(".zip"):
                    src_env = detect_source_environment()
                    if not is_upload_in_flight(model=cloud_model, target_type="latest"):
                        up_latest = sf_path.replace(".safetensors.zip", f".step{step + 1}.upload.safetensors.zip")
                        shutil.copy2(sf_path, up_latest)
                        push_checkpoint_async(
                            file_path=up_latest,
                            step=step + 1,
                            loss=loss_scalar,
                            target_type="latest",
                            model=cloud_model,
                            source_node=src_env,
                        )
                    if is_best and not is_upload_in_flight(model=cloud_model, target_type="best"):
                        up_best = bf_path.replace(".safetensors.zip", f".step{step + 1}.upload.safetensors.zip")
                        shutil.copy2(bf_path, up_best)
                        push_checkpoint_async(
                            file_path=up_best,
                            step=step + 1,
                            loss=loss_scalar,
                            target_type="best",
                            model=cloud_model,
                            source_node=src_env,
                        )
                    if loss_records:
                        push_remote_loss_history_async(model=cloud_model, records=loss_records[-200:])
                    push_remote_token_tracker_async(
                        model=cloud_model,
                        cumulative_tokens=tokens_seen,
                        target_tokens=args.target_tokens,
                        effective_batch_size=eff_global_bs,
                        step=step + 1,
                        loss=loss_scalar,
                        tok_per_sec=0.0,
                        run_id=run_id,
                    )
    finally:
        streamer.stop()
        if tokens_seen > session_start_tokens:
            final_meta = {"step": step_ref[0] + 1, "loss": last_loss_scalar, "tokens": tokens_seen, "preset": args.preset, "model": cloud_model}
            sf_final = save_checkpoint(args.save_dir, args.preset, params, final_meta, n_devices=n_devices, slot="latest")
            if _has_cloud_sync:
                if sf_final.endswith(".zip"):
                    push_checkpoint_async(
                        file_path=sf_final,
                        step=step_ref[0] + 1,
                        loss=last_loss_scalar,
                        target_type="latest",
                        model=cloud_model,
                        source_node=detect_source_environment(),
                    )
                if loss_records:
                    push_remote_loss_history_async(model=cloud_model, records=loss_records[-200:])
                wait_for_in_flight_uploads(timeout=60.0)
                wait_for_telemetry_uploads(timeout=15.0)


if __name__ == "__main__":
    main()
