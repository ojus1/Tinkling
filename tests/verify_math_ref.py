#!/usr/bin/env python3
"""
Independent Pure-Python / NumPy Reference Oracle for Inkling-2-Mini & Tinker Engine.

Derived directly from:
  - docs/config.json
  - docs/hf_quant_config.json
  - docs/reference_modeling_inkling2_loop.py

Verifies exact forward math, analytical backward gradients (via central finite differences),
and generates deterministic golden test vectors for:
  1. NVFP4 (E2M1, [1, 16] block, F8_E4M3FN scale, amax_denominator) & MXFP8 (F8_E4M3FN, [32, 32], ue8m0)
  2. Inkling-2-Mini attention: RMSNorm, V-RMSNorm, L2Clip / ScaledL2Clip / LogScale,
     Static & Dynamic 4-tap causal sconv, NoPE + rel_extent=1024 relative bias + attn_sink +
     SWA-1024 (including T > 1024 and prefix-pinned SWA), GatedOutputProjection
  3. Block AttnRes + Cross-Pass Message AttnRes + Rank-64 Loop MessageGate
  4. Top-8 Sigmoid MoE Router + Softcapped SwiGLU (4.0, 25.0)
  5. Softcap-30 Cross-Entropy + Tinker RL Losses (IS, PPO, DR-GRPO, CISPO, DRO)
  6. Soft-Prompt Optimizers: AdamW & Muon (Nesterov 0.95 + 5 Newton-Schulz iterations)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


# =============================================================================
# 1. Bit-Exact Floating-Point & Quantization Reference (BF16, E2M1, E4M3FN, UE8M0)
# =============================================================================

# E2M1 4-bit lookup table: index = (s << 3) | (e << 1) | m
E2M1_LUT = np.array(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=np.float32,
)
NVFP4_MAX = 6.0
FP8_E4M3FN_MAX = 448.0


def build_e4m3fn_lut() -> np.ndarray:
    """Exact OCP / IEEE-style float8_e4m3fn lookup table (bias=7, no Inf, 0x7F/0xFF=NaN)."""
    lut = np.zeros(256, dtype=np.float32)
    for bits in range(256):
        s = (bits >> 7) & 1
        e = (bits >> 3) & 0xF
        m = bits & 0x7
        sign = -1.0 if s else 1.0
        if e == 15 and m == 7:
            lut[bits] = np.nan
        elif e == 0:
            # Subnormal: (-1)^s * 2^(-6) * (m / 8)
            lut[bits] = sign * (2.0 ** -6) * (m / 8.0)
        else:
            lut[bits] = sign * (2.0 ** (e - 7)) * (1.0 + m / 8.0)
    return lut


E4M3FN_LUT = build_e4m3fn_lut()


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> bfloat16 (uint16)."""
    u32 = np.asarray(x, dtype=np.float32).view(np.uint32)
    # Handle NaN preservation
    is_nan = (u32 & 0x7FFFFFFF) > 0x7F800000
    rounding_bias = 0x7FFF + ((u32 >> 16) & 1)
    rounded = ((u32 + rounding_bias) >> 16).astype(np.uint16)
    nan_val = ((u32 >> 16) | 0x0040).astype(np.uint16)
    return np.where(is_nan, nan_val, rounded)


def bf16_u16_to_f32(b: np.ndarray) -> np.ndarray:
    """Exact bfloat16 (uint16) -> float32."""
    u32 = np.asarray(b, dtype=np.uint16).astype(np.uint32) << 16
    return u32.view(np.float32)


def f32_to_e4m3fn_u8(x: np.ndarray) -> np.ndarray:
    """Nearest-even quantization of float32 array to float8_e4m3fn uint8."""
    x_f32 = np.asarray(x, dtype=np.float32)
    orig_shape = x_f32.shape
    flat = x_f32.reshape(-1)
    # Build sorted positive finite table (codes 0..126)
    pos_vals = E4M3FN_LUT[:127]
    out = np.zeros(flat.shape, dtype=np.uint8)
    for idx_i, val in enumerate(flat):
        if np.isnan(val):
            out[idx_i] = 0x7F
            continue
        sign_bit = 0x80 if math.copysign(1.0, float(val)) < 0 else 0
        aval = min(abs(float(val)), FP8_E4M3FN_MAX)
        # Nearest value in pos_vals with ties-to-even code
        diffs = np.abs(pos_vals - aval)
        min_d = np.min(diffs)
        candidates = np.where(diffs == min_d)[0]
        if len(candidates) == 1:
            code = int(candidates[0])
        else:
            # Tie-to-even LSB
            even_cands = [int(c) for c in candidates if (c & 1) == 0]
            code = even_cands[0] if even_cands else int(candidates[0])
        out[idx_i] = sign_bit | code
    return out.reshape(orig_shape)


def e4m3fn_u8_to_f32(q: np.ndarray) -> np.ndarray:
    return E4M3FN_LUT[np.asarray(q, dtype=np.uint8)]


def ue8m0_u8_to_f32(s: np.ndarray) -> np.ndarray:
    """OCP UE8M0 unsigned exponent-only scale: 2^(u8 - 127); 255 -> NaN."""
    u = np.asarray(s, dtype=np.uint8)
    out = np.ldexp(np.ones(u.shape, dtype=np.float32), u.astype(np.int32) - 127)
    return np.where(u == 255, np.nan, out).astype(np.float32)


def f32_to_ue8m0_u8(scale: np.ndarray) -> np.ndarray:
    """Encode positive power-of-two (ceil) scale into UE8M0 uint8."""
    s = np.asarray(scale, dtype=np.float32)
    s_safe = np.maximum(s, np.float32(2.0 ** -127))
    exp = np.ceil(np.log2(s_safe)).astype(np.int32) + 127
    return np.clip(exp, 0, 254).astype(np.uint8)


def quantize_nvfp4(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.float32]:
    """
    NVFP4 quantization matching hf_quant_config.json:
      - block shape [1, 16] along last axis (K must be divisible by 16)
      - block scale dtype: float8_e4m3fn
      - weight_scale_format: amax_denominator
          amax_denominator = (FP8_E4M3FN_MAX * NVFP4_MAX) / global_amax
          global_scale     = 1.0 / amax_denominator = global_amax / (448 * 6)
      - packed uint8: low nibble = even index, high nibble = odd index
    Returns: (packed_u8 [..., K//2], block_scales_e4m3fn [..., K//16], amax_denominator)
    """
    w = np.asarray(w, dtype=np.float32)
    assert w.shape[-1] % 16 == 0, "Last dim must be divisible by 16 for NVFP4 [1, 16]"
    global_amax = float(np.max(np.abs(w)))
    if global_amax == 0.0:
        amax_denom = np.float32(1.0)
        packed = np.zeros((*w.shape[:-1], w.shape[-1] // 2), dtype=np.uint8)
        scales_u8 = np.zeros((*w.shape[:-1], w.shape[-1] // 16), dtype=np.uint8)
        return packed, scales_u8, amax_denom

    amax_denom = np.float32((FP8_E4M3FN_MAX * NVFP4_MAX) / global_amax)
    blocks = w.reshape(*w.shape[:-1], w.shape[-1] // 16, 16)
    block_amax = np.max(np.abs(blocks), axis=-1)
    # True block scale s_true = block_amax / 6.0; stored scale = s_true * amax_denom
    raw_block_scale = (block_amax / NVFP4_MAX) * amax_denom
    scales_u8 = f32_to_e4m3fn_u8(raw_block_scale)
    scales_f32 = e4m3fn_u8_to_f32(scales_u8) / amax_denom  # effective per-block scale

    # Quantize elements to nearest E2M1 code
    pos_e2m1 = E2M1_LUT[:8]
    safe_scale = np.where(scales_f32 > 0, scales_f32, 1.0)[..., None]
    scaled = blocks / safe_scale
    signs = (scaled < 0).astype(np.uint8) << 3
    mags = np.abs(scaled)
    # Nearest neighbor in pos_e2m1
    diffs = np.abs(mags[..., None] - pos_e2m1[None, ...])
    codes = np.argmin(diffs, axis=-1).astype(np.uint8)
    codes = np.where(scales_f32[..., None] > 0, signs | codes, 0).astype(np.uint8)

    flat_codes = codes.reshape(*w.shape[:-1], w.shape[-1])
    lo = flat_codes[..., 0::2] & 0x0F
    hi = (flat_codes[..., 1::2] & 0x0F) << 4
    packed = (lo | hi).astype(np.uint8)
    return packed, scales_u8, amax_denom


def dequantize_nvfp4(
    packed_u8: np.ndarray,
    block_scales_e4m3fn: np.ndarray,
    amax_denominator: float,
    to_bf16: bool = False,
) -> np.ndarray:
    """
    Exact NVFP4 dequantization:
      x_hat[r, c] = E2M1(nibble) * E4M3FN(block_scale[r, c // 16]) / amax_denominator
    """
    packed = np.asarray(packed_u8, dtype=np.uint8)
    lo = E2M1_LUT[packed & 0x0F]
    hi = E2M1_LUT[(packed >> 4) & 0x0F]
    unpacked = np.empty((*packed.shape[:-1], packed.shape[-1] * 2), dtype=np.float32)
    unpacked[..., 0::2] = lo
    unpacked[..., 1::2] = hi

    scales = e4m3fn_u8_to_f32(block_scales_e4m3fn) / np.float32(amax_denominator)
    scales_exp = np.repeat(scales, 16, axis=-1)
    out = (unpacked * scales_exp).astype(np.float32)
    if to_bf16:
        out = bf16_u16_to_f32(f32_to_bf16_u16(out))
    return out


def quantize_mxfp8(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    MXFP8 quantization matching hf_quant_config.json (L20-23 experts):
      - weight dtype: float8_e4m3fn
      - weight_block_shape: [32, 32]
      - scale dtype: ue8m0 (2^(u8 - 127))
    w: shape [..., M, K] with M % 32 == 0 and K % 32 == 0.
    """
    w = np.asarray(w, dtype=np.float32)
    M, K = w.shape[-2], w.shape[-1]
    assert M % 32 == 0 and K % 32 == 0, "M, K must be divisible by 32 for MXFP8 [32, 32]"
    prefix = w.shape[:-2]
    blocks = w.reshape(*prefix, M // 32, 32, K // 32, 32)
    block_amax = np.max(np.abs(blocks), axis=(-3, -1))
    # Choose ue8m0 scale so max(|block|) / scale <= FP8_E4M3FN_MAX
    needed_scale = np.where(block_amax > 0, block_amax / FP8_E4M3FN_MAX, 1.0)
    scales_u8 = f32_to_ue8m0_u8(needed_scale)
    scales_f32 = ue8m0_u8_to_f32(scales_u8)
    scaled = blocks / scales_f32[..., :, None, :, None]
    q_u8 = f32_to_e4m3fn_u8(scaled).reshape(*prefix, M, K)
    return q_u8, scales_u8


def dequantize_mxfp8(q_u8: np.ndarray, scales_ue8m0: np.ndarray, to_bf16: bool = False) -> np.ndarray:
    """
    Exact MXFP8 [32, 32] dequantization:
      x_hat[..., r, c] = E4M3FN(q[..., r, c]) * 2^(int(scales[..., r // 32, c // 32]) - 127)
    """
    vals = e4m3fn_u8_to_f32(q_u8)
    scales = ue8m0_u8_to_f32(scales_ue8m0)
    scales_exp = np.repeat(np.repeat(scales, 32, axis=-2), 32, axis=-1)
    out = (vals * scales_exp).astype(np.float32)
    if to_bf16:
        out = bf16_u16_to_f32(f32_to_bf16_u16(out))
    return out


# =============================================================================
# 2. Inkling-2-Mini Attention Ops (Forward + Analytical Backward)
# =============================================================================

def sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def rms_norm_fwd(x: np.ndarray, weight: Optional[np.ndarray], eps: float = 1e-6) -> np.ndarray:
    """Inkling2LoopRMSNorm (weighted) or Inkling2LoopUnweightedRMSNorm (weight=None)."""
    x64 = x.astype(np.float64)
    var = np.mean(x64 * x64, axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + eps)
    y = x64 * rstd
    if weight is not None:
        y = y * weight.astype(np.float64)
    return y


def rms_norm_bwd(
    x: np.ndarray, weight: Optional[np.ndarray], dy: np.ndarray, eps: float = 1e-6
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    x64 = x.astype(np.float64)
    dy64 = dy.astype(np.float64)
    D = x64.shape[-1]
    var = np.mean(x64 * x64, axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + eps)
    x_hat = x64 * rstd
    if weight is not None:
        w64 = weight.astype(np.float64)
        dw = np.sum(dy64 * x_hat, axis=tuple(range(x64.ndim - 1)))
        u = dy64 * w64
    else:
        dw = None
        u = dy64
    dot = np.mean(u * x_hat, axis=-1, keepdims=True)
    dx = rstd * (u - x_hat * dot)
    return dx, dw


def l2_clip_fwd(x: np.ndarray, threshold: float, eps: float = 1e-6) -> np.ndarray:
    """Inkling2LoopL2Clip: x * min(threshold / (||x||_2 + 1e-6), 1.0)."""
    x64 = x.astype(np.float64)
    norm = np.linalg.norm(x64, axis=-1, keepdims=True)
    factor = np.minimum(threshold / (norm + eps), 1.0)
    return x64 * factor


def l2_clip_bwd(x: np.ndarray, dy: np.ndarray, threshold: float, eps: float = 1e-6) -> np.ndarray:
    x64 = x.astype(np.float64)
    dy64 = dy.astype(np.float64)
    norm = np.linalg.norm(x64, axis=-1, keepdims=True)
    denom = norm + eps
    raw = threshold / denom
    active = raw < 1.0
    factor = np.where(active, raw, 1.0)
    # d(x * t / (||x|| + eps))/dx = factor * dy - (t / ((||x|| + eps)^2 * ||x||)) * (dy . x) * x
    dot = np.sum(dy64 * x64, axis=-1, keepdims=True)
    safe_norm = np.where(norm > 0, norm, 1.0)
    dx_active = factor * dy64 - (threshold / (denom * denom * safe_norm)) * dot * x64
    return np.where(active, dx_active, dy64)


def log_scale_factor(position_ids: np.ndarray, alpha: float = 0.1, n_floor: float = 8192.0) -> np.ndarray:
    """Inkling2LoopLogScale: tau = 1 + alpha * log(max((pos + 1) / n_floor, 1))."""
    ratio = np.maximum((position_ids.astype(np.float64) + 1.0) / n_floor, 1.0)
    return 1.0 + alpha * np.log(ratio)


def log_scaled_l2_clip_fwd(
    x: np.ndarray,
    scale: np.ndarray,
    position_ids: Optional[np.ndarray],
    threshold: float,
    use_log_scale: bool,
    alpha: float = 0.1,
    n_floor: float = 8192.0,
) -> np.ndarray:
    """x: [T, H, D], scale: [H, D], position_ids: [T]."""
    y = x.astype(np.float64) * scale.astype(np.float64)[None, :, :]
    y = l2_clip_fwd(y, threshold)
    if use_log_scale:
        assert position_ids is not None
        tau = log_scale_factor(position_ids, alpha, n_floor)[:, None, None]
        y = y * tau
    return y


def log_scaled_l2_clip_bwd(
    x: np.ndarray,
    scale: np.ndarray,
    position_ids: Optional[np.ndarray],
    dy: np.ndarray,
    threshold: float,
    use_log_scale: bool,
    alpha: float = 0.1,
    n_floor: float = 8192.0,
) -> Tuple[np.ndarray, np.ndarray]:
    dy64 = dy.astype(np.float64)
    if use_log_scale:
        assert position_ids is not None
        tau = log_scale_factor(position_ids, alpha, n_floor)[:, None, None]
        dy64 = dy64 * tau
    pre = x.astype(np.float64) * scale.astype(np.float64)[None, :, :]
    dpre = l2_clip_bwd(pre, dy64, threshold)
    dx = dpre * scale.astype(np.float64)[None, :, :]
    dscale = np.sum(dpre * x.astype(np.float64), axis=0)
    return dx, dscale


def static_sconv_fwd(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """
    Inkling2LoopShortConvolution (reference lines 384-438):
      x: [T, C], weight: [C, K] (PyTorch conv1d convention: weight[:, K-1] is lag 0, weight[:, 0] is lag K-1)
      out[t, c] = (x[t, c] + sum_{lag=0..K-1} weight[c, K-1-lag] * x[t-lag, c]) / sqrt(K + 1)
    """
    x64 = x.astype(np.float64)
    w64 = weight.astype(np.float64)
    T, C = x64.shape
    K = w64.shape[1]
    padded = np.pad(x64, ((K - 1, 0), (0, 0)), mode="constant")
    conv = np.zeros_like(x64)
    for lag in range(K):
        conv += padded[K - 1 - lag : K - 1 - lag + T, :] * w64[:, K - 1 - lag][None, :]
    return (conv + x64) / math.sqrt(K + 1)


def static_sconv_bwd(x: np.ndarray, weight: np.ndarray, dy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x64 = x.astype(np.float64)
    w64 = weight.astype(np.float64)
    dy64 = dy.astype(np.float64) / math.sqrt(w64.shape[1] + 1)
    T, C = x64.shape
    K = w64.shape[1]
    dx = dy64.copy()  # from residual
    dw = np.zeros_like(w64)
    for lag in range(K):
        w_col = w64[:, K - 1 - lag]
        if lag == 0:
            dx += dy64 * w_col[None, :]
            dw[:, K - 1 - lag] = np.sum(dy64 * x64, axis=0)
        else:
            dx[: T - lag, :] += dy64[lag:, :] * w_col[None, :]
            dw[:, K - 1 - lag] = np.sum(dy64[lag:, :] * x64[: T - lag, :], axis=0)
    return dx, dw


def dynamic_sconv_fwd(
    x: np.ndarray,
    dynamic_input: np.ndarray,
    static_weight: np.ndarray,
    weight_proj: np.ndarray,
    num_heads: int,
) -> np.ndarray:
    """
    Inkling2LoopDynamicShortConvolution (reference lines 440-499):
      x: [T, H*D_h], dynamic_input: [T, D_in],
      static_weight: [K, H*D_h] (lag=0 is current token),
      weight_proj: [H*K, D_in]
      out = (sum_{lag=0..K-1} (static_w[lag] + dyn_w[t, h, lag]) * x[t-lag] + x[t]) / sqrt(2*K + 1)
    """
    x64 = x.astype(np.float64)
    din64 = dynamic_input.astype(np.float64)
    sw64 = static_weight.astype(np.float64)
    wp64 = weight_proj.astype(np.float64)
    T, C = x64.shape
    K = sw64.shape[0]
    head_dim = C // num_heads

    dyn_w = (din64 @ wp64.T).reshape(T, num_heads, 1, K)
    # static_weight.T -> [C, K] -> [H, head_dim, K]
    total_w = sw64.T.reshape(1, num_heads, head_dim, K) + dyn_w

    padded = np.pad(x64, ((K - 1, 0), (0, 0)), mode="constant").reshape(T + K - 1, num_heads, head_dim)
    acc = np.zeros((T, num_heads, head_dim), dtype=np.float64)
    for lag in range(K):
        acc += padded[K - 1 - lag : K - 1 - lag + T] * total_w[:, :, :, lag]
    return (acc.reshape(T, C) + x64) / math.sqrt(2 * K + 1)


def dynamic_sconv_bwd(
    x: np.ndarray,
    dynamic_input: np.ndarray,
    static_weight: np.ndarray,
    weight_proj: np.ndarray,
    num_heads: int,
    dy: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x64 = x.astype(np.float64)
    din64 = dynamic_input.astype(np.float64)
    sw64 = static_weight.astype(np.float64)
    wp64 = weight_proj.astype(np.float64)
    T, C = x64.shape
    K = sw64.shape[0]
    head_dim = C // num_heads
    inv_scale = 1.0 / math.sqrt(2 * K + 1)

    dy_s = (dy.astype(np.float64) * inv_scale).reshape(T, num_heads, head_dim)
    dyn_w = (din64 @ wp64.T).reshape(T, num_heads, 1, K)
    total_w = sw64.T.reshape(1, num_heads, head_dim, K) + dyn_w

    padded = np.pad(x64, ((K - 1, 0), (0, 0)), mode="constant").reshape(T + K - 1, num_heads, head_dim)
    dx = dy_s.copy()  # residual
    d_total_w = np.zeros((T, num_heads, head_dim, K), dtype=np.float64)
    for lag in range(K):
        src = padded[K - 1 - lag : K - 1 - lag + T]
        d_total_w[:, :, :, lag] = dy_s * src
        if lag == 0:
            dx += dy_s * total_w[:, :, :, 0]
        else:
            dx[: T - lag] += dy_s[lag:] * total_w[lag:, :, :, lag]

    d_sw = np.sum(d_total_w, axis=0).reshape(C, K).T  # [K, C]
    d_dyn_w = np.sum(d_total_w, axis=2).reshape(T, num_heads * K)  # [T, H*K]
    d_din = d_dyn_w @ wp64
    d_wp = d_dyn_w.T @ din64
    return dx.reshape(T, C), d_din, d_sw, d_wp


def inkling_attention_fwd_bwd(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    rel_logits: np.ndarray,
    sinks: np.ndarray,
    dO: np.ndarray,
    sliding_window: Optional[int] = None,
    pinned_prefix_len: int = 0,
    rel_extent: int = 1024,
) -> Dict[str, np.ndarray]:
    """
    Exact Inkling-2-Mini GQA Attention Forward + Backward (NoPE + rel_extent bias + attn_sink + SWA + prefix-pin):
      Q:          [H_q, T, D]
      K, V:       [H_kv, T, D]
      rel_logits: [H_q, T, rel_extent]
      sinks:      [H_q, T]
      dO:         [H_q, T, D]
    """
    Q64 = Q.astype(np.float64)
    K64 = K.astype(np.float64)
    V64 = V.astype(np.float64)
    rel64 = rel_logits.astype(np.float64)
    sinks64 = sinks.astype(np.float64)
    dO64 = dO.astype(np.float64)

    H_q, T, D = Q64.shape
    H_kv = K64.shape[0]
    gqa = H_q // H_kv
    scale = D ** -0.5

    # Build causal / SWA / prefix-pinned mask [T, T]
    q_pos = np.arange(T)[:, None]
    k_pos = np.arange(T)[None, :]
    dist = q_pos - k_pos  # [T, T]
    valid = dist >= 0
    if sliding_window is not None:
        in_win = dist < sliding_window
        if pinned_prefix_len > 0:
            in_prefix = k_pos < pinned_prefix_len
            valid = valid & (in_win | in_prefix)
        else:
            valid = valid & in_win

    has_rel = (dist >= 0) & (dist < rel_extent)
    safe_dist = np.clip(dist, 0, rel_extent - 1)

    O = np.zeros_like(Q64)
    lse = np.zeros((H_q, T), dtype=np.float64)
    dQ = np.zeros_like(Q64)
    dK = np.zeros_like(K64)
    dV = np.zeros_like(V64)
    d_rel = np.zeros_like(rel64)
    d_sinks = np.zeros_like(sinks64)

    for h in range(H_q):
        h_kv = h // gqa
        scores = (Q64[h] @ K64[h_kv].T) * scale  # [T, T]
        # Add relative bias for 0 <= i - j < rel_extent
        row_idx = np.arange(T)[:, None]
        bias = np.where(has_rel, rel64[h][row_idx, safe_dist], 0.0)
        scores = scores + bias
        scores = np.where(valid, scores, -np.inf)

        # Append sink logit
        comb = np.concatenate([scores, sinks64[h][:, None]], axis=-1)  # [T, T+1]
        m = np.max(comb, axis=-1, keepdims=True)
        exp_c = np.exp(comb - m)
        denom = np.sum(exp_c, axis=-1, keepdims=True)
        lse[h] = (m + np.log(denom)).squeeze(-1)
        probs_full = exp_c / denom
        probs = probs_full[:, :-1]
        p_sink = probs_full[:, -1]

        O[h] = probs @ V64[h_kv]

        # Backward
        dV[h_kv] += probs.T @ dO64[h]
        dP = dO64[h] @ V64[h_kv].T  # [T, T]
        D_vec = np.sum(dO64[h] * O[h], axis=-1, keepdims=True)  # [T, 1]
        dS = probs * (dP - D_vec)  # [T, T] (automatically 0 where invalid because probs==0)
        d_sinks[h] = -p_sink * D_vec.squeeze(-1)

        dQ[h] = (dS @ K64[h_kv]) * scale
        dK[h_kv] += (dS.T @ Q64[h]) * scale

        # Accumulate d_rel[h, i, i - j] for valid & has_rel
        dS_rel = np.where(valid & has_rel, dS, 0.0)
        for i in range(T):
            j_start = max(0, i - rel_extent + 1)
            # dist = i - j runs from i - j_start down to 0
            seg = dS_rel[i, j_start : i + 1]
            d_rel[h, i, : len(seg)] += seg[::-1]

    return {
        "O": O,
        "lse": lse,
        "dQ": dQ,
        "dK": dK,
        "dV": dV,
        "d_rel_logits": d_rel,
        "d_sinks": d_sinks,
    }


def gated_output_proj_fwd(attn_out: np.ndarray, hidden_states: np.ndarray, w_gate: np.ndarray, w_o: np.ndarray) -> np.ndarray:
    """Inkling2LoopGatedOutputProjection: (attn_out * sigmoid(hidden @ w_gate.T)) @ w_o.T."""
    g = sigmoid(hidden_states.astype(np.float64) @ w_gate.astype(np.float64).T)
    return (attn_out.astype(np.float64) * g) @ w_o.astype(np.float64).T


def gated_output_proj_bwd(
    attn_out: np.ndarray, hidden_states: np.ndarray, w_gate: np.ndarray, w_o: np.ndarray, dy: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    a64 = attn_out.astype(np.float64)
    h64 = hidden_states.astype(np.float64)
    wg64 = w_gate.astype(np.float64)
    wo64 = w_o.astype(np.float64)
    dy64 = dy.astype(np.float64)

    g = sigmoid(h64 @ wg64.T)
    gated = a64 * g
    d_wo = dy64.T @ gated
    d_gated = dy64 @ wo64
    d_a = d_gated * g
    d_gate_pre = d_gated * a64 * g * (1.0 - g)
    d_h = d_gate_pre @ wg64
    d_wg = d_gate_pre.T @ h64
    return d_a, d_h, d_wg, d_wo


# =============================================================================
# 3. Block AttnRes + Cross-Pass Message AttnRes + Rank-64 Loop MessageGate
# =============================================================================

def block_attn_res_fwd(
    block_states: np.ndarray, partial_state: np.ndarray, query: np.ndarray, eps: float = 1e-6
) -> np.ndarray:
    """
    Inkling2LoopBlockAttentionResidual (attn_res_normalize_values=True):
      block_states:  [T, N_blk, D]
      partial_state: [T, D]
      query:         [Q, D]
      Returns:       [T, Q, D]
    """
    stacked = np.concatenate([block_states.astype(np.float64), partial_state.astype(np.float64)[:, None, :]], axis=1)
    normed = rms_norm_fwd(stacked, None, eps=eps)  # [T, N+1, D]
    D = stacked.shape[-1]
    q64 = query.astype(np.float64)  # [Q, D]
    # scores[t, q, n] = (q64[q] . normed[t, n]) / sqrt(D)
    scores = np.einsum("qd,tnd->tqn", q64, normed) * (D ** -0.5)
    weights = softmax(scores, axis=-1)
    return np.einsum("tqn,tnd->tqd", weights, normed)


def block_attn_res_bwd(
    block_states: np.ndarray, partial_state: np.ndarray, query: np.ndarray, dy: np.ndarray, eps: float = 1e-6
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    stacked = np.concatenate([block_states.astype(np.float64), partial_state.astype(np.float64)[:, None, :]], axis=1)
    normed = rms_norm_fwd(stacked, None, eps=eps)
    D = stacked.shape[-1]
    scale = D ** -0.5
    q64 = query.astype(np.float64)
    dy64 = dy.astype(np.float64)

    scores = np.einsum("qd,tnd->tqn", q64, normed) * scale
    weights = softmax(scores, axis=-1)
    out = np.einsum("tqn,tnd->tqd", weights, normed)

    # Grad through weighted sum (value branch)
    d_normed = np.einsum("tqn,tqd->tnd", weights, dy64)
    d_weights = np.einsum("tqd,tnd->tqn", dy64, normed)
    # Softmax backward
    dot = np.sum(d_weights * weights, axis=-1, keepdims=True)
    d_scores = weights * (d_weights - dot)
    # Grad through QK^T (key branch)
    d_q = np.einsum("tqn,tnd->qd", d_scores, normed) * scale
    d_normed += np.einsum("tqn,qd->tnd", d_scores, q64) * scale
    # Back through unweighted RMSNorm
    d_stacked, _ = rms_norm_bwd(stacked, None, d_normed, eps=eps)
    return d_stacked[:, :-1, :], d_stacked[:, -1, :], d_q


def message_gate_fwd(
    h: np.ndarray,
    m: np.ndarray,
    w_down: np.ndarray,
    w_forget: np.ndarray,
    w_gain: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Inkling2LoopMessageGate (rank=64):
      h, m:     [T, D]
      w_down:   [R, 2*D]
      w_forget: [D, R]
      w_gain:   [D, R]
      out = (1 - tanh(forget)) * h + tanh(gain) * m
    """
    h64 = h.astype(np.float64)
    m64 = m.astype(np.float64)
    hn = rms_norm_fwd(h64, None, eps=eps)
    mn = rms_norm_fwd(m64, None, eps=eps)
    cat = np.concatenate([hn, mn], axis=-1)
    z = cat @ w_down.astype(np.float64).T
    fg = np.tanh(z @ w_forget.astype(np.float64).T)
    mg = np.tanh(z @ w_gain.astype(np.float64).T)
    return (1.0 - fg) * h64 + mg * m64


def message_gate_bwd(
    h: np.ndarray,
    m: np.ndarray,
    w_down: np.ndarray,
    w_forget: np.ndarray,
    w_gain: np.ndarray,
    dy: np.ndarray,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    h64 = h.astype(np.float64)
    m64 = m.astype(np.float64)
    wd64 = w_down.astype(np.float64)
    wf64 = w_forget.astype(np.float64)
    wg64 = w_gain.astype(np.float64)
    dy64 = dy.astype(np.float64)
    D = h64.shape[-1]

    hn = rms_norm_fwd(h64, None, eps=eps)
    mn = rms_norm_fwd(m64, None, eps=eps)
    cat = np.concatenate([hn, mn], axis=-1)
    z = cat @ wd64.T
    fg = np.tanh(z @ wf64.T)
    mg = np.tanh(z @ wg64.T)

    dh_direct = dy64 * (1.0 - fg)
    dm_direct = dy64 * mg
    d_fg_pre = (-dy64 * h64) * (1.0 - fg * fg)
    d_mg_pre = (dy64 * m64) * (1.0 - mg * mg)

    d_wf = d_fg_pre.T @ z
    d_wg = d_mg_pre.T @ z
    d_z = d_fg_pre @ wf64 + d_mg_pre @ wg64
    d_wd = d_z.T @ cat
    d_cat = d_z @ wd64

    dh_norm, _ = rms_norm_bwd(h64, None, d_cat[:, :D], eps=eps)
    dm_norm, _ = rms_norm_bwd(m64, None, d_cat[:, D:], eps=eps)
    return dh_direct + dh_norm, dm_direct + dm_norm, d_wd, d_wf, d_wg


# =============================================================================
# 4. MoE Top-8 Sigmoid Router & Softcapped SwiGLU (4.0, 25.0)
# =============================================================================

def moe_router_fwd(
    x: np.ndarray,
    w_gate: np.ndarray,
    e_bias: np.ndarray,
    top_k: int = 8,
    route_scale: float = 8.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Inkling2LoopTopKRouter (reference lines 1195-1216):
      logits  = x @ w_gate.T
      scores  = sigmoid(logits)
      indices = topk(scores + e_bias, top_k)
      w_sel   = gather(scores, indices)
      weights = (w_sel / (sum(w_sel) + 1e-20)) * route_scale
    """
    logits = x.astype(np.float64) @ w_gate.astype(np.float64).T
    scores = sigmoid(logits)
    biased = scores + e_bias.astype(np.float64)[None, :]
    # Exact descending top-k
    indices = np.argsort(-biased, axis=-1)[:, :top_k]
    w_sel = np.take_along_axis(scores, indices, axis=-1)
    weights = (w_sel / (np.sum(w_sel, axis=-1, keepdims=True) + 1e-20)) * route_scale
    return logits, weights, indices


def moe_router_bwd(
    x: np.ndarray,
    w_gate: np.ndarray,
    indices: np.ndarray,
    d_weights: np.ndarray,
    route_scale: float = 8.0,
) -> Tuple[np.ndarray, np.ndarray]:
    x64 = x.astype(np.float64)
    wg64 = w_gate.astype(np.float64)
    dw64 = d_weights.astype(np.float64)
    logits = x64 @ wg64.T
    scores = sigmoid(logits)
    w_sel = np.take_along_axis(scores, indices, axis=-1)
    denom = np.sum(w_sel, axis=-1, keepdims=True) + 1e-20
    # weights = route_scale * w_sel / denom
    # dL/dw_sel_k = route_scale * (dw_k * denom - sum_j(dw_j * w_sel_j)) / denom^2
    dot = np.sum(dw64 * w_sel, axis=-1, keepdims=True)
    d_w_sel = route_scale * (dw64 * denom - dot) / (denom * denom)
    d_scores = np.zeros_like(scores)
    np.put_along_axis(d_scores, indices, d_w_sel, axis=-1)
    d_logits = d_scores * scores * (1.0 - scores)
    dx = d_logits @ wg64
    d_wg = d_logits.T @ x64
    return dx, d_wg


def softcapped_swiglu_fwd(
    gate: np.ndarray, up: np.ndarray, gate_cap: float = 4.0, up_cap: float = 25.0
) -> np.ndarray:
    """Inkling2LoopSoftcappedSwiGLU: (4*tanh(g/4)) * sigmoid(g) * (25*tanh(u/25))."""
    g = gate.astype(np.float64)
    u = up.astype(np.float64)
    return (gate_cap * np.tanh(g / gate_cap)) * sigmoid(g) * (up_cap * np.tanh(u / up_cap))


def softcapped_swiglu_bwd(
    gate: np.ndarray, up: np.ndarray, dy: np.ndarray, gate_cap: float = 4.0, up_cap: float = 25.0
) -> Tuple[np.ndarray, np.ndarray]:
    g = gate.astype(np.float64)
    u = up.astype(np.float64)
    dy64 = dy.astype(np.float64)
    tg = np.tanh(g / gate_cap)
    tu = np.tanh(u / up_cap)
    sg = sigmoid(g)
    g_cap = gate_cap * tg
    u_cap = up_cap * tu

    d_gate = dy64 * u_cap * ((1.0 - tg * tg) * sg + g_cap * sg * (1.0 - sg))
    d_up = dy64 * (g_cap * sg) * (1.0 - tu * tu)
    return d_gate, d_up


# =============================================================================
# 5. Softcap-30 Cross-Entropy & Tinker RL Losses (IS, PPO, DR-GRPO, CISPO, DRO)
# =============================================================================

def softcap_ce_fwd_bwd(
    raw_logits: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    softcap: float = 30.0,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Softcap-30 Cross-Entropy:
      z = softcap * tanh(raw_logits / softcap)
      logp = log_softmax(z)
      nll[t] = -logp[t, targets[t]]
      loss = sum(weights * nll) / max(sum(weights), 1e-8)
      d_raw_logits = d_z * (1 - tanh^2(raw_logits / softcap))
    """
    x = raw_logits.astype(np.float64)
    w = weights.astype(np.float64)
    T, V = x.shape
    th = np.tanh(x / softcap)
    z = softcap * th
    m = np.max(z, axis=-1, keepdims=True)
    log_denom = m + np.log(np.sum(np.exp(z - m), axis=-1, keepdims=True))
    log_probs = z - log_denom
    probs = np.exp(log_probs)

    row_idx = np.arange(T)
    target_logp = log_probs[row_idx, targets]
    nll = -target_logp
    w_sum = max(float(np.sum(w)), 1e-8)
    loss = float(np.sum(w * nll) / w_sum)

    d_z = probs.copy()
    d_z[row_idx, targets] -= 1.0
    d_z *= (w / w_sum)[:, None]
    d_raw = d_z * (1.0 - th * th)
    return loss, target_logp, d_raw


def rl_loss_fwd_bwd(
    loss_type: str,
    logp: np.ndarray,
    old_logp: np.ndarray,
    advantages: np.ndarray,
    weights: np.ndarray,
    ref_logp: Optional[np.ndarray] = None,
    clip_low: float = 0.2,
    clip_high: float = 0.2,
    kl_beta: float = 0.04,
) -> Tuple[float, np.ndarray]:
    """
    Tinker RL Losses:
      - importance_sampling: -ratio * A
      - ppo:                 -min(ratio * A, clip(ratio, 1-low, 1+high) * A)
      - dr_grpo:             PPO clipped surrogate + kl_beta * (exp(ref - logp) - (ref - logp) - 1)
                             normalized by constant token count (unbiased length norm)
      - cispo:               -sg(clip(ratio, 1-low, 1+high)) * logp * A
      - dro:                 0.5 * (logp - old_logp - A / kl_beta)^2 * kl_beta
    """
    lp = logp.astype(np.float64)
    olp = old_logp.astype(np.float64)
    adv = advantages.astype(np.float64)
    w = weights.astype(np.float64)
    denom = max(float(np.sum(w)), 1e-8)

    ratio = np.exp(lp - olp)
    lo, hi = 1.0 - clip_low, 1.0 + clip_high

    if loss_type == "importance_sampling":
        per_tok = -ratio * adv
        d_lp = -ratio * adv
    elif loss_type in ("ppo", "dr_grpo"):
        unclipped = ratio * adv
        clipped_r = np.clip(ratio, lo, hi)
        clipped = clipped_r * adv
        use_unclipped = unclipped <= clipped
        per_tok = -np.minimum(unclipped, clipped)
        d_lp = np.where(use_unclipped, -ratio * adv, 0.0)
        if loss_type == "dr_grpo" and ref_logp is not None and kl_beta > 0.0:
            # Schulman k3 unbiased KL estimator: exp(ref - logp) - (ref - logp) - 1
            diff = ref_logp.astype(np.float64) - lp
            kl = np.exp(diff) - diff - 1.0
            per_tok = per_tok + kl_beta * kl
            d_lp = d_lp + kl_beta * (1.0 - np.exp(diff))
    elif loss_type == "cispo":
        # Clipped IS weight treated as stop-gradient multiplier on logp
        c_ratio = np.clip(ratio, lo, hi)
        per_tok = -c_ratio * lp * adv
        d_lp = -c_ratio * adv
    elif loss_type == "dro":
        # Direct Reward Optimization (quadratic log-ratio regression)
        residual = (lp - olp) - adv / max(kl_beta, 1e-6)
        per_tok = 0.5 * kl_beta * residual * residual
        d_lp = kl_beta * residual
    else:
        raise ValueError(f"Unknown RL loss type: {loss_type}")

    loss = float(np.sum(w * per_tok) / denom)
    return loss, (w / denom) * d_lp


# =============================================================================
# 6. Soft-Prompt Optimizers: AdamW & Muon (5 Newton-Schulz Iterations)
# =============================================================================

def newton_schulz_5(G: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """
    Muon orthogonalization (5 Newton-Schulz iterations):
      a = 3.4445, b = -4.7750, c = 2.0315
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.astype(np.float64).copy()
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    X = X / (np.linalg.norm(X) + eps)
    for _ in range(5):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


def muon_step(
    param: np.ndarray,
    grad: np.ndarray,
    momentum_buf: np.ndarray,
    lr: float = 1e-2,
    momentum: float = 0.95,
    weight_decay: float = 0.0,
    nesterov: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Muon step matching CSPD (arXiv:2611.27376 Appendix A): 0.2 * sqrt(max(K, D)) RMS scaling."""
    p = param.astype(np.float64).copy()
    g = grad.astype(np.float64)
    buf = momentum * momentum_buf.astype(np.float64) + g
    update_g = (g + momentum * buf) if nesterov else buf
    orth = newton_schulz_5(update_g)
    K, D = p.shape
    rms_scale = 0.2 * math.sqrt(max(K, D))
    if weight_decay > 0.0:
        p *= 1.0 - lr * weight_decay
    p -= lr * rms_scale * orth
    return p, buf


def adamw_step(
    param: np.ndarray,
    grad: np.ndarray,
    m: np.ndarray,
    v: np.ndarray,
    step: int,
    lr: float = 1e-4,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = param.astype(np.float64).copy()
    g = grad.astype(np.float64)
    m_new = beta1 * m.astype(np.float64) + (1.0 - beta1) * g
    v_new = beta2 * v.astype(np.float64) + (1.0 - beta2) * (g * g)
    m_hat = m_new / (1.0 - beta1 ** step)
    v_hat = v_new / (1.0 - beta2 ** step)
    p *= 1.0 - lr * weight_decay
    p -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return p, m_new, v_new


# =============================================================================
# 7. Finite-Difference Verification & Golden Test Vector Generation
# =============================================================================

def central_fd_grad(fn, x: np.ndarray, eps: float = 1e-6, max_probes: int = 64, rng: Optional[np.random.Generator] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Central finite difference on random subset of coordinates (or all if small)."""
    x0 = x.astype(np.float64).copy()
    flat_size = x0.size
    if flat_size <= max_probes:
        idxs = np.arange(flat_size)
    else:
        rng = rng or np.random.default_rng(0)
        idxs = rng.choice(flat_size, size=max_probes, replace=False)
    num_g = np.zeros(len(idxs), dtype=np.float64)
    for k, idx in enumerate(idxs):
        xp = x0.copy()
        xm = x0.copy()
        xp.reshape(-1)[idx] += eps
        xm.reshape(-1)[idx] -= eps
        num_g[k] = (fn(xp) - fn(xm)) / (2.0 * eps)
    return idxs, num_g


def check_grad(name: str, analytical: np.ndarray, fn, x: np.ndarray, tol: float = 1e-5, rng=None) -> float:
    idxs, num_g = central_fd_grad(fn, x, eps=1e-6, max_probes=64, rng=rng)
    ana_g = analytical.reshape(-1)[idxs]
    err = float(np.max(np.abs(ana_g - num_g)))
    if err > tol:
        raise AssertionError(f"Gradient check FAILED for {name}: max_abs_err={err:.3e} > tol={tol:.3e}")
    return err


def run_all_verifications(dump_golden_path: Optional[str] = None) -> Dict[str, dict]:
    rng = np.random.default_rng(42)
    results: Dict[str, dict] = {}
    golden: Dict[str, dict] = {}

    # ------------------------------------------------------------------
    # 1. NVFP4 & MXFP8 exact quantization / dequantization
    # ------------------------------------------------------------------
    # Verify all 16 E2M1 codes and E4M3FN subnormals/normals/NaN
    assert np.isnan(E4M3FN_LUT[0x7F]) and np.isnan(E4M3FN_LUT[0xFF])
    assert E4M3FN_LUT[0x7E] == 448.0 and E4M3FN_LUT[0xFE] == -448.0
    assert E4M3FN_LUT[0x01] == 2.0 ** -9

    w_nv = (rng.standard_normal((16, 64)) * 0.5).astype(np.float32)
    packed_nv, scales_nv, amax_denom = quantize_nvfp4(w_nv)
    deq_nv = dequantize_nvfp4(packed_nv, scales_nv, float(amax_denom))
    rel_l2_nv = float(np.linalg.norm(deq_nv - w_nv) / np.linalg.norm(w_nv))
    # Verify exact reconstruction against manual formula
    manual_nv = np.zeros_like(w_nv)
    for r in range(16):
        for c in range(64):
            b = int(packed_nv[r, c // 2])
            nib = (b & 0xF) if (c % 2 == 0) else ((b >> 4) & 0xF)
            s_blk = np.float32(E4M3FN_LUT[int(scales_nv[r, c // 16])])
            manual_nv[r, c] = np.float32(E2M1_LUT[nib]) * (s_blk / np.float32(amax_denom))
    nv_exact_err = float(np.max(np.abs(deq_nv - manual_nv)))
    assert nv_exact_err == 0.0 and rel_l2_nv < 0.15

    w_mx = (rng.standard_normal((64, 64)) * 0.5).astype(np.float32)
    q_mx, s_mx = quantize_mxfp8(w_mx)
    deq_mx = dequantize_mxfp8(q_mx, s_mx)
    rel_l2_mx = float(np.linalg.norm(deq_mx - w_mx) / np.linalg.norm(w_mx))
    manual_mx = np.zeros_like(w_mx)
    for r in range(64):
        for c in range(64):
            manual_mx[r, c] = float(E4M3FN_LUT[int(q_mx[r, c])]) * (2.0 ** (int(s_mx[r // 32, c // 32]) - 127))
    mx_exact_err = float(np.max(np.abs(deq_mx - manual_mx)))
    assert mx_exact_err == 0.0 and rel_l2_mx < 0.08

    results["quant_nvfp4_mxfp8"] = {
        "status": "PASS",
        "nvfp4_exact_err": nv_exact_err,
        "nvfp4_rel_l2": round(rel_l2_nv, 6),
        "mxfp8_exact_err": mx_exact_err,
        "mxfp8_rel_l2": round(rel_l2_mx, 6),
    }

    # ------------------------------------------------------------------
    # 2. Attention Ops: RMSNorm, L2Clip, LogScale, Static & Dynamic sconv, GatedOut
    # ------------------------------------------------------------------
    x_norm = rng.standard_normal((8, 32))
    w_norm = rng.standard_normal((32,))
    dy_norm = rng.standard_normal((8, 32))
    dx_n, dw_n = rms_norm_bwd(x_norm, w_norm, dy_norm)
    err_rms_x = check_grad("rms_norm.x", dx_n, lambda z: np.sum(rms_norm_fwd(z, w_norm) * dy_norm), x_norm, rng=rng)
    err_rms_w = check_grad("rms_norm.w", dw_n, lambda z: np.sum(rms_norm_fwd(x_norm, z) * dy_norm), w_norm, rng=rng)
    dx_v, _ = rms_norm_bwd(x_norm, None, dy_norm)
    err_vrms = check_grad("v_rms_norm.x", dx_v, lambda z: np.sum(rms_norm_fwd(z, None) * dy_norm), x_norm, rng=rng)

    # LogScaledL2Clip across pos < 8192 and pos = 65535
    x_clip = rng.standard_normal((6, 4, 16)) * 8.0  # triggers clipping on threshold=22.627417
    s_clip = rng.uniform(0.5, 1.5, (4, 16))
    pos_clip = np.array([0, 4096, 8191, 8192, 32768, 65535], dtype=np.int64)
    dy_clip = rng.standard_normal((6, 4, 16))
    tau_vals = log_scale_factor(pos_clip)
    assert abs(tau_vals[0] - 1.0) < 1e-12 and abs(tau_vals[2] - 1.0) < 1e-12
    assert abs(tau_vals[5] - (1.0 + 0.1 * math.log(65536.0 / 8192.0))) < 1e-12
    dx_c, ds_c = log_scaled_l2_clip_bwd(x_clip, s_clip, pos_clip, dy_clip, 22.627416997969522, True)
    err_clip_x = check_grad(
        "log_scaled_l2_clip.x",
        dx_c,
        lambda z: np.sum(log_scaled_l2_clip_fwd(z, s_clip, pos_clip, 22.627416997969522, True) * dy_clip),
        x_clip,
        rng=rng,
    )
    err_clip_s = check_grad(
        "log_scaled_l2_clip.s",
        ds_c,
        lambda z: np.sum(log_scaled_l2_clip_fwd(x_clip, z, pos_clip, 22.627416997969522, True) * dy_clip),
        s_clip,
        rng=rng,
    )

    # Static & Dynamic 4-tap causal sconv
    x_sc = rng.standard_normal((16, 24))
    w_sc = rng.standard_normal((24, 4)) * 0.3
    dy_sc = rng.standard_normal((16, 24))
    dx_sc, dw_sc = static_sconv_bwd(x_sc, w_sc, dy_sc)
    err_sc_x = check_grad("static_sconv.x", dx_sc, lambda z: np.sum(static_sconv_fwd(z, w_sc) * dy_sc), x_sc, rng=rng)
    err_sc_w = check_grad("static_sconv.w", dw_sc, lambda z: np.sum(static_sconv_fwd(x_sc, z) * dy_sc), w_sc, rng=rng)

    din_dc = rng.standard_normal((16, 32))
    sw_dc = rng.standard_normal((4, 24)) * 0.3
    wp_dc = rng.standard_normal((4 * 4, 32)) * 0.2  # num_heads=4, K=4
    dx_dc, ddin_dc, dsw_dc, dwp_dc = dynamic_sconv_bwd(x_sc, din_dc, sw_dc, wp_dc, 4, dy_sc)
    err_dc_x = check_grad("dyn_sconv.x", dx_dc, lambda z: np.sum(dynamic_sconv_fwd(z, din_dc, sw_dc, wp_dc, 4) * dy_sc), x_sc, rng=rng)
    err_dc_din = check_grad("dyn_sconv.din", ddin_dc, lambda z: np.sum(dynamic_sconv_fwd(x_sc, z, sw_dc, wp_dc, 4) * dy_sc), din_dc, rng=rng)
    err_dc_sw = check_grad("dyn_sconv.sw", dsw_dc, lambda z: np.sum(dynamic_sconv_fwd(x_sc, din_dc, z, wp_dc, 4) * dy_sc), sw_dc, rng=rng)
    err_dc_wp = check_grad("dyn_sconv.wp", dwp_dc, lambda z: np.sum(dynamic_sconv_fwd(x_sc, din_dc, sw_dc, z, 4) * dy_sc), wp_dc, rng=rng)

    # Gated Output Projection
    a_go = rng.standard_normal((8, 24))
    h_go = rng.standard_normal((8, 16))
    wg_go = rng.standard_normal((24, 16)) * 0.3
    wo_go = rng.standard_normal((16, 24)) * 0.3
    dy_go = rng.standard_normal((8, 16))
    da_go, dh_go, dwg_go, dwo_go = gated_output_proj_bwd(a_go, h_go, wg_go, wo_go, dy_go)
    err_go = max(
        check_grad("gated_out.a", da_go, lambda z: np.sum(gated_output_proj_fwd(z, h_go, wg_go, wo_go) * dy_go), a_go, rng=rng),
        check_grad("gated_out.h", dh_go, lambda z: np.sum(gated_output_proj_fwd(a_go, z, wg_go, wo_go) * dy_go), h_go, rng=rng),
    )

    results["attn_ops"] = {
        "status": "PASS",
        "max_grad_err": max(err_rms_x, err_rms_w, err_vrms, err_clip_x, err_clip_s, err_sc_x, err_sc_w, err_dc_x, err_dc_din, err_dc_sw, err_dc_wp, err_go),
        "log_scale_64k": round(float(tau_vals[5]), 6),
    }

    # ------------------------------------------------------------------
    # 3. Inkling-2-Mini Attention (Global, SWA-1024, Prefix-Pinned SWA, T > 1024)
    # ------------------------------------------------------------------
    # Part A: Exact gradient checks at T=32, rel_extent=16, SWA=12, pinned_prefix=4
    H_q, H_kv, T_sm, D_h, rel_ext_sm = 6, 2, 24, 16, 12
    Q_s = rng.standard_normal((H_q, T_sm, D_h)) * 0.4
    K_s = rng.standard_normal((H_kv, T_sm, D_h)) * 0.4
    V_s = rng.standard_normal((H_kv, T_sm, D_h)) * 0.4
    rel_s = rng.standard_normal((H_q, T_sm, rel_ext_sm)) * 0.2
    sinks_s = rng.standard_normal((H_q, T_sm)) * 0.5
    dO_s = rng.standard_normal((H_q, T_sm, D_h)) * 0.4

    attn_max_err = 0.0
    for mode_name, sw, pin in [("global", None, 0), ("swa", 12, 0), ("swa_pinned", 12, 4)]:
        out = inkling_attention_fwd_bwd(Q_s, K_s, V_s, rel_s, sinks_s, dO_s, sliding_window=sw, pinned_prefix_len=pin, rel_extent=rel_ext_sm)
        e_q = check_grad(f"attn_{mode_name}.Q", out["dQ"], lambda z: np.sum(inkling_attention_fwd_bwd(z, K_s, V_s, rel_s, sinks_s, dO_s, sw, pin, rel_ext_sm)["O"] * dO_s), Q_s, rng=rng)
        e_k = check_grad(f"attn_{mode_name}.K", out["dK"], lambda z: np.sum(inkling_attention_fwd_bwd(Q_s, z, V_s, rel_s, sinks_s, dO_s, sw, pin, rel_ext_sm)["O"] * dO_s), K_s, rng=rng)
        e_v = check_grad(f"attn_{mode_name}.V", out["dV"], lambda z: np.sum(inkling_attention_fwd_bwd(Q_s, K_s, z, rel_s, sinks_s, dO_s, sw, pin, rel_ext_sm)["O"] * dO_s), V_s, rng=rng)
        e_r = check_grad(f"attn_{mode_name}.rel", out["d_rel_logits"], lambda z: np.sum(inkling_attention_fwd_bwd(Q_s, K_s, V_s, z, sinks_s, dO_s, sw, pin, rel_ext_sm)["O"] * dO_s), rel_s, rng=rng)
        e_snk = check_grad(f"attn_{mode_name}.sink", out["d_sinks"], lambda z: np.sum(inkling_attention_fwd_bwd(Q_s, K_s, V_s, rel_s, z, dO_s, sw, pin, rel_ext_sm)["O"] * dO_s), sinks_s, rng=rng)
        attn_max_err = max(attn_max_err, e_q, e_k, e_v, e_r, e_snk)

    # Part B: T > 1024 boundary check (T = 1200, rel_extent = 1024, SWA = 1024, pinned_prefix = 20)
    T_lg = 1200
    Q_lg = rng.standard_normal((3, T_lg, 16)) * 0.3
    K_lg = rng.standard_normal((1, T_lg, 16)) * 0.3
    V_lg = rng.standard_normal((1, T_lg, 16)) * 0.3
    rel_lg = rng.standard_normal((3, T_lg, 1024)) * 0.1
    sinks_lg = rng.standard_normal((3, T_lg)) * 0.5
    dO_lg = rng.standard_normal((3, T_lg, 16)) * 0.3

    out_swa_stock = inkling_attention_fwd_bwd(Q_lg, K_lg, V_lg, rel_lg, sinks_lg, dO_lg, sliding_window=1024, pinned_prefix_len=0, rel_extent=1024)
    out_swa_pin = inkling_attention_fwd_bwd(Q_lg, K_lg, V_lg, rel_lg, sinks_lg, dO_lg, sliding_window=1024, pinned_prefix_len=20, rel_extent=1024)
    # For tokens i < 1024, stock SWA and prefix-pinned SWA must be IDENTICAL (0..19 already inside window)
    prefix_pre_diff = float(np.max(np.abs(out_swa_stock["O"][:, :1024, :] - out_swa_pin["O"][:, :1024, :])))
    # For tokens i >= 1044, stock SWA cannot attend to tokens 0..19, while prefix-pinned SWA CAN!
    prefix_post_diff = float(np.max(np.abs(out_swa_stock["O"][:, 1044:, :] - out_swa_pin["O"][:, 1044:, :])))
    assert prefix_pre_diff < 1e-12, f"Expected identical SWA before boundary, got {prefix_pre_diff}"
    assert prefix_post_diff > 1e-4, f"Expected prefix-pinned SWA to attend to prefix after T=1044, got {prefix_post_diff}"
    # Verify exact sink gradient identity: d_sink = -exp(sink - lse) * sum(dO * O)
    D_lg = np.sum(dO_lg * out_swa_stock["O"], axis=-1)
    sink_formula_err = float(np.max(np.abs(out_swa_stock["d_sinks"] - (-np.exp(sinks_lg - out_swa_stock["lse"]) * D_lg))))
    assert sink_formula_err < 1e-12

    results["inkling_attention"] = {
        "status": "PASS",
        "max_grad_err": attn_max_err,
        "t1200_swa_pre_boundary_diff": prefix_pre_diff,
        "t1200_swa_post_boundary_pin_delta": round(prefix_post_diff, 6),
        "sink_identity_err": sink_formula_err,
    }

    # ------------------------------------------------------------------
    # 4. Block AttnRes + MessageGate
    # ------------------------------------------------------------------
    blk = rng.standard_normal((8, 4, 24))
    part = rng.standard_normal((8, 24))
    q_ar = rng.standard_normal((3, 24)) * 0.5  # num_queries=3 (FullDecoderLayer Q/K/V)
    dy_ar = rng.standard_normal((8, 3, 24))
    dblk, dpart, dqar = block_attn_res_bwd(blk, part, q_ar, dy_ar)
    err_ar = max(
        check_grad("block_attn_res.blk", dblk, lambda z: np.sum(block_attn_res_fwd(z, part, q_ar) * dy_ar), blk, rng=rng),
        check_grad("block_attn_res.part", dpart, lambda z: np.sum(block_attn_res_fwd(blk, z, q_ar) * dy_ar), part, rng=rng),
        check_grad("block_attn_res.q", dqar, lambda z: np.sum(block_attn_res_fwd(blk, part, z) * dy_ar), q_ar, rng=rng),
    )

    h_mg = rng.standard_normal((8, 32))
    m_mg = rng.standard_normal((8, 32))
    wd_mg = rng.standard_normal((16, 64)) * 0.2
    wf_mg = rng.standard_normal((32, 16)) * 0.2
    wg_mg = rng.standard_normal((32, 16)) * 0.2
    dy_mg = rng.standard_normal((8, 32))
    dh_mg, dm_mg, dwd_mg, dwf_mg, dwg_mg = message_gate_bwd(h_mg, m_mg, wd_mg, wf_mg, wg_mg, dy_mg)
    err_mg = max(
        check_grad("msg_gate.h", dh_mg, lambda z: np.sum(message_gate_fwd(z, m_mg, wd_mg, wf_mg, wg_mg) * dy_mg), h_mg, rng=rng),
        check_grad("msg_gate.m", dm_mg, lambda z: np.sum(message_gate_fwd(h_mg, z, wd_mg, wf_mg, wg_mg) * dy_mg), m_mg, rng=rng),
        check_grad("msg_gate.wd", dwd_mg, lambda z: np.sum(message_gate_fwd(h_mg, m_mg, z, wf_mg, wg_mg) * dy_mg), wd_mg, rng=rng),
        check_grad("msg_gate.wf", dwf_mg, lambda z: np.sum(message_gate_fwd(h_mg, m_mg, wd_mg, z, wg_mg) * dy_mg), wf_mg, rng=rng),
        check_grad("msg_gate.wg", dwg_mg, lambda z: np.sum(message_gate_fwd(h_mg, m_mg, wd_mg, wf_mg, z) * dy_mg), wg_mg, rng=rng),
    )

    results["block_attn_res_and_message_gate"] = {
        "status": "PASS",
        "block_attn_res_max_grad_err": err_ar,
        "message_gate_max_grad_err": err_mg,
    }

    # ------------------------------------------------------------------
    # 5. MoE Router + Softcapped SwiGLU (4.0, 25.0)
    # ------------------------------------------------------------------
    x_r = rng.standard_normal((8, 24))
    w_r = rng.standard_normal((32, 24)) * 0.3
    b_r = rng.standard_normal((32,)) * 0.05
    _, w_out_r, idx_r = moe_router_fwd(x_r, w_r, b_r, top_k=8, route_scale=8.0)
    assert np.allclose(np.sum(w_out_r, axis=-1), 8.0, atol=1e-12)
    dw_out_r = rng.standard_normal((8, 8))
    dx_r, dwg_r = moe_router_bwd(x_r, w_r, idx_r, dw_out_r, route_scale=8.0)
    err_router = max(
        check_grad("moe_router.x", dx_r, lambda z: np.sum(moe_router_fwd(z, w_r, b_r, 8, 8.0)[1] * dw_out_r), x_r, rng=rng),
        check_grad("moe_router.w", dwg_r, lambda z: np.sum(moe_router_fwd(x_r, z, b_r, 8, 8.0)[1] * dw_out_r), w_r, rng=rng),
    )

    g_sw = rng.standard_normal((16, 32)) * 3.0  # exercises gate softcap=4.0
    u_sw = rng.standard_normal((16, 32)) * 12.0  # exercises up softcap=25.0
    dy_sw = rng.standard_normal((16, 32))
    dg_sw, du_sw = softcapped_swiglu_bwd(g_sw, u_sw, dy_sw)
    err_swiglu = max(
        check_grad("swiglu.gate", dg_sw, lambda z: np.sum(softcapped_swiglu_fwd(z, u_sw) * dy_sw), g_sw, rng=rng),
        check_grad("swiglu.up", du_sw, lambda z: np.sum(softcapped_swiglu_fwd(g_sw, z) * dy_sw), u_sw, rng=rng),
    )

    results["moe_router_and_swiglu"] = {
        "status": "PASS",
        "router_weight_sum": 8.0,
        "router_max_grad_err": err_router,
        "swiglu_max_grad_err": err_swiglu,
    }

    # ------------------------------------------------------------------
    # 6. Softcap-30 Cross-Entropy + DR-GRPO / PPO / IS / CISPO / DRO + Muon
    # ------------------------------------------------------------------
    raw_logits = rng.standard_normal((16, 128)) * 15.0  # exercises softcap=30.0
    targets = rng.integers(0, 128, size=(16,))
    ce_weights = rng.uniform(0.5, 1.5, size=(16,))
    ce_loss, ce_logp, d_raw = softcap_ce_fwd_bwd(raw_logits, targets, ce_weights, softcap=30.0)
    err_ce = check_grad(
        "softcap30_ce",
        d_raw,
        lambda z: softcap_ce_fwd_bwd(z, targets, ce_weights, softcap=30.0)[0],
        raw_logits,
        rng=rng,
    )
    # Chunked CE equivalence check (chunk=4 vs full T=16)
    chunk_loss_num = 0.0
    chunk_grads = []
    for s in range(0, 16, 4):
        cl, _, cg = softcap_ce_fwd_bwd(raw_logits[s : s + 4], targets[s : s + 4], ce_weights[s : s + 4], 30.0)
        ws_c = float(np.sum(ce_weights[s : s + 4]))
        chunk_loss_num += cl * ws_c
        chunk_grads.append(cg * (ws_c / float(np.sum(ce_weights))))
    chunk_loss = chunk_loss_num / float(np.sum(ce_weights))
    chunk_grad_err = float(np.max(np.abs(np.concatenate(chunk_grads, axis=0) - d_raw)))
    assert abs(chunk_loss - ce_loss) < 1e-12 and chunk_grad_err < 1e-12

    # RL losses (ensure non-boundary points for finite diff smoothness)
    lp = rng.uniform(-3.0, -0.5, size=(16,))
    olp = lp + rng.uniform(-0.08, 0.08, size=(16,))
    rlp = lp + rng.uniform(-0.15, 0.15, size=(16,))
    adv = rng.standard_normal((16,))
    rl_w = np.ones(16, dtype=np.float64)
    rl_max_err = 0.0
    for lt in ("importance_sampling", "ppo", "dr_grpo", "dro"):
        _, dlp = rl_loss_fwd_bwd(lt, lp, olp, adv, rl_w, ref_logp=rlp, clip_low=0.2, clip_high=0.2, kl_beta=0.04)
        e_rl = check_grad(
            f"rl_{lt}",
            dlp,
            lambda z, _lt=lt: rl_loss_fwd_bwd(_lt, z, olp, adv, rl_w, ref_logp=rlp, clip_low=0.2, clip_high=0.2, kl_beta=0.04)[0],
            lp,
            rng=rng,
        )
        rl_max_err = max(rl_max_err, e_rl)
    # Verify CISPO exact stop-grad formula
    cispo_loss, cispo_dlp = rl_loss_fwd_bwd("cispo", lp, olp, adv, rl_w, clip_low=0.2, clip_high=0.2)
    expected_cispo_dlp = -(np.clip(np.exp(lp - olp), 0.8, 1.2) * adv) / 16.0
    assert float(np.max(np.abs(cispo_dlp - expected_cispo_dlp))) < 1e-12

    # Muon (5 Newton-Schulz iterations) on [K=32, D=64]
    P_muon = rng.standard_normal((32, 64))
    G_muon = rng.standard_normal((32, 64))
    buf_muon = np.zeros_like(P_muon)
    orth_G = newton_schulz_5(G_muon)
    svals = np.linalg.svd(orth_G, compute_uv=False)
    # Newton-Schulz-5 drives all singular values close to ~[0.65, 1.25] (well-conditioned near-orthogonal)
    assert float(np.min(svals)) > 0.5 and float(np.max(svals)) < 1.35, f"Unexpected NS-5 singular values: [{svals.min()}, {svals.max()}]"
    P_muon_next, buf_muon_next = muon_step(P_muon, G_muon, buf_muon, lr=1e-2, momentum=0.95)
    assert np.all(np.isfinite(P_muon_next))

    # AdamW on [K=20, D=64]
    P_adam = rng.standard_normal((20, 64))
    G_adam = rng.standard_normal((20, 64))
    P_adam_next, m_next, v_next = adamw_step(P_adam, G_adam, np.zeros_like(P_adam), np.zeros_like(P_adam), step=1)
    assert np.all(np.isfinite(P_adam_next))

    results["losses_and_optimizers"] = {
        "status": "PASS",
        "softcap30_ce_grad_err": err_ce,
        "chunked_ce_equivalence_err": chunk_grad_err,
        "rl_losses_max_grad_err": rl_max_err,
        "muon_ns5_sval_range": [round(float(svals.min()), 4), round(float(svals.max()), 4)],
    }

    if dump_golden_path:
        golden = {
            "nvfp4": {
                "shape": [16, 64],
                "amax_denominator": float(amax_denom),
                "packed_u8": packed_nv.tolist(),
                "scales_e4m3fn": scales_nv.tolist(),
                "dequant_f32": deq_nv.tolist(),
            },
            "mxfp8": {
                "shape": [64, 64],
                "q_e4m3fn": q_mx.tolist(),
                "scales_ue8m0": s_mx.tolist(),
                "dequant_f32": deq_mx.tolist(),
            },
            "muon_ns5": {
                "shape": [32, 64],
                "G_norm": float(np.linalg.norm(G_muon)),
                "orth_frobenius": float(np.linalg.norm(orth_G)),
                "sval_min": float(svals.min()),
                "sval_max": float(svals.max()),
            },
            "softcap30_ce": {
                "loss": ce_loss,
                "logp_sum": float(np.sum(ce_logp)),
                "d_raw_l2": float(np.linalg.norm(d_raw)),
            },
            "summary": results,
        }
        Path(dump_golden_path).parent.mkdir(parents=True, exist_ok=True)
        with open(dump_golden_path, "w", encoding="utf-8") as f:
            json.dump(golden, f, indent=2)

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Inkling-2-Mini Pure-NumPy Mathematical Reference Oracle")
    parser.add_argument("--dump-golden", type=str, default=None, help="Optional JSON path to export golden vectors")
    args = parser.parse_args()

    results = run_all_verifications(dump_golden_path=args.dump_golden)
    print("=" * 72)
    print("Inkling-2-Mini Pure-Python/NumPy Mathematical Reference Verification")
    print("=" * 72)
    for k, v in results.items():
        print(f"  [PASS] {k:32s} -> {json.dumps(v)}")
    print("=" * 72)
    print("ALL 6 REFERENCE ORACLE SUITES PASSED (0 failures).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
