"""Fuego VQ4D (2.25-bit 4D Vector Quantization) + Mixed-Precision Compressor for Moondream3.1-9B-A2B.

Compresses Moondream3.1-9B-A2B (~9B total, 24 layers, 64 experts/layer, Top-8) from ~18 GB FP16
down to ~2.76 - 3.25 GB total so 100% of the model resides permanently inside 4 GB VRAM:
- Core (Embed, Attention, 4 Prefix Dense, Router, lm_head): 4-bit Q4_G32 (~302 MB)
- MoE Experts (20 layers x 64 experts, 1024x2048 GeGLU):
  * Top-200 Hot Experts: 4-bit Q4_G32 (~668 MB)
  * Remaining 1,080 Experts: VQ4D 2.25-bit (1 byte per 4 weights + fp16 scale/64 + 2 KB Codebook)
"""
from __future__ import annotations

import numpy as np
from pathlib import Path


def train_vq4d_codebook(weights_sample: np.ndarray, n_centroids: int = 256, iters: int = 20) -> np.ndarray:
    """Train a 256-entry 4D codebook on normalized 4-element weight vectors."""
    w = weights_sample.reshape(-1, 64).astype(np.float32)
    scales = np.maximum(np.max(np.abs(w), axis=1, keepdims=True), 1e-6)
    wn = (w / scales).reshape(-1, 4)

    rng = np.random.default_rng(42)
    if len(wn) > 200_000:
        idx = rng.choice(len(wn), size=200_000, replace=False)
        wn = wn[idx]

    c_idx = rng.choice(len(wn), size=n_centroids, replace=False)
    centroids = wn[c_idx].copy()

    for _ in range(iters):
        # Squared L2 distance: ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x.c
        c_norm = np.sum(centroids * centroids, axis=1)[None, :]
        dots = wn @ centroids.T
        assign = np.argmin(c_norm - 2.0 * dots, axis=1)
        for k in range(n_centroids):
            mask = assign == k
            if np.any(mask):
                centroids[k] = wn[mask].mean(axis=0)
    return centroids.astype(np.float16)


def quantize_vq4d_matrix(w: np.ndarray, centroids_f16: np.ndarray) -> tuple[bytes, bytes]:
    """Quantize a 2D (out_f, in_f) matrix using VQ4D (2.25 bits/weight)."""
    out_f, in_f = w.shape
    assert in_f % 64 == 0
    wg = w.reshape(out_f, in_f // 64, 64).astype(np.float32)
    scales = np.maximum(np.max(np.abs(wg), axis=2, keepdims=True), 1e-6)
    wn = (wg / scales).reshape(-1, 4)

    c = centroids_f16.astype(np.float32)
    c_norm = np.sum(c * c, axis=1)[None, :]
    # Chunked assignment to keep RAM low
    indices = np.empty(len(wn), dtype=np.uint8)
    bs = 131072
    for s in range(0, len(wn), bs):
        chunk = wn[s:s + bs]
        indices[s:s + bs] = np.argmin(c_norm - 2.0 * (chunk @ c.T), axis=1).astype(np.uint8)

    return indices.tobytes(), scales.astype(np.float16).tobytes()


def dequantize_vq4d_matrix(idx_bytes: bytes, scales_bytes: bytes, centroids_f16: np.ndarray, out_f: int, in_f: int) -> np.ndarray:
    """Reconstruct (out_f, in_f) float32 matrix from VQ4D."""
    idx = np.frombuffer(idx_bytes, dtype=np.uint8)
    c = centroids_f16.astype(np.float32)
    wn = c[idx].reshape(out_f, in_f // 64, 64)
    sc = np.frombuffer(scales_bytes, dtype=np.float16).astype(np.float32).reshape(out_f, in_f // 64, 1)
    return (wn * sc).reshape(out_f, in_f)
