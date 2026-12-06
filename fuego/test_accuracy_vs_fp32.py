"""Exact numerical accuracy test: Fuego CUDA __dp4a 4-bit vs PyTorch FP32 reference across all LFM2.5 layer types."""
import ctypes
import os
import shutil
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quantizer import quantize_q4_dp4a


def rms_norm_fp32(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()


def rope_fp32(q: torch.Tensor, k: torch.Tensor, pos: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    # q: [Hq, D], k: [Hk, D]
    D = q.shape[-1]
    half = D // 2
    pair_idx = torch.arange(half, dtype=torch.float32)
    freqs = theta ** (-2.0 * pair_idx / D)
    angles = pos * freqs
    cos = torch.cos(angles)
    sin = torch.sin(angles)

    def rot(t: torch.Tensor) -> torch.Tensor:
        t0, t1 = t[..., :half], t[..., half:]
        return torch.cat([t0 * cos - t1 * sin, t1 * cos + t0 * sin], dim=-1)

    return rot(q), rot(k)


def main():
    torch.manual_seed(1234)
    np.random.seed(1234)

    H, V, L, D_dense, D_moe, E = 2048, 2048, 4, 256, 256, 8
    n_heads, n_kv, head_dim = 32, 8, 64
    layer_types = [0, 1, 0, 1]  # conv, attn, conv(moe), attn(moe)
    eps, theta, scaling = 1e-5, 10000000.0, 1.0

    # Generate realistic weights
    embed_w = torch.randn(V, H) * 0.02
    final_nw = torch.ones(H) + torch.randn(H) * 0.05

    weights = []
    for i in range(L):
        lw = {
            "op_norm": torch.ones(H) + torch.randn(H) * 0.05,
            "ffn_norm": torch.ones(H) + torch.randn(H) * 0.05,
        }
        if layer_types[i] == 0:
            lw["in_proj"] = torch.randn(3 * H, H) * 0.02
            lw["conv_w"] = torch.randn(H, 3) * 0.1
            lw["out_proj"] = torch.randn(H, H) * 0.02
        else:
            lw["q_proj"] = torch.randn(H, H) * 0.02
            lw["k_proj"] = torch.randn(n_kv * head_dim, H) * 0.02
            lw["v_proj"] = torch.randn(n_kv * head_dim, H) * 0.02
            lw["out_proj"] = torch.randn(H, H) * 0.02
            lw["q_norm"] = torch.ones(head_dim) + torch.randn(head_dim) * 0.05
            lw["k_norm"] = torch.ones(head_dim) + torch.randn(head_dim) * 0.05
        if i < 2:
            lw["w1"] = torch.randn(D_dense, H) * 0.02
            lw["w2"] = torch.randn(H, D_dense) * 0.02
            lw["w3"] = torch.randn(D_dense, H) * 0.02
        else:
            lw["gate"] = torch.randn(E, H) * 0.05
            lw["bias"] = torch.randn(E) * 0.02
            lw["experts"] = [
                (torch.randn(D_moe, H) * 0.02, torch.randn(H, D_moe) * 0.02, torch.randn(D_moe, H) * 0.02)
                for _ in range(E)
            ]
        weights.append(lw)

    # Write Fuego Q4 store
    tmp = Path(tempfile.mkdtemp(prefix="fuego_fp32_acc_"))
    try:
        with (tmp / "core_q4.bin").open("wb") as bf:
            lt_pad = layer_types + [0] * (64 - L)
            bf.write(struct.pack("<10i3f64i", 0x4C464D34, H, V, L, 2, D_dense, D_moe, E, n_heads, n_kv, eps, theta, scaling, *lt_pad))
            pb, sb = quantize_q4_dp4a(embed_w)
            bf.write(pb); bf.write(sb)
            bf.write(final_nw.to(torch.float16).numpy().tobytes())
            for i in range(L):
                lw = weights[i]
                bf.write(lw["op_norm"].to(torch.float16).numpy().tobytes())
                bf.write(lw["ffn_norm"].to(torch.float16).numpy().tobytes())
                if layer_types[i] == 0:
                    for k in ("in_proj",):
                        pb, sb = quantize_q4_dp4a(lw[k]); bf.write(pb); bf.write(sb)
                    bf.write(lw["conv_w"].to(torch.float16).numpy().tobytes())
                    pb, sb = quantize_q4_dp4a(lw["out_proj"]); bf.write(pb); bf.write(sb)
                else:
                    for k in ("q_proj", "k_proj", "v_proj", "out_proj"):
                        pb, sb = quantize_q4_dp4a(lw[k]); bf.write(pb); bf.write(sb)
                    bf.write(lw["q_norm"].to(torch.float16).numpy().tobytes())
                    bf.write(lw["k_norm"].to(torch.float16).numpy().tobytes())
                if i < 2:
                    for k in ("w1", "w2", "w3"):
                        pb, sb = quantize_q4_dp4a(lw[k]); bf.write(pb); bf.write(sb)
                else:
                    bf.write(lw["gate"].to(torch.float16).numpy().tobytes())
                    bf.write(lw["bias"].to(torch.float32).numpy().tobytes())

        exp_dir = tmp / "experts_q4"; exp_dir.mkdir()
        for i in range(2, L):
            with (exp_dir / f"layer_{i:02d}.bin").open("wb") as bf:
                for e in range(E):
                    for w_t in weights[i]["experts"][e]:
                        pb, sb = quantize_q4_dp4a(w_t); bf.write(pb); bf.write(sb)

        # Load Fuego DLL
        cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin"
        if os.path.isdir(cuda_bin):
            os.add_dll_directory(cuda_bin)
        lib = ctypes.CDLL(str(Path(__file__).resolve().parent / "fuego_cuda.dll"))
        lib.lfm2_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        lib.lfm2_create.restype = ctypes.c_void_p
        lib.lfm2_forward_token.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.lfm2_forward_token.restype = ctypes.c_int
        lib.lfm2_destroy.argtypes = [ctypes.c_void_p]

        handle = lib.lfm2_create(str(tmp).encode(), 64, 512)
        assert handle

        # Run 5 tokens in BOTH PyTorch FP32 and Fuego CUDA 4-bit!
        tokens = [12, 55, 102, 7, 333]
        conv_states = [torch.zeros(H, 3) if layer_types[i] == 0 else None for i in range(L)]
        k_caches = [[] for _ in range(L)]
        v_caches = [[] for _ in range(L)]
        logits_cuda = np.empty(V, dtype=np.float32)
        lp = logits_cuda.ctypes.data_as(ctypes.c_void_p)

        cos_sims = []
        top1_matches = 0
        for pos, tok in enumerate(tokens):
            # FP32 reference forward
            x = embed_w[tok].clone()
            for i in range(L):
                lw = weights[i]
                h = rms_norm_fp32(x, lw["op_norm"], eps)
                if layer_types[i] == 0:
                    bcx = F.linear(h, lw["in_proj"])
                    b, c, xv = bcx[:H], bcx[H:2*H], bcx[2*H:]
                    st = conv_states[i]
                    st = torch.cat([st[:, 1:], (b * xv).unsqueeze(1)], dim=1)
                    conv_states[i] = st
                    conv_out = (st * lw["conv_w"]).sum(dim=1)
                    x = x + F.linear(c * conv_out, lw["out_proj"])
                else:
                    q = rms_norm_fp32(F.linear(h, lw["q_proj"]).view(n_heads, head_dim), lw["q_norm"], eps)
                    k = rms_norm_fp32(F.linear(h, lw["k_proj"]).view(n_kv, head_dim), lw["k_norm"], eps)
                    v = F.linear(h, lw["v_proj"]).view(n_kv, head_dim)
                    q, k = rope_fp32(q, k, pos, theta)
                    k_caches[i].append(k)
                    v_caches[i].append(v)
                    kt = torch.stack(k_caches[i], dim=0)  # [T, n_kv, D]
                    vt = torch.stack(v_caches[i], dim=0)
                    kt_rep = kt.repeat_interleave(n_heads // n_kv, dim=1)
                    vt_rep = vt.repeat_interleave(n_heads // n_kv, dim=1)
                    scores = torch.einsum("hd,thd->ht", q, kt_rep) / (head_dim ** 0.5)
                    probs = F.softmax(scores, dim=-1)
                    attn_out = torch.einsum("ht,thd->hd", probs, vt_rep).reshape(-1)
                    x = x + F.linear(attn_out, lw["out_proj"])

                h2 = rms_norm_fp32(x, lw["ffn_norm"], eps)
                if i < 2:
                    mid = F.silu(F.linear(h2, lw["w1"])) * F.linear(h2, lw["w3"])
                    x = x + F.linear(mid, lw["w2"])
                else:
                    scores = torch.sigmoid(F.linear(h2, lw["gate"]))
                    topk_idx = torch.topk(scores + lw["bias"], k=4).indices
                    topk_w = scores[topk_idx]
                    topk_w = topk_w / (topk_w.sum() + 1e-20) * scaling
                    for k_slot, eid in enumerate(topk_idx.tolist()):
                        ew1, ew2, ew3 = lw["experts"][eid]
                        mid = F.silu(F.linear(h2, ew1)) * F.linear(h2, ew3)
                        x = x + F.linear(mid, ew2) * topk_w[k_slot]

            logits_fp32 = F.linear(rms_norm_fp32(x, final_nw, eps), embed_w)

            # Fuego CUDA 4-bit forward
            lib.lfm2_forward_token(handle, tok, 1, lp)
            lc = torch.from_numpy(logits_cuda.copy())
            cos = F.cosine_similarity(logits_fp32.unsqueeze(0), lc.unsqueeze(0)).item()
            top1_fp32 = int(torch.argmax(logits_fp32).item())
            top1_cuda = int(torch.argmax(lc).item())
            cos_sims.append(cos)
            if top1_fp32 == top1_cuda:
                top1_matches += 1
            print(f"pos={pos} tok={tok:3d} | cosine_sim_vs_FP32={cos:.5f} | top1 FP32={top1_fp32} CUDA={top1_cuda}")

        print(f"\nMean Cosine Similarity vs FP32: {np.mean(cos_sims):.5f} | Top-1 Match: {top1_matches}/{len(tokens)}")
        lib.lfm2_destroy(handle)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
