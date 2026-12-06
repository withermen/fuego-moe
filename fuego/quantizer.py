"""Fuego Q4_0 (__dp4a-aligned) low-RAM streaming quantizer for LFM2 / LFM2.5 MoE safetensors."""
from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from tqdm import tqdm

GROUP_SIZE = 32
MAGIC = 0x4C464D34  # "LFM4"


class SafetensorsReader:
    """Unified lazy reader for both sharded (`model.safetensors.index.json`) and single (`model.safetensors`) checkpoints."""

    def __init__(self, src_dir: Path):
        self.src_dir = src_dir
        index_path = src_dir / "model.safetensors.index.json"
        single_path = src_dir / "model.safetensors"
        self._handles: dict[str, object] = {}

        if index_path.exists():
            idx = json.loads(index_path.read_text(encoding="utf-8"))
            self.weight_map: dict[str, str] = idx["weight_map"]
            self.keys = list(self.weight_map.keys())
        elif single_path.exists():
            with safe_open(str(single_path), framework="pt", device="cpu") as f:
                self.keys = list(f.keys())
            self.weight_map = {k: "model.safetensors" for k in self.keys}
        else:
            raise FileNotFoundError(f"Safetensors bulunamadi: {src_dir}")

    def get_tensor(self, key: str) -> torch.Tensor:
        fname = self.weight_map[key]
        fh = self._handles.get(fname)
        if fh is None:
            if len(self._handles) >= 3:
                self._handles.pop(next(iter(self._handles)))
            fh = safe_open(str(self.src_dir / fname), framework="pt", device="cpu")
            self._handles[fname] = fh
        return fh.get_tensor(key)

    def close(self):
        self._handles.clear()


@torch.no_grad()
def quantize_q4_dp4a(weight: torch.Tensor) -> tuple[bytes, bytes]:
    """Quantize 2D [out_f, in_f] weight into __dp4a-aligned Q4_0 (8-weight nibble blocks + fp16 scales).

    Each 8 weights [w0..w7] pack into 4 bytes:
      byte j (j=0..3): lo = q[j], hi = q[j+4]  (where q = round(w/scale) + 8 in [1..15]).
    """
    out_f, in_f = weight.shape
    assert in_f % GROUP_SIZE == 0, f"in_f={in_f} must be divisible by {GROUP_SIZE}"
    w = weight.float().view(out_f, in_f // GROUP_SIZE, GROUP_SIZE)
    max_abs = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = max_abs / 7.0
    q = (torch.round(w / scale).clamp(-7, 7).to(torch.int8) + 8).to(torch.uint8)
    # Reshape to [out_f, in_f // 8, 8] -> pack [0..3] in lo nibbles, [4..7] in hi nibbles
    q8 = q.view(out_f, in_f // 8, 8)
    packed = (q8[:, :, :4] & 0x0F) | ((q8[:, :, 4:] & 0x0F) << 4)  # [out_f, in_f // 8, 4]
    p_bytes = packed.contiguous().numpy().tobytes()
    s_bytes = scale.squeeze(-1).to(torch.float16).contiguous().numpy().tobytes()
    return p_bytes, s_bytes


def convert(src_dir: str | Path, dst_dir: str | Path) -> Path:
    """Convert a Hugging Face LFM2/LFM2.5 MoE safetensors folder into a Fuego 4-bit dynamic store."""
    src = Path(src_dir)
    dst = Path(dst_dir)
    experts_dir = dst / "experts_q4"
    experts_dir.mkdir(parents=True, exist_ok=True)

    for fname in (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "special_tokens_map.json",
    ):
        if (src / fname).exists():
            shutil.copy2(src / fname, dst / fname)

    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    H = int(cfg["hidden_size"])
    V = int(cfg["vocab_size"])
    L = int(cfg["num_hidden_layers"])
    D_num_dense = int(cfg["num_dense_layers"])
    D_dense = int(cfg["intermediate_size"])
    D_moe = int(cfg["moe_intermediate_size"])
    E = int(cfg["num_experts"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    norm_eps = float(cfg.get("norm_eps", 1e-5))
    rope_theta = float(cfg.get("rope_parameters", {}).get("rope_theta", cfg.get("rope_theta", 10000000.0)))
    routed_scaling = float(cfg.get("routed_scaling_factor", 1.0))
    raw_types = cfg["layer_types"]
    layer_types = [1 if raw_types[i] == "full_attention" else 0 for i in range(L)] + [0] * (64 - L)

    reader = SafetensorsReader(src)
    try:
        core_path = dst / "core_q4.bin"
        print(f"[Fuego] Writing {core_path} (4-bit core)...")
        with core_path.open("wb") as bf:
            hdr = struct.pack(
                "<10i3f64i",
                MAGIC, H, V, L, D_num_dense, D_dense, D_moe, E, n_heads, n_kv,
                norm_eps, rope_theta, routed_scaling, *layer_types,
            )
            bf.write(hdr)

            # Tied embed_tokens + embedding_norm
            pb, sb = quantize_q4_dp4a(reader.get_tensor("model.embed_tokens.weight"))
            bf.write(pb)
            bf.write(sb)
            bf.write(reader.get_tensor("model.embedding_norm.weight").to(torch.float16).contiguous().numpy().tobytes())

            for i in tqdm(range(L), desc="Core layers"):
                p = f"model.layers.{i}"
                bf.write(reader.get_tensor(f"{p}.operator_norm.weight").to(torch.float16).contiguous().numpy().tobytes())
                bf.write(reader.get_tensor(f"{p}.ffn_norm.weight").to(torch.float16).contiguous().numpy().tobytes())

                if layer_types[i] == 0:
                    for k in (f"{p}.conv.in_proj.weight",):
                        pb, sb = quantize_q4_dp4a(reader.get_tensor(k))
                        bf.write(pb)
                        bf.write(sb)
                    # conv.conv.weight [H, 1, 3] -> [H, 3]
                    cw = reader.get_tensor(f"{p}.conv.conv.weight").squeeze(1).to(torch.float16).contiguous()
                    bf.write(cw.numpy().tobytes())
                    pb, sb = quantize_q4_dp4a(reader.get_tensor(f"{p}.conv.out_proj.weight"))
                    bf.write(pb)
                    bf.write(sb)
                else:
                    for k in (
                        f"{p}.self_attn.q_proj.weight",
                        f"{p}.self_attn.k_proj.weight",
                        f"{p}.self_attn.v_proj.weight",
                        f"{p}.self_attn.out_proj.weight",
                    ):
                        pb, sb = quantize_q4_dp4a(reader.get_tensor(k))
                        bf.write(pb)
                        bf.write(sb)
                    bf.write(reader.get_tensor(f"{p}.self_attn.q_layernorm.weight").to(torch.float16).contiguous().numpy().tobytes())
                    bf.write(reader.get_tensor(f"{p}.self_attn.k_layernorm.weight").to(torch.float16).contiguous().numpy().tobytes())

                if i < D_num_dense:
                    for proj in ("w1", "w2", "w3"):
                        pb, sb = quantize_q4_dp4a(reader.get_tensor(f"{p}.feed_forward.{proj}.weight"))
                        bf.write(pb)
                        bf.write(sb)
                else:
                    gw = reader.get_tensor(f"{p}.feed_forward.gate.weight").to(torch.float16).contiguous()
                    bf.write(gw.numpy().tobytes())
                    if f"{p}.feed_forward.expert_bias" in reader.weight_map:
                        eb = reader.get_tensor(f"{p}.feed_forward.expert_bias").to(torch.float32).contiguous()
                    else:
                        eb = torch.zeros(E, dtype=torch.float32)
                    bf.write(eb.numpy().tobytes())

        print(f"[Fuego] Writing {L - D_num_dense} MoE expert binary files ({E} experts/layer)...")
        for i in tqdm(range(D_num_dense, L), desc="MoE Experts"):
            bin_path = experts_dir / f"layer_{i:02d}.bin"
            with bin_path.open("wb") as bf:
                for exp_idx in range(E):
                    prefix = f"model.layers.{i}.feed_forward.experts.{exp_idx}"
                    for proj in ("w1", "w2", "w3"):
                        pb, sb = quantize_q4_dp4a(reader.get_tensor(f"{prefix}.{proj}.weight"))
                        bf.write(pb)
                        bf.write(sb)
    finally:
        reader.close()

    total_gb = sum(p.stat().st_size for p in dst.rglob("*") if p.is_file()) / 1024**3
    print(f"[Fuego] Conversion complete: {dst} ({total_gb:.2f} GB total)")
    return dst


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Convert HF LFM2/LFM2.5 MoE safetensors to Fuego 4-bit store")
    parser.add_argument("src", help="Source HF safetensors directory")
    parser.add_argument("dst", help="Destination Fuego 4-bit directory")
    args = parser.parse_args()
    convert(args.src, args.dst)
