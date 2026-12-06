"""GGUF v2/v3 Inspector & Qwen4-35B-A3B (qwen4_moe / UD-IQ2_M) Architecture Scaffolding.

Prepares Fuego for Alibaba Qwen4-35B-A3B (Unsloth UD-IQ2_M GGUF):
- 40 Decoder Layers: 30x Gated DeltaNet (linear attention) + 10x Qwen Sparse Attention (QSA)
- 256 Routed Experts/layer (Top-8) + 1 Shared Expert
- PLE (per_layer_token_embd / Engram) offloaded to RAM/mmap
- Built-in MTP (Multi-Token Prediction) head + ViT mmproj Vision support
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GGUF_MAGIC = 0x46554747  # "GGUF" little-endian

GGUF_VALUE_TYPES = {
    0: ("B", 1),   # UINT8
    1: ("b", 1),   # INT8
    2: ("H", 2),   # UINT16
    3: ("h", 2),   # INT16
    4: ("I", 4),   # UINT32
    5: ("i", 4),   # INT32
    6: ("f", 4),   # FLOAT32
    7: ("?", 1),   # BOOL
    8: ("str", 0), # STRING
    9: ("arr", 0), # ARRAY
    10: ("Q", 8),  # UINT64
    11: ("q", 8),  # INT64
    12: ("d", 8),  # FLOAT64
}


@dataclass
class Qwen4Spec:
    arch: str = "qwen4_moe"
    num_layers: int = 40
    hidden_size: int = 2048
    num_experts: int = 256
    num_experts_per_tok: int = 8
    has_shared_expert: bool = True
    deltanet_layers: int = 30
    qsa_layers: int = 10
    has_ple_engram: bool = False
    has_mtp_head: bool = False
    has_vision_mmproj: bool = False


def _read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _read_val(f, vtype: int) -> Any:
    fmt, sz = GGUF_VALUE_TYPES[vtype]
    if fmt == "str":
        return _read_str(f)
    if fmt == "arr":
        elem_type, count = struct.unpack("<IQ", f.read(12))
        if count > 262144:
            # Skip huge metadata arrays safely without blowing memory
            return f"<array[{count}]>"
        return [_read_val(f, elem_type) for _ in range(count)]
    return struct.unpack("<" + fmt, f.read(sz))[0]


def inspect_gguf(gguf_path: str | Path) -> dict[str, Any]:
    """Read GGUF v2/v3 header, metadata KV pairs, and tensor names without loading weights."""
    p = Path(gguf_path)
    with p.open("rb") as f:
        magic, version = struct.unpack("<II", f.read(8))
        if magic != GGUF_MAGIC:
            raise ValueError(f"Gecersiz GGUF dosyasi: {p}")
        tensor_count, kv_count = struct.unpack("<QQ", f.read(16))

        meta: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_str(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            val = _read_val(f, vtype)
            meta[key] = val

        tensors: list[dict[str, Any]] = []
        for _ in range(tensor_count):
            tname = _read_str(f)
            ndims = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{ndims}Q", f.read(8 * ndims)))
            ggml_type, offset = struct.unpack("<IQ", f.read(12))
            tensors.append({"name": tname, "dims": dims, "ggml_type": ggml_type, "offset": offset})

    arch = str(meta.get("general.architecture", "unknown"))
    t_names = [t["name"] for t in tensors]
    spec = Qwen4Spec(
        arch=arch,
        num_layers=int(meta.get(f"{arch}.block_count", 40)),
        hidden_size=int(meta.get(f"{arch}.embedding_length", 2048)),
        num_experts=int(meta.get(f"{arch}.expert_count", 256)),
        num_experts_per_tok=int(meta.get(f"{arch}.expert_used_count", 8)),
        has_ple_engram=any("per_layer_token_embd" in n or "engram" in n for n in t_names),
        has_mtp_head=any("mtp" in n for n in t_names),
        has_vision_mmproj=(p.parent / "mmproj-F16.gguf").exists() or any("vision" in n or "v." in n for n in t_names),
    )
    return {
        "file": str(p),
        "version": version,
        "tensor_count": tensor_count,
        "spec": spec,
        "sample_tensors": t_names[:30],
    }
