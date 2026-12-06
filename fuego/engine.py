"""FuegoEngine: Python wrapper over native CUDA __dp4a 4-bit Dynamic MoE Engine."""
from __future__ import annotations

import ctypes
import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Generator

import numpy as np
from transformers import AutoTokenizer, PreTrainedTokenizerFast


def _detect_gpu_sm() -> str:
    """Detect NVIDIA GPU compute capability (e.g. 'sm_75' for Colab/Kaggle T4)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if out:
            first = out.splitlines()[0].strip().replace(".", "")
            if first.isdigit():
                major = int(first[:-1]) if len(first) > 1 else int(first)
                minor = int(first[-1]) if len(first) > 1 else 0
                if major * 10 + minor < 61:
                    raise RuntimeError(
                        f"Fuego requires NVIDIA GPU sm_61+ (__dp4a), detected sm_{first}. "
                        "On Kaggle, please switch Accelerator from P100 to GPU T4 x2."
                    )
                return f"sm_{first}"
    except RuntimeError:
        raise
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            if major * 10 + minor < 61:
                raise RuntimeError(
                    f"Fuego requires NVIDIA GPU sm_61+ (__dp4a), detected sm_{major}{minor}. "
                    "On Kaggle, please switch Accelerator from P100 to GPU T4 x2."
                )
            return f"sm_{major}{minor}"
    except RuntimeError:
        raise
    except Exception:
        pass
    return "sm_75"


def _auto_cache_budget(max_cached_experts: int | None, max_ram_mb: int | None) -> tuple[int, int]:
    """Choose safe VRAM expert slots and RAM cache budget for 4 GB GPUs, Colab T4, and Kaggle."""
    if max_cached_experts is None:
        free_mb = 3500
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            ).strip()
            if out:
                free_mb = int(float(out.splitlines()[0].strip()))
        except Exception:
            pass
        # Reserve ~750 MB for 4-bit core + KV/activations + CUDA context; ~4.8 MB per expert slot
        usable_mb = max(512, free_mb - 750)
        max_cached_experts = max(64, min(1536, int(usable_mb / 4.85)))

    if max_ram_mb is None:
        total_ram_mb = 8192
        try:
            if sys.platform.startswith("linux") and os.path.exists("/proc/meminfo"):
                for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                    if line.startswith("MemAvailable:"):
                        total_ram_mb = int(line.split()[1]) // 1024
                        break
            elif sys.platform == "win32":
                class MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]
                ms = MEMORYSTATUSEX()
                ms.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                    total_ram_mb = int(ms.ullAvailPhys // (1024 * 1024))
        except Exception:
            pass
        # Keep safe headroom on Colab (12.7 GB) and Kaggle (29 GB)
        max_ram_mb = max(1024, min(11600, int(total_ram_mb * 0.45)))

    return int(max_cached_experts), int(max_ram_mb)


def _compile_linux_so(pkg_dir: Path, arch: str) -> Path:
    """JIT-compile csrc/fuego_cuda.cu on Linux/Colab/Kaggle using nvcc and cache it."""
    cu_src = pkg_dir / "csrc" / "fuego_cuda.cu"
    if not cu_src.exists():
        raise FileNotFoundError(f"CUDA source not found: {cu_src}")

    nvcc = shutil.which("nvcc")
    if not nvcc:
        for cand in ("/usr/local/cuda/bin/nvcc", "/usr/local/cuda-12/bin/nvcc", "/usr/bin/nvcc"):
            if os.path.isfile(cand):
                nvcc = cand
                break
    if not nvcc:
        raise RuntimeError(
            "nvcc not found! On Ubuntu install nvidia-cuda-toolkit or CUDA Toolkit; "
            "on Google Colab/Kaggle ensure GPU runtime is enabled."
        )

    cache_dir = Path.home() / ".cache" / "fuego"
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_out = cache_dir / f"libfuego_cuda_{arch}.so"
    src_mtime = cu_src.stat().st_mtime
    if so_out.exists() and so_out.stat().st_mtime >= src_mtime:
        return so_out

    print(f"[Fuego] Compiling native CUDA kernel for {arch} ({nvcc})...", flush=True)
    cmd = [
        nvcc,
        "-O3",
        "-std=c++17",
        f"-arch={arch}",
        "-Xcompiler",
        "-fPIC",
        "-shared",
        str(cu_src),
        "-o",
        str(so_out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"nvcc compilation failed:\n{res.stdout}\n{res.stderr}")
    return so_out


def _load_cuda_dll() -> ctypes.CDLL:
    pkg_dir = Path(__file__).resolve().parent
    if sys.platform == "win32":
        cuda_dirs = []
        if os.environ.get("CUDA_PATH"):
            cuda_dirs.append(os.path.join(os.environ["CUDA_PATH"], "bin"))
        cuda_dirs.extend(sorted(glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*\bin"), reverse=True))
        for cuda_bin in cuda_dirs:
            if os.path.isdir(cuda_bin) and hasattr(os, "add_dll_directory"):
                os.add_dll_directory(cuda_bin)
        dll_path = pkg_dir / "fuego_cuda.dll"
        if not dll_path.exists():
            raise FileNotFoundError(f"fuego_cuda.dll not found: {dll_path}")
        lib = ctypes.CDLL(str(dll_path))
    else:
        so_path = pkg_dir / "libfuego_cuda.so"
        if not so_path.exists():
            arch = _detect_gpu_sm()
            so_path = _compile_linux_so(pkg_dir, arch)
        lib = ctypes.CDLL(str(so_path))

    lib.lfm2_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.lfm2_create.restype = ctypes.c_void_p
    lib.lfm2_create_ex.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.lfm2_create_ex.restype = ctypes.c_void_p
    lib.lfm2_reset_state.argtypes = [ctypes.c_void_p]
    lib.lfm2_forward_token.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.lfm2_forward_token.restype = ctypes.c_int
    lib.lfm2_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(EngineStats)]
    lib.lfm2_set_task_lock.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.lfm2_destroy.argtypes = [ctypes.c_void_p]
    return lib


class EngineStats(ctypes.Structure):
    _fields_ = [
        ("hits", ctypes.c_uint64),
        ("misses", ctypes.c_uint64),
        ("evictions", ctypes.c_uint64),
        ("disk_bytes", ctypes.c_uint64),
        ("cached_experts", ctypes.c_int32),
        ("max_cached_experts", ctypes.c_int32),
        ("core_vram_mb", ctypes.c_double),
        ("pool_vram_mb", ctypes.c_double),
    ]


class FuegoEngine:
    """High-speed 4-bit Dynamic MoE engine running 24B+ models inside 4 GB VRAM."""

    def __init__(self, model_dir: str | Path, max_cached_experts: int | None = None, max_seq_len: int = 32768, max_ram_mb: int | None = None):
        self.model_dir = Path(model_dir)
        max_cached_experts, max_ram_mb = _auto_cache_budget(max_cached_experts, max_ram_mb)
        self.cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.vocab_size = int(self.cfg["vocab_size"])
        self.eos_token_id = int(self.cfg.get("eos_token_id", 124900))
        self.bos_token_id = int(self.cfg.get("bos_token_id", 124894))
        self.max_ram_mb = max_ram_mb

        self._lib = _load_cuda_dll()
        t0 = time.perf_counter()
        self._handle = self._lib.lfm2_create_ex(str(self.model_dir).encode("utf-8"), max_cached_experts, max_seq_len, max_ram_mb)
        if not self._handle:
            raise RuntimeError(f"Fuego CUDA engine failed to load from {self.model_dir}")
        self.load_time_s = time.perf_counter() - t0
        self.task_bonus = 0
        self.warmup_tokens = 24

        tok_file = self.model_dir / "tokenizer.json"
        if tok_file.exists():
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
            except Exception:
                self.tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(tok_file))
        else:
            self.tokenizer = None
        self._logits_buf = np.empty(self.vocab_size, dtype=np.float32)
        self._logits_ptr = self._logits_buf.ctypes.data_as(ctypes.c_void_p)
        self.last_tok_per_s = 0.0

    def unload(self):
        if getattr(self, "_handle", None):
            self._lib.lfm2_destroy(self._handle)
            self._handle = None

    def __del__(self):
        self.unload()

    def get_status(self) -> dict:
        st = EngineStats()
        if self._handle:
            self._lib.lfm2_get_stats(self._handle, ctypes.byref(st))
        total = st.hits + st.misses
        return {
            "engine": "Fuego CUDA __dp4a 4-bit",
            "vram_core_mb": round(st.core_vram_mb, 1),
            "vram_pool_mb": round(st.pool_vram_mb, 1),
            "vram_total_mb": round(st.core_vram_mb + st.pool_vram_mb, 1),
            "cached_experts": int(st.cached_experts),
            "max_cached_experts": int(st.max_cached_experts),
            "cache_hits": int(st.hits),
            "cache_misses": int(st.misses),
            "cache_hit_rate_pct": round((st.hits / total * 100.0) if total else 0.0, 1),
            "disk_read_mb": round(st.disk_bytes / 1048576.0, 1),
            "last_tok_per_s": round(self.last_tok_per_s, 2),
        }

    def format_messages(self, messages: list[dict]) -> str:
        if self.tokenizer is not None and hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except Exception:
                pass
        parts = ["<|startoftext|>"]
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if isinstance(content, list):
                content = "\n".join(c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text")
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def _sample(self, temperature: float, top_p: float) -> int:
        if temperature <= 1e-4:
            return int(np.argmax(self._logits_buf))
        logits = self._logits_buf / float(temperature)
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= np.sum(probs)
        if top_p < 1.0:
            order = np.argsort(probs)[::-1]
            sorted_p = probs[order]
            cum = np.cumsum(sorted_p)
            cutoff = int(np.searchsorted(cum, top_p)) + 1
            keep_idx = order[:cutoff]
            keep_p = probs[keep_idx]
            keep_p /= np.sum(keep_p)
            return int(np.random.choice(keep_idx, p=keep_p))
        return int(np.random.choice(self.vocab_size, p=probs))

    def chat_stream(
        self,
        messages: list[dict],
        max_new_tokens: int = 1024,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> Generator[str, None, None]:
        assert self.tokenizer is not None, "tokenizer.json eksik!"
        prompt_text = self.format_messages(messages)
        input_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False) or [self.bos_token_id]

        self._lib.lfm2_reset_state(self._handle)
        self._lib.lfm2_set_task_lock(self._handle, 0)
        n_in = len(input_ids)
        for idx, tid in enumerate(input_ids):
            is_last = 1 if idx == n_in - 1 else 0
            if is_last and temperature <= 1e-4:
                next_id = self._lib.lfm2_forward_token(self._handle, int(tid), 1, None)
            elif is_last:
                self._lib.lfm2_forward_token(self._handle, int(tid), 1, self._logits_ptr)
                next_id = self._sample(temperature, top_p)
            else:
                self._lib.lfm2_forward_token(self._handle, int(tid), 0, None)

        generated_ids: list[int] = []
        prev_text = ""
        t_dec0 = time.perf_counter()

        for step in range(max_new_tokens):
            if step == self.warmup_tokens and self.task_bonus > 0:
                self._lib.lfm2_set_task_lock(self._handle, int(self.task_bonus))
            if next_id == self.eos_token_id:
                break
            generated_ids.append(next_id)
            cur_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            delta = cur_text[len(prev_text):]
            if delta:
                prev_text = cur_text
                yield delta

            if temperature <= 1e-4:
                next_id = self._lib.lfm2_forward_token(self._handle, int(next_id), 1, None)
            else:
                self._lib.lfm2_forward_token(self._handle, int(next_id), 1, self._logits_ptr)
                next_id = self._sample(temperature, top_p)

        elapsed = max(1e-6, time.perf_counter() - t_dec0)
        self.last_tok_per_s = len(generated_ids) / elapsed
        self._lib.lfm2_set_task_lock(self._handle, 0)

    # Alias for OpenAI server integration
    generate_stream = chat_stream


def load(model_dir: str | Path, max_cached_experts: int | None = None, max_seq_len: int = 32768, max_ram_mb: int | None = None) -> FuegoEngine:
    """Load a Fuego 4-bit dynamic MoE model from local dir or Hugging Face repo ID into GPU VRAM."""
    p = Path(model_dir)
    if not p.exists() and "/" in str(model_dir):
        from huggingface_hub import snapshot_download
        p = Path(snapshot_download(repo_id=str(model_dir)))
    return FuegoEngine(p, max_cached_experts=max_cached_experts, max_seq_len=max_seq_len, max_ram_mb=max_ram_mb)
