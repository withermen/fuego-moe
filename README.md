> [!WARNING]
> **DİKKAT:** Bu repo bir **AI ajanı** tarafından geliştirilmiş olup, kullanırken dikkatli olunmalıdır.
> *(WARNING: This repository was developed by an **AI agent**; please review and use it with caution.)*

# Fuego (`fuego-moe`)

**Run 24B+ Mixture-of-Experts (MoE) LLMs inside 4 GB VRAM with 3-Tier (VRAM → RAM → NVMe) 4-bit Dynamic Expert Offloading & Native CUDA `__dp4a` Kernels.**

Works out of the box on:
- **Windows (x64)** — prebuilt `fuego_cuda.dll` bundled in wheel
- **Linux / Ubuntu** — auto-JIT compiles `fuego_cuda.cu` for your GPU (`sm_61+`) on first load
- **Google Colab (T4)** & **Kaggle (T4 x2)** — auto-detects free VRAM & system RAM (`sm_75`)

## Installation

```bash
pip install fuego-moe
```

Optional OpenAI-compatible API server extras:
```bash
pip install "fuego-moe[server]"
```

## Quickstart (Local, Ubuntu, Google Colab T4 & Kaggle)

```python
import fuego

# 1. One-time conversion from Hugging Face safetensors -> Fuego 4-bit store
fuego.convert("LiquidAI/LFM2.5-24B-A2B", "./LFM2.5-24B-A2B-4bit")

# 2. Load into GPU VRAM (auto-sizes VRAM & RAM cache for 4 GB GPUs, Colab T4, or Kaggle)
model = fuego.load("./LFM2.5-24B-A2B-4bit")

for chunk in model.chat_stream([{"role": "user", "content": "Merhaba, nasılsın?"}]):
    print(chunk, end="", flush=True)

print("\nStats:", model.get_status())
```

### Notes for Google Colab & Kaggle
- **Google Colab:** Select **T4 GPU** (`sm_75`, 15 GB VRAM). Fuego automatically scales its VRAM expert pool up to 1536 slots (~7.3 GB VRAM) while keeping host RAM cache within Colab's safe limit.
- **Kaggle:** Select **GPU T4 x2** (`sm_75`). *(Older P100 `sm_60` GPUs do not support hardware `__dp4a` instructions.)*
- **Ubuntu:** Ensure `nvcc` (`nvidia-cuda-toolkit` or CUDA Toolkit) is installed; Fuego compiles and caches `~/.cache/fuego/libfuego_cuda_smXX.so` automatically on first run.
