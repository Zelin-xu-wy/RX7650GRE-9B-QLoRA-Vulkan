# RX 7650 GRE 8GB: Local 9B QLoRA Training + Vulkan Inference

[中文](README.md) | English

A reproducible engineering record of running a 9B-class model on **Windows 11 + WSL2 Ubuntu 24.04 + AMD Radeon RX 7650 GRE 8GB (gfx1102)**, covering **4-bit QLoRA fine-tuning**, **GGUF LoRA adapter serving with llama.cpp Vulkan**, and a **cross-WSL reverse tunnel**.

> This repository contains only generic scripts, engineering documentation, and measured results. It does **not** include model weights, LoRA weights, training data, personal configuration, or any secrets. The training scripts use generic data formats and examples; use only data you have the right to use.

> Companion repository (35B-A3B / Strata HIP plan): [RX7650GRE-35B-A3B-Strata](https://github.com/Zelin-xu-wy/RX7650GRE-35B-A3B-Strata)

## Why open-source this

- **Unusual 8GB combination**: The RX 7650 GRE is Navi33 / gfx1102, and this SKU is not listed separately in the official ROCm support table. This project records two workable routes:
  - WSL2 + ROCm 10.2: 4-bit QLoRA training;
  - Windows + llama.cpp Vulkan: the same 8GB card serves a 9B GGUF model with an external LoRA adapter at a 16K total context;
  - Windows + Strata HIP (optional route): the same gfx1102 card runs the Qwen4-35B-A3B MoE with local `UD-IQ2_XXS` shards; verified with a 6.7K-token input in local tests.
- **End-to-end training-to-inference workflow**: PEFT LoRA → `convert_lora_to_gguf.py` → `llama-server --lora`, including the Qwen3.5-specific conversion and launch pitfalls we hit along the way.
- **Cross-WSL bridge**: The Windows Vulkan service is not exposed directly to WSL; instead, a WSL reverse tunnel plus a Windows outbound bridge connects the service to the router/workbench inside WSL.
- **Measured numbers**: 8K-input latency drops from 178.55 seconds on the PyTorch path (133.63 seconds after optimization) to 11.5–12.9 seconds on the Vulkan path; repeated prompts hit cache and complete in about 0.9 seconds.

## Measured results

Hardware: RX 7650 GRE (8GB, gfx1102), Ryzen 5 5600 (6C/12T), 32GB RAM.

| Item | Result |
|---|---|
| 8K test (150 records, 7941 prompt tokens, `max_tokens=128`) | PyTorch 178.55 s → 133.63 s with `logits_to_keep=1` |
| Same 8K test, Vulkan + GGUF LoRA, `-c 8192` | 12.89 s first run, 11.49 s rerun |
| Same 8K test, Vulkan + GGUF LoRA, `-c 16384` | 14.36 s first run, 11.73 s rerun |
| Prefill / decode speed | ~660–747 tok/s / ~41 tok/s |
| VRAM at 16K configuration | ~5.8–6.0 GiB (~6044.6 MiB after load; ~6099.5 MiB peak for an 8K request) |
| Repeated 7941-token prompt | 7937 cached tokens hit; ~0.88–0.92 s total |
| Workbench short chat, end to end | ~4.29 s |

Optional route: Strata + Qwen4-35B-A3B (local `UD-IQ2_XXS` shards) starts on the RX 7650 GRE with the HIP engine. A 6700-prompt-token request runs prefill in ~4.93 s (~1358 tok/s) and decode at ~54.5 tok/s, using ~7.13GB VRAM. See [docs/strata-a3b-gfx1102.md](docs/strata-a3b-gfx1102.md).

Note: These are measured results on one 8GB card, not universal performance guarantees. Results vary with the model, adapter, driver, and llama.cpp / Strata versions. See [docs/benchmarks.md](docs/benchmarks.md).

## Repository layout

```
RX7650GRE-9B-QLoRA-Vulkan/
├─ README.md
├─ README.en.md                    # English README
├─ LICENSE
├─ docs/
│  ├─ architecture.md              # Overall pipeline and ports
│  ├─ training-method.md           # QLoRA method, hyperparameters, data format
│  ├─ benchmarks.md                # Measured performance and VRAM
│  ├─ strata-a3b-gfx1102.md        # Strata + Qwen4-35B-A3B 8GB optional route
│  ├─ open-source-boundaries.md    # What can and cannot be open-sourced
│  └─ security-notes.md            # Production deployment security notes
├─ training/
│  ├─ README.md                    # Training quick start
│  ├─ train_qlora.py               # 4-bit QLoRA training script
│  ├─ training_common.py           # Model loading, LoRA, data, and loss helpers
│  ├─ chat_template_assistant_only.jinja
│  └─ requirements-rocm.txt        # Locked WSL2 ROCm dependency list
└─ serving/
   ├─ vk9b_win_bridge.py           # Windows outbound bridge (WSL ↔ Windows)
   ├─ vk9b_wsl_tunnel.py           # WSL-side reverse tunnel
   ├─ start_vk9b_windows.ps1       # Launch Vulkan llama-server + bridge
   ├─ launch_strata_a3b.ps1        # Optional: launch Strata + Qwen4-35B-A3B
   └─ start_vk9b_tunnel.sh         # Launch WSL tunnel
```

## Quick start

### 1. Training (WSL2)

Full instructions are in [training/README.md](training/README.md).

```bash
# In WSL2 Ubuntu 24.04 with a ROCm PyTorch environment
export PYTORCH_ROCM_ARCH=gfx1102
export QLORA_MODEL_DIR=/path/to/your/base-hf-model
export QLORA_DATA_DIR=/path/to/your/data
export QLORA_CHAT_TEMPLATE="$PWD/training/chat_template_assistant_only.jinja"

python training/train_qlora.py \
  --model_path "$QLORA_MODEL_DIR" \
  --data_path "$QLORA_DATA_DIR/train.jsonl" \
  --output_dir ./output/run1 \
  --profile q+v \
  --dtype bf16 \
  --max_length 256 \
  --num_train_epochs 1 \
  --grad_accum 16 \
  --lr 1e-4 \
  --save_steps 50
```

### 2. Convert LoRA to GGUF

Use the `convert_lora_to_gguf.py` script from the matching llama.cpp version (verified here: b13810):

```bash
python convert_lora_to_gguf.py /path/to/adapter/checkpoint \
  --base /path/to/your/base-hf-model \
  --outfile adapter.lora.f16.gguf \
  --outtype f16
```

### 3. Launch Vulkan inference and the cross-WSL bridge

Windows PowerShell:

```powershell
$env:LLAMA_SERVER_EXE = "C:\path\to\llama.cpp\llama-server.exe"
$env:VK9B_MODEL_GGUF  = "C:\path\to\models\your-model-Q4_K_M.gguf"
$env:VK9B_LORA_GGUF   = "C:\path\to\models\adapter.lora.f16.gguf"
$env:PYTHON_EXE       = "python"

.\serving\start_vk9b_windows.ps1
```

WSL:

```bash
bash serving/start_vk9b_tunnel.sh
```

Then point clients at `http://127.0.0.1:8770` inside WSL (OpenAI-compatible API); the Windows-side model service listens on `127.0.0.1:8776`.

> Context length note: `-c 16384` is needed to hold roughly 8K input + 8K output; `-c 8192` only fits short inputs or shorter outputs.

### 4. Optional: Strata + Qwen4-35B-A3B

To switch to the MoE model on the same 8GB card, stop the 9B service first and then use the optional route. See [docs/strata-a3b-gfx1102.md](docs/strata-a3b-gfx1102.md) for measurements and caveats.

```powershell
$env:STRATA_CMD = "C:\path\to\strata.cmd"
$env:STRATA_MODEL_PATH = "C:\path\to\models\Qwen4-35B-A3B-UD-IQ2_XXS"
$env:STRATA_API_KEY = "set-a-local-key"

.\serving\launch_strata_a3b.ps1 -Context 8k -Port 8899
```

This route requires Strata Terminal to be installed locally and downloads the corresponding HIP engine on first launch.

## Key lessons

- `logits_to_keep=1` matters for long-context generation: computing vocabulary logits only at the last position cuts the PyTorch 8K inference time from 178.55 s to 133.63 s.
- On an 8GB card, 9B 4-bit QLoRA needs strict VRAM limits, `batch=1`, gradient accumulation, gradient checkpointing, and short sequences (256 for training); the Vulkan inference path uses less VRAM.
- On the llama.cpp side, use `--reasoning off` to avoid PowerShell quoting issues when passing `--chat-template-kwargs` JSON.
- `-c 16384` is the recommended production setting for this 9B Vulkan service; `-ngl 99` and `-fa on` work on the RX 7650 GRE.
- Do not expose the workbench/router or port `8776` directly; for production, add authentication, loopback binding, and content moderation. See [docs/security-notes.md](docs/security-notes.md).

## License

The code and documentation in this repository are licensed under the MIT License. Upstream models, training data, and third-party tools remain under their respective licenses. See [docs/open-source-boundaries.md](docs/open-source-boundaries.md).
