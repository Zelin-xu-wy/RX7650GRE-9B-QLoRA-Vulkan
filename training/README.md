# 训练快速开始（WSL2 Ubuntu 24.04 + RX 7650 GRE）

## 1. 环境版本

本工程实测的 Python 依赖锁定在 `requirements-rocm.txt`（`torch 2.16.0+rocm10.2`、`transformers 5.27.1`、`peft 0.22.0`、`bitsandbytes 0.51.0` 等）。建议在独立 venv 中安装，不要改动系统 Python。

WSL 中确认 GPU 可见：

```bash
export PYTORCH_ROCM_ARCH=gfx1102
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

若提示架构不匹配，再尝试（社区兜底，不是官方承诺）：

```bash
export HSA_OVERRIDE_GFX_VERSION=11.0.0
```

## 2. 准备数据

数据格式见 `docs/training-method.md`，或参考以下最小示例（请自行准备合法数据，仓库不附带训练集）：

```json
{"id":"demo_1","messages":[{"role":"system","content":"你是一个简洁的中文助手。"},{"role":"user","content":"你好"},{"role":"assistant","content":"你好，有什么可以帮你？"}]}
```

## 3. 启动训练

```bash
cd training
export PYTORCH_ROCM_ARCH=gfx1102
export PSYCHE_MODEL_DIR=/path/to/base-hf-model
export PSYCHE_DATA_DIR=/path/to/data
export PSYCHE_CHAT_TEMPLATE="$PWD/chat_template_assistant_only.jinja"

python train_qlora.py \
  --model_path "$PSYCHE_MODEL_DIR" \
  --data_path "$PSYCHE_DATA_DIR/train.jsonl" \
  --output_dir ../output/run1 \
  --profile q+v \
  --dtype bf16 \
  --max_length 256 \
  --num_train_epochs 1 \
  --grad_accum 16 \
  --lr 1e-4 \
  --save_steps 50
```

建议先用 `--limit 80 --max_steps 4` 跑一次短测，确认 loss 有限、显存不超限，再开始全量训练。

## 4. 显存与稳定性

- 脚本内置门禁：PyTorch 分配峰值 ≤ 7.0 GiB、整卡已用 ≤ 7.4 GiB；超过会停止训练，避免把 8GB 卡打满。
- 若出现 OOM：确认 `gradient_checkpointing` 开启、`batch=1`，再按需降 `--max_length`（256 → 192）。
- 训练/恢复依赖 `bitsandbytes 0.51.0` 或更新版本；旧版本在 4-bit 下可能出现 NaN。
- 仅保存 PEFT adapter；不要尝试 `merge_and_unload`，8GB 卡没有必要也不适合合并完整权重。

## 5. 训练后

将 checkpoint 目录（包含 `adapter_config.json` 与 `adapter_model.safetensors`）交给 llama.cpp 的 `convert_lora_to_gguf.py` 转换为 GGUF LoRA，然后按根目录 README 的启动步骤挂载到 `llama-server --lora`。
