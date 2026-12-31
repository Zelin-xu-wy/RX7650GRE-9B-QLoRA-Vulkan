# 训练方法

## 1. 定位

本工程做的是 **基于现有 9B 基座的 QLoRA 监督微调（SFT）**，不是从零预训练，也不是全参微调。基座为 Qwen3.5 架构的 9B 级模型（本工程实际使用 `DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-hf` 的字面目录名；上游模型卡声明 `license: apache-2.0`，使用前请再核对上游仓库）。训练只针对文本路径，视觉塔在加载后移除，不训练多模态部分。

## 2. 数据格式

训练数据为 JSONL，每行一个对话样本：

```json
{"id":"sample_001","messages":[
  {"role":"system","content":"你是一个简洁的中文助手。"},
  {"role":"user","content":"用三句话解释什么是 QLoRA。"},
  {"role":"assistant","content":"QLoRA 是……"}
]}
```

- 支持单轮和多轮 `system/user/assistant` 消息。
- 使用自定义 Jinja 模板 `chat_template_assistant_only.jinja`，通过 `{% generation %}` 标记只对 `assistant` 内容计算损失；`system`、`user` 和空的 reasoning 块被 mask。
- 超长样本整条丢弃（不在样本内部右截断），避免半截监督信号。
- 实际工程使用了 9,000 条中文聊天/咨询类样本，按样本数 70% 风格类 + 30% 心理/侧写类配比；这些数据来自私有对话和内部资料，**不随本仓库发布**。复现时请替换为你拥有合法使用权的数据。

## 3. 量化与模型

- 4-bit QLoRA：NF4 量化、双重量化（double quant）、计算精度 bf16（8GB 卡也可回退 fp16）。
- 嵌入层使用 4-bit 打包；`lm_head` 单独转为普通冻结 bf16 线性层，避免 4-bit 输出头带来的精度问题。
- 冻结基座权重，只训练 LoRA 适配器。
- 训练脚本内置显存门禁：PyTorch 分配峰值 ≤ 7.0 GiB、整卡已用 ≤ 7.4 GiB，超过即停止，保护 8GB 显卡。

## 4. LoRA 配置（正式 v55 产物）

| 项目 | 值 |
|---|---|
| PEFT 类型 | LORA，`task_type=CAUSAL_LM` |
| 目标模块 | `q_proj`, `v_proj` |
| LoRA rank `r` | 16 |
| `lora_alpha` | 32 |
| `lora_dropout` | 0.05 |
| bias | none |
| 可训练参数 | 约 2.23M（16 个模块） |
| 保存内容 | 仅保存 PEFT adapter（safetensors 权重 + optimizer / scheduler / RNG 状态），不合并、不保存完整基座 |

> 仓库里的 `train_qlora.py` 还提供 `qkvo`、`no_mlp`、`full` 等其他 profile 定义；8GB 显存下正式基线只跑 `q+v`。

## 5. 正式训练超参数

| 项目 | 值 |
|---|---|
| 数据量 | 9,000 条 |
| epoch | 1 |
| `per_device_train_batch_size` | 1 |
| `gradient_accumulation_steps` | 16（等效 batch 16） |
| 最大序列长度 | 256 tokens |
| 学习率 | 1e-4 |
| 学习率调度 | 线性 warmup 3%，随后按脚本内 LambdaLR 衰减 |
| 优化器 | AdamW（`weight_decay=0.0`） |
| 梯度裁剪 | `max_grad_norm=1.0` |
| 梯度检查点 | 开启（`use_reentrant=False`） |
| 精度 | bf16 |
| 随机种子 | 42 |
| checkpoint | 每 50 step 保存 |
| 训练步数 | 约 563 optimizer steps（9,000 / 16，向上取整；最终保留 checkpoint-562） |

## 6. 推理侧转换与挂载

1. 用 llama.cpp 对应版本的 `convert_lora_to_gguf.py` 把 PEFT adapter 转为 GGUF LoRA（f16）：
   ```bash
   python convert_lora_to_gguf.py /path/to/checkpoint-562 \
     --base /path/to/base-hf-model \
     --outfile adapter.lora.f16.gguf \
     --outtype f16
   ```
2. 启动 Vulkan 版 `llama-server` 时加 `--lora adapter.lora.f16.gguf`。
3. 在 `llama-server` 中加载 LoRA 后，其 `scale` 默认 1.0；可通过 `/lora-adapters` 查看或调整。验证时对比 `scale=0` 与 `scale=1` 输出差异，确认适配器生效。
4. `-c 16384` 提供 8K 输入 + 8K 输出空间；单 slot `-np 1`。

## 7. 重要说明

- 本仓库不包含实际训练数据、上游基座权重或训练得到的 LoRA 权重。
- 训练脚本的默认路径可以通过 `PSYCHE_MODEL_DIR`、`PSYCHE_DATA_DIR`、`PSYCHE_CHAT_TEMPLATE` 环境变量覆盖，或直接通过 CLI 参数指定。
- 训练脚本面向 `transformers 5.27.1 + peft 0.22.0 + bitsandbytes 0.51.0`；不同版本组合的行为可能变化。
