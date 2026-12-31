# RX 7650 GRE 8GB：本地 9B QLoRA 训练 + Vulkan 推理工程

中文 | [English](README.en.md)

在 **Windows 11 + WSL2 Ubuntu 24.04 + AMD Radeon RX 7650 GRE 8GB（gfx1102）** 上，把一套 9B 级模型从 **4-bit QLoRA 微调** 做到 **GGUF LoRA 外挂 + llama.cpp Vulkan 推理 + 跨 WSL 反向隧道** 的可复现工程记录。

> 本仓库只包含通用脚本、工程文档和实测数据，**不包含模型权重、LoRA 权重、训练数据、个人配置或任何密钥**。训练脚本中的数据格式和示例均为通用格式；请使用你有权使用的数据。

> 配套仓库（35B-A3B / Strata HIP 方案）：[RX7650GRE-35B-A3B-Strata](https://github.com/Zelin-xu-wy/RX7650GRE-35B-A3B-Strata)

## 为什么值得开源

- **少见的 8GB 组合**：RX 7650 GRE 是 Navi33 / gfx1102，官方 ROCm 支持表没有单列这个 SKU；本工程记录了两条可行路线：
  - WSL2 + ROCm 10.2：4-bit QLoRA 训练；
  - Windows + llama.cpp Vulkan：同一张 8GB 卡跑 9B GGUF + 外挂 LoRA，16K 总上下文；
  - Windows + Strata HIP（补充路线）：同一张 gfx1102 卡跑 Qwen4-35B-A3B MoE 的 `UD-IQ2_XXS` 本地分片模型，实测 6.7K 输入可正常返回。
- **训练到推理闭环**：PEFT LoRA → `convert_lora_to_gguf.py` → `llama-server --lora`，包含 Qwen3.5 架构下实际踩过的转换与启动坑。
- **跨 WSL 桥接**：Windows Vulkan 服务不直接暴露给 WSL，而是用 WSL 反向隧道 + Windows 主动出站桥接，把服务接到 WSL 内的路由/工作台。
- **实测数字**：8K 输入从 PyTorch 路径的 178.55 秒（优化后 133.63 秒）降到 Vulkan 路径的 11.5～12.9 秒；重复 prompt 命中缓存后约 0.9 秒。

## 实测结果

硬件：RX 7650 GRE（8GB，gfx1102）、Ryzen 5 5600（6C/12T）、32GB RAM。

| 项目 | 结果 |
|---|---|
| 8K 题（150 条记录，7941 prompt tokens，`max_tokens=128`） | PyTorch 路径 178.55 秒 → 加 `logits_to_keep=1` 后 133.63 秒 |
| 同一 8K 题，Vulkan + GGUF LoRA，`-c 8192` | 首次 12.89 秒，复测 11.49 秒 |
| 同一 8K 题，Vulkan + GGUF LoRA，`-c 16384` | 首次 14.36 秒，复测 11.73 秒 |
| Prefill / decode 速度 | 约 660～747 tok/s / 约 41 tok/s |
| 16K 配置显存 | 约 5.8～6.0 GiB（加载后约 6044.6 MiB，8K 请求峰值约 6099.5 MiB） |
| 重复同一 7941-token prompt | 命中 7937 个缓存 token，总耗时约 0.88～0.92 秒 |
| 工作台短对话端到端 | 约 4.29 秒 |

补充路线：Strata + Qwen4-35B-A3B（本地 `UD-IQ2_XXS` 分片）在 RX 7650 GRE 上用 HIP 引擎实测可启动；6700 prompt tokens prefill 约 4.93 秒（约 1358 tok/s），decode 约 54.5 tok/s，显存占用约 7.13GB。详见 [docs/strata-a3b-gfx1102.md](docs/strata-a3b-gfx1102.md)。

说明：以上是单卡 8GB 的实测记录，不是通用性能承诺；模型、LoRA、驱动和 llama.cpp / Strata 版本变化都会影响结果。详见 [docs/benchmarks.md](docs/benchmarks.md)。

## 目录结构

```
RX7650GRE-9B-QLoRA-Vulkan/
├─ README.md
├─ README.en.md                    # English README
├─ LICENSE
├─ docs/
│  ├─ architecture.md              # 整体链路与端口
│  ├─ training-method.md           # QLoRA 训练方法、超参数、数据格式
│  ├─ benchmarks.md                # 性能与显存实测记录
│  ├─ strata-a3b-gfx1102.md        # Strata + Qwen4-35B-A3B 8GB 实测补充路线
│  ├─ open-source-boundaries.md    # 哪些能开源、哪些不能
│  └─ security-notes.md            # 生产部署安全注意事项
├─ training/
│  ├─ README.md                    # 训练快速开始
│  ├─ train_qlora.py               # 4-bit QLoRA 训练主脚本
│  ├─ training_common.py           # 模型加载、LoRA、数据与损失实现
│  ├─ chat_template_assistant_only.jinja
│  └─ requirements-rocm.txt        # WSL2 ROCm 锁定版本清单
└─ serving/
   ├─ vk9b_win_bridge.py           # Windows 出站桥接（WSL ↔ Windows）
   ├─ vk9b_wsl_tunnel.py           # WSL 侧反向隧道
   ├─ start_vk9b_windows.ps1       # 启动 Vulkan llama-server + 桥接
   ├─ launch_strata_a3b.ps1        # 可选：启动 Strata + Qwen4-35B-A3B（本地 GGUF）
   └─ start_vk9b_tunnel.sh         # 启动 WSL 隧道
```

## 快速开始

### 1. 训练（WSL2）

完整说明见 [training/README.md](training/README.md)。

```bash
# 在 WSL2 Ubuntu 24.04 中，已安装 ROCm PyTorch 环境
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

### 2. 转 GGUF LoRA

使用与推理版本匹配的 llama.cpp 转换脚本（本工程验证版本：b13810）：

```bash
python convert_lora_to_gguf.py /path/to/adapter/checkpoint \
  --base /path/to/your/base-hf-model \
  --outfile adapter.lora.f16.gguf \
  --outtype f16
```

### 3. 启动 Vulkan 推理与跨 WSL 桥接

Windows PowerShell：

```powershell
$env:LLAMA_SERVER_EXE = "C:\path\to\llama.cpp\llama-server.exe"
$env:VK9B_MODEL_GGUF  = "C:\path\to\models\your-model-Q4_K_M.gguf"
$env:VK9B_LORA_GGUF   = "C:\path\to\models\adapter.lora.f16.gguf"
$env:PYTHON_EXE       = "python"

.\serving\start_vk9b_windows.ps1
```

WSL：

```bash
bash serving/start_vk9b_tunnel.sh
```

之后把客户端指向 WSL 内的 `http://127.0.0.1:8770` 即可（OpenAI 兼容接口）；Windows 侧模型服务监听 `127.0.0.1:8776`。

> 注意上下文长度：`-c 16384` 才能同时装下约 8K 输入 + 8K 输出；`-c 8192` 只适合短输入或更短的输出。

### 4. 可选：Strata + Qwen4-35B-A3B

如果要在同一张 8GB 卡上临时切换 MoE 模型，可先停止 9B 服务，再使用补充路线。完整实测与注意事项见 [docs/strata-a3b-gfx1102.md](docs/strata-a3b-gfx1102.md)。

```powershell
$env:STRATA_CMD = "C:\path\to\strata.cmd"
$env:STRATA_MODEL_PATH = "C:\path\to\models\Qwen4-35B-A3B-UD-IQ2_XXS"
$env:STRATA_API_KEY = "set-a-local-key"

.\serving\launch_strata_a3b.ps1 -Context 8k -Port 8899
```

该路线需要本机安装 Strata Terminal，并会在首次启动时下载对应的 HIP 引擎。

## 关键经验

- `logits_to_keep=1` 对长上下文生成很重要：只在最后位置计算词表 logits，PyTorch 8K 训练外推理从 178.55 秒降到 133.63 秒。
- 8GB 卡上，9B 4-bit QLoRA 需要严格的显存上限、`batch=1`、梯度累积、梯度检查点和短序列（训练用 256）；Vulkan 推理路径更省显存。
- llama.cpp 侧用 `--reasoning off`，避免 PowerShell 传 `--chat-template-kwargs` JSON 时的引号解析问题。
- `-c 16384` 是这套 9B Vulkan 服务的推荐生产参数；`-ngl 99`、`-fa on` 在 RX 7650 GRE 上可用。
- 工作台/路由不要直接暴露 `8776`；生产使用必须加鉴权、回环绑定和内容审核，见 [docs/security-notes.md](docs/security-notes.md)。

## 许可证

本仓库代码与文档采用 MIT License；上游模型、训练数据、第三方工具分别遵循各自许可证。详见 [docs/open-source-boundaries.md](docs/open-source-boundaries.md)。
