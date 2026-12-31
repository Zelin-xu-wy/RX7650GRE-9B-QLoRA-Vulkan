# Strata + Qwen4-35B-A3B 在 RX 7650 GRE 8GB 上的实测（补充路线）

这是一条**可选补充路线**：同一张 AMD Radeon RX 7650 GRE 8GB（gfx1102）除了跑 9B 稠密模型，也可以跑 MoE 模型 Qwen4-35B-A3B。Strata 官方支持列表没有单列 RX 7650 GRE，但它的 Windows HIP 引擎覆盖 `gfx1102`，本次用本地已有的 `UD-IQ2_XXS` 分片模型实测跑通。

> 这条路线另有独立仓库，包含更完整的部署方案、中英双语 README 和验收清单：[RX7650GRE-35B-A3B-Strata](https://github.com/Zelin-xu-wy/RX7650GRE-35B-A3B-Strata)

> 本路线依赖第三方工具 Strata Terminal，不在本仓库内分发。Strata 的许可证、引擎下载和使用条款以其官方发布为准。

## 实测环境

| 项目 | 配置 |
|---|---|
| GPU | AMD Radeon RX 7650 GRE 8GB（gfx1102） |
| CPU / RAM | Ryzen 5 5600（6C/12T）/ 32GB |
| 系统 | Windows 11 |
| Strata | Terminal 0.2.47（build 0.1.99），Qwen4-35B-A3B HIP 引擎 0.1.99 |
| 模型 | 本地 `Qwen4-35B-A3B-UD-IQ2_XXS` 两分片 GGUF，总计约 21.79GB |
| 启动参数 | `--context 8k --backend amd --access local --vision off --thinking off --drafting off --mtp off --tune skip` |

## 实测结果

| 项目 | 结果 |
|---|---|
| 模型识别 | Strata 将本地分片识别为 `Qwen4-35B-A3B` 的自定义 `UD-IQ2_XXS` 构建，文件原地使用，不复制 |
| 启动 | 首次下载 Qwen4-35B-A3B HIP 引擎约 862MB；加载模型约 30 秒后 `/health` 返回 200，`loaded=true` |
| 显存占用 | 加载后 Windows 专用 GPU 占用约 7.13GB；日志显示 790MiB 可用显存，并提示约 441MiB Windows 共享内存溢出 |
| 短请求 | 30 prompt / 80 completion，端到端 1.77 秒；引擎 decode 约 54.9 tok/s |
| 1K 输入 | 1045 prompt tokens prefill 1.179 秒（约 886.6 tok/s），decode 约 50.1 tok/s |
| 6.7K 输入 | 6700 prompt tokens prefill 4.934 秒（约 1358.0 tok/s），decode 约 54.5 tok/s，返回正常 |
| 对比原有 llama.cpp Vulkan A3B | 原链路 decode 约 34.5 tok/s；Strata 本机实测 decode 约 50～55 tok/s |

## 关键日志证据

```text
strata generate: expert cache 4331 slots, 3.66 GiB of VRAM
strata start: engine=native-single-gpu@0.1.99 ... kv=int8/8192/vram ... experts_ram_gib=7.08 experts_ssd_gib=1.59
strata serve: WARNING: Windows shared GPU memory spillover after load: 441.4 MiB excess ...
strata serve: prompt 30 tokens = 0 reused + 30 read in 256 ms (117.3 tok/s), 80 generated in 1456 ms (54.9 tok/s)
strata serve: prompt 1045 tokens = 0 reused + 1045 read in 1179 ms (886.6 tok/s), 3 generated in 60 ms (50.1 tok/s)
strata serve: prompt 6700 tokens = 0 reused + 6700 read in 4934 ms (1358.0 tok/s), 3 generated in 55 ms (54.5 tok/s)
```

## 使用方式

```powershell
$env:STRATA_CMD = "C:\path\to\strata.cmd"
$env:STRATA_MODEL_PATH = "C:\path\to\models\Qwen4-35B-A3B-UD-IQ2_XXS"
$env:STRATA_API_KEY = "set-a-local-key"

.\serving\launch_strata_a3b.ps1 -Context 8k -Port 8899
```

仅本机临时测试且确认端口只绑定回环时，可加 `-NoApiKey`。不要把无鉴权端口暴露到局域网或公网。

启动后 OpenAI 兼容地址为 `http://127.0.0.1:8899/v1`，模型名可用 `GET /v1/models` 查询（本次为 `qwen4-35b-a3b-custom-a3b-iq2-xxs-local`）。

## 注意事项

- **不要和 9B 服务同时常驻**：8GB 显存只能容纳其中一个模型。测试前先停止 9B 服务，测试后恢复。
- **首次启动会下载约 862MB 的 HIP 引擎**，且要校验 21GB 级模型文件；首次启动明显慢于后续启动。
- **RX 7650 GRE 不在官方已验证列表**：本机实测可运行，但不代表所有驱动/Strata 版本都稳定。升级 Strata 后建议重新跑一次健康检查和短请求。
- **共享显存溢出警告**：日志出现 441MiB 左右的 WDDM 共享显存溢出。若解码速度突然下降，先关闭其他占用 GPU 的程序并重启引擎，或调整 `--vram-reserve-mib`。
- **无内容安全过滤**：本地模型和 Strata 服务本身不提供内容审核；面向他人提供服务时，必须在网关层加鉴权、日志和内容安全策略。
- 本项目只验证了 `UD-IQ2_XXS` 两分片本地模型；其他量化格式、其他 Qwen4 模型或开启 MTP/投机解码的配置未在所有场景下验证。
