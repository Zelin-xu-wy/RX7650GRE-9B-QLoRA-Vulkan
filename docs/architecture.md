# 工程架构

## 链路

```
客户端 / 工作台
   │  OpenAI 兼容请求
   ▼
WSL 内路由 / 适配层  ──────────────►  WSL 隧道 127.0.0.1:8770
                                            ▲
                                            │ 127.0.0.1:18776（Windows 主动出站连接）
                                            │
Windows 桥接 vk9b_win_bridge.py ────────────┘
   │
   ▼
Windows llama-server 127.0.0.1:8776（Vulkan 后端，GGUF 基座 + GGUF LoRA）
```

## 端口

| 端口 | 所在侧 | 用途 |
|---|---|---|
| 8776 | Windows | llama-server OpenAI 兼容接口，只绑定回环地址 |
| 18776 | WSL | 隧道接收 Windows 桥接的出站连接，只绑定回环地址 |
| 8770 | WSL | 提供稳定的 OpenAI 兼容入口给路由/客户端 |
| 8888 | WSL/Windows | 工作台（如果使用），不要暴露到公网 |

## 为什么需要反向桥接

在 Windows + WSL2 的环境中，推理服务跑在 Windows 的 Vulkan 驱动上，而路由和工作台在 WSL 中。Windows 桥接主动连接 WSL 的 `127.0.0.1:18776`，WSL 隧道监听 `8770` 并复用这些连接转发到 Windows 的 `8776`，从而避免依赖不稳定的入站端口转发，也不需要把模型端口暴露到局域网。

## 设计约束

- 所有服务默认只绑定 `127.0.0.1`；不要将 `8776` 暴露给局域网或公网。
- 单卡 8GB、单请求 `-np 1`；并发请求应在上层排队，避免显存峰值叠加。
- `-c 16384` 提供约 8K 输入 + 8K 输出的空间；实际可用输入长度受 prompt 模板和 tokenizer 影响。
- 该桥接只负责 TCP 转发，不包含鉴权、TLS、内容审核或限流；生产环境必须在上层（路由/API 网关）补齐，见 `docs/security-notes.md`。

## 跨 WSL 启动顺序

1. Windows：启动 `llama-server.exe`，确认 `http://127.0.0.1:8776/health` 返回 `ok`。
2. Windows：启动 `vk9b_win_bridge.py`，它会主动连接 `127.0.0.1:18776`。
3. WSL：启动 `vk9b_wsl_tunnel.py`，监听 `127.0.0.1:8770` 与 `127.0.0.1:18776`。
4. 客户端请求 `http://127.0.0.1:8770/v1/chat/completions`。
