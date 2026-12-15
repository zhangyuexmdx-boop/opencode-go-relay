# opencode-go-relay-rust

[English](README.md) | 简体中文

OpenCode Go 的推理端点要求每个请求都携带 `x-opencode-session` 请求头。Qoder、WorkBuddy 以及大多数 OpenAI 兼容客户端无法设置自定义请求头，因此无法直接访问。本中继填补这一空白：它会注入该请求头和 Go API Key，再转发到上游。

这次重写同时解决了资源占用问题。Node.js 版本空闲时约 65 MB，负载下持续增长，记录峰值约 396 MB。Rust 版本空闲时占用 **6.4 MB**，真实流量下 20–55 MB，四个并发 2 MB 请求时峰值为 38.9 MB——内存约为原来的十分之一，且没有速度损失。

## 支持的客户端

- Qoder / WorkBuddy / DSH / Antigravity：OpenAI 兼容，Base URL 为 `http://127.0.0.1:18787/v1`
- Codex：将 `model_providers` 指向同一 Base URL，并设置 `wire_api = "chat"`
- Claude Code：`ANTHROPIC_BASE_URL=http://127.0.0.1:18787`；原生 `/v1/messages` 转换（文本、工具调用、流式）

## 1.0.0 新增内容

### 工具调用兼容

部分模型会把工具调用作为纯文本返回，格式为 `[tool call <id>] <name>({...})`，宿主无法执行。中继现在会双向桥接：

- 当响应中出现该标记时，流式与非流式响应都会被改写为原生 `tool_calls`。SSE 桥接能处理被拆分到多个事件中的标记，按顺序保留正文，并将 `finish_reason` 改写为 `tool_calls`。无法解析或未知的工具名会原样透传。
- 请求携带原生工具历史转发。只有在语义化的历史确实被上游以 HTTP 400 拒绝后，才会扁平化为纯文本；该判断读取顶层的 `model` 字段，而不是扫描整个请求体。
- 转发前，助手历史中残留的文本标记会还原为结构化调用（并附加一个 `[not executed]` 工具结果），避免模型继续模仿文本格式。
- 在扁平化路径上，当 `max_tokens` 缺失或偏低时，会提升到至少 8192，避免推理预算挤占正式回答。

### Rust 启动器

`relay-launcher.exe`（源码：`src/bin/relay-launcher.rs`，仅使用标准库）取代了原先的 VBS + PowerShell 守护链：

- Windows GUI 子系统：没有控制台窗口；自启动不再经过 `wscript.exe`。
- 单实例：绑定 `127.0.0.1:18788` 作为锁；第二个副本会静默退出。
- 守护：每秒检查 `127.0.0.1:18787`，端口未监听时以 `CREATE_NO_WINDOW` 启动 `relay.exe`；端口监听期间不会重复启动；启动失败后会持续重试。
- `--check`：供计划任务使用的一次性模式。端口正在监听时以 0 退出，否则启动中继并以 0 退出；若 `relay.exe` 缺失则记录日志并以 1 退出。
- 日志：`relay-launcher.log`，超过 256 KB 时截断。

部署时把 `relay.exe` 与 `relay-launcher.exe` 放到 `config.json` 所在目录，然后将 Run 注册表项指向 `relay-launcher.exe`，并将计划任务指向 `relay-launcher.exe --check`。

## 性能

转发核心自 1.0.0 起未变更；以下数据均基于该核心测得。

| 负载 | Rust | Node.js |
| --- | --- | --- |
| 300 次串行小请求 | 0.84 ms | 1.24 ms |
| 16 并发 × 800 | 2,532 rps | 2,409 rps |
| 2 MB × 40 | 9.4 ms | 10.8 ms |
| 8 MB × 25 | 41–48 ms | 48–55 ms |

每一行都偏向 Rust 版本：小请求串行延迟低 32%（0.84 对 1.24 ms），16 并发吞吐高约 5%（2,532 对 2,409 rps），大负载保持同样的次序：2 MB 为 9.4 对 10.8 ms，8 MB 为 41–48 对 48–55 ms。

新增延迟为 0.26 ms，原先为 0.66 ms。SSE 吞吐与直连一致。

## 内存

| 状态 | Rust | Node.js |
| --- | --- | --- |
| 空闲 | 6.4 MB | 约 65 MB |
| 真实流量持续运行 | 20–55 MB | 70 MB+ |
| 峰值，4 个并发 2 MB 请求 | 38.9 MB | 记录峰值约 396 MB |

常驻内存约为原来的十分之一，且流式与并发不再随会话数增长。

## 使用

1. `cp config.example.json config.json` 并设置 `apiKey`
2. 运行 `./relay.exe`（或用 `cargo build --release` 构建）
3. 将客户端指向 `http://127.0.0.1:18787`；任意 Key 均可
4. 健康检查：`curl http://127.0.0.1:18787/health`

## 构建

```bash
cargo test
cargo build --release
```

`cargo build --release` 会同时产出 `relay`（服务）和 `relay-launcher`（守护进程）。

## 许可证

MIT
