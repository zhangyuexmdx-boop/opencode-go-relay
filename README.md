# opencode-go-relay

OpenCode Go 的推理端点强制要求 `x-opencode-session` 请求头，Qoder、WorkBuddy 等客户端加不了自定义头。中继在 `127.0.0.1:18787` 补头、注入 API Key、转发上游。单文件 2.8MB、无运行时依赖，**空载内存 6.4MB**，约为旧 Node 版的 1/10。

## 支持的调用方

- Qoder / WorkBuddy / DSH / Antigravity：OpenAI 兼容，Base URL `http://127.0.0.1:18787/v1`
- Codex：`model_providers` 指向同一 Base URL，`wire_api = "chat"`
- Claude Code：`ANTHROPIC_BASE_URL=http://127.0.0.1:18787`，`/v1/messages` 原生转译（文本、工具调用、流式）

## 性能（对照旧 Node 版）

| 场景 | 中继 1.0.0 | 旧 Node 版 |
| --- | --- | --- |
| 小请求顺序 300 次 | 0.84ms | 1.24ms |
| 16 并发 × 800 | 2532 rps | 2409 rps |
| 2MB × 40 | 9.4ms | 10.8ms |
| 8MB × 25 | 41–48ms | 48–55ms |

加性开销 0.26ms（旧版 0.66ms），SSE 与直连无可测差异。

## 资源占用（重点）

| 场景 | 中继 1.0.0 | 旧 Node 版 |
| --- | --- | --- |
| 空载常驻 | 6.4 MB | ~65 MB |
| 真实流量持续运行 | 20–55 MB | 70 MB+ |
| 4 路 2MB 并发峰值 | 38.9 MB | 峰值记录 ~396 MB |

常驻约为旧版的 1/10；流式与并发不会让它随会话数线性膨胀。

## 用法

1. `cp config.example.json config.json`，填入 `apiKey`
2. 运行 `./relay.exe`（或 `cargo build --release` 后运行）
3. 客户端 Base URL 指向 `http://127.0.0.1:18787`，Key 随便填
4. 健康检查：`curl http://127.0.0.1:18787/health`

## 构建

```bash
cargo test
cargo build --release
```

MIT
