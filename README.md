# opencode-go-relay-rust

English | [简体中文](README.zh-CN.md)

OpenCode Go's inference endpoint requires an `x-opencode-session` header on every request. Qoder, WorkBuddy, and most OpenAI-compatible clients have no way to set custom headers, so they can never talk to it directly. This relay fills that gap: it injects the header and the Go API key, then forwards to upstream.

The rewrite also fixes the footprint. The Node.js version idled around 65 MB and climbed under load, with a recorded peak of about 396 MB. The Rust build holds **6.4 MB idle**, 20–55 MB under real traffic, and 38.9 MB at peak with four concurrent 2 MB requests — roughly one-tenth the memory, with no speed trade-off.

## Supported clients

- Qoder / WorkBuddy / DSH / Antigravity: OpenAI-compatible, base URL `http://127.0.0.1:18787/v1`
- Codex: point `model_providers` at the same base URL with `wire_api = "chat"`
- Claude Code: `ANTHROPIC_BASE_URL=http://127.0.0.1:18787`; native `/v1/messages` translation (text, tool calls, streaming)

## What's new in 1.0.0

### Tool-call compatibility

Some models reply with tool calls as plain text, `[tool call <id>] <name>({...})`, which hosts cannot execute. The relay now bridges both directions:

- Streaming and non-streaming responses are rewritten into native `tool_calls` when the marker is present. The SSE bridge matches markers split across events, keeps body text in order, and rewrites `finish_reason` to `tool_calls`. Unparseable or unknown tool names pass through untouched.
- Requests are forwarded with native tool history. Flattening to plain text happens only after upstream actually rejects structured history with HTTP 400, and the decision reads the top-level `model` field instead of scanning the whole body.
- Leftover text markers in assistant history are restored to structured calls (plus a `[not executed]` tool result) before forwarding, so models stop imitating the text format.
- On the flattened path, `max_tokens` is raised to at least 8192 when missing or lower, so reasoning budget cannot starve the answer.

### Rust launcher

`relay-launcher.exe` (source: `src/bin/relay-launcher.rs`, standard library only) replaces the previous VBS + PowerShell guard chain:

- Windows GUI subsystem: no console window; autostart no longer goes through `wscript.exe`.
- Single instance: binds `127.0.0.1:18788` as a lock; a second copy exits silently.
- Supervision: checks `127.0.0.1:18787` every second and spawns `relay.exe` with `CREATE_NO_WINDOW` when it is down; never double-spawns while the port is listening; keeps retrying after failed spawns.
- `--check`: one-shot mode for scheduled tasks. Exits 0 when the port is listening, otherwise spawns the relay and exits 0; logs and exits 1 if `relay.exe` is missing.
- Log: `relay-launcher.log`, truncated past 256 KB.

Deploy by placing `relay.exe` and `relay-launcher.exe` in the same directory as `config.json`, then point the Run key at `relay-launcher.exe` and a scheduled task at `relay-launcher.exe --check`.

## Performance

The forwarding core is unchanged since 1.0.0; these numbers were measured on it.

| Workload | Rust | Node.js |
| --- | --- | --- |
| 300 sequential small requests | 0.84 ms | 1.24 ms |
| 16 concurrent × 800 | 2,532 rps | 2,409 rps |
| 2 MB × 40 | 9.4 ms | 10.8 ms |
| 8 MB × 25 | 41–48 ms | 48–55 ms |

Every row favors the Rust build: 32% lower per-request latency on small sequential requests
(0.84 vs 1.24 ms), about 5% more throughput at 16 concurrent connections (2,532 vs 2,409 rps),
and the payload rows keep the same ordering at 2 MB (9.4 vs 10.8 ms) and 8 MB (41–48 vs 48–55 ms).

Added latency is 0.26 ms, down from 0.66 ms. SSE throughput matches a direct connection.

## Memory

| State | Rust | Node.js |
| --- | --- | --- |
| Idle | 6.4 MB | ~65 MB |
| Sustained real traffic | 20–55 MB | 70 MB+ |
| Peak, 4 concurrent 2 MB requests | 38.9 MB | recorded peak ~396 MB |

One-tenth the resident memory, and streaming plus concurrency no longer scale with the number of sessions.

## Usage

1. `cp config.example.json config.json` and set `apiKey`
2. Run `./relay.exe` (or build with `cargo build --release`)
3. Point your client at `http://127.0.0.1:18787`; any key works
4. Health check: `curl http://127.0.0.1:18787/health`

## Build

```bash
cargo test
cargo build --release
```

`cargo build --release` produces both `relay` (the service) and `relay-launcher` (the supervisor).

## License

MIT
