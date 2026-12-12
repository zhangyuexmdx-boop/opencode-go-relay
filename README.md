# opencode-go-relay-rust

OpenCode Go's inference endpoint requires an `x-opencode-session` header on every request. Qoder, WorkBuddy, and most OpenAI-compatible clients have no way to set custom headers, so they can never talk to it directly. This relay fills that gap: it injects the header and the Go API key, then forwards to upstream.

The rewrite also fixes the footprint. The Node.js version idled around 65 MB and climbed under load, with a recorded peak of about 396 MB. The Rust build holds **6.4 MB idle**, 20–55 MB under real traffic, and 38.9 MB at peak with four concurrent 2 MB requests — roughly one-tenth the memory, with no speed trade-off.

## Supported clients

- Qoder / WorkBuddy / DSH / Antigravity: OpenAI-compatible, base URL `http://127.0.0.1:18787/v1`
- Codex: point `model_providers` at the same base URL with `wire_api = "chat"`
- Claude Code: `ANTHROPIC_BASE_URL=http://127.0.0.1:18787`; native `/v1/messages` translation (text, tool calls, streaming)

## Performance

| Workload | Rust 1.0.0 | Node.js |
| --- | --- | --- |
| 300 sequential small requests | 0.84 ms | 1.24 ms |
| 16 concurrent × 800 | 2,532 rps | 2,409 rps |
| 2 MB × 40 | 9.4 ms | 10.8 ms |
| 8 MB × 25 | 41–48 ms | 48–55 ms |

Added latency is 0.26 ms, down from 0.66 ms. SSE throughput matches a direct connection.

## Memory

| State | Rust 1.0.0 | Node.js |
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

MIT
