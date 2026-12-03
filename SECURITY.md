# Security policy

Prefixwise sits between an agent and a model API, so it sees API keys in transit and prompt bodies. Reports about anything that could leak either, or let someone else spend a key, are especially welcome.

## Reporting a vulnerability

Please **don't** open a public issue. Use GitHub's private vulnerability reporting on this repository (**Security → Report a vulnerability**). Include what you found, how to reproduce it, and the version (`prefixwise --version`). You'll get an acknowledgement within a few days. Fixes are released, and credited if you want, once a patched version is out.

## What Prefixwise does and doesn't do with your data

- It **stores** hashes of prompt blocks, token counts, cache-miss causes, and the session, task and agent labels you send. **Never** prompt text, completions or API keys. The ledger file is owner-only (0600).
- **One exception, in memory only: Anthropic message threads.** A thread's later requests carry only their new messages, so to judge them the edge (the proxy, `prefixwise.wrap`, the LiteLLM callback, the vLLM middleware) keeps each thread's conversation in its own process memory: the system prompt, the tools, every message and every reply (completions included), and the fixed fields judged (`model`, `tool_choice`, `thinking`, `context_management`, `output_config`, the top-level `cache_control`). Also kept: the new messages and reply of a continue request whose thread this edge has not seen (an orphan, after a restart or when calls are recorded out of order), for at most two minutes, to be joined to its thread. Not `mcp_servers` (their authorization tokens), not `container`, never an API key or a header. A thread is dropped one hour after its last use (`PREFIXWISE_THREAD_SECONDS`), by a background sweep even when no request comes (and with its edge's store, when nothing refers to that any more), and sooner past 256 threads or 256 MB of conversation (`PREFIXWISE_THREADS`, `PREFIXWISE_THREAD_BYTES`). None of it is written to the ledger or to disk, put in a record sent to a collector, a sink or a span, or logged. Only requests that carry a `thread` field are kept this way.
- It **forwards** your client's auth headers to the upstream you configured, and nowhere else. It sends no telemetry to anyone. Its other network calls:
  - **At startup**, read-only `GET`s (`/server_info`, `/get_server_info`, `/version`, `/kv_event_sources`) to that upstream, or with `prefixwise run` to the agent's own base URLs, to recognise a vLLM or SGLang engine and read its settings, with `PREFIXWISE_API_KEY` as a Bearer token if it is set. With no engine named, none go to the OpenAI, Anthropic, Google or Azure hosts. With `--engine` (or `PREFIXWISE_ENGINE`) they go to whatever upstream you named, with the key unless it is a Google or Azure host: do not name an engine for a hosted API.
  - **To what you configure:** a collector (`--collector`, `PREFIXWISE_COLLECTOR`), a Redis record log (`collect --log`, `PREFIXWISE_LOG`, or a `redis://` collector URL), a ClickHouse sink (`--sink`, `PREFIXWISE_SINKS`), an OpenTelemetry endpoint, and an engine's KV-event stream (`--kv-events`). What Prefixwise sends to them is hashes, counts, labels and its own words, never prompt text; the KV-event stream is only read.
- It **listens** on 127.0.0.1 by default. Beyond localhost, set `PREFIXWISE_AUTH_TOKEN`. With `PREFIXWISE_API_KEY` set and an upstream to forward to, it refuses to listen beyond localhost without one. (With no upstream it is a mock: the key is never sent anywhere, and the banner warns that a key is set but unused.)

## Supported versions

The latest release on `main`. This is an early project (0.x); fixes are not backported.
