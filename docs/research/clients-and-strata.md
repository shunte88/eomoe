# Agent clients, RustingStrata, and new models (2026-12-03)

Researched 2026-12-03 from primary sources: GitHub repos and releases (read with `gh`), official docs, and Hugging Face model cards and API. Each claim cites a URL. "eomoe has / lacks" is judged against `README.md`, `STATUS.md` and `src/` at `1b96959` (v0.4.0).

---

## 1. RustingStrata

### 1a. Latest version: v1.4.6 (2026-12-02)

Releases since v1.4.2 (2026-11-27): v1.4.3 and v1.4.4 (2026-11-29), v1.4.5 (2026-11-30), v1.4.6 (2026-12-02). Source: https://github.com/RustingStudio/RustingStrata/releases. `Cargo.toml` on `main` says `version = "1.4.6"`: https://github.com/RustingStudio/RustingStrata/blob/main/Cargo.toml

**v1.4.3** (https://github.com/RustingStudio/RustingStrata/releases/tag/v1.4.3)
- GigaChat 4 (37B-A4B) has its own forward: DeltaNet, lightning indexer, and an optional `--mtp 1` from the file's MTP block. It is still slower than llama.cpp on an RTX 3060.
- llama-server slot endpoints: `--slot-save-path DIR` with `POST /slots/{id}?action=save|restore|erase`.
- `--preset FILE`: a TOML file of flags. `calibrate --preset` writes its tuned values back into that file, and every load prints one `settings:` line saying where each value came from.
- Fixes: the OpenAI `developer` role is accepted. Page-cache preload uses `MemAvailable` instead of `MemTotal`.

**v1.4.4** (https://github.com/RustingStudio/RustingStrata/releases/tag/v1.4.4)
- Ternary Bonsai 2 (PTQ1_0 plus dense `prism.hadamard`) runs on CUDA, Vulkan and the CPU.
- `/v1/messages` sends reasoning as a thinking block and honours `thinking: {"type":"disabled"}`.
- `cargo binstall` and crates.io publishing.
- Turing cards without tensor cores (GTX 16xx) get a CUDA-core GEMM and attention path: 103 → 214 tok/s prefill on a 1660 SUPER.
- Fix: Qwen3 replies that open their own think block are split correctly.

**v1.4.5** (https://github.com/RustingStudio/RustingStrata/releases/tag/v1.4.5)
- `interface` asks which GPUs to use.
- GigaChat 4 tool calls.
- Vision: the image tokens of a prompt are prefilled in batches (47 → 706 tok/s), and `serve` caches recently encoded images.
- Inkling 2: the VRAM expert pool is back, and the cache is reused across turns that contain images.

**v1.4.6** (https://github.com/RustingStudio/RustingStrata/releases/tag/v1.4.6)
- New flags and formats:
  - `--cors-origin`.
  - `--no-webui`.
  - LaTeX in the web UI.
  - A GGUF with an embedded vision tower can serve as its own projector.
  - DFlash/DFlash2 draft GGUFs in llama.cpp layout load.
  - `--fast-cpu` prefills in chunks and applies a LoRA at run time.
- Speed:
  - Grammar masks run only when the sampled token is refused: 15 → 79 tok/s.
  - **The decode hot set is kept across prompts**, so the next reply does not re-warm the expert cache from the prompt's experts (`STRATA_PREFILL_PROTECT=0` turns this off).
  - **A warm-up prefill runs at load for every MoE model.**
  - The Q6_K expert prefill GEMM is about 1.4x faster.
  - CPU experts get 8-row Q4_K/Q6_K/Q3_K/Q2_K/Q8_0 prefill tiles and AVX-512 VNNI picked at run time.
  - GGUF preload uses one thread per CPU.
- Hardening:
  - A request body is buffered as it arrives (not trusted by `Content-Length`), with a 120 s whole-request deadline.
  - Image URLs may only reach public addresses.
  - An idle CPU worker no longer spins at 100%.

### 1b. The "dashboard": a browser status panel that polls an HTTP endpoint, not a TUI

There is **no terminal TUI**. `Cargo.toml` has no `ratatui`, `crossterm` or other TUI crate. Its dependencies are anyhow, memmap2, rayon, half, tokenizers, serde, clap, cudarc, libloading, ash, ureq, image and base64 (https://github.com/RustingStudio/RustingStrata/blob/main/Cargo.toml). The monitoring surfaces are:

1. **Web chat page server panel** (`src/web/index.html`, embedded in the binary: https://github.com/RustingStudio/RustingStrata/blob/main/src/web/index.html).
   - **Data source:** it polls `GET /api/stats` over HTTP. The poll interval is 700 ms while busy or loading, 2.5 s when idle, and 10 s when the tab is hidden. The endpoint is answered off the model queue, so it responds while a reply streams or a model loads (`src/main.rs` route next to `/metrics`: https://github.com/RustingStudio/RustingStrata/blob/main/src/main.rs).
   - **Status bar** (always visible at the bottom; click it to open the panel):
     - live decode tok/s
     - TTFT
     - `ctx used/ctx`
     - `vram used/total`
     - expert-cache hit %
     - backend · device name
   - **Panel contents:**
     - **State line:** Loading / Writing N replies, T tokens / Unloaded / Ready.
     - **Model info:** runs on (CPU/CUDA/Vulkan), device, context size, expert-cache hit %, MTP draft acceptance %.
     - **Context-fill stacked bar** with a legend in four layers: system prompt, reused from cache, new prompt, reply. Free tokens and % used are shown too.
     - **Last request:** decode tok/s, TTFT, "N new tokens at X/s prompt read", reply tokens and time, finish reason, and how long ago it ran.
     - **SVG sparkline** of decode tok/s over the last 40 requests, with the best value.
     - **Uptime**, plus system CPU %, RAM used/total and process RSS. These come from `/proc/stat`, `/proc/meminfo` and `/proc/self/status` on Linux, or Win32 calls on Windows (`serve::system()`: https://github.com/RustingStudio/RustingStrata/blob/main/src/serve.rs).
   - **The `/api/stats` JSON** is a serialized `Stats` struct (https://github.com/RustingStudio/RustingStrata/blob/main/src/serve.rs):
     - model and its file
     - `loading` / `unloaded`
     - backend and device
     - ctx and slots
     - `vram` (used, total), measured after load and after each request
     - `ram_cap`
     - `experts` (hits, misses) and `drafts` (tried, accepted)
     - `busy` and `live_tokens`
     - lifetime totals: requests, prompt, cached and completion tokens
     - `recent`: up to 40 entries of `{at, model, system_tokens, cached_tokens, prompt_tokens, completion_tokens, prefill_ms, decode_ms, finish}`
     - `system`, and `uptime_s`
   - **Keybindings:** only web basics. Enter sends and Shift+Enter adds a newline. Esc closes the side panels and dropdowns. Arrow keys move through dropdown lists. Enter confirms the path and repo fields (same `index.html`).
2. **`GET /metrics`**: Prometheus text built from the same `Stats` object. It needs the admin key (`src/main.rs`, above).
3. **Terminal speed line** (`src/term.rs`: https://github.com/RustingStudio/RustingStrata/blob/main/src/term.rs).
   - It works in-process from global atomic counters (`PREFILLED`, `DECODED`). A thread wakes every 2 s and prints `prefill: X tok/s, N tok` or `decode: X tok/s, N tok` to stderr, prefixed with the local time.
   - Nothing is printed while idle, and concurrent requests share one line. Colour is off for pipes, under `NO_COLOR`, and with `TERM=dumb`. Documented at https://github.com/RustingStudio/RustingStrata/blob/main/docs/USAGE.md#server-api
4. **`rustingstrata stats`**: lifetime totals from `~/.local/share/rusting_strata/usage.json`, broken down by model and by API key: requests, prompt, cached and reply tokens, prefill and decode speed, first and last day (same USAGE section).
5. **`rustingstrata interface`**: a question-and-answer launcher, not a dashboard. It asks for model, mode, GPU, GPUs, ctx and address, then prints and runs the command (https://github.com/RustingStudio/RustingStrata/blob/main/docs/USAGE.md#terminal).

**Takeaway for eomoe:**
- **Cheapest:** an off-queue `/api/stats` JSON endpoint (eomoe already has the counters: expert hits and misses, slots, KV use) plus `/metrics`. This needs no new crate.
- Then **either** a status panel on the existing `/` chat page that polls the endpoint, **or** a separate `eomoe top` that polls it. That keeps the server free of TUI code and works remotely over the existing auth.

### 1c. What Strata has that eomoe lacks

eomoe already matches Strata on these, so they are not listed below:
- hybrid concurrent CPU experts
- MTP drafts (Qwen3.8)
- recurrent-state checkpoints
- JSON-schema constrained output and `logit_bias`
- reasoning budget (`src/generate.rs`)
- `developer` role
- SSE keep-alive
- self-update
- Anthropic, Responses and Ollama APIs (Strata has no Responses or Ollama API: https://github.com/RustingStudio/RustingStrata/blob/main/docs/USAGE.md#server-api)

The license (https://github.com/RustingStudio/RustingStrata/blob/main/LICENSE.md, "RustingStrata License 1.0") requires the same license on any copy or substantial portion. The items below are techniques to reimplement, not code to copy.

**Engine and backends**
1. **Runtime kernel compile with NVRTC** (no `nvcc` at build time; cached), Vulkan 1.3 compute, and experimental HIP. Also Turing/Volta/GTX-16 paths. eomoe is CUDA sm_80+ with `nvcc` (README). Source: https://github.com/RustingStudio/RustingStrata/blob/main/README.md
2. **A `--fast-cpu` CPU-only engine**: activations quantized to Q8_K and dotted with quant weights, plus AVX2 and AVX-512 VNNI. eomoe's CPU path is the f32 oracle plus hybrid experts. Source: USAGE §Flags.
3. **Multi-GPU layer split** (`--device 0,1`, with `--split 30,70` setting shares by hand). Source: https://github.com/RustingStudio/RustingStrata/blob/main/docs/USAGE.md#several-gpus
4. **Adaptive expert placement from observed routing.** Expert profiles are cached in `~/.cache/rusting_strata`, and the **decode hot set is kept across prompts** (v1.4.6). Source: README and v1.4.6 notes.
5. **Warm-up prefill at load** and **page-cache preload of the GGUF**, with a `MemAvailable` guard and parallel read (v1.4.3, v1.4.6 notes; USAGE §Page cache).
6. **KV cache quantization:**
   - `--kv q8|q4|q2`.
   - **TurboQuant** `--kv turbo4/3/2`: each 128-value block is signed-Walsh-Hadamard rotated, then quantized to Lloyd-Max 4/3/2-bit centroids. Q is rotated the same way and the output is de-rotated.
   - Independent `--k` / `--v` types.

   eomoe is f16 only (STATUS Phase 6). Source: USAGE §Flags.
7. **Lazy per-slot KV growth for dense models**: each slot starts at 512 tokens and doubles on demand. Also **batched multi-request forwards that read each expert once per step**, with slot state spilling to RAM. Source: USAGE §Server API.

**Speculative decoding** (eomoe has the Qwen3.8 MTP head only)

8. **Draft-free lookup drafting** with `--spec-type`: suffix, ngram-simple, ngram-map-k, ngram-mod and ngram-cache. It pays off for code edits that repeat the prompt, and it combines with MTP.
9. **Separate draft model** (`--draft-model`), including **DFlash/DFlash2 block-diffusion drafts**. These read target hidden states and propose a whole block for one batched verify. The block size adapts to acceptance.

Source for 8 and 9: USAGE §Flags.

**Tuning UX**

10. **`calibrate`**: a budgeted search of chunk size, draft count and short-prompt threshold. Results are saved per model, GPU and device-order, and keyed to the file size. **`--preset` TOML** files hold settings, and a `settings:` provenance line prints at load. Sources: https://github.com/RustingStudio/RustingStrata/blob/main/docs/CALIBRATION.md and USAGE.
11. **Auto-halving of the prefill chunk on VRAM OOM at load.** Source: USAGE §Flags.

**API surface**

12. **The raw `grammar` (GBNF) request field.** Its mask is checked only when the sampled token is rejected (v1.4.6). eomoe constrains only JSON and JSON-schema.
13. **Samplers**: presence and frequency penalties, DRY, `repeat_penalty` / `penalty_last_n`, and `--force-sampling`. eomoe ignores `repeat_penalty` (`src/server/ollama.rs:123`). Source: USAGE §Server API.
14. **Endpoints**:
    - `/props` (llama-server shape)
    - `/tokenize` and `/detokenize`
    - `/slots/{id}` save, restore and erase
    - `/metrics` (Prometheus)
    - `/api/stats`

    eomoe has none of these (grep of `src/`). Source: USAGE §Server API, §Prompt caching.
15. **Streaming tool-call arguments while they are written** for `<function=…>` formats (Qwen3.5/3.6/Coder), so clients can show long file writes live. Source: USAGE §Server API.
16. **Parking a conversation's state in host RAM** (`--cache-ram`) when an agent sends a side request (title, summary), then restoring it. eomoe has prefix-matched sequences and checkpoints, but no documented RAM-spill of a whole slot. Source: USAGE §Prompt caching.
17. **Operations**:
    - `--auto-unload SECS`: frees VRAM when idle and reloads on the next chat.
    - `--cors-origin`.
    - `--allowed-hosts`, a Host-header check when no key is set.
    - `--no-webui`.
    - Admin and customer keys with per-key prefix-cache isolation.
    - A persistent `usage.json` with `stats`.
    - A request body buffered as it arrives, under a 120 s deadline (slowloris defence).

    Sources: USAGE, https://github.com/RustingStudio/RustingStrata/blob/main/docs/HOSTING.md, and the v1.4.6 notes.
18. **Model switching by request `model` field**, plus `/api/load` and HF downloads from the web UI. eomoe deliberately declined this (STATUS "no kitchen sink").
19. **Vision (mmproj)**, **LoRA at run time**, and **MCP tools in the web chat page**. eomoe declined vision (STATUS).
20. **More architectures**:
    - GigaChat 4
    - Inkling 2
    - DeepSeek-V4.1
    - GLM-5.3-Flash
    - Hy4-flash
    - Kolibri
    - Recursive Flint
    - Qwen3.8-Flash-Next
    - Raon
    - Ternary Bonsai 2 PTQ1_0

    Source: https://github.com/RustingStudio/RustingStrata/blob/main/docs/MODELS.md

---

## 2. opencode

- **Current home:** `sst/opencode` redirects to **`anomalyco/opencode`**. The latest release is v2.4.4 (2026-12-03): https://github.com/anomalyco/opencode/releases. Note that **v2 changed the config schema**: the key is `providers` (plural), the provider package is `package`, and endpoint options go under `settings`. Older v1 blog posts that use `provider` / `npm: "@ai-sdk/openai-compatible"` / `options.baseURL` are stale.
- **Config files** are `opencode.json` or `opencode.jsonc` (JSONC is allowed):
  - Global: `~/.config/opencode/`.
  - Per project: the project dir or its `.opencode/`.
  - System: `/etc/opencode`.

  Files merge from the farthest directory to the closest. Source: https://opencode.ai/docs/config/
- **Custom OpenAI-compatible provider** (the official example from https://opencode.ai/docs/models/, source at https://github.com/anomalyco/opencode/blob/dev/services/site/src/docs/content/models.mdx):

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "model": "eomoe/local-code",
  "providers": {
    "eomoe": {
      "name": "eomoe",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8080/v1", "headerTimeout": 600000 },
      "models": {
        "local-code": {
          "modelID": "local-code",
          "capabilities": { "tools": true, "input": ["text"], "output": ["text"],
                            "reasoning": { "supported": true } },
          "limit": { "context": 32768, "output": 8192 }
        }
      }
    }
  }
}
```

- **Limits:**
  - `limit.context` and `limit.output` set the window and the output cap.
  - Automatic compaction uses `limit.input`, capped at `limit.context`.
  - **For a model not in the catalog, opencode assumes a 200,000-token context and 32,000 output, plus image input and tool support.**

  So an eomoe launcher must write `limit.context` = `--ctx-size`, the same reason `CLAUDE_CODE_MAX_CONTEXT_TOKENS` is set. Source: https://opencode.ai/docs/models/
- **Which API:** `@opencode/ai/providers/openai-compatible` posts to **`/chat/completions`**. The `…/openai-compatible/responses` package posts to `/responses`. Sources: https://github.com/anomalyco/opencode/blob/dev/packages/ai/src/protocols/openai-compatible-chat.ts and https://github.com/anomalyco/opencode/blob/dev/packages/ai/src/protocols/openai-compatible-responses.ts. eomoe serves both.
- **Request fields it can send** (from the shared OpenAI Chat schema, https://github.com/anomalyco/opencode/blob/dev/packages/ai/src/protocols/openai-chat.ts):
  - `tools`, `tool_choice`, `parallel_tool_calls`
  - `stream_options.include_usage`
  - `max_completion_tokens` (the default; `settings.maxTokensField` can switch it to `max_tokens`)
  - `reasoning_content` on replayed assistant messages, and in streamed deltas
  - `usage.prompt_tokens_details.cached_tokens`

  eomoe already reads `max_completion_tokens` and `reasoning_content` (`src/server.rs:250,670`).
- **Timeouts:** opencode waits 5 min for response headers by default (`settings.headerTimeout`) and 15 min between chunks (`chunkTimeout`). A long local prefill must either send headers early (eomoe streams SSE headers and keep-alives) or the user raises `headerTimeout`. Source: https://opencode.ai/docs/providers/ (Timeouts). Strata's docs name OpenCode as a client that times out waiting for headers when queued (USAGE §Server API).
- **Local discovery:** Ollama (`127.0.0.1:11434`, native API), LM Studio (`:1234`) and vLLM (`:8000`, using `/health` and `max_model_len`) are auto-discovered. Source: https://opencode.ai/docs/models/
  - **Option without an eomoe launcher:** run eomoe on port 11434. opencode would then discover it through its Ollama API (`/api/tags`, `/api/show`) and read context and tool capability from it.
  - **Explicit option:** an `eomoe opencode` launcher that writes the provider block above, via `OPENCODE_CONFIG_CONTENT` or a temp config.

  The env-var mechanism is not documented on the config page, so it is **[unverified]**.
- **Server-side needs:** none beyond what eomoe already has: chat completions plus tools, streaming usage, `reasoning_content`, early headers and keep-alive. Optional: accept `strict: false` in tool definitions (opencode adds it where it is supported, `openai-chat.ts`).

---

## 3. "Hermes"

**Most likely: Nous Research's Hermes Agent**, https://github.com/NousResearch/hermes-agent. It is MIT-licensed, ~268K stars, and v0.23.6 came out 2026-12-02 (https://github.com/NousResearch/hermes-agent/releases). The repo describes it as "The agent that grows with you": a CLI/TUI/desktop agent with gateways, memory, skills and tools.

- **Custom endpoint:** run `hermes model`, choose "Custom endpoint", and enter the base URL, key and model. Or edit `~/.hermes/config.yaml` directly:

```yaml
model:
  default: local-code
  provider: custom
  base_url: http://127.0.0.1:8080/v1
  api_key: local          # or key_env: EOMOE_API_KEY
  context_length: 65536   # optional pin; else auto-detected
```

  Source: https://github.com/NousResearch/hermes-agent/blob/main/website/docs/integrations/providers.md (Custom & Self-Hosted). Named entries under `providers:` take `transport: chat_completions | anthropic_messages | codex_responses`, plus `context_length`, `extra_body` and `extra_headers` (same page). So Hermes could also use eomoe's Messages or Responses API.
- **API needs:**
  - `/v1/chat/completions` with native `tools` and `tool_choice: "auto"`. Tool calls printed as text are not recognized.
  - Structured reasoning fields are preserved (`reasoning_content`).
  - `/model custom` lists `/models` and auto-selects the only model.

  Source: same page.
- **Context-window floor: Hermes refuses windows below 64,000 tokens at startup.** With llama-server `-np 4`, it counts the window per slot. **eomoe's default 32K fails this**, so an `eomoe hermes` launcher must start the server with `--ctx-size ≥ 65536`. Source: same page, Ollama and llama.cpp sections.
- **Context detection** uses this resolution chain:
  1. `model.context_length`.
  2. Per-provider model config.
  3. A cache.
  4. The endpoint's `/models`.

  For llama.cpp, Hermes reads `/props` → `default_generation_settings.n_ctx` (`agent/model_metadata_llamacpp.py`: https://github.com/NousResearch/hermes-agent/blob/main/agent/model_metadata_llamacpp.py). Its generic reader also accepts `n_ctx` nested under `meta` (`agent/model_metadata.py`: https://github.com/NousResearch/hermes-agent/blob/main/agent/model_metadata.py). eomoe's `/v1/models` already returns `meta.n_ctx` (`src/server.rs:1286`), so detection should work. **Adding `/props`** (also used by Strata for "llama.cpp provider" clients) would make it robust.
- **Output cap:** Hermes sends no `max_tokens` to custom endpoints, so the server default applies. It stops repetition loops client-side after about 130K characters (providers.md, Context Length Detection). eomoe should therefore have a sane default cap or EOG handling. It already stops at ctx.

**Alternative meaning: the Hermes model family** (Nous). The newest are Hermes 4.3 36B (2025-11, with an official GGUF) and Hermes 4 14B. Nous's newest LLM upload is Arete-27B (2026-11-06). Source: https://huggingface.co/api/models?author=NousResearch&sort=createdAt&direction=-1
- **Tool-call format:** ChatML plus `<tool_call>{"name":…,"arguments":…}</tool_call>`, the format introduced with Hermes 2 Pro (https://huggingface.co/NousResearch/Hermes-2-Pro-Llama-3-8B). vLLM calls this parser `hermes` and uses it for Qwen 2.5 too (Hermes Agent providers.md, vLLM section).
- eomoe's Qwen-family tool parser already handles `<tool_call>` JSON. Hermes 4.3 36B is a **dense** 36B (Seed-OSS base: https://huggingface.co/NousResearch/Hermes-4.3-36B), so it would be slow on 8 GB: about 20 GB at Q4, mostly read from RAM per token **[derived]**.

---

## 4. OpenClaw (formerly Clawdbot → Moltbot)

- **What it is:** an MIT-licensed, self-hosted personal AI assistant. One "Gateway" connects it to WhatsApp, Telegram, Slack, Discord, iMessage, Signal, Teams and 20+ other channels, plus native apps. About 396K stars; latest release 2026.12.1 (2026-12-02). Sources: https://github.com/openclaw/openclaw and https://github.com/openclaw/openclaw/releases. Name history: it was Clawdbot until Anthropic's trademark request in January 2026, then Moltbot, then OpenClaw (https://github.com/openclaw/openclaw/blob/main/docs/start/lore.md).
- **Config:** JSON5 at `~/.openclaw/openclaw.json`, or `OPENCLAW_CONFIG_PATH`. Source: https://github.com/openclaw/openclaw/blob/main/docs/gateway/configuration.md
- **Local OpenAI-compatible server** (https://github.com/openclaw/openclaw/blob/main/docs/gateway/local-models.md):

```json5
{
  agents: { defaults: { model: { primary: "eomoe/local-code" } } },
  models: {
    mode: "merge",
    providers: {
      eomoe: {
        baseUrl: "http://127.0.0.1:8080/v1",
        apiKey: "eomoe-local",            // any marker is accepted on loopback/LAN
        api: "openai-completions",         // or "openai-responses" / "anthropic-messages"
        timeoutSeconds: 300,
        models: [{ id: "local-code", name: "eomoe", reasoning: true, input: ["text"],
                   cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
                   contextWindow: 32768, maxTokens: 8192,
                   compat: { toolSchemaProfile: "llamacpp" } }],
      },
    },
  },
}
```

  Non-interactive setup: `openclaw onboard --non-interactive --accept-risk --skip-health --auth-choice custom-api-key --custom-base-url http://127.0.0.1:8080/v1 --custom-provider-id local --custom-compatibility openai`. Setup lists models from `/v1/models` (same page).
- **Available `api` adapters:**
  - `openai-completions`: chat completions; the default when `baseUrl` is set.
  - `openai-responses`
  - `anthropic-messages`
  - `ollama`
  - and others

  Source: https://github.com/openclaw/openclaw/blob/main/docs/gateway/config-tools/custom-providers.md. The **Ollama adapter uses the native `/api/chat`, not `/v1`**, and its docs warn that `/v1` breaks tool calling (https://github.com/openclaw/openclaw/blob/main/docs/providers/ollama.md). eomoe serves `/api/chat`, so `api: "ollama"` with `baseUrl: "http://127.0.0.1:8080"` is a second route **[untested]**.
- **API needs and quirks** (local-models.md; custom-providers.md):
  - Native structured `tool_calls`. Tool calls emitted as text are refused, and OpenClaw's docs say to fix the server's template and parser rather than work around it.
  - A setup check runs a real tool call, and the docs recommend a two-step tool task.
  - Context below 16,384 tokens is skipped or warned about.
  - `stream_options.include_usage` is requested on loopback endpoints.
  - Structured content-part arrays in `messages[].content`. Fall back with `compat.requiresStringContent` if unsupported.
  - Extra message keys. Fall back with `compat.strictMessageKeys`.
  - **Tool schemas can carry `pattern` / `maxLength` up to 65,536**: the `cron` tool's `trigger.script`. When llama.cpp compiles tool arguments into GBNF these blow up, hence `toolSchemaProfile: "llamacpp"`. eomoe does not grammar-constrain tool arguments, so this is likely moot, but worth a test.
  - Local routes automatically use **Tool Search**, which defers tool schemas to shrink the prompt.
  - It uses `tool_choice: "required"` as an optional override.

---

## 5. New open-weight candidates (since 2026-11-25), fit for 8 GB VRAM + 64 GB RAM

This section only adds what `docs/research/open-models-vs-opus.md` (2026-11-29) does not cover. The scan used the HF API sorted by `createdAt` for the major orgs and quantizers (for example https://huggingface.co/api/models?author=unsloth&sort=createdAt&direction=-1). llama.cpp support was checked against `src/llama-arch.cpp` on master (https://github.com/ggml-org/llama.cpp/blob/master/src/llama-arch.cpp), which lists `flint`, `inkling2`/`inkling2_loop`, `mellum`, `minicpm5_moe` and `hy_v4_flash`, but no GigaChat 4 arch.

### 5a. Released inside the window

| Model | Released | Shape | Coding evidence (vendor unless noted) | GGUF / llama.cpp | Fit | Verdict |
|---|---|---|---|---|---|---|
| **Recursive Flint 1.1** | 2026-12-02 (https://huggingface.co/RecursiveSI/flint-v1.1) | **39.8B / ~2.5B active**. 49 layers (2 dense + 47 MoE), 256 experts top-6 plus 1 shared. 35 SWA(513) + 14 full-attention layers, with attention sinks, per-head QK-norm, and no RoPE on the global layers. 32Q/4KV at d=128, 262K ctx, Apache-2.0 (same card) | TB 2.1 **64.5**, SWE-bench Verified **76.6**, SWE-bench Pro v2 91.5 (mini-swe-agent). ≤0.4% unexecutable tool calls across Claude Code, Codex, Cline and Pi. NVFP4 costs 1.2 points of solve rate (same card) | ggml-org official: Q4_K_M 23.4 GB, NVFP4 22.6 GB, Q8_0 42.4 GB (https://huggingface.co/ggml-org/Flint-v1.1-GGUF). Unsloth UD-Q4_K_XL 25.1, UD-Q3_K_XL 18.5 (https://huggingface.co/unsloth/flint-v1.1-GGUF). Arch `flint`, merged in PR #30928 on 2026-10-21 (https://github.com/ggml-org/llama.cpp/pull/30928). Tool-grammar PR #32107 still open (https://github.com/ggml-org/llama.cpp/pull/32107) | **Excellent**: 23 GB in RAM, 2.5B active is less than Qwen3.6's 3B, and the KV is small (only 14 global layers × 4 KV heads) **[derived]** | **Top new pick.** Close to gpt-oss in architecture (sinks plus SWA, which eomoe already implements) plus the qwen-style MoE path. Flint 1.0 (2026-10-21, https://huggingface.co/RecursiveSI/flint) was also missing from the earlier doc. Strata supports Flint (MODELS.md) |
| MedGemma 2 26B-A4B | 2026-12-01 (https://huggingface.co/google/medgemma-2-26B-A4B-it) | `gemma4` arch (GGUF metadata) | Medical, not coding | https://huggingface.co/ggml-org/medgemma-2-26B-A4B-it-GGUF | Same as gemma-4-26B | Free on eomoe's gemma4 path. Not a coding target |

### 5b. Released just before the window but missing from the earlier doc

| Model | Released | Shape | Evidence | GGUF / llama.cpp | Fit | Verdict |
|---|---|---|---|---|---|---|
| **Inkling 2 Mini** (Thinking Machines) | 2026-11-17 (https://huggingface.co/thinkingmachines/Inkling-2-Mini) | 26.4B / 3.4B active. 24 layers, and the **middle 12 run 3× with shared weights** (5.4B effective active). Multimodal, 1M ctx, Apache-2.0 | SWE-bench Verified **79.2** (bash only), against 77.8 for Qwen3.8-27B in the same table (same card) | unsloth and ggml-org GGUFs (https://huggingface.co/unsloth/Inkling-2-Mini-GGUF). Arch `inkling2`/`inkling2_loop` is in master. A looped-arch follow-up PR is open (https://github.com/ggml-org/llama.cpp/pull/32695) | ~15-17 GB at Q4 **[derived]**. Looping means 3× compute on 12 layers per token | **Strong candidate.** Strong claimed numbers, and Strata already optimises it (v1.4.5) |
| MiniCPM5-15B-A2.5B (OpenBMB) | 2026-11-18 (https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) | 15B / 2.5B, 28 layers, 160 experts top-16 plus 1 shared, "prefetch-routing training", 512K ctx, Apache-2.0 | Claims to beat Qwen3.6-35B-A3B overall. AA-Index 11, ranked #1 under 20B (vendor) | bartowski GGUF 2026-12-03 (https://huggingface.co/bartowski/MiniCPM5-15B-A2.5B-GGUF). Arch `minicpm5_moe` is in master. XML tool-call recovery PR open (https://github.com/ggml-org/llama.cpp/pull/32746) | ~9 GB at Q4: **may fit almost entirely in 8 GB VRAM** **[derived]** | Worth a look. Its trained router prefetch matches eomoe's prefetch design |
| Mellum 2.1 12B-A2.5B Instruct/Thinking (JetBrains) | 2026-11-13 (https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Instruct) | 12B / 2.5B, Apache-2.0, coding-specialised, RL-trained in real repos | SWE-bench Verified **40.4** (card model-index) | Arch `mellum` is in master. bartowski GGUF (https://huggingface.co/bartowski/Mellum2.1-12B-A2.5B-Instruct-GGUF) | Fits mostly in VRAM | Weak on SWE-V. Possibly useful as a fast sub-agent model only |
| GigaChat 4 37B-A4B (Sber) | 2026-11-20 (https://huggingface.co/ai-sage/GigaChat4-37B-A4B) | 37B / 4B. 24 GDN + 8 MLA-with-DSA layers, 192 experts top-8 plus 1, 1M ctx, MTP | No coding numbers checked | Official GGUF (https://huggingface.co/ai-sage/GigaChat4-37B-A4B-GGUF), but **llama.cpp support is an open PR** (https://github.com/ggml-org/llama.cpp/pull/32767) | Fits | **Skip: non-commercial license** (`noncommercial-license-1.0`, same card) |
| Hy4-flash (Tencent) | 2026-11-17 (https://huggingface.co/tencent/Hy4-flash) | ~219B params (GGUF metadata, https://huggingface.co/bartowski/Hy4-flash-GGUF) | — | Arch `hy_v4_flash` is in master | Does not fit 55 GB at sane quants | Skip |

**Updated ranking suggestion** (to sit alongside §4 of `open-models-vs-opus.md`):
1. **Flint 1.1**: best claimed coding numbers per active parameter, an official ggml-org Q4_K_M, an architecture close to eomoe's gpt-oss and Qwen MoE paths, and Apache-2.0.
2. **Inkling 2 Mini**: strong claimed SWE-V, but it needs the looped-layer graph and has an open upstream follow-up.
3. **MiniCPM5-15B-A2.5B**: small enough to be almost VRAM-resident.

None has an independent agentic benchmark yet. All the numbers above are vendor-reported.
