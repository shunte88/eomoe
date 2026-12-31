<p align="center">
  <img src="assets/eomoe.webp" alt="eomoe man, the everyman MoE superhero" width="320"/>
</p>

# eomoe - everyman's own MoE: big open models on one 8 GB GPU

A single-binary Rust server that runs mixture-of-experts and hybrid models (Q4_K_M / Q4_0 / MXFP4 / NVFP4 / IQ2_XXS / IQ2_S / IQ2_M / ternary Q2_0 GGUF) on one 8 GB GPU: Qwen4-35B-A3B, Qwen3.6-35B-A3B, Qwen3-Coder-30B-A3B, Qwen3-Coder-Next, gpt-oss-20b, GLM-4.7-Flash, gemma-4-26B-A4B, Gemma 4 31B, Qwen3.8-27B, Qwen3.8-Flash-Next (125B-A6B), Ling-3.0-flash (124B-A5.1B), Ternary-Bonsai-2.5-27B, Nemotron 3.5 Bolt (74B-A9B), Nemotron 3 Nano (30B-A3B), Muse Glimmer 1.5 (30B dense), Qwen3-14B (dense) and Recursive Flint 1.1 (40B-A2.5B). It speaks the same HTTP APIs as llama-server, so Claude Code, Codex and OpenAI clients work unchanged.

NVIDIA GPUs only (CUDA, sm_80 and newer; sm_75 / RTX 20xx is experimental, slower, and not yet tested on a real card); there is no AMD, Vulkan or ROCm backend. Hardware, coding ability and long-session questions: [docs/faq.md](docs/faq.md).

Experts live in RAM (models bigger than RAM read the rest from NVMe). The ones in use are cached in VRAM, and misses are streamed over PCIe while compute runs. Prefill / decode tok/s on an RTX 5060 8 GB, measured with `tools/bench.py` (~5K-token prompt, 128 tokens out; details in [STATUS.md](STATUS.md)). eomoe leads on 31 of the 34 numbers, ties one and trails on two (decode on dense Qwen3.8, prefill on dense Bonsai by 1%):

| Model | eomoe | Best tuned llama.cpp | RustingStrata v1.4.2 |
|---|---|---|---|
| Qwen3.8-Flash-Next (125B-A6B qwen4exp, UD-IQ2_XS, 64 GB RAM, 7K-token prompt) | **604 / 23.7** | 363 / 21.2 | does not load (pre-tokenizer) |
| Ling-3.0-flash (124B-A5.1B bailingmoe3, IQ2_M, 64 GB RAM) | **905 / 44.7** | 420 / 29.2 | does not load (pre-tokenizer) |
| Qwen4-35B-A3B (hyper-connections, n-gram engram, QSA sparse attention) | **1094 / 53.3** | 317 / 33.4 | does not load (pre-tokenizer) |
| Qwen3.6-35B-A3B | **1542 / 72.6** | 990 / 49.9 | 1308 / 62.7 |
| Qwen3-Coder-30B-A3B | **1533 / 70.2** | 935 / 39.6 | loads, replies empty |
| gpt-oss-20b | **2272 / 50.0** | 1804 / 44.7 | does not load |
| GLM-4.7-Flash | **1105 / 35.5** | 863 / 29.2 | does not load |
| Qwen3-Coder-Next (80B-A3B, 64 GB RAM) | **1048 / 45.0** | 389 / 26.1 | does not load |
| Nemotron 3.5 Bolt (74B-A9B Mamba-2 hybrid, 24 GB GGUF) | **806 / 34.2** | 480 / 32.2 | not tested |
| Nemotron 3 Nano (30B-A3B Mamba-2 hybrid, Q4_K_M, `--parallel 1`) | **818 / 34.6** | 265 / 28.5 | not tested |
| Recursive Flint 1.1 (40B-A2.5B, sliding window + sinks) | **1441 / 51.4** | 293 / 44.2 | not tested |
| Ternary-Bonsai-2.5-27B (dense, Q2_0) | 783 / **26.6** | **793** / 23.3 | not tested |
| Qwen3.8-27B (dense, MTP drafts on both) | **470** / 7.0 | 306 / **7.3** | not tested |
| gemma-4-26B-A4B (Q4_0, dense MLP + 128 experts) | **1424 / 55.7** | 537 / 36.9 | not tested |
| Gemma 4 31B (dense, Q4_K_M, `--parallel 1 --ctx-size 4096`) | **397** / 2.3 | 239 / 2.3 (tie) | not tested |
| Muse Glimmer 1.5 (30B dense, official Q4_K, `--parallel 1`) | **529 / 11.7** | 318 / 3.3 | not tested |
| Qwen3-14B (dense, official Q4_K_M, `--parallel 1`) | **1060 / 10.3** | 1058 / 9.8 * | out of VRAM |

\* Two llama.cpp settings: `-ngl 30 -ub 1024 -b 2048` gives the best prefill (1058, decode 9.7); `-ngl 30` gives the best decode (842 prefill, 9.8).

Plain Strata (v0.2.45, engine 0.1.97, set up the way its own installer does, best of the settings tried) on the same box and prompt. It runs 3 of these models from our GGUF files:

| Model | eomoe | Strata |
|---|---|---|
| Qwen4-35B-A3B (Strata's strata-q4-lite engine, its trunk view and pack of our GGUF) | 1094 / 53.3 | **2410 / 80.0** |
| Qwen3.6-35B-A3B (`--kv int8`; 8 GB leaves Strata almost no VRAM for experts) | **1542 / 72.6** | 387 / 37.7 |
| Muse Glimmer 1.5 (`--prefill-chunk 1024`, larger chunks run out of VRAM) | 529 / **11.7** | **735** / 3.3 |

Strata leads clearly on Qwen4 and on Glimmer prefill. Those are the next targets. Qwen3.8-Flash-Next needs Strata's own GSQ-RCO build rather than the Unsloth file used here, so it is not compared yet.

Models without an MTP head draft from the conversation itself (prompt lookup, as llama.cpp's n-gram drafts): when the last eight tokens appeared earlier, the tokens after them are verified in one step (seven at first, fewer after a miss). Code rewrites decode 2x faster (Coder-30B 45 → 90 tok/s, 95% of drafts kept), with the same output as plain decoding up to batched-numerics near-ties (gated: top-5 logprobs within 0.01); prose rarely drafts, so it runs at plain speed. Drafting runs while one reply is being written; with several at once each decodes plainly.

The KV cache is q8_0 by default (`--kv-type`): half the VRAM of f16, within 1.2x of the f16 oracle floor on every gated model, and the freed VRAM goes to the expert cache (Coder-30B at 32K: 54 → 65 tok/s decode, same output). It also makes 64K context fit on Coder-30B, where f16 runs out of VRAM. `q4_0` is lossier and opt-in.

Default context is 32K tokens. A Claude Code fix-a-bug session on Qwen3.6 (19K-token prompt) takes 29 s. Claude Code needs 64K+ context to avoid constant compaction: tuned setups per model are in [examples/claude-code](examples/claude-code/README.md).

## Quick start

```bash
cargo build --release
./target/release/eomoe install          # model + Claude Code / Codex clients
./target/release/eomoe serve            # leave running (127.0.0.1:8080)
./target/release/eomoe claude           # Claude Code on the local server
./target/release/eomoe codex            # Codex CLI on the local server
./target/release/eomoe opencode         # opencode on the local server
./target/release/eomoe openclaw chat    # OpenClaw on the local server
./target/release/eomoe hermes           # Hermes Agent on the local server (needs serve --ctx-size 65536)
./target/release/eomoe grok             # Grok Build on the local server
./target/release/eomoe top              # live dashboard: requests, cache hits, tok/s, memory
./target/release/eomoe check            # streamed smoke test of both APIs
```

![eomoe top: five replies being written at once on Qwen3-Coder-30B](assets/top-busy.png)

`install` also installs Hermes Agent from its lockfile if `git` and `uv` are on PATH; otherwise `eomoe hermes` runs a `hermes` already on PATH. A Hermes bug-fix session on Qwen3.6 at 64K takes 35 s.

`eomoe grok` runs Grok Build (install it with xAI's `curl -fsSL https://x.ai/cli/install.sh | bash`). eomoe gives it its own config under eomoe's home, so your `~/.grok` settings and xAI login are left alone and no xAI account is needed. Headless: `eomoe grok -p "fix the failing test" --yolo`. A Grok Build bug-fix session on Coder-30B at 64K takes 42 s.

`install` reuses an existing reference install (`~/.local/share/local-code-llm`) instead of downloading again. eomoe's own home is `$EOMOE_HOME`, by default `~/.local/share/eomoe`.

## HTTP API

The API is wire-compatible with llama-server (`e6443bd`). The gates in `tests/phase5_golden.rs` diff it against captured oracle traffic (`tests/golden/api.json`).

| Endpoint | API |
|---|---|
| `POST /v1/chat/completions` | OpenAI chat: tools, streaming, `stream_options.include_usage`, `timings` |
| `POST /v1/responses` | OpenAI Responses (Codex) |
| `POST /v1/messages`, `/v1/messages/count_tokens` | Anthropic Messages (Claude Code) |
| `POST /v1/completions` | OpenAI text completions: raw prompt (string or token ids), streaming |
| `POST /completion`, `/infill` | llama.cpp native completion and fill-in-the-middle (`input_prefix`, `input_suffix`, `input_extra`), for llama.vim / llama.vscode |
| `POST /api/chat`, `/api/generate`; `GET /api/tags`, `/api/ps`, `/api/version`; `POST /api/show` | Ollama API, for tools that only speak Ollama (`OLLAMA_HOST=127.0.0.1:8080 ollama run local-code`) |
| `GET /v1/models`, `/health` | |
| `GET /` | Minimal web chat page |

`/chat/completions`, `/responses` and `/models` are also served without the `/v1` prefix, and `/v1/responses/input_tokens` counts tokens for Codex.

Structured output: `response_format` with `json_object` or `json_schema` (also Responses `text.format`) constrains sampling to valid JSON. The supported schema subset is `type`, `properties`, `required`, `additionalProperties` (absent means false when `properties` is given, as llama.cpp), `items`, `enum`, `const`, `anyOf`/`oneOf` and `$ref` into the same schema (`$defs`), which covers Pydantic models. Other keywords (`allOf`, `pattern`, `minItems`, formats) are accepted but not enforced. `logit_bias` (`{"<id>": bias}` or `[[id, bias]]`, `false` bans) is honoured too.

```python
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
print(c.chat.completions.create(model="local-code", messages=[{"role": "user", "content": "hi"}]).choices[0].message.content)
```

The prompt prefix is reused across requests (KV cache), so agent follow-up turns only prefill the new tokens.

## Configuration

Settings come from flags, environment variables, or a YAML file (`--config`, or `EOMOE_CONFIG_PATH`). Flags override environment variables, which override the file. See `config.example.yaml` and `eomoe serve --help`.

| Flag | Env | Default |
|---|---|---|
| `--model` | `MODEL_FILE` | `<home>/models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf` |
| `--host` | | 127.0.0.1 |
| `--port` | `PORT` | 8080 |
| `--ctx-size` | `CTX_SIZE` | 32768 |
| `--cache-mib` | `MOE_CACHE_MIB` | all free VRAM but 512 MiB of desktop headroom (an explicit size may use all but 128 MiB) |
| `--kv-type` | `KV_TYPE` | `q8_0`: `f16`, `q8_0` or `q4_0` (lossier: fine on Qwen3.6, visibly off on gemma4, Flint and gpt-oss). GLM's MLA cache stays f16; the Nemotron models (Bolt, Nano) ignore it |
| `--moeexperts` | `MOE_EXPERTS` | the model's (Qwen3-Coder 8, gpt-oss and GLM 4): fewer experts per token is faster at some quality cost (Qwen3-Coder at 4: ~1.6x decode, 80% of greedy choices kept, one gate run) |
| `--lora` / `--lora-scale` | `EOMOE_LORA` / `EOMOE_LORA_SCALE` | none / 1: a llama.cpp LoRA adapter GGUF, merged into the weights at load (same speed). F16, BF16, F32 or Q8_0 (Unsloth's default). QLoRA adapters are plain LoRA adapters and load the same way; Qwen4 adapters for `attn_qkv` + `attn_gate` (or `ssm_beta` + `ssm_alpha`) fold into the fused base matrix. Attention and dense weights only, not routed experts, the token embedding, aLoRA or Nemotron. Gated on Qwen4-35B-A3B with the Pi-LoRA and Pi-Hermes (QLoRA) adapters |
| | `EOMOE_INT8_EXPERTS` | off. `1` runs Q4_K expert prompts on int8 tensor cores (activations rounded to 8 bits, as llama.cpp does): Qwen4 prefill 1447 -> 1511 tok/s, Qwen3.6 1591 -> 1673. Slightly lossy, so it has its own gates (0 flips on Qwen4 and Qwen3.6, mean up to 6% over the exact floor) |
| `--parallel` | `PARALLEL` | 4 (requests served at once; they share the KV pool, 1..=16) |
| `--queue-limit` | `QUEUE_LIMIT` | no limit (requests that may wait beyond `--parallel`; more get 503 "server busy") |
| `--req-timeout` | `REQ_TIMEOUT` | no limit (seconds per request, queueing included; then generation stops with finish reason `length`) |
| `--max-request-mb` | `MAX_REQUEST_MB` | 32 (larger request bodies get 413) |
| `--update` | `EOMOE_UPDATE` | `notify`: at start, one anonymous GitHub query logs a newer release. `auto` also installs it (SHA256SUMS-verified, used from the next start; never for source builds), `off` skips the check (package managers) |
| `--alias` | | `local-code` |
| `--api-key` | `LLAMA_API_KEY` | none (comma-separated keys; requests then need `Authorization: Bearer KEY` or `x-api-key: KEY`) |
| `--api-key-file` | `LLAMA_ARG_API_KEY_FILE` | none (one key per line, `#` comments) |
| `--ssl-key-file`, `--ssl-cert-file` | `LLAMA_ARG_SSL_KEY_FILE`, `LLAMA_ARG_SSL_CERT_FILE` | none (both set: HTTPS) |

The YAML file also takes `logging.level` (`RUST_LOG` overrides it).

Deployment: `docker compose up` reads `./config/config.yaml` and `./models` (it needs nvidia-container-toolkit). Or the release image: `docker run --gpus all -p 8080:8080 -v ~/models:/models:ro ghcr.io/shunte88/eomoe ./eomoe serve --host 0.0.0.0 --model /models/<file>.gguf` (on a CDI-mode toolkit, `--runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all` instead of `--gpus all`). `eomoe.service` is a systemd unit.

## Remote access

The server binds 127.0.0.1 by default. Ways to reach it from another machine:

- **SSH tunnel** (nothing to configure): on the laptop run `ssh -N -L 8080:127.0.0.1:8080 gpu-box`, then use eomoe as if it were local.
- **Tailscale:** run `eomoe serve --host <tailscale IP> --api-key KEY`. For HTTPS, `tailscale cert gpu-box.<tailnet>.ts.net` writes a key and a certificate; pass them as `--ssl-key-file` and `--ssl-cert-file`.
- **LAN:** run `--host 0.0.0.0 --api-key KEY` and preferably add TLS. Keys travel in headers, so use HTTPS outside a trusted network.

Auth matches llama-server: `/health`, `/v1/health` and the chat page at `/` stay open, and anything else without a valid key gets llama-server's 401 body.

On the client machine, `check`, `claude` and `codex` take `--url` and `--api-key` (`EOMOE_URL`, `EOMOE_API_KEY`):

```bash
eomoe claude --url https://gpu-box.example.ts.net:8080 --api-key KEY
```

For a self-signed certificate, trust it with `SSL_CERT_FILE=cert.pem` (`check`, `codex`) or `NODE_EXTRA_CA_CERTS=cert.pem` (`claude`).

Open `/` in a browser for a minimal chat page. It streams `/v1/chat/completions`; enter the key there if one is set.

## How it works

| Module | Role |
|---|---|
| `gguf.rs`, `tokenizer.rs`, `template.rs` | GGUF loader, BPE tokenizer, Jinja chat template. Byte-identical to llama.cpp |
| `qwen3moe.rs`, `quant.rs`, `cpu.rs` | Weight map and routing; the f32 CPU reference forward pass (the correctness oracle) |
| `gpu.rs`, `kernels/eomoe.cu` | CUDA engine. Kernels are plain `extern "C"` functions loaded by name, so an all-Rust kernel module can replace the `.cu` file |
| `expert_cache.rs` | VRAM expert cache: frequency-class LRU and next-layer prefetch |
| `generate.rs`, `toolcall.rs`, `server.rs`, `cli.rs` | Sampling, tool-call parsing, the HTTP API, the CLI |

Main techniques:
- **Expert cache:** experts are cached per layer group in VRAM. Uploads come from pinned RAM on a copy stream that overlaps compute.
- **NVMe tier:** when the experts don't fit in RAM (or under a cgroup memory limit), half of the free RAM is pinned, in whole layers, and the other layers are read from the mmap: the page cache keeps their hot experts, the rest come from disk. Flash-Next (40 GB of experts) decodes at 17.8 tok/s in a 30 GB limit and 12.2 in 20 GB, instead of failing to start.
- **Decode prefetch:** during decode, each layer runs the next layer's router on its own output to predict that layer's experts (84% recall) and prefetches them.
- **Prefill matrix multiplies:** tensor-core GEMM working directly on the Q4_K/Q6_K integers (MMQ-style), with exact weights and ~f32 activations.
- **Attention:** tensor-core FlashAttention-2 for prefill; split-K attention for long-context decode.

## Development

```bash
cargo test --release --lib
cargo test --release --test phase6_golden -- --ignored --nocapture --test-threads=1   # GPU gates; one model at a time
```

A phase is done only when its gate passes against the oracle and the evidence is in `STATUS.md`. The golden files come from the reference llama.cpp build via `tools/capture_*.py`. Requirements: Rust, the CUDA toolkit (`nvcc`; set `NVCC` to override its path), and an sm_120 GPU with 8 GB of VRAM. For other GPUs, set `EOMOE_CUDA_ARCH` (e.g. `89`).

## License and support

eomoe's own source is [MIT licensed](LICENSE). Distributed binaries may also include third-party components, run `eomoe about` for the components and their licenses.

MIT already covers commercial use, so building eomoe into a product needs no permission from me. If you want more than the license gives you - support, an integration, or an OEM arrangement - [open an issue](https://github.com/shunte88/eomoe/issues) and say what you need.


If eomoe helps power your projects, a link back is appreciated:

> Built on [eomoe - everyman's own MoE](https://github.com/shunte88/eomoe), © 2026 Stue Hunter. MIT licensed.

Bug reports, hardware test results, and useful pull requests are welcome. You can also [buy 
me a coffee](https://www.buymeacoffee.com/shunte88) or browse [Team Badger merchandise](https://www.zazzle.com/team_badger_t_shirt-235604841593837420).

