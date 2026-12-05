# Claude Code on eomoe: tuned setups

Claude Code's system prompt and tool list take about 20K tokens before you type anything.
At the 32K default context it compacts every few turns, and each compaction re-reads the
whole prompt from scratch. **Give it 64K or more.** `eomoe claude` reads the server's context
size and warns below 64K.

Two terminals: the server, then the client in your project directory.

## Nemotron 3.5 Bolt 74B-A9B: strongest model (775 / 34 tok/s on 8 GB)

```sh
eomoe serve --model ~/.local/share/eomoe/models/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf \
  --ctx-size 65536 --parallel 1
eomoe claude
```

- Mostly Mamba-2 layers, so its KV is small: 64K uses 7.1 of 8.1 GB.
- Verified on the v0.4.0 release binary with a headless bug-fix task:
  - At 64K: 1m13s, every follow-up served from the prompt cache.
  - At 32K: 6m03s. Claude Code compacted three times and re-read about 21K tokens each time.
- It serves one sequence, so subagents queue behind the main session.

## Qwen3.6-35B-A3B: fastest, verified for long sessions (1467 / 70 tok/s)

```sh
eomoe serve --model ~/.local/share/eomoe/models/Qwen3.6-35B-A3B-Q4_K_M.gguf --ctx-size 131072
eomoe claude
```

- An 88-minute soak at 128K built a 5-stage project from specs; every stage passed its hidden tests.
- At 96K of context, follow-ups start in 0.3-0.6 s and decode runs about 34 tok/s.
- 128K fits on 8 GB because the expert cache shrinks to make room (7.3 GB used). Since v0.5.0 the KV is q8_0 by default, half the size, so more of the 8 GB stays expert cache.
- Thinking is capped at 8192 tokens per reply by default (`--reasoning-budget`).

## Conversation setup

- **One task per session.** Local models are well below frontier models on long multi-step
  jobs. "Fix the failing test in X" works; "refactor the app" needs supervision. `/clear`
  between tasks keeps the prompt near 20K and the cache warm.
- **Say how to check the work.** "Run `pytest tests/test_x.py` and confirm it passes" gives the
  model a loop to close.
- **Keep CLAUDE.md short.** It is re-read every turn, and every token of it costs prefill.
- **Headless:** `eomoe claude -p "..." --allowedTools "Read,Edit,Bash" </dev/null`.
- **gpt-oss-20b** guesses paths with the full tool set; use `--tools "Read,Edit"`.
- **Codex:** `eomoe codex` works the same way. Its prompt is smaller (about 7K), so 32K is workable.
- **opencode:** `eomoe opencode` (headless: `eomoe opencode run --auto "..." </dev/null`). Its
  prompt is 7-12K; the hot box fix took 56 s on Qwen3.6 at 64K, every follow-up cached.
- **OpenClaw:** `eomoe openclaw chat` (headless: `eomoe openclaw agent --local -m "..." </dev/null`).
  It keeps its state in eomoe's home, adds the eomoe provider to its config there, and works in the
  current directory. Its prompt is ~11K; the hot box fix took 38 s on Qwen3.6 at 64K, every follow-up cached.
