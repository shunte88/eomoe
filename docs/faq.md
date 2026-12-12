# FAQ: hardware, coding ability, long sessions

Answers as of 2026-11-29. Measured numbers come from [STATUS.md](../STATUS.md) (RTX 5060 8 GB, PCIe 4.0 x8, Ryzen 9 5900XT, 30 GB DDR4). Anything not measured is marked as an estimate.

## Which GPUs work?

NVIDIA only. The kernels are CUDA with tensor-core `mma` instructions; there is no AMD, Intel, Vulkan or ROCm backend, and none is planned.

- Release builds carry kernels for sm_80 and newer (Ampere, Ada, Hopper, Blackwell), plus experimental sm_75 (Turing, RTX 20xx): `EOMOE_CUDA_ARCH=75,80,86,89,90,100,120`.
- sm_75 is experimental. Turing lacks some tensor-core instructions and has 64 KB of shared memory per block, so it runs slower fallback code. On a simulated Turing setup, 41 of the 43 test suites pass. The other two (gemma-4 long prompts, Flint draft checks) are a little over their accuracy limits, but the top token never changes. It has not been run on a real RTX 20xx card yet.
- Development and every gate run on an sm_120 card (RTX 5060). Ampere cards such as the RTX 3050 get compiled kernels, but they have not been run on real Ampere hardware yet.
- 8 GB of VRAM is the design target.

## Where do the weights live? VRAM or shared memory?

Both, split explicitly. This is not Windows "shared GPU memory".

- **VRAM:** attention, shared and embedding weights, the KV cache, and a cache of experts that fills the rest of VRAM.
- **System RAM:** the GGUF file is memory-mapped, and the experts (most of a MoE model) are served from RAM.
- **PCIe:** experts that miss the VRAM cache are copied over PCIe on a copy stream that overlaps compute.
  - Decode predicts the next layer's experts and prefetches them.
  - Large prompts upload each expert at most once per layer for the whole prompt, not once per token.
- **Pinned RAM:** experts copy fastest from page-locked ("pinned") RAM. eomoe pins all of them if they fit with 4 GB to spare, otherwise half of what is left after that 4 GB, and the rest are read from the memory-mapped file. It reads free RAM from Linux (including systemd and container limits) and from Windows (free RAM and the commit charge left).
  - Still out of memory (often reported as a CUDA out-of-memory error, for example with other big programs open)? Cap it: `EOMOE_PIN_MIB=8192` pins at most 8 GB. Under 1024 (for example `EOMOE_PIN_MIB=0`) turns pinning off.

## Is GDDR6 (e.g. an RTX 3050 8 GB) a big limiter?

Not the main one.

- **PCIe link:** decode on a MoE model is bound mostly by experts crossing PCIe and by RAM bandwidth. The 3050 and the 5060 both use PCIe 4.0 x8.
- **Compute:** the 3050's smaller compute matters most for prompt processing (prefill).
- **Estimate, not measured:** expect noticeably lower prefill than our numbers, and a smaller drop in decode.

## How much RAM, and does the SSD matter?

- **RAM:** the whole model should fit in RAM with room to spare. Qwen3.6-35B-A3B at Q4_K_M is 20.5 GB, so 32 GB works and 64 GB is comfortable. 64 GB also leaves room for larger models such as Qwen3-Coder-Next (48.5 GB at Q4; not supported yet).
- **RAM speed:** it matters for decode, and DDR4-3600 is fine.
- **SSD:** it only sets load time. Once the mapped file is in the page cache, the disk is idle. A dedicated NVMe is nice, not required.

## How good is it at coding?

That depends on the model; eomoe is the engine. Supported today:

| Model | Prefill / decode tok/s (eomoe) | Notes |
|---|---|---|
| Qwen3.6-35B-A3B | 1467 / 69.8 | Thinking model. Claude Code and Codex smoke tests pass |
| Qwen3-Coder-30B-A3B | 1325 / 59.5 | Coding-tuned. Claude Code and Codex smoke tests pass |
| gpt-oss-20b | 1881 / 51.4 | Guesses paths with the full Claude Code tool set. Use `--tools "Read,Edit"` |
| GLM-4.7-Flash | 977 / 35.6 | Thinking model |

These models do well on bounded tasks: read a file, find a bug, edit, run a test. They are well below frontier hosted models on long multi-step jobs, so expect to supervise more and to split work into smaller tasks.

## Is it ready for long Claude Code sessions?

**What works (verified, Qwen3.6):**
- Claude Code and Codex complete edit tasks.
- The first turn reads Claude Code's ~19K-token prompt in about 16 s.
- Follow-up turns resume from the prompt cache in 0.4–2 s.
- Decode runs at 48–55 tok/s.
- **88-minute soak (2026-11-29):** a single Claude Code session ran at 128K context and built a 5-stage calculator from specs. Every stage passed hidden unit tests on the first try, and the context grew to 96K tokens.
  - At 96K context, follow-up turns start in 0.3–0.6 s and decode runs at about 34 tok/s.
- Thinking is capped at 8192 tokens by default (`--reasoning-budget`). Uncapped, Qwen3.6 once thought for 32K tokens in one reply.

**Known limits:**
- **Context headroom.** The default context is 32K tokens, and Claude Code's own prompt takes about 19K of it. That leaves roughly 13K for the work itself.
  - Claude Code compacts its context when it runs out. Each compaction costs a summary plus a fresh prompt read, and loses detail.
  - Raise it with `--ctx-size 131072` for long sessions. That fits on an 8 GB card for Qwen3.6, and the expert cache shrinks to make room.
- **Long-context speed** at 115K prompt tokens (128K context): 625 tok/s prefill and 38 tok/s decode. At 57K: 910 / 49.
- **Model quality** is the real ceiling for long autonomous jobs.

## FP8 models?

Not yet. eomoe reads GGUF quantizations (Q4_K, Q6_K, Q8_0, MXFP4) and has no FP8 weight path. Native FP8 tensor-core math needs Ada (sm_89) or newer. Ampere cards such as the RTX 3050 would have to convert FP8 weights on the fly, so FP8 builds would be fastest on newer cards.
