# Open-weight models people compare to Claude Opus 5.5, and which eomoe should support next

Researched 2026-11-29. Every claim has a primary-source URL where one exists. **[unverified]** marks anything I could not confirm from a primary source. **[derived]** marks my own arithmetic, with the working shown. Benchmarks are **vendor-reported** unless labelled **independent**. Community reports are labelled **[anecdotal]**.

Target box: RTX 5060 8 GB (sm_120, PCIe 4.0 x8) + 64 GB DDR4 (~55 GB usable for weights). A second user has an RTX 3050 8 GB (sm_86). Dual-channel DDR4 reads at roughly 39-56 GB/s (see `cpu-moe.md` §0), and on 8 GB VRAM that bandwidth sets the decode speed.

## 0. The models the user named

| Name asked about | What exists | Evidence |
|---|---|---|
| **Qwen4** | **No open weights.** The only Qwen4 model is **Qwen4-Max**, released 2026-11-16. It is closed and API-only, 2.4T total / 71B active. Alibaba says "open-weight, smaller-scale models from the Qwen4 series will soon be released" but gives no sizes or dates. The Qwen org on Hugging Face has no `Qwen4*` repos. Repos such as `stealth-model/Qwen4` are third-party and are not weights from Qwen | https://www.alibabagroup.com/en-US/document-2060139246777270272 , https://huggingface.co/api/models?author=Qwen&search=Qwen4 (returns `[]`) , https://huggingface.co/stealth-model/Qwen4 |
| **Qwen3.8** | Exists. There are three open-weight models, **each with an official `-FP8` build**: **Qwen3.8-27B** (dense hybrid, 2026-08-05), **Qwen3.8-Flash-Next** (125B-A6B MoE, 2026-08-24) and **Qwen3.8-2.4T-A95B** (2026-08-08). No small Qwen3.8 MoE (35B-A3B class) exists. Qwen3.8-Max is API-only | https://huggingface.co/api/models?author=Qwen&search=Qwen3.8 |
| **"Qwen Flash Next"** | This is **Qwen3.8-Flash-Next**. Its weights are `Qwen/Qwen3.8-Flash-Next` and `-FP8`, and the hosted API is called `qwen3.8-flash`. The card calls it a preview of the Qwen4 architecture. It is not a Qwen3-Next variant. Do not confuse it with **Qwen3-Coder-Next** (80B-A3B, Feb 2026), a different and older model | https://huggingface.co/Qwen/Qwen3.8-Flash-Next , https://github.com/QwenLM/Qwen3.8-Flash-Next , https://huggingface.co/Qwen/Qwen3-Coder-Next |

## 1. The Opus 5.5 yardstick (and why it is hard to compare)

- Opus 5.5 was released on 2026-09-22. **Anthropic does not report SWE-bench Verified for it.** Its headline coding numbers are Terminal-Bench 4.0 **66.4%** (xhigh effort, ±2.6), FrontierCode v1.1 54.4% and CursorBench 4.0 57.8% (https://www.anthropic.com/claude-opus-5-5).
- **Independent:** the official Terminal-Bench 4.1 board ranks Opus 5.5 (max, Claude Code) **#2 at 65.8% ±3.1** (https://www.tbench.ai/leaderboard). Vals AI measures Terminal-Bench 4.0 at 65.15% and SWE-bench Multimodal at 70.21% (rank 1/23) (https://www.vals.ai/models/anthropic_claude-opus-5-5).
- Most open-model cards compare against **older Claude models** (Opus 4.6, Opus 4.8 or Opus 5), not Opus 5.5. Qwen3.8 cards compare against "Opus4.6 Max". DeepSeek, MiniMax and MiMo cards use Opus 5. Treat any claim of "Opus parity" in this note in that light.
- Open models on the **independent** Terminal-Bench 4.1 board (https://www.tbench.ai/leaderboard). Opus 5.5 scores 65.8:

| Model | TB 4.1 | Total / active | Fits 55 GB RAM? |
|---|---|---|---|
| Kimi K3.1 Pro (Claude Code) | 59.7 | 2.8T / 104B | no |
| GLM-5.3 | 41.2 | 753B / 40B (per AA) | no |
| DeepSeek V4.1 Flash 1017 | 38.5 | 552B / 16B (per AA) | no |
| GLM-5.3-Flash | 37.0 | 320B / 18B | no (IQ1_S is 93 GB) |
| Qwen3.8-Max-0902 (closed) | 27.0 | — | — |
| MiMo V2.6 Flash (mini-swe-agent) | 16.1 | 309B / 15B | no |
| Nemotron 3.5 Super VL (mini-swe-agent, "none" reasoning) | **0.3** | 120B / 12B | borderline |

The total/active figures come from https://artificialanalysis.ai/models/open-source . The AA open-weights page ranks Kimi K3.1 Pro first (index 47) and **Qwen3.8 27B ninth (20)**, the only small model on the list.

**Bottom line:** only Kimi K3.1 Pro is near Opus 5.5 on an independent agentic benchmark, and it needs ~1.5 TB of weights. **Nothing that fits 8 GB VRAM + 64 GB RAM is anywhere near Opus 5.5.** The realistic goal is "best local agent", not "Opus replacement". A blog post makes the same point: local Qwen is "a different tool", not a worse Opus (https://blog.alexellis.io/local-ai-is-not-opus/) **[anecdotal]**.

## 2. Candidates that fit (or nearly fit) 64 GB RAM

### 2a. Qwen3.8-27B (dense hybrid) — fits easily, slow on 8 GB

- **Architecture:** 27B dense, 64 layers, hidden size 5120. The layout is 16 × (3 × Gated DeltaNet + 1 × Gated Attention). DeltaNet has 48 V / 16 QK heads at dim 128. Attention has 24 Q / 4 KV heads, head dim 256, RoPE dim 64. FFN size is 17408. It has MTP ("trained with multiple steps"), a vision encoder, 262K native context (1M with YaRN), and an Apache-2.0 license (https://huggingface.co/Qwen/Qwen3.8-27B-FP8).
- **Benchmarks (vendor; harness: Terminus):** Terminal-Bench 2.1 **73.0** vs Opus 4.6 Max 78.2. SWE-bench Pro **61.7** vs 53.4. LiveCodeBench v6 90.3 vs 88.8. Qwen3.6-27B scores 63.4 on TB 2.1. SWE-bench Verified is not reported (same card).
- **Independent:** Artificial Analysis Intelligence Index 20, rank 9 of 12 open models (https://artificialanalysis.ai/models/open-source). NVIDIA measured speed on RTX Spark at 28.3 TPS vs 96.6 for Qwen3.6-35B-A3B, and an AgentPerf replay of 1043 s vs 454 s (https://research.nvidia.com/labs/nemotron/Nemotron-3.5-Bolt-24GB/).
- **[anecdotal]:** A Level1Techs user praises one-shot coding in OpenCode at ~100 tok/s on a large GPU (https://forum.level1techs.com/t/local-one-shots-you-say-yep-were-there-with-qwen-3-8-27b/254241). Another writer calls it real progress but "not a magic bullet" (https://pac.commonsware.com/archive/qwen-38-quality-sans-speed/). A Codersera guide says it is architecturally the same as Qwen3.6-27B, and that the LM Studio 8K default context gets eaten by thinking (https://codersera.com/blog/qwen-3-8-27b-local-claude-code-replacement-2026/). That last source is SEO-style.
- **Quants:** The GGUF arch is **`qwen35`** (https://huggingface.co/api/models/unsloth/Qwen3.8-27B-GGUF?expand[]=gguf). Unsloth publishes Q4_K_M 16.6 GB, Q3_K_XL 13.1, IQ3_XXS 10.9, IQ2_XXS 7.2 and Q8_0 29.0 (https://huggingface.co/unsloth/Qwen3.8-27B-GGUF). Qwen publishes an official FP8 checkpoint with block-128 E4M3 in safetensors (https://huggingface.co/Qwen/Qwen3.8-27B-FP8).
- **llama.cpp:** supported through the existing `qwen35` arch, which is the same arch eomoe already uses for its Qwen3.6 work.
- **Fit [derived]:** a dense model reads every weight on every token. At Q4_K_M with ~5 GB on the GPU, ~11.6 GB comes from DDR4 per token: 11.6 GB ÷ 40-50 GB/s ≈ **3.5-4.3 tok/s ceiling**. At IQ3_XXS (10.9 GB, ~6 GB on CPU) the ceiling is ≈ 7-8 tok/s. Usable but slow for agent loops on both 8 GB cards.
- **FP8 build:** this is ~29 GB of E4M3 weights. That is no smaller than Q8_0, it cannot fit in VRAM, and **sm_86 has no FP8 mma**. GGUF Q4_K/Q6_K is the right path for this hardware. (ggml now has a `GGML_TYPE_F8_E4M3 = 43` tensor type: https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/include/ggml.h . I could not find the PR that added it **[unverified]**.)
- **eomoe work:** **S.** Add the dense-FFN variant of the existing qwen35 hybrid graph: same DeltaNet, gated attention, tokenizer, chat template, ThinkSplit and recurrent checkpoints. Experts go away, and the main cost is a smart split of dense layers between GPU and CPU.

### 2b. NVIDIA Nemotron 3.5 Bolt 74B-A9B "24GB" — built for exactly this class of box

- **Architecture:** Mamba-2 + Transformer hybrid with "LatentMoE". It was compressed from Nemotron 3.5 Super VL (120B-A12B) by router-guided search. Expert counts and widths vary per layer, and top-k is fixed at 9 (down from 22). Context is 256K, there is a vision encoder, and the license is OpenMDW-1.1. It was released 2026-10-15 (https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF , https://research.nvidia.com/labs/nemotron/Nemotron-3.5-Bolt-24GB/). Mamba/attention layer counts, shared experts and MTP are not stated **[unverified]**. Speculative decoding comes from a separate 1.1B LiLiCorr/DFlash drafter (https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr).
- **Quant (official, by NVIDIA):** one 22.0 GB GGUF plus a 1.7 GB mmproj. Experts are **IQ2_XXS** (2.06 bpw, quantization-aware distilled), Mamba linears **NVFP4**, and embeddings/attention/latent projections **Q8_0** (https://huggingface.co/api/models/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF/tree/main). The GGUF arch is **`nemotron_h_moe`**.
- **Benchmarks (NVIDIA-run, quantized Bolt vs BF16 rivals):** Terminal-Bench 2.1 **50.98** vs Qwen3.6-35B-A3B 44.38 and Gemma 4 26B-A4B 37.22. MCP-Atlas 52.2, BrowseComp 66.75, PinchBench 87.82 (Qwen3.6 88.07). **No SWE-bench, no LiveCodeBench, no Claude comparison** (GGUF card above).
- **Independent:** none for Bolt. The parent Super VL scores **0.3%** on Terminal-Bench 4.1 with mini-swe-agent and reasoning "none" (https://www.tbench.ai/leaderboard). That is a red flag for the family under generic harnesses, though not proof about Bolt.
- **[anecdotal]:** I found no hands-on Claude Code/OpenCode reports. Ollama ships `ollama launch claude --model nemotron-3.5-bolt` (https://ollama.com/library/nemotron-3.5-bolt). Search results are thin here.
- **llama.cpp:** upstream `src/models/nemotron-h.cpp` reads `moe_latent_size` and per-layer `n_expert_used` arrays for heterogeneous MoE (https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/models/nemotron-h.cpp). A user reports Bolt runs on master but fails only under `-sm tensor` (https://github.com/ggml-org/llama.cpp/issues/30798). ggml has `GGML_TYPE_NVFP4 = 40`. I could not pin down the merge PR **[unverified]**.
- **Fit [derived]:** 22 GB fits RAM easily. The non-expert part is all Q8_0/NVFP4, but its size is not published, so whether it fits in 8 GB VRAM with KV is **[unverified]**. Only a few layers are attention layers, so KV should be small. Active experts at ~2 bpw make the CPU-side bytes per token small, so decode should beat a dense 27B by a wide margin **[estimate, unmeasured]**.
- **eomoe work:** **L.**
  - New arch `nemotron_h_moe`.
  - **Mamba-2 SSM layers**: a new recurrent kind. It can reuse the recurrent-state and checkpoint plumbing built for DeltaNet.
  - **LatentMoE**: down-project to a latent dim, run the experts, up-project back.
  - Per-layer heterogeneous expert counts.
  - **IQ2_XXS** CPU and GPU kernels.
  - **NVFP4** kernels. sm_120 has FP4 tensor cores, but sm_86 needs a dequant path.
  - Nemotron chat template with an `enable_thinking` toggle.
  - Once this lands, Nemotron 3.5 Lightning 30B-A3B comes almost for free, since it uses the same arch.

### 2c. Qwen3-Coder-Next (80B-A3B) — near-free given qwen35moe

- **Architecture:** 48 layers, hidden size 2048, 12 × (3 DeltaNet→MoE + 1 Gated Attention→MoE). Attention has 16 Q / 2 KV heads at dim 256. MoE has **512 experts, top-10, 1 shared**, expert FFN 512. It is non-thinking only, has 262K context and an Apache-2.0 license, and dates from 2026-02 (https://huggingface.co/Qwen/Qwen3-Coder-Next).
- **Benchmarks (vendor):** SWE-bench Verified **70.6**, SWE-bench Pro 44.3, Terminal-Bench 2.0 36.2 (same card). For comparison, NVIDIA measured Qwen3.6-35B-A3B, which eomoe already supports, at SWE-bench Verified 70.12 and TB 2.1 44.38 (https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16). That suggests no clear quality gain over what eomoe already runs **[different harnesses; not directly comparable]**.
- **Quants:** Qwen publishes an official GGUF (Q4_K_M 48.4 GB, Q8_0 84.8 GB) and an FP8 checkpoint (https://huggingface.co/Qwen/Qwen3-Coder-Next-GGUF). Unsloth publishes UD-IQ4_XS 38.4, UD-Q3_K_XL 36.3, UD-IQ3_XXS 28.5 and MXFP4_MOE 48.0 GB (https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF). The GGUF arch is **`qwen3next`**.
- **Fit:** Q4_K_M at 48.4 GB is tight against 55 GB. IQ4_XS or Q3_K_XL is comfortable. Its 3B active is the same class as Qwen3-Coder-30B-A3B, so decode should be similar **[estimate]**.
- **eomoe work:** **S-M.** `qwen3next` is the predecessor of `qwen35moe`. Expect different tensor naming and fused projections, plus a non-thinking template. The 512-expert top-10 routing is the same as Flash-Next, so it is useful groundwork for 2d.

### 2d. Qwen3.8-Flash-Next (125B-A6B) — strongest, but only at 1-2 bit, and a big new arch

- **Architecture (card):** 48 layers, hidden size 2560, 12 × (3 Gated DeltaNet→MoE + 1 **Qwen Sparse Attention (QSA)**→MoE).
  - QSA: 24 Q / 2 KV heads at dim 256, plus an MQA **indexer** (4 heads, dim 128) that picks 512 blocks / 2048 tokens.
  - MoE: **512 experts, top-10 + 1 shared**, FFN 640.
  - A **51B-param n-gram ("engram") embedding** table with 20M bigram/trigram entries, applied at layer 2.
  - **Gated residual / hyper-connections** with 4 branches, rank 320.
  - **1 MTP layer** (4B).
  - Context 262K (1M with YaRN). The license is `qwen-community-1.0` and the repo is gated (https://huggingface.co/Qwen/Qwen3.8-Flash-Next).
- **Benchmarks (vendor) vs Opus 4.6 Max:** SWE-bench Pro **62.5** vs 53.4. SWE-bench Multilingual 81.0 vs 77.5. LiveCodeBench v6 91.9 vs 88.8. HLE 35.9 vs 40.0 (same card). **Third-party (NVIDIA-run):** SWE-bench Verified **78.7**, TB 2.1 85.8, LCB v6 94.1 (https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16). It is not on the independent Terminal-Bench 4.1 board.
- **Quants (Unsloth):** UD-IQ1_M 68.0 GB, UD-IQ2_XS 75.8, UD-Q2_K_XL 79.6, UD-IQ3_XXS 83.6, UD-Q4_K_XL 111.3. Separate engram files: IQ4_NL 28.8, Q5_1 38.4, Q8_0 54.4 GB. Engrams are not quantized below 4 bit because of random access (https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF , https://unsloth.ai/docs/models/qwen3.8-next). Unsloth's memory table says 2-bit needs 42 GB and 3-bit 50 GB of RAM+VRAM, and that the engram table can be **mmapped from SSD**. The same page also says "at least 75 GB". It contradicts itself **[unverified which applies to a 64 GB box]**. Unsloth claims its 1-bit quant still scores 54.0 on DeepSWE and 68.3 on TB 2.1 (same docs) **[vendor of the quant]**. Qwen publishes the official FP8 build at ~173 GiB (https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8).
- **llama.cpp:** arch **`qwen4exp`**, merged in PR #27742 on 2026-08-27 (b10660). It covers DeltaNet, QSA plus indexer cache, PLE n-gram embedding and hyper-connections (https://github.com/ggml-org/llama.cpp/pull/27742). Fixes followed in #27941 (https://github.com/ggml-org/llama.cpp/pull/27941). `--ple` loads the engram from a separate file, merged 2026-11-09 in #31185 (https://github.com/ggml-org/llama.cpp/pull/31185). MTP is still a draft in #28243 (https://github.com/ggml-org/llama.cpp/pull/28243). Caveat from the PR: above the QSA budget, output diverges from dense attention on ~3% of positions at 8K, so the oracle is itself approximate there.
- **Fit [derived]:** the core weights would fit 55 GB only at ~1-2 bit, with the engram table on NVMe. A 2-3 bit model is a big quality bet against a 4-6 bit 27B or 35B. The 6B active is small, so speed would be fine if it fits.
- **eomoe work:** **XL.** New arch with four new pieces:
  - QSA sparse attention plus an indexer KV cache, a third cache kind.
  - Host-side n-gram hashing and an mmap gather of the engram table.
  - 4-branch hyper-connection residuals.
  - IQ1/IQ2/IQ3 kernels.
  - Optionally, MTP drafting.
- **Upside:** the card calls this a preview of the Qwen4 architecture, so the open Qwen4 small models Alibaba has promised may well reuse `qwen4exp` **[speculative]**.

### 2e. Others checked

| Model | Size / arch | Coding evidence | Fit | Verdict |
|---|---|---|---|---|
| **Gemma 4 26B-A4B** | 25.2B / 3.8B. 128 experts top-8 + 1 shared, 30 layers, 1024-token SWA interleaved with global layers, 256K context, Apache-2.0 (https://huggingface.co/google/gemma-4-26B-A4B-it). llama.cpp arch `gemma4`. Q4_K_M 16.9 GB, MXFP4_MOE 16.6 GB (https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) | Vendor: LCB v6 77.1, τ2 68.2. NVIDIA-run: SWE-V 57.4, TB 2.1 37.22, both **below Qwen3.6-35B-A3B** (70.12 / 44.38) (https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) | easy | Skip: weaker than what eomoe already runs. Engine work M (SWA, Gemma norms/RoPE) |
| **Nemotron 3.5 Lightning 30B-A3B** | Mamba-2 hybrid MoE + MTP, `nemotron_h_moe`, 1M context. Q4_K_M 25.3 GB (https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF) | NVIDIA-run: SWE-V **51.56**, TB 2.1 24.58, both below Qwen3.6-35B-A3B (https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) | easy | Free once Bolt lands; not worth doing alone |
| **Mistral Small 4 119B-A6.5B** (absorbs Devstral) | 128 experts top-4, 256K context, Apache-2.0. Arch `mistral4`. vLLM uses an MLA backend, so MLA is likely **[unverified]** (https://huggingface.co/mistralai/Mistral-Small-4-119B-2603). UD-IQ3_XXS 42.8 GB, Q3_K_M 54.4 GB (https://huggingface.co/unsloth/Mistral-Small-4-119B-2603-GGUF) | No SWE-bench or Terminal-Bench numbers. "Beats gpt-oss-120b on LCB" without figures | 3-bit only | Low: no evidence it beats Qwen3.6. If MLA is confirmed, it could reuse the deepseek2/MLA path (M) |
| **Devstral** | No new Devstral in 2026. Devstral 2 (123B) and Small 2 (24B) came out 2025-12-09. Mistral Medium 3.5 (128B dense) replaced it in Vibe (https://mistral.ai/news/devstral-2-vibe-cli/) | Devstral Small 2: SWE-V 68.0 (vendor, same page) | Small 2 dense 24B: slow on 8 GB | Skip |
| **Nemotron 3.5 Super VL 120B-A12B** | 512 experts/layer, MTP, 1M context (https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16). UD-IQ2_XXS 51.1 GB (https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF) | NVIDIA: SWE-V 71.1, TB 2.1 60.67. **Independent TB 4.1: 0.3%** (mini-swe-agent) | borderline | Skip; Bolt is the distilled version for this RAM class |
| **gpt-oss successor** | **None.** The OpenAI HF org's newest LLMs are still gpt-oss-20b/120b (2025-08) plus the safeguard variants (https://huggingface.co/api/models?author=openai&sort=createdAt&direction=-1) | NVIDIA-run gpt-oss-20b: SWE-V 52.44 | — | Nothing to add |
| **GLM-5.3-Flash** | 320B / 18B. Sparse + linear attention, mHC, MIT, multimodal (https://huggingface.co/zai-org/GLM-5.3-Flash). Arch `glm5-next` | Vendor TB 2.1 84.3. NVIDIA-run SWE-V 79.1. Independent TB 4.1 37.0 | **no**: UD-IQ1_S is 93.1 GB (https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) | Out of reach. There is no GLM-5.x small model like GLM-4.7-Flash (https://huggingface.co/api/models?author=zai-org&sort=createdAt&direction=-1) |
| **DeepSeek V4.1 Flash 1017** | 763B safetensors (AA: 552B / 16B), 1M context, MIT, FP8 (https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | Vendor vs Opus 5: TB 4.0 42.3 vs 51.8, DeepSWE 77.0 vs 74.0. Independent TB 4.1 38.5 | no | Out of reach |
| **MiniMax M3.1 Flash** | ~428B / 23B, MiniMax Sparse Attention, MXFP8, 1M context (https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) | Vendor vs Opus 5: TB 4.0 38.1 vs 51.8 | no | Out of reach |
| **MiMo V2.6 Flash** | 309B / 15B. 39 SWA(128) + 9 global layers, 256 experts top-8, no shared, 7-token MTP, MIT (https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL) | Vendor TB 4.0 28.8 vs Opus 5 49.0. Independent TB 4.1 16.1 | no | Out of reach |
| **Kimi K3.1 Pro** | 2.8T / 104B. 896 experts top-16 + 2 shared, KDA linear + gated DSA, MXFP4 QAT, custom license (https://huggingface.co/moonshotai/Kimi-K3.1-Pro) | Vendor vs Opus 5.5: TB 4.0 65.7 vs 66.4, DeepSWE 75.5 vs 74.2, ProgramBench **31.5 vs 65.0**. **Independent TB 4.1: 59.7 vs 65.8**, the closest open model | no | The real "open Opus rival", but a datacenter model |
| **Qwen3.8-2.4T-A95B** | 2.4T / 95B, official FP8 (https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B-FP8) | — | no | Out of reach |
| **Kimi-Linear-48B-A3B** | Arch `kimi-linear` in llama.cpp, from 2025-10 (https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct) | No recent coding evidence found | easy | Skip |

Search coverage note: community reports for late 2026 are thin and mostly SEO pages. I found no first-hand r/LocalLLaMA threads in search results. A roundup claims Artificial Analysis retired its coding index (https://www.morphllm.com/best-ai-coding-agents-2026) **[unverified]**.

## 3. What this means for eomoe on 8 GB + 64 GB

- **No local model gets close to Opus 5.5.** The independently measured gap is Kimi 59.7 vs 65.8 at 2.8T params. Everything that fits is a further tier down.
- The quality ceiling for this RAM class is set by three models:
  - **Qwen3.8-27B**: strongest vendor numbers, but dense, so slow.
  - **Nemotron 3.5 Bolt**: MoE and quantization-aware at 2 bit, built for 24 GB; no independent coding eval.
  - **Qwen3.8-Flash-Next**: strongest overall, but only at 1-2 bit.
- **Qwen3.6-35B-A3B, which eomoe already supports, is still a strong baseline.** On NVIDIA's own harness it beats Gemma 4 26B-A4B and Nemotron Lightning on every coding row. Its SWE-V is level with Qwen3-Coder-Next's vendor figure.
- **FP8 is not worth an engine path for this hardware.** FP8 weights are 2x the bytes of Q4 on a bandwidth-bound CPU path, sm_86 has no FP8 mma, and every FP8 checkpoint here also has GGUF k-quants. The one exception is a future FP8-only release, and none exists today.
- The quant types that matter next are **IQ2_XXS / IQ3_XXS** (Bolt, Flash-Next, 3-bit 27B) and **NVFP4** (Bolt). Q3_K is also worth adding for comfortable fits of the 27B and Coder-Next.

## 4. Ranked: what eomoe should support next

| # | Model | Why | Engine work | Effort |
|---|---|---|---|---|
| 1 | **Qwen3.8-27B** (`qwen35`, dense) | Best vendor coding numbers that fit comfortably: TB 2.1 73.0, SWE-Pro 61.7. Independent AA index #9 open model. Same tokenizer, template and DeltaNet as Qwen3.6, so the golden oracle and API goldens carry over. Apache-2.0 | Dense-FFN variant of the qwen35 hybrid graph. Dense layer split between GPU and CPU. Add Q3_K (and ideally IQ3_XXS) so ~11-13 GB quants are usable. Expect ~4-8 tok/s decode on 8 GB **[derived]** | **S** |
| 2 | **Nemotron 3.5 Bolt 74B-A9B** (`nemotron_h_moe`) | The only model designed for a ~24 GB local budget. MoE, so the box's RAM-heavy layout suits it. NVIDIA-run TB 2.1 50.98 beats Qwen3.6-35B-A3B's 44.38. Official NVIDIA GGUF. Lightning 30B comes along for free | Mamba-2 SSM layers (new recurrent kind; reuse checkpoint plumbing). LatentMoE projections. Per-layer heterogeneous expert counts and widths. IQ2_XXS kernels on CPU and GPU. NVFP4 kernels (sm_120 native, sm_86 dequant). Nemotron template with `enable_thinking`. **Gate on an independent agentic check first:** no third-party coding eval exists, and the parent scored 0.3% on TB 4.1 under mini-swe-agent | **L** |
| 3 | **Qwen3-Coder-Next 80B-A3B** (`qwen3next`) | Cheap given qwen35moe. 3B active, so fast. Non-thinking, which means fewer tokens per agent step. Vendor SWE-V 70.6. Official Qwen GGUF. Groundwork for 512-expert top-10 routing | Arch mapping from qwen3next to the qwen35moe graph (tensor names, fused projections). Non-thinking template. Q3_K or IQ4_XS for headroom. Quality gain over Qwen3.6-35B-A3B is unproven | **S-M** |
| 4 | **Qwen3.8-Flash-Next 125B-A6B** (`qwen4exp`) | Strongest model that can run at all on 64 GB. NVIDIA-run SWE-V 78.7. Likely the template for open Qwen4 small models | QSA sparse attention plus indexer cache. N-gram engram hashing with an mmap/NVMe gather (`--ple` equivalent). 4-branch hyper-connections. IQ1/IQ2 kernels. Optional MTP. Oracle is approximate past the 2048-token QSA budget. Defer until Qwen4 open weights show whether the arch sticks | **XL** |
| — | Watch: **open Qwen4 small models** | Promised "soon" by Alibaba with no sizes or dates. Re-run this survey when they land | Probably `qwen4exp`-like **[speculative]** | — |
| — | Skip | Gemma 4 26B-A4B and Nemotron Lightning (weaker than Qwen3.6). Mistral Small 4 (no coding evidence). gpt-oss successor (doesn't exist). GLM-5.3-Flash, DeepSeek V4.1 Flash, MiniMax M3.1 Flash, MiMo V2.6 Flash, Kimi K3.1 Pro, Qwen3.8-2.4T (don't fit 64 GB). FP8 weight path (no benefit on this hardware) | — | — |

## Update 2026-12-05

Scope: Qwen3.8-Flash-Next re-checked now that eomoe runs `qwen4exp` (Qwen4-35B-A3B, v0.6.0), plus open-weight releases from 2026-11-29 to 2026-12-05. Sizes are GB = 10^9 bytes, summed from the HF tree API. Per-tensor quant types were read from the GGUF headers of every listed quant through HTTP range requests (headers only, no weights downloaded), using the same type ids as `gguf-py/gguf/constants.py`. "Core" means every tensor except the n-gram (engram) table `per_layer_token_embd`.

### U1. Qwen3.8-Flash-Next: same arch as Qwen4-35B-A3B

- **Arch string `qwen4exp`.** The HF config says `Qwen4ExpForConditionalGeneration` / `model_type: qwen4_exp` (https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/config.json). Every GGUF header checked says `general.architecture = qwen4exp`, `general.description = "A Preview of the Qwen4 Architecture"` (e.g. https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/UD-IQ1_M). Qwen4-35B-A3B is `Qwen4MoeForConditionalGeneration` on HF (https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json), and the converter maps both classes, plus `Qwen4ForCausalLM`, to `qwen4exp` (llama.cpp `conversion/__init__.py:310-314` at `db7654f`, https://github.com/ggml-org/llama.cpp/pull/33626). **This changes section 2d.** Most of the "XL" work listed there (QSA plus the indexer cache, PLE hashing, hyper-connections, MTP) now exists in eomoe's Qwen4 engine.
- **llama.cpp status: mainline.**
  - Arch added in #27742, merged 2026-08-27 as `6c84c7d` (https://github.com/ggml-org/llama.cpp/pull/27742). Follow-up fixes in #27941, merged 2026-09-01 (https://github.com/ggml-org/llama.cpp/pull/27941).
  - **MTP merged** in #29761 on 2026-10-01 (https://github.com/ggml-org/llama.cpp/pull/29761). Bartowski says the MTP export needs b11564 (https://huggingface.co/bartowski/Qwen3.8-Flash-Next-GGUF). Draft #28243 was closed unmerged, so section 2d's "MTP still a draft" is out of date (https://github.com/ggml-org/llama.cpp/pull/28243).
  - `--ple` (an external engram file) landed in #31185 on 2026-11-09. Unsloth says it needs b12233 or newer (https://github.com/ggml-org/llama.cpp/pull/31185, https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/blob/main/engram/README.md).
  - The Qwen4-35B mapping and template came in #33626 on 2026-12-03 (https://github.com/ggml-org/llama.cpp/pull/33626). qwen4exp work was still merging on 2026-12-05: #33702, #33778, #33786.

**Hparams, Flash-Next vs Qwen4-35B-A3B.** Sources: both HF `config.json` files above, the Flash-Next GGUF header, and `docs/research/qwen4-arch.md` for the 35B GGUF.

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| layers | 48 (36 DeltaNet + 12 QSA, interval 4) | 40 (30 + 10) |
| hidden | 2560 | 2048 |
| full attention | 24 Q / 2 KV, head dim 256, rope dim 64 (partial 0.25), mrope [11,11,10] | 16 Q / 2 KV, same head and rope |
| DeltaNet | 16 K heads / **48 V heads** × 128; GGUF `ssm.inner_size` 6144, `time_step_rank` 48 | 16 / 32 × 128; inner 4096, rank 32 |
| experts | **512, top-10**, expert FFN **640** | 256, top-8, FFN 512 |
| shared expert | 1 × 640 | 1 × 512 |
| QSA indexer | 4 heads, key length 128, 1 KV head, budget/top_k 2048, compress ratio 4 | identical |
| PLE / engram | layer 2 (HF, 1-based) = GGUF `ple.layers [1]`, ngram 3, 8 heads per ngram, conv 4. `ngram_vocab_size_base` **20M**, so 320,001,536 rows × **160** (`embedding_length_per_layer_input`; `ple_embed_dim` 2560 / 16 heads) = **51.2B values**. BF16 102.4 GB, Q8_0 54.4, Q5_1 38.4, Q5_0 35.2, Q4_1 32.0, IQ4_NL / Q4_0 **28.8 GB** | 10M base, 160,003,584 rows × 128, IQ4_NL ≈ 11.5 GB |
| hyper-connections | 4 streams, low rank **320** | 4, rank 256 |
| MTP | 1 layer (full attention); separate GGUF, Q8_0 4.14 GB (https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/MTP) | 1 layer, separate GGUF |
| context | 262,144 | 1,048,576 |
| output gate, rms eps, vocab | sigmoid, 1e-6, 248,320 | same |

Engram sizes come from the Unsloth engram README and from the header byte counts of the bartowski Q4_1 / Q5_0 builds (https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/blob/main/engram/README.md).

**Differences that matter for eomoe's loader and kernels** (from the headers):

1. **Tensor names.** All Flash-Next GGUFs ship the *unmerged* tensors, often in different types:
   - `hc_{attn,ffn}_down` (Q8_0) next to `hc_{attn,ffn}_inject` (BF16);
   - `attn_qkv` + `attn_gate`;
   - `ssm_alpha` + `ssm_beta`.

   llama.cpp accepts either form: `create_merged` falls back to the separate tensors (`src/models/qwen4exp.cpp:241-265` at `db7654f`). eomoe's GPU loader asks only for `attn_qkv_gate`, `ssm_beta_alpha` and `hc_*_down_inject` when `qwen4` is set (`src/qwen3moe.rs:471,497`), so it would reject these files. `src/qwen35.rs:265` already splits merged tensors for the CPU path.
2. **`ffn_down_exps` and `ffn_down_shexp` have K = 640.** That is not a multiple of 256, so every quant falls back to a 32- or 64-wide block type on those tensors: IQ4_NL, Q2_0, Q5_0, Q5_1, Q4_0 or Q8_0. Gate/up have K = 2560 = 10 × 256, so they take the 256-block IQ and K types.
3. **PLE head dim 160** instead of 128, and 512-expert top-10 routing (eomoe already routes top-8 of 256).

**GGUF repos and files.** Sizes are totals, with core in brackets. Per-tensor types are listed as gate+up experts | down experts | other. A count after a type means "this many layers".

*Unsloth* (https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF). Every quant from UD-IQ1_S to UD-Q4_K_XL bundles the IQ4_NL engram as its last shard (28,800,138,432 B). Q5 and up bundle the Q8_0 engram. Common to UD-IQ1_S through UD-Q3_K_XL (except where a row says otherwise):

- Full-attention q/k/v/o: Q6_K.
- Shared expert: Q8_0.
- hc down/up: Q8_0, hc inject: BF16.
- Indexer q/k: BF16.
- Engram: IQ4_NL.
- Output: Q6_K.

| quant | total (core) | gate+up exps | down exps | DeltaNet qkv/gate/out | token_embd |
|---|---|---|---|---|---|
| UD-IQ1_S | 66.38 (37.58) | IQ2_XXS 71, IQ2_S 25 | Q2_0 | Q5_K / Q6_K | IQ4_XS |
| UD-IQ1_M | 68.01 (39.21) | IQ2_XXS 46, IQ2_S 36, IQ2_XS 14 | Q2_0 46, IQ4_NL 2 | Q5_K / Q6_K / Q8_0 | IQ4_XS |
| UD-Q2_0 | 70.55 (41.75) | IQ2_S 60, IQ2_XXS 36 | Q2_0 39, IQ4_NL 9 | Q5_K / Q6_K / Q8_0 | IQ4_XS |
| UD-IQ2_XS | 75.83 (47.03) | IQ2_S 80, IQ2_XXS 16 | IQ4_NL 24, Q2_0 23, Q5_0 1 | Q8_0 / Q6_K | IQ4_XS |
| UD-Q2_K_XL | 79.58 (50.78) | IQ2_S 52, IQ3_XXS 34, IQ2_XXS 10 | IQ4_NL 31, Q2_0 16, Q5_0 1 | Q8_0 / Q6_K | IQ4_XS |
| UD-IQ3_XXS | 83.63 (54.83) | IQ2_S 52, IQ3_XXS 42, IQ4_XS 2 | IQ4_NL 45, Q2_0 3 | Q6_K (shexp Q6_K/Q8_0) | Q6_K |
| UD-Q3_K_XL | 89.46 (60.66) | IQ3_XXS 76, IQ4_XS 12, IQ2_S 8 | IQ4_NL 26, Q5_0 20, Q2_0 2 | Q6_K / Q8_0 | IQ4_XS |
| UD-IQ4_XS | 93.67 (64.87) | IQ3_XXS 56, IQ4_XS 34, IQ2_S 6 | Q5_0 33, IQ4_NL 13, Q2_0 2 | Q6_K / Q8_0 | IQ4_XS |
| UD-Q4_K_XL | 111.33 (82.53) | Q4_K 94, Q5_K 2 | Q5_1 43, Q8_0 5 | Q8_0 (attn Q8_0) | Q8_0 |
| UD-Q5_K_XL | 158.29 | Q5_K 94, Q6_K 2 | Q8_0 | Q8_0 | Q8_0, engram Q8_0 |
| UD-Q6_K_XL | 169.17 | Q6_K 94, Q8_0 2 | Q8_0 | Q8_0 | Q8_0, engram Q8_0 |
| Q8_0 | 188.23 | Q8_0 | Q8_0 | Q8_0 | Q8_0 |
| BF16 | 354.03 | — | — | — | — |

The Unsloth "IQ1" quants contain **no IQ1_S or IQ1_M tensors**: they are IQ2_XXS / IQ2_S experts with Q2_0 down projections. Unsloth also ships separate engram files (IQ4_NL 28.8, Q5_1 38.4, Q8_0 54.4, BF16 102.4 GB) and MTP drafts (Q4_K_M 2.79, Q8_0 4.14, BF16 7.77 GB, plus "shared" variants).

*ISTA-DASLab GSQ-RCO.* These assign a type per tensor, found by gradient search (https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF). Shard 2 is always the IQ4_NL engram (28.8 GB). hc tensors stay BF16.

| quant | total (core) | gate+up exps | down exps | attention / DeltaNet / shexp |
|---|---|---|---|---|
| Q2_0 | 66.42 (37.62) | Q2_0 | Q2_0 | Q3_K, IQ4_XS, Q4_K, Q5_K, Q6_K, Q2_0, Q4_0, Q5_0, IQ4_NL, Q8_0 mix; token_embd Q3_K |
| IQ2_XS | 68.03 (39.23) | IQ2_S 68, IQ2_XXS 22, **IQ1_M 6** | Q2_0 | IQ4_XS, IQ3_S, Q6_K, IQ4_NL, Q8_0, Q2_0 |
| **IQ3_XXS** | 75.84 (**47.04**: experts 42.91, the rest 4.12) | IQ3_S 26, IQ2_XS 20, IQ2_S 20, IQ2_XXS 18, IQ3_XXS 12 | Q2_0 30, IQ4_NL 18 | Q6_K, IQ4_XS, Q4_K, IQ3_S, Q5_K, IQ4_NL, Q2_0; token_embd IQ3_S, output Q5_K |
| IQ3_S | 83.62 (54.82) | IQ2_S 40, IQ3_XXS 34, IQ3_S 20, IQ4_XS 2 | IQ4_NL 39, Q2_0 9 | Q6_K, Q5_K, Q4_K, IQ4_XS, IQ4_NL |

- *ISTA-DASLab GSQ-RCO-Coder IQ1_M:* 58.41 GB total, 29.61 GB core. It is **expert-pruned to 256 of 512** (`expert_count 256`) and uses the same type mix as their IQ3_S build. Vendor figures: SWE-bench Verified 79.20 vs 82.80 for BF16, LCB v6 87.43 vs 87.43 (https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF).
- *bartowski* (llama.cpp b10665, imatrix; https://huggingface.co/bartowski/Qwen3.8-Flash-Next-GGUF). These are uniform llama.cpp mixes. Below 3 bits:
  - Shared expert: Q8_0/Q4_K/Q5_0. Attention: Q4_K/Q6_K. hc: Q4_K/Q5_0. Output: Q5_K.
  - The DeltaNet projections take the **headline type** (IQ1_S, IQ1_M, IQ2_XXS, ...), so the GPU side would need those kernels too.
  - The engram is Q4_0 (28.8 GB) on IQ1 to IQ2_XS, Q2_K and Q3_K_S/M/L.

  | quant | total (core) | gate+up | down |
  |---|---|---|---|
  | IQ1_S | 70.10 (41.30) | IQ1_S | IQ4_NL |
  | IQ1_M | 72.01 (43.21) | IQ1_M | IQ4_NL |
  | IQ2_XXS | 75.19 (46.39) | IQ2_XXS | IQ4_NL |
  | IQ2_XS | 77.74 (48.94) | IQ2_XS | IQ4_NL |
  | IQ2_S | 77.83 (49.03) | **IQ2_XS** | IQ4_NL |
  | IQ2_M | 80.37 (51.57) | IQ2_S | IQ4_NL |
  | Q2_K | 80.93 (52.12) | Q2_K | Q4_0 |
  | IQ3_XXS | 88.02 (59.21) | IQ3_XXS | Q5_0 / IQ4_NL |
  | IQ3_XS / IQ3_M | 91.95 / 93.23 | IQ3_S | Q5_0 or Q5_1 / IQ4_NL |
  | Q3_K_S / M / L | 89.44 / 91.96 / 93.19 | Q3_K | Q4_0 / Q5_0 / Q5_1 |
  | IQ4_XS | 97.68 | IQ4_XS | IQ4_NL |
  | IQ4_NL | 100.29 | IQ4_NL | IQ4_NL |
  | Q4_0 | 100.60 | Q4_0 | Q4_0 |
  | Q4_1 | 111.26 | Q4_1 | Q4_1 |
  | Q4_K_S / M | 113.14 / 119.60 | Q4_K | Q5_0 / Q5_1 / Q8_0 |
  | Q5_K_S / M | 128.10 / 134.67 | Q5_K | Q5_1 / Q8_0 |
  | Q6_K | 168.11 | — | — |
  | Q8_0 | 188.26 | — | — |
  | bf16 | 354.03 | — | — |

  The `_L` / `_XL` variants (Q2_K_L 107.15, Q3_K_XL 119.35, Q4_K_L 139.27, Q5_K_L 151.06) carry a Q8_0 engram (54.4 GB) and Q8_0 embed/output. MTP drafts: Q4_0 2.20, Q8_0 4.14, bf16 7.77 GB.
- *AesSedai* (https://huggingface.co/AesSedai/Qwen3.8-Flash-Next-GGUF). These MoE-specific mixes keep a high-precision default. Non-expert tensors are Q6_K/Q8_0. Plain files carry a Q8_0 engram, `-PLEQ4_0` files a Q4_0 engram. All include the MTP layer.

  | quant | total GB (plain / PLEQ4_0) | gate+up | down |
  |---|---|---|---|
  | IQ2_S | 111.29 / 85.69 | IQ2_XS | IQ4_NL |
  | IQ3_S | 113.80 / 88.20 | IQ2_S | IQ4_NL |
  | IQ4_XS | 123.48 / 97.88 | IQ3_S | IQ4_NL |
  | Q4_K_M | 141.72 / 116.12 | Q4_K | — |
  | Q5_K_M | 164.37 / 138.77 | Q5_K | — |

  The card's mixture column lists IQ3_XXS / IQ4_XS / Q6_K for `down`. The headers show IQ4_NL, consistent with the 640-wide fallback above.
- *lmstudio-community* (https://huggingface.co/lmstudio-community/Qwen3.8-Flash-Next-GGUF): Q4_K_M 119.15 GB (Q4_K experts, Q8_0/Q5_0 down, Q5_0 engram), Q6_K 167.64, Q8_0 188.22.
- **No official Qwen GGUF.** Qwen ships only BF16 and FP8 (https://huggingface.co/api/models?author=Qwen&sort=createdAt&direction=-1).
- Many derivative GGUFs exist (abliterated, REAP-pruned, "Strata"/"Basalt" mixes; https://huggingface.co/api/models?search=Qwen3.8-Flash-Next). I did not audit them.

**Quality per quant.** Each vendor uses a different method, so the numbers below are not comparable across vendors.

- Unsloth KLD vs BF16 (mean KLD / top-1 %; https://unsloth.ai/docs/models/qwen3.8-next):

  | quant | mean KLD | top-1 % |
  |---|---|---|
  | UD-IQ1_S | 0.396 | 77.3 |
  | UD-IQ1_M | 0.315 | 79.7 |
  | UD-Q2_K_XL | 0.225 | 82.7 |
  | UD-IQ3_XXS | 0.165 | 85.4 |
  | UD-Q3_K_XL | 0.107 | 88.3 |
  | UD-IQ4_XS | 0.084 | 89.6 |
  | UD-Q4_K_XL | 0.047 | 92.3 |
  | UD-Q5_K_XL | 0.030 | 93.7 |
  | UD-Q6_K_XL | 0.027 | 94.1 |
  | Q8_0 | 0.027 | 94.1 |

  UD-Q2_0 and UD-IQ2_XS are not listed. The sizes in that table (e.g. IQ1_S 72.5 GB) do not match the current files (66.38), so the build they measured is **[unverified]**.
- AesSedai PPL / KLD (https://huggingface.co/AesSedai/Qwen3.8-Flash-Next-GGUF):

  | quant | PPL | KLD |
  |---|---|---|
  | Q5_K_M | 4.597 | 0.0202 |
  | Q4_K_M | 4.614 | 0.0342 |
  | IQ4_XS | 4.739 | 0.0762 |
  | IQ3_S | 4.864 | 0.1604 |
  | IQ2_S | 5.044 | 0.2054 |

  With the Q4_0 engram, KLD rises by about 0.006-0.011.
- ISTA task scores (AIME25 / GPQA-D / LCB v6 / task average; BF16 = 100 / 91.92 / 87.43 / 93.12):

  | quant | AIME25 | GPQA-D | LCB v6 | task avg |
  |---|---|---|---|---|
  | Q2_0 | 96.67 | 89.39 | 81.14 | 89.07 |
  | IQ2_XS | 96.67 | 87.37 | 83.43 | 89.16 |
  | IQ3_XXS | 100.00 | 91.41 | 86.29 | **92.57** |
  | IQ3_S | 100.00 | 92.93 | 86.86 | 93.26 |

  These are the vendor's own figures. ISTA publishes no KLD.
- No PPL or KLD from bartowski.

**What fits about 50 GB.**

- **No Flash-Next quant fits in RAM together with its engram.** The smallest, UD-IQ1_S, is 66.4 GB.
- The workable layout is: core experts in RAM, non-expert tensors (4.1-4.7 GB) on the 8 GB GPU, and the 28.8 GB engram left mmapped on NVMe. ISTA's card recommends exactly this ("can stay memory-mapped on disk"; llama.cpp `-lm mmap --lazy-mode on`), and so do Unsloth's docs (https://unsloth.ai/docs/models/qwen3.8-next).
- Each token gathers one 90-byte IQ4_NL row from each of the 16 PLE heads **[derived from the hparams]**.
- **Best fit: ISTA GSQ-RCO IQ3_XXS.**
  - 47.04 GB core, of which **42.91 GB experts in RAM**, about 7 GB under the fence for the page cache.
  - 99.4% of BF16's task average on the vendor's own evals.
  - It needs the widest set of new types.
- **Cheapest to bring up: Unsloth UD-IQ2_XS.**
  - 47.03 GB core, experts 42.28 GB.
  - Its only new matmul type for eomoe is **IQ2_S**, plus Q5_0 on one tensor and an IQ4_XS row dequant for token_embd.
  - No published KLD, but it sits between UD-Q2_0 and UD-Q2_K_XL (KLD 0.225).
- UD-Q2_K_XL (experts 46.03 GB) is borderline. UD-IQ3_XXS (experts 50.29 GB) does not fit.
- Expect roughly UD-Q2_K_XL-class quality at this size: KLD around 0.2, top-1 around 83%. That is a large step down from the near-lossless Q4 builds of Qwen4-35B-A3B **[inference from the tables above]**.

### U2. Open-weight releases 2026-11-29 to 2026-12-05 relevant to 8 GB + 64 GB

| Model (date) | Size / arch | llama.cpp | GGUF / fit | Verdict |
|---|---|---|---|---|
| **Qwen4-35B-A3B** (12-03) + FP8 | `qwen4exp` (above) | #33626, merged 12-03 | Unsloth UD-Q4_K_XL 36.24 GB, Q8_0 59.99 (https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF). Also ggml-org and bartowski | **Already in eomoe v0.6.0** |
| Other Qwen4 sizes | **None released.** The Qwen org's newest repos are Qwen4-35B-A3B and its FP8 (https://huggingface.co/api/models?author=Qwen&sort=createdAt&direction=-1) | — | — | Watch |
| **Flint 1.1** (RecursiveSI, 12-02) | 39.8B / ~2.5B active (https://huggingface.co/RecursiveSI/flint-v1.1). Arch below | `flint`, mainline since #30928 (2026-10-21) for Flint 1.0; same `FlintForCausalLM` (https://github.com/ggml-org/llama.cpp/pull/30928) | Unsloth: UD-IQ1_M 11.40, UD-IQ2_XXS 11.90, UD-Q2_K_XL 13.61, UD-IQ3_XXS 14.58, UD-Q3_K_XL 18.54, **UD-Q4_K_XL 25.11**, UD-Q5_K_XL 29.97, UD-Q6_K_XL 36.37, **Q8_0 42.35** GB (https://huggingface.co/unsloth/flint-v1.1-GGUF). Q4_K_XL is Q4_K gate/up, Q5_K down, Q8_0 attention and shared expert. UD-IQ3_XXS is IQ2_S gate/up, IQ3_XXS down, Q6_K elsewhere | **Vendor claims:** TB 2.1 **64.5** (Terminus 2), SWE-bench Verified **76.6** (mini-swe-agent), Apache-2.0 (same card). If those hold, it beats everything in section 2 that fits. No independent eval found **[unverified]**. Even Q8_0 fits in RAM |
| MiniCPM5-15B-A2.5B (openbmb; weights 11-18) | `minicpm5_moe` | Support merged **11-29**, #32644 (https://github.com/ggml-org/llama.cpp/pull/32644) | small (official GGUF, https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF) | Low: below eomoe's current class |
| MedGemma 2 26B-A4B (google, 12-01) | `Gemma4ForConditionalGeneration` → `gemma4` (https://huggingface.co/google/medgemma-2-26B-A4B-it) | mainline (`gemma4`) | UD-Q4_K_XL 17.01 GB (https://huggingface.co/unsloth/medgemma-2-26B-A4B-it-GGUF) | Skip: a medical fine-tune of Gemma 4 |
| Molmo3-8B (allenai, 12-02) | Qwen3-8B + SigLIP2 VLM, `molmo3` (https://huggingface.co/allenai/Molmo3-8B) | No llama.cpp arch or PR found | — | Skip |
| Ergo (Amazon-FMR; weights 11-23) | `ergo`, ~1.1T params (safetensors total of the derivative https://huggingface.co/OpenUncensored/Ergo-Uncensored) | #33485, merged **12-02** (https://github.com/ggml-org/llama.cpp/pull/33485) | does not fit | Skip |
| flung-8b (black-forest-labs, 12-04) | flow / diffusion LM, custom `FlungModel`, CC-BY-NC (https://huggingface.co/black-forest-labs/flung-8b) | none | — | Skip |
| Verre-26B-A3B-Preview (moeru-ai, 11-29) | fine-tune of thinkingmachines/Inkling-2-Mini (base 11-17), `inkling2` (https://huggingface.co/moeru-ai/Verre-26B-A3B-Preview-1129) | `inkling2` mainline | — | Skip: a community fine-tune |
| WebBrain-RingLoop-16B-A1.4B (11-29) | `LoopedBailingMoeV2ForCausalLM` (https://huggingface.co/webbrain-one/WebBrain-RingLoop-16B-A1.4B) | Not in the llama.cpp converter map at `db7654f` | own GGUF **[unverified whether it loads]** | Skip |

**Flint 1.1 arch** (from config.json and the Unsloth GGUF header):

- 49 layers, hidden 2048, 32 Q / 4 KV heads × 128, with QK-norm.
- SWA, window 513, in a 3:1 pattern; the full-attention layers are also the **NoPE** layers (`rope_pattern`).
- **Attention sinks** (`attn_sinks`, `softmax_type: learnable`).
- First 2 layers dense (FFN 6144). Then 256 experts, top-6, sigmoid router with normalised weights, shared expert 1024.
- Vocab 150,144, ctx 262K.

eomoe's gpt-oss path already does per-head sinks plus standard SWA (`src/gptoss.rs:194-205`).

### U3. Ranked: what eomoe should support next (revised)

| # | Model | Why | New engine work | New quant kernels | Effort |
|---|---|---|---|---|---|
| 1 | **Flint 1.1 40B-A2.5B** (`flint`) — **already supported (eomoe Phase 21, Q4_K_M); row kept for the low-bit builds** | Best vendor coding claims of anything that fits (TB 2.1 64.5, SWE-V 76.6) at 2.5B active, so fast decode on the CPU-expert path. Even Q8_0 (42.35 GB) fits. Apache-2.0. Mainline llama.cpp oracle exists. **Gate on an independent agentic run first** (vendor numbers only) | SWA 3:1 with NoPE full layers (reuse gpt-oss sinks + window). Sigmoid router plus normalisation. Shared expert. 2 leading dense layers. New tokenizer and template | None for Q8_0. **Q5_K** (parsed but `unimplemented!` in `src/quant.rs:143`) for UD-Q4_K_XL `down_exps`. IQ2_S / IQ3_XXS for UD-IQ3_XXS | **S-M** |
| 2 | **Qwen3.8-Flash-Next 125B-A6B** (`qwen4exp`) | Strongest model that runs at all. Downgraded from XL: it is the arch eomoe already serves | Generalise dims (2560 hidden, 24 heads, 48 V heads, PLE head 160, 512 experts top-10, hc rank 320). Accept unmerged `hc_*_down`/`inject`, `attn_qkv`/`attn_gate`, `ssm_alpha`/`ssm_beta` with mixed types. Keep the 28.8 GB engram mmapped and unprefetched outside the 50G fence's resident budget. MTP GGUF as for Qwen4-35B | Minimum (UD-IQ2_XS): **IQ2_S** matvec + int8 GEMM, Q5_0, IQ4_XS row dequant. For ISTA IQ3_XXS add **IQ2_XS, IQ3_XXS, IQ3_S, IQ4_XS** matmul and Q5_K. IQ1_S / IQ1_M only for bartowski IQ1 or ISTA IQ2_XS | **M-L** |
| 3 | Nemotron 3.5 Bolt, Qwen3.8-27B, Qwen3-Coder-Next | Unchanged from section 4 | — | Q3_K, IQ3_XXS, NVFP4 as before | — |
| — | Skip | MiniCPM5-15B-A2.5B, MedGemma 2, Molmo3, Ergo, flung-8b, Inkling-2 fine-tunes, RingLoop | — | — | — |

**Kernel priority across rows 1-2:** IQ2_S, then IQ3_XXS, then Q5_K, then IQ3_S and IQ2_XS, then IQ4_XS. That order unlocks Flint's low-bit builds and every Flash-Next build at about 50 GB. Q5_0 and Q5_1 are cheap 32-block additions, and Flash-Next's 640-wide down projections need them.
