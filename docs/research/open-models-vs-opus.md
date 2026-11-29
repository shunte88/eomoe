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
