# Top Hugging Face text-generation models vs eomoe

## 2026-12-19

Question: which top Hugging Face text-generation models is eomoe missing, and which one is the best to add next?

Target box: RTX 5060 8 GB VRAM, 64 GB RAM, eomoe fence about 50 GB RAM. Routed MoE experts live in RAM, the rest on the GPU.

### Sources

- HF Hub API, no token, fetched 2026-12-19:
  - downloads: `https://huggingface.co/api/models?pipeline_tag=text-generation&sort=downloads&direction=-1&limit=20`
  - likes: `https://huggingface.co/api/models?pipeline_tag=text-generation&sort=likes&direction=-1&limit=20`
  - trending: `https://huggingface.co/api/models?pipeline_tag=text-generation&sort=trendingScore&direction=-1&limit=20` (works)
  - per model: `https://huggingface.co/api/models/<id>` (fields `config.architectures`, `config.model_type`, `gguf.architecture`, `safetensors.total`, `createdAt`)
  - GGUF search: `https://huggingface.co/api/models?search=<name>+GGUF&sort=downloads&direction=-1&limit=3`
  - GGUF file sizes: `https://huggingface.co/api/models/<id>/tree/main?recursive=true`
- llama.cpp (local, authoritative): `/home/stuart/.local/share/eomoe/oracle/llama.cpp-qwen4`, cited below as `llama-arch.cpp:N` (that is `src/llama-arch.cpp`) and `conversion/<file>.py:N`.
- eomoe source at the working tree of 2026-12-19 (HEAD c09b651 plus local edits).

Download counts are the HF "last 30 days" counter. "Params" is `safetensors.total` or, for GGUF repos, `gguf.total`.

### What eomoe loads today (from the code)

There are only two model entry points:

- `src/main.rs:49`: if `general.architecture` is `nemotron_h_moe`, use the Nemotron engine; else use `Weights::load`.
- `src/qwen3moe.rs:366`: `Weights::load` accepts only `qwen3moe`, `gpt-oss`, `deepseek2`, `qwen35moe`, `qwen3next`, `qwen35`, `qwen4exp`, `gemma4`, `flint`, `bailingmoe3`. Any other arch returns `unsupported architecture`.

Shape gates inside those archs:

| Arch | Gate | Source |
|---|---|---|
| `deepseek2` | only the GLM-4.7-Flash shape (sigmoid gate, one expert group, no YaRN). DeepSeek V2/V3/R1 are refused. | `src/qwen3moe.rs:376-380` |
| `bailingmoe3` | sigmoid gating, text only, KDA head dim 128 | `src/qwen3moe.rs:372-374`, `:408-410` |
| `qwen35` (dense) | each FFN is a one-expert MoE so CPU offload works | `src/qwen3moe.rs:417-419`, `:480-481` |
| `gemma4` | only the 26B-A4B layout: no per-layer embeddings, no shared KV. Also needs `expert_count`, so dense gemma4 fails. | `src/qwen3moe.rs:443-444`, `:480` |
| `nemotron_h_moe` | only latent-MoE, sigmoid-gated, `expert_weights_norm` true (Nemotron 3.5 Bolt) | `src/nemotron.rs:112-116` |
| `nemotron_h_moe` GPU | weights must be F32, Q8_0, NVFP4 or IQ2_XXS; streamed experts must be IQ2_XXS | `src/nemotron_gpu.rs:302-303`, `:347-348` |

Tokenizer pre-types accepted: `qwen2`, `qwen35`, `qwen4`, `gpt-4o`, `glm4`, `tekken`/`pixtral`, `bailingmoe`/`bailingmoe2`, `flint`, and the `gemma4` model (`src/tokenizer.rs:90-100`). There is no `llama-bpe`, `gpt-2`, or SPM `llama` entry.

**Plain dense archs (`llama`, `qwen2`, `qwen3`, `mistral`, `gemma3`, `phi3`) are refused.** None is in the list at `src/qwen3moe.rs:366`, and `main.rs:49` has no other branch, so loading one returns `unsupported architecture "<arch>"`. Mistral and Llama 3 would also fail at the tokenizer (`src/tokenizer.rs:100`). This is from reading the code; I did not run it (task rule: no runs).

README table (`README.md:13-26`) matches: qwen4exp, bailingmoe3, Qwen4 (qwen4exp), Qwen3.6 (qwen35moe), Qwen3-Coder-30B (qwen3moe), gpt-oss, GLM-4.7-Flash (deepseek2), Qwen3-Coder-Next (qwen3next), Bolt (nemotron_h_moe), Flint (flint), Bonsai and Qwen3.8-27B (dense qwen35), gemma-4-26B-A4B (gemma4).

### Status legend

- **supported**: same arch and shape eomoe already gates in.
- **arch ok, shape gated**: arch string is accepted but a shape gate refuses it.
- **missing but fits**: arch not loaded; a common GGUF quant fits 8 GB VRAM plus about 50 GB RAM.
- **missing, too big**: smallest common GGUF is over about 58 GB.
- **not a fit**: small dense model that already fits in 8 GB, or not a standalone LLM. Low value for eomoe.
- **legacy**: 2024 or older.

### Table 1: top 20 by downloads

| # | Repo | Downloads | Likes | Created | HF arch (model_type) | llama.cpp arch | eomoe |
|---|---|---|---|---|---|---|---|
| 1 | openai-community/gpt2 | 29.4M | 3805 | 2022-03 | GPT2LMHeadModel (gpt2) | `gpt2` (llama-arch.cpp:16) | not a fit, legacy |
| 2 | Qwen/Qwen3-4B-Instruct-2507 | 16.6M | 1103 | 2025-08 | Qwen3ForCausalLM (qwen3) | `qwen3` (llama-arch.cpp:38) | not a fit (dense 4B, refused) |
| 3 | deepseek-ai/DeepSeek-V3.2 | 14.3M | 1543 | 2025-12 | DeepseekV32ForCausalLM | `deepseek32` (llama-arch.cpp:91, conversion/deepseek.py:471-474) | missing, too big (685B) |
| 4 | Qwen/Qwen3-14B | 12.1M | 582 | 2025-04 | Qwen3ForCausalLM | `qwen3` | missing but fits (Q4_K_M 9.0 GB, needs a little offload) |
| 5 | Qwen/Qwen3-0.6B | 11.2M | 1878 | 2025-04 | Qwen3ForCausalLM | `qwen3` | not a fit |
| 6 | facebook/opt-125m | 5.5M | 262 | 2022-05 | OPTForCausalLM (opt) | none (no converter registration found) | not a fit, legacy |
| 7 | openai/gpt-oss-20b | 5.3M | 5350 | 2025-08 | GptOssForCausalLM | `gpt-oss` (llama-arch.cpp:141) | supported |
| 8 | Qwen/Qwen3-8B | 5.2M | 1580 | 2025-04 | Qwen3ForCausalLM | `qwen3` | not a fit |
| 9 | ornith-ai/Ornith-1.5-9B-GGUF | 5.2M | 3497 | 2026-08 | GGUF | `qwen35` (gguf field) | supported arch (dense qwen35); 9B fits VRAM anyway. Tokenizer pre unverified |
| 10 | 0bserverx/Qwen3.8-27B-Heretic-...-GGUF | 5.1M | 1042 | 2026-08 | GGUF, base Qwen3.8-27B | `qwen35` | supported (finetune of README model) |
| 11 | dphn/dolphin-2.9.1-yi-1.5-34b | 4.8M | 77 | 2024-05 | LlamaForCausalLM | `llama` (llama-arch.cpp:11) | missing but fits (34B dense), legacy |
| 12 | Qwen/Qwen2.5-7B-Instruct | 4.7M | 1621 | 2024-09 | Qwen2ForCausalLM | `qwen2` (llama-arch.cpp:34) | not a fit, legacy |
| 13 | ornith-ai/Ornith-1.5-35B-A3B-GGUF | 4.1M | 2162 | 2026-08 | GGUF | `qwen35moe` | supported arch (Qwen3.6-35B shape class). Tokenizer pre unverified |
| 14 | Qwen/Qwen3-32B | 4.0M | 770 | 2025-04 | Qwen3ForCausalLM | `qwen3` | missing but fits (Q4_K_M 19.8 GB) |
| 15 | turintech/Nemotron-3.5-Bolt-E4B-Artemis-GGUF | 3.8M | 16 | 2026-10 | GGUF | `gemma4` (E4B: per-layer input 256, 18 shared-KV layers) | arch ok, shape gated (`qwen3moe.rs:443`); 7.5B fits VRAM, so not a fit |
| 16 | Qwen/Qwen2.5-0.5B-Instruct | 3.6M | 794 | 2024-09 | Qwen2ForCausalLM | `qwen2` | not a fit, legacy |
| 17 | meta-llama/Llama-3.1-8B-Instruct | 3.5M | 8457 | 2024-07 | LlamaForCausalLM | `llama` | not a fit (Q4_K_M 4.9 GB), legacy |
| 18 | Qwen/Qwen2.5-1.5B-Instruct | 3.3M | 920 | 2024-09 | Qwen2ForCausalLM | `qwen2` | not a fit, legacy |
| 19 | Qwen/Qwen3-4B | 3.2M | 782 | 2025-04 | Qwen3ForCausalLM | `qwen3` | not a fit |
| 20 | peasantsmith/GLM-5.3-Flash-Maya-GGUF | 2.5M | 149 | 2026-10 | GGUF, 1.17B | `dflash` (llama-arch.cpp:163) | not a fit (speculative draft head, not a standalone model) |

### Table 2: top 20 by likes

| # | Repo | Likes | Downloads | Created | HF arch | llama.cpp arch | eomoe |
|---|---|---|---|---|---|---|---|
| 1 | deepseek-ai/DeepSeek-R1 | 13731 | 2.2M | 2025-01 | DeepseekV3ForCausalLM | `deepseek2` (conversion/deepseek.py:227-237) | arch ok, shape gated (GLM-4.7 only); too big (684B) |
| 2 | meta-llama/Llama-3.1-8B-Instruct | 8457 | 3.5M | 2024-07 | Llama | `llama` | not a fit, legacy |
| 3 | meta-llama/Meta-Llama-3-8B-Instruct | 7634 | 547K | 2024-04 | Llama | `llama` | not a fit, legacy |
| 4 | meta-llama/Meta-Llama-3-8B | 6766 | 105K | 2024-04 | Llama | `llama` | not a fit, legacy |
| 5 | deepseek-ai/DeepSeek-V4-Pro | 5664 | 159K | 2026-04 | DeepseekV4ForCausalLM | `deepseek4` (llama-arch.cpp:92, conversion/deepseek.py:532-535) | missing, too big (1.6T) |
| 6 | openai/gpt-oss-120b | 5524 | 1.7M | 2025-08 | GptOssForCausalLM | `gpt-oss` | supported arch, too big for the fence: only GGUF is MXFP4 63.4 GB (ggml-org/gpt-oss-120b-GGUF) |
| 7 | openai/gpt-oss-20b | 5350 | 5.3M | 2025-08 | GptOss | `gpt-oss` | supported |
| 8 | zai-org/GLM-5.2 | 5109 | 1.3M | 2026-06 | GlmMoeDsaForCausalLM | `glm-dsa` (llama-arch.cpp:98, conversion/glm.py:317-320) | missing, too big (753B) |
| 9 | bigscience/bloom | 5026 | 6.6K | 2022-05 | Bloom | `bloom` (llama-arch.cpp:31) | missing, too big (176B), legacy |
| 10 | meta-llama/Llama-2-7b-chat-hf | 4940 | 77K | 2023-07 | Llama | `llama` | not a fit, legacy |
| 11 | meta-llama/Llama-2-7b | 4547 | 94 | 2023-07 | (raw Meta weights, no config) | `llama` | not a fit, legacy |
| 12 | mistralai/Mistral-7B-v0.1 | 4155 | 196K | 2023-09 | MistralForCausalLM | `llama` (conversion/llama.py:19-20) | not a fit, legacy |
| 13 | deepseek-ai/DeepSeek-V3 | 4093 | 1.1M | 2024-12 | DeepseekV3 | `deepseek2` | shape gated, too big, legacy |
| 14 | deepseek-ai/DeepSeek-V4-Flash-0731 | 3946 | 858K | 2026-07 | DeepseekV4ForCausalLM | `deepseek4` / V4.1 GGUFs use `deepseek41` (llama-arch.cpp:93) | missing, too big: smallest GGUF found is 110.6 GB (ISTA-DASLab Engram-IQ4_NL), 120.7 GB IQ1_M |
| 15 | openai-community/gpt2 | 3805 | 29.4M | 2022-03 | GPT2 | `gpt2` | not a fit, legacy |
| 16 | ornith-ai/Ornith-1.5-9B-GGUF | 3497 | 5.2M | 2026-08 | GGUF | `qwen35` | supported arch |
| 17 | microsoft/phi-2 | 3483 | 141K | 2023-12 | PhiForCausalLM | `phi2` (llama-arch.cpp:51, conversion/phi.py:16) | not a fit, legacy |
| 18 | google/gemma-7b | 3423 | 37K | 2024-02 | GemmaForCausalLM | `gemma` (llama-arch.cpp:62) | not a fit, legacy |
| 19 | Amazon-FMR/Ergo | 3335 | 74K | 2026-11 | ErgoForCausalLM | `ergo` (llama-arch.cpp:189, conversion/ergo.py:16-18) | missing, too big (1.1T) |
| 20 | meta-llama/Llama-3.2-3B-Instruct | 3238 | 564K | 2024-09 | Llama | `llama` | not a fit, legacy |

### Table 3: top 20 by trendingScore (what is current)

| # | Repo | Trend | Downloads | Likes | Created | Arch | eomoe |
|---|---|---|---|---|---|---|---|
| 1 | LoyalAI/loyal-6gb | 394 | 220K | 518 | 2026-12-16 | GGUF `qwen35`, base Qwen3.8-27B | supported |
| 2 | banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF | 289 | 469K | 492 | 2026-12-08 | GGUF `qwen4exp` | supported |
| 3 | AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF | 250 | 447K | 555 | 2026-12-14 | GGUF `deepseek41` | missing, too big (smallest 222.9 GB) |
| 4 | Nanbeige/Nanbeige4.3-3B | 176 | 21K | 1715 | 2026-12-08 | NanbeigeForCausalLM, `nanbeige` (llama-arch.cpp:180, conversion/nanbeige.py:7-10) | not a fit (3B dense) |
| 5 | GeneralReasoning/Relic-Y2K-20B-Chat | 155 | 1.2K | 194 | 2026-12-17 | Y2kSwaForCausalLM | unknown: no llama.cpp converter registration found in the local tree (GGUFs exist: ngxson/Relic-Y2K-20B-Chat-GGUF; arch string unverified) |
| 6 | strata-engine/Qwen4-35B-A3B-Strata | 153 | 2.4M | 1262 | 2026-12-04 | GGUF `strata-ple` | not a fit: rival engine's own format, not a llama.cpp arch |
| 7 | nvidia/Qwen4-35B-A3B-NVFP4 | 150 | 9.1K | 263 | 2026-12-14 | Qwen4MoeForConditionalGeneration, `qwen4exp` (conversion/qwen4exp.py:288) | supported arch (needs conversion; NVFP4 safetensors) |
| 8 | nvidia/Nemotron-Labs-Cascade-3-30B-A3B | 143 | 1.4K | 149 | 2026-12-18 | NemotronHForCausalLM with `num_experts_per_tok`, so `nemotron_h_moe` (conversion/nemotron.py:423-459) | arch ok, shape gated (not latent MoE, `nemotron.rs:112-116`); fits |
| 9 | sabicap/sabi-noema-1.5 | 138 | 1.0K | 196 | 2026-11-20 | Qwen3_5ForConditionalGeneration, `qwen35` (conversion/qwen.py:756-759), 27B | supported arch |
| 10 | ego-ai/Gemma-4-31B-Persona-Voice-GGUF | 132 | 260K | 388 | 2026-12-10 | GGUF `gemma4`, 31B dense | arch ok, shape gated (no `expert_count`); fits with offload |
| 11 | HuggingFaceSwarms/SmolSwarm-9B | 130 | 687 | 180 | 2026-12-15 | Qwen3_5, `qwen35`, 9B | supported arch, not a fit (small) |
| 12 | BILGEM-AI/Bilge-9B-base | 128 | 8.5K | 669 | 2026-07 | Qwen3ForCausalLM, `qwen3` | not a fit (9B dense, refused) |
| 13 | perplexity-ai/hydra-1-flash | 121 | 862 | 161 | 2026-12-15 | Glm5NextForConditionalGeneration, `glm5-next` (llama-arch.cpp:177, conversion/glm.py:409-413), 321B | missing, too big (GLM-5.3-Flash GGUF smallest 93.1 GB UD-IQ1_S) |
| 14 | Amazon-FMR/Ergo | 104 | 74K | 3335 | 2026-11 | `ergo` | missing, too big |
| 15 | meta-llama/Meta-Llama-3-8B-Instruct | 101 | 547K | 7634 | 2024-04 | `llama` | not a fit, legacy |
| 16 | OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF | 99 | 2.2M | 469 | 2026-12-04 | GGUF `qwen4exp` | supported |
| 17 | OBLITERATUS/Kimi-K3.1-Pro-OBLITERATED | 97 | 1.5K | 255 | 2026-12-04 | KimiK31, `kimi-k31` (llama-arch.cpp:175, conversion/kimi_k3.py:348-358), 2.8T | missing, too big |
| 18 | nokeepai/Qwen4-35B-A3B-Unbound | 90 | 6.9K | 420 | 2026-12-05 | Qwen4Moe, `qwen4exp` | supported arch |
| 19 | orcarouter/Qwen4-35B-A3B-abliterated-GGUF | 85 | 545K | 1861 | 2026-12-04 | GGUF `qwen4exp` | supported |
| 20 | Aleph-Alpha/Bienenelfe-Mini | 73 | 3.9K | 184 | 2026-11-24 | Bienenelfe1ForCausalLM, 12B | unknown: no llama.cpp converter registration found locally |

Note: `google/gemma-4-31B-it` (4.97M downloads, 4508 likes, 2026-03-11) is not in these lists because its `pipeline_tag` is `image-text-to-text` (`https://huggingface.co/api/models/google/gemma-4-31B-it`). Its top GGUF, unsloth/gemma-4-31B-it-GGUF, has 908K downloads. The same is true of `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` (353K downloads, 834 likes, 2025-12-04), the base of Cascade-3; its GGUF unsloth/Nemotron-3-Nano-30B-A3B-GGUF has 104K downloads.

### Summary of gaps

1. **Qwen4 / Qwen3.8 / Qwen3.6 family**: already covered. The trending list is mostly Qwen4-35B-A3B and Qwen3.8-27B finetunes, all on supported archs.
2. **Dense `qwen3`** (6 of the top 20 by downloads, plus Bilge-9B): refused. Only Qwen3-14B and Qwen3-32B need offload on 8 GB.
3. **Dense `gemma4`** (Gemma 4 31B and finetunes): refused by the shape gate. Needs offload (IQ4_XS 16.4 GB).
4. **Non-latent `nemotron_h_moe`** (Nemotron 3 Nano 30B-A3B, Cascade-3): refused by the shape gate. MoE, fits easily (IQ4_XS 18.2 GB).
5. **`llama`** (Llama 3.x, Mistral 7B v0.1, Yi): refused at arch and tokenizer. Almost all are 2024 or older and fit in 8 GB.
6. Everything else new and big (DeepSeek V3.2/V4/V4.1, GLM-5.2, GLM-5.3-Flash, Kimi K3.1, Ergo, gpt-oss-120b) is over the RAM budget.

### Effort for the top 3 candidates

**A. Dense gemma4 (google/gemma-4-31B-it).** Config from `https://huggingface.co/google/gemma-4-31B-it/raw/main/config.json` vs `https://huggingface.co/google/gemma-4-26B-A4B-it/raw/main/config.json`:

| Field | 31B | 26B-A4B (supported) |
|---|---|---|
| hidden_size | 5376 | 2816 |
| layers | 60 | 30 |
| head_dim / global_head_dim | 256 / 512 | 256 / 512 |
| kv heads (swa / global) | 16 / 4 | 8 / 2 |
| attention_k_eq_v | true | true |
| per-layer input / shared KV layers | 0 / 0 | 0 / 0 |
| enable_moe_block | false | true (128 experts) |
| dense MLP intermediate | 21504 | 2112 |

Deltas:
- Same attention (SWA plus global, k = v, proportional RoPE), same norms, same `gemma4` tokenizer. Nothing new there.
- Remove the MoE block and let the dense GELU MLP (`Moe::shared`, `src/qwen3moe.rs:307`) stand alone.
- The MLP is about 20B params, so it must go through the CPU offload path. Reuse the dense qwen35 trick (each FFN as a one-expert MoE, `src/qwen3moe.rs:417-419`, `:480-481`). The gemma4 MLP is GELU-gated, not SwiGLU, so the CPU expert path needs a GELU variant (unverified whether it has one).
- Larger widths (5376, 16 kv heads): kernel shape limits unverified.
- Effort: **small to medium**. Decode speed will be RAM-bound like Qwen3.8-27B (README: 7.0 tok/s, `README.md:26`), so the win over llama.cpp may be small.

**B. Non-latent nemotron_h_moe (Nemotron 3 Nano 30B-A3B, Cascade-3).** Config from `https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/raw/main/config.json`: hidden 2688, 52 layers (pattern `MEMEM*E...`: Mamba-2, MoE, attention), Mamba 64 heads x 64, state 128, 8 groups, conv 4; attention 32 q / 2 kv x 128; 128 routed experts, top 6, ff 1856, one shared expert ff 3712, relu2, `norm_topk_prob` true, `routed_scaling_factor` 2.5, no `moe_latent_size`.

Deltas against Bolt (`STATUS.md:2023`: Mamba 128 x 64, state 128, 8 groups, 32 q / 2 kv x 128, latent MoE):
- Same block kinds and same graph in llama.cpp: latent projections are optional (`src/models/nemotron-h-moe.cpp:105-125`, `src/models/nemotron-h.cpp:295-321`), gating is hard-coded sigmoid (`nemotron-h.cpp:315`).
- eomoe: make `moe_latent_size` and the latent tensors optional (identity when absent).
- eomoe requires `expert_gating_func == 2` (`src/nemotron.rs:112`), but the llama.cpp Nano converter path does not write that key (`conversion/nemotron.py:578-596` writes norm, scale, group count, latent only). Default to sigmoid when the key is missing, matching llama.cpp.
- `expert_used_count` is written as a scalar for Nano (`conversion/nemotron.py:582`); eomoe reads it as a per-layer array (`src/nemotron.rs:111`). Accept both.
- Quant kernels: the Nemotron GPU engine takes only F32, Q8_0, NVFP4, IQ2_XXS, and streamed experts only IQ2_XXS (`src/nemotron_gpu.rs:302-303`, `:347-348`). Common Nano GGUFs are Q4_K, IQ4_XS, Q3_K and so on (unsloth/Nemotron-3-Nano-30B-A3B-GGUF). The kernels exist in the main engine (`gpu.rs`) but need wiring into `nemotron_gpu.rs`. This is the biggest piece.
- Tokenizer: Bolt uses tekken (`STATUS.md:2023`). Nano's pre-type is **unverified** (likely the same Nemotron family tokenizer; check the GGUF header before starting).
- Effort: **small to medium**. In eomoe's best niche (30B-A3B class MoE, where eomoe leads llama.cpp by about 1.5x, `README.md:18-19`).

**C. Dense qwen3 (Qwen3-14B, Qwen3-32B, and the small ones for free).**
- Attention is the same GQA plus QK-norm that `qwen3moe` already runs (Qwen3-Coder-30B-A3B, `README.md:19`). Same tokenizer pre `qwen2` (`src/tokenizer.rs:91`).
- Add `qwen3` to the list at `src/qwen3moe.rs:366` and set `dense` for it like `qwen35` (`:419`, `:480-481`) so the SwiGLU FFN runs as a one-expert MoE. Key prefix `qwen3.` instead of `qwen3moe.`.
- Effort: **small** (smallest of the three). Value: the most downloads by far, but the 2025 models are older, and only 14B (9.0 GB Q4_K_M) and 32B (19.8 GB) need offload. Dense offload is RAM-bound, so the speed edge over llama.cpp is likely small.

### Ranked recommendation

| Rank | Add | User value | Effort | Why |
|---|---|---|---|---|
| 1 | **Dense gemma4 (Gemma 4 31B)** | High: 4.97M downloads, 4508 likes, 2026-03, finetunes trending now | Small to medium | Same module, same attention and tokenizer as the supported 26B-A4B. Main work is dense MLP offload with GELU. |
| 2 | **Non-latent nemotron_h_moe (Nemotron 3 Nano 30B-A3B / Cascade-3)** | Medium: 353K + trending #8, released 2026-12-18 | Small to medium | MoE, fits easily, eomoe's strongest niche. Work is mostly quant-kernel wiring in `nemotron_gpu.rs`. |
| 3 | **Dense qwen3 (Qwen3-14B / 32B)** | High downloads, but older and mostly small | Small | Nearly free; mostly a list entry and the dense flag. Good quick win, low speed edge. |
| skip | llama (Llama 3.x, Mistral 7B), gpt2, opt, phi, bloom | Legacy, fits in 8 GB | Medium (new tokenizer) | Low value for an offload engine. |
| skip | DeepSeek V3.2/V4/V4.1, GLM-5.x, Kimi K3.1, Ergo, gpt-oss-120b | High | n/a | Too big for 8 GB + 50 GB. gpt-oss-120b (63.4 GB) is the only one close, and its arch is already supported; it would need a bigger RAM fence. |

Best next: **dense gemma4 (Gemma 4 31B)** for user value. If the goal is the cheapest win inside the MoE niche, do **Nemotron 3 Nano** first; if the goal is the cheapest win of any kind, **dense qwen3** is the smallest change (my estimate, not measured).

### Unverified items

- Tokenizer pre-types of Ornith-1.5, Nemotron 3 Nano, and Gemma-4-31B GGUFs (headers not downloaded, by task rule).
- Whether the eomoe CPU expert path supports a GELU-gated FFN, and whether gemma4 kernels handle hidden 5376 and 16 kv heads.
- The GGUF arch strings for Relic-Y2K-20B and Bienenelfe-Mini (no converter found in the local llama.cpp tree).
- That refused dense archs fail exactly as described: read from code, not run.
