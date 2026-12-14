# Ling-3.0-flash: architecture, llama.cpp support, and GGUF quants

Research date: 2026-12-13. Primary sources only. Nothing multi-GB was downloaded; GGUF facts come from reading the file headers over HTTP range requests (first few MB of each file).

Source revisions used:

- HF model repo `inclusionAI/Ling-3.0-flash` at `fcc60a52` (last modified 2026-10-12): https://huggingface.co/inclusionAI/Ling-3.0-flash
  - config: https://huggingface.co/inclusionAI/Ling-3.0-flash/blob/main/config.json
  - modeling: https://huggingface.co/inclusionAI/Ling-3.0-flash/blob/main/modeling_bailing_moe_v3.py (cited below as `HF:line`)
- fla (flash-linear-attention) main at `fc964170`: https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/kda
- llama.cpp master at `0f8f3d7b`: https://github.com/ggml-org/llama.cpp
  - model: https://github.com/ggml-org/llama.cpp/blob/master/src/models/bailingmoe3.cpp (cited as `LC:line`)
  - converter: https://github.com/ggml-org/llama.cpp/blob/master/conversion/bailingmoe3.py
- vLLM main at `349acd67`: https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/bailing_moe_v3.py
- bartowski GGUF repo at `7e1a1243` (2026-08-18, made with llama.cpp b10472): https://huggingface.co/bartowski/Ling-3.0-flash-GGUF

"Unverified" marks anything I could not confirm in a primary source.

## 1. config.json

HF `architectures` = `BailingMoeV3ForCausalLM`, `model_type` = `bailing_hybrid`. All values from https://huggingface.co/inclusionAI/Ling-3.0-flash/blob/main/config.json unless noted.

| Field | Value | Notes |
|---|---|---|
| num_hidden_layers | 42 | plus 1 MTP layer (`num_nextn_predict_layers` = 1) |
| layer_group_size | 6 | layer `i` is MLA if `(i+1) % 6 == 0` (`HF:1003-1008`) |
| MLA layers | 5, 11, 17, 23, 29, 35, 41 (7 layers) | the other 35 are KDA. Model card says "35 KDA + 7 Gated MLA (5:1)" |
| MTP layer | index 42, always MLA | `mtp_use_kda` = false |
| first_k_dense_replace | 2 | layers 0 and 1 use a dense SwiGLU MLP, `intermediate_size` = 6144 |
| hidden_size | 2560 | |
| num_attention_heads | 32 | used by both KDA and MLA |
| num_key_value_heads | 32 | not meaningful for MLA (the converter forces kv heads to 1) |
| head_dim | 128 | KDA head dim (q, k, v all 128) |
| MLA q_lora_rank | null | plain `q_proj` (2560 -> 32 x 192), no q LoRA |
| MLA kv_lora_rank | 512 | |
| qk_nope_head_dim / qk_rope_head_dim / qk_head_dim | 128 / 64 / 192 | |
| v_head_dim | 128 | |
| rope_theta | 6,000,000 | rope only on the 64 rope dims of MLA. `rope_scaling` = null, `rope_interleave` = true |
| partial_rotary_factor / rotary_dim | 0.5 / 64 | the rotary class overrides head_dim to qk_rope_head_dim (`HF:261-263`) |
| max_position_embeddings | 262144 | model card: "8K -> 32K -> 256K" training |
| gated_attention_proj_granularity_type | head_wise | MLA output gate is one scalar per head |
| short_conv_kernel_size | 4 | KDA depthwise causal conv on q, k, v |
| no_kda_lora / use_kda_lora | true / false | gate projections are full rank (`f_proj`, `g_proj` are 2560 -> 4096) |
| kda_safe_gate / kda_lower_bound | true / -5.0 | selects the sigmoid "lower bound" decay formula (section 2) |
| num_kv_heads_for_linear_attn | 0 | unused by this modeling file |
| num_experts / num_experts_per_tok | 512 / 8 | |
| num_shared_experts | 1 | |
| moe_intermediate_size | 768 | per routed expert |
| moe_shared_expert_intermediate_size | 768 | |
| score_function / scoring_func | sigmoid | |
| topk_method | noaux_tc | group-limited, bias-corrected (DeepSeek-V3 style) |
| n_group / topk_group | 8 / 4 | 64 experts per group; group score = sum of top-2 biased scores in the group |
| moe_router_enable_expert_bias | true | `expert_bias` buffer, used only for selection |
| norm_topk_prob | true | |
| routed_scaling_factor | 2.5 | |
| router_dtype | fp32 | router matmul in fp32 (`HF:393`) |
| expert_swiglu_limit_list | 0 for layers 0..34, 4 for layers 35..41 | see "SwiGLU clamp" below |
| share_expert_swiglu_limit_list | 0 for 0..33, 5 for 34..39, 7 for 40..41 | |
| vocab_size | 157184 | |
| rms_norm_eps | 1e-6 | |
| tie_word_embeddings | false | separate `lm_head` |
| use_qk_norm | true | not referenced in the HF modeling file (MLA has only `kv_a_layernorm`). The KDA path does its own L2 norm |
| hidden_act | silu | |
| use_bias / use_qkv_bias | false / false | no biases anywhere except `dt_bias` and `expert_bias` |
| eos / pad token id | 156895 / 156892 | GGUF adds bos 156891 |
| torch_dtype | bfloat16 | |

Flags present but with no effect in this model: `linear_silu`, `value_norm`, `up_proj_norm`, `use_nGPT`, `use_mla_nope`, `scale_router_input` (false), `group_norm_size` (1), `max_window_layers`, `mtp_loss_scaling_factor` (training only).

### Router (from `HF:345-406`)

```
logits = x_f32 @ W_router^T                    # [512]
s      = sigmoid(logits)
s_sel  = s + expert_bias                       # selection only
group_score[g] = sum of top-2 s_sel in group g # 8 groups x 64
keep top-4 groups, mask the rest to -inf
idx    = top-8 of masked s_sel
w      = s[idx] / (sum s[idx] + 1e-20) * 2.5   # weights use unbiased s
y      = sum_k w_k * expert_k(x) + shared_expert(x)
```

The shared expert is ungated (plain add), unlike Qwen3.5's sigmoid-gated shared expert.

### SwiGLU clamp (discrepancy, flagged)

The HF `modeling_bailing_moe_v3.py` never reads `expert_swiglu_limit_list` or `share_expert_swiglu_limit_list` (grep finds no reference). But both vLLM (`_get_layer_swiglu_limit`, `SwigluStepAndMul`, lines 215-221 and 1242-1272 of the vLLM file) and llama.cpp apply it, and the GGUF carries the arrays as `bailingmoe3.swiglu_clamp_exp` / `swiglu_clamp_shexp`. llama.cpp formula for this arch (https://github.com/ggml-org/llama.cpp/blob/master/src/llama-graph.cpp, MoE branch around line 2668 and shared FFN around line 2249):

```
if limit > 0:  h = min(silu(gate), limit) * clamp(up, -limit, limit)
else:          h = silu(gate) * up
```

Treat the clamp as correct (two serving engines agree, and the GGUF has the values). The HF file looks stale on this point. Unverified: whether vLLM's `SwigluStepAndMul` is bit-for-bit the llama.cpp formula; I read only the call sites, not the op body.

## 2. The math

### 2a. Layer skeleton (`HF:999-1100`, `LC:228-370`)

```
h  = x + Attn(RMSNorm(x))            # Attn = KDA or gated MLA
x' = h + FFN(RMSNorm(h))             # dense SwiGLU (layers 0,1) or MoE
final: RMSNorm -> lm_head
```

### 2b. KDA (Kimi Delta Attention), 35 layers

Module `BailingMoeV3KimiDeltaAttention` (`HF:722-924`). H = 32 heads, d = 128. Kernel: fla `chunk_kda` for prefill (more than 64 tokens), `fused_recurrent_kda` for decode (`HF:806, 863-892`).

Projections (no bias):

- `q_proj`, `k_proj`, `v_proj`: 2560 -> 4096
- `f_proj`: 2560 -> 4096 (per-channel decay input). GGUF `ssm_f_a`.
- `b_proj`: 2560 -> 32 (one beta per head). GGUF `ssm_beta`.
- `g_proj`: 2560 -> 4096 (output gate). GGUF `ssm_g_a`.
- `o_proj`: 4096 -> 2560. GGUF `attn_output`.
- parameters `A_log` [32] (per head), `dt_bias` [4096] (per channel), `o_norm.weight` [128] (shared across heads).

Short conv (fla `ShortConvolution`, `activation='silu'`), one per q, k, v, depthwise, kernel 4, causal:

```
q = silu(causal_conv1d(x W_q, w_q))      # w_q: [4096, 4], no bias (GGUF stores no conv bias)
k = silu(causal_conv1d(x W_k, w_k))
v = silu(causal_conv1d(x W_v, w_v))
```

Conv state per layer: 3 tensors of [4096, 3] (last 3 inputs). llama.cpp stores them as one row `[q | k | v]` (`LC:164-196`).

Decay gate. Because `kda_safe_gate` = true and `kda_lower_bound` = -5, the "lower bound" formula is used, not the softplus one (fla `fused_recurrent.py` lines 163-172, `gate.py` lines 60-95, `chunk.py` lines 276-297 and 485-489):

```
g_log[h, c] = lower_bound * sigmoid( exp(A_log[h]) * (x W_f + dt_bias)[h, c] )   # in [-5, 0)
alpha[h, c] = exp(g_log[h, c])                                                    # in (e^-5, 1)
```

The softplus form `-exp(A_log) * softplus(x W_f + dt_bias)` is what plain KDA (Kimi Linear) uses when `lower_bound` is unset; it is NOT used here. llama.cpp matches the sigmoid form (`LC:251-256`): the converter stores `ssm_a = exp(A_log)` (already exponentiated, shape [1, 32]) and `ssm_dt.bias = dt_bias`.

Beta: `beta[h] = sigmoid(x W_b)[h]` (computed in the module, `HF:855`; the kernel does not apply sigmoid again).

Q/K normalization (`use_qk_l2norm_in_kernel=True`, fla `fused_recurrent.py` lines 156-159):

```
q = q / sqrt(sum(q^2) + 1e-6) * d^-0.5      # per head, d = 128, scale = 1/sqrt(128)
k = k / sqrt(sum(k^2) + 1e-6)
```

(llama.cpp uses its `build_gdn_l2_norm` with eps = rms_norm_eps = 1e-6, `LC:262-263`.)

Recurrent update per token t, per head h. State S is [K=128, V=128] in f32, initial zero (fla `naive.py` `naive_recurrent_kda`, and the fused kernel lines 174-196):

```
S   = diag(alpha_t) S                  # per-key-channel decay: row c of S scaled by alpha_t[c]
u   = v_t - S^T k_t                    # prediction error, [V]
S   = S + beta_t * k_t u^T             # delta-rule write
o_t = S^T q_t                          # [V]
```

Order matters: decay first, then the delta correction uses the decayed S.

Output (`HF:912-922`, fla `FusedRMSNormGated(activation='sigmoid')`, `LC:272-277`):

```
o = RMSNorm_per_head(o_t; weight o_norm [128], eps 1e-6) * sigmoid(x W_g)   # per head, per channel
y = o_proj(concat_heads(o))
```

KDA recurrent state cost: 32 x 128 x 128 x 4 B = 2 MiB per layer, 70 MiB for 35 layers, independent of context length.

### 2c. Gated MLA, 7 layers (+ MTP)

Module `BailingMoeV3MultiLatentAttention` (`HF:585-719`).

```
q          = x W_q                       # [32, 192] = [nope 128 | rope 64], no q LoRA, no q norm
[c, k_pe]  = x W_kv_a                    # [512 | 64]  (GGUF attn_kv_a_mqa, 2560 -> 576)
c          = RMSNorm(c; kv_a_layernorm)  # eps 1e-6
[k_nope, v]= c W_kv_b per head           # [32, 128 + 128]
q_pe, k_pe = RoPE(theta 6e6, 64 dims)    # k_pe shared across heads
score      = (q . [k_nope | k_pe]) / sqrt(192)
attn       = softmax(score) v            # [32, 128]
gate       = sigmoid(x W_g)              # W_g: 2560 -> 32, ONE scalar per head (head_wise)
out        = W_o( attn * gate[head] )    # GGUF attn_gate, attn_output
```

The gate input is the same normed hidden state `x` that feeds the attention (not the attention output). RoPE: HF applies `apply_rotary_pos_emb_interleave` (`HF:541-576`), which rotates consecutive pairs (2i, 2i+1). That is GPT-J / "NORM" style, and llama.cpp uses `LLAMA_ROPE_TYPE_NORM` for text files (https://github.com/ggml-org/llama.cpp/blob/master/src/llama-model.cpp line ~3918). Softmax scale is `qk_head_dim^-0.5` = 1/sqrt(192); `rope_scaling` is null, so no YaRN mscale. (The SGLang recipe in the model card enables "256K YaRN context"; the shipped config does not. Unverified how SGLang sets it.)

KV cache. HF caches the expanded per-head K and V (plain DynamicCache). llama.cpp caches the latent form, DeepSeek-style absorbed MLA (`LC:300-327`): the converter splits `kv_b_proj` into `attn_k_b` [128 x 512 x 32] (transposed) and `attn_v_b` [512 x 128 x 32]; per token per MLA layer it caches `[c (512) | k_pe (64)]` = 576 values (GGUF `attention.key_length` = 576, `head_count_kv` = 1 on MLA layers). At f16 that is 7 layers x 576 x 2 B = 8,064 B per token, about 2.1 GB at 256K context.

### 2d. MTP layer (index 42)

`HF:927-996`, `LC:388-513`: `h = eh_proj([RMSNorm_e(embed(t+1)) | RMSNorm_h(h_t)])`, then one gated-MLA + MoE block, then `layer_output_norm` (`shared_head_norm`), then the shared `lm_head`. In bartowski files every MTP weight is Q4_0 (about 1.73 GB). It can be skipped for a first port.

## 3. llama.cpp support

- Upstream, merged. Arch string `bailingmoe3` (`LLM_ARCH_BAILINGMOE3`, https://github.com/ggml-org/llama.cpp/blob/master/src/llama-arch.cpp line 126).
- Added by PR #26608 "BailingMoE3 Support", merged 2026-08-17 (commit `3733366720`): https://github.com/ggml-org/llama.cpp/pull/26608 . MTP included. Follow-ups: #27508 (DSpark spec decoding), #29813 (Ling 3.0 chat parser json_schema), #33081 (fuse ssm_conv + silu). Open: #33360 (VL rope permute, VL only).
- No fork needed. bartowski quantized with release b10472: https://huggingface.co/bartowski/Ling-3.0-flash-GGUF
- Kimi Linear also has its own upstream arch, `kimi-linear` (`src/models/kimi-linear.cpp`), which shares the KDA tensor names (`ssm_conv1d_q/k/v`, `ssm_f_a`, `ssm_g_a`, `ssm_beta`). bailingmoe3 uses the full-rank variant only: its converter rejects `no_kda_lora=false` and non-safe gates.
- llama.cpp treats KDA layers as recurrent layers: `is_recr(il) = (head_count_kv[il] == 0)` (`LC:37-39`). GGUF `head_count_kv` = 1 on MLA layers 5, 11, ..., 41, 42 and 0 elsewhere.

Key GGUF metadata (read from the Q2_K_L header):

```
general.architecture = bailingmoe3
bailingmoe3.block_count = 43               (42 + 1 MTP)
embedding_length 2560, feed_forward_length 6144, attention.head_count 32
attention.head_count_kv = [0,0,0,0,0,1, ...repeat..., 1, 1]
rope.freq_base 6e6, rope.dimension_count 64
attention.key_length 576, value_length 128, key_length_mla 192, value_length_mla 128
attention.kv_lora_rank 512, layer_norm_rms_epsilon 1e-6
expert_count 512, expert_used_count 8, expert_group_count 8, expert_group_used_count 4
expert_gating_func 2 (sigmoid), expert_weights_scale 2.5, expert_weights_norm true
expert_feed_forward_length 768, expert_shared_feed_forward_length 768, expert_shared_count 1
leading_dense_block_count 2, ssm.conv_kernel 4
kda.head_dim 128, kda.safe_gate true, kda.gate_lower_bound -5.0
swiglu_clamp_exp / swiglu_clamp_shexp (43-entry arrays, see section 1)
nextn_predict_layers 1, vocab_size 157184
tokenizer.ggml.model gpt2, tokenizer.ggml.pre bailingmoe2
```

### Tensor names per layer type (Q2_K_L header; shapes in GGUF ne order)

KDA layer, dense FFN (layers 0, 1):

```
blk.N.attn_norm.weight        [2560]
blk.N.attn_q.weight           [2560, 4096]
blk.N.attn_k.weight           [2560, 4096]
blk.N.attn_v.weight           [2560, 4096]
blk.N.ssm_conv1d_q.weight     [4, 1, 4096]   F32
blk.N.ssm_conv1d_k.weight     [4, 1, 4096]   F32
blk.N.ssm_conv1d_v.weight     [4, 1, 4096]   F32
blk.N.ssm_f_a.weight          [2560, 4096]   decay input (f_proj)
blk.N.ssm_dt.bias             [4096]         F32 (dt_bias)
blk.N.ssm_a                   [1, 32]        F32 (= exp(A_log))
blk.N.ssm_beta.weight         [2560, 32]     F32
blk.N.ssm_g_a.weight          [2560, 4096]   output gate (g_proj)
blk.N.ssm_norm.weight         [128]          F32
blk.N.attn_output.weight      [4096, 2560]
blk.N.ffn_norm.weight         [2560]
blk.N.ffn_gate.weight         [2560, 6144]
blk.N.ffn_up.weight           [2560, 6144]
blk.N.ffn_down.weight         [6144, 2560]
```

KDA layer, MoE (layers 2..40 except MLA): same attention tensors, then

```
blk.N.ffn_gate_inp.weight     [2560, 512]    F32
blk.N.exp_probs_b.bias        [512]          F32 (expert_bias)
blk.N.ffn_gate_exps.weight    [2560, 768, 512]
blk.N.ffn_up_exps.weight      [2560, 768, 512]
blk.N.ffn_down_exps.weight    [768, 2560, 512]
blk.N.ffn_gate_shexp.weight   [2560, 768]
blk.N.ffn_up_shexp.weight     [2560, 768]
blk.N.ffn_down_shexp.weight   [768, 2560]
```

MLA layer (5, 11, 17, 23, 29, 35, 41), MoE FFN as above:

```
blk.N.attn_norm.weight        [2560]
blk.N.attn_q.weight           [2560, 6144]   32 x 192
blk.N.attn_kv_a_mqa.weight    [2560, 576]
blk.N.attn_kv_a_norm.weight   [512]
blk.N.attn_k_b.weight         [128, 512, 32]
blk.N.attn_v_b.weight         [512, 128, 32]
blk.N.attn_gate.weight        [2560, 32]     head-wise sigmoid gate
blk.N.attn_output.weight      [4096, 2560]
```

MTP (blk.42): the MLA + MoE set above, plus `nextn.eh_proj.weight [5120, 2560]`, `nextn.enorm.weight`, `nextn.hnorm.weight`, `layer_output_norm.weight`.

Global: `token_embd.weight [2560, 157184]`, `output_norm.weight`, `output.weight [2560, 157184]` (untied).

## 4. Quants

### bartowski/Ling-3.0-flash-GGUF (sizes from the HF tree API)

| Quant | GB | GiB | Files |
|---|---|---|---|
| IQ1_S | 27.57 | 25.68 | 1 |
| IQ1_M | 30.56 | 28.46 | 1 |
| IQ2_XXS | 35.24 | 32.82 | 1 |
| IQ2_XS | 39.04 | 36.36 | 1 |
| IQ2_S | 39.70 | 36.97 | 1 |
| IQ2_M | 43.64 | 40.64 | 1 |
| Q2_K | 45.90 | 42.75 | 1 |
| Q2_K_L | 46.29 | 43.11 | 1 |
| IQ3_XXS | 54.12 | 50.40 | 2 |
| Q3_K_S | 56.29 | 52.42 | 2 |
| IQ3_XS | 58.94 | 54.89 | 2 |
| Q3_K_M | 58.97 | 54.92 | 2 |
| Q3_K_L | 61.43 | 57.21 | 2 |
| IQ3_M | 61.52 | 57.29 | 2 |
| Q3_K_XL | 61.78 | 57.54 | 2 |
| IQ4_XS | 68.74 | 64.02 | 2 |
| IQ4_NL | 72.56 | 67.58 | 2 |
| Q4_0 | 72.84 | 67.84 | 2 |
| Q4_K_S | 75.05 | 69.90 | 2 |
| Q4_K_M | 77.80 | 72.46 | 2 |
| Q4_K_L | 78.10 | 72.74 | 2 |
| Q4_1 | 80.20 | 74.70 | 3 |
| Q5_K_S / M / L | 87.89 / 90.66 / 90.91 | | 3 |
| Q6_K | 109.26 | 101.76 | 3 |
| Q8_0 | 135.63 | 126.32 | 4 |
| bf16 | 255.09 | 237.57 | 7 |

Unsloth: no `unsloth/Ling-3.0-flash-GGUF` repo exists (HF API returns not found). Other community repos: mradermacher static and i1 (i1-Q2_K 46.53 GB, i1-IQ3_S / i1-Q3_K_S 55.14 GB, i1-IQ3_M 55.66 GB): https://huggingface.co/mradermacher/Ling-3.0-flash-i1-GGUF . All use the same `bailingmoe3` arch (from the same converter); I only read bartowski headers.

### Per-tensor types at the sizes near 50 GB (bartowski, read from headers)

"Experts" = the 40 MoE layers 2..41 (MTP excluded). Byte totals are computed from the header shapes and ggml block sizes.

| Quant | gate/up_exps | down_exps | routed experts | MTP | everything else |
|---|---|---|---|---|---|
| IQ2_XXS | IQ2_XXS | IQ2_XS on 2-6, 38-41; IQ2_XXS on 7-37 | 31.43 GB | 1.73 GB | 2.07 GB |
| IQ2_XS | IQ2_XS | IQ2_S on 2-6, 38-41; IQ2_XS on 7-37 | 35.20 GB | 1.73 GB | 2.10 GB |
| IQ2_M | IQ2_S | IQ3_S on 2-6, 38-41; IQ2_S on 7-37 | 39.68 GB (36.96 GiB) | 1.73 GB | 2.22 GB |
| Q2_K_L | Q2_K | Q3_K on 20 layers (2-6, every 3rd, 36-41); Q2_K on the other 20 | 41.68 GB (38.82 GiB) | 1.73 GB | 2.87 GB |
| IQ3_XXS | IQ3_XXS | Q4_K on 20 layers (same set); IQ3_XXS on the other 20 | 49.86 GB (46.44 GiB) | 1.73 GB | 2.52 GB |
| Q3_K_S | Q3_K | Q3_K | 51.90 GB (48.34 GiB) | 1.73 GB | 2.64 GB |

Non-expert tensors (same pattern in every file):

| Tensor | IQ2_XXS / IQ2_XS | IQ2_M | Q2_K_L (Q2_K) | IQ3_XXS | Q3_K_S |
|---|---|---|---|---|---|
| attn_q (KDA and MLA) | Q4_K | Q4_K | Q6_K on 20 / Q2_K on 22 | Q6_K / IQ3_XXS | Q6_K / Q3_K |
| attn_k, attn_v (KDA) | Q4_K; v: Q6_K/Q4_K | same | Q8_0 | Q8_0 | Q8_0 |
| attn_output | Q4_K | Q5_K | Q4_K | Q4_K | Q4_K |
| ssm_f_a, ssm_g_a | IQ2_XXS / IQ2_XS | IQ2_S | Q2_K | IQ3_XXS | Q3_K |
| ssm_beta, ssm_a, conv, dt bias, norms | F32 | F32 | F32 | F32 | F32 |
| attn_kv_a_mqa | Q4_K | Q4_K | Q8_0 | Q8_0 | Q8_0 |
| attn_k_b | IQ4_NL | IQ4_NL | Q5_1 | IQ4_NL | Q5_1 |
| attn_v_b | IQ2_XXS / IQ2_XS | IQ2_S | Q5_K | IQ4_XS | Q5_K |
| attn_gate | IQ2_XXS / IQ2_XS | IQ2_S | Q2_K | IQ3_XXS | Q3_K |
| ffn_gate_inp, exp_probs_b | F32 | F32 | F32 | F32 | F32 |
| shexp gate/up/down | Q8_0 on 20 / Q4_K on 20 | same | same | same | Q8_0 / Q5_K |
| dense ffn (0,1) | gate/up Q4_K, down Q6_K | same | gate/up Q2_K, down Q3_K | IQ3_XXS | Q3_K |
| token_embd | Q2_K | IQ3_S | Q8_0 (Q2_K in plain Q2_K) | IQ3_S | Q3_K |
| output | Q5_K | Q5_K | Q8_0 (Q6_K in plain Q2_K) | Q5_K | Q6_K |
| MTP blk.42 (all) | Q4_0 | Q4_0 | Q4_0 | Q4_0 | Q4_0 |

### Recommendation

eomoe today has kernels for Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, Q5_0, IQ2_XXS, IQ2_S, IQ4_NL, IQ4_XS, MXFP4, NVFP4 (from `src/gguf.rs`). It lacks Q2_K, Q3_K, Q5_1, IQ2_XS, IQ3_XXS, IQ3_S.

1. Best quality that fits: **bartowski IQ3_XXS** (54.12 GB on disk, 2 splits). Routed experts are 49.86 GB = 46.44 GiB, so they fit a 50 GiB RAM fence if the 2.5 GB of non-expert weights live in VRAM and the 1.73 GB MTP block is skipped or kept on GPU. Headroom is only about 3.5 GiB, so this is tight. New kernels needed: IQ3_XXS (gate/up experts, half the down experts, KDA f/g projections, attn_q, attn_gate, dense FFN) and IQ3_S (token_embd only, so a CPU dequant for get_rows is enough). Also needs Q4_K for the other down experts (have it), IQ4_XS for attn_v_b (have it).
2. Safe fallback: **bartowski IQ2_M** (43.64 GB, 1 file). Experts 39.68 GB = 36.96 GiB, lots of headroom. New kernel: only IQ3_S (down_exps on 9 layers plus token_embd). Everything else is already supported (IQ2_S, Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL). This is the fastest path to a first working port.
3. Q2_K_L (46.29 GB) is a worse deal for eomoe: needs three new formats (Q2_K, Q3_K, Q5_1) for quality similar to IQ2_M.

Suggested plan: bring up on IQ2_M (one new format), then add IQ3_XXS and move to the IQ3_XXS file if the fence allows. Unverified: quality ranking between IQ2_M and IQ3_XXS on this model (bartowski states no PPL/KLD measurements: "Perplexity/KLD measured: no").

## 5. Tokenizer and chat template

- Tokenizer: BPE, byte level. HF `tokenizer.json` pre_tokenizer is a `Sequence` of `Split` (regex below, behavior Isolated) then `ByteLevel(add_prefix_space=false, use_regex=false)`: https://huggingface.co/inclusionAI/Ling-3.0-flash/blob/main/tokenizer.json

  ```
  '(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+
  ```

  Note single digits (`\p{N}`, no `{1,3}`).
- GGUF: `tokenizer.ggml.model = gpt2`, `tokenizer.ggml.pre = bailingmoe2`, which llama.cpp maps to `LLAMA_VOCAB_PRE_TYPE_BAILINGMOE` (same regex, possessives made greedy, digits split by a separate rule): https://github.com/ggml-org/llama.cpp/blob/master/src/llama-vocab.cpp (around line 2741 and the `BAILINGMOE` case). `add_bos_token` = false.
- Chat template: "Bailing V3" (https://huggingface.co/inclusionAI/Ling-3.0-flash/blob/main/chat_template.jinja), also embedded in the GGUF. Format:

  ```
  <role>SYSTEM</role>{system}\ndetailed thinking on<|role_end|><role>HUMAN</role>{user}<|role_end|><role>ASSISTANT</role>\n<think>
  ```

  - Thinking on by default; `enable_thinking=false` emits `\n<think></think>`. "detailed thinking on/off" is appended to the system turn unless the user system prompt already contains it.
  - Prior assistant turns keep their reasoning (`preserved_thinking = true`): `<role>ASSISTANT</role>\n<think>...</think>content`.
  - Tools: listed as JSON inside `<tools></tools>` in the system turn. Calls use a GLM-style XML format:
    ```
    <tool_call>{name}
    <arg_key>k</arg_key>
    <arg_value>v</arg_value>
    </tool_call>
    ```
  - Tool results: `<role>OBSERVATION</role>\n<tool_response>\n...\n</tool_response><|role_end|>` (consecutive tool messages share one OBSERVATION turn).
  - eos id 156895. Recommended sampling (model card): temperature 0.6, top_p 0.95, top_k 20.

## 6. Gaps versus what eomoe already has

### KDA vs Qwen3.5-style Gated DeltaNet (`src/qwen35.rs`)

Same core: delta rule `S = decay * S; S += beta k (v - S^T k)^T; o = S^T q`, L2-normed q/k, q scaled by 1/sqrt(d), depthwise conv 4 + silu, per-head RMSNorm on the output times a gate. Differences:

1. Decay is per key channel (a 128-vector per head), not one scalar per head. The state update becomes `S[c, :] *= alpha[c]` instead of `S *= alpha`. The decay projection is full width (2560 -> 4096) instead of 2560 -> 32.
2. Decay formula: `log alpha = -5 * sigmoid(ssm_a[h] * (x W_f + dt_bias))`, with `ssm_a` already exp(A_log) in the GGUF. Qwen3.5 uses `softplus(alpha + dt_bias) * ssm_a` (ssm_a negative). Different nonlinearity, bias is per channel (4096) not per head.
3. Separate q, k, v projections and three separate convs (each [4, 4096]), not one fused `attn_qkv` + one conv. Conv state is 3 x [3, 4096].
4. No head grouping: 32 q/k heads and 32 v heads, all d = 128 (the Qwen4 GGUF eomoe runs has ssm.group_count 16 k heads vs 32 v heads, per docs/research/qwen4-arch.md).
5. Output gate is `sigmoid(x W_g)` per channel (Qwen3.5 uses silu(z); Qwen4 already switched to sigmoid). Norm weight [128] shared by all heads.
6. Beta from its own 2560 -> 32 projection, F32 in the GGUF (not fused with alpha).

### Gated MLA vs DeepSeek-style MLA (`src/glm.rs`)

1. No q LoRA: plain `attn_q` 2560 -> 32 x 192 (GLM path assumes `q_a` + `q_a_norm` + `q_b`).
2. Head dims differ: nope 128, rope 64, v 128 (GLM: nope 192, rope 64). Latent 512 is the same. Cache stays [512 | 64] per token.
3. Head-wise output gate: `attn_out_h *= sigmoid((x W_gate)[h])` with `attn_gate` [2560 -> 32], computed from the attention input, applied before `attn_output`. DeepSeek MLA has no gate.
4. RoPE theta 6e6, NORM (pairwise) rope on 64 dims, no YaRN, softmax scale 1/sqrt(192).
5. Only 7 MLA layers, so the KV cache is small (about 8 KB per token at f16).

### MoE and other gaps

- Router: sigmoid + expert bias + group-limited top-k (8 groups, top 4 by sum of top-2) + renormalize + x2.5, fp32 router weights (F32 in the GGUF). Ungated shared expert.
- SwiGLU clamp on late layers (experts 35..41 at 4.0, shared 34..39 at 5.0 and 40..41 at 7.0).
- 512 experts of 768 wide: each expert slice is small (Q4_K gate row block is 2560 x 768), so expert cache granularity is finer than Qwen.
- 2 leading dense layers (SwiGLU 6144).
- New GGUF types depending on the quant (see section 4).
- MTP block for speculative decoding (optional).
