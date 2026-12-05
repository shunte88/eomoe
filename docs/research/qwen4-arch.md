# Qwen4-35B-A3B (`qwen4exp`) implementation spec

Reference: llama.cpp `db7654f` (`~/.local/share/local-code-llm/llama.cpp`). All `file:line` citations are at that commit and come from `git show db7654f:<path>`. Model files: `~/.local/share/eomoe/models/Qwen4-35B-A3B-Q4_K_M/` (3 splits, 882 tensors) plus `mtp-Qwen4-35B-A3B-Q8_0.gguf`. The metadata values below were read directly from those headers.

Shorthand: `M = src/models/qwen4exp.cpp`, `IDX = src/llama-memory-hybrid-idx.cpp`, `conv = conversion/qwen4exp.py`.

Base: this is the qwen35moe skeleton (DeltaNet 3:1 full attention, gated attention, softmax top-8 MoE with a sigmoid-gated shared expert). It adds four things:

1. hyper-connections: a 4-stream residual;
2. QSA, an indexer-selected block-sparse mask on the full-attention layers;
3. a PLE n-gram "engram" embedding injected at layer 1;
4. an MTP head whose input is the full hc-wide hidden state.

The DeltaNet output gate also changes, from silu to sigmoid.

## 0. Hyperparameters (from the GGUF)

| key | value |
|---|---|
| n_embd | 2048 |
| n_layer | 40 (main) + 1 MTP layer (il = 40, in the MTP GGUF) |
| attention | head_count 16, head_count_kv 2, key/value length 256 |
| rope | dimension_count (n_rot) 64, sections [11,11,10,0], freq_base 1e7, IMROPE (`src/llama-model.cpp:4007`) |
| rms eps | 1e-6 |
| recurrent_layers | full attention on il = 3,7,11,...,39 (10 layers); the other 30 are DeltaNet |
| ssm | conv_kernel 4, state_size 128, group_count 16, time_step_rank 32, inner_size 4096 |
| MoE | expert_count 256, expert_used 8, expert ffn 512, shared ffn 512 |
| hyper_connection | count (hc) 4, low_rank 256 |
| indexer | head_count 4, key_length 128, top_k 2048 |
| compress_ratios | 4 on full-attention layers, 0 on DeltaNet layers |
| ple | layers [1], ngram_size 3, heads_per_ngram 8, conv_kernel 4 |
| ple ids | eos_token_id **248044** (`<\|endoftext\|>`, not `<\|im_end\|>`), image_token_id 248056 |
| embedding_length_per_layer_input | 128 |
| ple.layer_multipliers (u64) | [23703573157769, 20109073645365, 8052911324071] |
| ple.head_offsets (u64) | [0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747] |
| ple.head_vocab_sizes (u64) | [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339] |
| tokenizer | gpt2 / pre `qwen4`, eos 248046, pad 248044, no BOS |
| context_length | 1048576 |

Derived values:

- `n_embd_out = hc*n_embd = 8192` (M:54).
- `ple_n_heads = (ngram-1)*heads_per_ngram = 16` (M:116); PLE head dim 128 (M:117).
- `indexer_kpool = 4`, the single shared nonzero ratio. It must be >1 and must divide top_k (M:64-79).
- `kpool_row = 2` (raw | pooled), `by_order = true`, `select_tail = true` (M:80-83).

Validation rules:

- Exactly one PLE layer is allowed, and it must be recurrent (M:94-98, M:161-166).
- The PLE u64 arrays are narrowed to int32 (M:134-148).
- The converter shifts HF's 1-based `ple_layer_ids` to 0-based (conv:138).
- PLE eos is HF `eos_token_id[-1]` (conv:169).

## 1. Per-token forward pass

Notation: `x` is a row vector. `W·x` means a GGUF tensor of ggml shape `{in, out}` applied to `x`. `RMS(v)` is `v / sqrt(mean(v²) + 1e-6)`. `σ` is the sigmoid. Single sequence, decode position `p` (0-based), token `t_p`.

### 1.1 Embeddings and the residual streams

```
e        = tok_embd[t_p]                       # [2048], Q8_0 row (M:485)
R[s]     = e   for s = 0..3                    # residual R: [2048, 4] (M:499-505)
```

There is no embedding scaling.

### 1.2 Hyper-connection mix (pre-block), `build_hc_mix` (M:360-428)

Per block kind (`attn` or `ffn`) and layer, the weights are:

| weight | shape | role |
|---|---|---|
| `w_norm` | `{2048,4}` | F32, gamma per stream; the converter folded 1+w into it (M:374) |
| `W_di` | `{8192, 260}` | merged; rows 0..255 = down, 256..259 = inject |
| `W_up` | `{256, 8192}` | up |

```
xn[s]   = RMS(R[s]) ⊙ w_norm[:, s]             # norm over each 2048-stream separately (M:375)
xflat   = concat_s xn[s]                       # [8192], stream-major
li      = (1/4) · W_di · xflat                 # [260]; the 1/hc scale covers both parts (M:381-389)
lo      = silu(li[0:256]);  inject = li[256:260]
gate    = W_up · lo                            # [8192] -> gate[s] = gate[s*2048:(s+1)*2048] (M:393-394)
h       = (1/4) · Σ_s xn[s] ⊙ σ(gate[s])       # block input [2048] (M:397-419)
```

The fused op `ggml_dsv4_hc_pre_gated` computes the same thing (ggml.h:2557-2564). There is no sinkhorn and no cross-stream matrix.

### 1.3 Hyper-connection combine (post-block), `build_hc_combine` (M:430-458)

```
R[s] += 2·σ(inject[s]) · y                     # y = block output [2048]; identity comb (M:438-454)
```

`inject` comes from the same mix call that produced the block input.

### 1.4 Layer loop (M:507-562)

```
for il in 0..39:
    if il == 1:  R = PLE(R)                    # before the attn mix (M:514-516), section 1.7
    h, inj = hc_mix(R, hc_attn_*)
    y = DeltaNet(h)  if recurrent(il)  else  FullAttn(h)
    R = hc_combine(R, y, inj)
    h, inj = hc_mix(R, hc_ffn_*)
    y = MoE(h)
    R = hc_combine(R, y, inj)
    (control vector, ignore; added in db7654f)
h_mtp = flatten(R)                             # [8192], taken before the head mixer (M:565-568)
```

### 1.5 Head (M:570-585)

```
h, _   = hc_mix(R, output_hc_norm{2048,4}, output_hc_down{8192,256}, output_hc_up{256,8192}, no inject)
logits = output · h                            # output {2048, 248320}
```

The head mix output is `result_norm` (M:576-583). There is no separate final RMSNorm and no `output_norm` tensor (M:186-192). `output` falls back to `tok_embd` if it is absent (M:194-197); in this GGUF it is present.

### 1.6 Full attention with output gate (`build_layer_attn`, M:1022-1097)

These are the 10 layers il = 3 + 4k:

```
qg      = attn_q · h                           # {2048, 8192}; per head 512 rows = [q 256 | gate 256] (M:1041-1064)
q_h     = RMS(qg[h, 0:256])   ⊙ attn_q_norm    # 16 heads, gamma {256}
g_h     = qg[h, 256:512]
k_j     = RMS(attn_k · h)_j   ⊙ attn_k_norm    # 2 kv heads ×256
v_j     = (attn_v · h)_j
q, k    = IMRoPE(q, k, pos)                    # n_rot 64 of 256, sections [11,11,10,0], base 1e7 (M:1069-1070)
o_h     = softmax(q_h·K_{j(h)}ᵀ / 16 + mask) · V_{j(h)}   # GQA 8:1, scale 1/sqrt(256) (M:1076)
y       = attn_output · concat_h(o_h ⊙ σ(g_h))  # {4096, 2048} (M:1087-1094)
```

Text positions are `[p,p,p,0]` (llama-batch.cpp:180,191; llama-graph.cpp:270-302). With every section on the same `p`, IMRoPE equals NeoX rope on the first 64 dims, which is what qwen35moe already does. The only difference from qwen35moe is `mask`: under QSA it is the selection mask from section 1.9 instead of the causal mask (M:963-1020).

QSA is active when the idx cache exists and the ratio is >0 (M:1033). The Hadamard rotation in `build_attn_qsa` only applies to `self_k_rot` quantized-rot caches (M:963-1020) and is irrelevant to the math.

### 1.7 PLE / engram (layer 1 only)

**Hash, on the CPU** (`llm_graph_input_qwen4exp_ple::set_input`, M:1314-1386).

```
ctx[0] = t_p                                   # image-embedding positions use 248056 (M:1321-1327)
for s in 1..2:                                 # predecessor s positions back
    t = token at the largest cached cell pos <= p-s; NULL if p-s < 0
    cut |= (t is NULL) or (t == 248044)
    ctx[s] = 248044 if cut else t              # once cut, all older are eos (M:1349-1360)
# t_p == eos does NOT cut its own context
for n in 2..3:
    mixed = XOR_{j<n} (u64(ctx[j]) * mult[j])  (wrapping u64 multiply)
    for g in 0..7:
        hh = (n-2)*8 + g
        row[hh] = mixed % vocab[hh] + offset[hh]   (M:1362-1373)
```

Predecessor lookup: llama-kv-cache.cpp:2159-2215 and llama-kv-cells.h:395-410.

The 16 rows are uploaded as int32. The maximum row is 160003086, below the 160003584 rows in the table. Only `<|endoftext|>` (248044) resets the context; `<|im_end|>` (248046) does not.

Test vectors, computed in Python from the formula above (not captured from llama.cpp):

| ctx (cur, prev1, prev2) | rows[0..15] |
|---|---|
| (100, 248044, 248044), i.e. p=0 | 5545709 16755459 21749681 38186478 46929569 58784278 66626256 72945455 84194063 90471018 108727164 114620943 120107982 131727335 144452681 158008348 |
| (300, 200, 100) | 6259723 12723111 27439337 33525505 49653842 52559602 63294307 72452829 80933319 92836577 108572479 110493220 123061349 136282525 146672077 158510839 |
| (248044, 248044, 248044) | 1179884 18354432 27190838 30055442 42552116 57868728 64784150 71135977 87339278 94072764 108971965 118838105 126544371 133134963 144843055 159640977 |

**Embedding gather** (`build_inp_ple`, M:1423-1444):

```
emb = concat_hh per_layer_token_embd[row[hh]]  # [128*16 = 2048], head-major blocks
```

An optional F32 scale applies if present (M:199-224); this GGUF has none.

**Block** (`build_ple`, M:1446-1518). `R` is `[2048,4]`; `gnorm(v, w)` means per-stream `RMS(v[s]) ⊙ w[:,s]`.

```
key   = gnorm(ple_key · emb  -> [2048,4], ple_norm_key)         # ple_key {2048, 8192}
query = gnorm(R, ple_norm_query)
value = ple_value · emb                                         # {2048, 2048}
s_s   = Σ(key[s] ⊙ query[s]) / sqrt(2048)                       # scalar per stream
g_s   = σ( sgn(s_s) · sqrt(max(|s_s|, 1e-6)) )
G[s]  = value · g_s                                             # [2048,4]
N     = gnorm(G, ple_norm_conv)  -> flat [8192]
c[ch] = Σ_{k=0..3} w[k,ch] · N_{p-(3-k)*3}[ch]                  # depthwise causal conv, dilation 3
R     = R + G + silu(c)  (reshaped [2048,4])
```

The conv weight `w` is `ple_conv1d {4,8192}`. The conv taps are at offsets −9, −6, −3 and 0 (M:1486-1511), and the conv history is the previous 9 `N` rows of the sequence.

### 1.8 DeltaNet layers (`build_layer_attn_linear`, M:1099-1229)

These are numerically identical to qwen35moe, with two exceptions:

- **Merged tensors** (M:240-255, M:280-290). `attn_qkv_gate {2048, 12288}` is the qkv projection (8192 = q 16×128 | k 16×128 | v 32×128) followed by z (4096). `ssm_beta_alpha {2048, 64}` is beta (32) followed by alpha (32). `create_merged` concatenates the first-named tensor first; the converter merges in that order (conv:220ff). Confirm by comparing the first output rows against qwen35's separate-tensor path if in doubt.
- **Output gate**: `o = RMS(core) ⊙ ssm_norm ⊙ σ(z)` replaces qwen35's `silu(z)`. M:723 calls this "the one numerical difference from Qwen3.5's GDN".

### 1.9 QSA: indexer and block-sparse mask (M:825-960, IDX)

Weights per full-attention layer:

| tensor | shape | type |
|---|---|---|
| `indexer.q_proj` | {2048, 512} (4 heads × 128) | BF16 |
| `indexer.k_proj` | {2048, 128} | BF16 |
| `indexer.q_norm`, `indexer.k_norm` | {128} | F32 |

The converter splits HF `index_qk_proj` into q (the first 512 rows) and k (conv:200), and folds +1 into the zero-centred gammas (conv:209).

Per token `p`, at each full-attention layer:

```
kraw_p   = indexer.k_proj · h                  # [128], no norm, no rope (M:841-847)
           stored in the idx cache rounded to the attention cache's type_k (IDX:69)
when block b = {4b..4b+3} completes:           # by-order pools: consecutive positions (IDX:447-451)
    kpool_b = RMS(mean(kraw_{4b..4b+3})) ⊙ k_norm
    kpool_b = rope(kpool_b, pos = 4b)          # rotated at the FIRST member's position (IDX:884-889)
    stored in the row of the LAST member (IDX:871), also type_k   (M:852-875)
q        = rope( RMS(indexer.q_proj · h -> [128,4]) ⊙ q_norm , pos = p )   # (M:877-881)
score_b  = Σ_{h=0..3} max(q_h · kpool_b, 0) · (1/sqrt(128))   (M:883-886; ggml-cpu/ops.cpp:12719-12800)
```

The rope here is the same `build_rope` as for attention, i.e. IMRoPE with n_rot 64 over the 128 dims (llama-graph.cpp:1859-1880). The idx cache itself has rope type NONE, so raw keys are never re-shifted (IDX:58-60). The per-head weight is the constant `1/sqrt(128)`; there is no learned weight projection.

Selection:

```
n_complete = (p+1) / 4                         # integer division
picked     = top-min(n_complete, top_k/4 = 512) blocks by score     (M:889-891; IDX:937-962)
tail       = the (p+1) % 4 most recent cells: p, p-1, ...            (IDX:977-1001)
visible    = all positions of picked blocks ∪ tail
mask       = 0 on visible, -inf elsewhere
```

- `ggml_top_k` output order does not matter (ggml.h:2253-2255).
- A picked block counts as live when its score is > −inf (M:893-959).
- `n_sel = kpool·min(n_pool, top_k/kpool) + kpool − 1` (M:808).

**Exact equivalence to dense causal attention:** QSA is dense whenever `(p+1)/4 ≤ 512`, i.e. `p+1 ≤ 2051`. In that case every complete block is picked and the tail covers the rest, so visible = {0..p}. Beyond 2051 tokens only 512 blocks (2048 positions) plus a tail of 0 to 3 positions are visible. When `(p+1) % 4 == 0`, the token's own block must win top-k for the token to see itself.

**UNKNOWN:** how `ggml_top_k` breaks ties between equal scores. Equal scores are likely, because relu can drive many to 0. This makes logits beyond 2051 tokens implementation-defined, and bit-exact matching there may be impossible.

The oracle stores raw keys in `type_k` before pooling. If it runs with `-ctk q8_0`, the pooled keys are built from q8-rounded raw keys.

### 1.10 MoE (`build_layer_ffn`, M:1231-1285)

Identical to qwen35moe:

```
l   = ffn_gate_inp · h                         # {2048,256}, F32
w   = softmax(l); E = top8(w); w_E /= Σ w_E   # norm_w = true; expert_weights_scale unset, so skipped (llama-graph.cpp:2569-2570)
y   = Σ_{e∈E} w_e · down_e( silu(gate_e h) ⊙ up_e h )         # 512 hidden, Q4_K
y  += σ(ffn_gate_inp_shexp · h) · down_s( silu(gate_s h) ⊙ up_s h )   # shared expert 512, Q8_0
```

The dense-FFN fallback exists in code but is unused by this model.

## 2. GGUF tensors

Shapes are ggml `{ne0, ne1, ...}` (input first). Types are from this Q4_K_M file.

### Global

| tensor | shape | type | role |
|---|---|---|---|
| token_embd | {2048, 248320} | Q8_0 | input embedding |
| output | {2048, 248320} | Q8_0 | lm head; separate tensor, not tied |
| output_hc_norm | {2048,4} (stored as 8192) | F32 | head mix per-stream gamma |
| output_hc_down | {8192, 256} | BF16 | head mix down |
| output_hc_up | {256, 8192} | BF16 | head mix up |
| per_layer_token_embd | {128, 160003584} | IQ4_NL (type 20), 72 B/row, about 11.5 GB | PLE n-gram table, `TENSOR_READ_LAZY` (M:199-224) |

### Every layer il = 0..39

| tensor | shape | type | role |
|---|---|---|---|
| hc_attn_norm | 8192 = {2048,4} | F32 | attn mix gamma |
| hc_attn_down_inject | {8192, 260} | Q8_0 | merged down (256) and inject (4) rows (conv merges) |
| hc_attn_up | {256, 8192} | Q8_0 | attn mix up |
| hc_ffn_norm | 8192 | F32 | ffn mix gamma |
| hc_ffn_down_inject | {8192, 260} | BF16 | ffn mix down and inject |
| hc_ffn_up | {256, 8192} | BF16 | ffn mix up |
| ffn_gate_inp | {2048, 256} | F32 | router |
| ffn_gate_exps, ffn_up_exps | {2048, 512, 256} | Q4_K | experts |
| ffn_down_exps | {512, 2048, 256} | Q4_K (some layers may be Q6_K per Q4_K_M; read the type per tensor) | experts |
| ffn_gate_inp_shexp | {2048} | F32 | shared-expert sigmoid gate |
| ffn_gate_shexp, ffn_up_shexp | {2048, 512} | Q8_0 | shared expert |
| ffn_down_shexp | {512, 2048} | Q8_0 | shared expert |

`create_merged` also accepts the separate pairs, e.g. `hc_*_down` and `hc_*_inject` (M:240-265).

### DeltaNet layers (il ≠ 3 mod 4), M:280-290

| tensor | shape | type | role |
|---|---|---|---|
| attn_qkv_gate | {2048, 12288} | Q8_0 | qkv (8192) then z (4096) |
| ssm_conv1d | {4, 8192} | F32 | short conv over qkv |
| ssm_dt.bias | {32} | F32 | dt bias |
| ssm_a | {32} | F32 | A (log-form as in qwen35) |
| ssm_beta_alpha | {2048, 64} | BF16 | beta (32) then alpha (32) |
| ssm_norm | {128} | F32 | gated RMSNorm gamma |
| ssm_out | {4096, 2048} | Q8_0 | output projection |

### Full-attention layers (il = 3 mod 4), M:267-279

| tensor | shape | type | role |
|---|---|---|---|
| attn_q | {2048, 8192} | Q8_0 | per head [q 256 \| gate 256] |
| attn_k, attn_v | {2048, 512} | Q8_0 | 2 kv heads |
| attn_q_norm, attn_k_norm | {256} | F32 | qk-norm |
| attn_output | {4096, 2048} | Q8_0 | output projection |
| indexer.q_proj | {2048, 512} | BF16 | indexer q, 4 heads × 128 |
| indexer.k_proj | {2048, 128} | BF16 | indexer k |
| indexer.q_norm, indexer.k_norm | {128} | F32 | indexer norms (+1 folded) |

### PLE layer (blk.1, additionally), M:292-299

| tensor | shape | type | role |
|---|---|---|---|
| ple_key | {2048, 8192} | Q8_0 | key projection |
| ple_value | {2048, 2048} | Q8_0 | value projection |
| ple_norm_key, ple_norm_query, ple_norm_conv | 8192 = {2048,4} | F32 | grouped norms (+1 folded) |
| ple_conv1d | {4, 8192} (code expects {4,1,8192}; the converter squeezes, conv:213) | BF16 | dilated depthwise conv |

### MTP GGUF

`block_count` is 41 and `nextn_predict_layers` is 1. The file carries its own `token_embd` and `output` (Q8_0) plus blk.40 only. blk.40 has the full-attention and QSA tensor set, the hc_attn and hc_ffn mix tensors, and MoE. Everything is Q8_0 except the BF16 indexer projections and the F32 norms. There are no PLE or ssm tensors. The extra tensors (M:322-334):

| tensor | shape | role |
|---|---|---|
| nextn.eh_proj | {4096, 2048} | input columns 0..2047 = embedding part, 2048..4095 = hidden part (conv:195) |
| nextn.enorm | {2048} | embedding RMSNorm gamma |
| nextn.hnorm | {8192} | one RMSNorm over the full 8192 (M:329, commit 0a06981) |
| nextn.hc_head_norm | {8192} | MTP head mix gamma |
| nextn.hc_head_down | {8192, 256} | MTP head mix down |
| nextn.hc_head_up | {256, 8192} | MTP head mix up |

## 3. Persistent decode state (per sequence, at 64K = 65536 tokens)

| state | per token | at 64K | notes |
|---|---|---|---|
| Full-attention KV, 10 layers × (K 2×256 + V 2×256) | 10240 elements: f16 20480 B; q8_0 10880 B | f16 1.25 GiB; q8_0 680 MiB | same as qwen35moe |
| Idx cache, llama.cpp layout: 10 × 256 elements (raw 128 \| pooled 128) | f16 5120 B | 320 MiB (q8_0 170 MiB) | rows `head_size*kpool_row` (IDX:56), type = type_k (IDX:69) |
| Idx cache, minimal: pooled 128 per 4 tokens + ≤3 raw tail keys per layer | f16 640 B | about 40 MiB | raw keys are needed only until their block completes; keep them longer if rollback (MTP reject) may cross a block boundary |
| DeltaNet: 30 × (conv 3×8192 f32 = 96 KiB + ssm 32×128×128 f32 = 2 MiB) | n/a | 62.8 MiB fixed | same as qwen35moe |
| PLE conv history: 9 × 8192 f32 | n/a | 288 KiB fixed | `ple_conv_state = (4-1)*3*4*2048` (llama-hparams.cpp:283-290), stored in `cache_ple_r_l`, type_r (llama-memory-recurrent.cpp:139-148) |
| n-gram history | n/a | the last 2 tokens | llama.cpp reads them from the KV cells |
| MTP layer: KV 1024 elements + idx 256 elements | f16 2560 B | 160 MiB | MTP context holds only layers ≥ 40 (llama-model.cpp:3441-3486) |
| hyper-connection streams | n/a | none | the 4-stream residual is per token, not carried across tokens |

The PLE table is not decode state, but it is resident memory: 11.5 GB of IQ4_NL. Keep it on the host (mmap) and gather 16 rows of 72 B per token, about 1.2 KB per token over PCIe or a host dequant.

The idx cache can be skipped for compute while `p+1 ≤ 2051`. The pooled keys (or the raw keys) must still be produced and kept, because they are needed the moment the context crosses 2051.

## 4. MTP head (`graph_mtp`, M:590-683)

Inputs are `h_p`, the main model's `flatten(R)` [8192] at position p taken before the head mixer (M:565-568), and the next token `x_{p+1}`. The MTP layer runs at position p+1 (common/speculative.cpp:1947).

```
hn     = RMS(h_p over all 8192) ⊙ hnorm  -> [2048,4]       # one norm over the full width (M:642-644; 0a06981)
en     = RMS(token_embd_mtp[x_{p+1}]) ⊙ enorm               # [2048] (M:646-648)
R[s]   = eh_proj · concat(en, hn[s])                       # one matmul over the 4 streams (M:650-654; a105b19)
h,inj  = hc_mix(R, blk.40.hc_attn_*);   y = FullAttn_QSA(h, il=40);  R = combine(...)
h,inj  = hc_mix(R, blk.40.hc_ffn_*);    y = MoE(h);                  R = combine(...)   (M:656-664)
h_next = flatten(R)                                        # for chained drafting (M:666-671)
h,_    = hc_mix(R, nextn.hc_head_norm/down/up, no inject)
logits = output_mtp · h                                    # (M:673-682)
```

What changed relative to qwen35moe MTP:

- The hidden input is 8192 wide, not 2048.
- `hnorm` normalizes all 8192 values at once. Before 0a06981 it was per stream.
- `eh_proj` is applied per stream with the shared `en`.
- The attention block is a QSA layer, and the MTP layer has its own KV and idx cache.
- The output uses an hc head mixer and not a plain RMSNorm.

## 5. Tokenizer and chat template vs qwen35

### Pre-tokenizer

`"qwen4"` maps to `LLAMA_VOCAB_PRE_TYPE_QWEN35` with `ignore_merges = true` and `clean_spaces = false` (src/llama-vocab.cpp:2586-2589). The regex is identical to qwen35 (llama-vocab.cpp:410-415). The only behavioural change is `ignore_merges`: a pre-token that exists whole in the vocab is emitted as one token without running BPE (llama-vocab.cpp:739-742).

eomoe already has this plumbing (`src/tokenizer.rs:86-95`). Support is one table entry: `("gpt2","qwen4") => (&[QWEN35_PRE][..], true)`.

### Vocabulary

Tokens and merges are identical to Qwen3.6. Six token types changed from USER_DEFINED (4) to CONTROL (3):

| id | token |
|---|---|
| 248058 | `<tool_call>` |
| 248059 | `</tool_call>` |
| 248066 | `<tool_response>` |
| 248067 | `</tool_response>` |
| 248068 | `<think>` |
| 248069 | `</think>` |

Consequences, based on llama.cpp's general CONTROL handling (not qwen4-specific code; lines not pinned):

- Literal `<think>` in user text is not matched as a special token when parse_special is off.
- When detokenizing with special=false, these tokens render as empty.

eomoe's think and tool-call parsers must therefore detokenize them, i.e. treat them like `<|im_end|>`-class specials that are still rendered to text for parsing. Verify against eomoe's current special-token rendering.

### Chat template (11670 chars, in the GGUF)

- **System preamble.** Every prompt opens with `<|im_start|>system\nReasoning effort is set to {effort}.` If tools are present it adds `\n\n# Tools ... <tools>{json per line}</tools>` and the qwen3-coder XML call format, then `<|im_end|>\n`.
  - `effort` is one of xhigh, high, low or off. It defaults to high, and `enable_thinking=false` forces off. Conflicting settings raise an exception.
- **User system and developer messages** are not merged into the preamble. Each becomes its own `<|im_start|>system` turn; developer maps to system.
- **Assistant turn.** `<|im_start|>assistant\n<think>`, then:
  - if effort is off and there is no reasoning: `</think>`;
  - otherwise: reasoning + `</think>`.
  - Then content, then tool calls (`<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>`), then `<|im_end|>\n`.
  - There is no newline after `<think>` or `</think>`, unlike qwen35's `<think>\n...\n</think>\n\n`.
  - `preserve_thinking` defaults to true, so past reasoning is kept.
- **Tool result.** `<|im_start|>tool\n{content}\n<|im_end|>\n`. qwen35 wraps tool results in `<tool_response>` inside a user turn.
  - Consecutive text-only tool results are reordered to match the assistant's `tool_calls` id order.
- **Generation prompt.** `<|im_start|>assistant\n<think>`, plus `</think>` when effort is off.
- **Masking.** The template uses `{% generation %}` blocks; eomoe already strips them (`src/template.rs:21-25`).

Matching llama.cpp changes in commit 74e7f44:

- **Parser** (common/parsers/qwen3-coder.cpp):
  - detects compact `<think>…</think>content` with no newlines;
  - thinking end tags are `{"</think>", "<tool_call>"}`, so a tool call implicitly ends reasoning;
  - the tool role is `<|im_start|>tool\n`.
- **Server** (server-common.cpp): `reasoning_effort: "off"` disables thinking. Pass `reasoning_effort` through to the template.

## 6. Delta vs eomoe's qwen35moe, ranked by implementation effort

1. **QSA indexer and k-pool sparse mask. Largest.**
   - New per-layer idx cache with block pooling and rope at the first member's position.
   - Lightning-indexer score kernel, top-512 selection and a sparse attention mask or gather; the existing attention kernels need a block-list variant.
   - Rollback interaction with MTP.
   - Shortcut: for `p+1 ≤ 2051` the result is exactly dense, so ship dense attention and just maintain the pooled keys. Implement selection only for long context.
   - Tie-breaking past 2051 is UNKNOWN, so long-context oracle comparisons need tolerance.
2. **Hyper-connections. Medium.**
   - The residual becomes [2048,4].
   - Two mixes and two combines per layer. Each mix is a grouped RMS, an 8192→260 GEMV (Q8_0 or BF16), silu, a 256→8192 GEMV, sigmoid and a mean.
   - Head mixer in place of the final norm.
   - Touches every layer's plumbing, but each kernel is simple. Needs BF16 GEMV (src/quant.rs has BF16).
3. **PLE engram. Medium.**
   - CPU hash: trivial.
   - IQ4_NL dequant: new quant type, absent from src/quant.rs.
   - 11.5 GB host-resident table with a 16-row gather per token.
   - The key/query gate.
   - Dilated depthwise conv with 9-step history in recurrent state, chunked-prefill-correct (history prepended).
   - n-gram cut rule on eos 248044.
4. **MTP changes. Small to medium.**
   - 8192-wide hnorm, per-stream eh_proj, a QSA layer with its own KV and idx cache, and the hc head mixer.
   - Reuses items 1 and 2.
5. **Tokenizer and template. Small.**
   - `ignore_merges` entry.
   - CONTROL-token rendering for think and tool tags.
   - New think format without newlines and a separate tool role in the parser.
   - `reasoning_effort` plumbing.
6. **DeltaNet. Trivial.**
   - `σ(z)` replaces `silu(z)` in the gated norm.
   - Split the merged `attn_qkv_gate` and `ssm_beta_alpha` loads.

### Independently validatable pieces

- **PLE hash.** A pure CPU function; check it against the test vectors in section 1.7. To get llama.cpp-captured rows, dump the `rows` input tensor of `llm_graph_input_qwen4exp_ple` (not done here).
- **IQ4_NL dequant.** Compare a dequantized `per_layer_token_embd` row against gguf-py's numpy dequantizer.
- **HC mix and combine.** Build a CPU f32 reference from section 1.2/1.3. llama.cpp names the intermediates `hc_norm`, `hc_inject`, `hc_gate`, `hc_mixed`, `hc_combine`, `ple_gate`, `ple_gated_value` and `ple_conv_out`, so `GGML_SCHED` or eval-callback dumps can be compared per layer.
- **Dense-equivalence of QSA.** Every prompt up to 2051 tokens must match llama.cpp's logits with no indexer at all. This validates everything except selection.
- **Selection logic.** Unit-test visibility (picked blocks plus tail) against IDX:937-1001 on synthetic scores without ties.
- **MTP.** Compare MTP logits against llama.cpp's draft logits for fixed (h_p, x_{p+1}), or use the acceptance rate as a smoke test.
- **Oracle settings.** Match `-ctk` to eomoe's KV type, because the idx cache inherits type_k (IDX:69).
