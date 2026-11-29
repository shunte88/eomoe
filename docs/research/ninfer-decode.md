# ninfer-all decode: what it does and what eomoe could adopt

Primary source: [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all) (Apache-2.0, C++/CUDA), read at
`master` = `cbf1e8d7` (2026-11-29). Paths below are relative to that tree. I read the docs and some source. I did not build or run anything.
Anything I could not confirm is marked **(unverified)**. This note describes ideas only. No code was copied.

## 0. The headline number, in context

The "123-140 tok/s on Qwen3.6-35B-A3B, RTX 4080, 3 GiB expert cache" figure comes from one table, `docs/cli.md:477-539`
("Route bias toward held experts"), added in commit
[e39227c0](https://github.com/iamwavecut/ninfer-all/commit/e39227c0):

| Cache | `--expert-route-bias B` | Decode tok/s | Expert hit rate | Perplexity |
|---|---|---|---|---|
| 3,072 MiB | 0 (exact) | **123.5** | 75.2% | 6.1888 |
| 3,072 MiB | 0.005 | **140.1** | 83.2% | 6.2677 (+1.27%) |
| 3,072 MiB | 0.02 | 159.4 | 90.5% | 7.0630 (+14.1%) |

- **123.5 is the exact baseline. 140.1 is a lossy mode.** At decode time the router adds `B` to the softmax probability of every
  expert that is already in VRAM before it takes the top-k, so a cached expert replaces an uncached one whose score is close.
  The chosen experts keep their unbiased weights, and prompts are routed as trained. The docs say plainly that output then depends on
  what the cache holds, "even with greedy sampling".
- **The test conditions are narrow:** RTX 4080 16 GB (PCIe 4.0 x16), Ryzen 9 9950X (16 cores, AVX-VNNI), host experts, greedy,
  **a 28-70 token prompt and 384 new tokens**, one run per row, no spread reported.
- **The weights are not a GGUF Q4_K_M.** The "official" 35B-A3B artifact is their own conversion of the HF checkpoint, recipe
  `qwen3_6_35b_a3b`: Q4 experts, Q5/Q6 expert down, Q8 shared and projection weights (`docs/weight-conversion.md:70`).
- **Speculative decoding was probably off in that table (unverified).** The table does not list `--spec`, and the CLI says
  "Speculative decoding is disabled by default" (`docs/cli.md:189`). Its default list names MTP only for Flash-Next, Gemma 4,
  Edge0 and Inkling 2.

The claim that "MTP, DFlash and DSpark produce 123-140" mixes several separate README items. DSpark and the 126-130 tok/s figure
belong to **Inkling 2**, not Qwen3.6 (`docs/cli.md:291-301`).

## 1. How it reaches its decode speed

### 1a. Expert cache policy (exact, the biggest structural lever)

The policy is the "expert tier", `src/core/expert_tier.h:1-47`, described in `docs/qwen3-8-flash-next.md:308-362`. They say
it was ported from Strata and then retuned (commit [86dd954b](https://github.com/iamwavecut/ninfer-all/commit/86dd954b)).

- **Counts, not recency.** Every decode or verify call adds one per (token, expert) pair it routes. Every 4 decode passes a "round"
  multiplies all counts by 0.95.
- **Swaps happen in rounds.** Each round swaps up to 64 of the most-routed uncached experts into the slots of the least-routed cached
  ones, best gain first.
- **A swap needs a clear win.** The candidate's count must reach `1.5 × victim + 2` (and at least 2). This hysteresis stops the cache
  from churning between experts whose counts differ by a few routes.
- **Measured against Strata's constants** (96 swaps, decay 0.7, +1.5, no ratio): Qwen3.6-35B-A3B decoded **+14.9%** on an RTX 5090
  with a 6 GiB cache. Other models gained +0.4% to +4.5%.
- **Swaps are paced and copied off the critical path.** Each pass starts up to 16 swaps. The victims leave the tables immediately,
  and the copies run on a side stream, overlapped with the draft step and ahead of the next verify.
- **Misses are admitted only when it pays.** A miss the GPU copies anyway takes a free slot, or the slot of the coldest expert that the
  current call does not route, under the same 1.5× rule. A miss the CPU computes moves no bytes and can enter the cache only through
  a round.
- **Prompts do not flush the decode working set.** Prompt-chunk routes join the counts scaled down to the decode steady-state sum.
  The first decode call after a prompt then swaps in what the prompt called for (`docs/maintainer/qwen3_5-model.md:285-293`).
- **Warm start.** A routing profile (`--expert-profile`, or a built-in one for Qwen3.6-35B-A3B) fills the slots at startup. It also
  sizes each layer's share of slots by how heavily that layer is routed, so the split is not even across layers.
- **Idle memory is lent to the cache.** Between prompts, the prefill expert banks, the prompt-span stack and the expert-call
  workspace act as cache slots. Free KV pages are lent to the cache through VMM (`core/kv_expert_loan`) and recalled when a reservation
  needs them (`qwen3_5-model.md:300-318`). On a 4090 this raised the slot count from about 4.2-4.8K to 5.4-5.5K and cut the bytes
  copied over the run from 169-197 GB to 122-125 GB (`docs/performance.md:929-961`).
- **No next-layer prefetch for decode.** Only "wide" calls (half a layer's experts or more, i.e. prefill or a big batched verify)
  double-buffer the next layer's bank. A narrow decode call starts its cached pairs and the shared expert, then runs the missing
  pairs as they arrive (`qwen3_5-model.md:244-262`). I found no learned or next-layer predictor of experts for decode.

### 1b. Cache misses: copy plus a CPU share, chosen by measured timing

- **Misses are split between GPU and CPU** (`--expert-dma-share auto`, `qwen3-8-flash-next.md:396-470`). Some missing experts
  are copied over PCIe into slots. CPU threads compute the rest from pinned RAM while the GPU runs the cached experts.
- **The split is fitted online.** They fit two straight lines, copy time vs. bytes and CPU time vs. work, from earlier calls, and pick
  the split that finishes soonest. A side left unused for 8 calls is given one expert so that its line stays current.
- **The CPU reproduces the GPU's vector kernel bit for bit.** It uses the same q8_1 activation quantization (scale rounded to fp16),
  the same integer-dot-then-scale order, a butterfly reduction across 32 "lanes" in the warp's order, SiLU built from correctly
  rounded operations on both sides, no FMA contraction, and AVX2 or AVX-VNNI code. As a result, **outputs do not depend on cache
  state or on the split**: 45/45 answers had identical bytes and logprobs with and without the CPU share (`performance.md:957-958`).
- **The gain is modest.** On a 4090 the CPU share gave a geomean 1.063× (`performance.md:949-952`). It pays more on DeepSeek on a
  4090, where waits for missing experts were 43% of the step (`docs/deepseek-v41.md:865-908`).
- **CPU threads busy-spin** while decoding, pinned one per physical core. The GPU-driving thread is left unpinned.
- **Mapped (zero-copy) reads exist only for Flash-Next** (`--expert-misses mapped`). Qwen3.6 copies its misses.

### 1c. Kernels, graphs and numerics

- **CUDA graphs are on by default** (`--no-cuda-graph` turns them off). Decode, the draft chain and each verify width up to 8 have
  their own graph, captured at startup.
- **Expert addresses come from device-side pointer tables.** An expert can live in a bank, a cache slot or a staging buffer, so a
  graph stays valid as the cache changes. Under WDDM, host-to-device table updates use mapped memory and a copy kernel. This
  detail is Windows-only.
- **Fusions that keep each output bit-identical:**
  - Projections that read the same input quantize it to q8_1 once.
  - Small BF16 matvecs share one launch.
  - The router's top-k runs inside the logits kernel, in the CTA that finishes last.
  - Many small grouped products become one grouped launch (DeepSeek: 523 → 203 vector products per step).
  - Each thread keeps 4-8 loads in flight in row-per-block kernels.

  Source: `qwen3-8-flash-next.md:997-1003`, `deepseek-v41.md:885-905`.
- **Weighted expert outputs are summed in fixed point**, so the result does not depend on the order in which experts finish.
- **The kernel route depends only on call width and pairs per expert, never on residency.** Up to 8 tokens use vector kernels. Wider
  calls use an int8 tensor-core matrix kernel, but any expert with ≤8 pairs stays on the vector kernel up to 64 tokens.
- **KV formats** include int8 and rk8v4; on a 3090, decode with int8 KV is about 3% faster than bf16 at 4K
  (`performance.md:918-922`).

## 2. Speculative decoding with MoE

- **MTP.** Qwen3.6-35B-A3B's checkpoint carries a one-layer MTP block. That block is a full MoE layer, so it needs its own experts
  (`qwen3_5-model.md:320-325`, `--mtp-experts-q4`).
  - **Drafting.** It drafts recursively from the target's final hidden state. The default is 3 drafts, and there is an optional
    "proposal head" that projects onto a vocabulary shortlist.
  - **Measured on resident experts.** On a 5090 with the NVFP4 model: code 403 → 829 tok/s with 3 MTP drafts, prose
    403 → 548, a 128-token benchmark 403 → 497 (`cli.md:233-240`). Per-draft acceptance was 0.41-0.46 under sampling
    (`cli.md:283-290`). Two TITANs got 2.70 tokens per round but no speedup (146.6 vs 146.2, `performance.md:923`).
  - **Does the GGUF have MTP weights?** ninfer takes MTP from the HF checkpoint's `mtp.*` tensors. Whether llama.cpp's Qwen3.6
    GGUFs keep them is **unverified**. I believe llama.cpp's converter has dropped Qwen3-Next/3.5 MTP tensors. We should check our
    file with `gguf-dump`. GLM-4.x GGUFs do carry `nextn` tensors in llama.cpp **(unverified for GLM-4.7-Flash)**.
- **DFlash / DFlash2** (`docs/maintainer/dflash.md`).
  - **What it is.** A separate dense drafter, 6 layers at hidden size 2048 for 35B-A3B. It reads residuals tapped from target blocks
    `[1,6,11,…,37]` and proposes a whole block (anchor + K mask tokens) in one forward pass. DFlash picks the argmax at each
    position. DFlash2 adds a dynamic convolution and a top-16 conditional selector.
  - **Weights.** For 35B-A3B they come from Qwen's official DFlash or incoai's DFlash2 checkpoint, trained on blocks of 8.
  - **Results.** DFlash2 beat MTP only on code (919 vs 829 tok/s). It lost on prose (385-465 vs 548). The docs say "MTP stays ahead
    elsewhere".
- **DSpark** is DeepSeek-V4.1's and Inkling 2's own drafter (`deepseek-v41.md:466-545`). It is 3 blocks of the backbone's shape,
    **including MoE** (3 of 128 experts per row). It reads the mean of tapped residual streams and runs anchor + 4 noise tokens in one
    pass. A rank-256 Markov term is added to the target's head logits, and a confidence head truncates the draft (threshold 0.5).
    Reported acceptance is 38/58 and 16/26 (PRO 6000), and 43/68 and 16/31 (4090).
- **DSpine** is a further drafter artifact. **Copy/lookup drafting** (`--ngram-draft-tokens`, 15 by default with `--spec`) copies
    up to 15 tokens from earlier prompt, tool-result or output text, needs no weights, and is exact.

**Batched verify cost with offloaded experts.** I found no explicit union-aware policy. Verifying K+1 columns is a "narrow" call
(≤8 tokens). It routes the union of the columns' experts, so there are more misses per round. Those misses go through the same
copy/CPU split. The evidence that this cost is real is in `deepseek-v41.md:510-530`:

- **4090, DSpark, copying every miss:** decode was **25% slower** than plain decoding.
- **4090, same drafter, with the CPU share:** +3% to +6%.
- **PRO 6000, which caches about 2/3 of the experts:** 1.6×.

On top of that, the MoE drafter took cache memory: 1,137 → 73 slots. Their conclusion: drafting pays when the cache holds most of
the experts, or when the CPU absorbs the misses. Separately, the tier keeps admission copies on a side stream during the draft so
that they land before the verify.

**Exactness.**
- DeepSeek's path is bit-exact against plain decode: attention splits a row's keys the same way at any width, and the logprob
  reductions are width-invariant (`deepseek-v41.md:487-494`).
- **For Qwen3.6, speculative output differs from plain greedy "by the verification width's floating-point effect"**
  (`cli.md:280-282`, `:305-307`). `--invariant-attention` fixes only attention; the other ops keep width-dependent routes
  (`qwen3_5-model.md:529-545`).
- Greedy acceptance compares the draft with the target's argmax for that verify column.

## 3. Is 123-140 comparable to our 69.8?

No, for these reasons:

- **Different hardware.** The 4080 has about 1.6× the memory bandwidth (717 vs 448 GB/s) and 2× the PCIe link (x16 vs x8). It also
  has 16 GB of VRAM, where dense weights and KV leave more room than our 8 GB.
- **Different CPU.** A 16-core Zen 5 with VNNI computes the CPU share, against our 12-core AVX2 5900XT.
- **Different weights.** Their quantization is not Q4_K_M.
- **Different context.** About 450 tokens against our ~5K, and they have a single run.

A rough correction for bus and bandwidth (about ×0.55 for both) puts their exact 123.5 near **~65-70 on our box**, which is
roughly at parity. This estimate is **unverified**, and it ignores that our larger context costs attention time.

Their **75% hit rate with a 3 GiB cache** on short prompts is the number worth matching: we should measure our hit rate at the same
cache size. Fair comparisons would be their exact (B=0) figures and their 4090 host-expert table (211-254 tok/s with MTP 3, PCIe x16,
24 GB; `performance.md:929-961`). The +13.4% from route bias does not count, because it is lossy.

## 4. Ranked list for eomoe

Constraints: 8 GB card, PCIe x8, single user, and a greedy-token gate against llama.cpp. Gains are my estimates for our box,
**unverified**, unless marked otherwise.

| # | Idea | Est. decode gain | Effort | Gate risk |
|---|---|---|---|---|
| 1 | **Frequency-and-decay cache tier instead of LRU**: counts per (token, expert), decay 0.95 every 4 passes, swap only when count ≥ 1.5×victim+2, ≤64 swaps per round copied on a side stream, prompt counts scaled to the decode steady state, per-layer slot shares from a routing profile, warm start from that profile | 5-15% (they measured +14.9% on Qwen3.6 against an already frequency-based policy) | Low-medium | None: placement only |
| 2 | **Bit-identical CPU expert path plus a timing-fitted GPU/CPU split.** Our hybrid CPU experts must produce the GPU kernel's exact bits, or greedy output will depend on what happens to be cached. That makes gate flakes. Then fit the split online from copy time and CPU time per call. | 3-10%, more on PCIe x8 than on their x16 | Medium (matching lane order, fp16 scale rounding and no FMA contraction is fiddly) | Lowers risk if done; **audit our current CPU path first** |
| 3 | **CUDA graphs for decode**, with device-side expert pointer tables so the graph survives cache changes. grep found no graph code in eomoe; STATUS.md:490 lists graphs as an open lever. | 5-15% (launch-bound at about 14 ms per token) | Medium-high | None if the kernels do not change |
| 4 | **Lend idle VRAM to the cache**: prefill buffers and workspace become cache slots between prompts, and free KV pages are lent through VMM. On 8 GB every ~1.8 MB holds another expert. | 3-8% | Medium | None |
| 5 | **Width-invariant verify plus prompt-lookup (copy) drafting.** No drafter weights, no VRAM cost, and large wins on Claude Code-style edit/tool-echo output. It needs verify columns computed with the same kernel route and reduction order as width-1 decode. | 0% on prose, 1.3-1.8× on copy-heavy output (their MTP numbers on reproduce-the-input content: up to 1.85×) | Medium | **High unless invariance is proven**; gate width-K verify against width-1 bits first |
| 6 | **Small fusions**: one q8_1 quantization per shared input, router top-k inside the router kernel's last CTA, grouped launch of small matvecs, 4-8 loads in flight in row-per-block kernels | 2-5% | Low each | None if bits are kept |
| 7 | **Fixed-point expert accumulation** (deterministic order) | ~0% | Low | Helps the gates |
| 8 | **MTP for Qwen3.6** (weights from HF `mtp.*`; the GGUF may lack them). The MTP MoE layer competes for our small cache, and verify routes the union of experts. Their DeepSeek data shows −25% when misses are copied. | −20% to +30% on our card | High | High (same invariance requirement as #5) |

**What would not transfer:**
- **`--expert-route-bias`**, the source of the 140 tok/s headline, and **`--expert-tail-skip`**. Both are lossy and break greedy
  equivalence.
- **DFlash/DFlash2.** It needs a separate trained drafter that eats VRAM we need for the cache, and it beats MTP only on code.
- **DSpark.** It is a DeepSeek/Inkling-specific MoE drafter of 2-7 GiB.
- **Everything else:** NVFP4 W4A4 paths, tensor and pipeline parallelism, batching up to 64 requests, disk-direct expert reads, and
  the WDDM workarounds.
- **Their quantization format.** We gate against GGUF Q4_K_M.
