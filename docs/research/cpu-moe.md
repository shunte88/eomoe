# CPU-side MoE expert compute: survey, bounds, and what eomoe should adopt

Researched 2026-11-28. Every claim has a primary-source URL. **[unverified]** marks anything I could not confirm from a primary source. Where I derived a number myself, the arithmetic is shown.

## 0. Hardware facts (verified, with corrections)

| Item | Fact | Source |
|---|---|---|
| Ryzen 9 5900XT | Zen 3 (Vermeer): AVX2, no AVX-512 in the ISA list; DDR4-3200 dual channel (2933/2667 with 4 DIMMs); **24 PCIe 4.0 lanes** | https://en.wikipedia.org/wiki/Zen_3 |
| Dual-channel DDR4, measured | 5600X: 51.2 GB/s read at DDR4-3600, 39.0 GB/s at DDR4-2666; 5950X: 56.3 GB/s at DDR4-3800. Zen 3 is about the same as Zen 2 | https://forums.anandtech.com/threads/amd-ryzen-5000-builders-thread.2585909/post-40350216 , https://trackerninja.codeberg.page/post/comprehensive-memory-benchmarking-on-am4-platform/ , https://www.kitguru.net/components/cpu/luke-hill/amd-ryzen-9-5900x-zen-3-cpu-review/9/ |
| RTX 5060 | 8 GB GDDR7, 128-bit, PCIe Gen 5 (NVIDIA); **x8 link** (TechSpot) | https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5060-family/ , https://www.techspot.com/review/2992-nvidia-rtx-5060/ |
| Epyc 7001 (Naples) | 8 ch DDR4-2666 (7251: 2400), **PCIe 3.0** x128, 4 dies with 2 channels each (4 NUMA nodes per socket) | https://en.wikipedia.org/wiki/Epyc |
| Epyc 7002 (Rome) | 8 ch DDR4-3200, PCIe 4.0 x128, central I/O die | https://en.wikipedia.org/wiki/Epyc |

**Correction 1: the desktop link is PCIe 4.0 x8, not 5.0 x8.** AM4/Zen 3 only has PCIe 4.0, so the 5060 trains at Gen4 x8. That is about 15.75 GB/s theoretical, roughly 12-13 GB/s in practice **[practical figure unverified; measure with `bandwidthTest`]**. For comparison, the llama.cpp PR discussed below measured 9.6 GiB/s of expert uploads on its author's machine (https://github.com/ggml-org/llama.cpp/pull/30966).

**Correction 2: the "DDR3 Epyc" cannot be right.** No Epyc generation supports DDR3; all of 7001/7002/7003 are DDR4 (https://en.wikipedia.org/wiki/Epyc). The box is DDR4, and the DIMM speed sets the bounds:

| 8-channel DDR4 | Theoretical (8 x 8 B x MT/s) | Realistic (~70%) **[70% STREAM efficiency is an assumption]** |
|---|---|---|
| 2133 | 136.5 GB/s | ~96 GB/s |
| 2400 | 153.6 GB/s | ~108 GB/s |
| 2666 (Naples max) | 170.6 GB/s | ~119 GB/s |
| 3200 (Rome) | 204.8 GB/s | ~143 GB/s |

A Naples box has two further problems:
- **PCIe 3.0**: an x8 card like the 5060 gets about 7.9 GB/s theoretical.
- **4 NUMA nodes**: a single thread only sees 2 channels of local bandwidth.

Zen 1 also executes 256-bit AVX2 as two 128-bit halves **[unverified here]**, so its per-core SIMD throughput is roughly half of Zen 2/3.

## 1. Projects and papers

| Project | Technique | Measured numbers | Hardware |
|---|---|---|---|
| **KTransformers** (SOSP'25) | AMX-specialised CPU expert kernels with a cache-tiled weight layout. AMX for prefill, AVX-512 for decode, chosen by arithmetic intensity. Async CPU/GPU scheduling compatible with CUDA graphs. NUMA-aware expert tensor parallelism. "Expert deferral" overlaps CPU experts with GPU attention of the next layer | 4.62-19.74x prefill vs prior systems. 21.3 TFLOPS AMX, 3.9x PyTorch. NUMA TP +63% decode. Deferral 1.45x decode at <0.5% accuracy change. Up to 20x prefill / 4x decode single-GPU | Xeon 8452Y 2S + A100 or RTX 4080. Most numbers are AMX Xeon only | https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf , https://lmsys.org/blog/2025-10-22-KTransformers |
| KTransformers kt-kernel | Backends: AMX INT4/INT8, AVX-512 BF16/FP8/INT4, **"Llamafile" AVX2 backend on raw GGUF**. `--kt-threadpool-count` = NUMA nodes, `--kt-cpuinfer` = physical cores. AVX2-only backend added in Mar 2026 | No benchmark numbers on the page | — | https://github.com/kvcache-ai/ktransformers/tree/main/kt-kernel , https://github.com/kvcache-ai/ktransformers |
| **llama.cpp `--cpu-moe` / `--n-cpu-moe`** | Puts routed expert tensors in host RAM (same as `-ot exps=CPU`); attention and shared experts stay on GPU. Batches of ≥32 tokens (`GGML_OP_OFFLOAD_MIN_BATCH`) get copied to the GPU for prefill. Guide recommends `-b/-ub 4096` | Anecdotal only | — | https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide , https://github.com/ggml-org/llama.cpp/issues/20757 |
| **llama.cpp MoE cache + CPU misses** (PR #30966, merged 2026-11-07) | GPU LRU expert cache (`--moe-cache-mib`). A fraction of misses (`--moe-cache-cpu-share`) is computed on CPU from host RAM, with a "carry" that holds the average share on target. `moe-cache-tune.py` calibrates cache size and share from measured CPU GiB/s vs upload GiB/s. **This is eomoe's hybrid mode, now upstream in the competitor** | Qwen3.6-35B-A3B Q6_K on 5060 Ti 16 GB: 44.2 → 73.7 t/s predicted at share 0.9 (58.4 at share 0). 35B-A3B Q4_K_S on RTX 3070 8 GB: ~35 → 61.1 predicted at share 0.9 (42.8 at share 0). 2080 Ti: 42.1 → 66.7. Slow-RAM user saw no gain | Consumer GPUs, varied | https://github.com/ggml-org/llama.cpp/pull/30966 |
| llama.cpp Q4_K AVX2 repack (PR #12332, merged 2025-03-20) | 8-row interleave of Q4_K weights (`block_q4_Kx8`, scales gathered into one 96 B array). Activations quantised to `block_q8_Kx4`, then integer GEMM/GEMV | Ryzen 7600X, 7B Q4_K_M: **pp512 45.8 → 73.8 (+61%)**, **tg 14.09 → 13.84 (−1.8%)**. Slow repack at load and small tg loss on NUMA Xeon | Zen 4, 6 threads | https://github.com/ggml-org/llama.cpp/pull/12332 |
| **ik_llama.cpp** | Fused FFN/MoE ops (PR 229). Interleaved `_R4/_R8/_R16` row types for AVX2/Zen4. Run-time repacking `-rtr`, which the README says *not* to use for hybrid GPU MoE because repacked k-quants have no CUDA kernels. Smart Expert Reduction (PR 239). Its own MoE cache and `--moe-cache-cpu-share` (PRs 2644, 2883, 2915). MoE combine on CPU cuts CPU→GPU copies ~9x (PR 2901) | "up to ~5x tg on CPU" for one MoE decode fix (PR 2926), baseline unstated. No AVX2 numbers on the README | — | https://github.com/ikawrakow/ik_llama.cpp , https://github.com/ikawrakow/ik_llama.cpp/pull/229 , https://github.com/ikawrakow/ik_llama.cpp/pull/2472 |
| **Fiddler** (arXiv 2402.07033) | Per-expert placement rule: run on GPU if the expert is resident. Otherwise run on CPU unless `cpu_lat(s) > gpu_lat(s) + transfer`, where s = tokens routed to that expert. CPU latency grows about linearly in s; activation copies are <1% | 1.26x single-batch, 1.30x prefill, 11.57x beam search vs llama.cpp etc. Transferring one expert takes 2-5x longer than computing it on GPU | Xeon 6126 + RTX 6000 (Gen3 x16); Xeon 8480+ + RTX 6000 Ada (Gen4 x16) | https://arxiv.org/html/2402.07033 |
| **MoE-Lightning** (arXiv 2411.11217) | CGOPipe CPU/GPU/IO pipeline with paged weights. Hierarchical-roofline policy search. Targets **batch throughput**, not latency | Up to 10.3x throughput, Mixtral 8x7B | 1x T4 16 GB | https://arxiv.org/abs/2411.11217 |
| **HybriMoE** (arXiv 2504.05897) | Built on kTransformers: dynamic intra-layer CPU/GPU split, impact-driven inter-layer prefetch, score-based (not LRU) caching | 1.33x prefill, 1.70x decode vs an unnamed SOTA hybrid | Not stated in abstract | https://arxiv.org/abs/2504.05897 |
| Adaptive Expert Assignment (arXiv 2610.23006) | For missed experts, high-load ones are transferred to GPU and low-load ones run on CPU. The split is balanced so both paths finish together | +51.9% prefill, +39.5% decode vs strongest baseline | Not stated in abstract | https://arxiv.org/abs/2610.23006 |
| Cloud-grade SLO hybrid (arXiv 2606.10493) | Stream-loading prefill (weights streamed to GPU per layer). AVX-512 FP8 GEMV. Fine-grained CPU parallelism for decode | Prefill 1200 tok/s (1800 on 2x5090). Decode 28 tok/s DeepSeek-V3 INT4 | Dual-socket CPUs + RTX 5090 | https://arxiv.org/abs/2606.10493 |
| PowerInfer (arXiv 2312.12456) | Hot neurons on GPU, cold neurons on CPU, activation predictors | Up to 11.69x vs llama.cpp | RTX 4090 | https://arxiv.org/abs/2312.12456 |
| PowerInfer-2 (arXiv 2406.06282) | Neuron clusters, NPU dense / CPU sparse, I/O pipelining | 47B at 11.68 tok/s on a phone | Smartphone | https://arxiv.org/abs/2406.06282 |

Both PowerInfer papers depend on activation sparsity inside the FFN. The abstracts do not say this needs ReLU-family models **[unverified]**. SwiGLU MoE experts like eomoe's are already sparse at the expert level, so the technique adds little here.

## 2. CPU kernel techniques that matter

1. **Decode is bandwidth-bound, prefill is compute-bound.** PR #12332 shows the split: repacking gave +61% prefill and −1.8% decode on the same CPU (https://github.com/ggml-org/llama.cpp/pull/12332). In decode, the only goal is to stream each byte of the expert once at full DRAM bandwidth. Decode kernel quality should therefore be judged in **achieved GB/s vs measured STREAM**, not FLOPs.
2. **Int8 activations + integer dot products.** llama.cpp quantises activations once per row to Q8_K and dots them against Q4_K nibbles (`q4_K x q8_K`). On AVX2 this uses `vpmaddubsw` (u8×s8 → s16 pairs) followed by `vpmaddwd`. This avoids converting every weight to f32 and doing 8-wide FMAs, which costs about 4x more instructions per weight byte **[instruction-count estimate, mine]**. VNNI (`vpdpbusd`) fuses the two steps but needs AVX-512-VNNI or AVX-VNNI, which Zen 3 and Zen 1/2 Epyc lack. KTransformers' big wins are AMX (Sapphire Rapids+) and do not transfer to this hardware (https://lmsys.org/blog/2025-10-22-KTransformers).
3. **Weight repacking / row interleaving** (`q4_Kx8`, ik `_R4/_R8`): helps the multi-token GEMM in prefill by reusing each activation load across 8 rows. It does nothing or slightly hurts single-token GEMV, and it costs load time (https://github.com/ggml-org/llama.cpp/pull/12332). For eomoe, CPU prefill is not the plan (see §4), so this is low value.
4. **NUMA.**
   - Naples has 4 nodes per socket. Remote reads cross Infinity Fabric, so experts must be partitioned by node, with one thread pool per node working on local experts. KTransformers measured +63% decode from NUMA-aware TP on dual-socket systems (https://lmsys.org/blog/2025-10-22-KTransformers). Its docs say pools = NUMA nodes and threads = physical cores (https://github.com/kvcache-ai/ktransformers/tree/main/kt-kernel).
   - The llama.cpp guide suggests `--numa distribute`, `numactl --interleave=all` and disabling NUMA balancing (https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide).
   - The desktop is a single NUMA node with 2 CCDs, so this is irrelevant there.
5. **Thread pinning and pool shape.** Use one worker per physical core, pinned, with a persistent spin pool (no per-layer thread spawn). SMT siblings add nothing to a bandwidth-bound loop **[general guidance, not measured here]**. eomoe's one-CUDA-thread rule means the CPU pool must be separate from the CUDA thread and signalled with cheap atomics.
6. **Batching tokens per expert.** In prefill, gather all tokens routed to an expert so the weight is read once per expert instead of once per token. Fiddler shows CPU latency grows about linearly with tokens per expert (https://arxiv.org/html/2402.07033), so the CPU is only competitive for experts with few tokens.

## 3. Bandwidth bounds for decode

### 3a. Bytes per token

The configs come from the official HF `config.json` files:
- Qwen3-30B-A3B (same shape as Coder): https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/main/config.json
- Qwen3.6-35B-A3B: https://huggingface.co/Qwen/Qwen3.6-35B-A3B/raw/main/config.json
- gpt-oss-20b: https://huggingface.co/openai/gpt-oss-20b/raw/main/config.json
- GLM-4.7-Flash: https://huggingface.co/zai-org/GLM-4.7-Flash/raw/main/config.json

Bits per weight:
- Q4_K = 4.5 bpw and Q6_K = 6.5625 bpw (ggml block formats).
- MXFP4 = 4.25 bpw (32 × 4 bit + 8-bit shared scale).
- Q4_K_M uses Q6_K for some `ffn_down` tensors, so I give expert bytes as a 4.5-5.1 bpw range **[exact per-tensor mix not checked against the GGUFs; read eomoe's loader]**.

| Model | Expert shape (3·H·I) | Params/expert | Bytes/expert | Routed experts/token | Routed bytes/token | Non-expert/token (attn+head+shared) |
|---|---|---|---|---|---|---|
| Qwen3-Coder-30B-A3B Q4_K_M | 3·2048·768 | 4.72 M | 2.65-3.06 MB | 8 × 48 = 384 | **1.02-1.17 GB** | attn 18.9 M×48 = 0.91 B + head 0.31 B ≈ **0.82 GB** at ~5 bpw / Q6 head |
| Qwen3.6-35B-A3B Q4_K_M | 3·2048·512 (+1 shared) | 3.15 M | 1.77-2.0 MB | 8 × 40 = 320 (+40 shared) | **0.57-0.64 GB** (+0.07 shared) | ≈ 3.0 B − 1.13 B − 0.51 B embed ≈ 1.36 B ≈ **0.85 GB [rough; DeltaNet dims not summed]** |
| gpt-oss-20b MXFP4 | 3·2880·2880 | 24.9 M | 13.2 MB | 4 × 24 = 96 | **1.27 GB** | attn 26.5 M×24 = 0.64 B + head 0.58 B = 1.22 B; bytes depend on non-expert dtype **[unverified: ~0.6-1.3 GB]** |
| GLM-4.7-Flash Q4_K | 3·2048·1536 (+1 shared) | 9.44 M | 5.31 MB | 4 × 46 = 184 (+46 shared) | **0.98 GB** (+0.24 shared) | MLA ≈ 21.8 M×47 = 1.02 B + head 0.32 B + dense L0 0.06 B ≈ **0.8 GB** |

Sanity check for Coder: 1.81 B routed + 0.91 B attention + 0.31 B head + 0.31 B embedding = 3.34 B, which matches the official 3.3 B active (https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct). gpt-oss sums to 2.39 + 0.64 + 0.58 = 3.6 B, matching the official 3.6 B (https://huggingface.co/openai/gpt-oss-20b).

### 3b. Ceilings: tok/s = effective GB/s ÷ GB read per token

Assumptions: desktop at 42 GB/s effective (DDR4-3200 class; up to ~50 at 3600), Epyc at 96-143 GB/s effective (table §0), RTX 5060 at 448 GB/s nominal × ~0.8.

**(a) CPU-only, everything from desktop DRAM** (expert + non-expert bytes):
- Coder: 42 / (1.1 + 0.82) = **22 tok/s**
- Qwen3.6: 42 / (0.67 + 0.85) = **28**
- gpt-oss: 42 / (1.27 + ~0.9) = **~19**
- GLM: 42 / (1.22 + 0.8) = **21**

**(b) 8-channel Epyc, CPU-only** (DDR4-2133 → 3200):
- Coder: 96/1.92 = **50** → 143/1.92 = **74**
- Qwen3.6: 63 → 94
- gpt-oss: 44 → 66
- GLM: 48 → 71

With the GPU holding attention and head, so the CPU reads only routed experts:
- Coder: 96/1.1 = **87** → 143/1.1 = **130**
- gpt-oss: 76 → 113
- Naples needs NUMA-local placement to get anywhere near these numbers.

**(c) Blended on the desktop.** h = fraction of routed expert bytes served from the VRAM cache. The GPU does attention, head and hits; the CPU does misses.
- GPU time ≈ (0.82 + 1.1h) GB / 358 GB/s
- CPU time ≈ 1.1(1−h) GB / 42 GB/s

Coder, worked:

| h | CPU ms | GPU ms | Serial (sum) tok/s | Perfect overlap (max) tok/s |
|---|---|---|---|---|
| 0.3 | 18.3 | 3.2 | 46 | 55 |
| 0.5 | 13.1 | 3.8 | 59 | 76 |
| 0.7 | 7.9 | 4.4 | 81 | 127 → in practice capped by per-layer sync |

eomoe's measured 59.5 tok/s for Coder fits "serial at h ≈ 0.5" or "overlapped at a lower h". **eomoe should log h and CPU-path GB/s to tell which.** Two takeaways:
- With an 8 GB card, desktop decode is dominated by the CPU's share of misses.
- The remaining levers are (i) the CPU path reaching full DRAM bandwidth, (ii) overlapping it with GPU work, and (iii) raising h. Expert totals are 16-19 GB for Coder, Qwen3.6 and GLM and 10.2 GB for gpt-oss, and only ~5 GB fits in VRAM.

## 4. Blended schemes and the CPU-vs-PCIe crossover

**Per-expert crossover.** A missed expert that s tokens route to has two options:
- Transfer it: `B / BW_pcie`. GPU compute time is negligible.
- Compute it on CPU: `B / BW_dram + s · 2P / F_cpu`, where F_cpu is the sustained CPU throughput on dequantised weights.

With B = P·b/8, the crossover token count is

`s* = b · F_cpu · (1/BW_pcie − 1/BW_dram) / 16`, **independent of expert size.**

| Box | BW_pcie | BW_dram | F_cpu (sustained, assumed) | s* (b = 4.5) |
|---|---|---|---|---|
| Desktop, Gen4 x8 | 13 GB/s | 42 GB/s | 0.5 TFLOP/s | **≈ 7.5 tokens** |
| Desktop, if CPU kernel reaches 1 TFLOP/s | 13 | 42 | 1.0 | ≈ 15 |
| Naples, Gen3 x8 5060 | 6.5 | 100 | 0.6 | ≈ 24 |
| Rome, Gen4 x16 card | 26 | 140 | 1.0 | ≈ 9 |

The F_cpu values are guesses **[measure them]**. The formula is the useful part.

Single-token decode on the desktop, per Coder expert:
- CPU: 2.65 MB / 42 GB/s ≈ **63 µs**
- PCIe: 2.65 MB / 13 GB/s ≈ **204 µs**

So in decode the CPU wins about 3x on every miss. That matches the llama.cpp tuner recommending CPU share 0.9 on 8 GB cards (https://github.com/ggml-org/llama.cpp/pull/30966) and Fiddler's rule (https://arxiv.org/html/2402.07033).

In prefill, a 5K-token prompt with top-8 of 128 experts averages 312 tokens per expert per layer, far above s*. The GPU plus staged waves stays correct. Only tail experts with < s* tokens in a wave are CPU candidates (Adaptive Expert Assignment, https://arxiv.org/abs/2610.23006).

**Prefill PCIe floor.** Streaming the whole expert set once per prompt:
- Coder, desktop: 18 GB / 13 GB/s ≈ 1.4 s, so a 5K prompt is capped at ≈ 3600 tok/s (current 1325, not the bottleneck yet).
- Naples Gen3 x8: ≈ 2.8 s, capping a 5K prompt at ≈ 1800 tok/s. That is a real ceiling, so give an old Epyc an x16 GPU.
- The 5060 and 5060 Ti are both x8 (https://www.techspot.com/review/2992-nvidia-rtx-5060/). Which RTX 50 cards are x16 is **[unverified]**.

**Other blended techniques:**
- **Hot experts on GPU by frequency/score instead of pure LRU** (HybriMoE score-based cache; KTransformers hot-experts-on-GPU): raises h.
- **Overlap.** GPU hit experts and CPU miss experts in the same layer can run concurrently. The layer still joins before the next attention. KTransformers' expert deferral removes that join by adding the CPU result one layer later through the residual: 1.45x decode, <0.5% accuracy change (https://lmsys.org/blog/2025-10-22-KTransformers). It changes numerics, so it needs eomoe's oracle gate.
- **CPU attention offload** only makes sense when VRAM cannot hold the KV cache. At eomoe's context sizes it is a loss.
- **Prefetch/prediction in decode** competes for a PCIe link that is about 3x slower than the CPU's DRAM. It pays only for promoting hot experts into the cache, not for serving the current token.

## 5. Ranked recommendations for eomoe

| # | Change | Impact estimate | Effort | Helps |
|---|---|---|---|---|
| 1 | **Measure the CPU path's achieved GB/s (and h) vs STREAM, then make the CPU expert kernel bandwidth-bound.** Replace f32 dequant+FMA with Q8 activation quantisation once per token per layer plus integer dot (`maddubs`/`madd`) on native Q4_K/Q6_K/MXFP4 blocks. Persistent pinned pool, one worker per physical core, split work over (expert, row-block). If the current f32 path runs below ~70% of DRAM bandwidth, this is the largest decode lever | Up to 1.3-2x on the CPU portion, which dominates decode on 8 GB. **[depends on today's GB/s, unmeasured]** | M | Desktop and Epyc |
| 2 | **Decide placement per expert with the crossover rule:** compute on CPU if routed tokens ≤ s*, otherwise upload. Calibrate s* at startup from measured BW_pcie, BW_dram and F_cpu. Add a fractional share + carry like llama.cpp PR #30966 | llama.cpp reports +40-75% decode on 8-16 GB cards vs upload-everything. eomoe already has hybrid, so the gain is in tuning, maybe +5-20% | S | Both; more on Naples (low PCIe) |
| 3 | **Truly overlap CPU misses with GPU hits inside each layer.** Launch GPU hit-experts asynchronously, run CPU misses meanwhile, join once. Keep the join cheap (pinned output buffer + event). The model in §3c gives up to +25% at h≈0.5 if today's path is serial | +10-25% decode | M | Both |
| 4 | **Frequency/score-based VRAM residency** (pin a per-model hot set from a calibration run; LRU only for the remainder), as in HybriMoE and KTransformers | Raises h by a few to 10+ points: +5-15% decode **[estimate]** | S-M | Desktop (8 GB) most |
| 5 | **Epyc box setup.** Prefer Rome (PCIe 4.0, DDR4-3200) over Naples. Use an x16 GPU. NUMA-partition the expert store with one pool per node. 128 GB lets bigger MoEs run hybrid | CPU-only Coder decode ceiling 50-74 tok/s, or 87-130 with GPU attention, vs 22 on the desktop | M (NUMA pools) | Epyc |
| 6 | **Expert deferral** (CPU experts of layer L join at layer L+1) | Up to 1.45x decode claimed. Numerics change, so it must pass the golden gate | M-H | Both |
| 7 | **Prefill: send tail experts (< s* tokens per wave) to CPU** while the GPU streams the rest (Adaptive Expert Assignment) | Small on desktop (most experts are well above s*). Bigger on a Naples Gen3 link | M | Mostly Epyc |
| 8 | **Repacked 8-row interleave for CPU GEMM**, only if #7 lands | Only multi-token CPU work speeds up (+61% pp in llama.cpp); 0 for decode | M | Epyc prefill |

### What would NOT help

- **AMX / AVX-512 / VNNI kernels, i.e. porting KTransformers' AMX path.** Neither Zen 3 nor Zen 1/2 Epyc has these instructions. KTransformers' headline numbers are AMX Xeon. Its AVX2 backend is llamafile GGUF kernels, the same class as llama.cpp's (https://github.com/kvcache-ai/ktransformers/tree/main/kt-kernel).
- **Repacking for decode.** It measured −1.8% decode (https://github.com/ggml-org/llama.cpp/pull/12332). ik_llama also warns against `-rtr` with GPU hybrid.
- **Storing host experts as f32/bf16 for the CPU path.** This multiplies bytes per token by 3.5-7x on a bandwidth-bound path.
- **Uploading misses during decode, or speculative prefetch for the current token.** PCIe Gen4 x8 (~13 GB/s) is about 3x slower than reading the same bytes from DRAM on the CPU.
- **CPU prefill of popular experts.** At hundreds of tokens per expert, the GPU wins by orders of magnitude.
- **CPU attention offload** at eomoe's context lengths.
- **PowerInfer-style neuron sparsity** on SwiGLU MoE experts.
- **SMT threads beyond physical cores** for decode **[general expectation, verify with a sweep]**.
- **A PCIe 5.0 motherboard expectation on the desktop.** AM4 is PCIe 4.0, so the 5060's x8 link runs at half its Gen5 rate.
