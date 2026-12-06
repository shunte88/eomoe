# AirLLM review: layer streaming, and what (if anything) eomoe should take from it

Researched 2026-12-06. Every claim has a primary-source URL. **[unverified]** marks anything I could not confirm from a primary source. **[derived]** marks my own arithmetic, with the working shown. Numbers in PRs and issues are **contributor-reported**, not reproduced.

Source snapshot: `lyogavin/airllm` at commit [`9ea57b2`](https://github.com/lyogavin/airllm/tree/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9) (2026-12, release 4.0.1 via [PR #415](https://github.com/lyogavin/airllm/pull/415)). Line links point at that commit.

eomoe baseline for comparison (STATUS.md, Phase 23 "Decode investigation"): Flash-Next decode is ~46 ms/step, made up of ~14 ms waiting on GPU work and the router readback, ~21 ms of CPU expert misses (RAM-bound at 22-25 of 28-30 GB/s), and ~10 ms host time (~7 ms of it `cuLaunchKernel`). The VRAM expert cache hits ~63%. Prefetching next-layer experts (82-84% recall) gave no gain because the DMA reads the same DDR4.

## 0. Bottom line

- AirLLM is a **capacity tool, not a throughput tool**. By default it re-reads **every weight from disk for every generated token**: the post-forward hook sends each layer back to `meta` ([airllm_base.py#L914-L928](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/airllm_base.py#L914-L928)). Its own README says "every new token streams all layers from disk" ([README L197](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/README.md?plain=1#L197)).
- The README and the author's blog report **VRAM only, never tok/s** ([README L9, L34](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/README.md?plain=1#L9); [HF blog 2023-11-30](https://huggingface.co/blog/lyogavin/airllm)). Contributor measurements put decode at **0.06-0.33 tok/s** for 7B-27B models (§2). That is 60-350x slower than eomoe's ~21 tok/s on a 125B MoE.
- Nearly every AirLLM technique is either **already in eomoe** (pinned host memory, per-expert byte-range reads, a VRAM expert cache, a file-mapped n-gram table) or **targets disk bandwidth**, which is not eomoe's bottleneck for RAM-resident models.
- The most useful idea came in through an AirLLM PR rather than AirLLM itself. [PR #350](https://github.com/lyogavin/airllm/pull/350) cites **FreeToken** ([arXiv 2608.16157](https://arxiv.org/abs/2608.16157)), whose decode design addresses eomoe's exact problem: it splits expert misses between CPU and upload using the measured shared-RAM bandwidth, and captures the whole step in a CUDA graph. See §3.
- For **models bigger than RAM** (streaming from NVMe), one transfer is real. eomoe's next-layer expert predictor, which was useless against DDR4, should pay off when the source is NVMe, because NVMe is a separate bandwidth pool (§3, rank 2).

## 1. What AirLLM does, with source

### 1a. Layer-by-layer streaming through transformers hooks

- The model is built on the `meta` device (`init_empty_weights`), so no weights are allocated ([airllm_base.py#L305-L342](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/airllm_base.py#L305-L342), `_instantiate_on_meta`). transformers still drives the forward pass and `generate()` ([#L932-L939](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/airllm_base.py#L932-L939)).
- A forward pre-hook and post-hook go on each of embed, every decoder layer, the final norm and the lm_head ([#L757-L783](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/airllm_base.py#L757-L783), `_install_streaming_hooks`). `_pre_hook` loads the layer's tensors and places them on the device with `set_module_tensor_to_device` ([#L897-L912](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/airllm_base.py#L897-L912), `move_layer_to_device` [#L608-L636](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/airllm_base.py#L608-L636)). `_post_hook` evicts them back to `meta` ([#L914-L928](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/airllm_base.py#L914-L928)).
- **No weight cache across tokens.** Only the KV cache persists. A third-party comment in [issue #364](https://github.com/lyogavin/airllm/issues/364) reads the MLX path the same way: "every generated token re-streams all n_layers from disk".
- Tied-embedding models keep the embedding resident ([#L765-L773](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/airllm_base.py#L765-L773)). "Resident" modules (vision towers, small norms) load once ([#L681-L695](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/airllm_base.py#L681-L695)).
- `clean_memory()` runs `gc.collect()`, `malloc_trim(0)` and `torch.cuda.empty_cache()` after every layer by default ([utils.py#L78-L86](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/utils.py#L78-L86); [airllm_base.py#L926-L927](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/airllm_base.py#L926-L927)). This turned out to be the single largest cost (§2, PRs #411/#424).

### 1b. Prefetch / overlap

- One worker thread (`ThreadPoolExecutor(max_workers=1)`) loads layer *i+1* from disk while layer *i* runs ([#L194-L201](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/airllm_base.py#L194-L201), [#L908-L912](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/airllm_base.py#L908-L912)). Depth is one layer. The H2D copy itself is synchronous, in `move_layer_to_device` on the main thread. There are no CUDA streams, events or double-buffered device slots.
- Prefetch is **turned off whenever compression is on** ([#L196-L198](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/airllm_base.py#L196-L198); still open as [issue #203](https://github.com/lyogavin/airllm/issues/203)).
- The author's figure for prefetch: "v2.5: added prefetching to overlap the model loading and compute. 10% speed improvement" ([README L56](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/README.md?plain=1#L56)). No measurement or hardware is given.

### 1c. Pinned memory

- When prefetching on CUDA, each layer's tensors go through `.pin_memory()`, but only for layers ≤ `max_pinned_layer_bytes = 2 GiB` ([#L73-L75](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/airllm_base.py#L73-L75), [#L451-L464](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/airllm_base.py#L451-L464)). The code comment notes that `pin_memory()` **returns a pinned copy**. That means one extra full memcpy through host RAM per layer per token, done to speed up the PCIe copy.

### 1d. Per-layer safetensors split

- On first run the HF checkpoint is rewritten as one `.safetensors` file per layer ([utils.py#L569+](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/utils.py#L569), `split_and_save_layers`; `SafetensorModelPersister` [persist/safetensor_model_persister.py](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/persist/safetensor_model_persister.py)). The split **doubles disk use** unless `delete_original=True`. Flash-Next needs "~360GB of checkpoint disk" ([README L34](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/README.md?plain=1#L34)).

### 1e. Per-expert streaming (MoE)

- With `expert_prefix` set and safetensors shards, a hook goes on **each expert module**. The pre-hook reads only that expert's tensors with `safe_open(...).get_tensor(k)` ([airllm_base.py#L787-L884](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/airllm_base.py#L787-L884); `load_layer_subset` [utils.py#L441-L451](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/utils.py#L441-L451)). This only works where the model calls experts as separate modules (Kimi K3: 896 experts, 16 routed, [airllm_kimi_k3.py](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/airllm_kimi_k3.py)).
- There is **no expert cache**: each routed expert is read from disk, used once, and evicted ([#L880-L884](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/airllm_base.py#L880-L884)). Per-expert streaming is also disabled under compression ([#L808-L816](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/airllm_base.py#L808-L816), [PR #344](https://github.com/lyogavin/airllm/pull/344)).
- **Flash-Next in AirLLM streams whole MoE layers.** Its experts are packed 3D tensors, so the per-expert hooks don't apply: "A whole MoE layer is a few GB of bf16; that is what streams today" ([airllm_qwen4_exp.py#L39-L41](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/airllm_qwen4_exp.py#L39-L41)). **[derived]** Decode then reads roughly the full ~125B-parameter decoder per token. At 2 bytes/param that is ~250 GB, or **≥35 s/token** even at 7 GB/s NVMe. AirLLM publishes no Flash-Next speed.

### 1f. Block-wise 4/8-bit "compression"

- At split time, 2-D weights are quantized with bitsandbytes: NF4 with blocksize 64, or 8-bit blockwise with blocksize 2048 ([utils.py#L505-L530](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/utils.py#L505-L530)). 1-D tensors stay full precision ([PR #410](https://github.com/lyogavin/airllm/pull/410)).
- On load, layers are **dequantized back to fp16 on the GPU** (`v.cuda()`, then `dequantize_nf4` / `dequantize_blockwise`), so compute runs in fp16 ([utils.py#L104-L145](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/utils.py#L104-L145)). Only the disk and PCIe bytes shrink.
- The README claims "up to 3x" speedup ([README L148-L170](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/README.md?plain=1#L148)), based on a 2023 chart. [Issue #330](https://github.com/lyogavin/airllm/issues/330) measured the opposite on a GB10 with Qwen2.5-32B: none 13.3 s/token, 8-bit 50.5 s/token (3.8x slower), 4-bit 106.7 s/token (8.0x slower). Its explanation: per-token dequant plus per-tensor `QuantState` rebuilds cost more than the NVMe bytes saved. Unanswered by the maintainer.
- Pre-quantized checkpoints (fp8, MXFP4 via compressed-tensors) are placed verbatim and decompressed on the GPU after the transfer, "4x less data across PCIe" ([#L498-L552](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/airllm_base.py#L498-L552), [#L642-L657](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/airllm_base.py#L642-L657)).

### 1g. File-mapped host tables

- Flash-Next's ~51B-row n-gram (PLE) table is streamed into a raw file once, then opened with `torch.UntypedStorage.from_file(shared=True)` and gathered on the CPU, never sent to the GPU ([utils.py#L322-L355](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/utils.py#L322-L355), [airllm_base.py#L697-L755](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/airllm_base.py#L697-L755)). This is the same idea as eomoe's mmap engram gather (commit 60b8652).

### 1h. MLX path (Apple silicon)

- When `platform == "darwin"`, `MlxModelPersister` is used ([persist/model_persister.py](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/persist/model_persister.py)). Layers are stored as fp16 `.npz` and loaded with `mx.load` ([persist/mlx_model_persister.py](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/persist/mlx_model_persister.py)).
- `AirLLMLlamaMlx.model_generate` builds a fresh `TransformerBlock` per layer per token, then runs `mx.eval` and `del` + `gc.collect()` ([airllm_llama_mlx.py#L304-L390](https://github.com/lyogavin/airllm/blob/9ea57b27f3ef874477fae339d1fa218bfe9a6eb9/air_llm/airllm/airllm_llama_mlx.py#L304-L390)). It supports Llama only. It does no prefetch, and on `main` it ignores `temperature` (per PR #423).
- Not relevant to eomoe (CUDA/Linux only).

## 2. Notable PRs and issues

| # | State | What | Reported numbers |
|---|---|---|---|
| [PR #411](https://github.com/lyogavin/airllm/pull/411) | merged 2026-11-23 | `clean_memory_per_layer=False` skips the per-layer `gc.collect()` | Qwen3.5-0.8B 4-bit on RTX 2070 Max-Q: **123.3 s → 7.8 s** for 32 tokens, identical output, same 0.87 GB peak. Across 7 models, 2-15x on a laptop and up to 38x on a T4 ([hannan72/airllm-benchmarks](https://github.com/hannan72/airllm-benchmarks), **[unverified]**) |
| [PR #424](https://github.com/lyogavin/airllm/pull/424) | open | `clean_memory_every_n_layers` | Qwen2.5-Coder-7B, RTX 4070 Ti, NVMe: 0.18 → 0.33 tok/s (1.79x) |
| [PR #423](https://github.com/lyogavin/airllm/pull/423) | open | MLX: drop per-layer GC, `mx.fast` SDPA/RMSNorm, background **page-cache readahead** of the next shard (`_readahead`, 16 MiB chunks), opt-in resident layers | SmolLM2-360M on M4 Pro: 2.01 → 0.23 s/token (~9x), 0.006 s/token with layers resident. The author expects "much smaller" gains on models bigger than RAM |
| [PR #286](https://github.com/lyogavin/airllm/pull/286) | open | MLX: module reuse, `mx.compile`, native `mx.quantize` 4-bit | TinyLlama 2.85 → 0.37 s/token; Platypus2-7B 8.74 → 2.16 s/token |
| [PR #350](https://github.com/lyogavin/airllm/pull/350) | open | "FreeToken-inspired" **fixed-slot GPU expert cache** (PhiMoE): CPU host bank of all experts, preallocated VRAM slots with `OrderedDict` LRU, 2 scratch slots for prefill, no disk reads during generation | Phi-tiny-MoE on RX 6400 4 GB: 366.74 s → 2.64 s (139x), identical tokens. The baseline is AirLLM's read-from-disk-every-token path, so the 139x shows what a cache gives over no cache. eomoe already has this design |
| [PR #324](https://github.com/lyogavin/airllm/pull/324) / [issue #325](https://github.com/lyogavin/airllm/issues/325) | open | `AIRLLM_FULL_LOAD=1`: skip streaming if the model fits 85% of free VRAM | 1.5B on 4060 Laptop: 0.1 → 32.2 tok/s |
| [PR #347](https://github.com/lyogavin/airllm/pull/347) | open | Pre-quantized bnb streaming on transformers 5, text-only mode | Qwen3.8-27B NF4 on RX 6400: 0.0578 tok/s. Prefetch cut a 2-token run from 42.9 s to 34.6 s |
| [PR #399](https://github.com/lyogavin/airllm/pull/399) | open | Avoid the O(n²) math-SDPA fallback for GQA on GPUs without a fast kernel | correctness / VRAM, no speed numbers |
| [PR #373](https://github.com/lyogavin/airllm/pull/373) | open | ROCm (Strix Halo) | — |
| [PR #388](https://github.com/lyogavin/airllm/pull/388) / [issue #295](https://github.com/lyogavin/airllm/issues/295) | open | Headline claims "lack reproducible verification": no CI, the 405B notebook is unexecuted and uses a pre-quantized 4-bit model | — |
| [Issue #402](https://github.com/lyogavin/airllm/issues/402) | open | From the [air-colibri](https://github.com/DIIIUA/air-colibri) fork: (1) last-token-only lm_head and chunked prefill; (2) **pread into a bounded buffer over the original safetensors** instead of a 2x disk split + mmap; (3) 3-slot VRAM ring with DMA-generation fences; (4) top-k expert byte slicing; (5) KV leak via traceback frames | (2) on Windows: **pread 10.22 GB/s vs mmap 2.05 GB/s (4.98x)**, half the RSS. Windows only; Linux not measured. (1) 4,314-token prompt on 9B at 4.99 GiB peak |
| [Issue #298](https://github.com/lyogavin/airllm/issues/298), [#269](https://github.com/lyogavin/airllm/issues/269) | open / closed | Double-buffer proposal; Disk → RAM → pinned → GPU multi-stage pipeline ([llm-layer-prefetch](https://github.com/SergiuDeveloper/llm-layer-prefetch)) | none |
| [Issue #330](https://github.com/lyogavin/airllm/issues/330) | open | The compression speedup is inverted on NVMe | see §1f |
| [Issue #374](https://github.com/lyogavin/airllm/issues/374), [#364](https://github.com/lyogavin/airllm/issues/364), [#186](https://github.com/lyogavin/airllm/issues/186) | open | "30 mins per query" for gpt-oss-20B on a 3090; 28.6 s/token for 3B on Windows; 40 min per sentence | user reports |
| [Issue #273](https://github.com/lyogavin/airllm/issues/273) | open | "PowerInfer integration, >3x" | an LLM-style spec with no code or data; ignore |

The pattern: AirLLM's measured speedups come from **removing its own overhead** (Python GC, rebuilding modules, no weight cache), not from new streaming techniques.

## 3. What transfers to eomoe, ranked by expected gain

eomoe already has, so nothing to take: per-expert byte-range access (GGUF mmap and offsets, versus AirLLM's `load_layer_subset`); an expert cache in VRAM; experts pinned once at startup (`src/gpu.rs` pins up to the budget and logs "pinned N MiB of experts"), which avoids AirLLM's per-token `pin_memory()` copy; a file-mapped n-gram gather; and no garbage collector.

### Rank 1: FreeToken's decode co-design (via AirLLM PR #350's citation). Expected gain ~10-20% decode **[derived]**

Source: [arXiv 2608.16157 HTML](https://arxiv.org/html/2608.16157), §3.2 and §4.1. This is not AirLLM code.

- **One CUDA graph per decode step, with routing on the GPU.** One kernel per layer deduplicates experts, classifies hits and misses, picks LRU victims, and rewrites IDs to slot IDs or a CPU flag. The graph holds the D2H copy, a **host-function node** that submits the CPU expert work, a sync node, and the H2D copy back. Fixed-shape buffers with device-resident counts let it be captured once per batch size, which avoids "a host sync per MoE layer".
  - In eomoe this attacks both the ~7 ms of `cuLaunchKernel` and part of the ~14 ms router-readback wait. STATUS already lists "CUDA graphs per layer segment" as the remaining lever, and the paper shows a concrete design that keeps the CPU expert path inside the graph.
  - **[derived]** If launches drop from ~7 ms to ~1-2 ms and the per-layer readback round trips shrink, 46 ms becomes roughly 38-41 ms per step, about 12-20% faster. This is an estimate, not a measurement. cuGraph host nodes must not call CUDA APIs, so the CPU expert pool has to signal through memory.
- **Miss split from measured bandwidths:** q* ≈ m·B_P/B_H misses are uploaded (filled into the cache) and the rest run on the CPU. The model gives the CPU only the leftover host bandwidth, B_R = max(B_H − B_P, 0). At least one fill per layer keeps the cache warming.
  - This matches eomoe's own finding that uploads and CPU experts compete for DDR4.
  - **[derived]** For eomoe, B_P is ≤ ~13 GB/s (PCIe 4.0 x8, about 15.75 GB/s theoretical; not measured here) and B_H is ~22-28 GB/s, so q*/m is about 0.45-0.6. The ADMIT sweep's best, 2/5 = 0.4 (22.1 tok/s, within noise), sits just below that. Expect **≤5%** here. The value is in replacing a hand-tuned constant with a per-machine measured one, which also helps the RTX 3050 user's box.
- **Shared LRU across all MoE layers** (one pool, not per-layer quotas). The paper reports decode miss rates of 16% versus 41% for KTransformers and 62% for llama.cpp at 37% of Qwen3.6's expert pool in cache. **Check whether eomoe's cache is global or per-layer** before assuming any gain. At 63% hits eomoe is closer to the KTransformers row.
- Reported results (vendor/author, not independent): RTX 4060 laptop at 39.3 tok/s on a 35B-A3B (NVFP4), 1.8x the strongest baseline; 1.3x on a 3090 or 4090. The per-cell baseline isn't always named.

### Rank 2: models bigger than RAM. Prefetch from NVMe, using the predictor eomoe already has. Expected gain: large, but only for models that don't fit **[derived]**

- AirLLM's prefetch idea (overlap the next load with current compute; PR #423's page-cache readahead) failed in eomoe against DDR4 because the source and the CPU experts share one bandwidth pool. **From NVMe the source is a different device.** The NVMe → page-cache DMA still writes into DRAM (a write stream of the same bytes), but it doesn't take the NVMe read time from the critical path.
- So eomoe's next-layer predictor (82-84% top-5 recall) becomes the right tool for an NVMe tier. Issue `posix_fadvise(WILLNEED)`/`readahead` or `io_uring` reads for the predicted experts of layer *l+1* that are not in the page cache, while layer *l* runs.
- **[derived]** Cost of misses that fall through to NVMe on Flash-Next: 10 routed × 48 layers × ~2 MB is ~0.96 GB of expert reads per token. Each 1% of that served from NVMe at ~5 GB/s (unmeasured; random 2 MB reads on PCIe 4 NVMe may be lower) costs ~1.9 ms. Without overlap, the page-cache hit rate dominates everything. With 82% of NVMe reads hidden behind compute, the NVMe penalty drops roughly 5x.
- Issue #402's pread-versus-mmap result (4.98x) is **Windows-only**. On Linux, `pread`/`O_DIRECT` into a bounded pinned ring avoids page-cache double-buffering and gives explicit control over eviction, which matters when RAM is the cache. This is a **design option to measure, not a proven win** on Linux.
- Avoid AirLLM's 2x per-layer split. GGUF offsets already give per-expert byte ranges.

### Rank 3: audit per-step host housekeeping. Expected gain: small, ≤1-2 ms

- AirLLM's biggest measured wins (PR #411: 16x; PR #424: 1.8x; PR #423: 9x) all removed per-layer housekeeping. eomoe has no GC, but ~3 ms of its ~10 ms host time is not `cuLaunchKernel`. That remainder deserves a profile for per-step allocations, `Vec` growth and lock traffic. This is a cheap check, not a technique.

### Does not transfer

- **Whole-layer streaming.** Catastrophic for MoE (AirLLM's own Flash-Next path, §1e). eomoe is already per-expert.
- **bnb NF4/8-bit "compression" for transfer.** eomoe's experts are already IQ2_XXS/IQ2_S/IQ4_NL at ~2-4.5 bpw. Dequantizing to fp16 per token is what made AirLLM 4-8x *slower* on NVMe (issue #330). The idea of moving packed bytes and decompressing on the GPU is already how eomoe works.
- **Per-token `pin_memory()` copies.** They add a full RAM copy, which costs exactly the resource eomoe lacks. eomoe pins once at startup.
- **Per-layer safetensors split.** 2x disk for nothing over GGUF offsets.
- **MLX path.** Apple-only.
- **Full-load bypass (PR #324).** eomoe is resident by design.
- **PR #350's slot cache as such.** It is eomoe's existing architecture. Its 139x is measured against a no-cache baseline.

## 4. Open questions

- Is eomoe's expert cache one global LRU or per-layer? (This decides whether FreeToken's shared-LRU result applies.)
- Measure B_P (pinned 2 MB H2D) and B_H (CPU expert GB/s) on both target boxes before setting q* adaptively.
- Can the CPU expert pool be driven from a cuGraph host node without a CUDA call inside the callback (spin on a pinned flag)? Prototype on one layer segment first.
- **[unverified]** Random 2 MB read throughput of the target NVMe (fio) before designing any bigger-than-RAM tier.
