//! CUDA engine for qwen3moe, gpt-oss (biases, sinks, sliding window, YaRN; `Hparams::oai`) and
//! GLM-4.7-Flash (absorbed MLA over a shared latent cache, dense / shared-expert FFNs) and Qwen3.6
//! (qwen35moe: Gated DeltaNet layers with per-sequence recurrent state, gated attention). Same numerics as the CPU reference (f32 activations and KV
//! cache, weights dequantized on the fly), with the dense weights resident in VRAM and the
//! experts in host RAM, cached in VRAM slots by `ExpertCache` (ubatches up to 32 tokens; larger
//! ones read the cached experts and stream the rest through staging slots, as llama.cpp).
//!
//! Kernel seam: kernels are loaded by name from an embedded fatbin built from
//! kernels/eomoe.cu (build.rs); an all-Rust module exporting the same names can replace it.

use crate::expert_cache::ExpertCache;
use crate::gguf::{GgmlType, Gguf, TensorInfo};
use crate::quant::dequant_row;
use crate::qwen3moe::{Attn, Engine, Hparams, Weights};
use cudarc::driver::{result, sys::CUdeviceptr, CudaContext, CudaEvent, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PinnedHostSlice, PushKernelArg};
use rayon::prelude::*;
use cudarc::nvrtc::Ptx;
use std::sync::Arc;

static FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/eomoe.fatbin"));

type Ptr = CUdeviceptr;

/// Larger ubatches touch most experts of a layer: caching them would evict the decode set.
const CACHE_MAX_BATCH: usize = 32;
/// Uncached spans up to this many tokens (a short prompt, a concurrent prefill chunk) run half
/// their missed experts on the CPU in hybrid mode (Flash-Next, 2 streams: 50-token TTFT 1.3 ->
/// 1.0 s, 498-token 2.7-4.0 -> 2.1-3.2 s; 80% on the CPU was slower; STATUS 2026-12-16).
const CPU_PREFILL_MAX: usize = 512;
/// The cached ubatch never shrinks below decode + MTP verify (4 tokens).
const MIN_CACHE_BATCH: usize = 4;
/// A dense FFN (one 173 MB expert at 27B) costs the CPU ~6 ms per 4 tokens a layer, streaming it
/// ~20 ms: past 8 tokens prefill streams (Qwen3.8 29-token prompt 3.5 s on the CPU vs 46 tokens
/// streamed 1.3 s). 8 still covers MTP verify.
const DENSE_CACHE_MAX_BATCH: usize = 8;
/// Staging slots for the misses of uncached (large) ubatches; fewer when the experts are big (a
/// dense 27B FFN is 173 MB), so the slots stay within STAGE_BYTES. They form a ring of blocks of
/// WAVE, so a bulk span's next layer uploads during its attention (PCIe idle there): Qwen4
/// prefill 1447 -> 1501 exact, 1511 -> 1672 int8 (int8 at 64 slots 1607, 128 1713, 256 1700). The ring stays within
/// RING_BYTES beyond two blocks: it comes out of the expert cache, and gemma4's long decode gate
/// moved 0.1981 -> 0.2046 with 504 MB of ring.
const STAGE: usize = 128;
/// Misses per wave. A wave's makeup sets the order of the expert sums (gemma4's long gate moved
/// 0.1851 -> 0.2030 with waves of 128), so it stays 16 whatever the ring holds.
const WAVE: usize = 16;
const STAGE_BYTES: usize = 512 << 20;
const RING_BYTES: usize = 256 << 20;
/// Batches of at least this many tokens (per expert, for experts) use the tiled GEMM.
const GEMM_MIN: usize = 16;
/// Tokens per tensor-core GEMM tile (GB_T in kernels/eomoe.cu).
const GEMM_T: usize = 128;
/// Tokens per expert (_ids) GEMM tile (GB_TI).
const GEMM_TI: usize = 64;

/// The int8 GEMMs' dynamic shared memory for nt tokens per tile and kb sub-blocks of 32 per
/// step: kernels/eomoe.cu G8_SMEM (G8_SMEM_L1 when l1).
const fn g8_smem(nt: usize, kb: usize, l1: bool) -> usize {
    if l1 { 8 * ((128 + nt) * (8 * kb + 4) + kb * nt + 5 * 128 + 128) } else { 8 * ((128 + 2 * nt) * (8 * kb + 4) + 5 * 128 + 128 + nt) }
}

/// G8_SMEM with RW raw words per row and step (g8_smem's 5) and, S16, a second scale per row.
const fn g8_smem_rw(nt: usize, kb: usize, rw: usize, s16: bool) -> usize {
    8 * ((128 + 2 * nt) * (8 * kb + 4) + rw * 128 + (1 + s16 as usize) * 128 + nt)
}

/// gemm8_q4_k_l1's and gemm8_q4_k's dynamic shared memory (eomoe.cu G8_SMEM_L1M / G8_SMEM_M (GB_T, 2, 12)).
const G8_SMEM_Q4K_L1: usize = 8 * ((128 + GEMM_T) * 20 + 4 * GEMM_T + 12 * 128 + 4 * 128);
/// gemm8_q4_k_l1_t256's: G8_SMEM_L1M(256, 2, 12), ~86 KB.
const G8_SMEM_Q4K_L1_T256: usize = 8 * ((128 + 256) * 20 + 4 * 256 + 12 * 128 + 4 * 128);
const G8_SMEM_Q4K: usize = 8 * ((128 + 2 * GEMM_T) * 20 + 2 * GEMM_T + 12 * 128 + 4 * 128 + GEMM_T);
/// gemm8_q6_k's: 22 raw words per row and step, a scale per 16.
const G8_SMEM_Q6K: usize = g8_smem_rw(GEMM_T, 1, 22, true);
/// gemm8_q6_k_l1_t256's: wq + xq, the x scales per 32, raw words, two scales per row; ~62 KB.
const G8_SMEM_Q6K_L1_T256: usize = 8 * ((128 + 256) * 12 + 256 + 22 * 128 + 2 * 128);
/// gemm8_q4_k_t64's: G8_SMEM_M(GB_TI, 2, 12).
const G8_SMEM_Q4K_T64: usize = 8 * ((128 + 2 * GEMM_TI) * 20 + 2 * GEMM_TI + 12 * 128 + 4 * 128 + GEMM_TI);
/// gemm8_q4_k_l1_ids's: G8_SMEM_L1M(GB_TI, 2, 12).
const G8_SMEM_Q4K_L1_IDS: usize = 8 * ((128 + GEMM_TI) * 20 + 4 * GEMM_TI + 12 * 128 + 4 * 128);

/// Whether the device's opt-in shared memory per block is under the biggest kernels'
/// (attention_dec512, gemm8_q4_k, gemm8_q2_0): sm_75 has 64 KB, sm_80+ 99 KB or more.
/// EOMOE_SMEM_MAX (bytes) caps it, to test the small path on a big GPU.
/// The GPU's compute capability; refuses GPUs older than sm_75, which have no kernels in the binary.
pub(crate) fn check_device(ctx: &CudaContext) -> Result<(i32, i32), String> {
    use cudarc::driver::sys::CUdevice_attribute as A;
    let cc = (ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).map_err(err)?, ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).map_err(err)?);
    if cc < (7, 5) {
        return Err(format!("this GPU is sm_{}{}; eomoe needs sm_75 (RTX 20xx) or newer", cc.0, cc.1));
    }
    Ok(cc)
}

fn small_smem(ctx: &CudaContext) -> Result<bool, String> {
    let cc = check_device(ctx)?;
    let dev = ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN).map_err(err)? as usize;
    let cap = std::env::var("EOMOE_SMEM_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let small = dev.min(cap) < att_dec_smem(512).max(G8_SMEM_Q4K).max(g8_smem(GEMM_T, 2, false));
    if small {
        eprintln!("eomoe: sm_{}{} with {} KB of shared memory per block: using the smaller-tile kernels", cc.0, cc.1, dev.min(cap) / 1024);
    }
    Ok(small)
}

/// The int8 GEMMs' sub-blocks of 32 per step (GEMM_I8's KB).
fn g8_kb(ty: GgmlType) -> usize {
    if ty == GgmlType::Q2_0 { 2 } else { 1 }
}
/// Tokens per MoE prefill ubatch (attention and the dense GEMMs): 1024 fills the GPU with the small
/// dense matrices (Qwen4 4 -> 8 token tiles per launch). Gemma 4 keeps 512: the ubatch moves its
/// attention's position splits, and its long gate has no headroom.
const UBATCH: usize = 1024;
const UBATCH_GEMMA: usize = 512;
/// Tokens' worth of rows per MoE pass (and its gather / down buffers): 512 whatever the ubatch, so the
/// expert kernels see the same rows per pass.
const MOE_ROWS: usize = 512;
/// Tokens per layer-major prefill pass: the experts move once per SPAN tokens. Costs
/// 2 x SPAN x n_embd x 4 bytes of VRAM (128 MiB at n_embd 2048) for the hidden states.
const SPAN: usize = 8192;
/// A dense FFN (one-expert MoE) streams its non-resident layers once per span. Bonsai's are small
/// (~0.1 s per span), but Qwen3-14B moves ~7 GB per span: at 768 a 4.8K-token prefill copied 46 GB
/// and the GPU sat idle ~1.9 s of 6 s. 1024: 988 -> 1067 tok/s, bit identical; 1280 and 2048
/// (1092, 1098) cost an FFN cache slot ([13, 13] -> [13, 12], decode 10.3 -> 9.8). Each span token
/// costs ~60 KB of scratch (x, h, routing meta). The dense ubatch stays 256: at 768 its 192 MiB more
/// scratch costs a slot too.
/// ponytail: fixed; pick the largest span that keeps the slot count if other dense models want more.
const SPAN_DENSE: usize = 1024;
/// Positions per split-K block of decode attention.
const ATT_SPLIT: usize = 128;
/// Flint's expert down input reaches ~1.5e5 late in the stack, past f16 (the f16-x GEMMs, per
/// expert >= GEMM_MIN, overflow to inf). Such passes scale it by this power of two and the
/// combine weight back (llama.cpp's amax rescale for the same reason; exact in f32).
const DOWN_PRESCALE: f32 = 1.0 / 32.0;
/// Logit rows per output matmul at most (all-logits calls).
const LOGIT_ROWS: usize = 64;
/// Logit rows per output matmul: LOGIT_ROWS, or for a dense model (whose decode is bound by the
/// FFN layers that fit in VRAM) ~16 MiB of them (a 248k vocab: 16 rows). MoE models keep 64: the
/// VRAM it frees reshuffles their expert cache, and hybrid decode numerics with it.
fn logit_rows(hp: &Hparams) -> usize {
    if hp.n_expert == 1 { ((16 << 20) / (hp.n_vocab * F)).clamp(1, LOGIT_ROWS) } else { LOGIT_ROWS }
}
/// KV positions per page (kernels/eomoe.cu KV_PAGE). Sequences take pages from one shared pool.
const KV_PAGE: usize = 256;
/// Most rows one MTP `verify` takes (the token and its drafts).
const SPEC_ROWS: usize = 8;
/// Hybrid: the fraction of a layer's cache misses uploaded and run on the GPU (rounded down, so
/// a layer's lone miss stays on the CPU); the rest run on the CPU meanwhile. Qwen4 decode, 1.5
/// misses a layer: ceil(1/5) 58.7 tok/s, floor(1/5) 62.7, floor(1/3) 66.
const ADMIT_NUM: usize = 1;
const ADMIT_DEN: usize = 3;
/// Sequences the page tables are sized for (`set_n_seq`).
pub const MAX_SEQ: usize = 16;
/// `serve`'s default --parallel: per-sequence state (rings, recurrent) is allocated for this many
/// before the expert cache claims the rest of VRAM.
const SERVE_SEQS: usize = 4;
/// VRAM left free after sizing the expert cache to "as much as fits".
pub(crate) const VRAM_RESERVE: usize = 512 << 20;
/// VRAM always left free, even under an explicit --cache-mib.
const VRAM_FLOOR: usize = 128 << 20;

/// Layers whose experts have the same layout share one bank of slots and one cache.
struct Group {
    cache: ExpertCache,
    bank: Ptr,
    /// gate | up | down bytes of one expert.
    slot_bytes: usize,
}

/// Every expert in page-locked RAM in slot layout (gate | up | down), so a miss is one async
/// DMA at full PCIe speed (pageable copies are ~30% slower and block the host).
/// A host that can't pin them all (32 GB RAM vs ~16 GiB for Qwen3-30B) pins the leading layers
/// that fit (halving the ask until it succeeds); the rest copy from pageable memory.
struct HostExperts {
    buf: PinnedHostSlice<u8>,
    /// [n_layer] offset of expert 0 of the layer; None: not pinned.
    base: Vec<Option<usize>>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    /// Bytes uploaded into cache slots.
    pub bytes: u64,
}

/// One KV format's attention kernels: generic, then decode and tensor-core by head dim 64/128/256/512
/// (tc[4]: 256 with hi + lo Q, for hyper-connection models; kernels/eomoe.cu attention_tc_impl).
struct AttK {
    gen: CudaFunction,
    dec: [CudaFunction; 4],
    tc: [CudaFunction; 5],
}

/// attention_dec_impl's dynamic shared memory for head dim `hd`: q rows, padded K tile, V tile, scores.
const fn att_dec_smem(hd: usize) -> usize {
    8 * hd * 4 + 32 * (hd / 2 + 1) * 4 + 32 * hd * 2 + 8 * 32 * 4
}

impl AttK {
    /// small_smem: attention_dec512 does not fit (its decode falls back to `gen`).
    fn load(f: &impl Fn(&str) -> Result<CudaFunction, String>, sfx: &str, small_smem: bool) -> Result<Self, String> {
        let g = |n: &str| f(&format!("{n}{sfx}"));
        Ok(Self {
            gen: g("attention")?,
            dec: [g("attention_dec64")?, g("attention_dec")?, g("attention_dec256")?, {
                let f = g("attention_dec512")?;
                if !small_smem { f.set_attribute(cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, att_dec_smem(512) as i32).map_err(|e| format!("attention_dec512 shared memory: {e}"))?; }
                f
            }],
            tc: [g("attention_tc64")?, g("attention_tc")?, g("attention_tc256")?, g("attention_tc512")?, g("attention_tc256_hl")?],
        })
    }
}

/// KV cache format (`--kv-type`); kernels/eomoe.cu `kv_row_bytes` has the row layouts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvType {
    F16,
    /// int8 per value, an f16 scale per 32 (llama.cpp q8_0). Serve's default: at the f16 oracle floor on every
    /// gated model, and the VRAM it frees goes to the expert cache (Coder-30B 32K: +20% decode).
    #[default]
    Q8,
    /// 4 bits per value, an f16 scale per 32 (as q4_0).
    Q4,
}

impl KvType {
    /// Bytes of one position's row of `kvd` values.
    pub fn row_bytes(self, kvd: usize) -> usize {
        match self {
            KvType::F16 => kvd * H,
            KvType::Q8 => kvd + kvd / 16,
            KvType::Q4 => kvd / 2 + kvd / 16,
        }
    }
}

impl std::str::FromStr for KvType {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "f16" => Ok(KvType::F16),
            "q8_0" | "q8" => Ok(KvType::Q8),
            "q4_0" | "q4" => Ok(KvType::Q4),
            _ => Err(format!("--kv-type {s}: f16, q8_0 or q4_0")),
        }
    }
}

struct Kernels {
    mm_f32: CudaFunction,
    mm_q4_k: CudaFunction,
    mm_q6_k: CudaFunction,
    mm_q4_k_ids: CudaFunction,
    mm_q6_k_ids: CudaFunction,
    mm_q4_k_t8: CudaFunction,
    mm_q6_k_t8: CudaFunction,
    mm_q4_k_t4: CudaFunction,
    mm_q6_k_t4: CudaFunction,
    mm_q8_0_wide: CudaFunction,
    mm_q4_k_ids_t8: CudaFunction,
    mm_q6_k_ids_t8: CudaFunction,
    gemm_q4_k: CudaFunction,
    gemm_q6_k: CudaFunction,
    gemm_q4_k_ids: CudaFunction,
    gemm_q6_k_ids: CudaFunction,
    mm_q8_0: CudaFunction,
    mm_q8_0_t8: CudaFunction,
    gemm_q8_0: CudaFunction,
    gemm_f32: CudaFunction,
    gemm_f32_s: CudaFunction,
    mm_q8_0_ids: CudaFunction,
    mm_q8_0_ids_t8: CudaFunction,
    mm_q4_0: CudaFunction,
    mm_q4_0_t8: CudaFunction,
    gemm_q4_0: CudaFunction,
    mm_q4_0_ids: CudaFunction,
    mm_q4_0_ids_t8: CudaFunction,
    gemm_q4_0_ids: CudaFunction,
    mm_q2_0_t8: CudaFunction,
    mm8_q2_0: CudaFunction,
    mm8_q2_0_ids: CudaFunction,
    /// Flash-Next experts on int8 x (quant_x8 qb 1), one (token, expert) row per grid row, any count.
    mm8_iq2_xxs_ids: CudaFunction,
    mm8_iq2_s_ids: CudaFunction,
    mm8_iq3_s_ids: CudaFunction,
    mm_q5_k: CudaFunction,
    mm_q5_k_t8: CudaFunction,
    gemm_q5_k: CudaFunction,
    mm8_iq2_s: CudaFunction,
    gemm8_iq2_s: CudaFunction,
    gemm8_q8_0: CudaFunction,
    gemm8_q6_k: CudaFunction,
    gemm8_q6_k_l1_t256: CudaFunction,
    mul_sigmoid_heads: CudaFunction,
    swiglu_clamp: CudaFunction,
    mm8_iq4_nl_ids: CudaFunction,
    mm8_q5_0_ids: CudaFunction,
    mm_q2_0_ids_t8: CudaFunction,
    hadamard_fwd: CudaFunction,
    hadamard_fwd1024: CudaFunction,
    swiglu_hadamard1024: CudaFunction,
    swiglu_hadamard1024_q8: CudaFunction,
    geglu: CudaFunction,
    add_scale: CudaFunction,
    mm_mxfp4: CudaFunction,
    mm_mxfp4_t8: CudaFunction,
    mm_mxfp4_ids_r2: CudaFunction,
    mm_mxfp4_ids_t8: CudaFunction,
    gemm8_mxfp4: CudaFunction,
    gemm8_mxfp4_ids: CudaFunction,
    gemm8_q2_0: CudaFunction,
    gemm8_q2_0_l1: CudaFunction,
    gemm8_q4_k_l1: CudaFunction,
    gemm8_q4_k_l1_g: CudaFunction,
    gemm8_q4_k_l1_t256: CudaFunction,
    gemm8_q4_k_l1_t256_g: CudaFunction,
    gemm8_q4_k: CudaFunction,
    gemm8_q4_k_t64: CudaFunction,
    gemm8_q4_k_l1_ids: CudaFunction,
    gemm8_q2_0_t64: CudaFunction,
    /// The device's per-block shared memory is under the biggest kernels' (sm_75: 64 KB, `small_smem`).
    small_smem: bool,
    gemm8_q2_0_ids: CudaFunction,
    gemm8_iq2_xxs_ids: CudaFunction,
    gemm8_iq2_s_ids: CudaFunction,
    gemm8_iq3_s_ids: CudaFunction,
    gemm8_iq4_nl_ids: CudaFunction,
    gemm8_q5_0_ids: CudaFunction,
    quant_x8: CudaFunction,
    rmsnorm: CudaFunction,
    qk_norm_rope: CudaFunction,
    qsa_store: CudaFunction,
    qsa_pool: CudaFunction,
    qsa_score: CudaFunction,
    qsa_select: CudaFunction,
    /// Per KvType: the GQA attention kernels.
    att: [AttK; 3],
    attn_merge: CudaFunction,
    attention_mla: CudaFunction,
    attention_mla_tc: CudaFunction,
    rmsnorm_strided: CudaFunction,
    rope_norm: CudaFunction,
    mm_heads_q4_k: CudaFunction,
    gemm_heads_q4_k: CudaFunction,
    mm_heads_q6_k: CudaFunction,
    gemm_heads_q6_k: CudaFunction,
    mm_heads_q8_0: CudaFunction,
    gemm_heads_q8_0: CudaFunction,
    store_f16: CudaFunction,
    store_q8: CudaFunction,
    store_q4: CudaFunction,
    add_inplace: CudaFunction,
    gather_rows: CudaFunction,
    copy_cols: CudaFunction,
    swiglu: CudaFunction,
    swiglu_oai: CudaFunction,
    add_bias: CudaFunction,
    bias_ids: CudaFunction,
    moe_combine: CudaFunction,
    scale_inplace: CudaFunction,
    ssm_conv: CudaFunction,
    l2norm_heads: CudaFunction,
    gated_delta: CudaFunction,
    gated_delta_t: CudaFunction,
    ssm_conv_t: CudaFunction,
    ssm_conv_state: CudaFunction,
    gated_rmsnorm: CudaFunction,
    split_qgate: CudaFunction,
    mul_sigmoid: CudaFunction,
    sigmoid_dot_scale: CudaFunction,
    mm_bf16: CudaFunction,
    mm_bf16_w: CudaFunction,
    gemm_bf16: CudaFunction,
    rmsnorm_hc: CudaFunction,
    hc_lo: CudaFunction,
    hc_gate: CudaFunction,
    hc_combine: CudaFunction,
    ple_gate: CudaFunction,
    ple_conv: CudaFunction,
    ple_conv_state: CudaFunction,
}

/// A quantized matrix in VRAM: n_rows rows of k elements.
#[derive(Clone, Copy)]
struct Mat {
    p: Ptr,
    ty: GgmlType,
    row_bytes: usize,
    k: usize,
    n_rows: usize,
    /// Hadamard-folded (Bonsai): `mm` transforms the input first.
    had: Option<HadG>,
}

/// A folded weight's input transform on the device (`hadamard::Had`): block, signs, ssm_out's
/// (head dim, k heads, v heads per k head) or zeros.
#[derive(Clone, Copy)]
struct HadG {
    bs: u32,
    signs: Ptr,
    perm: (i32, i32, i32),
}

#[allow(clippy::large_enum_variant)] // one per layer, built once
enum DAttn {
    Gqa { wq: Mat, wk: Mat, wv: Mat },
    /// k_b and v_b are per-head stacks of lat (k_b) / vd (v_b) rows.
    /// q_a: the q LoRA and its norm (None: q_b reads h); gate: per-head sigmoid output gate.
    Mla { q_a: Option<(Mat, Ptr)>, q_b: Mat, kv_a: Mat, kv_a_norm: Ptr, k_b: Mat, v_b: Mat, gate: Option<Mat> },
    /// qwen35 DeltaNet: one matrix [qkv | z | beta | alpha] per token, dt_bias, ssm_a, conv, ssm_norm.
    /// w: the [qkv | z | beta | alpha] projection as runs of same-type pieces (one run but for
    /// mixed quants, e.g. Qwen3.8-27B's Q6_K attn_qkv).
    Delta { w: Vec<Mat>, dt: Ptr, a: Ptr, conv: Ptr, norm: Ptr },
}

struct DLayer {
    /// Muse Glimmer: the attention output gate (sigmoid, per element).
    attn_gate: Option<Mat>,
    /// Bonsai: the experts' [gate | up] and down input transforms.
    ehad: Option<(HadG, HadG)>,
    attn_norm: Ptr,
    attn: DAttn,
    wo: Mat,
    /// 0: none (gpt-oss).
    q_norm: Ptr,
    k_norm: Ptr,
    ffn_norm: Ptr,
    /// None: a dense layer (GLM layer 0).
    router: Option<Mat>,
    /// Dense FFN or shared expert: [gate | up] (2 x ff rows), down.
    ffn: Option<(Mat, Mat)>,
    /// Biases of q, k, v, o, router (0: none), attention sinks (0: none), sliding window (0: none).
    bias: [Ptr; 5],
    sinks: Ptr,
    window: i32,
    /// qwen35: the shared expert's sigmoid gate (0: none).
    shared_gate: Ptr,
    /// This layer's head width and KV heads (gemma4 mixes 256 / 512 and 8 / 2).
    hd: usize,
    nkv: usize,
    /// Rope base, per-pair frequency table (0: base^(-2i/n_rot)), roped dims.
    rope: (f32, Ptr, i32),
    /// gemma4: ones for V's weightless RMS norm (0: none).
    v_norm: Ptr,
    /// The router input's norm weight (0: the FFN input h).
    router_norm: Ptr,
    gemma: Option<GemmaD>,
    /// qwen4exp: the hyper-connection mixes' [down | inject] and up, attention's then the FFN's
    /// (gammas in attn_norm, ffn_norm).
    hc: Option<[Mat; 4]>,
    /// Split builds: the inject rows (attention's, the FFN's) as their own matrices; hc[0] / hc[2]
    /// then hold the down rows alone.
    hc_inject: Option<[Mat; 2]>,
    /// qwen4exp attention: the QSA indexer's q_proj, k_proj, q_norm, k_norm.
    idx: Option<(Mat, Mat, Ptr, Ptr)>,
}

/// qwen4exp's QSA on the device (kernels/eomoe.cu qsa_*).
// ponytail: the indexer cache stays f16 under --kv-type q8_0/q4_0, where llama.cpp rounds its keys
// to the K type, so block picks can differ from llama.cpp's there; round in qsa_store if that shows.
struct DQsa {
    p: crate::qwen3moe::Qsa,
    /// Per attention layer: n_ctx slots of [raw key | pooled key] (dim f16 each), KV slot addressed.
    cache: Ptr,
    /// max_batch rows of indexer q (heads x dim) and k (dim).
    q: Ptr,
    k: Ptr,
    /// QSA_ROWS rows of block scores; max_batch rows of the block mask (n_ctx / kpool each).
    score: Ptr,
    sel: Ptr,
}

/// Query rows per QSA score / select pass (bounds the score buffer at long contexts).
const QSA_ROWS: usize = 64;

/// qwen4exp's engram on the device (`Weights::ple` keeps the table and the hash on the host).
struct DPle {
    layer: usize,
    key: Mat,
    value: Mat,
    norm_key: Ptr,
    norm_query: Ptr,
    norm_conv: Ptr,
    conv: Ptr,
    /// Conv taps, dilation (= n-gram size), gathered row width.
    kern: usize,
    dil: usize,
    dh: usize,
}

/// qwen35 MTP head: x = eh_proj([rms(emb) * enorm | rms(h) * hnorm]), the layer, then
/// rms(.) * head_norm into the output head.
struct DMtp {
    eh: Mat,
    enorm: Ptr,
    hnorm: Ptr,
    head_norm: Ptr,
}

/// gemma4's extra norms (see `forward_span`) and layer_output_scale.
#[derive(Clone, Copy)]
struct GemmaD {
    post_attn: Ptr,
    mlp_norm: Ptr,
    post_mlp: Ptr,
    post_moe: Ptr,
    post_ffw: Ptr,
    out_scale: f32,
    /// Epsilon of the post norms (Muse Glimmer: 1e-8).
    post_eps: f32,
}

#[derive(Clone, Copy)]
struct Scratch {
    x: Ptr,
    h: Ptr,
    q: Ptr,
    attn: Ptr,
    /// This chunk's K | V (f32) before roping and storing into the f16 cache.
    kvs: Ptr,
    o: Ptr,
    rl: Ptr,
    /// Gathered rows: inputs, [gate | up] outputs, swiglu activations, down outputs.
    xg: Ptr,
    gu: Ptr,
    act: Ptr,
    db: Ptr,
    logits: Ptr,
    /// qwen35: the DeltaNet projections ([qkv | z | beta | alpha] rows) / gated attention's q|gate.
    dn: Ptr,
    /// Per layer routing, see `forward_span` and `meta_bytes`.
    meta: Ptr,
    /// gemma4, qwen4exp (else 0): span-wide MoE output; gemma4: dense MLP output.
    mo: Ptr,
    ml: Ptr,
    /// qwen4exp (else 0): the mixes' normed streams, [down | inject] rows, silu(down), up rows
    /// (b rows each), attention's inject (b x 4), the FFN's (span x 4); the engram's gathered
    /// table rows, key, gated value and value.
    hc_xn: Ptr,
    hc_li: Ptr,
    hc_lo: Ptr,
    hc_g: Ptr,
    inj_a: Ptr,
    inj_f: Ptr,
    ple_emb: Ptr,
    ple_k: Ptr,
    ple_gt: Ptr,
    ple_v: Ptr,
}

pub struct GpuModel {
    w: Weights,
    /// Bonsai: `mm`'s transformed input (had_len floats).
    had_x: Ptr,
    had_len: usize,
    /// The int8 GEMMs' quantized input (quant_x8), for x8_len input floats.
    x8: Ptr,
    x8_len: usize,
    /// Plain-attention dense models (Qwen3, Glimmer) take every Q4_K projection with k = n_embd at one
    /// level too (q, k, v, and the output where n_head * head_dim = n_embd, as on Qwen3-14B): Qwen3-14B
    /// prefill +7%, gates 0.1094 -> 0.1075, 0.0806 -> 0.0795. Not Gemma 4 31B (0.26 -> 0.34, over
    /// its floor) nor the DeltaNet hybrids (Qwen3.8 0.075 -> 0.087).
    n_embd_l1: bool,
    stream: Arc<CudaStream>,
    k: Kernels,
    /// The model's layers, then the MTP layer if any (run only by `mtp_forward`).
    layers: Vec<DLayer>,
    mtp: Option<DMtp>,
    /// MTP models: the normed final rows of the last forward's logit rows (the MTP's h input).
    pub h_rows: Vec<f32>,
    /// MTP verify: running one (DeltaNet state not advanced, projections into `stash`), its
    /// first position, every row's normed h.
    verifying: bool,
    stash: Ptr,
    /// The engram's normed rows under verify, for `accept` to roll its conv history forward.
    ple_stash: Ptr,
    spec_p: usize,
    spec_h: Vec<f32>,
    out_norm: Ptr,
    /// qwen4exp: the head mix's down and up (gamma in out_norm).
    out_hc: Option<[Mat; 2]>,
    ple: Option<DPle>,
    output: Mat,
    /// YaRN cos/sin scale.
    rope_mscale: f32,
    /// Bytes from an expert slot's start to its gate | up bias, then down bias (gpt-oss).
    bias_off: usize,
    /// Per layer: K then V, each n_ctx x (n_head_kv * head_dim) f16, in KV_PAGE pages that the
    /// sequences' page tables map their positions to.
    kv: Ptr,
    /// Widest K (or V) row of the layers in `kv`, values.
    kv_row: usize,
    /// Format of `kv` and the rings (MLA's latent cache stays f16).
    kvt: KvType,
    /// Per layer: its index among the layers of its kind (attention: KV pool, ring, DeltaNet: state).
    slot: Vec<usize>,
    /// gemma4: the sliding-window layers' KV rings.
    ring: Option<Ring>,
    qsa: Option<DQsa>,
    /// Layers with a KV cache.
    n_kv_layers: usize,
    /// qwen35: per sequence, every DeltaNet layer's conv then ssm state (`rs_layer` floats each).
    rs: Vec<Ptr>,
    rs_layer: usize,
    /// qwen4exp: bytes of the engram's conv history after the DeltaNet states in `rs`.
    rs_ple: usize,
    /// Page tables, MAX_SEQ rows of n_ctx / KV_PAGE i32 (device copy of `seqs[i].pages`).
    pt: Ptr,
    seqs: Vec<SeqKv>,
    free_pages: Vec<i32>,
    /// The sequence `forward` and `truncate` act on.
    cur: usize,
    groups: Vec<Group>,
    group_of: Vec<usize>,
    /// `ring` blocks of `half` slots of the largest expert, for uncached ubatches: misses upload
    /// on `copy` into the ring ahead of the waves computing on `stream`.
    stage: Ptr,
    half: usize,
    stage_ring: usize,
    copy: Arc<CudaStream>,
    /// Per ring block: uploads done (copy stream) / last reader done (main stream).
    ready: Vec<CudaEvent>,
    free: Vec<CudaEvent>,
    /// Decode prefetch of the next layer's predicted experts done (copy stream).
    pf_ready: CudaEvent,
    stage_bytes: usize,
    stats: CacheStats,
    host: Option<HostExperts>,
    /// Page-locked staging for the per-layer routing upload.
    meta_host: PinnedHostSlice<u8>,
    /// Hybrid decode: experts that miss the cache run on the CPU (`cpu_moe`) while the GPU runs
    /// the resident ones and a share of the misses (ADMIT_NUM/ADMIT_DEN), uploaded to become
    /// resident. Off: misses are uploaded and run on the GPU, batch-invariant. Default: on when
    /// the CPU has AVX2 + FMA (`cpu_moe::has_simd`).
    hybrid: bool,
    /// Opt-in (EOMOE_INT8_EXPERTS=1): Q4_K expert GEMMs take x as int8 at one level. Faster
    /// prefill, not the same sums; its own gate floors.
    int8_experts: bool,
    /// Largest MoE ubatch that goes through the expert cache (CACHE_MAX_BATCH, fewer when a
    /// group's slots can't hold that many tokens' experts); larger ones stream.
    cache_max: usize,
    /// Page-locked router logits, two ubatch halves: one is routed on the CPU while the GPU
    /// runs the next ubatch and copies its logits into the other (`rl_ready`).
    rl_host: std::cell::RefCell<PinnedHostSlice<f32>>,
    /// Hybrid decode's h, read back with the router logits.
    h_host: std::cell::RefCell<PinnedHostSlice<f32>>,
    rl_ready: [CudaEvent; 2],
    /// The last `meta_host` upload is done: the host may rewrite it (dense FFNs have no router
    /// readback to order the next layer's write after it).
    meta_ready: CudaEvent,
    /// Page-locked staging for the CPU experts' output rows.
    cpu_out: std::cell::RefCell<PinnedHostSlice<f32>>,
    s: Scratch,
    n_ctx: usize,
    max_batch: usize,
    /// Tokens per layer-major pass (`forward_span`).
    span: usize,
    /// Floats in s.gu (attention split partials live there).
    gu_len: usize,
    /// Owns every device allocation the raw pointers above point into.
    _bufs: Vec<CudaSlice<u8>>,
    /// Bytes allocated on the device.
    pub vram_bytes: usize,
}

/// Sliding-window layers keep a per-sequence ring of `pages` KV pages (window + a ubatch): the
/// page table maps position page j to j % pages, and the kernels' window mask never reads an
/// overwritten position.
struct Ring {
    /// Per sequence: every ring layer's K then V, `pages * KV_PAGE` rows of `kvd` f16 each.
    bufs: Vec<Ptr>,
    /// Per layer: is it a ring layer (its `slot` indexes the rings).
    layer: Vec<bool>,
    n_layers: usize,
    /// KV pages per ring.
    pages: usize,
    /// Widest ring layer K (or V) row, bytes.
    row: usize,
    /// The widest sliding window.
    window: usize,
    /// One page-table row, shared by every sequence.
    pt: Ptr,
}

impl Ring {
    fn layer_bytes(&self) -> usize {
        self.pages * KV_PAGE * self.row
    }
    fn seq_bytes(&self) -> usize {
        self.n_layers * 2 * self.layer_bytes()
    }
    /// After positions up to `old` were written, are the window keys before `n` still there?
    fn keeps(&self, n: usize, old: usize) -> bool {
        n == 0 || n >= old || (old - 1) / KV_PAGE < (n + 1).saturating_sub(self.window) / KV_PAGE + self.pages
    }
}

/// One sequence's share of the KV pool.
#[derive(Default)]
struct SeqKv {
    n_past: usize,
    /// MTP: rows in the MTP layer's KV (row k pairs target row k's h with token k + 1).
    mtp_past: usize,
    pages: Vec<i32>,
    /// qwen4exp: every token so far (the engram hashes each token's predecessors).
    toks: Vec<u32>,
    /// Recurrent models: (position, state) saved by `checkpoint`, oldest first, at most CKPTS.
    // ponytail: pageable host copy (~tens of MB, sync); pinned + async if the copy shows up.
    /// (position, state, MTP pending h) per checkpoint.
    ckpt: Vec<(usize, Vec<u8>, Option<Vec<f32>>)>,
    /// MTP: the normed final row of the last position, not yet paired with its next token.
    pend_h: Option<Vec<f32>>,
}

const F: usize = std::mem::size_of::<f32>();
/// Recurrent checkpoints kept per sequence (llama.cpp keeps 32; ours are ~60 MB of host RAM each).
const CKPTS: usize = 4;
/// Decode prefetches the next layer's top-5 predicted experts: the low-ranked predictions
/// miss often enough that their bytes cost more PCIe time than they save (sweep on the 19K
/// gate: top-2 24.3, 4 25.3, 5 25.4, 6 25.3, 8 24.0 tok/s).
const PREFETCH_TOP: usize = 5;
const H: usize = 2; // f16
/// qwen4exp: hyper-connection streams per token.
const HC: usize = 4;

/// qwen35: floats per token of the DeltaNet projection [qkv | z | beta | alpha] (KDA: alpha per channel).
fn dn_width(q: &crate::qwen3moe::Qwen35) -> usize {
    2 * q.nk * q.dk + 2 * q.nv * q.dk + q.nv + if q.kda != 0.0 { q.nv * q.dk } else { q.nv }
}

/// KV arrays per layer: K and V, or MLA's one shared latent row per position.
fn kv_arrays(hp: &Hparams) -> usize {
    if hp.glm.is_some() { 1 } else { 2 }
}

fn err(e: impl std::fmt::Debug) -> String {
    format!("CUDA: {e:?}")
}

impl GpuModel {
    /// `with_cache` with the oracle's 4800 MiB expert cache.
    pub fn new(g: Gguf, n_ctx: usize) -> Result<Self, String> {
        Self::with_cache(g, n_ctx, 4800)
    }

    /// Load the dense weights to GPU 0, allocate a KV cache for `n_ctx` positions and up to
    /// `cache_mib` of expert slots (capped by free VRAM, so `usize::MAX >> 20` = all that fits),
    /// split so each group caches the same fraction of its experts.
    pub fn with_cache(g: Gguf, n_ctx: usize, cache_mib: usize) -> Result<Self, String> {
        Self::with_seqs(g, n_ctx, cache_mib, SERVE_SEQS)
    }

    /// `with_cache` with per-sequence state (DeltaNet recurrent state, SWA KV rings) for `n_seq`
    /// sequences taken before the expert cache claims the rest of VRAM (`serve --parallel`).
    pub fn with_seqs(g: Gguf, n_ctx: usize, cache_mib: usize, n_seq: usize) -> Result<Self, String> {
        Self::with_kv(g, n_ctx, cache_mib, n_seq, KvType::F16)
    }

    /// `with_seqs` with the KV cache in format `kvt` (GLM's MLA cache stays f16).
    pub fn with_kv(g: Gguf, n_ctx: usize, cache_mib: usize, n_seq: usize, kvt: KvType) -> Result<Self, String> {
        let w = Weights::load(g)?;
        let ctx = CudaContext::new(0).map_err(err)?;
        let small_smem = small_smem(&ctx)?;
        let stream = ctx.default_stream();
        let m = ctx.load_module(Ptx::from_binary(FATBIN.to_vec())).map_err(err)?;
        let f = |n: &str| m.load_function(n).map_err(err);
        let k = Kernels {
            mm_f32: f("mm_f32")?,
            mm_q4_k: f("mm_q4_k")?,
            mm_q6_k: f("mm_q6_k")?,
            mm_q4_k_ids: f("mm_q4_k_ids")?,
            mm_q6_k_ids: f("mm_q6_k_ids")?,
            mm_q4_k_t8: f("mm_q4_k_t8")?,
            mm_q6_k_t8: f("mm_q6_k_t8")?,
            mm_q4_k_t4: f("mm_q4_k_t4")?,
            mm_q6_k_t4: f("mm_q6_k_t4")?,
            mm_q8_0_wide: f("mm_q8_0_wide")?,
            mm_q4_k_ids_t8: f("mm_q4_k_ids_t8")?,
            mm_q6_k_ids_t8: f("mm_q6_k_ids_t8")?,
            gemm_q4_k: f("gemm_q4_k")?,
            gemm_q6_k: f("gemm_q6_k")?,
            gemm_q4_k_ids: f("gemm_q4_k_ids")?,
            gemm_q6_k_ids: f("gemm_q6_k_ids")?,
            mm_q8_0: f("mm_q8_0")?,
            mm_q8_0_t8: f("mm_q8_0_t8")?,
            gemm_q8_0: f("gemm_q8_0")?,
            gemm_f32: f("gemm_f32")?,
            gemm_f32_s: f("gemm_f32_s")?,
            mm_q8_0_ids: f("mm_q8_0_ids")?,
            mm_q8_0_ids_t8: f("mm_q8_0_ids_t8")?,
            mm_q4_0: f("mm_q4_0")?,
            mm_q4_0_t8: f("mm_q4_0_t8")?,
            gemm_q4_0: f("gemm_q4_0")?,
            mm_q4_0_ids: f("mm_q4_0_ids")?,
            mm_q4_0_ids_t8: f("mm_q4_0_ids_t8")?,
            gemm_q4_0_ids: f("gemm_q4_0_ids")?,
            mm_q2_0_t8: f("mm_q2_0_t8")?,
            mm8_q2_0: f("mm8_q2_0")?,
            mm8_q2_0_ids: f("mm8_q2_0_ids")?,
            mm8_iq2_xxs_ids: f("mm8_iq2_xxs_ids")?,
            mm8_iq2_s_ids: f("mm8_iq2_s_ids")?,
            mm8_iq3_s_ids: f("mm8_iq3_s_ids")?,
            mm_q5_k: f("mm_q5_k")?,
            mm_q5_k_t8: f("mm_q5_k_t8")?,
            gemm_q5_k: f("gemm_q5_k")?,
            mm8_iq2_s: f("mm8_iq2_s")?,
            gemm8_iq2_s: f("gemm8_iq2_s")?,
            gemm8_q8_0: f("gemm8_q8_0")?,
            gemm8_q6_k: f("gemm8_q6_k")?,
            gemm8_q6_k_l1_t256: f("gemm8_q6_k_l1_t256")?,
            mul_sigmoid_heads: f("mul_sigmoid_heads")?,
            swiglu_clamp: f("swiglu_clamp")?,
            mm8_iq4_nl_ids: f("mm8_iq4_nl_ids")?,
            mm8_q5_0_ids: f("mm8_q5_0_ids")?,
            mm_q2_0_ids_t8: f("mm_q2_0_ids_t8")?,
            hadamard_fwd: f("hadamard_fwd")?,
            hadamard_fwd1024: f("hadamard_fwd1024")?,
            swiglu_hadamard1024: f("swiglu_hadamard1024")?,
            swiglu_hadamard1024_q8: f("swiglu_hadamard1024_q8")?,
            geglu: f("geglu")?,
            add_scale: f("add_scale")?,
            mm_mxfp4: f("mm_mxfp4")?,
            mm_mxfp4_t8: f("mm_mxfp4_t8")?,
            mm_mxfp4_ids_r2: f("mm_mxfp4_ids_r2")?,
            mm_mxfp4_ids_t8: f("mm_mxfp4_ids_t8")?,
            gemm8_mxfp4: f("gemm8_mxfp4")?,
            gemm8_mxfp4_ids: f("gemm8_mxfp4_ids")?,
            gemm8_q2_0: f("gemm8_q2_0")?,
            gemm8_q2_0_l1: f("gemm8_q2_0_l1")?,
            gemm8_q4_k_l1: f("gemm8_q4_k_l1")?,
            gemm8_q4_k_l1_g: f("gemm8_q4_k_l1_g")?,
            gemm8_q4_k_l1_t256: f("gemm8_q4_k_l1_t256")?,
            gemm8_q4_k_l1_t256_g: f("gemm8_q4_k_l1_t256_g")?,
            gemm8_q4_k: f("gemm8_q4_k")?,
            gemm8_q2_0_ids: f("gemm8_q2_0_ids")?,
            gemm8_iq2_xxs_ids: f("gemm8_iq2_xxs_ids")?,
            gemm8_iq2_s_ids: f("gemm8_iq2_s_ids")?,
            gemm8_iq3_s_ids: f("gemm8_iq3_s_ids")?,
            gemm8_iq4_nl_ids: f("gemm8_iq4_nl_ids")?,
            gemm8_q5_0_ids: f("gemm8_q5_0_ids")?,
            quant_x8: f("quant_x8")?,
            rmsnorm: f("rmsnorm")?,
            qk_norm_rope: f("qk_norm_rope")?,
            qsa_store: f("qsa_store")?,
            qsa_pool: f("qsa_pool")?,
            qsa_score: f("qsa_score")?,
            qsa_select: f("qsa_select")?,
            att: [AttK::load(&f, "", small_smem)?, AttK::load(&f, "_q8", small_smem)?, AttK::load(&f, "_q4", small_smem)?],
            gemm8_q4_k_t64: f("gemm8_q4_k_t64")?,
            gemm8_q4_k_l1_ids: f("gemm8_q4_k_l1_ids")?,
            gemm8_q2_0_t64: f("gemm8_q2_0_t64")?,
            small_smem,
            attn_merge: f("attn_merge")?,
            attention_mla: f("attention_mla")?,
            attention_mla_tc: f("attention_mla_tc")?,
            rmsnorm_strided: f("rmsnorm_strided")?,
            rope_norm: f("rope_norm")?,
            mm_heads_q4_k: f("mm_heads_q4_k")?,
            gemm_heads_q4_k: f("gemm_heads_q4_k")?,
            mm_heads_q6_k: f("mm_heads_q6_k")?,
            gemm_heads_q6_k: f("gemm_heads_q6_k")?,
            mm_heads_q8_0: f("mm_heads_q8_0")?,
            gemm_heads_q8_0: f("gemm_heads_q8_0")?,
            store_f16: f("store_f16")?,
            store_q8: f("store_q8")?,
            store_q4: f("store_q4")?,
            add_inplace: f("add_inplace")?,
            gather_rows: f("gather_rows")?,
            copy_cols: f("copy_cols")?,
            swiglu: f("swiglu")?,
            swiglu_oai: f("swiglu_oai")?,
            add_bias: f("add_bias")?,
            bias_ids: f("bias_ids")?,
            moe_combine: f("moe_combine")?,
            scale_inplace: f("scale_inplace")?,
            ssm_conv: f("ssm_conv")?,
            l2norm_heads: f("l2norm_heads")?,
            gated_delta: f("gated_delta")?,
            gated_delta_t: f("gated_delta_t")?,
            ssm_conv_t: f("ssm_conv_t")?,
            ssm_conv_state: f("ssm_conv_state")?,
            gated_rmsnorm: f("gated_rmsnorm")?,
            split_qgate: f("split_qgate")?,
            mul_sigmoid: f("mul_sigmoid")?,
            sigmoid_dot_scale: f("sigmoid_dot_scale")?,
            mm_bf16: f("mm_bf16")?,
            mm_bf16_w: f("mm_bf16_w")?,
            gemm_bf16: f("gemm_bf16")?,
            rmsnorm_hc: f("rmsnorm_hc")?,
            hc_lo: f("hc_lo")?,
            hc_gate: f("hc_gate")?,
            hc_combine: f("hc_combine")?,
            ple_gate: f("ple_gate")?,
            ple_conv: f("ple_conv")?,
            ple_conv_state: f("ple_conv_state")?,
        };
        // Past the 48 KB static default: the int8 GEMMs' double-buffered tiles.
        for (f, nt, ty, l1) in [(&k.gemm8_q2_0_t64, GEMM_TI, GgmlType::Q2_0, false), (&k.gemm8_q2_0_l1, GEMM_T, GgmlType::Q2_0, true), (&k.gemm8_q2_0_ids, GEMM_TI, GgmlType::Q2_0, false), (&k.gemm8_mxfp4, GEMM_T, GgmlType::MXFP4, false), (&k.gemm8_mxfp4_ids, GEMM_TI, GgmlType::MXFP4, false)] {
            f.set_attribute(cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, g8_smem(nt, g8_kb(ty), l1) as i32).map_err(|e| format!("gemm8 shared memory: {e}"))?;
        }
        let mut sized = vec![(&k.gemm8_q4_k_l1, G8_SMEM_Q4K_L1), (&k.gemm8_q4_k_l1_g, G8_SMEM_Q4K_L1), (&k.gemm8_q4_k_t64, G8_SMEM_Q4K_T64), (&k.gemm8_q4_k_l1_ids, G8_SMEM_Q4K_L1_IDS), (&k.gemm8_iq2_s, g8_smem_rw(GEMM_T, 1, 9, true)), (&k.gemm8_q8_0, g8_smem_rw(GEMM_T, 1, 9, false)), (&k.gemm8_q6_k, G8_SMEM_Q6K)];
        if !small_smem {
            sized.extend([(&k.gemm8_q2_0, g8_smem(GEMM_T, 2, false)), (&k.gemm8_q4_k, G8_SMEM_Q4K), (&k.gemm8_q4_k_l1_t256, G8_SMEM_Q4K_L1_T256), (&k.gemm8_q4_k_l1_t256_g, G8_SMEM_Q4K_L1_T256), (&k.gemm8_q6_k_l1_t256, G8_SMEM_Q6K_L1_T256)]);
        }
        for (f, b) in sized {
            f.set_attribute(cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, b as i32).map_err(|e| format!("gemm8 shared memory: {e}"))?;
        }

        let bufs = std::cell::RefCell::new(vec![]);
        let vram = std::cell::Cell::new(0usize);
        let alloc = |bytes: usize| -> Result<Ptr, String> {
            // 16-byte tail: the int8 GEMM loaders read up to 2 bytes past a 2-aligned block.
            let b = stream.alloc_zeros::<u8>(bytes + 16).map_err(err)?;
            let p = b.device_ptr(&stream).0;
            bufs.borrow_mut().push(b);
            vram.set(vram.get() + bytes);
            Ok(p)
        };
        // Hadamard signs on the device, one copy per width.
        let signs = std::cell::RefCell::new(std::collections::HashMap::<usize, Ptr>::new());
        let had_k = std::cell::Cell::new(0usize);
        let gemm8 = std::cell::Cell::new(false); // any int8-GEMM (quant_x8) experts
        let had_of = |name: &str| -> Result<Option<HadG>, String> {
            let Some(h) = w.had.as_ref().and_then(|h| h.folded.get(name)) else { return Ok(None) };
            if h.bs > 1024 {
                return Err(format!("{name}: Hadamard block {} over the kernel's 1024", h.bs));
            }
            let n = h.signs.len();
            let p = match signs.borrow().get(&n) {
                Some(&p) => p,
                None => {
                    let p = alloc(n * F)?;
                    unsafe { result::memcpy_htod_sync(p, &h.signs[..]) }.map_err(err)?;
                    p
                }
            };
            signs.borrow_mut().insert(n, p);
            if !name.contains(".ffn_") {
                had_k.set(had_k.get().max(n));
            }
            let perm = h.perm.map_or((0, 0, 0), |(a, b, c)| (a as i32, b as i32, c as i32));
            Ok(Some(HadG { bs: h.bs as u32, signs: p, perm }))
        };
        // Upload tensors back to back as one matrix (rows of the same type and length); `q8`, or a
        // type with no CUDA matmul kernel, re-encodes them as Q8_0 (quant::to_q8_0).
        let merged = std::cell::RefCell::new(std::collections::HashSet::<String>::new()); // LoRA matrices merged
        let up_as = |ts: &[&TensorInfo], q8: bool| -> Result<Mat, String> {
            let t = ts[0];
            if let ([t], GgmlType::F16, 1) = (ts, t.ty, t.dims.len()) {
                // An F16 vector (Coder-Next's ffn_gate_inp_shexp): widen to f32.
                let mut f = vec![0f32; t.dims[0] as usize];
                crate::quant::dequant_row(t.ty, w.g.data(t), &mut f);
                let p = alloc(f.len() * F)?;
                unsafe { result::memcpy_htod_sync(p, &f[..]) }.map_err(err)?;
                return Ok(Mat { p, ty: GgmlType::F32, row_bytes: f.len() * F, k: f.len(), n_rows: 1, had: None });
            }
            // A LoRA merges into its matrix as Q8_0 (quant::lora_q8_0). ponytail: merged at load, so one
            // adapter at one scale per server, and a Q4_K/Q6_K base grows to Q8_0; unmerged B (A x) in
            // mm if hot-swap or per-request scales are wanted.
            let lora = ts.iter().any(|u| w.g.lora.contains_key(&u.name));
            let q8 = q8 || lora || matches!(t.ty, GgmlType::IQ4_NL | GgmlType::IQ3_S);
            if !q8 {
                check_ty(t)?;
            }
            if ts.iter().any(|u| u.ty != t.ty || u.dims[0] != t.dims[0]) {
                return Err(format!("{}: concatenated tensors differ in type or row length", t.name));
            }
            let data: Vec<std::borrow::Cow<[u8]>> = ts
                .iter()
                .map(|u| match w.g.lora.get(&u.name) {
                    Some(l) => {
                        merged.borrow_mut().insert(u.name.clone());
                        crate::quant::lora_q8_0(u.ty, w.g.data(u), u.dims[0] as usize, l).into()
                    }
                    None if q8 => crate::quant::to_q8_0(u.ty, w.g.data(u)).into(),
                    None => w.g.data(u).into(),
                })
                .collect();
            let n: usize = data.iter().map(|d| d.len()).sum();
            let p = alloc(n)?;
            let mut o = 0;
            for d in &data {
                unsafe { result::memcpy_htod_sync(p + o as u64, &d[..]) }.map_err(err)?;
                o += d.len();
            }
            let (ty, row_bytes) = if q8 { (GgmlType::Q8_0, t.dims[0] as usize / 32 * 34) } else { (t.ty, t.row_bytes()) };
            let had = ts.iter().map(|u| had_of(&u.name)).collect::<Result<Vec<_>, _>>()?;
            if had.iter().any(|h| h.is_some() != had[0].is_some()) {
                return Err(format!("{}: concatenated tensors differ in Hadamard folding", t.name));
            }
            if lora && had[0].is_some() {
                return Err(format!("{}: LoRA on a Hadamard-folded matrix is not supported", t.name));
            }
            Ok(Mat { p, ty, row_bytes, k: t.dims[0] as usize, n_rows: n / row_bytes, had: had[0] })
        };
        let up = |ts: &[&TensorInfo]| up_as(ts, false);
        let upf = |v: &[f32]| -> Result<Ptr, String> {
            let p = alloc(v.len() * F)?;
            unsafe { result::memcpy_htod_sync(p, v) }.map_err(err)?;
            Ok(p)
        };
        let rope_freq = match &w.hp.rope_yarn {
            Some((f, _)) => upf(f)?,
            None => 0,
        };
        let ones = if w.hp.gemma.is_some() { upf(&vec![1.0; w.hp.head_dim])? } else { 0 };
        let mut layers = vec![];
        for (li, l) in w.layers.iter().chain(w.mtp.as_ref().map(|m| &m.layer)).enumerate() {
            let attn = match &l.attn {
                Attn::Gqa { wq, wk, wv } => DAttn::Gqa { wq: up(&[wq])?, wk: up(&[wk])?, wv: up(&[wv])? },
                Attn::Mla { q_a, q_b, kv_a, kv_a_norm, k_b, v_b, gate } => {
                    // Per-head kernels (mm_heads) take Q4_K, Q6_K and Q8_0; anything else goes Q8_0.
                    let heads = |t: &TensorInfo| up_as(&[t], !matches!(t.ty, GgmlType::Q4_K | GgmlType::Q6_K | GgmlType::Q8_0));
                    let q_a = match q_a {
                        Some((a, n)) => Some((up(&[a])?, up(&[n])?.p)),
                        None => None,
                    };
                    DAttn::Mla { q_a, q_b: up(&[q_b])?, kv_a: up(&[kv_a])?, kv_a_norm: up(&[kv_a_norm])?.p, k_b: heads(k_b)?, v_b: heads(v_b)?, gate: gate.as_ref().map(|g| up(&[g])).transpose()? }
                }
                Attn::Delta { proj, dt_bias, a, conv, norm } => {
                    let runs = proj.chunk_by(|x, y| x.ty == y.ty && x.dims[0] == y.dims[0]);
                    DAttn::Delta { w: runs.map(|r| up(&r.iter().collect::<Vec<_>>())).collect::<Result<_, _>>()?, dt: up(&[dt_bias])?.p, a: up(&[a])?.p, conv: up(&conv.iter().collect::<Vec<_>>())?.p, norm: up(&[norm])?.p }
                }
            };
            let ffn = match (&l.dense, l.moe.as_ref().and_then(|m| m.shared.as_ref())) {
                (Some([g, u, d]), _) | (None, Some([g, u, d])) => Some((up(&[g, u])?, up(&[d])?)),
                _ => None,
            };
            let router = l.moe.as_ref().map(|m| up(&[&m.router])).transpose()?;
            let bias = [0, 1, 2, 3, 4].map(|i| l.bias.as_ref().map(|b| &b[i]));
            let (hd, nkv) = w.hp.attn_shape(li);
            let (rb, nrot, fq) = w.hp.rope(li);
            let fr = match (fq, &w.hp.gemma) {
                (Some(f), Some(_)) => upf(f)?,
                (Some(_), None) => rope_freq,
                (None, _) => 0,
            };
            let f32s = |t: &TensorInfo| {
                let mut f = vec![0f32; t.dims.iter().product::<u64>() as usize];
                crate::quant::dequant_row(t.ty, w.g.data(t), &mut f);
                f
            };
            let (gemma, router_norm) = match &l.gemma {
                Some(g) => {
                    let n = |t: &TensorInfo| up(&[t]).map(|m| m.p);
                    let mut d = GemmaD { post_attn: n(&g.post_attn)?, mlp_norm: 0, post_mlp: 0, post_moe: 0, post_ffw: n(&g.post_ffw)?, out_scale: g.out_scale.as_ref().map_or(1.0, |t| f32s(t)[0]), post_eps: if w.hp.glimmer.is_some() { 1e-8 } else { w.hp.eps } };
                    let mut rn = 0;
                    if let Some(m) = &g.moe {
                        // rms_norm(x) / sqrt(n_embd) * ffn_gate_inp.scale, as one norm weight.
                        let rs = 1.0 / (w.hp.n_embd as f32).sqrt();
                        rn = upf(&f32s(&m.router_scale).iter().map(|v| v * rs).collect::<Vec<_>>())?;
                        (d.mlp_norm, d.post_mlp, d.post_moe) = (n(&m.mlp_norm)?, n(&m.post_mlp)?, n(&m.post_moe)?);
                    }
                    (Some(d), rn)
                }
                None => (None, 0),
            };
            let opt = |t: Option<&TensorInfo>| t.map_or(Ok(0), |t| up(&[t]).map(|m| m.p));
            let ehad = match &l.moe {
                Some(m) => match (had_of(&m.gate.name)?, had_of(&m.up.name)?, had_of(&m.down.name)?) {
                    (Some(g), Some(_), Some(d)) => Some((g, d)),
                    (None, None, None) => None,
                    _ => return Err(format!("{}: experts partly Hadamard folded", m.gate.name)),
                },
                None => None,
            };
            let hc = match &l.hc {
                Some([a, b, c, d]) => Some([up(&[a])?, up(&[b])?, up(&[c])?, up(&[d])?]),
                None => None,
            };
            let idx = match &l.idx {
                Some([q, k, qn, kn]) => Some((up(&[q])?, up(&[k])?, up(&[qn])?.p, up(&[kn])?.p)),
                None => None,
            };
            let hc_inject = match &l.hc_inject {
                Some([a, b]) => Some([up(&[a])?, up(&[b])?]),
                None => None,
            };
            layers.push(DLayer {
                idx,
                hc,
                hc_inject,
                ehad,
                hd,
                nkv,
                rope: (rb, fr, nrot as i32),
                v_norm: if gemma.is_some() { ones } else { 0 },
                router_norm,
                gemma,
                q_norm: opt(l.q_norm.as_ref())?,
                k_norm: opt(l.k_norm.as_ref())?,
                bias: [opt(bias[0])?, opt(bias[1])?, opt(bias[2])?, opt(bias[3])?, opt(bias[4])?],
                sinks: opt(l.sinks.as_ref())?,
                window: w.hp.window(li) as i32,
                shared_gate: opt(l.moe.as_ref().and_then(|m| m.shared_gate.as_ref()))?,
                attn_norm: up(&[&l.attn_norm])?.p,
                attn,
                wo: up(&[&l.wo])?,
                ffn_norm: up(&[&l.ffn_norm])?.p,
                router,
                ffn,
                attn_gate: l.attn_gate.as_ref().map(|t| up(&[t])).transpose()?,
            });
            if let Some(m) = &l.moe {
                for t in [&m.gate, &m.up, &m.down] {
                    gemm8.set(gemm8.get() || matches!(t.ty, GgmlType::Q2_0 | GgmlType::MXFP4 | GgmlType::Q4_K | GgmlType::Q6_K | GgmlType::IQ2_XXS | GgmlType::IQ2_S | GgmlType::IQ3_S | GgmlType::IQ4_NL | GgmlType::Q5_0)); // Q4_K: gemm8_q4_k(_l1); Q6_K: gemm8_q6_k (dense ffn_down; Q6_K experts keep gemm_q6_k_ids); IQ*, Q5_0: mm8_*_ids
                    if !matches!(t.ty, GgmlType::Q2_0 | GgmlType::Q4_0 | GgmlType::Q4_K | GgmlType::Q6_K | GgmlType::Q8_0 | GgmlType::MXFP4 | GgmlType::IQ2_XXS | GgmlType::IQ2_S | GgmlType::IQ3_S | GgmlType::IQ4_NL | GgmlType::Q5_0) {
                        return Err(format!("{}: {:?} experts have no CUDA kernel yet", t.name, t.ty));
                    }
                }
                // gate and up are read as one [gate | up] matrix of each slot.
                if m.gate.ty != m.up.ty || m.gate.dims != m.up.dims {
                    return Err(format!("{}: gate and up experts differ in type or shape", m.gate.name));
                }
            }
        }
        let mtp = match &w.mtp {
            Some(m) => Some(DMtp { eh: up(&[&m.eh_proj])?, enorm: up(&[&m.enorm])?.p, hnorm: up(&[&m.hnorm])?.p, head_norm: up(&[&m.head_norm])?.p }),
            None => None,
        };
        let out_norm = up(&[&w.out_norm])?.p;
        let out_hc = match &w.out_hc {
            Some([a, b]) => Some([up(&[a])?, up(&[b])?]),
            None => None,
        };
        let ple = match &w.ple {
            Some(p) => {
                let n = |t: &TensorInfo| up(&[t]).map(|m| m.p);
                let kern = p.conv.len() / (HC * w.hp.n_embd);
                Some(DPle { layer: p.layer, key: up(&[&p.key])?, value: up(&[&p.value])?, norm_key: n(&p.norm_key)?, norm_query: n(&p.norm_query)?, norm_conv: n(&p.norm_conv)?, conv: upf(&p.conv)?, kern, dil: p.hash.mult.len(), dh: p.table.dims[0] as usize })
            }
            None => None,
        };
        let output = up(&[&w.output])?;
        if let Some(n) = w.g.lora.keys().find(|n| !merged.borrow().contains(*n)) {
            return Err(format!("LoRA: {n} is not a GPU matrix of this model"));
        }
        let dense = vram.get();

        let hp = &w.hp;
        let max_hd = if hp.gemma.is_some() { 512 } else { 256 };
        if hp.glm.is_none() && (hp.head_dim % 32 != 0 || hp.head_dim > max_hd) {
            return Err(format!("head_dim {} unsupported by the attention kernel", hp.head_dim));
        }
        let (e, kvd, nq, kk) = (hp.n_embd, hp.kvd_max(), hp.n_head * hp.head_dim, hp.n_expert_used);
        let n_ctx = n_ctx.next_multiple_of(KV_PAGE);
        let is_delta: Vec<bool> = layers.iter().map(|l| matches!(l.attn, DAttn::Delta { .. })).collect();
        // gemma4's (25 of 30) and Flint's (35 of 49) sliding-window layers KV-cache only their
        // window: a ring each.
        let ring_l: Vec<bool> = (0..is_delta.len()).map(|i| (hp.gemma.is_some() || hp.pattern.is_some()) && hp.window(i) > 0).collect();
        let kind = |i: usize| (is_delta[i], ring_l[i]);
        let slot: Vec<usize> = (0..is_delta.len()).map(|i| (0..i).filter(|&j| kind(j) == kind(i)).count()).collect();
        let n_kv_layers = is_delta.iter().filter(|&&d| !d).count();
        let row_of = |ring: bool| (0..is_delta.len()).filter(|&i| kind(i) == (false, ring)).map(|i| hp.attn_shape(i).0 * hp.attn_shape(i).1).max().unwrap_or(0);
        let kv_row = if hp.gemma.is_some() { row_of(false) } else { kvd };
        // GLM's MLA latent cache and rows the quantized kernels can't tile (not a multiple of 128) stay f16.
        let odd_rows = (0..is_delta.len()).any(|i| !is_delta[i] && hp.attn_shape(i).0 * hp.attn_shape(i).1 % 128 != 0);
        let kvt = if kvt != KvType::F16 && (hp.glm.is_some() || odd_rows) {
            log::warn!("gpu: --kv-type {kvt:?} unsupported for this model's attention; using f16");
            KvType::F16
        } else {
            kvt
        };
        let (b, span) = if hp.n_expert == 1 { (n_ctx.min(256), n_ctx.min(SPAN_DENSE)) } else { (n_ctx.min(if hp.gemma.is_some() { UBATCH_GEMMA } else { UBATCH }), n_ctx.min(SPAN)) };
        let mb = b.min(MOE_ROWS);
        let ring = if ring_l.contains(&true) {
            let n_ring = ring_l.iter().filter(|&&r| r).count();
            let window = (0..is_delta.len()).map(|i| hp.window(i)).max().unwrap_or(0);
            let pages = (window + n_ctx.min(b.max(512))).div_ceil(KV_PAGE) + 1; // a ubatch past the window
            let row: Vec<i32> = (0..n_ctx / KV_PAGE).map(|j| (j % pages) as i32).collect();
            let pt = alloc(row.len() * 4)?;
            unsafe { result::memcpy_htod_sync(pt, &row) }.map_err(err)?;
            let mut r = Ring { bufs: vec![], layer: ring_l.clone(), n_layers: n_ring, pages, row: kvt.row_bytes(row_of(true)), window, pt };
            // `serve`'s default 4 sequences, before the expert cache claims the rest (as `rs`).
            let need = |e: String| format!("{e}: sliding-window KV rings for {n_seq} sequences need {} MiB ({kvt:?} KV); lower --parallel or --kv-type", (n_seq * r.seq_bytes()) >> 20);
            r.bufs = (0..n_seq).map(|_| alloc(r.seq_bytes())).collect::<Result<_, _>>().map_err(need)?;
            Some(r)
        } else {
            None
        };
        let n_delta = is_delta.len() - n_kv_layers;
        let rs_layer = hp.qwen35.as_ref().map_or(0, |q| {
            let ch = 2 * q.nk * q.dk + q.nv * q.dk;
            (q.d_conv - 1) * ch + q.nv * q.dk * q.dk
        });
        if let Some(q) = &hp.qwen35 {
            if q.dk != 128 || q.d_conv > 8 || hp.n_rot > hp.head_dim {
                return Err(format!("qwen35: state_size {} / conv_kernel {} / rope dims {} unsupported by the DeltaNet kernels", q.dk, q.d_conv, hp.n_rot));
            }
        }
        // Recurrent state for n_seq sequences, taken before the expert cache claims the rest of
        // VRAM (a 27B's is 157 MiB per sequence). More allocate in set_n_seq and may not fit.
        let rs_ple = ple.as_ref().map_or(0, |p| (p.kern - 1) * p.dil * HC * e * F);
        let rs = if n_delta > 0 { (0..n_seq).map(|_| alloc(n_delta * rs_layer * F + rs_ple)).collect::<Result<_, _>>()? } else { vec![] };
        // Verify (MTP or lookup drafts): every DeltaNet layer's projection rows, replayed by `accept`.
        let stash = match &hp.qwen35 {
            Some(q) if n_delta > 0 => alloc(n_delta * SPEC_ROWS * dn_width(q) * F)?,
            _ => 0,
        };
        let ple_stash = if ple.is_some() { alloc(SPEC_ROWS * HC * e * F)? } else { 0 };
        let n_pool = (0..is_delta.len()).filter(|&i| kind(i) == (false, false)).count();
        let kv = alloc(n_pool * kv_arrays(hp) * n_ctx * kvt.row_bytes(kv_row))?;
        let pt = alloc(MAX_SEQ * (n_ctx / KV_PAGE) * 4)?;
        let qsa_p = hp.qsa;
        if let Some(q) = qsa_p {
            if q.kpool != 4 || q.dim > 1024 || q.dim % 32 != 0 || hp.n_rot > q.dim {
                return Err(format!("qwen4exp: QSA block {} / indexer width {} unsupported (kernels: QSA_KP 4)", q.kpool, q.dim));
            }
            // The QSA mask only reaches attention_tc / attention_dec (see forward_span).
            if !matches!(hp.head_dim, 64 | 128 | 256) || hp.n_head / hp.n_head_kv > 64 {
                return Err("qwen4exp: QSA needs head_dim 64/128/256 and GQA <= 64".into());
            }
        }
        let ebytes = |l: &crate::qwen3moe::Layer| w.expert(l, 0).iter().map(|b| b.len()).sum::<usize>();
        let layout = |m: &crate::qwen3moe::Moe, l| (m.gate.ty, m.up.ty, m.down.ty, ebytes(l));
        let mut layouts = vec![];
        // Dense layers: no group (usize::MAX).
        let group_of: Vec<usize> = w
            .layers
            .iter()
            .map(|l| l.moe.as_ref().map_or(usize::MAX, |m| layouts.iter().position(|x| *x == layout(m, l)).unwrap_or_else(|| {
                layouts.push(layout(m, l));
                layouts.len() - 1
            })))
            .collect();
        // Expert parts are packed back to back in cache slots; the GEMM's 16-byte Q4_K loads
        // need each part (and so each slot) to stay 16-aligned.
        if let Some(l) = w.layers.iter().find(|l| w.expert(l, 0).iter().any(|b| b.len() % 16 != 0)) {
            return Err(format!("expert tensor sizes not 16-byte multiples ({:?})", layout(l.moe.as_ref().unwrap(), l)));
        }
        let host_bytes: usize = w.layers.iter().map(|l| ebytes(l) * hp.n_expert).sum();
        let stage_bytes = layouts.iter().map(|l| l.3).max().unwrap_or(0);
        let host = pin_experts(&ctx, &w, host_bytes, pin_budget(host_bytes, host_ram_free()).min(pin_cap()));
        // A wave is at most a layer's experts (one for a dense FFN); the ring at least two blocks
        // unless one holds a layer.
        let half = WAVE.min(STAGE_BYTES / (2 * stage_bytes.max(1))).min(hp.n_expert).max(1);
        let stage_ring = (STAGE / half).min(RING_BYTES / (half * stage_bytes.max(1))).max(2).min(hp.n_expert.div_ceil(half));
        let stage = alloc(stage_ring * half * stage_bytes)?;
        // Per token FFN widths: the routed experts' or the widest dense / shared FFN.
        let ff_tok = layers.iter().filter_map(|l| l.ffn.map(|f| f.0.n_rows / 2)).fold(kk * hp.n_ff_exp, usize::max);
        let gu_len = b * 2 * ff_tok;
        let hc = out_hc.is_some();
        let hcb = |n: usize| if hc { alloc(n * F) } else { Ok(0) };
        let hc_rows = layers.iter().filter_map(|l| l.hc.map(|h| h[0].n_rows.max(h[2].n_rows))).max().unwrap_or(0);
        let ple_w = ple.as_ref().map_or(0, |p| p.key.k);
        let s = Scratch {
            x: alloc(span * e * if hc { HC } else { 1 } * F)?,
            h: alloc(span * e * F)?,
            q: alloc(b * nq * F)?,
            attn: alloc(b * nq * F)?,
            kvs: alloc(2 * b * kvd * F)?,
            o: alloc(b * e * F)?,
            rl: alloc(b * hp.n_expert * F)?,
            xg: alloc(mb * kk * e * F)?,
            gu: alloc(gu_len * F)?,
            act: alloc(b * ff_tok * F)?,
            db: alloc(mb * kk * e * F)?,
            logits: alloc(logit_rows(hp).min(b) * hp.n_vocab * F)?,
            meta: alloc(meta_bytes(span, mb, kk, hp.n_expert, half))?,
            mo: if hp.gemma.is_some() || hp.glimmer.is_some() || hc { alloc(span * e * F)? } else { 0 },
            hc_xn: hcb(b * HC * e)?,
            hc_li: hcb(b * hc_rows)?,
            hc_lo: hcb(b * out_hc.as_ref().map_or(0, |h| h[1].k))?,
            hc_g: hcb(b * HC * e)?,
            inj_a: hcb(b * HC)?,
            inj_f: hcb(span * HC)?,
            ple_emb: if ple_w > 0 { alloc(b * ple_w * F)? } else { 0 },
            ple_k: if ple_w > 0 { alloc(b * HC * e * F)? } else { 0 },
            ple_gt: if ple_w > 0 { alloc(b * HC * e * F)? } else { 0 },
            ple_v: if ple_w > 0 { alloc(b * e * F)? } else { 0 },
            ml: if hp.gemma.is_some() { alloc(span * e * F)? } else { 0 },
            dn: match &hp.qwen35 {
                // [b rows of [qkv | z | beta | alpha] (gated attention: q|gate, gate)][b conv rows]
                Some(q) => alloc(b * (dn_width(q).max(3 * nq) + 2 * q.nk * q.dk + q.nv * q.dk) * F)?,
                // Muse Glimmer: the attention gate, b rows of nq.
                None if hp.glimmer.is_some() => alloc(b * nq * F)?,
                None => 0,
            },
        };
        let qsa = match qsa_p {
            Some(p) => {
                let w = n_ctx / p.kpool;
                Some(DQsa { p, cache: alloc(n_pool * n_ctx * 4 * p.dim)?, q: alloc(b * p.heads * p.dim * F)?, k: alloc(b * p.dim * F)?, score: alloc(QSA_ROWS * w * F)?, sel: alloc(b * w)? })
            }
            None => None,
        };
        let had_len = b * had_k.get();
        let had_x = if had_len > 0 { alloc(had_len * F)? } else { 0 };
        // quant_x8's output for the int8 GEMMs: 2 bytes + two 32nds of a float (scale, sum) per input element.
        let x8_len = if gemm8.get() || had_len > 0 { b * (kk * e).max(ff_tok).max(had_k.get()) } else { 0 };
        let x8 = if x8_len > 0 { alloc(x8_len * 18 / 8)? } else { 0 };
        let rl_host = unsafe { ctx.alloc_pinned_with_flags::<f32>(2 * (b + 1) * hp.n_expert, 0) }.map_err(err)?;
        let h_host = unsafe { ctx.alloc_pinned_with_flags::<f32>(CACHE_MAX_BATCH * e, 0) }.map_err(err)?;
        let cpu_out = unsafe { ctx.alloc_pinned_with_flags::<f32>(CPU_PREFILL_MAX * e, 0) }.map_err(err)?;
        let meta_host = unsafe { ctx.alloc_pinned_with_flags::<u8>(meta_bytes(span, mb, kk, hp.n_expert, half), 0) }.map_err(err)?;
        // The expert banks get what is left: the requested MiB, capped by free VRAM.
        let (free, _) = result::mem_get_info().map_err(err)?;
        // An explicit --cache-mib may dip into the reserve (as a hand-tuned llama.cpp -ngl), down to VRAM_FLOOR.
        let auto = cache_mib == usize::MAX >> 20;
        let budget = (cache_mib << 20).min(free.saturating_sub(if auto { VRAM_RESERVE } else { VRAM_FLOOR }));
        if budget < cache_mib << 20 && !auto {
            log::warn!("gpu: expert cache capped at {} MiB of free VRAM (asked {cache_mib})", budget >> 20);
        }
        if free.saturating_sub(budget) < VRAM_RESERVE {
            log::warn!("gpu: the expert cache leaves {} MiB of VRAM free, under the {} MiB desktop headroom", (free - budget) >> 20, VRAM_RESERVE >> 20);
        }
        let cap: Vec<usize> = (0..layouts.len()).map(|gi| group_of.iter().filter(|&&x| x == gi).count() * hp.n_expert).collect();
        // At least one cached ubatch's worth of distinct experts; many groups on little VRAM
        // (Flash-Next: 5 expert layouts) shrink the cached ubatch to MIN_CACHE_BATCH instead.
        // ponytail: past 4 tokens per ubatch such models re-upload misses per chunk; prefill pays it.
        let used = |n: &[usize]| n.iter().zip(&layouts).map(|(n, l)| n * l.3).sum::<usize>();
        let floor = |batch: usize| cap.iter().map(|&c| hp.n_expert.min(hp.n_expert_used * batch).min(c)).collect::<Vec<_>>();
        let full = floor(CACHE_MAX_BATCH);
        // Floors first, then the budget slot by slot to the least-covered group (a proportional
        // start overshoots when many small groups get floored: Flash-Next's 1-layer Q5_0 group).
        let mut n_slots = if used(&full) <= free.saturating_sub(VRAM_FLOOR) { full } else { floor(MIN_CACHE_BATCH) };
        while let Some(gi) = (0..layouts.len())
            .filter(|&g| n_slots[g] < cap[g] && used(&n_slots) + layouts[g].3 <= budget)
            .min_by(|&a, &b| (n_slots[a] as f64 / cap[a] as f64).total_cmp(&(n_slots[b] as f64 / cap[b] as f64)))
        {
            n_slots[gi] += 1;
        }
        // The floor above can exceed what is free (a long context's KV took it): fail here, not as a
        // CUDA out-of-memory part way through allocating the banks.
        if used(&n_slots) > free.saturating_sub(VRAM_FLOOR) {
            return Err(format!(
                "gpu: not enough VRAM: {} MiB free after the weights and KV (n_ctx {n_ctx}, {kvt:?} KV), the expert cache needs at least {} MiB. Lower --ctx-size or --parallel, or use --kv-type q8_0 / q4_0.",
                free >> 20,
                (used(&n_slots) + VRAM_FLOOR) >> 20
            ));
        }
        let cache_max = n_slots.iter().map(|&n| if n >= hp.n_expert { CACHE_MAX_BATCH } else { n / hp.n_expert_used.max(1) }).min().unwrap_or(CACHE_MAX_BATCH).min(CACHE_MAX_BATCH);
        let mut groups = vec![];
        for (lay, &n) in layouts.iter().zip(&n_slots) {
            groups.push(Group { cache: ExpertCache::new(hp.n_layer, hp.n_expert, n), bank: alloc(n * lay.3)?, slot_bytes: lay.3 });
        }
        log::info!(
            "gpu: dense weights {} MiB, expert cache {} MiB ({:?} slots per group), total {} MiB, {} MiB was free for the cache (n_ctx {n_ctx}, batch {b})",
            dense >> 20,
            groups.iter().map(|g| g.cache.n_slots() * g.slot_bytes).sum::<usize>() >> 20,
            groups.iter().map(|g| g.cache.n_slots()).collect::<Vec<_>>(),
            vram.get() >> 20,
            free >> 20
        );
        let ev = || ctx.new_event(None).map_err(err);
        let bias_off = w.layers.iter().find(|l| l.moe.is_some()).map_or(0, |l| w.expert(l, 0)[..3].iter().map(|b| b.len()).sum());
        Ok(Self {
            copy: ctx.new_stream().map_err(err)?,
            ready: (0..stage_ring).map(|_| ev()).collect::<Result<_, _>>()?,
            free: (0..stage_ring).map(|_| ev()).collect::<Result<_, _>>()?,
            pf_ready: ev()?,
            rl_ready: [ev()?, ev()?],
            meta_ready: ev()?,
            rl_host: rl_host.into(),
            h_host: h_host.into(),
            stream,
            k,
            layers,
            mtp,
            h_rows: vec![],
            verifying: false,
            stash,
            ple_stash,
            spec_p: 0,
            spec_h: vec![],
            out_norm,
            out_hc,
            ple,
            output,
            rope_mscale: w.hp.rope_yarn.as_ref().map_or(1.0, |y| y.1),
            bias_off,
            kv,
            kv_row,
            kvt,
            slot,
            ring,
            qsa,
            n_kv_layers,
            rs,
            rs_layer,
            rs_ple,
            pt,
            seqs: vec![SeqKv::default()],
            free_pages: (0..(n_ctx / KV_PAGE) as i32).rev().collect(),
            cur: 0,
            groups,
            group_of,
            stage,
            stage_bytes,
            half,
            stage_ring,
            stats: CacheStats::default(),
            host,
            meta_host,
            hybrid: crate::cpu_moe::has_simd(),
            int8_experts: std::env::var("EOMOE_INT8_EXPERTS").is_ok_and(|v| v == "1"),
            cache_max,
            cpu_out: cpu_out.into(),
            s,
            had_x,
            had_len,
            x8,
            x8_len,
            n_embd_l1: hp.n_expert == 1 && hp.gemma.is_none() && !is_delta.contains(&true),
            n_ctx,
            max_batch: b,
            span,
            gu_len,
            _bufs: bufs.into_inner(),
            vram_bytes: vram.get(),
            w,
        })
    }

    /// Whether the model carries an MTP head (see `mtp_forward`).
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// The MTP head over rows (toks[k], h[k]) of the current sequence, h[k] the normed final row
    /// that came before toks[k] (`h_rows`), at MTP positions from its `mtp_past`: every row's
    /// draft logits; `h_rows` becomes the head's own rows (the h of a chained draft).
    pub fn mtp_forward(&mut self, toks: &[u32], h: &[f32]) -> Vec<f32> {
        assert!(self.mtp.is_some(), "mtp_forward: no MTP head");
        let (sq, e, b) = (self.cur, self.w.hp.n_embd, self.max_batch);
        self.h_rows.clear();
        toks.chunks(b).zip(h.chunks(b * e)).flat_map(|(c, hc)| self.forward_span(&[(sq, c)], true, Some(hc))).collect()
    }

    /// Expert cache counters since load (cached ubatches only).
    pub fn cache_stats(&self) -> CacheStats {
        self.stats
    }

    /// Expert cache slots per layer group.
    pub fn cache_slots(&self) -> Vec<usize> {
        self.groups.iter().map(|g| g.cache.n_slots()).collect()
    }

    /// Queue a copy of expert `ex` of layer `li` (gate | up | down) to `dst`; returns its bytes.
    fn upload_expert(&self, li: usize, ex: usize, dst: Ptr, st: &CudaStream) -> usize {
        let parts = self.w.expert(&self.w.layers[li], ex);
        let n: usize = parts.iter().map(|b| b.len()).sum();
        match self.host.as_ref().and_then(|h| Some((h, h.base[li]?))) {
            Some((h, base)) => {
                let src = &h.buf.as_slice().expect("pinned")[base + ex * n..][..n];
                unsafe { result::memcpy_htod_async(dst, src, st.cu_stream()) }.expect("htod async");
            }
            None => {
                let mut off = 0;
                // Pageable fallback (pinning failed). Still async on `st`, so the staging-half
                // events order it after the wave that last read `dst`.
                for b in parts {
                    unsafe { result::memcpy_htod_async(dst + off as u64, b, st.cu_stream()) }.expect("htod async");
                    off += b.len();
                }
            }
        }
        n
    }

    /// y = the folded-weight input transform of ntok rows of k floats at x (y == x: in place,
    /// only without ssm_out's permutation).
    fn hadamard(&self, h: HadG, k: usize, x: Ptr, y: Ptr, ntok: usize) {
        let (ki, sg, (hd, nk, rep)) = (k as i32, h.signs, h.perm);
        debug_assert!(x != y || hd == 0);
        if h.bs == 1024 {
            launch!(self, self.k.hadamard_fwd1024, ((k / 1024) as u32, ntok as u32, 1), 128, [x, y, ki, sg, hd, nk, rep]);
        } else {
            launch!(self, self.k.hadamard_fwd, ((k / h.bs as usize) as u32, ntok as u32, 1), h.bs, [x, y, ki, sg, hd, nk, rep]);
        }
    }

    fn mm(&self, m: &Mat, x: Ptr, y: Ptr, ntok: usize) {
        self.mm_l1(m, x, y, ntok, false, m.n_rows)
    }

    /// Q4_K at one level (mm_l1's q4l1). n_embd_l1: the projections of the normed residual, not the output head (also k = n_embd).
    fn q4l1(&self, m: &Mat, l1: bool) -> bool {
        m.ty == GgmlType::Q4_K && (l1 || self.n_embd_l1 && m.k == self.w.hp.n_embd && m.n_rows != self.w.hp.n_vocab)
    }

    /// `mm` would launch gemm8_q4_k_l1_t256 (no Hadamard, l1 off).
    fn t256_q4(&self, m: &Mat, ntok: usize) -> bool {
        self.q4l1(m, false) && m.had.is_none() && ntok > GEMM_T && ntok * m.k <= self.x8_len && m.k.is_multiple_of(256) && !self.k.small_smem
    }

    /// `mm` of up to 3 matrices on one x; the gemm8_q4_k_l1_t256 ones of one k share a quant_x8 and a launch
    /// (Qwen3-14B q / k / v: 40 + 8 + 8 blocks fill 2 waves on 30 SMs, not 4). Bit identical.
    fn mm_many(&self, ms: &[(&Mat, Ptr)], x: Ptr, ntok: usize) {
        let mut fuse: Vec<usize> = (0..ms.len()).filter(|&i| self.t256_q4(ms[i].0, ntok) && ms[i].0.k == ms[0].0.k).collect();
        assert!(fuse.len() <= 3, "gemm8_q4_k_l1_t256 takes 3 matrices");
        if fuse.len() < 2 {
            fuse.clear();
        }
        for (i, &(m, y)) in ms.iter().enumerate() {
            if !fuse.contains(&i) {
                self.mm(m, x, y, ntok);
            }
        }
        let Some(&i0) = fuse.first() else { return };
        let m = ms[i0].0;
        let x = self.quant_x8(x, m.k, ntok, 1);
        let g = |j: usize| fuse.get(j).map_or((0, 0, 0, 0), |&i| (ms[i].0.p, ms[i].0.row_bytes as u64, ms[i].1, ms[i].0.n_rows as i32));
        let ((p, rb, y, n), (w2, rb2, y2, n2), (w3, rb3, y3, n3)) = (g(0), g(1), g(2));
        let nb = fuse.iter().map(|&i| ms[i].0.n_rows.div_ceil(128)).sum::<usize>() as u32;
        let (k, ti) = (m.k as i32, ntok as i32);
        let f = if self.w.hp.gemma.is_some() { &self.k.gemm8_q4_k_l1_t256_g } else { &self.k.gemm8_q4_k_l1_t256 };
        launch!(self, f, (nb, ntok.div_ceil(256) as u32, 1), 512, G8_SMEM_Q4K_L1_T256, [p, rb, k, x, y, n, ti, w2, rb2, y2, n2, w3, rb3, y3, n3]);
    }

    /// `mm`; l1 (dense FFN): Q2_0 and Q4_K GEMMs take x at one level (gemm8_*_l1), faster and coarser.
    /// yst: y's row stride in floats, other than n_rows only where `mm_strided`.
    fn mm_l1(&self, m: &Mat, x: Ptr, y: Ptr, ntok: usize, l1: bool, yst: usize) {
        debug_assert!(yst == m.n_rows || Self::mm_strided(m, ntok));
        let q4l1 = self.q4l1(m, l1);
        // The dense FFN's Q6_K at one level too (Qwen3-14B gate 0.1075 -> 0.1121 of 0.1183); not Gemma 4 31B (0.26 -> 0.28, over its floor).
        let q6l1 = l1 && m.ty == GgmlType::Q6_K && self.w.hp.gemma.is_none();
        // Q2_0 also takes one level for every projection of the normed residual (k = n_embd):
        // Bonsai prefill 676 -> 717 tok/s, gate mean 0.0178 -> 0.0170. Not for the output
        // projections (attention / DeltaNet out): one level everywhere missed the floor (0.0198).
        // Other types have no two-level L1 kernel (nor its smaller smem).
        let l1 = m.ty == GgmlType::Q2_0 && (l1 || m.k == self.w.hp.n_embd);
        // Quantized kernels: one warp per row, MM_ROWS (= 4) rows per block; tiles of 8 tokens
        // (prefill) or one token (decode) per grid row.
        let x = match m.had {
            Some(h) => {
                assert!(ntok * m.k <= self.had_len, "Hadamard scratch too small");
                self.hadamard(h, m.k, x, self.had_x, ntok);
                self.had_x
            }
            None => x,
        };
        let (p, rb, k, n, ti) = (m.p, m.row_bytes as u64, m.k as i32, m.n_rows as i32, ntok as i32);
        // Few 64 x 64 tiles (Bonsai's 96-row ssm_alpha + beta): 32 x 16 tiles, bit-identical, ~2x.
        if m.ty == GgmlType::F32 && ntok >= GEMM_MIN && m.k.is_multiple_of(64) && m.n_rows.div_ceil(64) * ntok.div_ceil(64) <= 8 {
            return launch!(self, self.k.gemm_f32_s, (m.n_rows.div_ceil(32) as u32, ntok.div_ceil(16) as u32, 1), 64, [p, rb, k, x, y, n, ti]);
        }
        if m.ty == GgmlType::F32 && ntok >= GEMM_MIN && m.k.is_multiple_of(16) {
            return launch!(self, self.k.gemm_f32, (m.n_rows.div_ceil(64) as u32, ntok.div_ceil(64) as u32, 1), 256, [p, rb, k, x, y, n, ti]);
        }
        if m.ty == GgmlType::F32 {
            return launch!(self, self.k.mm_f32, (m.n_rows as u32, ntok as u32, 1), 256, [p, rb, k, x, y, n]);
        }
        if m.ty == GgmlType::BF16 && ntok >= GEMM_MIN && m.k.is_multiple_of(16) {
            return launch!(self, self.k.gemm_bf16, (m.n_rows.div_ceil(64) as u32, ntok.div_ceil(64) as u32, 1), 256, [p, rb, k, x, y, n, ti]);
        }
        if m.ty == GgmlType::BF16 && m.k <= 1024 && m.k.is_multiple_of(8) && m.row_bytes.is_multiple_of(16) && m.p.is_multiple_of(16) {
            debug_assert_eq!(x % 16, 0, "mm_bf16_w reads x as float4");
            return launch!(self, self.k.mm_bf16_w, (m.n_rows.div_ceil(8) as u32, ntok as u32, 1), 256, [p, rb, k, x, y, n]);
        }
        if m.ty == GgmlType::BF16 {
            // Few rows (the hc injects: 4 x 10240): wide blocks, so a row is one or two loads per thread.
            let bs = if m.n_rows * ntok <= 16 { 1024 } else { 256 };
            return launch!(self, self.k.mm_bf16, (m.n_rows as u32, ntok as u32, 1), bs, [p, rb, k, x, y, n]);
        }
        // Q4_K: int8 tensor cores with per-32 x sums for the mins. The dense FFN (and on plain-
        // attention dense models every k = n_embd projection, n_embd_l1) takes x at one level (as
        // llama.cpp's MMQ); elsewhere that is too coarse (GLM long prefill p50 0.008 -> 0.035), so
        // x goes at two levels (qh + ql / 254).
        if m.ty == GgmlType::Q4_K && ntok >= GEMM_MIN && ntok * m.k <= self.x8_len && m.k.is_multiple_of(256) {
            if !q4l1 && self.k.small_smem {
                let x = self.quant_x8(x, m.k, ntok, 2);
                return launch!(self, self.k.gemm8_q4_k_t64, (m.n_rows.div_ceil(128) as u32, ntok.div_ceil(GEMM_TI) as u32, 1), 128, G8_SMEM_Q4K_T64, [p, rb, k, x, y, n, ti, n]);
            }
            if q4l1 && ntok > GEMM_T && !self.k.small_smem {  // weights decoded once per 256 tokens
                let x = self.quant_x8(x, m.k, ntok, 1);
                // _g: Gemma 4 31B keeps the older epilogue rounding (the fma chain: 0.2596 -> 0.2685, over its 0.2651 floor).
                let f = if self.w.hp.gemma.is_some() { &self.k.gemm8_q4_k_l1_t256_g } else { &self.k.gemm8_q4_k_l1_t256 };
                let (z, zi) = (0u64, 0i32);
                return launch!(self, f, (m.n_rows.div_ceil(128) as u32, ntok.div_ceil(256) as u32, 1), 512, G8_SMEM_Q4K_L1_T256, [p, rb, k, x, y, n, ti, z, z, z, zi, z, z, z, zi]);
            }
            let (f, qb, smem) = if q4l1 { (if self.w.hp.gemma.is_some() { &self.k.gemm8_q4_k_l1_g } else { &self.k.gemm8_q4_k_l1 }, 1, G8_SMEM_Q4K_L1) } else { (&self.k.gemm8_q4_k, 2, G8_SMEM_Q4K) };
            let x = self.quant_x8(x, m.k, ntok, qb);
            return launch!(self, f, (m.n_rows.div_ceil(128) as u32, ntok.div_ceil(GEMM_T) as u32, 1), 256, smem, [p, rb, k, x, y, n, ti]);
        }
        // Q6_K: int8 tensor cores, a scale per 16, x at two levels (~3x the f16 gemm_q6_k), or at one
        // level past 128 tokens on the dense FFN (q6l1).
        // ponytail: off on sm_75 though both kernels (~61 / ~62 KB) fit there; untested on Turing, drop the guard once a run checks it.
        if m.ty == GgmlType::Q6_K && ntok >= GEMM_MIN && ntok * m.k <= self.x8_len && m.k.is_multiple_of(256) && !self.k.small_smem {
            let x = self.quant_x8(x, m.k, ntok, 1);
            if q6l1 && ntok > GEMM_T {  // the dense FFN: one level, as its Q4_K
                return launch!(self, self.k.gemm8_q6_k_l1_t256, (m.n_rows.div_ceil(128) as u32, ntok.div_ceil(256) as u32, 1), 512, G8_SMEM_Q6K_L1_T256, [p, rb, k, x, y, n, ti]);
            }
            return launch!(self, self.k.gemm8_q6_k, (m.n_rows.div_ceil(128) as u32, ntok.div_ceil(GEMM_T) as u32, 1), 256, G8_SMEM_Q6K, [p, rb, k, x, y, n, ti, n]);
        }
        // IQ2_S (bailingmoe3's KDA gates): the experts' int8 kernels, x at one level.
        if m.ty == GgmlType::IQ2_S {
            let x = self.quant_x8(x, m.k, ntok, 1);
            if ntok >= GEMM_MIN {
                let ys = yst as i32;
                return launch!(self, self.k.gemm8_iq2_s, (m.n_rows.div_ceil(128) as u32, ntok.div_ceil(GEMM_T) as u32, 1), 256, g8_smem_rw(GEMM_T, 1, 9, true), [p, rb, k, x, y, n, ti, ys]);
            }
            return launch!(self, self.k.mm8_iq2_s, (m.n_rows.div_ceil(16) as u32, ntok as u32, 1), 128, 0, [p, rb, k, x, y, n, ti]);
        }
        // Q8_0 dense projections: int8 tensor cores, x at two levels (Qwen4 prefill: gemm_q8_0's f16 hi + lo
        // took 1.8 of 4.7 s). ponytail: only Qwen4 (hyper-connections), where the gates hold;
        // elsewhere outliers lose the small values at a scale per 32 (Flint long 0.1353 -> 0.1549, floor
        // 0.1477; Qwen3.6 rewind drifts too).
        if m.ty == GgmlType::Q8_0 && self.out_hc.is_some() && ntok >= GEMM_MIN && ntok * m.k <= self.x8_len {
            let x = self.quant_x8(x, m.k, ntok, 1);
            return launch!(self, self.k.gemm8_q8_0, (m.n_rows.div_ceil(128) as u32, ntok.div_ceil(GEMM_T) as u32, 1), 256, g8_smem_rw(GEMM_T, 1, 9, false), [p, rb, k, x, y, n, ti, n]);
        }
        // Q8_0 decode under one wave of warps (hc_down: 320 rows): a block per row.
        if m.ty == GgmlType::Q8_0 && ntok == 1 && m.n_rows < 1024 {
            debug_assert_eq!(x % 16, 0, "mm_q8_0_wide reads x as float4");
            return launch!(self, self.k.mm_q8_0_wide, (m.n_rows as u32, 1, 1), 256, [p, rb, k, x, y, n, ti]);
        }
        let (f, gx, gy) = match (m.ty, ntok) {
            (GgmlType::Q4_K, 1) => (&self.k.mm_q4_k, m.n_rows.div_ceil(4), 1),
            (GgmlType::Q6_K, 1) => (&self.k.mm_q6_k, m.n_rows.div_ceil(4), 1),
            (GgmlType::Q5_K, 1) => (&self.k.mm_q5_k, m.n_rows.div_ceil(4), 1),
            (GgmlType::Q5_K, ..GEMM_MIN) => (&self.k.mm_q5_k_t8, m.n_rows.div_ceil(4), ntok.div_ceil(8)),
            (GgmlType::Q5_K, _) => (&self.k.gemm_q5_k, m.n_rows.div_ceil(128), ntok.div_ceil(GEMM_T)),
            (GgmlType::Q4_K, ..=4) => (&self.k.mm_q4_k_t4, m.n_rows.div_ceil(16), 1), // Q4R (4) rows per warp
            (GgmlType::Q6_K, ..=4) => (&self.k.mm_q6_k_t4, m.n_rows.div_ceil(16), 1), // Q6R (4) rows per warp
            (GgmlType::Q4_K, ..GEMM_MIN) => (&self.k.mm_q4_k_t8, m.n_rows.div_ceil(4), ntok.div_ceil(8)),
            (GgmlType::Q6_K, ..GEMM_MIN) => (&self.k.mm_q6_k_t8, m.n_rows.div_ceil(4), ntok.div_ceil(8)),
            (GgmlType::Q4_K, _) => (&self.k.gemm_q4_k, m.n_rows.div_ceil(128), ntok.div_ceil(GEMM_T)),
            (GgmlType::Q6_K, _) => (&self.k.gemm_q6_k, m.n_rows.div_ceil(128), ntok.div_ceil(GEMM_T)),
            (GgmlType::Q8_0, 1) => (&self.k.mm_q8_0, m.n_rows.div_ceil(4), 1),
            (GgmlType::Q4_0, 1) => (&self.k.mm_q4_0, m.n_rows.div_ceil(8), 1), // Q40R (2) rows per warp
            (GgmlType::Q4_0, ..GEMM_MIN) => (&self.k.mm_q4_0_t8, m.n_rows.div_ceil(4), ntok.div_ceil(8)),
            (GgmlType::Q4_0, _) => (&self.k.gemm_q4_0, m.n_rows.div_ceil(128), ntok.div_ceil(GEMM_T)),
            (GgmlType::Q2_0, 1) => (&self.k.mm8_q2_0, m.n_rows.div_ceil(16), 1), // Q2R (4) rows per warp, int8 x
            (GgmlType::Q2_0, ..GEMM_MIN) => (&self.k.mm_q2_0_t8, m.n_rows.div_ceil(4), ntok.div_ceil(8)),
            (GgmlType::Q2_0, _) if l1 => (&self.k.gemm8_q2_0_l1, m.n_rows.div_ceil(128), ntok.div_ceil(GEMM_T)),
            (GgmlType::Q2_0, _) => (&self.k.gemm8_q2_0, m.n_rows.div_ceil(128), ntok.div_ceil(GEMM_T)),
            (GgmlType::MXFP4, 1) => (&self.k.mm_mxfp4, m.n_rows.div_ceil(4), 1),
            (GgmlType::Q8_0, ..GEMM_MIN) => (&self.k.mm_q8_0_t8, m.n_rows.div_ceil(4), ntok.div_ceil(8)),
            (GgmlType::Q8_0, _) => (&self.k.gemm_q8_0, m.n_rows.div_ceil(128), ntok.div_ceil(GEMM_T)),
            (GgmlType::MXFP4, ..GEMM_MIN) => (&self.k.mm_mxfp4_t8, m.n_rows.div_ceil(4), ntok.div_ceil(8)),
            (GgmlType::MXFP4, _) => (&self.k.gemm8_mxfp4, m.n_rows.div_ceil(128), ntok.div_ceil(GEMM_T)),
            (t, _) => unreachable!("checked at load: {t:?}"),
        };
        let bs = if ntok >= GEMM_MIN { 256 } else { 128 }; // gemm_*: 256 threads
        if Self::mm_strided(m, ntok) {
            let x = self.quant_x8(x, m.k, ntok, if l1 { 1 } else { g8_kb(m.ty) });
            if m.ty == GgmlType::Q2_0 && !l1 && self.k.small_smem {
                let (smem, ys) = (g8_smem(GEMM_TI, g8_kb(m.ty), false), yst as i32);
                return launch!(self, self.k.gemm8_q2_0_t64, (gx as u32, ntok.div_ceil(GEMM_TI) as u32, 1), 128, smem, [p, rb, k, x, y, n, ti, ys]);
            }
            let (smem, ys) = (g8_smem(GEMM_T, g8_kb(m.ty), l1), yst as i32);
            return launch!(self, f, (gx as u32, gy as u32, 1), bs, smem, [p, rb, k, x, y, n, ti, ys]);
        }
        let x = if (m.ty, ntok) == (GgmlType::Q2_0, 1) { self.quant_x8(x, m.k, 1, 1) } else { x };
        launch!(self, f, (gx as u32, gy as u32, 1), bs, 0, [p, rb, k, x, y, n, ti]);
    }

    /// Whether `mm_l1` takes a y row stride (the int8 Q2_0 / MXFP4 GEMMs, gemm8_*).
    fn mm_strided(m: &Mat, ntok: usize) -> bool {
        ntok >= GEMM_MIN && matches!(m.ty, GgmlType::Q2_0 | GgmlType::MXFP4 | GgmlType::IQ2_S)
    }

    /// ntok rows of k floats at x as the int8 GEMMs' input (quant_x8), in self.x8.
    fn quant_x8(&self, x: Ptr, k: usize, ntok: usize, qb: usize) -> Ptr {
        assert!(ntok * k <= self.x8_len, "quant_x8 scratch too small");
        let (y, ki, ti) = (self.x8, k as i32, ntok as i32);
        let qbi = qb as i32;
        launch!(self, self.k.quant_x8, (k.div_ceil(256) as u32, ntok as u32, 1), 64, [x, y, ki, ti, qbi]);
        y
    }

    /// Grouped expert matvec: gathered row j reads the weights at wp[j] + off. The kernel is
    /// picked by rows per expert: tiles share decoded weights only within one expert (the
    /// GEMM re-decodes them per expert a tile straddles; the 8-token tile falls back to one
    /// token at a time), so decode's ~1 row per expert runs one row per grid row. `one`: every
    /// row's weights (one expert, e.g. a dense FFN), which takes the dense GEMM's bigger tile.
    #[allow(clippy::too_many_arguments)]
    fn mm_ids(&self, ty: GgmlType, wp: Ptr, one: Option<Ptr>, off: u64, row_bytes: usize, k: usize, x: Ptr, y: Ptr, n_rows: usize, ntok: usize, per_expert: usize) {
        // One expert (a dense FFN): the dense kernels, whose MTP-verify _t4 take 4 rows per warp.
        // (Not the IQ / Q5_0 experts: no dense kernels, their _ids row kernels take any count.)
        let no_dense_kernel = matches!(ty, GgmlType::IQ2_XXS | GgmlType::IQ2_S | GgmlType::IQ3_S | GgmlType::IQ4_NL | GgmlType::Q5_0);
        if let Some(p) = one.filter(|_| !no_dense_kernel && (per_expert >= GEMM_MIN || (2..=4).contains(&per_expert) && matches!(ty, GgmlType::Q4_K | GgmlType::Q6_K))) {
            return self.mm_l1(&Mat { p: p + off, ty, row_bytes, k, n_rows, had: None }, x, y, ntok, true, n_rows);
        }
        if self.int8_experts && ty == GgmlType::Q4_K && per_expert >= GEMM_MIN && ntok * k <= self.x8_len {
            let x = self.quant_x8(x, k, ntok, 1);
            let (rb, k, n, ti) = (row_bytes as u64, k as i32, n_rows as i32, ntok as i32);
            return launch!(self, self.k.gemm8_q4_k_l1_ids, (n_rows.div_ceil(128) as u32, ntok.div_ceil(GEMM_TI) as u32, 1), 128, G8_SMEM_Q4K_L1_IDS, [wp, off, rb, k, x, y, n, ti]);
        }
        let (f, gx, gy) = match (ty, per_expert) {
            (GgmlType::Q4_K, ..4) => (&self.k.mm_q4_k_ids, n_rows.div_ceil(4), ntok),
            (GgmlType::Q6_K, ..4) => (&self.k.mm_q6_k_ids, n_rows.div_ceil(4), ntok),
            (GgmlType::Q4_K, ..GEMM_MIN) => (&self.k.mm_q4_k_ids_t8, n_rows.div_ceil(4), ntok.div_ceil(8)),
            (GgmlType::Q6_K, ..GEMM_MIN) => (&self.k.mm_q6_k_ids_t8, n_rows.div_ceil(4), ntok.div_ceil(8)),
            (GgmlType::Q4_K, _) => (&self.k.gemm_q4_k_ids, n_rows.div_ceil(128), ntok.div_ceil(GEMM_TI)),
            (GgmlType::Q6_K, _) => (&self.k.gemm_q6_k_ids, n_rows.div_ceil(128), ntok.div_ceil(GEMM_TI)),
            (GgmlType::Q8_0, ..4) => (&self.k.mm_q8_0_ids, n_rows.div_ceil(4), ntok),
            (GgmlType::Q4_0, ..4) => (&self.k.mm_q4_0_ids, n_rows.div_ceil(8), ntok), // Q40R (2) rows per warp
            (GgmlType::Q4_0, ..GEMM_MIN) => (&self.k.mm_q4_0_ids_t8, n_rows.div_ceil(4), ntok.div_ceil(8)),
            (GgmlType::Q4_0, _) => (&self.k.gemm_q4_0_ids, n_rows.div_ceil(128), ntok.div_ceil(GEMM_TI)),
            (GgmlType::Q2_0, ..4) => (&self.k.mm8_q2_0_ids, n_rows.div_ceil(16), ntok), // Q2R (4) rows per warp, int8 x
            (GgmlType::Q2_0, ..GEMM_MIN) => (&self.k.mm_q2_0_ids_t8, n_rows.div_ceil(4), ntok.div_ceil(8)),
            (GgmlType::Q2_0, _) => (&self.k.gemm8_q2_0_ids, n_rows.div_ceil(128), ntok.div_ceil(GEMM_TI)),
            (GgmlType::MXFP4, ..4) => (&self.k.mm_mxfp4_ids_r2, n_rows.div_ceil(8), ntok),
            (GgmlType::Q8_0, _) => (&self.k.mm_q8_0_ids_t8, n_rows.div_ceil(4), ntok.div_ceil(8)),
            (GgmlType::MXFP4, ..GEMM_MIN) => (&self.k.mm_mxfp4_ids_t8, n_rows.div_ceil(4), ntok.div_ceil(8)),
            (GgmlType::MXFP4, _) => (&self.k.gemm8_mxfp4_ids, n_rows.div_ceil(128), ntok.div_ceil(GEMM_TI)),
            (GgmlType::IQ2_XXS, GEMM_MIN..) => (&self.k.gemm8_iq2_xxs_ids, n_rows.div_ceil(128), ntok.div_ceil(GEMM_TI)),
            (GgmlType::IQ2_S, GEMM_MIN..) => (&self.k.gemm8_iq2_s_ids, n_rows.div_ceil(128), ntok.div_ceil(GEMM_TI)),
            (GgmlType::IQ4_NL, GEMM_MIN..) => (&self.k.gemm8_iq4_nl_ids, n_rows.div_ceil(128), ntok.div_ceil(GEMM_TI)),
            (GgmlType::Q5_0, GEMM_MIN..) => (&self.k.gemm8_q5_0_ids, n_rows.div_ceil(128), ntok.div_ceil(GEMM_TI)),
            (GgmlType::IQ2_XXS, _) => (&self.k.mm8_iq2_xxs_ids, n_rows.div_ceil(16), ntok),
            (GgmlType::IQ2_S, _) => (&self.k.mm8_iq2_s_ids, n_rows.div_ceil(16), ntok),
            (GgmlType::IQ3_S, GEMM_MIN..) => (&self.k.gemm8_iq3_s_ids, n_rows.div_ceil(128), ntok.div_ceil(GEMM_TI)),
            (GgmlType::IQ3_S, _) => (&self.k.mm8_iq3_s_ids, n_rows.div_ceil(16), ntok),
            (GgmlType::IQ4_NL, _) => (&self.k.mm8_iq4_nl_ids, n_rows.div_ceil(16), ntok),
            (GgmlType::Q5_0, _) => (&self.k.mm8_q5_0_ids, n_rows.div_ceil(16), ntok),
            (t, _) => unreachable!("checked at load: {t:?}"),
        };
        let g8 = per_expert >= GEMM_MIN && (no_dense_kernel || matches!(ty, GgmlType::Q2_0 | GgmlType::MXFP4));
        let x = if g8 { self.quant_x8(x, k, ntok, g8_kb(ty)) } else if no_dense_kernel || ty == GgmlType::Q2_0 && per_expert < 4 { self.quant_x8(x, k, ntok, 1) } else { x };
        let smem = match (g8, ty) {
            (false, _) => 0,
            (_, GgmlType::IQ2_S) => g8_smem_rw(GEMM_TI, 1, 9, true),
            (_, GgmlType::IQ3_S) => g8_smem_rw(GEMM_TI, 1, 10, false),
            (_, GgmlType::Q5_0) => g8_smem_rw(GEMM_TI, 1, 6, false),
            _ => g8_smem(GEMM_TI, g8_kb(ty), false),
        };
        let (rb, k, n, ti) = (row_bytes as u64, k as i32, n_rows as i32, ntok as i32);
        launch!(self, f, (gx as u32, gy as u32, 1), 128, smem, [wp, off, rb, k, x, y, n, ti]);
    }

    /// Per-head matvec: head h's n_rows rows of m (at h * n_rows) against the k floats at
    /// x + t * x_ts + h * x_hs, into y[t * y_ts + h * y_hs + r].
    #[allow(clippy::too_many_arguments)]
    fn mm_heads(&self, m: &Mat, n_rows: usize, x: Ptr, x_ts: usize, x_hs: usize, y: Ptr, y_ts: usize, y_hs: usize, ntok: usize, heads: usize) {
        let (p, rb, hs, k, nr) = (m.p, m.row_bytes as u64, (n_rows * m.row_bytes) as u64, m.k as i32, n_rows as i32);
        let (xt, xh, yt, yh) = (x_ts as i32, x_hs as i32, y_ts as i32, y_hs as i32);
        if ntok >= GEMM_MIN {
            let f = match m.ty {
                GgmlType::Q4_K => &self.k.gemm_heads_q4_k,
                GgmlType::Q6_K => &self.k.gemm_heads_q6_k,
                GgmlType::Q8_0 => &self.k.gemm_heads_q8_0,
                t => unreachable!("checked at load: {t:?}"),
            };
            let t = ntok as i32;
            launch!(self, f, (n_rows.div_ceil(128) as u32, ntok.div_ceil(GEMM_T) as u32, heads as u32), 256, [p, rb, hs, k, x, xt, xh, y, yt, yh, nr, t]);
            return;
        }
        let f = match m.ty {
            GgmlType::Q4_K => &self.k.mm_heads_q4_k,
            GgmlType::Q6_K => &self.k.mm_heads_q6_k,
            GgmlType::Q8_0 => &self.k.mm_heads_q8_0,
            t => unreachable!("checked at load: {t:?}"),
        };
        launch!(self, f, (n_rows.div_ceil(4) as u32, ntok as u32, heads as u32), 128, [p, rb, hs, k, x, xt, xh, y, yt, yh, nr]);
    }

    /// GLM's absorbed MLA (src/glm.rs) for one ubatch: h (tc normed rows) -> s.q, tc x nh x vd,
    /// the attn_output input. Stores the ubatch's latent cache rows into kc.
    fn mla_attention(&self, a: &DAttn, h: Ptr, tc: usize, ps: &[(usize, usize, usize, usize)], kc: Ptr) -> Ptr {
        let DAttn::Mla { q_a, q_b, kv_a, kv_a_norm, k_b, v_b, gate } = a else { unreachable!() };
        let hp = &self.w.hp;
        let g = hp.glm.as_ref().expect("MLA is GLM");
        let (s, nh, eps, base) = (self.s, hp.n_head, hp.eps, hp.rope_base);
        let (lat, kd, row, vd) = (g.lat, g.nope + g.rope, g.lat + g.rope, g.vd);
        let at = |p: Ptr, floats: usize| p + (floats * F) as u64;
        let tn = tc as u32;
        if let Some((q_a, q_a_norm)) = q_a {
            self.mm(q_a, h, s.o, tc);
            let (o, qn, qal) = (s.o, *q_a_norm, q_a.n_rows as i32);
            launch!(self, self.k.rmsnorm, (tn, 1, 1), 256, [o, o, qn, qal, eps]);
        }
        self.mm(q_b, if q_a.is_some() { s.o } else { h }, s.attn, tc); // tc x nh x [nope | rope]
        self.mm(kv_a, h, s.kvs, tc); // tc x [latent | k_pe]
        let (kvs, kn, lati, rowi, kdi, nhi, rdi) = (s.kvs, *kv_a_norm, lat as i32, row as i32, kd as i32, nh as i32, g.rope as i32);
        launch!(self, self.k.rmsnorm_strided, (tn, 1, 1), 256, [kvs, kvs, kn, lati, rowi, eps]);
        // Absorbed q: [q_nope . k_b[h] (lat) | roped q_pe], row floats per head.
        self.mm_heads(k_b, lat, s.attn, nh * kd, kd, s.q, nh * row, row, tc, nh);
        // The pieces' roping and stores first: attention below overwrites s.attn.
        for &(sq, r0, n, pos) in ps {
            let (pos0, one, half) = (pos as i32, 1i32, (g.rope / 2) as u32);
            let (src, dst) = (at(s.attn, r0 * nh * kd + g.nope), at(s.q, r0 * nh * row + lat));
            launch!(self, self.k.rope_norm, ((n * nh) as u32, 1, 1), half, [dst, rowi, src, kdi, nhi, pos0, base, rdi]);
            let kp = at(s.kvs, r0 * row + lat);
            launch!(self, self.k.rope_norm, (n as u32, 1, 1), half, [kp, rowi, kp, rowi, one, pos0, base, rdi]);
            let pages = &self.seqs[sq].pages;
            let mut p = pos;
            while p < pos + n {
                let m = (KV_PAGE - p % KV_PAGE).min(pos + n - p);
                let slot = pages[p / KV_PAGE] as usize * KV_PAGE + p % KV_PAGE;
                let (kd16, src, cnt) = (kc + (slot * row * H) as u64, at(s.kvs, (r0 + p - pos) * row), (m * row) as i32);
                launch!(self, self.k.store_f16, ((m * row).div_ceil(256) as u32, 1, 1), 256, [kd16, src, cnt]);
                p += m;
            }
        }
        let scale = 1.0 / (kd as f32).sqrt();
        for &(sq, r0, n, pos) in ps {
            let pt = self.pt + (sq * (self.n_ctx / KV_PAGE) * 4) as u64;
            // Decode: split the positions (partials in s.gu, idle during attention).
            let sk = if n <= 4 { (pos + n).div_ceil(ATT_SPLIT).min(self.gu_len / (n * nh * (lat + 2))).max(1) } else { 1 };
            let (q, out, part) = (at(s.q, r0 * nh * row), at(s.attn, r0 * nh * lat), s.gu);
            let (pos0, ni, per, ski, rows) = (pos as i32, n as i32, (pos + n).div_ceil(sk) as i32, sk as i32, (n * nh) as i32);
            if n > 4 {
                launch!(self, self.k.attention_mla_tc, ((n * nh).div_ceil(48) as u32, 1, 1), 384, [q, kc, pt, out, nhi, pos0, ni, scale]);
                continue;
            }
            // More than 20 heads x 32 lanes ran out of launch resources (Ling, 32 heads): split the heads
            // over grid z into the fewest equal groups of at most 16.
            let hg = if nh > 20 { (1..=nh).find(|g| nh % g == 0 && nh / g <= 16).unwrap() } else { 1 };
            launch!(self, self.k.attention_mla, (n as u32, sk as u32, hg as u32), (32 * nh / hg) as u32, [q, kc, pt, out, nhi, pos0, ni, scale, per, part]);
            if sk > 1 {
                launch!(self, self.k.attn_merge, ((n * nh) as u32, 1, 1), lat as u32, [part, out, rows, ski]);
            }
        }
        self.mm_heads(v_b, vd, s.attn, nh * lat, lat, s.q, nh * vd, vd, tc, nh);
        if let Some(gm) = gate {
            // s.o (q_a's) is free again: one gate logit per (token, head).
            self.mm(gm, h, s.o, tc);
            let (q, o, vdi, n) = (s.q, s.o, vd as i32, (tc * nh * vd) as i32);
            launch!(self, self.k.mul_sigmoid_heads, ((tc * nh * vd).div_ceil(256) as u32, 1, 1), 256, [q, o, vdi, n]);
        }
        s.q
    }

    /// y (ntok rows of n_cols) += bias b; no-op for b = 0.
    fn bias(&self, b: Ptr, y: Ptr, n_cols: usize, ntok: usize) {
        if b != 0 {
            let (c, n) = (n_cols as i32, (n_cols * ntok) as i32);
            launch!(self, self.k.add_bias, ((n_cols * ntok).div_ceil(256) as u32, 1, 1), 256, [y, b, c, n]);
        }
    }

    fn htod<T>(&self, dst: Ptr, src: &[T]) {
        unsafe { result::memcpy_htod_sync(dst, src) }.expect("htod");
    }

    fn dtoh(&self, src: Ptr, n: usize) -> Vec<f32> {
        let mut v = vec![0f32; n];
        self.stream.synchronize().expect("sync");
        unsafe { result::memcpy_dtoh_sync(&mut v, src) }.expect("dtoh");
        v
    }

    /// Hybrid CPU/GPU expert compute for decode (default on). Off is batch-invariant: a stream's
    /// tokens do not depend on what else is batched with it.
    pub fn set_hybrid(&mut self, on: bool) {
        self.hybrid = on;
    }

    /// See `int8_experts`.
    pub fn set_int8_experts(&mut self, on: bool) {
        self.int8_experts = on;
    }

    /// Run `experts` of layer `li` on the CPU for their rows of `h` (the span's FFN input, read
    /// back) while the GPU runs the rest, then add their output to the hidden state.
    fn cpu_experts(&self, li: usize, experts: &[usize], by_expert: &[Vec<(usize, f32)>], h: &[f32]) {
        let hp = &self.w.hp;
        let (e, t) = (hp.n_embd, h.len() / hp.n_embd);
        let wl = &self.w.layers[li];
        let m = wl.moe.as_ref().expect("MoE layer");
        let ty = [m.gate.ty, m.up.ty, m.down.ty];
        let down_had = self.w.had.as_ref().and_then(|h| h.folded.get(&m.down.name));
        let jobs: Vec<crate::cpu_moe::ExpertJob> = experts
            .iter()
            .map(|&ex| {
                let mut parts = self.w.expert(wl, ex);
                if let Some((hx, base)) = self.host.as_ref().and_then(|h| Some((h, h.base[li]?))) {
                    // The same parts, from the pinned copy (slot layout).
                    let mut o = base + ex * parts.iter().map(|b| b.len()).sum::<usize>();
                    let all = hx.buf.as_slice().expect("pinned");
                    for p in &mut parts {
                        (*p, o) = (&all[o..o + p.len()], o + p.len());
                    }
                }
                let bias = (parts.len() == 6).then(|| [parts[3], parts[4], parts[5]]);
                crate::cpu_moe::ExpertJob { w: [parts[0], parts[1], parts[2]], ty, bias, rows: by_expert[ex].clone(), down_had }
            })
            .collect();
        let mut buf = self.cpu_out.borrow_mut();
        let out = &mut buf.as_mut_slice().expect("pinned")[..t * e];
        out.fill(0.0);
        crate::cpu_moe::moe(&jobs, h, e, hp.n_ff_exp, self.w.glu(li, false), out);
        // gemma4 norms the MoE output on its own before adding it in.
        // gemma4 and qwen4exp: into the MoE output (normed / combined into the streams after).
        let (x, o, n) = (if self.s.mo != 0 { self.s.mo } else { self.s.x }, self.s.o, (t * e) as i32);
        unsafe { result::memcpy_htod_async(o, &*out, self.stream.cu_stream()) }.expect("htod async");
        launch!(self, self.k.add_inplace, ((t * e).div_ceil(256) as u32, 1, 1), 256, [x, o, n]);
    }

    fn rs_bytes(&self) -> usize {
        (self.slot.len() - self.n_kv_layers) * self.rs_layer * F + self.rs_ple
    }

    /// qwen35 Gated DeltaNet over one ubatch of `tc` rows of h (pieces as in forward_span), each
    /// piece continuing its sequence's conv and ssm state. Returns the ssm_out input (s.attn).
    /// DeltaNet layer `di`'s conv, L2 norms and gated delta rule over `n` projection rows at `dnr`
    /// of sequence `sq` (conv rows at row `r0` of the scratch), output rows to `out`; `persist`:
    /// advance the sequence's state.
    #[allow(clippy::too_many_arguments)]
    fn delta_scan(&self, a: &DAttn, di: usize, sq: usize, dnr: Ptr, r0: usize, n: usize, out: Ptr, persist: bool) {
        let DAttn::Delta { dt, a, conv, .. } = a else { unreachable!() };
        let (hp, s) = (&self.w.hp, self.s);
        let q = hp.qwen35.as_ref().unwrap();
        let (wd, vd) = (dn_width(q), q.nv * q.dk);
        let ch = 2 * q.nk * q.dk + vd;
        let cv = s.dn + (self.max_batch * wd.max(3 * hp.n_head * hp.head_dim) * F) as u64;
        let (wdi, chi, kc, dk, nki, nvi, vdi) = (wd as i32, ch as i32, q.d_conv as i32, q.dk as i32, q.nk as i32, q.nv as i32, vd as i32);
        let (boff, aoff) = ((ch + vd) as i32, (ch + vd + q.nv) as i32);
        let (dt, a, conv, pi) = (*dt, *a, *conv, persist as i32);
        let cst = self.rs[sq] + (di * self.rs_layer * F) as u64;
        let sst = cst + ((q.d_conv - 1) * ch * F) as u64;
        let c = cv + (r0 * ch * F) as u64;
        let (ni, rep, kda) = (n as i32, if q.grouped { (q.nv / q.nk) as i32 } else { 0 }, q.kda);
        if n >= 5 {
            // Prefill: one thread per (token, channel), then the state shift (bit-identical).
            launch!(self, self.k.ssm_conv_t, (ch.div_ceil(256) as u32, n as u32, 1), 256, [c, dnr, wdi, cst, conv, chi, kc]);
            if persist {
                launch!(self, self.k.ssm_conv_state, (ch.div_ceil(256) as u32, 1, 1), 256, [dnr, wdi, cst, chi, ni, kc]);
            }
        } else {
            launch!(self, self.k.ssm_conv, (ch.div_ceil(256) as u32, 1, 1), 256, [c, dnr, wdi, cst, conv, chi, ni, kc, pi]);
        }
        let (qk_heads, l2eps) = ((2 * q.nk) as i32, hp.eps);
        launch!(self, self.k.l2norm_heads, ((n * 2 * q.nk) as u32, 1, 1), q.dk as u32, [c, chi, qk_heads, dk, l2eps]);
        // Prefill chunks and MTP verify rows take the shared-memory kernel (bit-identical); decode
        // keeps the register one (faster below 5 rows).
        if n >= 5 {
            let smem = 2 * 8 * (if kda != 0.0 { 3 } else { 2 } * 160 + 64 + 4) * F;
            launch!(self, self.k.gated_delta_t, (2, q.nv as u32, 1), 128, smem, [c, chi, dnr, wdi, boff, aoff, dt, a, sst, out, vdi, nki, nvi, ni, rep, pi, kda]);
        } else {
            launch!(self, self.k.gated_delta, ((q.dk / 32) as u32, q.nv as u32, 1), 128, [c, chi, dnr, wdi, boff, aoff, dt, a, sst, out, vdi, nki, nvi, ni, rep, pi, kda]);
        }
    }

    fn delta_net(&self, a: &DAttn, di: usize, h: Ptr, tc: usize, ps: &[(usize, usize, usize, usize)]) -> Ptr {
        let DAttn::Delta { w, norm, .. } = a else { unreachable!() };
        let (hp, s) = (&self.w.hp, self.s);
        let q = hp.qwen35.as_ref().unwrap();
        let (wd, vd) = (dn_width(q), q.nv * q.dk);
        let ch = 2 * q.nk * q.dk + vd;
        if let [w] = &w[..] {
            self.mm(w, h, s.dn, tc);
        } else {
            let mut col = 0;
            for w in w {
                if tc == 1 {
                    self.mm(w, h, s.dn + (col * F) as u64, 1);
                } else if Self::mm_strided(w, tc) {
                    self.mm_l1(w, h, s.dn + (col * F) as u64, tc, false, wd);
                } else {
                    // s.gu (FFN scratch) is free during attention.
                    let (gu, dst, wdi, n) = (s.gu, s.dn + (col * F) as u64, wd as i32, w.n_rows as i32);
                    self.mm(w, h, gu, tc);
                    launch!(self, self.k.copy_cols, (tc as u32, 1, 1), 256, [dst, wdi, gu, n]);
                }
                col += w.n_rows;
            }
        }
        if self.verifying {
            // MTP verify: keep the projections to replay the accepted rows (`accept`).
            assert!(tc <= SPEC_ROWS, "verify: at most {SPEC_ROWS} rows");
            let dst = self.stash + (di * SPEC_ROWS * wd * F) as u64;
            unsafe { result::memcpy_dtod_async(dst, s.dn, tc * wd * F, self.stream.cu_stream()) }.expect("dtod");
        }
        for &(sq, r0, n, _) in ps {
            let (dnr, out) = (s.dn + (r0 * wd * F) as u64, s.attn + (r0 * vd * F) as u64);
            self.delta_scan(a, di, sq, dnr, r0, n, out, !self.verifying);
        }
        let (wdi, dk, eps, nvi, sig) = (wd as i32, q.dk as i32, hp.eps, q.nv as i32, q.sigmoid_gate as i32);
        let norm = *norm;
        let (attn, z) = (s.attn, s.dn + (ch * F) as u64);
        launch!(self, self.k.gated_rmsnorm, ((tc * q.nv) as u32, 1, 1), q.dk as u32, [attn, z, wdi, norm, nvi, dk, eps, sig]);
        s.attn
    }

    /// qwen4exp hyper-connection mix of `tc` tokens' streams at x (gamma `norm`): the block input
    /// to h and, unless `inj` is 0 (the head mix has none), the inject weights (tc x HC) to inj.
    /// `inj_w`: split builds' separate inject rows, written straight to `inj` (hc_lo then scales them).
    #[allow(clippy::too_many_arguments)]
    fn hc_mix(&self, norm: Ptr, down: &Mat, inj_w: Option<&Mat>, up: &Mat, x: Ptr, h: Ptr, inj: Ptr, tc: usize) {
        let (e, s) = (self.w.hp.n_embd, self.s);
        let (xn, li, lo, g, ei, eps) = (s.hc_xn, s.hc_li, s.hc_lo, s.hc_g, e as i32, self.w.hp.eps);
        launch!(self, self.k.rmsnorm_hc, ((tc * HC) as u32, 1, 1), 256, [xn, x, norm, ei, eps]);
        self.mm(down, xn, li, tc);
        if let Some(w) = inj_w {
            self.mm(w, xn, inj, tc);
        }
        let (ld, low, split) = (down.n_rows as i32, up.k as i32, inj_w.is_some() as i32);
        launch!(self, self.k.hc_lo, (tc as u32, 1, 1), 256, [lo, inj, li, ld, low, split]);
        self.mm(up, lo, g, tc);
        launch!(self, self.k.hc_gate, (e.div_ceil(256) as u32, tc as u32, 1), 256, [h, xn, g, ei]);
    }

    /// x[t][s] += 2 sigmoid(inj[t][s]) o[t] over `tc` tokens' streams.
    fn hc_combine(&self, x: Ptr, o: Ptr, inj: Ptr, tc: usize) {
        let e = self.w.hp.n_embd;
        let ei = e as i32;
        launch!(self, self.k.hc_combine, (e.div_ceil(256) as u32, (tc * HC) as u32, 1), 256, [x, o, inj, ei]);
    }

    /// The engram on one ubatch's streams at x, `emb` its gathered table rows on the host
    /// (tc x key.k); conv history per piece's sequence, at the end of its `rs`.
    fn ple(&self, p: &DPle, x: Ptr, emb: &[f32], tc: usize, ps: &[(usize, usize, usize, usize)]) {
        let (e, s) = (self.w.hp.n_embd, self.s);
        let (ei, eps, ch) = (e as i32, self.w.hp.eps, HC * e);
        let rows = ((tc * HC) as u32, 1, 1);
        self.htod(s.ple_emb, emb);
        let (k, q, v, gt, nrm) = (s.ple_k, s.hc_xn, s.ple_v, s.ple_gt, s.hc_g);
        self.mm(&p.key, s.ple_emb, k, tc);
        let (nk, nq, nc) = (p.norm_key, p.norm_query, p.norm_conv);
        launch!(self, self.k.rmsnorm_hc, rows, 256, [k, k, nk, ei, eps]);
        launch!(self, self.k.rmsnorm_hc, rows, 256, [q, x, nq, ei, eps]);
        self.mm(&p.value, s.ple_emb, v, tc);
        launch!(self, self.k.ple_gate, rows, 256, [gt, k, q, v, ei]);
        launch!(self, self.k.rmsnorm_hc, rows, 256, [nrm, gt, nc, ei, eps]);
        let (chi, kern, dil, hist) = (ch as i32, p.kern as i32, p.dil as i32, ((p.kern - 1) * p.dil) as i32);
        let conv = p.conv;
        for &(sq, r0, n, _) in ps {
            let st = self.rs[sq] + (self.rs_bytes() - self.rs_ple) as u64;
            let (xr, gr, nr, ni) = (x + (r0 * ch * F) as u64, gt + (r0 * ch * F) as u64, nrm + (r0 * ch * F) as u64, n as i32);
            launch!(self, self.k.ple_conv, (ch.div_ceil(256) as u32, n as u32, 1), 256, [xr, gr, nr, st, conv, chi, kern, dil]);
            if self.verifying {
                // Verify: history unchanged; `accept` rolls it over the accepted rows.
                assert!(n <= SPEC_ROWS, "verify: at most {SPEC_ROWS} rows");
                unsafe { result::memcpy_dtod_async(self.ple_stash, nr, n * ch * F, self.stream.cu_stream()) }.expect("dtod");
            } else {
                launch!(self, self.k.ple_conv_state, (ch.div_ceil(256) as u32, 1, 1), 256, [st, nr, chi, ni, hist]);
            }
        }
    }

    /// Serve up to `n` sequences at once (`Engine::n_seq`); drops every cached sequence.
    pub fn set_n_seq(&mut self, n: usize) {
        assert!((1..=MAX_SEQ).contains(&n), "1..={MAX_SEQ} sequences");
        for s in 0..self.seqs.len() {
            self.select(s);
            self.truncate(0);
        }
        self.seqs.resize_with(n, SeqKv::default);
        while !self.rs.is_empty() && self.rs.len() < n {
            let b = self.stream.alloc_zeros::<u8>(self.rs_bytes()).expect("recurrent state for this --parallel does not fit in VRAM; lower --parallel or --cache-mib");
            self.rs.push(b.device_ptr(&self.stream).0);
            self._bufs.push(b);
        }
        while self.ring.as_ref().is_some_and(|r| r.bufs.len() < n) {
            let r = self.ring.as_mut().unwrap();
            let b = self.stream.alloc_zeros::<u8>(r.seq_bytes()).expect("KV rings for this --parallel do not fit in VRAM; lower --parallel or --cache-mib");
            r.bufs.push(b.device_ptr(&self.stream).0);
            self._bufs.push(b);
        }
        self.cur = 0;
    }

    /// Route each token to its top `n` experts (renormalized over those) instead of the model's
    /// own count; 1..=that count, since the expert buffers were sized for it.
    pub fn set_n_expert_used(&mut self, n: usize) -> Result<(), String> {
        let arch = self.w.g.str("general.architecture").unwrap_or("");
        let max = self.w.g.u64(&format!("{arch}.expert_used_count")).unwrap_or(0) as usize;
        if !(1..=max).contains(&n) {
            return Err(format!("--moeexperts must be 1..={max}"));
        }
        self.w.hp.n_expert_used = n;
        Ok(())
    }

    /// Give sequence `seq` pages for `n` more positions and upload its page table.
    /// Panics if its context or the shared pool would overflow.
    /// Map pages for positions up to `end`.
    fn grow(&mut self, seq: usize, end: usize) {
        let sq = &mut self.seqs[seq];
        assert!(end <= self.n_ctx, "context overflow: {end} > {}", self.n_ctx);
        let need = end.div_ceil(KV_PAGE);
        if need > sq.pages.len() {
            while sq.pages.len() < need {
                sq.pages.push(self.free_pages.pop().expect("KV page pool exhausted"));
            }
            let row = self.pt + (seq * (self.n_ctx / KV_PAGE) * 4) as u64;
            self.stream.synchronize().expect("sync"); // the previous pass may still read the table
            let pages = sq.pages.clone();
            self.htod(row, &pages);
        }
    }

    /// Run up to `span` tokens layer by layer: attention in ubatches of `max_batch`, then the
    /// MoE of the whole span in expert waves, so each expert is uploaded at most once per layer
    /// (a 4096-token prefill moves the experts once, not once per ubatch). Returns the logits of
    /// every token, or of each segment's last.
    ///
    /// The span is segments (sequence, tokens), each continuing its own sequence: projections,
    /// routing and experts run over all their tokens together; RoPE, the KV store and attention
    /// run per segment, through its sequence's page table.
    ///
    /// `mtp`: run the MTP layer instead, row k of the (one) segment pairing its token with
    /// `mtp[k]`, the normed final row (h) before it; positions continue `mtp_past`.
    fn forward_span(&mut self, segs: &[(usize, &[u32])], all_logits: bool, mtp: Option<&[f32]>) -> Vec<f32> {
        let past = |q: &SeqKv| if mtp.is_some() { q.mtp_past } else { q.n_past };
        for &(sq, toks) in segs {
            self.grow(sq, past(&self.seqs[sq]) + toks.len());
        }
        let tokens: Vec<u32> = segs.iter().flat_map(|s| s.1.iter().copied()).collect();
        let hp = &self.w.hp;
        let (e, nh, ff, kk) = (hp.n_embd, hp.n_head, hp.n_ff_exp, hp.n_expert_used);
        let (kvm, t, b) = (self.kv_row, tokens.len(), self.max_batch);
        // Per ubatch: its pieces of segments, (sequence, first row in the ubatch, rows, position).
        let mut pieces: Vec<Vec<(usize, usize, usize, usize)>> = vec![];
        let (mut row, mut c0) = (0, 0);
        for &(sq, toks) in segs {
            let mut done = 0;
            while done < toks.len() {
                if row == 0 || row - c0 == b {
                    c0 = row;
                    pieces.push(vec![]);
                }
                let n = (toks.len() - done).min(b - (row - c0));
                pieces.last_mut().unwrap().push((sq, row - c0, n, past(&self.seqs[sq]) + done));
                (row, done) = (row + n, done + n);
            }
        }
        let s = self.s;
        let nv = hp.n_vocab;
        let n_expert = hp.n_expert;
        let chunks: Vec<(usize, usize)> = (0..t).step_by(b).map(|c0| (c0, b.min(t - c0))).collect();
        let at = |p: Ptr, c0: usize, width: usize| p + (c0 * width * F) as u64;

        let mut xe = vec![0f32; t * e];
        xe.par_chunks_exact_mut(e).zip(&tokens[..]).for_each(|(row, &tok)| {
            dequant_row(self.w.tok_embd.ty, self.w.g.row(&self.w.tok_embd, tok as usize), row);
            if let Some(h) = self.w.had.as_ref().and_then(|h| h.inv_embd.as_ref()) {
                h.inv(row);
            }
        });
        if hp.gemma.is_some() {
            let sc = (e as f32).sqrt();
            xe.iter_mut().for_each(|v| *v *= sc);
        }
        if hp.glimmer.is_some() {
            // Muse Glimmer: an unweighted RMSNorm of the embedding.
            for row in xe.chunks_exact_mut(e) {
                let sc = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / e as f32 + hp.eps).sqrt();
                row.iter_mut().for_each(|v| *v *= sc);
            }
        }
        let (ei, eps) = (e as i32, hp.eps);
        if let (Some(h), Some(m)) = (mtp, &self.mtp) {
            // Rows [emb | h] in s.gu (free until the FFN), each half normed in place, projected.
            assert!(t <= b && h.len() == t * e, "mtp_forward: one ubatch, an h row per token");
            let cat: Vec<f32> = xe.chunks_exact(e).zip(h.chunks_exact(e)).flat_map(|(a, b)| a.iter().chain(b).copied()).collect();
            self.htod(s.gu, &cat);
            let (g, gh, (en, hn), e2) = (s.gu, s.gu + (e * F) as u64, (m.enorm, m.hnorm), 2 * ei);
            launch!(self, self.k.rmsnorm_strided, (t as u32, 1, 1), 256, [g, g, en, ei, e2, eps]);
            launch!(self, self.k.rmsnorm_strided, (t as u32, 1, 1), 256, [gh, gh, hn, ei, e2, eps]);
            self.mm(&m.eh, s.gu, s.x, t);
        } else if self.out_hc.is_some() {
            // qwen4exp: HC streams per token, each starting as the embedding (copied on the GPU
            // from s.h, free until the first mix).
            self.htod(s.h, &xe);
            for j in 0..HC {
                let (d, dw, src) = (s.x + (j * e * F) as u64, (HC * e) as i32, s.h);
                launch!(self, self.k.copy_cols, (t as u32, 1, 1), 256, [d, dw, src, ei]);
            }
        } else {
            self.htod(s.x, &xe);
        }
        // qwen4exp: the residual row width; the engram's table rows of every token, gathered on
        // the host (n-grams over each sequence's earlier tokens).
        let xw = if self.out_hc.is_some() { HC * e } else { e };
        let ple_emb: Vec<f32> = match (&self.w.ple, &self.ple) {
            (Some(wp), Some(dp)) => {
                let mut ids = vec![];
                for &(sq, toks) in segs {
                    let all = [&self.seqs[sq].toks[..], toks].concat();
                    for p in all.len() - toks.len()..all.len() {
                        ids.extend(wp.hash.rows(&all, p));
                    }
                }
                // In parallel: the table is mmapped on NVMe, so rows are page faults that overlap
                // (serial, a 3289-token prompt waited ~11 s on them).
                let mut v = vec![0f32; ids.len() * dp.dh];
                v.par_chunks_mut(dp.dh).zip(ids.par_iter()).for_each(|(o, &r)| dequant_row(wp.table.ty, self.w.g.row(&wp.table, r), o));
                v
            }
            _ => vec![],
        };

        let gated = hp.qwen35.is_some();
        let pt_row = |sq: usize| self.pt + (sq * (self.n_ctx / KV_PAGE) * 4) as u64;
        let n_main = self.w.layers.len();
        let mut pre_up = (usize::MAX, 0); // (layer, its ring blocks already uploading)
        for (li, l) in self.layers.iter().enumerate().skip(if mtp.is_some() { n_main } else { 0 }).take(if mtp.is_some() { 1 } else { n_main }) {
            let (hd, nkv) = (l.hd, l.nkv);
            let kvd = nkv * hd;
            let (nhi, nkvi, hdi) = (nh as i32, nkv as i32, hd as i32);
            let (base, fr, nrot) = l.rope;
            let scale = if hp.gemma.is_some() { 1.0 } else { 1.0 / (hd as f32).sqrt() };
            let kc = self.kv + (self.slot[li] * kv_arrays(hp) * self.n_ctx * self.kvt.row_bytes(kvm)) as u64;
            let vc = kc + (self.n_ctx * self.kvt.row_bytes(kvm)) as u64;
            if l.hc.is_some() {
                // The shared expert (per ubatch) and the experts sum into s.mo, combined into the
                // streams after the experts.
                unsafe { result::memset_d8_async(s.mo, 0, t * e * F, self.stream.cu_stream()) }.expect("memset");
            }
            // --- attention, per ubatch; leaves each ubatch's normed FFN input in s.h ---
            let mut sels = vec![];
            let mut pred: Vec<usize> = vec![];
            let mut hrows: Vec<f32> = vec![];
            let mut cpu_ex: Vec<usize> = vec![];
            // Route a ubatch whose logits were copied into rl_host half `hb` (see below).
            let hn = (self.max_batch + 1) * n_expert;
            let mut route = |(hb, tc, predict): (usize, usize, bool)| {
                self.rl_ready[hb].synchronize().expect("sync");
                let buf = self.rl_host.borrow();
                let rl = &buf.as_slice().expect("pinned")[hb * hn..];
                let r = self.w.route(li, &rl[..tc * n_expert]);
                if predict {
                    pred = self.w.route(li + 1, &rl[tc * n_expert..][..n_expert]).pop().unwrap().iter().take(PREFETCH_TOP).map(|p| p.0).collect();
                }
                sels.push(r);
            };
            let mut pending = None;
            // Hybrid decode reads h back with the logits; ehad transforms h after routing.
            let early_h = l.router.is_some() && n_expert > 1 && self.hybrid && t <= self.cache_max && l.ehad.is_none();
            for (ui, (&(c0, tc), ps)) in chunks.iter().zip(&pieces).enumerate() {
                let (x, h, o) = (at(s.x, c0, xw), at(s.h, c0, e), s.o);
                let tn = tc as u32;
                let (ks, vs) = (s.kvs, s.kvs + (tc * kvd * F) as u64);
                if let Some(p) = self.ple.as_ref().filter(|p| p.layer == li) {
                    self.ple(p, x, &ple_emb[c0 * p.key.k..(c0 + tc) * p.key.k], tc, ps);
                }
                let wn = l.attn_norm;
                match &l.hc {
                    Some([d, u, ..]) => self.hc_mix(wn, d, l.hc_inject.as_ref().map(|i| &i[0]), u, x, h, s.inj_a, tc),
                    None => launch!(self, self.k.rmsnorm, (tn, 1, 1), 256, [h, x, wn, ei, eps]),
                }
                let wo_in = if let DAttn::Delta { .. } = &l.attn {
                    self.delta_net(&l.attn, self.slot[li], h, tc, ps)
                } else if let DAttn::Gqa { wq, wk, wv } = &l.attn {
                let gate = s.dn + (tc * 2 * nh * hd * F) as u64;
                // attn_q rows are per head [q | gate] when gated: split, gate the output after attention.
                self.mm_many(&[(wq, if gated { s.dn } else { s.q }), (wk, ks), (wv, vs)], h, tc);
                if gated {
                    let (q, dn, hdi) = (s.q, s.dn, hd as i32);
                    launch!(self, self.k.split_qgate, ((tc * nh) as u32, 1, 1), hd as u32, [q, gate, dn, hdi]);
                }
                if let Some(wg) = &l.attn_gate {
                    self.mm(wg, h, s.dn, tc);
                }
                self.bias(l.bias[0], s.q, nh * hd, tc);
                self.bias(l.bias[1], ks, kvd, tc);
                self.bias(l.bias[2], vs, kvd, tc);
                let qsa = self.qsa.as_ref().zip(l.idx.as_ref());
                if let Some((qs, (iq, ik, _, _))) = qsa {
                    self.mm(iq, h, qs.q, tc);
                    self.mm(ik, h, qs.k, tc);
                }
                for &(sq, r0, tc, pos) in ps {
                  let pages = &self.seqs[sq].pages;
                  let (kc, vc, pt, ring) = match &self.ring {
                      Some(r) if r.layer[li] => {
                          let kc = r.bufs[sq] + (self.slot[li] * 2 * r.layer_bytes()) as u64;
                          (kc, kc + r.layer_bytes() as u64, r.pt, r.pages)
                      }
                      _ => (kc, vc, pt_row(sq), 0),
                  };
                  let (q, attn, ks, vs) = (at(s.q, r0, nh * hd), at(s.attn, r0, nh * hd), at(ks, r0, kvd), at(vs, r0, kvd));
                  let (pos0, tn, ti) = (pos as i32, tc as u32, tc as i32);
                  let (qn, kn, ms) = (l.q_norm, l.k_norm, self.rope_mscale);
                  // Muse Glimmer ropes NORM style (interleaved pairs): norm here, rope after.
                  let qk_rot = if hp.glimmer.is_some() { 0 } else { nrot };
                  launch!(self, self.k.qk_norm_rope, (tn * nh as u32, 1, 1), hd as u32, [q, qn, nhi, hdi, pos0, eps, base, fr, ms, qk_rot]);
                  launch!(self, self.k.qk_norm_rope, (tn * nkv as u32, 1, 1), hd as u32, [ks, kn, nkvi, hdi, pos0, eps, base, fr, ms, qk_rot]);
                  if qk_rot != nrot {
                      launch!(self, self.k.rope_norm, (tn * nh as u32, 1, 1), (nrot / 2) as u32, [q, hdi, q, hdi, nhi, pos0, base, nrot]);
                      launch!(self, self.k.rope_norm, (tn * nkv as u32, 1, 1), (nrot / 2) as u32, [ks, hdi, ks, hdi, nkvi, pos0, base, nrot]);
                  }
                  if l.v_norm != 0 {
                      let (vn, z, zr) = (l.v_norm, 0u64, 0i32);
                      launch!(self, self.k.qk_norm_rope, (tn * nkv as u32, 1, 1), hd as u32, [vs, vn, nkvi, hdi, pos0, eps, base, z, ms, zr]);
                  }
                  // Store K and V, one launch per page the rows land in.
                  let mut p = pos;
                  while p < pos + tc {
                      let n = (KV_PAGE - p % KV_PAGE).min(pos + tc - p);
                      let page = if ring > 0 { p / KV_PAGE % ring } else { pages[p / KV_PAGE] as usize };
                      let slot = page * KV_PAGE + p % KV_PAGE;
                      let rb = self.kvt.row_bytes(kvd);
                      let (kd, vd) = (kc + (slot * rb) as u64, vc + (slot * rb) as u64);
                      let (ksp, vsp) = (at(ks, p - pos, kvd), at(vs, p - pos, kvd));
                      let g = ((n * kvd).div_ceil(256) as u32, 1, 1);
                      if self.kvt == KvType::F16 {
                          let nkv_t = (n * kvd) as i32;
                          launch!(self, self.k.store_f16, g, 256, [kd, ksp, nkv_t]);
                          launch!(self, self.k.store_f16, g, 256, [vd, vsp, nkv_t]);
                      } else {
                          let f = if self.kvt == KvType::Q8 { &self.k.store_q8 } else { &self.k.store_q4 };
                          let (ni, kvdi) = (n as i32, kvd as i32);
                          launch!(self, *f, g, 256, [kd, ksp, ni, kvdi]);
                          launch!(self, *f, g, 256, [vd, vsp, ni, kvdi]);
                      }
                      p += n;
                  }
                  // QSA: index this piece's keys, then past the dense limit mask each row's blocks.
                  let (mut selp, mut selw) = (0u64, 0i32);
                  if let Some((qs, (_, _, qn, kn))) = qsa {
                      let (d, kp, nih, qn, kn) = (qs.p.dim, qs.p.kpool, qs.p.heads, *qn, *kn);
                      let c = qs.cache + (self.slot[li] * self.n_ctx * 4 * d) as u64;
                      let (kr, qr, di, hi) = (at(qs.k, r0, d), at(qs.q, r0, nih * d), d as i32, nih as i32);
                      launch!(self, self.k.qsa_store, (tn, 1, 1), d as u32, [c, kr, pt, pos0, di]);
                      // Blocks whose last position is in this piece.
                      let (b0, b1) = (pos.saturating_sub(kp - 1).div_ceil(kp), (pos + tc) / kp);
                      if b1 > b0 {
                          let b0i = b0 as i32;
                          launch!(self, self.k.qsa_pool, ((b1 - b0) as u32, 1, 1), d as u32, [c, kn, pt, b0i, di, eps, base, fr, ms, nrot]);
                      }
                      launch!(self, self.k.qk_norm_rope, (tn * nih as u32, 1, 1), d as u32, [qr, qn, hi, di, pos0, eps, base, fr, ms, nrot]);
                      if b1 > qs.p.top {
                          let (w, top, isc) = (self.n_ctx / kp, qs.p.top as i32, 1.0 / (d as f32).sqrt());
                          let wi = w as i32;
                          for c0 in (0..tc).step_by(QSA_ROWS) {
                              let n = QSA_ROWS.min(tc - c0);
                              let (qc, p0, sc, sl) = (at(qr, c0, nih * d), (pos + c0) as i32, qs.score, qs.sel + (c0 * w) as u64);
                              launch!(self, self.k.qsa_score, (((pos + c0 + n) / kp).div_ceil(8) as u32, n as u32, 1), 256, [sc, qc, c, pt, p0, hi, di, wi, isc]);
                              launch!(self, self.k.qsa_select, (n as u32, 1, 1), 256, [sl, sc, p0, wi, top]);
                          }
                          (selp, selw) = (qs.sel, wi);
                      }
                  }
                  let gq = nh / nkv;
                  // ponytail: dec kernels take gq <= 8; wider GQA (Flash-Next, 12) decodes on the tc
                  // (prefill) path. A dec variant for gq 12 if Flash-Next attention decode shows up hot.
                  let small = tc <= 4 && gq <= 8;
                  // Tensor cores (prefill) and the dec kernels (decode), hd 64/128/256/512 with sinks
                  // and window.
                  let tc_ok = !small && matches!(hd, 64 | 128 | 256 | 512) && gq <= 64;
                  let dec_ok = small && (matches!(hd, 64 | 128 | 256) || hd == 512 && !self.k.small_smem) && gq <= 8;
                  assert!(selp == 0 || tc_ok || dec_ok, "QSA needs the tc / dec attention kernels");
                  if tc_ok || dec_ok {
                    // Decode (<= 4 tokens): attention_dec, one row per warp. Prefill: tensor-core
                    // attention_tc. Both split the positions when blocks are few, partials in s.gu
                    // (idle during attention).
                    let cap = self.gu_len / (tc * nh * (hd + 2));
                    let ak = &self.k.att[self.kvt as usize];
                    let hi = match hd {
                        64 => 0,
                        128 => 1,
                        256 => 2,
                        _ => 3,
                    };
                    let tci = if hi == 2 && l.hc.is_some() { 4 } else { hi };
                    let (tcf, decf) = (&ak.tc[tci], &ak.dec[hi]);
                    // A block holds 8 (64) / gq whole tokens; leftover rows idle when gq doesn't divide.
                    let (f, gy, bs) = if small { (decf, tc.div_ceil(8 / gq), 256) }
                        else { (tcf, tc.div_ceil(64 / gq), 128) };
                    let smem = if small { att_dec_smem(hd) } else { 0 };
                    // attention_tc512 splits the output columns over 2 blocks per KV head.
                    let gx = if !small && hd == 512 { 2 * nkv } else { nkv };
                    // Fill the GPU: split positions until ~240 blocks (decode: every ATT_SPLIT).
                    let want = if small { usize::MAX } else { (240 / (gx * gy)).max(1) };
                    // A windowed block sees at most window + its 64 rows' positions.
                    let vis = if l.window > 0 { (pos + tc).min(l.window as usize + 64) } else { pos + tc };
                    let sk = vis.div_ceil(if small { ATT_SPLIT } else { 512 }).min(want).min(cap).max(1);
                    let (part, ski, sinks, win) = (s.gu, sk as i32, l.sinks, l.window);
                    launch!(self, *f, (gx as u32, gy as u32, sk as u32), bs, smem, [q, kc, vc, pt, attn, nhi, nkvi, pos0, ti, scale, part, sinks, win, selp, selw]);
                    if sk > 1 {
                        let rows = (tc * nh) as i32;
                        launch!(self, self.k.attn_merge, ((tc * nh) as u32, 1, 1), hd as u32, [part, attn, rows, ski]);
                    }
                  } else {
                    let (sinks, win) = (l.sinks, l.window);
                    let f = &self.k.att[self.kvt as usize].gen;
                    launch!(self, *f, (nh as u32, tn, 1), 32 * 8, [q, kc, vc, pt, attn, nhi, nkvi, hdi, pos0, scale, sinks, win]);
                  }
                }
                if gated || l.attn_gate.is_some() {
                    let (attn, n, gate) = (s.attn, (tc * nh * hd) as i32, if gated { gate } else { s.dn });
                    launch!(self, self.k.mul_sigmoid, ((tc * nh * hd).div_ceil(256) as u32, 1, 1), 256, [attn, gate, n]);
                }
                s.attn
                } else {
                    self.mla_attention(&l.attn, h, tc, ps, kc)
                };
                self.mm(&l.wo, wo_in, o, tc);
                self.bias(l.bias[3], o, e, tc);
                if let Some(g) = &l.gemma {
                    let (wn, pe) = (g.post_attn, g.post_eps);
                    launch!(self, self.k.rmsnorm, (tn, 1, 1), 256, [o, o, wn, ei, pe]);
                }
                let n = (tc * e) as i32;
                let wn = l.ffn_norm;
                match &l.hc {
                    Some([_, _, d, u]) => {
                        self.hc_combine(x, o, s.inj_a, tc);
                        self.hc_mix(wn, d, l.hc_inject.as_ref().map(|i| &i[1]), u, x, h, at(s.inj_f, c0, HC), tc);
                    }
                    None => {
                        launch!(self, self.k.add_inplace, ((tc * e).div_ceil(256) as u32, 1, 1), 256, [x, o, n]);
                        launch!(self, self.k.rmsnorm, (tn, 1, 1), 256, [h, x, wn, ei, eps]);
                    }
                }
                if let (Some(g), Some((gu, down))) = (&l.gemma, &l.ffn) {
                    // gemma4's dense MLP runs beside the MoE on its own norm; both are normed and
                    // summed after the experts (end of the layer).
                    let (mi, wn, sgu, act, ffi, ti) = (s.attn, g.mlp_norm, s.gu, s.act, (gu.n_rows / 2) as i32, tc as i32);
                    launch!(self, self.k.rmsnorm, (tn, 1, 1), 256, [mi, x, wn, ei, eps]);
                    self.mm(gu, mi, sgu, tc);
                    launch!(self, self.k.geglu, ((tc * gu.n_rows / 2).div_ceil(256) as u32, 1, 1), 256, [act, sgu, ffi, ti]);
                    let ml = at(s.ml, c0, e);
                    self.mm(down, act, ml, tc);
                    let wn = g.post_mlp;
                    launch!(self, self.k.rmsnorm, (tn, 1, 1), 256, [ml, ml, wn, ei, eps]);
                }
                // Dense FFN or shared expert, straight into the residual.
                let shared = |gu: &Mat, down: &Mat| {
                    let (sgu, act, ffi, ti) = (s.gu, s.act, (gu.n_rows / 2) as i32, tc as i32);
                    self.mm(gu, h, sgu, tc);
                    if let crate::qwen3moe::Glu::Clamp(lim) = self.w.glu(li, true) {
                        launch!(self, self.k.swiglu_clamp, ((tc * gu.n_rows / 2).div_ceil(256) as u32, 1, 1), 256, [act, sgu, ffi, ti, lim]);
                    } else {
                        launch!(self, self.k.swiglu, ((tc * gu.n_rows / 2).div_ceil(256) as u32, 1, 1), 256, [act, sgu, ffi, ti]);
                    }
                    self.mm(down, act, o, tc);
                    if l.shared_gate != 0 {
                        let (sg, h) = (l.shared_gate, h);
                        launch!(self, self.k.sigmoid_dot_scale, (tn, 1, 1), 256, [o, h, sg, ei]);
                    }
                    let dst = if l.hc.is_some() { at(s.mo, c0, e) } else { x };
                    launch!(self, self.k.add_inplace, ((tc * e).div_ceil(256) as u32, 1, 1), 256, [dst, o, n]);
                };
                // Decode: also predict layer li+1's experts, its router on this post-attention x
                // (top-8 recall ~84%). Read back with the router logits; prefetched below.
                let next = self.layers.get(li + 1).and_then(|n| n.router.as_ref().map(|r| (n, r)));
                // ponytail: not for hyper-connections (the next mix, not one norm, makes its input).
                // Nor as NVMe readahead of an unpinned next layer (MADV_WILLNEED): bimodal at a 20G
                // fence (+12% / -14%), mispredicted reads evict useful page cache.
                let predict = t == 1 && next.is_some() && l.hc.is_none();
                // A router on h (not x) does not wait for the shared expert: it runs after the
                // logits' readback, while the host routes (same sums).
                let late = l.router.is_some() && n_expert > 1 && l.router_norm == 0 && !predict;
                if let (None, Some((gu, down)), false) = (&l.gemma, &l.ffn, late) {
                    shared(gu, down);
                }
                let Some(router) = &l.router else { continue };
                if n_expert == 1 {
                    continue; // a dense FFN: routed below without the router or its readback
                }
                if l.router_norm != 0 {
                    let wn = l.router_norm;
                    launch!(self, self.k.rmsnorm, (tn, 1, 1), 256, [o, x, wn, ei, eps]);
                    self.mm(router, o, s.rl, tc);
                } else {
                    self.mm(router, h, s.rl, tc);
                }
                self.bias(l.bias[4], s.rl, n_expert, tc);
                if let (true, Some((nl, nr))) = (predict, next) {
                    let wn = if nl.router_norm != 0 { nl.router_norm } else { nl.ffn_norm };
                    let (o, rl2) = (s.o, s.rl + (n_expert * F) as u64);
                    launch!(self, self.k.rmsnorm, (1, 1, 1), 256, [o, x, wn, ei, eps]);
                    self.mm(nr, o, rl2, 1);
                    self.bias(nl.bias[4], rl2, n_expert, 1);
                }
                // Copy the logits out async; route the previous ubatch while this one computes.
                let hb = ui % 2;
                let nr = (tc + predict as usize) * n_expert;
                unsafe { result::memcpy_dtoh_async(&mut self.rl_host.borrow_mut().as_mut_slice().expect("pinned")[hb * hn..][..nr], s.rl, self.stream.cu_stream()) }.expect("dtoh async");
                if early_h {
                    // The CPU experts' input, with the logits (not after routing).
                    unsafe { result::memcpy_dtoh_async(&mut self.h_host.borrow_mut().as_mut_slice().expect("pinned")[c0 * e..][..tc * e], h, self.stream.cu_stream()) }.expect("dtoh async");
                }
                self.rl_ready[hb].record(&self.stream).expect("record");
                if let (None, Some((gu, down)), true) = (&l.gemma, &l.ffn, late) {
                    shared(gu, down);
                }
                if let Some(p) = pending.replace((hb, tc, predict)) {
                    route(p);
                }
            }
            if let Some(p) = pending {
                route(p);
            }
            if n_expert == 1 && l.router.is_some() {
                // Every token to the one expert at weight 1.
                sels = chunks.iter().map(|&(_, tc)| vec![vec![(0, 1.0)]; tc]).collect();
            }
            if let (Some(_), Some((g, _))) = (&l.router, l.ehad) {
                // Routed on the plain h; the experts read it transformed.
                self.hadamard(g, e, s.h, s.h, t);
            }
            let cache_max = if n_expert == 1 { DENSE_CACHE_MAX_BATCH } else { self.cache_max };
            let cpu_prefill = n_expert > 1 && self.hybrid && t > cache_max && t <= CPU_PREFILL_MAX;
            if l.router.is_some() && self.hybrid && (t <= cache_max || cpu_prefill) {
                hrows = if early_h { self.h_host.borrow().as_slice().expect("pinned")[..t * e].to_vec() } else { self.dtoh(s.h, t * e) }; // the CPU experts' input
            }

            if l.router.is_none() {
                continue;
            }
            // --- MoE: experts in waves; each wave runs over every ubatch ---
            let prescale = hp.pattern.is_some() && l.ehad.is_none(); // Flint: DOWN_PRESCALE
            let mut by_expert: Vec<Vec<(usize, f32)>> = vec![vec![]; n_expert]; // (span token, weight)
            for (ti, ts) in sels.iter().flatten().enumerate() {
                for &(ex, wgt) in ts {
                    by_expert[ex].push((ti, wgt));
                }
            }
            let used: Vec<usize> = (0..n_expert).filter(|&ex| !by_expert[ex].is_empty()).collect();
            let gi = self.group_of[li];
            let (bank, sb) = (self.groups[gi].bank, self.groups[gi].slot_bytes);
            // ptr[ex]: where expert ex's (gate | up | down) will be when its wave runs.
            let mut ptr = vec![0u64; n_expert];
            // Cached ubatches go through the cache policy and run as one wave; larger spans
            // bypass it (as in the oracle): resident experts are read in place (wave 0), misses
            // are streamed through a ring of staging blocks of `half` experts each.
            let cached = t <= cache_max;
            // Bulk spans route nearly every expert (8+ rows each on average), so they stream every
            // expert not resident: known before the router, so the next layer uploads early.
            let bulk = !cached && !cpu_prefill && t * kk >= 8 * n_expert;
            let (half_n, ring) = (self.half, self.stage_ring);
            let mut blk: Vec<Option<(usize, usize)>> = vec![]; // ring blocks (first, last) each wave reads
            let mut list = vec![]; // the streamed experts in upload order, block by block
            let waves: Vec<Vec<usize>> = if cached {
                let ids: Vec<u32> = sels[0].iter().flatten().map(|&(e, _)| e as u32).collect();
                self.stream.wait(&self.pf_ready).expect("wait"); // the prefetch's slots are written
                // Hybrid: split the misses so PCIe (upload, then GPU) and the CPU finish together.
                let admit = if self.hybrid && n_expert > 1 { // a dense FFN (one "expert") always uploads
                    let mut seen = vec![false; n_expert];
                    let miss = ids.iter().filter(|&&ex| !std::mem::replace(&mut seen[ex as usize], true) && self.groups[gi].cache.slot(li, ex as usize).is_none()).count();
                    miss * ADMIT_NUM / ADMIT_DEN
                } else {
                    usize::MAX
                };
                let p = self.groups[gi].cache.plan(li, &ids, t, admit);
                let mut copied = false;
                for &(ex, slot) in &p.fills {
                    self.stats.bytes += self.upload_expert(li, ex, bank + (slot * sb) as u64, &self.stream) as u64;
                }
                cpu_ex.extend(&p.rest);
                // Prefetch li+1's predicted misses on the copy stream, overlapping this layer's
                // MoE and the next attention. Victims are never this layer's experts (still to be
                // read); earlier layers are finished (the router readback synchronized).
                if !pred.is_empty() {
                    let g2 = self.group_of[li + 1];
                    let (bank2, sb2) = (self.groups[g2].bank, self.groups[g2].slot_bytes);
                    for (ex, slot) in self.groups[g2].cache.prefetch(li + 1, &pred, li) {
                        self.stats.bytes += self.upload_expert(li + 1, ex, bank2 + (slot * sb2) as u64, &self.copy) as u64;
                        copied = true;
                    }
                }
                if copied {
                    self.pf_ready.record(&self.copy).expect("record");
                }
                self.stats.hits += p.hits as u64;
                self.stats.misses += (p.fills.len() + p.rest.len()) as u64;
                let gpu: Vec<usize> = used.iter().copied().filter(|ex| !cpu_ex.contains(ex)).collect();
                for &ex in &gpu {
                    ptr[ex] = bank + (self.groups[gi].cache.slot(li, ex).expect("planned expert resident") * sb) as u64;
                }
                blk.push(None);
                vec![gpu]
            } else {
                let (res, mut miss): (Vec<usize>, Vec<usize>) = used.iter().partition(|&&ex| self.groups[gi].cache.slot(li, ex).is_some());
                if cpu_prefill {
                    // Half the misses run on the CPU while the rest stream: those with the fewest
                    // rows, as the CPU's cost grows with rows and a copy's does not. The rest keep
                    // their order (reordered, the GPU passes regroup onto other kernels: Qwen4's
                    // prefill drifted 0.0001 -> 0.018 from the f32 reference). ponytail: a flat half for
                    // every span length (65% tied on 50-token prompts); a share by CPU load if it ever matters.
                    let mut by_rows = miss.clone();
                    by_rows.sort_by_key(|&ex| by_expert[ex].len());
                    cpu_ex.extend(&by_rows[..miss.len() / 2]);
                    miss.retain(|ex| !cpu_ex.contains(ex));
                }
                for &ex in &res {
                    ptr[ex] = bank + (self.groups[gi].cache.slot(li, ex).unwrap() * sb) as u64;
                }
                list = if bulk { self.bulk_miss(li, n_expert) } else { miss.clone() };
                let mut pos = vec![0; n_expert];
                for (p, &ex) in list.iter().enumerate() {
                    pos[ex] = p;
                    ptr[ex] = self.stage + (((p / half_n) % ring * half_n + p % half_n) * self.stage_bytes) as u64;
                }
                // Bulk: waves of `half_n` routed experts in id order, resident or streamed, so a
                // token's experts sum in the same groups and order whatever the cache holds (resident
                // first made long prefills follow the slot count). Else the resident wave, then the
                // misses. Both lists are in expert order, so waves read blocks in order; a wave whose
                // streamed experts span more than the ring (past `ring - 1` unrouted blocks) splits.
                // ponytail: short spans keep resident first; Qwen3.6's accept gate judges one more
                // case (spec vs plain 0.068) once their plain decode reproduces (STATUS 2026-12-31).
                let streamed = |ex: usize| !res.contains(&ex);
                let (mut waves, gpu) = if bulk { (vec![], used.clone()) } else { (vec![res.clone()], miss.clone()) };
                if !bulk {
                    blk.push(None);
                }
                for wave in gpu.chunks(half_n) {
                    let (mut w0, mut span): (usize, Option<(usize, usize)>) = (0, None);
                    for j in 0..=wave.len() {
                        let b = (j < wave.len() && streamed(wave[j])).then(|| pos[wave[j]] / half_n);
                        if j == wave.len() || matches!((span, b), (Some((lo, _)), Some(b)) if b - lo >= ring) {
                            blk.push(span);
                            waves.push(wave[w0..j].to_vec());
                            (w0, span) = (j, None);
                        }
                        if let Some(b) = b {
                            span = Some((span.map_or(b, |s| s.0), b));
                        }
                    }
                }
                waves
            };
            // Routing for every pass, one async copy per layer: a pass is up to `MOE_ROWS * kk` gathered
            // rows of one wave, from the whole span (so each expert sees all its span tokens).
            // The pinned buffer is reused once the previous layer's copy is done (`meta_ready`).
            let mut passes = vec![]; // (wave, rows, offset of this pass's routing, rows per expert, the one expert's weights, first row's token)
            let mut blob: Vec<u8> = vec![];
            for (wi, wave) in waves.iter().enumerate() {
                // (span token, expert, weight), grouped by expert
                let rows: Vec<(usize, usize, f32)> = wave
                    .iter()
                    .flat_map(|&ex| by_expert[ex].iter().map(move |r| (r.0, ex, r.1)))
                    .collect();
                for rows in rows.chunks(b.min(MOE_ROWS) * kk) {
                    let mut off = vec![0i32; t + 1];
                    for r in rows {
                        off[r.0 + 1] += 1;
                    }
                    for i in 0..t {
                        off[i + 1] += off[i];
                    }
                    let (mut crow, mut cw, mut fill) = (vec![0i32; rows.len()], vec![0f32; rows.len()], off.clone());
                    for (j, r) in rows.iter().enumerate() {
                        let k = fill[r.0] as usize;
                        (crow[k], cw[k]) = (j as i32, r.2);
                        fill[r.0] += 1;
                    }
                    let n_ex = 1 + rows.windows(2).filter(|w| w[0].1 != w[1].1).count();
                    if prescale && rows.len() / n_ex >= GEMM_MIN {
                        cw.iter_mut().for_each(|w| *w /= DOWN_PRESCALE);
                    }
                    passes.push((wi, rows.len(), blob.len(), rows.len() / n_ex, (n_ex == 1).then(|| ptr[rows[0].1]), rows[0].0));
                    blob.extend(rows.iter().flat_map(|r| (r.0 as i32).to_le_bytes()));
                    blob.extend(off.iter().flat_map(|v| v.to_le_bytes()));
                    blob.extend(crow.iter().flat_map(|v| v.to_le_bytes()));
                    blob.extend(cw.iter().flat_map(|v| v.to_le_bytes()));
                    blob.resize(blob.len().next_multiple_of(8), 0);
                    blob.extend(rows.iter().flat_map(|r| ptr[r.1].to_le_bytes()));
                }
            }
            {
                self.meta_ready.synchronize().expect("sync");
                let m = self.meta_host.as_mut_slice().expect("pinned");
                m[..blob.len()].copy_from_slice(&blob);
                unsafe { result::memcpy_htod_async(s.meta, &m[..blob.len()], self.stream.cu_stream()) }.expect("htod async");
                self.meta_ready.record(&self.stream).expect("record");
            }
            let wl = &self.w.layers[li];
            let wm = wl.moe.as_ref().unwrap();
            let down_off = (self.w.expert(wl, 0)[0].len() * 2) as u64;
            let (xg, gu, act, dbuf) = (s.xg, s.gu, s.act, s.db);
            // gemma4: the experts sum into s.mo, normed on its own at the end of the layer.
            let moe_out = if l.gemma.is_some() || l.hc.is_some() { s.mo } else { s.x };
            if l.gemma.is_some() {
                unsafe { result::memset_d8_async(s.mo, 0, t * e * F, self.stream.cu_stream()) }.expect("memset");
            }
            // Copy stream: block b of the list into ring block b % ring once its last reader is done.
            let nblk = list.len().div_ceil(half_n);
            let (mut up, mut freed) = (if pre_up.0 == li { pre_up.1 } else { 0 }, 0);
            // Free the blocks before `lo` (read for the last time) and upload while the ring has room.
            let advance = |lo: usize, up: &mut usize, freed: &mut usize| {
                while *freed < lo.min(*up) {
                    self.free[*freed % ring].record(&self.stream).expect("record");
                    *freed += 1;
                }
                while *up < nblk && *up < *freed + ring {
                    self.upload_block(li, &list, *up);
                    *up += 1;
                }
            };
            advance(0, &mut up, &mut freed);
            for (wi, _) in waves.iter().enumerate() {
                if let Some((lo, hi)) = blk[wi] {
                    while up <= hi {
                        advance(lo, &mut up, &mut freed);
                    }
                    for b in lo..=hi {
                        self.stream.wait(&self.ready[b % ring]).expect("wait");
                    }
                }
                for &(_, r, o, per_ex, one, c0) in passes.iter().filter(|p| p.0 == wi) {
                    let (x, h) = (moe_out, s.h);
                    let gidx = s.meta + o as u64;
                    let off = gidx + (4 * r) as u64;
                    let (crow, cw) = (off + (4 * (t + 1)) as u64, off + (4 * (t + 1) + 4 * r) as u64);
                    let wp = s.meta + (o + 4 * r + 4 * (t + 1) + 8 * r).next_multiple_of(8) as u64;
                    // A dense FFN: a pass's rows are span tokens c0.. in order at weight 1, so it reads
                    // those rows of h as they are and adds its output (no gather, no combine; same sums).
                    let dense = n_expert == 1 && l.gemma.is_none();
                    let xin = if dense { h + (c0 * e * F) as u64 } else { xg };
                    if !dense {
                        launch!(self, self.k.gather_rows, (r as u32, 1, 1), 256, [xg, h, gidx, ei]);
                    }
                    self.mm_ids(wm.gate.ty, wp, one, 0, wm.gate.row_bytes(), e, xin, gu, 2 * ff, r, per_ex);
                    let (ffi, ri, oai) = (ff as i32, r as i32, hp.oai);
                    let (bo, bdo, ff2, ei2) = (self.bias_off as u64, (self.bias_off + 2 * ff * F) as u64, 2 * ff as i32, e as i32);
                    if oai {
                        launch!(self, self.k.bias_ids, (r as u32, 1, 1), 256, [gu, wp, bo, ff2]);
                    }
                    let lglu = self.w.glu(li, false);
                    let glu = match lglu {
                        crate::qwen3moe::Glu::Oai => &self.k.swiglu_oai,
                        crate::qwen3moe::Glu::Silu => &self.k.swiglu,
                        crate::qwen3moe::Glu::Gelu => &self.k.geglu,
                        crate::qwen3moe::Glu::Clamp(_) => &self.k.swiglu_clamp,
                    };
                    let fuse = |d: HadG| d.bs == 1024 && d.perm.0 == 0 && matches!(lglu, crate::qwen3moe::Glu::Silu);
                    match l.ehad {
                        // Bonsai's dense FFN at prefill: swiglu, the down projection's Hadamard and
                        // its int8 input in one pass, then its one-level GEMM (same sums).
                        Some((_, d)) if fuse(d) && wm.down.ty == GgmlType::Q2_0 && per_ex >= GEMM_MIN && r * ff <= self.x8_len && one.is_some() => {
                            let (sg, x8, ri) = (d.signs, self.x8, r as i32);
                            launch!(self, self.k.swiglu_hadamard1024_q8, ((ff / 1024) as u32, r as u32, 1), 128, [gu, x8, ffi, sg, ri]);
                            let (p, rb, ki, ei) = (one.unwrap() + down_off, wm.down.row_bytes() as u64, ff as i32, e as i32);
                            let smem = g8_smem(GEMM_T, 2, true);
                            launch!(self, self.k.gemm8_q2_0_l1, (e.div_ceil(128) as u32, r.div_ceil(GEMM_T) as u32, 1), 256, smem, [p, rb, ki, x8, dbuf, ei, ri, ei]);
                        }
                        // Swiglu and the down projection's Hadamard in one pass (same sums).
                        Some((_, d)) if fuse(d) => {
                            let sg = d.signs;
                            launch!(self, self.k.swiglu_hadamard1024, ((ff / 1024) as u32, r as u32, 1), 128, [gu, act, ffi, sg]);
                            self.mm_ids(wm.down.ty, wp, one, down_off, wm.down.row_bytes(), ff, act, dbuf, e, r, per_ex);
                        }
                        ehad => {
                            if let crate::qwen3moe::Glu::Clamp(lim) = lglu {
                                launch!(self, *glu, ((r * ff).div_ceil(256) as u32, 1, 1), 256, [act, gu, ffi, ri, lim]);
                            } else {
                                launch!(self, *glu, ((r * ff).div_ceil(256) as u32, 1, 1), 256, [act, gu, ffi, ri]);
                            }
                            if prescale && per_ex >= GEMM_MIN {
                                let n = (r * ff) as i32;
                                launch!(self, self.k.scale_inplace, ((r * ff).div_ceil(256) as u32, 1, 1), 256, [act, DOWN_PRESCALE, n]);
                            }
                            if let Some((_, d)) = ehad {
                                self.hadamard(d, ff, act, act, r);
                            }
                            self.mm_ids(wm.down.ty, wp, one, down_off, wm.down.row_bytes(), ff, act, dbuf, e, r, per_ex);
                        }
                    }
                    if oai {
                        launch!(self, self.k.bias_ids, (r as u32, 1, 1), 256, [dbuf, wp, bdo, ei2]);
                    }
                    if dense {
                        let (xo, n) = (x + (c0 * e * F) as u64, (r * e) as i32);
                        launch!(self, self.k.add_inplace, ((r * e).div_ceil(256) as u32, 1, 1), 256, [xo, dbuf, n]);
                    } else {
                        launch!(self, self.k.moe_combine, (t as u32, 1, 1), 256, [x, dbuf, off, crow, cw, ei]);
                    }
                }
                if let Some((lo, _)) = blk[wi + 1..].iter().flatten().next() {
                    advance(*lo, &mut up, &mut freed);
                }
            }
            while freed < up {
                self.free[freed % ring].record(&self.stream).expect("record");
                freed += 1;
            }
            if bulk && mtp.is_none() && li + 1 < n_main && self.layers[li + 1].router.is_some() {
                // The next layer's first blocks upload during its attention.
                let next = self.bulk_miss(li + 1, n_expert);
                let n = next.len().div_ceil(half_n).min(ring);
                for b in 0..n {
                    self.upload_block(li + 1, &next, b);
                }
                pre_up = (li + 1, n);
            }
            if !cpu_ex.is_empty() {
                self.cpu_experts(li, &cpu_ex, &by_expert, &hrows);
            }
            if l.hc.is_some() {
                self.hc_combine(s.x, s.mo, s.inj_f, t);
            }
            if let Some(g) = &l.gemma {
                let (x, mo, ml, tn, n) = (s.x, s.mo, s.ml, t as u32, (t * e) as i32);
                let (pm, pf, sc) = (g.post_moe, g.post_ffw, g.out_scale);
                let gr = ((t * e).div_ceil(256) as u32, 1, 1);
                if pm != 0 {
                    // x = (x + post_ffw(post_mlp(mlp) + post_moe(moe))) * layer_output_scale
                    launch!(self, self.k.rmsnorm, (tn, 1, 1), 256, [mo, mo, pm, ei, eps]);
                    launch!(self, self.k.add_inplace, gr, 256, [ml, mo, n]);
                    launch!(self, self.k.rmsnorm, (tn, 1, 1), 256, [ml, ml, pf, ei, eps]);
                    launch!(self, self.k.add_scale, gr, 256, [x, ml, sc, n]);
                } else {
                    // Dense: x = (x + post_ffw(mlp)) * layer_output_scale
                    let pe = g.post_eps;
                    launch!(self, self.k.rmsnorm, (tn, 1, 1), 256, [mo, mo, pf, ei, pe]);
                    launch!(self, self.k.add_scale, gr, 256, [x, mo, sc, n]);
                }
            }
        }
        for &(sq, toks) in segs {
            let q = &mut self.seqs[sq];
            *(if mtp.is_some() { &mut q.mtp_past } else { &mut q.n_past }) += toks.len();
            if self.ple.is_some() {
                q.toks.extend_from_slice(toks);
            }
        }

        if mtp.is_some() && !all_logits {
            return vec![]; // MTP catch-up: KV only
        }
        // Logit rows: all, or each segment's last, in runs of consecutive rows.
        let want: Vec<usize> = if all_logits {
            (0..t).collect()
        } else {
            segs.iter().scan(0, |r, s| { *r += s.1.len(); Some(*r - 1) }).collect()
        };
        let mut rows: Vec<(usize, usize)> = vec![];
        for r in want {
            match rows.last_mut() {
                Some(l) if l.0 + l.1 == r && l.1 < logit_rows(hp).min(self.max_batch.max(1)) => l.1 += 1,
                _ => rows.push((r, 1)),
            }
        }
        let mut out = Vec::with_capacity(rows.iter().map(|r| r.1).sum::<usize>() * nv);
        let wn = match (mtp, &self.mtp) {
            (Some(_), Some(m)) => m.head_norm,
            _ => self.out_norm,
        };
        if !all_logits {
            self.h_rows.clear(); // all_logits callers clear once and gather every span's rows
        }
        for (r0, nr) in rows {
            let (x, h, nrn) = (at(s.x, r0, xw), s.h, nr as u32);
            match &self.out_hc {
                Some([d, u]) => self.hc_mix(wn, d, None, u, x, h, 0, nr),
                None => launch!(self, self.k.rmsnorm, (nrn, 1, 1), 256, [h, x, wn, ei, eps]),
            }
            if self.mtp.is_some() {
                let hr = self.dtoh(h, nr * e);
                self.h_rows.extend(hr);
            }
            self.mm(&self.output, h, s.logits, nr);
            out.extend(self.dtoh(s.logits, nr * nv));
        }
        if let Some([ls, _]) = hp.glimmer {
            out.iter_mut().for_each(|l| *l *= ls);
        }
        if let Some(c) = hp.gemma.as_ref().map(|g| g.softcap).or(hp.glimmer.map(|g| g[1])).filter(|&c| c > 0.0) {
            out.iter_mut().for_each(|l| *l = c * (*l / c).tanh());
        }
        if mtp.is_none() && self.mtp.is_some() {
            self.mtp_catch_up(segs, t);
        }
        out
    }

    /// After a target pass over `segs` (t rows, final rows in s.x): the MTP layer's KV rows
    /// pairing each sequence's pending h and these rows' h with the tokens after them.
    // ponytail: h goes through the host and each sequence runs its own MTP pass; batch them on
    // the device if multi-stream decode shows it.
    fn mtp_catch_up(&mut self, segs: &[(usize, &[u32])], t: usize) {
        let (e, b, s) = (self.w.hp.n_embd, self.max_batch, self.s);
        let (h, x, wn, ei, eps) = (s.h, s.x, self.out_norm, e as i32, self.w.hp.eps);
        launch!(self, self.k.rmsnorm, (t as u32, 1, 1), 256, [h, x, wn, ei, eps]);
        let hall = self.dtoh(s.h, t * e);
        let mut r = 0;
        for &(sq, toks) in segs {
            let n = toks.len();
            let hs = &hall[r * e..(r + n) * e];
            r += n;
            let q = &mut self.seqs[sq];
            let start = q.n_past - n;
            let (tk, hh) = match q.pend_h.take() {
                Some(p) => {
                    q.mtp_past = start.saturating_sub(1);
                    (toks, [&p[..], &hs[..(n - 1) * e]].concat())
                }
                None => {
                    q.mtp_past = start;
                    (&toks[1..], hs[..(n - 1) * e].to_vec())
                }
            };
            q.pend_h = Some(hs[(n - 1) * e..].to_vec());
            for (c, hc) in tk.chunks(b).zip(hh.chunks(b * e)) {
                self.forward_span(&[(sq, c)], false, Some(hc));
            }
        }
        if self.verifying {
            self.spec_h = hall;
        }
    }
}

impl GpuModel {
    /// A bulk span's streamed experts: every one of layer li's experts not resident, in id order.
    fn bulk_miss(&self, li: usize, n_expert: usize) -> Vec<usize> {
        let cache = &self.groups[self.group_of[li]].cache;
        (0..n_expert).filter(|&ex| cache.slot(li, ex).is_none()).collect()
    }

    /// Block b of a streamed list into its ring block on the copy stream, after its last reader.
    fn upload_block(&self, li: usize, list: &[usize], b: usize) {
        let (h, r) = (self.half, b % self.stage_ring);
        self.copy.wait(&self.free[r]).expect("wait");
        for (j, &ex) in list[b * h..list.len().min((b + 1) * h)].iter().enumerate() {
            self.upload_expert(li, ex, self.stage + ((r * h + j) * self.stage_bytes) as u64, &self.copy);
        }
        self.ready[r].record(&self.copy).expect("record");
    }
}

/// Bytes of one layer's routing for a span of `t` tokens in MoE passes of up to `b` tokens' rows
/// (`b` is at most `MOE_ROWS`; see `forward_span`): per pass, gidx | off | crow | cw (4 bytes each;
/// off has t + 1 entries), padding to 8, then wp (8 bytes per row). Passes: the resident wave, the
/// waves of `half` (each split at most once by the ring), plus t / b full ones.
fn meta_bytes(t: usize, b: usize, kk: usize, n_expert: usize, half: usize) -> usize {
    // Waves split past a gap of `half` unrouted experts at most double.
    let passes = 1 + 2 * n_expert.div_ceil(half) + t.div_ceil(b);
    t * kk * 20 + passes * (4 * (t + 1) + 8)
}

/// RAM kept free beside the pinned experts: anon allocations, plus page cache for the
/// unpinned experts and mmapped tables. ponytail: fixed, and the server's --cache-ram is not
/// counted; derive it from --cache-ram and the KV/staging sizes if a tight fence OOMs.
const PIN_HEADROOM: usize = 4 << 30;

/// Below this, pinning is not worth its setup time: all experts use pageable copies.
const MIN_PIN: usize = 1 << 30;

/// Bytes of experts to pin: all of them when they fit beside PIN_HEADROOM (or when free RAM
/// is unknown: pinning steps down on failure), else half of what fits. Unpinned layers are
/// read from the mmap; the page cache keeps each layer's hot experts, pinning keeps whole
/// layers, so splitting the RAM beats either: cold-cache Flash-Next at a 30G fence decodes
/// 17.7 tok/s pinning half, 13.4 pinning all, 15.3 pinning none (STATUS 2026-12-08).
fn pin_budget(total: usize, free: Option<usize>) -> usize {
    let fits = |f: usize| f.saturating_sub(PIN_HEADROOM);
    free.map_or(total, |f| if total <= fits(f) { total } else { fits(f) / 2 })
}

/// RAM this process may still lock on Windows: available physical RAM, capped by the commit
/// charge left (page-locked memory is committed, and Windows reports running out of either
/// as a CUDA out-of-memory error).
#[cfg(windows)]
fn host_ram_free() -> Option<usize> {
    #[repr(C)]
    struct MemoryStatusEx {
        len: u32,
        load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_ext_virtual: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(m: *mut MemoryStatusEx) -> i32;
    }
    let mut m: MemoryStatusEx = unsafe { std::mem::zeroed() };
    m.len = std::mem::size_of::<MemoryStatusEx>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then(|| m.avail_phys.min(m.avail_page_file) as usize)
}

/// RAM this process may still lock: MemAvailable, capped by each cgroup v2 ancestor's
/// memory.max less this scope's anon use (page cache is reclaimable). ponytail: siblings
/// under a limited ancestor are not counted, so this can overestimate; a failed pin steps
/// down. Read memory.current per level if that bites.
#[cfg(not(windows))]
fn host_ram_free() -> Option<usize> {
    let field = |f: &std::path::Path, key: &str| std::fs::read_to_string(f).ok()?.lines().find_map(|l| l.strip_prefix(key)?.split_whitespace().next()?.parse::<usize>().ok());
    let mut free = field("/proc/meminfo".as_ref(), "MemAvailable:")? << 10; // kB
    let cg = std::fs::read_to_string("/proc/self/cgroup").ok();
    if let Some(path) = cg.as_deref().and_then(|c| c.lines().find_map(|l| l.strip_prefix("0::"))) {
        let mut dir = std::path::PathBuf::from("/sys/fs/cgroup").join(path.trim_start_matches('/'));
        let anon = field(&dir.join("memory.stat"), "anon ").unwrap_or(0); // bytes
        loop {
            if let Some(max) = std::fs::read_to_string(dir.join("memory.max")).ok().and_then(|m| m.trim().parse::<usize>().ok()) {
                free = free.min(max.saturating_sub(anon));
            }
            if !dir.pop() || dir.as_os_str() == "/sys/fs" {
                break;
            }
        }
    }
    Some(free)
}

/// EOMOE_PIN_MIB: a hard cap on pinned expert RAM, for machines where the automatic budget
/// still pins too much (other big apps open, small page file).
fn pin_cap() -> usize {
    std::env::var("EOMOE_PIN_MIB").ok().and_then(|v| v.parse::<usize>().ok()).map_or(usize::MAX, |m: usize| m.saturating_mul(1 << 20))
}

/// Copy experts into pinned RAM in slot layout, whole layers up to `budget` bytes; None
/// (pageable fallback) if pinning fails.
fn pin_experts(ctx: &Arc<CudaContext>, w: &Weights, total: usize, budget: usize) -> Option<HostExperts> {
    let t0 = std::time::Instant::now();
    if budget < MIN_PIN {
        log::warn!("gpu: {} MiB of RAM to pin experts, using pageable copies", budget >> 20);
        return None;
    }
    let lbytes = |l| w.expert(l, 0).iter().map(|b| b.len()).sum::<usize>() * w.hp.n_expert;
    // Whole layers that fit in `want`, and the bytes they take.
    let pack = |want: usize| {
        let (mut base, mut off) = (vec![], 0);
        for l in &w.layers {
            let fits = off + lbytes(l) <= want;
            base.push(fits.then_some(off));
            off += if fits { lbytes(l) } else { 0 };
        }
        (base, off)
    };
    let mut want = budget;
    let (mut buf, base, off) = loop {
        let (base, off) = pack(want);
        if off == 0 {
            log::warn!("gpu: no expert layer fits in {} MiB, using pageable copies", want >> 20);
            return None;
        }
        match unsafe { ctx.alloc_pinned_with_flags::<u8>(off, 0) } {
            Ok(b) => break (b, base, off),
            // Step down by a quarter (Windows caps page-locked memory well below free RAM).
            Err(e) if want * 3 / 4 < MIN_PIN => {
                log::warn!("gpu: pinning {} MiB of experts failed ({e:?}), using pageable copies", off >> 20);
                return None;
            }
            Err(_) => want = want * 3 / 4,
        }
    };
    let dst = buf.as_mut_slice().expect("pinned");
    let mut chunks = vec![];
    let mut rest = &mut dst[..];
    for (l, b) in w.layers.iter().zip(&base) {
        if b.is_none() {
            continue;
        }
        for ex in 0..w.hp.n_expert {
            let parts = w.expert(l, ex);
            let (c, r) = rest.split_at_mut(parts.iter().map(|b| b.len()).sum());
            chunks.push((c, parts));
            rest = r;
        }
    }
    chunks.into_par_iter().for_each(|(c, parts)| {
        let mut o = 0;
        for b in parts {
            c[o..o + b.len()].copy_from_slice(b);
            o += b.len();
        }
    });
    let n = base.iter().flatten().count();
    if n < base.len() {
        log::warn!("gpu: pinned {} MiB of {} MiB of experts ({n} of {} layers; the rest use pageable copies) in {:.1}s", off >> 20, total >> 20, base.len(), t0.elapsed().as_secs_f32());
    } else {
        log::info!("gpu: pinned {} MiB of experts in {:.1}s", total >> 20, t0.elapsed().as_secs_f32());
    }
    Some(HostExperts { buf, base })
}

fn check_ty(t: &TensorInfo) -> Result<(), String> {
    match t.ty {
        GgmlType::F32 | GgmlType::BF16 | GgmlType::Q2_0 | GgmlType::Q4_0 | GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::Q8_0 | GgmlType::MXFP4 | GgmlType::IQ2_S => Ok(()),
        ty => Err(format!("{}: {ty:?} has no CUDA matmul kernel yet", t.name)),
    }
}

impl Engine for GpuModel {
    fn n_vocab(&self) -> usize {
        self.w.hp.n_vocab
    }

    fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    fn n_seq(&self) -> usize {
        self.seqs.len()
    }

    fn kv_page(&self) -> usize {
        KV_PAGE
    }

    /// The sequence's pages of every layer's K and V, page-major per (layer, K|V).
    fn kv_save(&mut self) -> Vec<u8> {
        let pages = self.seqs[self.cur].pages.clone();
        if !self.rs.is_empty() || self.ring.is_some() {
            // ponytail: no recurrent state (qwen35) or ring KV (gemma4, Flint) in the image
            return vec![];
        }
        let (rb, nl) = (self.kvt.row_bytes(self.kv_row), self.n_kv_layers);
        let pb = KV_PAGE * rb;
        self.stream.synchronize().expect("sync");
        let mut out = vec![0u8; nl * kv_arrays(&self.w.hp) * pages.len() * pb];
        for (i, dst) in out.chunks_mut(pb).enumerate() {
            let src = self.kv + ((i / pages.len()) * self.n_ctx * rb + pages[i % pages.len()] as usize * pb) as u64;
            unsafe { result::memcpy_dtoh_sync(dst, src) }.expect("kv dtoh");
        }
        out
    }

    fn kv_restore(&mut self, data: &[u8], n: usize) {
        assert!(self.rs.is_empty(), "kv_restore: recurrent state is not snapshotted");
        let (rb, nl) = (self.kvt.row_bytes(self.kv_row), self.n_kv_layers);
        let pb = KV_PAGE * rb;
        let nl = nl * kv_arrays(&self.w.hp);
        let np_img = data.len() / (nl * pb);
        assert!(self.seqs[self.cur].n_past == 0 && n <= np_img * KV_PAGE, "kv_restore into a used sequence or past the image");
        self.grow(self.cur, n);
        let pages = self.seqs[self.cur].pages.clone();
        for lh in 0..nl {
            for (j, &p) in pages.iter().enumerate() {
                let dst = self.kv + (lh * self.n_ctx * rb + p as usize * pb) as u64;
                self.htod(dst, &data[(lh * np_img + j) * pb..][..pb]);
            }
        }
        self.seqs[self.cur].n_past = n;
    }

    fn select(&mut self, seq: usize) {
        assert!(seq < self.seqs.len());
        self.cur = seq;
    }

    fn rewind(&mut self, n: usize) -> usize {
        let sq = &self.seqs[self.cur];
        let n = if self.rs.is_empty() || n >= sq.n_past { n } else { sq.ckpt.iter().map(|c| c.0).filter(|&p| p <= n).max().unwrap_or(0) };
        // A ring that has overwritten the window before n restarts the sequence.
        let n = if self.ring.as_ref().is_some_and(|r| !r.keeps(n, sq.n_past)) { 0 } else { n };
        self.truncate(n);
        n
    }

    fn recurrent(&self) -> bool {
        !self.rs.is_empty()
    }

    fn checkpoint(&mut self) {
        if self.rs.is_empty() {
            return;
        }
        self.stream.synchronize().expect("sync");
        let sq = &mut self.seqs[self.cur];
        let mut v = if sq.ckpt.len() >= CKPTS { sq.ckpt.remove(0).1 } else { vec![] };
        let ph = sq.pend_h.clone();
        v.resize(self.rs_bytes(), 0);
        unsafe { result::memcpy_dtoh_sync(&mut v, self.rs[self.cur]) }.expect("dtoh");
        let sq = &mut self.seqs[self.cur];
        sq.ckpt.push((sq.n_past, v, ph));
    }

    /// Recurrent models: only to 0 (zeroes the state) or to a checkpoint (restores it); callers
    /// use `rewind`.
    fn truncate(&mut self, n_past: usize) {
        let sq = &mut self.seqs[self.cur];
        sq.ckpt.retain(|c| c.0 <= n_past);
        if !self.rs.is_empty() && n_past < sq.n_past {
            if let Some((_, st, ph)) = sq.ckpt.last().filter(|c| c.0 == n_past && n_past > 0) {
                sq.pend_h = ph.clone();
                self.stream.synchronize().expect("sync");
                unsafe { result::memcpy_htod_sync(self.rs[self.cur], st) }.expect("htod");
            } else {
                assert!(n_past == 0, "recurrent state can only be reset or restored to its checkpoint");
                unsafe { result::memset_d8_async(self.rs[self.cur], 0, self.rs_bytes(), self.stream.cu_stream()) }.expect("memset");
            }
        }
        let sq = &mut self.seqs[self.cur];
        sq.n_past = sq.n_past.min(n_past);
        sq.toks.truncate(sq.n_past);
        sq.mtp_past = sq.mtp_past.min(sq.n_past.saturating_sub(1));
        if sq.n_past == 0 {
            sq.pend_h = None;
        }
        let keep = sq.n_past.div_ceil(KV_PAGE);
        self.free_pages.extend(sq.pages.drain(keep..));
    }

    /// Panics if the KV cache would overflow n_ctx.
    fn forward(&mut self, tokens: &[u32]) -> Vec<f32> {
        let sq = self.cur;
        assert!(self.seqs[sq].n_past + tokens.len() <= self.n_ctx, "context overflow");
        self.h_rows.clear();
        tokens.chunks(self.span).flat_map(|c| self.forward_span(&[(sq, c)], true, None)).collect()
    }

    fn forward_last(&mut self, tokens: &[u32]) -> Vec<f32> {
        let sq = self.cur;
        assert!(self.seqs[sq].n_past + tokens.len() <= self.n_ctx, "context overflow");
        let n = tokens.len().div_ceil(self.span);
        let mut last = vec![];
        for (i, c) in tokens.chunks(self.span).enumerate() {
            last = self.forward_span(&[(sq, c)], false, None);
            if i + 1 < n {
                last.clear();
            }
        }
        last
    }

    fn draft(&mut self, tok: u32, k: usize) -> Vec<u32> {
        let sq = self.cur;
        let (Some(mut h), true) = (self.seqs[sq].pend_h.clone(), self.mtp.is_some()) else { return vec![] };
        let k = k.min(SPEC_ROWS - 1).min(self.n_ctx.saturating_sub(self.seqs[sq].n_past + 1));
        let keep = self.seqs[sq].mtp_past;
        let mut d = Vec::with_capacity(k);
        let mut t = tok;
        for _ in 0..k {
            self.h_rows.clear();
            let lg = self.forward_span(&[(sq, &[t])], true, Some(&h));
            t = (0..lg.len()).max_by(|&a, &b| lg[a].total_cmp(&lg[b])).unwrap() as u32;
            d.push(t);
            h = std::mem::take(&mut self.h_rows);
        }
        self.seqs[sq].mtp_past = keep; // drafts' rows are rewritten by the verify's catch-up
        d
    }

    fn verifies(&self) -> bool {
        true
    }

    fn verify(&mut self, toks: &[u32]) -> Vec<f32> {
        let sq = self.cur;
        assert!(toks.len() <= SPEC_ROWS && self.seqs[sq].n_past + toks.len() <= self.n_ctx);
        self.spec_p = self.seqs[sq].n_past;
        self.verifying = true;
        let l = self.forward_span(&[(sq, toks)], true, None);
        self.verifying = false;
        l
    }

    fn accept(&mut self, n: usize) {
        let (sq, p, e) = (self.cur, self.spec_p, self.w.hp.n_embd);
        assert!(n >= 1 && p + n <= self.seqs[sq].n_past, "accept: 1..=verified rows");
        if let Some(q) = &self.w.hp.qwen35 {
            let wd = dn_width(q);
            for (li, l) in self.layers.iter().enumerate().filter(|(_, l)| matches!(l.attn, DAttn::Delta { .. })) {
                let di = self.slot[li];
                self.delta_scan(&l.attn, di, sq, self.stash + (di * SPEC_ROWS * wd * F) as u64, 0, n, self.s.attn, true);
            }
        }
        if let Some(pl) = &self.ple {
            let st = self.rs[sq] + (self.rs_bytes() - self.rs_ple) as u64;
            let (ps, chi, ni, hist) = (self.ple_stash, (HC * e) as i32, n as i32, ((pl.kern - 1) * pl.dil) as i32);
            launch!(self, self.k.ple_conv_state, ((HC * e).div_ceil(256) as u32, 1, 1), 256, [st, ps, chi, ni, hist]);
        }
        let q = &mut self.seqs[sq];
        q.n_past = p + n;
        q.toks.truncate(p + n);
        q.mtp_past = q.mtp_past.min(p + n - 1);
        if self.mtp.is_some() {
            q.pend_h = Some(self.spec_h[(n - 1) * e..n * e].to_vec());
        }
        q.ckpt.retain(|c| c.0 <= p + n);
        let keep = q.n_past.div_ceil(KV_PAGE);
        self.free_pages.extend(q.pages.drain(keep..));
    }

    fn decode_batch(&mut self, rows: &[(usize, u32)]) -> Vec<f32> {
        let toks: Vec<[u32; 1]> = rows.iter().map(|r| [r.1]).collect();
        let segs: Vec<(usize, &[u32])> = rows.iter().zip(&toks).map(|(r, t)| (r.0, &t[..])).collect();
        assert!(segs.len() <= self.span);
        self.forward_span(&segs, false, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pin_budget_pins_all_or_half_of_free() {
        const G: usize = 1 << 30;
        assert_eq!(pin_budget(40 * G, None), 40 * G); // unknown RAM: try all (steps down on failure)
        assert_eq!(pin_budget(40 * G, Some(50 * G)), 40 * G);
        assert_eq!(pin_budget(40 * G, Some(30 * G)), 13 * G); // Flash-Next under a 30G fence: half of 26G
        assert_eq!(pin_budget(40 * G, Some(2 * G)), 0);
    }

    /// gemma4's ring: window 1024, 7 pages of 256.
    #[test]
    fn ring_keeps_only_rewinds_whose_window_survives() {
        let r = Ring { bufs: vec![], layer: vec![], n_layers: 0, pages: 7, row: 0, window: 1024, pt: 0 };
        // Restarts and forward moves always keep.
        assert!(r.keeps(0, 5000) && r.keeps(3000, 3000) && r.keeps(3000, 2000));
        // Query 1100 needs positions 77.. (page 0); written to 2047, page 7 overwrote page 0.
        assert!(!r.keeps(1100, 2048));
        // Written only to 1791 (page 6): page 0 intact.
        assert!(r.keeps(1100, 1792));
        // Query 1300 needs 277.. (page 1): intact at 2047, overwritten by page 8 at 2303.
        assert!(r.keeps(1300, 2048));
        assert!(!r.keeps(1300, 2304));
        // A short rewind deep in a long sequence keeps it.
        assert!(r.keeps(9000, 9100));
    }

    /// MTP verify must equal plain decode: per (row, token), the t4 matvecs give the 1-row
    /// kernels' exact bits. Odd superblock counts (prefetch tail) and 37 rows (a partial
    /// 16-row block). Needs a GPU: `cargo test --release --lib -- --ignored t4_`.
    #[test]
    #[ignore]
    fn t4_matvecs_match_one_row_bitwise() {
        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.default_stream();
        let m = ctx.load_module(Ptx::from_binary(FATBIN.to_vec())).unwrap();
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let n_rows = 37usize;
        // (name, block bytes, f16 scale offsets in the block)
        for (name, bb, scales) in [("q4_k", 144usize, &[0usize, 2][..]), ("q6_k", 210, &[208][..])] {
            let (one, t4) = (m.load_function(&format!("mm_{name}")).unwrap(), m.load_function(&format!("mm_{name}_t4")).unwrap());
            for k in [768usize, 1024, 5120] {
                let rb = k / 256 * bb;
                let mut w: Vec<u8> = (0..n_rows * rb).map(|_| rnd() as u8).collect();
                for b in w.chunks_mut(bb) {
                    for &o in scales {
                        // Finite f16 scales around 2^-8.
                        b[o..o + 2].copy_from_slice(&(0x1C00u16 | (rnd() as u16 & 0x3FF)).to_le_bytes());
                    }
                }
                let w = s.clone_htod(&w).unwrap();
                for ntok in 2..=4usize {
                    let xs: Vec<f32> = (0..ntok * k).map(|_| (rnd() >> 40) as f32 / (1u64 << 23) as f32 - 1.0).collect();
                    let launch = |f: &CudaFunction, x: &[f32], nt: usize, gx: usize| -> Vec<f32> {
                        let (x, mut y) = (s.clone_htod(x).unwrap(), s.alloc_zeros::<f32>(nt * n_rows).unwrap());
                        let (rb, k, n, t) = (rb as u64, k as i32, n_rows as i32, nt as i32);
                        let cfg = LaunchConfig { grid_dim: (gx as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                        let mut b = s.launch_builder(f);
                        b.arg(&w).arg(&rb).arg(&k).arg(&x).arg(&mut y).arg(&n).arg(&t);
                        unsafe { b.launch(cfg) }.unwrap();
                        s.clone_dtoh(&y).unwrap()
                    };
                    let got = launch(&t4, &xs, ntok, n_rows.div_ceil(16));
                    for t in 0..ntok {
                        let want = launch(&one, &xs[t * k..(t + 1) * k], 1, n_rows.div_ceil(4));
                        for r in 0..n_rows {
                            let (a, b) = (want[r], got[t * n_rows + r]);
                            assert!(a.is_finite() && a.to_bits() == b.to_bits(), "{name} k {k} ntok {ntok} token {t} row {r}: 1-row {a} vs t4 {b}");
                        }
                    }
                }
            }
        }
    }
}
