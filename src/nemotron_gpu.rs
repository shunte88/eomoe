//! CUDA engine for nemotron_h_moe (Nemotron 3.5 Bolt), same layer math as the CPU reference
//! (src/nemotron.rs, whose weight map it loads): every weight but the routed experts resident in
//! VRAM (Mamba-2 NVFP4 projections, attention, latent projections, routers, shared experts, output
//! head); per MoE layer the latent rows and router logits come down, the CPU runs the routed
//! experts from the mapped GGUF (`CpuModel::experts`), and their weighted sum goes back up for
//! latent_up. One sequence; f16 KV cache in one contiguous page run. Nemotron 3 Nano has no
//! latent projections (its experts run at full width) and Q4_K / Q5_0 / Q8_0 weights.

use crate::gguf::{GgmlType, Gguf, TensorInfo};
use crate::nemotron::{Block, CpuModel};
use crate::qwen3moe::Engine;
use cudarc::driver::{result, sys::CUdeviceptr, CudaContext, CudaEvent, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PinnedHostSlice, PushKernelArg};
use cudarc::nvrtc::Ptx;
use std::sync::Arc;

static FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/eomoe.fatbin"));
type Ptr = CUdeviceptr;
const F: usize = 4;
/// Tokens per forward chunk: scratch, including chunk x n_vocab logits, is sized for this many.
const UB: usize = 1024;
/// A streamed prefill takes up to SB tokens per pass over the layers, in UB pieces per layer, so
/// each MoE layer's experts cross PCIe once per SB tokens; only the residual stream is SB long.
const SB: usize = 8192;
/// Logit rows per chunk when every row's logits are wanted (forward); forward_last computes one.
const LB: usize = 256;
/// Batches of at least this many tokens take the tiled GEMMs (Q8_0, F32).
const GEMM_MIN: usize = 16;
/// Chunks of at least this many tokens stream each MoE layer's routed experts (up to ~670 MB)
/// into VRAM and run them there; shorter ones run them on the CPU from the mapped GGUF. Streaming
/// costs ~1.9 s a pass, the CPU ~14 ms a token: even at ~130 (32 tokens: 1.84 -> 0.48 s).
const STREAM_MIN: usize = 128;
/// NVFP4 / IQ2_XXS batches below this many tokens take the int8-x matvecs (mm8_*).
const X8_TOK: usize = 2;
/// gemm8_iq2_xxs(_ids)'s dynamic shared memory: eomoe.cu G8_SMEM(GB_T / GB_TI, 1).
const G8_SMEM_T: usize = 8 * ((128 + 2 * 128) * 12 + 5 * 128 + 128 + 128);
const G8_SMEM_TI: usize = 8 * ((128 + 2 * 64) * 12 + 5 * 128 + 128 + 64);
/// gemm8_q5_0(_ids)'s: G8_SMEM with 6 raw words per row (gpu.rs g8_smem_rw(nt, 1, 6, false)).
const G8_SMEM_Q5_T: usize = 8 * ((128 + 2 * 128) * 12 + 6 * 128 + 128 + 128);
const G8_SMEM_Q5_TI: usize = 8 * ((128 + 2 * 64) * 12 + 6 * 128 + 128 + 64);
/// KV positions per page (kernels/eomoe.cu KV_PAGE): the page table maps page i to i.
const KV_PAGE: usize = 256;
/// Recurrent state snapshots kept by `checkpoint` (as gpu.rs).
const CKPTS: usize = 4;

#[derive(Clone, Copy)]
struct Mat {
    p: Ptr,
    ty: GgmlType,
    row_bytes: usize,
    k: usize,
    n_rows: usize,
}

enum DBlock {
    Mamba { ssm_in: Mat, in_scale: f32, conv: Ptr, conv_b: Ptr, dt_b: Ptr, a: Ptr, d: Ptr, norm: Ptr, out: Mat, out_scale: f32, conv_st: Ptr, ssm_st: Ptr },
    Attn { q: Mat, k: Mat, v: Mat, o: Mat, nkv: usize, kc: Ptr, vc: Ptr },
    /// `n`: ordinal among MoE layers (its staging half is n % 2); routed experts up [n_expert x ff
    /// rows of latent] then down [n_expert x latent rows of ff], of types `ty`; no latent
    /// projections (Nano): the experts run at full width.
    Moe { router: Mat, lat_down: Option<Mat>, lat_up: Option<Mat>, up_sh: Mat, down_sh: Mat, n: usize, ff: usize, urb: usize, drb: usize, ty: [GgmlType; 2] },
}

struct Kernels {
    mm_f32: CudaFunction,
    gemm_f32: CudaFunction,
    mm_q8_0: CudaFunction,
    mm_q8_0_t8: CudaFunction,
    gemm_q8_0: CudaFunction,
    mm_nvfp4: CudaFunction,
    mm_nvfp4_t8: CudaFunction,
    mm_iq2_xxs: CudaFunction,
    mm_iq2_xxs_t8: CudaFunction,
    mm_q4_k: CudaFunction,
    mm_q4_k_t8: CudaFunction,
    gemm_q4_k: CudaFunction,
    mm8_q5_0: CudaFunction,
    gemm8_q5_0: CudaFunction,
    mm8_q5_0_ids: CudaFunction,
    gemm8_q5_0_ids: CudaFunction,
    mm_q8_0_ids: CudaFunction,
    mm_q8_0_ids_t8: CudaFunction,
    rmsnorm: CudaFunction,
    add_inplace: CudaFunction,
    store_f16: CudaFunction,
    attention: CudaFunction,
    attention_tc: CudaFunction,
    attn_merge: CudaFunction,
    scale_inplace: CudaFunction,
    relu2: CudaFunction,
    mamba_conv: CudaFunction,
    mamba_scan: CudaFunction,
    /// Prefill (>= 32 tokens) form of mamba_scan.
    mamba_scan32: CudaFunction,
    mamba_gate_norm: CudaFunction,
    gemm8_iq2_xxs: CudaFunction,
    gemm_nvfp4: CudaFunction,
    gemm8_iq2_xxs_ids: CudaFunction,
    mm8_iq2_xxs: CudaFunction,
    mm8_iq2_xxs_ids: CudaFunction,
    mm8_nvfp4: CudaFunction,
    quant_x8: CudaFunction,
    gather_rows: CudaFunction,
    moe_combine: CudaFunction,
}

/// Device scratch, each sized for UB tokens.
struct Scratch {
    x: Ptr,
    h: Ptr,
    /// Mamba: [z | xBC | dt] rows; attention: q | k | v; MoE: the shared expert's up rows.
    big: Ptr,
    /// Mamba conv output rows [x | B | C]; MoE: latent rows.
    c: Ptr,
    /// Mamba scan output / attention output.
    y: Ptr,
    o: Ptr,
    rl: Ptr,
    logits: Ptr,
    /// Streamed experts: gathered latent rows, up rows, down rows, routing metadata.
    xg: Ptr,
    yu: Ptr,
    /// Bytes of yu (also the decode attention partials).
    yu_len: usize,
    yd: Ptr,
    meta: Ptr,
    /// quant_x8 rows for the int8-x matvecs and the IQ2_XXS int8 GEMMs: 2.25 bytes per float.
    x8: Ptr,
}

/// Streamed-expert staging: two halves, each one MoE layer's up | down tensors, filled on `copy`.
struct Stage {
    copy: Arc<CudaStream>,
    half: [Ptr; 2],
    /// Pinned host bounce buffers, MoE ordinal n in n % 3 (the mapped GGUF can't be registered:
    /// CUDA_ERROR_NOT_SUPPORTED), so the DMA runs at full PCIe speed; `host` is the base of each,
    /// owned by `_host`. Three, so filling n + 1 never waits on the copy of n - 1 still reading.
    host: [usize; 3],
    _host: [PinnedHostSlice<u8>; 3],
    /// Host buffer read (copy stream).
    hdone: [CudaEvent; 3],
    /// The background CPU copy into a host half: (MoE ordinal, done).
    job: std::cell::RefCell<Option<(usize, std::sync::mpsc::Receiver<()>)>>,
    /// Half filled (copy stream) / last read (main stream).
    ready: [CudaEvent; 2],
    free: [CudaEvent; 2],
    /// li of each MoE layer, in order.
    moe: Vec<usize>,
    hot: std::cell::RefCell<Hot>,
}

/// Hot routed experts in VRAM, the most-used of each MoE layer by routed-token counts since the
/// last reset; decode runs hits on the GPU while the CPU does the rest. Two tiers of slots per layer:
/// - slots 0..k1 in VRAM of their own: the top k1, copied device to device out of the staging half
///   while a streamed prefill has the layer there;
/// - slots k1..k in the staging halves (idle in decode): the next k - k1, uploaded from the mapped
///   GGUF at the first step after a streamed prefill (stale), dropped when a stream starts.
///
/// ponytail: counts only grow until a reset, no decay and no admission during decode; add both if
/// long generations drift away from the prompt's experts.
struct Hot {
    k1: usize,
    k: usize,
    /// Per MoE ordinal, per tier: base of its up slots, then of its down slots.
    base: Vec<[(Ptr, Ptr); 2]>,
    /// Per MoE ordinal: bytes of one expert's up / down.
    size: Vec<(usize, usize)>,
    /// Per MoE ordinal: slot of each expert / expert in each slot (-1: none).
    slot: Vec<Vec<i32>>,
    key: Vec<Vec<i32>>,
    count: Vec<Vec<u32>>,
    /// The staged tier wants an upload.
    stale: bool,
}

impl Hot {
    fn addr(&self, n: usize, i: usize) -> (Ptr, Ptr) {
        let (t, j) = if i < self.k1 { (0, i) } else { (1, i - self.k1) };
        let ((bu, bd), (su, sd)) = (self.base[n][t], self.size[n]);
        (bu + (j * su) as u64, bd + (j * sd) as u64)
    }

    /// Forget the staged tier (a stream is about to overwrite the staging halves).
    fn drop_staged(&mut self) {
        for (slot, key) in self.slot.iter_mut().zip(&mut self.key) {
            for kk in &mut key[self.k1..] {
                if *kk >= 0 {
                    slot[*kk as usize] = -1;
                }
                *kk = -1;
            }
        }
        self.stale = true;
    }
}

/// Nemotron 3.5 Bolt (nemotron_h_moe) on the GPU, one sequence: Mamba-2, attention and the
/// shared experts resident; routed experts on the CPU for short steps, streamed for prefill.
pub struct GpuModel {
    cpu: CpuModel,
    stream: Arc<CudaStream>,
    k: Kernels,
    layers: Vec<(Ptr, DBlock)>,
    out_norm: Ptr,
    output: Mat,
    pt: Ptr,
    s: Scratch,
    st: Stage,
    n_ctx: usize,
    n_past: usize,
    /// (position, every Mamba layer's conv + ssm state) saved by `checkpoint`, oldest first.
    ckpt: Vec<(usize, Vec<u8>)>,
    _bufs: Vec<CudaSlice<u8>>,
    /// Device memory this model holds.
    pub vram_bytes: usize,
}


/// Streamed rows for t tokens: t x n_used picks.
fn max_rows(t: usize, n_used: usize) -> usize {
    t * n_used
}

fn meta_bytes(np: usize, t: usize, n_used: usize) -> usize {
    np * 20 + (t + 1) * 4 + t * n_used * 8
}

fn err(e: impl std::fmt::Debug) -> String {
    format!("CUDA: {e:?}")
}

/// memcpy with non-temporal stores: the pinned bounce is written once and read only by the DMA,
/// so skipping the read-for-ownership saves a third of the copy's DRAM traffic (which the DMA
/// shares).
fn nt_copy(d: &mut [u8], s: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_sfence, _mm_stream_si128};
        let head = d.as_ptr().align_offset(16).min(d.len());
        d[..head].copy_from_slice(&s[..head]);
        let body = (d.len() - head) / 16 * 16;
        // SAFETY: SSE2 is baseline on x86_64; d[head..] is 16-aligned and both spans hold body bytes.
        unsafe {
            let (dp, sp) = (d.as_mut_ptr().add(head) as *mut __m128i, s.as_ptr().add(head) as *const __m128i);
            for i in 0..body / 16 {
                _mm_stream_si128(dp.add(i), _mm_loadu_si128(sp.add(i)));
            }
            _mm_sfence();
        }
        d[head + body..].copy_from_slice(&s[head + body..]);
    }
    #[cfg(not(target_arch = "x86_64"))]
    d.copy_from_slice(s);
}

impl GpuModel {
    /// Load `g` with room for n_ctx tokens of KV.
    pub fn new(g: Gguf, n_ctx: usize) -> Result<Self, String> {
        let cpu = CpuModel::new(g)?;
        if cpu.d_state != 128 {
            return Err(format!("nemotron_h: mamba_scan takes d_state 128, not {}", cpu.d_state));
        }
        let ctx = CudaContext::new(0).map_err(err)?;
        crate::gpu::check_device(&ctx)?;
        let stream = ctx.default_stream();
        let m = ctx.load_module(Ptx::from_binary(FATBIN.to_vec())).map_err(err)?;
        let f = |n: &str| m.load_function(n).map_err(err);
        let k = Kernels {
            mm_f32: f("mm_f32")?,
            gemm_f32: f("gemm_f32")?,
            mm_q8_0: f("mm_q8_0")?,
            mm_q8_0_t8: f("mm_q8_0_t8")?,
            gemm_q8_0: f("gemm_q8_0_h")?,
            mm_nvfp4: f("mm_nvfp4")?,
            mm_nvfp4_t8: f("mm_nvfp4_t8")?,
            mm_iq2_xxs: f("mm_iq2_xxs")?,
            mm_iq2_xxs_t8: f("mm_iq2_xxs_t8")?,
            mm_q4_k: f("mm_q4_k")?,
            mm_q4_k_t8: f("mm_q4_k_t8")?,
            gemm_q4_k: f("gemm_q4_k")?,
            mm8_q5_0: f("mm8_q5_0")?,
            gemm8_q5_0: f("gemm8_q5_0")?,
            mm8_q5_0_ids: f("mm8_q5_0_ids")?,
            gemm8_q5_0_ids: f("gemm8_q5_0_ids")?,
            mm_q8_0_ids: f("mm_q8_0_ids")?,
            mm_q8_0_ids_t8: f("mm_q8_0_ids_t8")?,
            rmsnorm: f("rmsnorm")?,
            add_inplace: f("add_inplace")?,
            store_f16: f("store_f16")?,
            attention: f("attention")?,
            attention_tc: f("attention_tc")?,
            attn_merge: f("attn_merge")?,
            scale_inplace: f("scale_inplace")?,
            relu2: f("relu2")?,
            mamba_conv: f("mamba_conv")?,
            mamba_scan: f("mamba_scan")?,
            mamba_scan32: f("mamba_scan32")?,
            mamba_gate_norm: f("mamba_gate_norm")?,
            gemm8_iq2_xxs: f("gemm8_iq2_xxs")?,
            gemm_nvfp4: f("gemm_nvfp4")?,
            gemm8_iq2_xxs_ids: f("gemm8_iq2_xxs_ids")?,
            mm8_iq2_xxs: f("mm8_iq2_xxs")?,
            mm8_iq2_xxs_ids: f("mm8_iq2_xxs_ids")?,
            mm8_nvfp4: f("mm8_nvfp4")?,
            quant_x8: f("quant_x8")?,
            gather_rows: f("gather_rows")?,
            moe_combine: f("moe_combine")?,
        };
        let n_ctx = n_ctx.next_multiple_of(KV_PAGE);
        let mut bufs = vec![];
        let mut vram = 0usize;
        let mut alloc = |bytes: usize| -> Result<Ptr, String> {
            let b = stream.alloc_zeros::<u8>(bytes.max(1)).map_err(err)?;
            let p = b.device_ptr(&stream).0;
            bufs.push(b);
            vram += bytes;
            Ok(p)
        };
        let g = &cpu.g;
        let up_bytes = |alloc: &mut dyn FnMut(usize) -> Result<Ptr, String>, b: &[u8]| -> Result<Ptr, String> {
            let p = alloc(b.len())?;
            unsafe { result::memcpy_htod_sync(p, b) }.map_err(err)?;
            Ok(p)
        };
        let mat = |alloc: &mut dyn FnMut(usize) -> Result<Ptr, String>, t: &TensorInfo| -> Result<Mat, String> {
            let n_rows = t.size / t.row_bytes();
            // ponytail: Q5_1 (Nano's shared expert up) has no kernel, so it is re-encoded as Q8_0
            // (more VRAM, tiny re-quant loss); add a Q5_1 kernel if a model leans on it.
            if t.ty == GgmlType::Q5_1 {
                let q = crate::quant::to_q8_0(t.ty, g.data(t));
                return Ok(Mat { p: up_bytes(alloc, &q)?, ty: GgmlType::Q8_0, row_bytes: q.len() / n_rows, k: t.dims[0] as usize, n_rows });
            }
            if !matches!(t.ty, GgmlType::F32 | GgmlType::Q8_0 | GgmlType::NVFP4 | GgmlType::IQ2_XXS | GgmlType::Q4_K | GgmlType::Q5_0) {
                return Err(format!("{}: no CUDA kernel for {:?}", t.name, t.ty));
            }
            let p = up_bytes(alloc, g.data(t))?;
            Ok(Mat { p, ty: t.ty, row_bytes: t.row_bytes(), k: t.dims[0] as usize, n_rows })
        };
        let (di, ds, ng, dc) = (cpu.d_inner, cpu.d_state, cpu.n_group, cpu.d_conv);
        let nc = di + 2 * ng * ds;
        let mut layers = vec![];
        let mut widest = cpu.n_embd;
        let (mut moe, mut stage_bytes, mut ff_max, mut n_expert_max) = (vec![], 0, 0, 0);
        for (li, l) in cpu.layers.iter().enumerate() {
            let norm = up_bytes(&mut alloc, g.data(&l.norm))?;
            let b = match &l.block {
                Block::Mamba(m) => {
                    let ssm_in = mat(&mut alloc, &m.ssm_in)?;
                    widest = widest.max(ssm_in.n_rows);
                    DBlock::Mamba {
                        ssm_in,
                        in_scale: m.in_scale,
                        conv: up_bytes(&mut alloc, g.data(&m.conv))?,
                        conv_b: up_bytes(&mut alloc, g.data(&m.conv_b))?,
                        dt_b: up_bytes(&mut alloc, g.data(&m.dt_b))?,
                        a: up_bytes(&mut alloc, g.data(&m.a))?,
                        d: up_bytes(&mut alloc, g.data(&m.d))?,
                        norm: up_bytes(&mut alloc, g.data(&m.norm))?,
                        out: mat(&mut alloc, &m.out)?,
                        out_scale: m.out_scale,
                        conv_st: alloc((dc - 1) * nc * F)?,
                        ssm_st: alloc(di * ds * F)?,
                    }
                }
                Block::Attn { wq, wk, wv, wo, n_kv } => {
                    let kvd = n_kv * cpu.head_dim;
                    DBlock::Attn {
                        q: mat(&mut alloc, wq)?,
                        k: mat(&mut alloc, wk)?,
                        v: mat(&mut alloc, wv)?,
                        o: mat(&mut alloc, wo)?,
                        nkv: *n_kv,
                        kc: alloc(n_ctx * kvd * 2)?,
                        vc: alloc(n_ctx * kvd * 2)?,
                    }
                }
                Block::Moe(m) => {
                    if [m.up.ty, m.down.ty].iter().any(|t| !matches!(t, GgmlType::IQ2_XXS | GgmlType::Q5_0 | GgmlType::Q8_0)) {
                        return Err(format!("nemotron_h: routed experts take IQ2_XXS, Q5_0 or Q8_0, not {:?}/{:?}", m.up.ty, m.down.ty));
                    }
                    let up_sh = mat(&mut alloc, &m.up_sh)?;
                    let ff = m.up.dims[1] as usize;
                    stage_bytes = stage_bytes.max(m.up.size + m.down.size);
                    (ff_max, n_expert_max) = (ff_max.max(ff), n_expert_max.max(m.up.dims[2] as usize));
                    moe.push(li);
                    widest = widest.max(up_sh.n_rows);
                    DBlock::Moe {
                        router: mat(&mut alloc, &m.router)?,
                        lat_down: m.latent_down.as_ref().map(|t| mat(&mut alloc, t)).transpose()?,
                        lat_up: m.latent_up.as_ref().map(|t| mat(&mut alloc, t)).transpose()?,
                        up_sh,
                        down_sh: mat(&mut alloc, &m.down_sh)?,
                        n: moe.len() - 1,
                        ff,
                        urb: m.up.row_bytes(),
                        drb: m.down.row_bytes(),
                        ty: [m.up.ty, m.down.ty],
                    }
                }
            };
            layers.push((norm, b));
        }
        let out_norm = up_bytes(&mut alloc, g.data(&cpu.out_norm))?;
        let output = mat(&mut alloc, &cpu.output)?;
        let pages: Vec<i32> = (0..(n_ctx / KV_PAGE) as i32).collect();
        let pt = alloc(pages.len() * 4)?;
        unsafe { result::memcpy_htod_sync(pt, &pages[..]) }.map_err(err)?;
        let e = cpu.n_embd;
        let n_used = cpu.layers.iter().filter_map(|l| if let Block::Moe(m) = &l.block { Some(m.n_expert_used) } else { None }).max().unwrap_or(0);
        let (np, le) = (max_rows(UB, n_used), cpu.layers.iter().find_map(|l| if let Block::Moe(m) = &l.block { Some(m.latent_down.as_ref().map_or(e, |w| w.dims[1] as usize)) } else { None }).unwrap_or(0));
        let s = Scratch {
            x: alloc(SB * e * F)?,
            h: alloc(UB * e * F)?,
            big: alloc(UB * widest * F)?,
            c: alloc(UB * nc.max(e) * F)?,
            y: alloc(UB * di.max(cpu.n_head * cpu.head_dim) * F)?,
            o: alloc(UB * e * F)?,
            rl: alloc(UB * n_expert_max * F)?,
            logits: alloc(LB * output.n_rows * F)?,
            xg: alloc(np * le * F)?,
            yu: alloc(np * ff_max * F)?,
            yu_len: np * ff_max * F,
            yd: alloc(np * le * F)?,
            meta: alloc(meta_bytes(np, UB, n_used))?,
            x8: alloc((UB * di.max(widest)).max(np * le.max(ff_max)) * 18 / 8)?,
        };
        let ev = || ctx.new_event(None).map_err(err);
        let pin = || unsafe { ctx.alloc_pinned_with_flags::<u8>(stage_bytes, 0) }.map_err(err);
        let _host = [pin()?, pin()?, pin()?];
        let host = [_host[0].as_ptr().map_err(err)? as usize, _host[1].as_ptr().map_err(err)? as usize, _host[2].as_ptr().map_err(err)? as usize];
        let (copy, half) = (ctx.new_stream().map_err(err)?, [alloc(stage_bytes)?, alloc(stage_bytes)?]);
        // Hot experts: tier 0 in what VRAM is left past the desktop reserve, tier 1 packed into
        // the staging halves (a layer's slots within one half); the same k slots per layer.
        let moes: Vec<_> = moe.iter().map(|&li| match &cpu.layers[li].block { Block::Moe(m) => m, _ => unreachable!() }).collect();
        let size: Vec<(usize, usize)> = moes.iter().map(|m| (m.up.size / m.up.dims[2] as usize, m.down.size / m.down.dims[2] as usize)).collect();
        let per_k: usize = size.iter().map(|(u, d)| u + d).sum::<usize>().max(1);
        let n_min = moes.iter().map(|m| m.up.dims[2] as usize).min().unwrap_or(0);
        let free = result::mem_get_info().map_err(err)?.0.saturating_sub(crate::gpu::VRAM_RESERVE + (64 << 20));
        let k1 = (free / per_k).min(n_min);
        let pack = |k2: usize| -> Option<Vec<(Ptr, Ptr)>> {
            let (mut h, mut off, mut v) = (0, 0, vec![]);
            for &(u, d) in &size {
                if off + k2 * (u + d) > stage_bytes {
                    (h, off) = (h + 1, 0);
                }
                if h > 1 || k2 * (u + d) > stage_bytes {
                    return None;
                }
                let b = half[h] + off as u64;
                v.push((b, b + (k2 * u) as u64));
                off += k2 * (u + d);
            }
            Some(v)
        };
        let k2 = (0..=(n_min - k1).min(2 * stage_bytes / per_k)).rev().find(|&k2| pack(k2).is_some()).unwrap_or(0);
        let tier1 = pack(k2).unwrap_or_default();
        let mut base = vec![];
        for (n, &(u, d)) in size.iter().enumerate() {
            let b = if k1 > 0 { alloc(k1 * (u + d))? } else { 0 };
            base.push([(b, b + (k1 * u) as u64), tier1.get(n).copied().unwrap_or((0, 0))]);
        }
        let hot = Hot {
            k1,
            k: k1 + k2,
            base,
            size,
            slot: moes.iter().map(|m| vec![-1; m.up.dims[2] as usize]).collect(),
            key: moes.iter().map(|_| vec![-1; k1 + k2]).collect(),
            count: moes.iter().map(|m| vec![0; m.up.dims[2] as usize]).collect(),
            stale: false,
        };
        log::info!("nemotron_h: {} hot experts per MoE layer ({k1} in {} MiB of their own, {k2} in the idle staging halves)", k1 + k2, (k1 * per_k) >> 20);
        let st = Stage { copy, half, host, _host, job: Default::default(), hdone: [ev()?, ev()?, ev()?], ready: [ev()?, ev()?], free: [ev()?, ev()?], moe, hot: hot.into() };
        drop(alloc);
        Ok(Self { cpu, stream, k, layers, out_norm, output, pt, s, st, n_ctx, n_past: 0, ckpt: vec![], _bufs: bufs, vram_bytes: vram })
    }

    fn mm(&self, m: &Mat, x: Ptr, y: Ptr, ntok: usize) {
        let (p, rb, k, n, ti) = (m.p, m.row_bytes as u64, m.k as i32, m.n_rows as i32, ntok as i32);
        let big = ntok >= GEMM_MIN;
        match m.ty {
            GgmlType::F32 if big && m.k.is_multiple_of(16) => launch!(self, self.k.gemm_f32, (m.n_rows.div_ceil(64) as u32, ntok.div_ceil(64) as u32, 1), 256, [p, rb, k, x, y, n, ti]),
            GgmlType::F32 => launch!(self, self.k.mm_f32, (m.n_rows as u32, ntok as u32, 1), 256, [p, rb, k, x, y, n]),
            GgmlType::Q8_0 if big => launch!(self, self.k.gemm_q8_0, (m.n_rows.div_ceil(128) as u32, ntok.div_ceil(128) as u32, 1), 256, [p, rb, k, x, y, n, ti]),
            GgmlType::Q4_K if big => launch!(self, self.k.gemm_q4_k, (m.n_rows.div_ceil(128) as u32, ntok.div_ceil(128) as u32, 1), 256, [p, rb, k, x, y, n, ti]),
            GgmlType::Q5_0 if big => {
                let (x8, yst) = (self.quant_x8(x, m.k, ntok), n);
                launch!(self, self.k.gemm8_q5_0, (m.n_rows.div_ceil(128) as u32, ntok.div_ceil(128) as u32, 1), 256, G8_SMEM_Q5_T, [p, rb, k, x8, y, n, ti, yst]);
            }
            GgmlType::Q5_0 => {
                let x8 = self.quant_x8(x, m.k, ntok);
                launch!(self, self.k.mm8_q5_0, (m.n_rows.div_ceil(16) as u32, ntok as u32, 1), 128, [p, rb, k, x8, y, n, ti]);
            }
            GgmlType::NVFP4 if big => launch!(self, self.k.gemm_nvfp4, (m.n_rows.div_ceil(128) as u32, ntok.div_ceil(128) as u32, 1), 256, [p, rb, k, x, y, n, ti]),
            GgmlType::IQ2_XXS if big => {
                let (x8, yst) = (self.quant_x8(x, m.k, ntok), n);
                launch!(self, self.k.gemm8_iq2_xxs, (m.n_rows.div_ceil(128) as u32, ntok.div_ceil(128) as u32, 1), 256, G8_SMEM_T, [p, rb, k, x8, y, n, ti, yst]);
            }
            GgmlType::NVFP4 | GgmlType::IQ2_XXS if ntok < X8_TOK => {
                let x8 = self.quant_x8(x, m.k, ntok);
                let f = if m.ty == GgmlType::NVFP4 { &self.k.mm8_nvfp4 } else { &self.k.mm8_iq2_xxs };
                launch!(self, *f, (m.n_rows.div_ceil(16) as u32, ntok as u32, 1), 128, [p, rb, k, x8, y, n, ti]);
            }
            ty => {
                let f = match (ty, ntok) {
                    (GgmlType::Q8_0, 1) => &self.k.mm_q8_0,
                    (GgmlType::Q8_0, _) => &self.k.mm_q8_0_t8,
                    (GgmlType::NVFP4, 1) => &self.k.mm_nvfp4,
                    (GgmlType::NVFP4, _) => &self.k.mm_nvfp4_t8,
                    (GgmlType::IQ2_XXS, 1) => &self.k.mm_iq2_xxs,
                    (GgmlType::IQ2_XXS, _) => &self.k.mm_iq2_xxs_t8,
                    (GgmlType::Q4_K, 1) => &self.k.mm_q4_k,
                    (GgmlType::Q4_K, _) => &self.k.mm_q4_k_t8,
                    (t, _) => unreachable!("checked at load: {t:?}"),
                };
                let gy = if ntok == 1 { 1 } else { ntok.div_ceil(8) };
                launch!(self, *f, (m.n_rows.div_ceil(4) as u32, gy as u32, 1), 128, [p, rb, k, x, y, n, ti]);
            }
        }
    }

    /// x (ntok rows of k) quantized for the int8 kernels (quant_x8, a scale per 32) into s.x8.
    fn quant_x8(&self, x: Ptr, k: usize, ntok: usize) -> Ptr {
        let (x8, ki, ti, one) = (self.s.x8, k as i32, ntok as i32, 1i32);
        launch!(self, self.k.quant_x8, (k.div_ceil(256) as u32, ntok as u32, 1), 64, [x, x8, ki, ti, one]);
        x8
    }

    fn scale(&self, x: Ptr, s: f32, n: usize) {
        if s != 1.0 {
            let ni = n as i32;
            launch!(self, self.k.scale_inplace, (n.div_ceil(256) as u32, 1, 1), 256, [x, s, ni]);
        }
    }

    fn add(&self, x: Ptr, y: Ptr, n: usize) {
        let ni = n as i32;
        launch!(self, self.k.add_inplace, (n.div_ceil(256) as u32, 1, 1), 256, [x, y, ni]);
    }

    fn dtoh(&self, src: Ptr, n: usize) -> Vec<f32> {
        let mut v = vec![0f32; n];
        self.stream.synchronize().expect("sync");
        unsafe { result::memcpy_dtoh_sync(&mut v, src) }.expect("dtoh");
        v
    }

    fn htod(&self, dst: Ptr, v: &[f32]) {
        self.stream.synchronize().expect("sync");
        unsafe { result::memcpy_htod_sync(dst, v) }.expect("htod");
    }

    /// Start copying MoE layer n's routed experts (up | down) from the mapped GGUF into pinned host
    /// buffer n % 3, on the CPU pool in the background, once that half's last DMA is done. CUDA calls
    /// stay on this thread.
    fn fill(&self, n: usize) {
        let (st, h) = (&self.st, n % 3);
        let Block::Moe(m) = &self.cpu.layers[st.moe[n]].block else { unreachable!() };
        st.hdone[h].synchronize().expect("sync");
        let (up, down) = (self.cpu.g.data(&m.up), self.cpu.g.data(&m.down));
        let (pu, lu, pd, ld, dst) = (up.as_ptr() as usize, up.len(), down.as_ptr() as usize, down.len(), st.host[h]);
        let (tx, rx) = std::sync::mpsc::channel();
        crate::cpu_moe::pool().spawn(move || {
            use rayon::prelude::*;
            const C: usize = 4 << 20;
            // SAFETY: the mapping outlives the job (prefetch joins it before the next use or
            // drop), host half h holds stage_bytes >= lu + ld, and no DMA reads it until then.
            let (up, down) = unsafe { (std::slice::from_raw_parts(pu as *const u8, lu), std::slice::from_raw_parts(pd as *const u8, ld)) };
            let host = unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, lu + ld) };
            let (hu, hd) = host.split_at_mut(lu);
            hu.par_chunks_mut(C).zip(up.par_chunks(C)).chain(hd.par_chunks_mut(C).zip(down.par_chunks(C))).for_each(|(d, s)| nt_copy(d, s));
            tx.send(()).ok();
        });
        *st.job.borrow_mut() = Some((n, rx));
    }

    /// Upload MoE layer n's routed experts into staging half n % 2 (copy stream; ready[h]) once
    /// the layer that last read it is done (free[h]), then start filling layer n + 1's host half.
    fn prefetch(&self, n: usize) {
        let (st, h) = (&self.st, n % 2);
        let pending = st.job.borrow_mut().take();
        let rx = match pending {
            Some((j, rx)) if j == n => rx,
            other => {
                if let Some((_, rx)) = other {
                    rx.recv().ok();
                }
                self.fill(n);
                st.job.borrow_mut().take().unwrap().1
            }
        };
        rx.recv().expect("expert copy job");
        let Block::Moe(m) = &self.cpu.layers[st.moe[n]].block else { unreachable!() };
        let len = self.cpu.g.data(&m.up).len() + self.cpu.g.data(&m.down).len();
        st.copy.wait(&st.free[h]).expect("wait");
        // SAFETY: host[n % 3] is pinned, holds the filled layer, and is not written until hdone.
        let host = unsafe { std::slice::from_raw_parts(st.host[n % 3] as *const u8, len) };
        unsafe { result::memcpy_htod_async(st.half[h], host, st.copy.cu_stream()) }.expect("htod async");
        st.ready[h].record(&st.copy).expect("record");
        st.hdone[n % 3].record(&st.copy).expect("record");
        if n + 1 < st.moe.len() {
            self.fill(n + 1);
        }
    }

    /// Expert GEMMs over the (token, expert) rows of `assign`, expert e's up / down weights at
    /// `at(e)`: latent rows gathered from s.c, outputs in s.yd. Rows are grouped by expert
    /// (gemm8_iq2_xxs_ids takes each expert's run within a tile as its own pass). Waits on `ready`
    /// before reading weights. Returns moe_combine's (off, rows, ws).
    #[allow(clippy::too_many_arguments)]
    fn expert_rows(&self, assign: &[Vec<(usize, f32)>], at: impl Fn(usize) -> (Ptr, Ptr), ff: usize, urb: usize, drb: usize, ty: [GgmlType; 2], le: usize, tn: usize, ready: Option<&CudaEvent>) -> [Ptr; 3] {
        let s = &self.s;
        let (mut idx, mut wu, mut wd) = (vec![], vec![], vec![]);
        let mut per_tok: Vec<Vec<(i32, f32)>> = vec![vec![]; tn];
        for (ex, toks) in assign.iter().enumerate().filter(|(_, t)| !t.is_empty()) {
            for &(ti, w) in toks {
                per_tok[ti].push((idx.len() as i32, w));
                idx.push(ti as i32);
            }
            let (u, d) = at(ex);
            wu.resize(idx.len(), u);
            wd.resize(idx.len(), d);
        }
        let np = idx.len();
        let mut off = vec![0i32];
        let (mut rows, mut ws) = (vec![], vec![]);
        for &(r, w) in per_tok.iter().flatten() {
            rows.push(r);
            ws.push(w);
        }
        off.extend(per_tok.iter().scan(0, |n, p| {
            *n += p.len() as i32;
            Some(*n)
        }));
        // meta: wu | wd (u64) | idx | off | rows (i32) | ws (f32). Stream-ordered: a pageable
        // async copy is staged before the call returns, and s.meta's last readers run before it.
        let mut blob: Vec<u8> = vec![];
        blob.extend(wu.iter().chain(&wd).flat_map(|v| v.to_le_bytes()));
        blob.extend(idx.iter().chain(&off).chain(&rows).flat_map(|v| v.to_le_bytes()));
        blob.extend(ws.iter().flat_map(|v| v.to_le_bytes()));
        unsafe { result::memcpy_htod_async(s.meta, &blob[..], self.stream.cu_stream()) }.expect("htod");
        let m = s.meta;
        let (pwu, pwd, pidx) = (m, m + (np * 8) as u64, m + (np * 16) as u64);
        let (poff, prows) = (pidx + (np * 4) as u64, pidx + ((np + tn + 1) * 4) as u64);
        let pws = prows + (rows.len() * 4) as u64;
        let (xg, yu, yd, lat, lei) = (s.xg, s.yu, s.yd, s.c, le as i32);
        launch!(self, self.k.gather_rows, (np as u32, 1, 1), 256, [xg, lat, pidx, lei]);
        if let Some(ev) = ready {
            self.stream.wait(ev).expect("wait");
        }
        self.mm_ids(ty[0], pwu, urb, le, xg, yu, ff, np);
        let n2 = (np * ff) as i32;
        launch!(self, self.k.relu2, ((np * ff).div_ceil(256) as u32, 1, 1), 256, [yu, n2]);
        self.mm_ids(ty[1], pwd, drb, ff, yu, yd, le, np);
        [poff, prows, pws]
    }

    /// Grouped expert matmul: np gathered rows of k floats at x, row j against the n_rows rows of
    /// type ty at wp[j], into y. Few rows (decode hits): a matvec per row; the GEMM's tiles would
    /// sit mostly idle.
    #[allow(clippy::too_many_arguments)]
    fn mm_ids(&self, ty: GgmlType, wp: Ptr, rb: usize, k: usize, x: Ptr, y: Ptr, n_rows: usize, np: usize) {
        let (z, rb, ki, n, npi, few) = (0u64, rb as u64, k as i32, n_rows as i32, np as i32, np < GEMM_MIN);
        if ty == GgmlType::Q8_0 {
            let (f, gy) = if few { (&self.k.mm_q8_0_ids, np) } else { (&self.k.mm_q8_0_ids_t8, np.div_ceil(8)) };
            return launch!(self, *f, (n_rows.div_ceil(4) as u32, gy as u32, 1), 128, [wp, z, rb, ki, x, y, n, npi]);
        }
        let x8 = self.quant_x8(x, k, np);
        let (mv, gemm, smem) = match ty {
            GgmlType::Q5_0 => (&self.k.mm8_q5_0_ids, &self.k.gemm8_q5_0_ids, G8_SMEM_Q5_TI),
            _ => (&self.k.mm8_iq2_xxs_ids, &self.k.gemm8_iq2_xxs_ids, G8_SMEM_TI),
        };
        if few {
            launch!(self, *mv, (n_rows.div_ceil(16) as u32, np as u32, 1), 128, [wp, z, rb, ki, x8, y, n, npi]);
        } else {
            launch!(self, *gemm, (n_rows.div_ceil(128) as u32, np.div_ceil(64) as u32, 1), 128, smem, [wp, z, rb, ki, x8, y, n, npi]);
        }
    }

    /// Routed experts of MoE layer li (ordinal n) on the GPU from its staging half: latent rows in
    /// s.c, their weighted sum back into s.c. Also refreshes the layer's hot experts from the half.
    #[allow(clippy::too_many_arguments)]
    fn experts_streamed(&self, li: usize, n: usize, rl: &[f32], ff: usize, urb: usize, drb: usize, ty: [GgmlType; 2], le: usize, tn: usize, last: bool) {
        let (s, st, h) = (&self.s, &self.st, n % 2);
        let assign = self.cpu.assign(li, rl);
        let (base_up, base_dn) = (st.half[h], st.half[h] + (assign.len() * ff * urb) as u64);
        let at = |e: usize| (base_up + (e * ff * urb) as u64, base_dn + (e * le * drb) as u64);
        let [poff, prows, pws] = self.expert_rows(&assign, at, ff, urb, drb, ty, le, tn, Some(&st.ready[h]));
        self.refresh_hot(n, &assign, at);
        let (lat, yd, lei) = (s.c, s.yd, le as i32);
        unsafe { result::memset_d8_async(lat, 0, tn * le * F, self.stream.cu_stream()) }.expect("memset");
        launch!(self, self.k.moe_combine, (tn as u32, 1, 1), 256, [lat, yd, poff, prows, pws, lei]);
        if !last {
            return;
        }
        st.free[h].record(&self.stream).expect("record");
        // Two ahead: half h is free once this layer's GEMMs are done, so n + 2's copy overlaps
        // the next Mamba layer and MoE layer n + 1.
        if n + 2 < st.moe.len() {
            self.prefetch(n + 2);
        }
    }

    /// Count this chunk's routed tokens and copy the layer's top-k experts that aren't resident
    /// into slots not holding a top-k expert (main stream, before the half is released).
    fn refresh_hot(&self, n: usize, assign: &[Vec<(usize, f32)>], at: impl Fn(usize) -> (Ptr, Ptr)) {
        let mut hot = self.st.hot.borrow_mut();
        let k1 = hot.k1;
        if k1 == 0 {
            return;
        }
        let ((ub, db), cs) = (hot.size[n], self.stream.cu_stream());
        hot.count[n].iter_mut().zip(assign).for_each(|(c, t)| *c += t.len() as u32);
        let mut order: Vec<usize> = (0..hot.count[n].len()).collect();
        order.sort_by_key(|&e| std::cmp::Reverse(hot.count[n][e]));
        let top = &order[..k1];
        // The staged tier was dropped when this stream began: residents are all in tier 0.
        let mut keep = vec![false; k1];
        top.iter().filter(|&&e| hot.slot[n][e] >= 0).for_each(|&e| keep[hot.slot[n][e] as usize] = true);
        let mut free = (0..k1).filter(|&i| !keep[i]);
        let missing: Vec<usize> = top.iter().copied().filter(|&e| hot.slot[n][e] < 0).collect();
        for e in missing {
            let i = free.next().expect("a free slot per non-resident top-k1 expert");
            let old = hot.key[n][i];
            if old >= 0 {
                hot.slot[n][old as usize] = -1;
            }
            (hot.key[n][i], hot.slot[n][e]) = (e as i32, i as i32);
            let ((du, dd), (u, d)) = (hot.addr(n, i), at(e));
            unsafe { result::memcpy_dtod_async(du, u, ub, cs) }.expect("dtod");
            unsafe { result::memcpy_dtod_async(dd, d, db, cs) }.expect("dtod");
        }
    }

    /// Upload the staged tier: per layer the most-used experts not in tier 0, from the mapped GGUF.
    fn load_staged(&self) {
        let mut hot = self.st.hot.borrow_mut();
        hot.stale = false;
        if hot.k == hot.k1 {
            return;
        }
        // Nothing may still read or fill the halves.
        self.stream.synchronize().expect("sync");
        self.st.copy.synchronize().expect("sync");
        if let Some((_, rx)) = self.st.job.borrow_mut().take() {
            rx.recv().ok();
        }
        for (n, &li) in self.st.moe.iter().enumerate() {
            let Block::Moe(m) = &self.cpu.layers[li].block else { unreachable!() };
            let ((ub, db), (wu, wd)) = (hot.size[n], (self.cpu.g.data(&m.up), self.cpu.g.data(&m.down)));
            let mut order: Vec<usize> = (0..hot.count[n].len()).filter(|&e| hot.slot[n][e] < 0).collect();
            order.sort_by_key(|&e| std::cmp::Reverse(hot.count[n][e]));
            for (i, &e) in (hot.k1..hot.k).zip(&order) {
                (hot.key[n][i], hot.slot[n][e]) = (e as i32, i as i32);
                let (du, dd) = hot.addr(n, i);
                unsafe { result::memcpy_htod_sync(du, &wu[e * ub..][..ub]) }.expect("htod");
                unsafe { result::memcpy_htod_sync(dd, &wd[e * db..][..db]) }.expect("htod");
            }
        }
    }

    /// Routed experts of MoE layer li (ordinal n), few tokens: the hot ones on the GPU while the
    /// CPU does the rest; the weighted sum into s.c.
    #[allow(clippy::too_many_arguments)]
    fn experts_split(&self, li: usize, n: usize, lat: &[f32], rl: &[f32], ff: usize, urb: usize, drb: usize, ty: [GgmlType; 2], le: usize, tn: usize) {
        let mut assign = self.cpu.assign(li, rl);
        let hot = self.st.hot.borrow();
        let mut hits = vec![vec![]; assign.len()];
        for (e, t) in assign.iter_mut().enumerate().filter(|(e, _)| hot.slot[n][*e] >= 0) {
            hits[e] = std::mem::take(t);
        }
        let comb = hits.iter().any(|t| !t.is_empty()).then(|| {
            let at = |e: usize| hot.addr(n, hot.slot[n][e] as usize);
            self.expert_rows(&hits, at, ff, urb, drb, ty, le, tn, None)
        });
        let acc = self.cpu.experts_of(li, lat, &assign);
        self.htod(self.s.c, &acc);
        if let Some([poff, prows, pws]) = comb {
            let (lat, yd, lei) = (self.s.c, self.s.yd, le as i32);
            launch!(self, self.k.moe_combine, (tn as u32, 1, 1), 256, [lat, yd, poff, prows, pws, lei]);
        }
    }

    /// One chunk of tn <= SB tokens (each layer in UB pieces) at position n_past: logits into s.logits, of every row
    /// (all; tn <= LB) or the last.
    fn chunk(&mut self, tokens: &[u32], all: bool) {
        let (c, s) = (&self.cpu, &self.s);
        let (e, tn) = (c.n_embd, tokens.len());
        let total = tn;
        let mut x = vec![0f32; tn * e];
        for (r, &t) in x.chunks_exact_mut(e).zip(tokens) {
            crate::quant::dequant_row(c.tok_embd.ty, c.g.row(&c.tok_embd, t as usize), r);
        }
        self.htod(s.x, &x);
        let (di, ds, nh, ng, dc) = (c.d_inner, c.d_state, c.n_ssm_head, c.n_group, c.d_conv);
        let nc = di + 2 * ng * ds;
        let (eps, ei, tg) = (c.eps, e as i32, tn as u32);
        let stream = tn >= STREAM_MIN;
        if !stream && self.st.hot.borrow().stale {
            self.load_staged();
        }
        if stream {
            self.st.hot.borrow_mut().drop_staged();
            self.prefetch(0);
            if self.st.moe.len() > 1 {
                self.prefetch(1);
            }
        }
        for (li, (norm, b)) in self.layers.iter().enumerate() {
            for off in (0..total).step_by(UB) {
                let tn = (total - off).min(UB);
                let (tg, xs, pos) = (tn as u32, s.x + (off * e * F) as u64, self.n_past + off);
                let (x, h, wn) = (xs, s.h, *norm);
                launch!(self, self.k.rmsnorm, (tg, 1, 1), 256, [h, x, wn, ei, eps]);
                match b {
                    DBlock::Mamba { ssm_in, in_scale, conv, conv_b, dt_b, a, d, norm, out, out_scale, conv_st, ssm_st } => {
                        let np = ssm_in.n_rows;
                        self.mm(ssm_in, h, s.big, tn);
                        self.scale(s.big, *in_scale, tn * np);
                        let (cv, inp, ins, st, w, bb, chi, ni, kci) = (s.c, s.big + (di * F) as u64, np as i32, *conv_st, *conv, *conv_b, nc as i32, tn as i32, dc as i32);
                        launch!(self, self.k.mamba_conv, (nc.div_ceil(256) as u32, 1, 1), 256, [cv, inp, ins, st, w, bb, chi, ni, kci]);
                        let (y, dt, dtb, aa, dd, ss) = (s.y, s.big + ((di + nc) * F) as u64, *dt_b, *a, *d, *ssm_st);
                        let (nhi, hdi, ngi) = (nh as i32, (di / nh) as i32, ng as i32);
                        let scan = if tn >= 32 { &self.k.mamba_scan32 } else { &self.k.mamba_scan };
                        launch!(self, *scan, (di.div_ceil(8) as u32, 1, 1), 256, [y, cv, chi, dt, ins, dtb, aa, dd, ss, nhi, hdi, ngi, ni]);
                        let (z, nw, dii, gs) = (s.big, *norm, di as i32, (di / ng) as i32);
                        launch!(self, self.k.mamba_gate_norm, ((tn * ng) as u32, 1, 1), 256, [y, z, ins, nw, dii, gs, eps]);
                        self.mm(out, s.y, s.o, tn);
                        self.scale(s.o, *out_scale, tn * e);
                        self.add(xs, s.o, tn * e);
                    }
                    DBlock::Attn { q, k, v, o, nkv, kc, vc } => {
                        let (hd, nhq) = (c.head_dim, c.n_head);
                        let kvd = nkv * hd;
                        let (qp, kp, vp) = (s.big, s.big + (tn * nhq * hd * F) as u64, s.big + (tn * (nhq * hd + kvd) * F) as u64);
                        self.mm(q, h, qp, tn);
                        self.mm(k, h, kp, tn);
                        self.mm(v, h, vp, tn);
                        let (kd, vd, n16) = (*kc + (pos * kvd * 2) as u64, *vc + (pos * kvd * 2) as u64, (tn * kvd) as i32);
                        let g16 = ((tn * kvd).div_ceil(256) as u32, 1, 1);
                        launch!(self, self.k.store_f16, g16, 256, [kd, kp, n16]);
                        launch!(self, self.k.store_f16, g16, 256, [vd, vp, n16]);
                        let (kcc, vcc, pt, att) = (*kc, *vc, self.pt, s.y);
                        let (nhi, nkvi, hdi, pos0, scale, z, win) = (nhq as i32, *nkv as i32, hd as i32, pos as i32, 1.0 / (hd as f32).sqrt(), 0u64, 0i32);
                        if hd == 128 && nhq / *nkv <= 64 {
                            // Tensor-core flash attention. Few tokens: the positions split over
                            // blocks (64 each, partials in s.yu, idle here), merged after.
                            let (gy, ti) = (tn.div_ceil(64 / (nhq / *nkv)), tn as i32);
                            let cap = (self.s.yu_len / (tn * nhq * (hd + 2) * F)).max(1);
                            let sk = if tn >= 16 { 1 } else { (pos + tn).div_ceil(64).min(240 / (*nkv * gy)).min(cap).max(1) };
                            let (part, ski) = (s.yu, sk as i32);
                            let zw = 0i32;
                            launch!(self, self.k.attention_tc, (*nkv as u32, gy as u32, sk as u32), 128, [qp, kcc, vcc, pt, att, nhi, nkvi, pos0, ti, scale, part, z, win, z, zw]);
                            if sk > 1 {
                                let rows = (tn * nhq) as i32;
                                launch!(self, self.k.attn_merge, ((tn * nhq) as u32, 1, 1), hd as u32, [part, att, rows, ski]);
                            }
                        } else {
                            launch!(self, self.k.attention, (nhq as u32, tg, 1), 256, [qp, kcc, vcc, pt, att, nhi, nkvi, hdi, pos0, scale, z, win]);
                        }
                        self.mm(o, s.y, s.o, tn);
                        self.add(xs, s.o, tn * e);
                    }
                    DBlock::Moe { router, lat_down, lat_up, up_sh, down_sh, n, ff, urb, drb, ty } => {
                        // Expert input rows in s.c: the latent projection, else h itself.
                        let le = lat_down.as_ref().map_or(e, |m| m.n_rows);
                        match lat_down {
                            Some(m) => self.mm(m, h, s.c, tn),
                            None => unsafe { result::memcpy_dtod_async(s.c, h, tn * e * F, self.stream.cu_stream()) }.expect("dtod"),
                        }
                        self.mm(router, h, s.rl, tn);
                        let rl = self.dtoh(s.rl, tn * router.n_rows);
                        let lat = if stream { vec![] } else { self.dtoh(s.c, tn * le) };
                        // The shared expert runs on the GPU while the CPU takes the routed ones.
                        self.mm(up_sh, h, s.big, tn);
                        let (bg, n2) = (s.big, (tn * up_sh.n_rows) as i32);
                        launch!(self, self.k.relu2, ((tn * up_sh.n_rows).div_ceil(256) as u32, 1, 1), 256, [bg, n2]);
                        self.mm(down_sh, s.big, s.o, tn);
                        if stream {
                            self.experts_streamed(li, *n, &rl, *ff, *urb, *drb, *ty, le, tn, off + tn == total);
                        } else {
                            self.experts_split(li, *n, &lat, &rl, *ff, *urb, *drb, *ty, le, tn);
                        }
                        match lat_up {
                            Some(m) => {
                                self.mm(m, s.c, s.y, tn);
                                self.add(s.o, s.y, tn * e);
                            }
                            None => self.add(s.o, s.c, tn * e),
                        }
                        self.add(xs, s.o, tn * e);
                    }
                }
            }
        }
        let (x, wn) = (s.x, self.out_norm);
        launch!(self, self.k.rmsnorm, (tg, 1, 1), 256, [x, x, wn, ei, eps]);
        if all {
            self.mm(&self.output, s.x, s.logits, tn);
        } else {
            self.mm(&self.output, s.x + ((tn - 1) * e * F) as u64, s.logits, 1);
        }
        self.n_past += tn;
    }
}

impl GpuModel {
    /// A Mamba layer's recurrent state: (device pointer, bytes) of its conv window and ssm state.
    fn state_parts(&self, conv_st: Ptr, ssm_st: Ptr) -> [(Ptr, usize); 2] {
        let c = &self.cpu;
        let nc = c.d_inner + 2 * c.n_group * c.d_state;
        [(conv_st, (c.d_conv - 1) * nc * F), (ssm_st, c.d_inner * c.d_state * F)]
    }
}

impl Engine for GpuModel {
    fn n_vocab(&self) -> usize {
        self.output.n_rows
    }

    fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    fn recurrent(&self) -> bool {
        true
    }

    /// Back to n if it keeps everything, else to the latest checkpoint at or before n, else 0.
    fn rewind(&mut self, n: usize) -> usize {
        if n >= self.n_past {
            return n;
        }
        self.ckpt.retain(|c| c.0 <= n);
        let Some((p, st)) = self.ckpt.last() else {
            self.truncate(0);
            return 0;
        };
        let (p, mut off) = (*p, 0);
        for (_, b) in &self.layers {
            if let DBlock::Mamba { conv_st, ssm_st, .. } = b {
                for (ptr, len) in self.state_parts(*conv_st, *ssm_st) {
                    unsafe { result::memcpy_htod_sync(ptr, &st[off..][..len]) }.expect("htod");
                    off += len;
                }
            }
        }
        self.n_past = p;
        p
    }

    /// Save the Mamba state at the current position, for `rewind`.
    fn checkpoint(&mut self) {
        self.stream.synchronize().expect("sync");
        let mut v = if self.ckpt.len() >= CKPTS { self.ckpt.remove(0).1 } else { vec![] };
        v.clear();
        for (_, b) in &self.layers {
            if let DBlock::Mamba { conv_st, ssm_st, .. } = b {
                for (ptr, len) in self.state_parts(*conv_st, *ssm_st) {
                    let o = v.len();
                    v.resize(o + len, 0);
                    unsafe { result::memcpy_dtoh_sync(&mut v[o..], ptr) }.expect("dtoh");
                }
            }
        }
        self.ckpt.push((self.n_past, v));
    }

    /// Recurrent state can't rewind (`rewind` restores checkpoints): only "keep everything" or a full reset.
    fn truncate(&mut self, n_past: usize) {
        if n_past >= self.n_past {
            return;
        }
        assert_eq!(n_past, 0, "nemotron_h: recurrent state can only be reset");
        self.ckpt.clear();
        for (_, b) in &self.layers {
            if let DBlock::Mamba { conv_st, ssm_st, .. } = b {
                for (ptr, len) in self.state_parts(*conv_st, *ssm_st) {
                    unsafe { result::memset_d8_sync(ptr, 0, len) }.expect("memset");
                }
            }
        }
        self.st.hot.borrow_mut().count.iter_mut().for_each(|c| c.fill(0));
        self.n_past = 0;
    }

    fn forward(&mut self, tokens: &[u32]) -> Vec<f32> {
        assert!(self.n_past + tokens.len() <= self.n_ctx, "context full");
        let nv = self.output.n_rows;
        let mut out = Vec::with_capacity(tokens.len() * nv);
        for ch in tokens.chunks(LB) {
            self.chunk(ch, true);
            out.extend(self.dtoh(self.s.logits, ch.len() * nv));
        }
        out
    }

    fn forward_last(&mut self, tokens: &[u32]) -> Vec<f32> {
        assert!(self.n_past + tokens.len() <= self.n_ctx, "context full");
        let nv = self.output.n_rows;
        for ch in tokens.chunks(SB) {
            self.chunk(ch, false);
        }
        self.dtoh(self.s.logits, nv)
    }
}
