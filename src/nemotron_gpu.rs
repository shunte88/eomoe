//! CUDA engine for nemotron_h_moe (Nemotron 3.5 Bolt), same layer math as the CPU reference
//! (src/nemotron.rs, whose weight map it loads): every weight but the routed experts resident in
//! VRAM (Mamba-2 NVFP4 projections, attention, latent projections, routers, shared experts, output
//! head); per MoE layer the latent rows and router logits come down, the CPU runs the routed
//! experts from the mapped GGUF (`CpuModel::experts`), and their weighted sum goes back up for
//! latent_up. One sequence; f16 KV cache in one contiguous page run.

use crate::gguf::{GgmlType, Gguf, TensorInfo};
use crate::nemotron::{Block, CpuModel};
use crate::qwen3moe::Engine;
use cudarc::driver::{result, sys::CUdeviceptr, CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use std::sync::Arc;

static FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/eomoe.fatbin"));
type Ptr = CUdeviceptr;
const F: usize = 4;
/// Tokens per forward chunk: scratch, including chunk x n_vocab logits, is sized for this many.
const UB: usize = 256;
/// Batches of at least this many tokens take the tiled GEMMs (Q8_0, F32).
const GEMM_MIN: usize = 16;
/// KV positions per page (kernels/eomoe.cu KV_PAGE): the page table maps page i to i.
const KV_PAGE: usize = 256;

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
    Moe { router: Mat, lat_down: Mat, lat_up: Mat, up_sh: Mat, down_sh: Mat },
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
    rmsnorm: CudaFunction,
    add_inplace: CudaFunction,
    store_f16: CudaFunction,
    attention: CudaFunction,
    scale_inplace: CudaFunction,
    relu2: CudaFunction,
    mamba_conv: CudaFunction,
    mamba_scan: CudaFunction,
    mamba_gate_norm: CudaFunction,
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
}

pub struct GpuModel {
    cpu: CpuModel,
    stream: Arc<CudaStream>,
    k: Kernels,
    layers: Vec<(Ptr, DBlock)>,
    out_norm: Ptr,
    output: Mat,
    pt: Ptr,
    s: Scratch,
    n_ctx: usize,
    n_past: usize,
    _bufs: Vec<CudaSlice<u8>>,
    pub vram_bytes: usize,
}

fn err(e: impl std::fmt::Debug) -> String {
    format!("CUDA: {e:?}")
}

impl GpuModel {
    pub fn new(g: Gguf, n_ctx: usize) -> Result<Self, String> {
        let cpu = CpuModel::new(g)?;
        if cpu.d_state != 128 {
            return Err(format!("nemotron_h: mamba_scan takes d_state 128, not {}", cpu.d_state));
        }
        let ctx = CudaContext::new(0).map_err(err)?;
        let stream = ctx.default_stream();
        let m = ctx.load_module(Ptx::from_binary(FATBIN.to_vec())).map_err(err)?;
        let f = |n: &str| m.load_function(n).map_err(err);
        let k = Kernels {
            mm_f32: f("mm_f32")?,
            gemm_f32: f("gemm_f32")?,
            mm_q8_0: f("mm_q8_0")?,
            mm_q8_0_t8: f("mm_q8_0_t8")?,
            gemm_q8_0: f("gemm_q8_0")?,
            mm_nvfp4: f("mm_nvfp4")?,
            mm_nvfp4_t8: f("mm_nvfp4_t8")?,
            mm_iq2_xxs: f("mm_iq2_xxs")?,
            mm_iq2_xxs_t8: f("mm_iq2_xxs_t8")?,
            rmsnorm: f("rmsnorm")?,
            add_inplace: f("add_inplace")?,
            store_f16: f("store_f16")?,
            attention: f("attention")?,
            scale_inplace: f("scale_inplace")?,
            relu2: f("relu2")?,
            mamba_conv: f("mamba_conv")?,
            mamba_scan: f("mamba_scan")?,
            mamba_gate_norm: f("mamba_gate_norm")?,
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
            if !matches!(t.ty, GgmlType::F32 | GgmlType::Q8_0 | GgmlType::NVFP4 | GgmlType::IQ2_XXS) {
                return Err(format!("{}: no CUDA kernel for {:?}", t.name, t.ty));
            }
            let p = up_bytes(alloc, g.data(t))?;
            Ok(Mat { p, ty: t.ty, row_bytes: t.row_bytes(), k: t.dims[0] as usize, n_rows: t.size / t.row_bytes() })
        };
        let (di, ds, ng, dc) = (cpu.d_inner, cpu.d_state, cpu.n_group, cpu.d_conv);
        let nc = di + 2 * ng * ds;
        let mut layers = vec![];
        let mut widest = cpu.n_embd;
        for l in &cpu.layers {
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
                    let up_sh = mat(&mut alloc, &m.up_sh)?;
                    widest = widest.max(up_sh.n_rows);
                    DBlock::Moe {
                        router: mat(&mut alloc, &m.router)?,
                        lat_down: mat(&mut alloc, &m.latent_down)?,
                        lat_up: mat(&mut alloc, &m.latent_up)?,
                        up_sh,
                        down_sh: mat(&mut alloc, &m.down_sh)?,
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
        let n_expert_max = cpu.layers.iter().filter_map(|l| if let Block::Moe(m) = &l.block { Some(m.router.dims[1] as usize) } else { None }).max().unwrap_or(0);
        let s = Scratch {
            x: alloc(UB * e * F)?,
            h: alloc(UB * e * F)?,
            big: alloc(UB * widest * F)?,
            c: alloc(UB * nc.max(e) * F)?,
            y: alloc(UB * di.max(cpu.n_head * cpu.head_dim) * F)?,
            o: alloc(UB * e * F)?,
            rl: alloc(UB * n_expert_max * F)?,
            logits: alloc(UB * output.n_rows * F)?,
        };
        drop(alloc);
        Ok(Self { cpu, stream, k, layers, out_norm, output, pt, s, n_ctx, n_past: 0, _bufs: bufs, vram_bytes: vram })
    }

    fn mm(&self, m: &Mat, x: Ptr, y: Ptr, ntok: usize) {
        let (p, rb, k, n, ti) = (m.p, m.row_bytes as u64, m.k as i32, m.n_rows as i32, ntok as i32);
        let big = ntok >= GEMM_MIN;
        match m.ty {
            GgmlType::F32 if big && m.k.is_multiple_of(16) => launch!(self, self.k.gemm_f32, (m.n_rows.div_ceil(64) as u32, ntok.div_ceil(64) as u32, 1), 256, [p, rb, k, x, y, n, ti]),
            GgmlType::F32 => launch!(self, self.k.mm_f32, (m.n_rows as u32, ntok as u32, 1), 256, [p, rb, k, x, y, n]),
            GgmlType::Q8_0 if big => launch!(self, self.k.gemm_q8_0, (m.n_rows.div_ceil(128) as u32, ntok.div_ceil(128) as u32, 1), 256, [p, rb, k, x, y, n, ti]),
            ty => {
                let f = match (ty, ntok) {
                    (GgmlType::Q8_0, 1) => &self.k.mm_q8_0,
                    (GgmlType::Q8_0, _) => &self.k.mm_q8_0_t8,
                    (GgmlType::NVFP4, 1) => &self.k.mm_nvfp4,
                    (GgmlType::NVFP4, _) => &self.k.mm_nvfp4_t8,
                    (GgmlType::IQ2_XXS, 1) => &self.k.mm_iq2_xxs,
                    (GgmlType::IQ2_XXS, _) => &self.k.mm_iq2_xxs_t8,
                    (t, _) => unreachable!("checked at load: {t:?}"),
                };
                let gy = if ntok == 1 { 1 } else { ntok.div_ceil(8) };
                launch!(self, *f, (m.n_rows.div_ceil(4) as u32, gy as u32, 1), 128, [p, rb, k, x, y, n, ti]);
            }
        }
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

    /// One chunk of tn <= UB tokens at position n_past: logits rows into s.logits.
    fn chunk(&mut self, tokens: &[u32]) {
        let (c, s) = (&self.cpu, &self.s);
        let (e, tn) = (c.n_embd, tokens.len());
        let mut x = vec![0f32; tn * e];
        for (r, &t) in x.chunks_exact_mut(e).zip(tokens) {
            crate::quant::dequant_row(c.tok_embd.ty, c.g.row(&c.tok_embd, t as usize), r);
        }
        self.htod(s.x, &x);
        let (di, ds, nh, ng, dc) = (c.d_inner, c.d_state, c.n_ssm_head, c.n_group, c.d_conv);
        let nc = di + 2 * ng * ds;
        let (eps, ei, tg) = (c.eps, e as i32, tn as u32);
        for (li, (norm, b)) in self.layers.iter().enumerate() {
            let (x, h, wn) = (s.x, s.h, *norm);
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
                    launch!(self, self.k.mamba_scan, (di.div_ceil(8) as u32, 1, 1), 256, [y, cv, chi, dt, ins, dtb, aa, dd, ss, nhi, hdi, ngi, ni]);
                    let (z, nw, dii, gs) = (s.big, *norm, di as i32, (di / ng) as i32);
                    launch!(self, self.k.mamba_gate_norm, ((tn * ng) as u32, 1, 1), 256, [y, z, ins, nw, dii, gs, eps]);
                    self.mm(out, s.y, s.o, tn);
                    self.scale(s.o, *out_scale, tn * e);
                    self.add(s.x, s.o, tn * e);
                }
                DBlock::Attn { q, k, v, o, nkv, kc, vc } => {
                    let (hd, nhq) = (c.head_dim, c.n_head);
                    let kvd = nkv * hd;
                    let (qp, kp, vp) = (s.big, s.big + (tn * nhq * hd * F) as u64, s.big + (tn * (nhq * hd + kvd) * F) as u64);
                    self.mm(q, h, qp, tn);
                    self.mm(k, h, kp, tn);
                    self.mm(v, h, vp, tn);
                    let (kd, vd, n16) = (*kc + (self.n_past * kvd * 2) as u64, *vc + (self.n_past * kvd * 2) as u64, (tn * kvd) as i32);
                    let g16 = ((tn * kvd).div_ceil(256) as u32, 1, 1);
                    launch!(self, self.k.store_f16, g16, 256, [kd, kp, n16]);
                    launch!(self, self.k.store_f16, g16, 256, [vd, vp, n16]);
                    let (kcc, vcc, pt, att) = (*kc, *vc, self.pt, s.y);
                    let (nhi, nkvi, hdi, pos0, scale, z, win) = (nhq as i32, *nkv as i32, hd as i32, self.n_past as i32, 1.0 / (hd as f32).sqrt(), 0u64, 0i32);
                    launch!(self, self.k.attention, (nhq as u32, tg, 1), 256, [qp, kcc, vcc, pt, att, nhi, nkvi, hdi, pos0, scale, z, win]);
                    self.mm(o, s.y, s.o, tn);
                    self.add(s.x, s.o, tn * e);
                }
                DBlock::Moe { router, lat_down, lat_up, up_sh, down_sh } => {
                    self.mm(lat_down, h, s.c, tn);
                    self.mm(router, h, s.rl, tn);
                    self.mm(up_sh, h, s.big, tn);
                    let (bg, n2) = (s.big, (tn * up_sh.n_rows) as i32);
                    launch!(self, self.k.relu2, ((tn * up_sh.n_rows).div_ceil(256) as u32, 1, 1), 256, [bg, n2]);
                    self.mm(down_sh, s.big, s.o, tn);
                    let (lat, rl) = (self.dtoh(s.c, tn * lat_down.n_rows), self.dtoh(s.rl, tn * router.n_rows));
                    let acc = c.experts(li, &lat, &rl);
                    self.htod(s.c, &acc);
                    self.mm(lat_up, s.c, s.y, tn);
                    self.add(s.o, s.y, tn * e);
                    self.add(s.x, s.o, tn * e);
                }
            }
        }
        let (x, wn) = (s.x, self.out_norm);
        launch!(self, self.k.rmsnorm, (tg, 1, 1), 256, [x, x, wn, ei, eps]);
        self.mm(&self.output, s.x, s.logits, tn);
        self.n_past += tn;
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

    fn rewind(&mut self, n: usize) -> usize {
        let n = if n < self.n_past { 0 } else { n };
        self.truncate(n);
        n
    }

    /// Recurrent state can't rewind: only "keep everything" or a full reset.
    fn truncate(&mut self, n_past: usize) {
        if n_past >= self.n_past {
            return;
        }
        assert_eq!(n_past, 0, "nemotron_h: recurrent state can only be reset");
        for (_, b) in &self.layers {
            if let DBlock::Mamba { conv_st, ssm_st, .. } = b {
                let (c, s) = (&self.cpu, *ssm_st);
                let nc = c.d_inner + 2 * c.n_group * c.d_state;
                unsafe { result::memset_d8_sync(*conv_st, 0, (c.d_conv - 1) * nc * F) }.expect("memset");
                unsafe { result::memset_d8_sync(s, 0, c.d_inner * c.d_state * F) }.expect("memset");
            }
        }
        self.n_past = 0;
    }

    fn forward(&mut self, tokens: &[u32]) -> Vec<f32> {
        assert!(self.n_past + tokens.len() <= self.n_ctx, "context full");
        let nv = self.output.n_rows;
        let mut out = Vec::with_capacity(tokens.len() * nv);
        for ch in tokens.chunks(UB) {
            self.chunk(ch);
            out.extend(self.dtoh(self.s.logits, ch.len() * nv));
        }
        out
    }

    fn forward_last(&mut self, tokens: &[u32]) -> Vec<f32> {
        let nv = self.output.n_rows;
        for ch in tokens.chunks(UB) {
            self.chunk(ch);
        }
        let last = (tokens.len() - 1) % UB;
        self.dtoh(self.s.logits + (last * nv * F) as u64, nv)
    }
}
