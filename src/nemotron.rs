//! Nemotron-H MoE CPU reference forward (llama.cpp arch `nemotron_h_moe`, src/models/nemotron-h.cpp
//! and mamba-base.cpp build_mamba2_layer). f32 activations. Every layer is one pre-normed residual
//! block of one kind:
//! - Mamba-2 (n_head_kv = n_ff = 0): ssm_in -> [z | xBC | dt]; xBC through a causal depthwise conv
//!   (d_conv 4, bias) and silu -> [x | B | C]; per head h (group h / (nh / ng)) and channel i,
//!   s = s exp(softplus(dt + dt_b) A) + B x softplus(..), y = C.s + D x; y *= silu(z); RMS norm per
//!   group of d_inner / ng; ssm_out. NVFP4 linears carry a per-tensor `.scale`.
//! - Attention (n_ff = 0): GQA without RoPE, scale 1 / sqrt(head_dim), wo.
//! - MoE: top-k by sigmoid(router) + exp_probs_b, weights the sigmoids normalised and scaled; the
//!   experts (up, relu², down; no gate) run in the latent space (latent_down, then latent_up of
//!   their weighted sum); plus a relu² shared expert on the full-width input.

use crate::cpu::rmsnorm;
use crate::gguf::{Gguf, TensorInfo};
use crate::quant::{dequant_row, dot, matmul};
use crate::qwen3moe::{route_sigmoid, Engine};
use rayon::prelude::*;

pub(crate) struct Mamba {
    pub(crate) ssm_in: TensorInfo,
    pub(crate) in_scale: f32,
    pub(crate) conv: TensorInfo,
    pub(crate) conv_b: TensorInfo,
    pub(crate) dt_b: TensorInfo,
    pub(crate) a: TensorInfo,
    pub(crate) d: TensorInfo,
    pub(crate) norm: TensorInfo,
    pub(crate) out: TensorInfo,
    pub(crate) out_scale: f32,
}

pub(crate) struct Moe {
    pub(crate) router: TensorInfo,
    pub(crate) bias: TensorInfo,
    /// None (Nemotron 3 Nano): the experts run at full width.
    pub(crate) latent_down: Option<TensorInfo>,
    pub(crate) latent_up: Option<TensorInfo>,
    pub(crate) up: TensorInfo,
    pub(crate) down: TensorInfo,
    pub(crate) up_sh: TensorInfo,
    pub(crate) down_sh: TensorInfo,
    pub(crate) n_expert_used: usize,
}

pub(crate) enum Block {
    Mamba(Mamba),
    Attn { wq: TensorInfo, wk: TensorInfo, wv: TensorInfo, wo: TensorInfo, n_kv: usize },
    Moe(Moe),
}

pub(crate) struct Layer {
    pub(crate) norm: TensorInfo,
    pub(crate) block: Block,
}

/// Per-layer recurrent state: the last d_conv - 1 conv inputs (row per step, xBC wide) and the
/// SSM state (n_head x head_dim x d_state); attention layers keep K and V rows.
#[derive(Default, Clone)]
struct State {
    conv: Vec<f32>,
    ssm: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
}

/// Nemotron 3.5 Bolt (nemotron_h_moe) f32 CPU reference: the oracle the GPU engine is gated
/// against, and the weight map + routing it shares.
pub struct CpuModel {
    pub(crate) g: Gguf,
    pub(crate) layers: Vec<Layer>,
    pub(crate) tok_embd: TensorInfo,
    pub(crate) out_norm: TensorInfo,
    pub(crate) output: TensorInfo,
    pub(crate) n_embd: usize,
    pub(crate) n_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) d_conv: usize,
    pub(crate) d_inner: usize,
    pub(crate) d_state: usize,
    pub(crate) n_ssm_head: usize,
    pub(crate) n_group: usize,
    pub(crate) w_norm: bool,
    pub(crate) w_scale: f32,
    pub(crate) eps: f32,
    state: Vec<State>,
    n_past: usize,
}

impl CpuModel {
    /// Map `g`'s weights; Err unless it is a latent-MoE sigmoid-gated nemotron_h_moe model.
    pub fn new(g: Gguf) -> Result<Self, String> {
        const A: &str = "nemotron_h_moe";
        if g.str("general.architecture") != Some(A) {
            return Err(format!("not a {A} model: {:?}", g.str("general.architecture")));
        }
        let u = |k: &str| g.u64(&format!("{A}.{k}")).map(|v| v as usize).ok_or(format!("missing {A}.{k}"));
        let arr = |k: &str| -> Result<Vec<usize>, String> {
            g.arr(&format!("{A}.{k}"))
                .ok_or(format!("missing {A}.{k}"))?
                .iter()
                .map(|v| match v {
                    crate::gguf::Value::U64(n) => usize::try_from(*n).ok(),
                    crate::gguf::Value::I64(n) => usize::try_from(*n).ok(),
                    _ => None,
                })
                .collect::<Option<_>>()
                .ok_or(format!("{A}.{k}: not integers"))
        };
        let t = |n: &str| g.tensor(n).cloned().ok_or(format!("missing tensor {n}"));
        let scale = |n: &str| -> Result<f32, String> { Ok(t(n).map(|s| g.f32s(&s)[0]).unwrap_or(1.0)) };
        let n_layer = u("block_count")?;
        let (n_kv, n_ff) = (arr("attention.head_count_kv")?, arr("feed_forward_length")?);
        let k_used = arr("expert_used_count").or_else(|_| u("expert_used_count").map(|k| vec![k; n_layer]))?;
        // llama.cpp always gates nemotron_h_moe with a sigmoid; a GGUF may omit the key.
        if !matches!(g.u64(&format!("{A}.expert_gating_func")), None | Some(2)) || g.bool(&format!("{A}.expert_weights_norm")) != Some(true) {
            return Err(format!("{A}: only sigmoid-gated models with normalized expert weights are supported"));
        }
        let layers = (0..n_layer)
            .map(|i| {
                let w = |s: &str| t(&format!("blk.{i}.{s}.weight"));
                let block = if n_kv[i] == 0 && n_ff[i] == 0 {
                    Block::Mamba(Mamba {
                        ssm_in: w("ssm_in")?,
                        in_scale: scale(&format!("blk.{i}.ssm_in.scale"))?,
                        conv: w("ssm_conv1d")?,
                        conv_b: t(&format!("blk.{i}.ssm_conv1d.bias"))?,
                        dt_b: t(&format!("blk.{i}.ssm_dt.bias"))?,
                        a: t(&format!("blk.{i}.ssm_a"))?,
                        d: t(&format!("blk.{i}.ssm_d"))?,
                        norm: w("ssm_norm")?,
                        out: w("ssm_out")?,
                        out_scale: scale(&format!("blk.{i}.ssm_out.scale"))?,
                    })
                } else if n_ff[i] == 0 {
                    Block::Attn { wq: w("attn_q")?, wk: w("attn_k")?, wv: w("attn_v")?, wo: w("attn_output")?, n_kv: n_kv[i] }
                } else {
                    Block::Moe(Moe {
                        router: w("ffn_gate_inp")?,
                        bias: t(&format!("blk.{i}.exp_probs_b.bias"))?,
                        latent_down: w("ffn_latent_down").ok(),
                        latent_up: w("ffn_latent_up").ok(),
                        up: w("ffn_up_exps")?,
                        down: w("ffn_down_exps")?,
                        up_sh: w("ffn_up_shexp")?,
                        down_sh: w("ffn_down_shexp")?,
                        n_expert_used: k_used[i],
                    })
                };
                Ok(Layer { norm: w("attn_norm")?, block })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Self {
            tok_embd: t("token_embd.weight")?,
            out_norm: t("output_norm.weight")?,
            output: t("output.weight").or_else(|_| t("token_embd.weight"))?,
            n_embd: u("embedding_length")?,
            n_head: u("attention.head_count")?,
            head_dim: u("attention.key_length")?,
            d_conv: u("ssm.conv_kernel")?,
            d_inner: u("ssm.inner_size")?,
            d_state: u("ssm.state_size")?,
            n_ssm_head: u("ssm.time_step_rank")?,
            n_group: u("ssm.group_count")?,
            w_norm: g.bool(&format!("{A}.expert_weights_norm")).unwrap_or(false),
            w_scale: g.f64(&format!("{A}.expert_weights_scale")).unwrap_or(1.0) as f32,
            eps: g.f64(&format!("{A}.attention.layer_norm_rms_epsilon")).ok_or("missing rms eps")? as f32,
            state: vec![State::default(); n_layer],
            layers,
            n_past: 0,
            g,
        })
    }

    /// x (T x k) times rows `r` of `w` (a 2-D or flattened 3-D tensor).
    fn mm(&self, w: &TensorInfo, r: std::ops::Range<usize>, x: &[f32]) -> Vec<f32> {
        let (k, rb) = (w.dims[0] as usize, w.row_bytes());
        let mut out = vec![0f32; x.len() / k * r.len()];
        matmul(w.ty, &self.g.data(w)[r.start * rb..r.end * rb], k, x, &mut out);
        out
    }

    fn mm_all(&self, w: &TensorInfo, x: &[f32]) -> Vec<f32> {
        self.mm(w, 0..w.size / w.row_bytes(), x)
    }

    /// relu² FFN (up, relu², down) on up rows `ff` and down rows `out`.
    fn relu2(&self, up: &TensorInfo, down: &TensorInfo, ff: std::ops::Range<usize>, out: std::ops::Range<usize>, x: &[f32]) -> Vec<f32> {
        let mut a = self.mm(up, ff, x);
        a.iter_mut().for_each(|v| *v = v.max(0.0) * v.max(0.0));
        self.mm(down, out, &a)
    }

    fn mamba(&mut self, li: usize, h: &[f32]) -> Vec<f32> {
        let Block::Mamba(m) = &self.layers[li].block else { unreachable!() };
        let g = &self.g;
        let (di, ds, nh, ng, dc) = (self.d_inner, self.d_state, self.n_ssm_head, self.n_group, self.d_conv);
        let (hd, nc) = (di / nh, di + 2 * ng * ds); // head_dim, conv channels (xBC)
        let t_n = h.len() / self.n_embd;
        let mut zx = self.mm_all(&m.ssm_in, h);
        zx.iter_mut().for_each(|v| *v *= m.in_scale);
        let np = zx.len() / t_n; // 2 di + 2 ng ds + nh
        let (cw, cb, dtb, a, dd, nw) = (g.f32s(&m.conv), g.f32s(&m.conv_b), g.f32s(&m.dt_b), g.f32s(&m.a), g.f32s(&m.d), g.f32s(&m.norm));
        let st = &mut self.state[li];
        if st.conv.is_empty() {
            st.conv = vec![0.0; (dc - 1) * nc];
            st.ssm = vec![0.0; nh * hd * ds];
        }
        let mut y = vec![0f32; t_n * di];
        for ti in 0..t_n {
            let row = &zx[ti * np..][..np];
            let (z, xbc, dt) = (&row[..di], &row[di..di + nc], &row[di + nc..]);
            // Causal conv over [conv state (dc - 1 rows) | this step], then silu.
            let mut c = vec![0f32; nc];
            for ch in 0..nc {
                let w = &cw[ch * dc..][..dc];
                let mut s = cb[ch];
                for k in 0..dc - 1 {
                    s += w[k] * st.conv[k * nc + ch];
                }
                s += w[dc - 1] * xbc[ch];
                c[ch] = s / (1.0 + (-s).exp());
            }
            st.conv.copy_within(nc.., 0);
            st.conv[(dc - 2) * nc..].copy_from_slice(xbc);
            let (x, b, cc) = (&c[..di], &c[di..di + ng * ds], &c[di + ng * ds..]);
            let yt = &mut y[ti * di..][..di];
            for hh in 0..nh {
                let v = dt[hh] + dtb[hh];
                let sp = if v > 20.0 { v } else { v.exp().ln_1p() };
                let da = (sp * a[hh]).exp();
                let gi = hh / (nh / ng);
                let (bg, cg) = (&b[gi * ds..][..ds], &cc[gi * ds..][..ds]);
                for i in 0..hd {
                    let ii = hh * hd + i;
                    let xdt = x[ii] * sp;
                    let s = &mut st.ssm[ii * ds..][..ds];
                    let mut acc = 0f32;
                    for j in 0..ds {
                        s[j] = s[j] * da + bg[j] * xdt;
                        acc += s[j] * cg[j];
                    }
                    yt[ii] = acc + x[ii] * dd[hh];
                }
            }
            for (yv, &zv) in yt.iter_mut().zip(z) {
                *yv *= zv / (1.0 + (-zv).exp());
            }
            let gs = di / ng;
            for (yg, wg) in yt.chunks_exact_mut(gs).zip(nw.chunks_exact(gs)) {
                rmsnorm(yg, wg, self.eps);
            }
        }
        let mut o = self.mm_all(&m.out, &y);
        o.iter_mut().for_each(|v| *v *= m.out_scale);
        o
    }

    fn attn(&mut self, li: usize, h: &[f32]) -> Vec<f32> {
        let Block::Attn { wq, wk, wv, wo, n_kv } = &self.layers[li].block else { unreachable!() };
        let (nh, hd, nkv) = (self.n_head, self.head_dim, *n_kv);
        let t_n = h.len() / self.n_embd;
        let q = self.mm_all(wq, h);
        let (k, v) = (self.mm_all(wk, h), self.mm_all(wv, h));
        let st = &mut self.state[li];
        st.k.extend(&k);
        st.v.extend(&v);
        let (kc, vc) = (&st.k, &st.v);
        let (scale, n_past, kvw) = (1.0 / (hd as f32).sqrt(), self.n_past, nkv * hd);
        let mut att = vec![0f32; t_n * nh * hd];
        att.par_chunks_mut(hd).enumerate().for_each(|(idx, out)| {
            let (ti, hi) = (idx / nh, idx % nh);
            let kh = hi / (nh / nkv);
            let qv = &q[idx * hd..][..hd];
            let pos = n_past + ti;
            let mut sc: Vec<f32> = (0..=pos).map(|p| dot(qv, &kc[p * kvw + kh * hd..][..hd]) * scale).collect();
            let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0f32;
            for s in &mut sc {
                *s = (*s - m).exp();
                sum += *s;
            }
            for (p, s) in sc.iter().enumerate() {
                out.iter_mut().zip(&vc[p * kvw + kh * hd..][..hd]).for_each(|(o, v)| *o += s / sum * v);
            }
        });
        self.mm_all(wo, &att)
    }

    fn moe(&self, li: usize, h: &[f32]) -> Vec<f32> {
        let Block::Moe(m) = &self.layers[li].block else { unreachable!() };
        let e = self.n_embd;
        let mut out = self.relu2(&m.up_sh, &m.down_sh, 0..m.up_sh.dims[1] as usize, 0..e, h);
        let lat = m.latent_down.as_ref().map(|w| self.mm_all(w, h));
        let logits = self.mm_all(&m.router, h);
        let ex = self.experts(li, lat.as_deref().unwrap_or(h), &logits);
        let up = match &m.latent_up {
            Some(w) => self.mm_all(w, &ex),
            None => ex,
        };
        out.iter_mut().zip(&up).for_each(|(a, b)| *a += b);
        out
    }

    /// Per expert of MoE layer li, its (token, weight) picks from the router logits.
    pub(crate) fn assign(&self, li: usize, logits: &[f32]) -> Vec<Vec<(usize, f32)>> {
        let Block::Moe(m) = &self.layers[li].block else { unreachable!() };
        let scale = if self.w_norm { self.w_scale } else { unreachable!("new() rejects models without expert_weights_norm") };
        let mut assign: Vec<Vec<(usize, f32)>> = vec![vec![]; m.up.dims[2] as usize];
        for (ti, sel) in route_sigmoid(logits, self.g.f32s(&m.bias), m.n_expert_used, scale).into_iter().enumerate() {
            sel.into_iter().for_each(|(i, w)| assign[i].push((ti, w)));
        }
        assign
    }

    /// Layer li's routed experts on T latent rows `lat` (T x latent) given the router logits
    /// (T x n_expert): their weighted sum, T x latent (before latent_up).
    pub(crate) fn experts(&self, li: usize, lat: &[f32], logits: &[f32]) -> Vec<f32> {
        self.experts_of(li, lat, &self.assign(li, logits))
    }

    /// The weighted expert sums of `assign` (expert -> (token, weight)) per latent row of lat.
    pub(crate) fn experts_of(&self, li: usize, lat: &[f32], assign: &[Vec<(usize, f32)>]) -> Vec<f32> {
        let Block::Moe(m) = &self.layers[li].block else { unreachable!() };
        let (le, ff) = (m.latent_down.as_ref().map_or(self.n_embd, |w| w.dims[1] as usize), m.up.dims[1] as usize);
        let t_n = lat.len() / le;
        let jobs: Vec<(usize, &Vec<(usize, f32)>)> = assign.iter().enumerate().filter(|(_, t)| !t.is_empty()).collect();
        let (wu, wd, urb, drb) = (self.g.data(&m.up), self.g.data(&m.down), m.up.row_bytes(), m.down.row_bytes());
        // Per expert: up rows -> relu² ([unit][token]), each token's activations as int8, down rows
        // ([row][token]). (One flat pass per phase over (expert, row block) measured the same.)
        use crate::cpu_moe::{dots_q8, quant_q8, Q8};
        let outs: Vec<Vec<f32>> = crate::cpu_moe::pool().install(|| {
            let lq: Vec<Q8> = lat.par_chunks(le).map(quant_q8).collect();
            jobs.par_iter()
                .map(|&(ex, toks)| {
                    let xs: Vec<&Q8> = toks.iter().map(|&(ti, _)| &lq[ti]).collect();
                    let n = xs.len();
                    let mut a = vec![0f32; ff * n];
                    a.par_chunks_mut(64 * n).enumerate().for_each(|(b, o)| {
                        for (k, ov) in o.chunks_mut(n).enumerate() {
                            dots_q8(m.up.ty, &wu[(ex * ff + 64 * b + k) * urb..][..urb], &xs, ov);
                            ov.iter_mut().for_each(|v| *v = v.max(0.0) * v.max(0.0));
                        }
                    });
                    let aq: Vec<Q8> = (0..n).map(|t| quant_q8(&a.iter().skip(t).step_by(n).copied().collect::<Vec<_>>())).collect();
                    let xs: Vec<&Q8> = aq.iter().collect();
                    let mut d = vec![0f32; le * n];
                    d.par_chunks_mut(64 * n).enumerate().for_each(|(b, o)| {
                        for (k, ov) in o.chunks_mut(n).enumerate() {
                            dots_q8(m.down.ty, &wd[(ex * le + 64 * b + k) * drb..][..drb], &xs, ov);
                        }
                    });
                    d
                })
                .collect()
        });
        let mut acc = vec![0f32; t_n * le];
        for (&(_, toks), d) in jobs.iter().zip(&outs) {
            let n = toks.len();
            for (j, &(ti, w)) in toks.iter().enumerate() {
                acc[ti * le..][..le].iter_mut().enumerate().for_each(|(r, a)| *a += w * d[r * n + j]);
            }
        }
        acc
    }
}

impl Engine for CpuModel {
    fn n_vocab(&self) -> usize {
        self.output.dims[1] as usize
    }

    fn n_ctx(&self) -> usize {
        usize::MAX
    }

    fn rewind(&mut self, n: usize) -> usize {
        let n = if n < self.n_past { 0 } else { n };
        self.truncate(n);
        n
    }

    fn recurrent(&self) -> bool {
        true
    }

    /// Recurrent state can't rewind: only "keep everything" or a full reset.
    fn truncate(&mut self, n_past: usize) {
        if n_past >= self.n_past {
            return;
        }
        assert_eq!(n_past, 0, "nemotron_h CPU reference: recurrent state can only be reset");
        self.state.iter_mut().for_each(|s| *s = State::default());
        self.n_past = 0;
    }

    fn forward(&mut self, tokens: &[u32]) -> Vec<f32> {
        let e = self.n_embd;
        let mut x = vec![0f32; tokens.len() * e];
        for (r, &tok) in x.chunks_exact_mut(e).zip(tokens) {
            dequant_row(self.tok_embd.ty, self.g.row(&self.tok_embd, tok as usize), r);
        }
        for li in 0..self.layers.len() {
            let mut h = x.clone();
            let nw = self.g.f32s(&self.layers[li].norm);
            h.chunks_exact_mut(e).for_each(|r| rmsnorm(r, nw, self.eps));
            let o = match self.layers[li].block {
                Block::Mamba(_) => self.mamba(li, &h),
                Block::Attn { .. } => self.attn(li, &h),
                Block::Moe(_) => self.moe(li, &h),
            };
            x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
        }
        self.n_past += tokens.len();
        x.chunks_exact_mut(e).for_each(|r| rmsnorm(r, self.g.f32s(&self.out_norm), self.eps));
        self.mm_all(&self.output, &x)
    }
}
