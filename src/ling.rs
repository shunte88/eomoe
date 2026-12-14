//! Ling-3.0-flash CPU reference forward (llama.cpp arch `bailingmoe3`, src/models/bailingmoe3.cpp;
//! docs/research/ling-3.0-flash.md). f32 activations, f16 latent KV cache. 42 layers (the GGUF's
//! 43rd block is the MTP head, unused here), each one of:
//! - KDA (head_count_kv 0): separate q/k/v projections, each through a 4-tap causal conv + SiLU;
//!   per channel decay log a = lower_bound * sigmoid(ssm_a[h] (x f_a + dt_b)); beta = sigmoid(x W_b);
//!   q, k L2-normed per head; delta rule S = diag(a) S, S += beta k (v - S^T k)^T, o = S^T q / sqrt(d);
//!   o = rmsnorm_head(o) * sigmoid(x g_a), then attn_output.
//! - Gated MLA (head_count_kv 1): glm.rs's absorbed MLA without q LoRA ([nope 128 | rope 64] per
//!   head, NORM rope), each head's output times sigmoid((x attn_gate)[h]) before attn_output.
//!
//! FFN: layers < leading_dense_block_count are dense SwiGLU, the rest 512 routed experts (sigmoid,
//! plus exp_probs_b for selection, best 4 of 8 groups by their top-2 sum, top 8, renormalised x 2.5)
//! plus one ungated shared expert. Late layers clamp SwiGLU: min(silu(g), l) * clamp(u, -l, l).

use crate::cpu::rmsnorm;
use crate::gguf::{Gguf, TensorInfo, Value};
use crate::quant::{dequant_row, dot, matmul};
use crate::qwen3moe::{top_k, Engine};
use rayon::prelude::*;

struct Kda {
    q: TensorInfo,
    k: TensorInfo,
    v: TensorInfo,
    /// q, k, v conv weights: per channel 4 taps (oldest first).
    conv: [TensorInfo; 3],
    f_a: TensorInfo,
    dt_b: TensorInfo,
    a: TensorInfo,
    beta: TensorInfo,
    g_a: TensorInfo,
    norm: TensorInfo,
}

struct Mla {
    q: TensorInfo,
    kv_a: TensorInfo,
    kv_a_norm: TensorInfo,
    k_b: TensorInfo,
    v_b: TensorInfo,
    gate: TensorInfo,
}

struct Moe {
    router: TensorInfo,
    bias: TensorInfo,
    gate: TensorInfo,
    up: TensorInfo,
    down: TensorInfo,
    shared: [TensorInfo; 3],
}

#[allow(clippy::large_enum_variant)] // one per layer, built once
enum Attn {
    Kda(Box<Kda>),
    Mla(Mla),
}

struct Layer {
    attn_norm: TensorInfo,
    attn: Attn,
    wo: TensorInfo,
    ffn_norm: TensorInfo,
    dense: Option<[TensorInfo; 3]>,
    moe: Option<Moe>,
    /// SwiGLU clamp of the routed experts and of the shared expert (or dense FFN); 0: none.
    clamp_exp: f32,
    clamp_sh: f32,
}

/// One KDA layer's recurrent state: the last 3 conv inputs of q, k, v and the per-head S,
/// stored as ggml does (row j = column j of S: s[h][j * d + i] = S[i][j]).
#[derive(Default, Clone)]
struct State {
    conv: [Vec<f32>; 3],
    s: Vec<f32>,
}

pub struct CpuModel {
    g: Gguf,
    layers: Vec<Layer>,
    tok_embd: TensorInfo,
    out_norm: TensorInfo,
    output: TensorInfo,
    n_embd: usize,
    n_head: usize,
    /// KDA head width, conv taps, decay lower bound.
    dk: usize,
    d_conv: usize,
    lower: f32,
    /// MLA: latent width, nope / rope head dims, v head dim.
    lat: usize,
    nope: usize,
    rope: usize,
    vd: usize,
    n_expert: usize,
    n_expert_used: usize,
    n_group: usize,
    n_group_used: usize,
    n_ff_exp: usize,
    w_scale: f32,
    eps: f32,
    rope_base: f32,
    kv: Vec<Vec<f32>>,
    state: Vec<State>,
    n_past: usize,
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn nums(v: &[Value]) -> Vec<f32> {
    v.iter()
        .map(|x| match x {
            Value::F64(f) => *f as f32,
            Value::U64(u) => *u as f32,
            Value::I64(i) => *i as f32,
            Value::Bool(b) => *b as u8 as f32,
            _ => 0.0,
        })
        .collect()
}

/// Sigmoid scores, + bias for selection, best `n_gu` of `n_g` groups by the sum of their top-2
/// biased scores, then top-k of those; weights the unbiased scores renormalised times `scale`.
pub fn route_grouped(logits: &[f32], bias: &[f32], k: usize, n_g: usize, n_gu: usize, scale: f32) -> Vec<Vec<(usize, f32)>> {
    let n = bias.len();
    let per = n / n_g;
    logits
        .chunks_exact(n)
        .map(|lr| {
            let p: Vec<f32> = lr.iter().map(|&v| sigmoid(v)).collect();
            let sel: Vec<f32> = p.iter().zip(bias).map(|(a, b)| a + b).collect();
            let gs: Vec<f32> = (0..n_g).map(|gi| top_k(per, 2, |i| sel[gi * per + i]).iter().map(|&i| sel[gi * per + i]).sum()).collect();
            let mut keep = vec![false; n_g];
            top_k(n_g, n_gu, |gi| gs[gi]).into_iter().for_each(|gi| keep[gi] = true);
            let top = top_k(n, k, |i| if keep[i / per] { sel[i] } else { f32::NEG_INFINITY });
            let sum = top.iter().map(|&i| p[i]).sum::<f32>().max(6.103_515_6e-5);
            top.iter().map(|&i| (i, p[i] / sum * scale)).collect()
        })
        .collect()
}

/// SwiGLU, clamped as llama.cpp's non-fused branch when `l` > 0.
fn swiglu_act(g: f32, u: f32, l: f32) -> f32 {
    let s = g * sigmoid(g);
    if l > 1e-6 { s.min(l) * u.clamp(-l, l) } else { s * u }
}

impl CpuModel {
    pub fn new(g: Gguf) -> Result<Self, String> {
        let arch = g.str("general.architecture").unwrap_or("");
        if arch != "bailingmoe3" {
            return Err(format!("not a bailingmoe3 model: {arch:?}"));
        }
        let key = |k: &str| format!("bailingmoe3.{k}");
        let u = |k: &str| g.u64(&key(k)).map(|v| v as usize).ok_or(format!("missing {}", key(k)));
        let f = |k: &str| g.f64(&key(k)).map(|v| v as f32).ok_or(format!("missing {}", key(k)));
        let arr = |k: &str| g.arr(&key(k)).map(nums);
        let t = |n: &str| g.tensor(n).cloned().ok_or(format!("missing tensor {n}"));
        if g.u64(&key("expert_gating_func")).is_some_and(|v| v != 2) || g.arr(&key("rope.dimension_sections")).is_some() {
            return Err("bailingmoe3: only sigmoid gating, text-only (no mrope) files are supported".into());
        }
        let n_layer = u("block_count")? - u("nextn_predict_layers").unwrap_or(0);
        let kv_heads = arr("attention.head_count_kv").ok_or("missing bailingmoe3.attention.head_count_kv")?;
        let (cl_exp, cl_sh) = (arr("swiglu_clamp_exp").unwrap_or_default(), arr("swiglu_clamp_shexp").unwrap_or_default());
        let n_dense = u("leading_dense_block_count").unwrap_or(0);
        let layers = (0..n_layer)
            .map(|i| {
                let w = |s: &str| t(&format!("blk.{i}.{s}.weight"));
                let attn = if kv_heads[i] == 0.0 {
                    Attn::Kda(Box::new(Kda {
                        q: w("attn_q")?,
                        k: w("attn_k")?,
                        v: w("attn_v")?,
                        conv: [w("ssm_conv1d_q")?, w("ssm_conv1d_k")?, w("ssm_conv1d_v")?],
                        f_a: w("ssm_f_a")?,
                        dt_b: t(&format!("blk.{i}.ssm_dt.bias"))?,
                        a: t(&format!("blk.{i}.ssm_a"))?,
                        beta: w("ssm_beta")?,
                        g_a: w("ssm_g_a")?,
                        norm: w("ssm_norm")?,
                    }))
                } else {
                    Attn::Mla(Mla { q: w("attn_q")?, kv_a: w("attn_kv_a_mqa")?, kv_a_norm: w("attn_kv_a_norm")?, k_b: w("attn_k_b")?, v_b: w("attn_v_b")?, gate: w("attn_gate")? })
                };
                Ok(Layer {
                    attn_norm: w("attn_norm")?,
                    attn,
                    wo: w("attn_output")?,
                    ffn_norm: w("ffn_norm")?,
                    dense: if i < n_dense { Some([w("ffn_gate")?, w("ffn_up")?, w("ffn_down")?]) } else { None },
                    moe: if i < n_dense {
                        None
                    } else {
                        Some(Moe {
                            router: w("ffn_gate_inp")?,
                            bias: t(&format!("blk.{i}.exp_probs_b.bias"))?,
                            gate: w("ffn_gate_exps")?,
                            up: w("ffn_up_exps")?,
                            down: w("ffn_down_exps")?,
                            shared: [w("ffn_gate_shexp")?, w("ffn_up_shexp")?, w("ffn_down_shexp")?],
                        })
                    },
                    clamp_exp: cl_exp.get(i).copied().unwrap_or(0.0),
                    clamp_sh: cl_sh.get(i).copied().unwrap_or(0.0),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let (rope, kl) = (u("rope.dimension_count")?, u("attention.key_length_mla")?);
        Ok(Self {
            tok_embd: t("token_embd.weight")?,
            out_norm: t("output_norm.weight")?,
            output: t("output.weight").or_else(|_| t("token_embd.weight"))?,
            n_embd: u("embedding_length")?,
            n_head: u("attention.head_count")?,
            dk: u("kda.head_dim")?,
            d_conv: u("ssm.conv_kernel")?,
            lower: f("kda.gate_lower_bound")?,
            lat: u("attention.kv_lora_rank")?,
            nope: kl - rope,
            rope,
            vd: u("attention.value_length_mla")?,
            n_expert: u("expert_count")?,
            n_expert_used: u("expert_used_count")?,
            n_group: u("expert_group_count").unwrap_or(1),
            n_group_used: u("expert_group_used_count").unwrap_or(1),
            n_ff_exp: u("expert_feed_forward_length")?,
            w_scale: f("expert_weights_scale").unwrap_or(1.0),
            eps: f("attention.layer_norm_rms_epsilon")?,
            rope_base: f("rope.freq_base")?,
            kv: layers.iter().map(|_| vec![]).collect(),
            state: layers.iter().map(|_| State::default()).collect(),
            layers,
            n_past: 0,
            g,
        })
    }

    /// x (T x k) times rows [r0, r1) of `w` (a 2-D or flattened 3-D tensor).
    fn mm(&self, w: &TensorInfo, r: std::ops::Range<usize>, x: &[f32]) -> Vec<f32> {
        let (k, rb) = (w.dims[0] as usize, w.row_bytes());
        let mut out = vec![0f32; x.len() / k * r.len()];
        matmul(w.ty, &self.g.data(w)[r.start * rb..r.end * rb], k, x, &mut out);
        out
    }

    fn mm_all(&self, w: &TensorInfo, x: &[f32]) -> Vec<f32> {
        self.mm(w, 0..w.size / w.row_bytes(), x)
    }

    /// NORM rope: adjacent pairs (2i, 2i+1) rotate by pos * base^(-2i/d).
    fn rope(&self, v: &mut [f32], pos: usize) {
        let d = v.len();
        for i in 0..d / 2 {
            let (s, c) = (pos as f32 * self.rope_base.powf(-2.0 * i as f32 / d as f32)).sin_cos();
            let (a, b) = (v[2 * i], v[2 * i + 1]);
            v[2 * i] = a * c - b * s;
            v[2 * i + 1] = a * s + b * c;
        }
    }

    fn swiglu(&self, [gate, up, down]: [&TensorInfo; 3], ff: std::ops::Range<usize>, out: std::ops::Range<usize>, x: &[f32], l: f32) -> Vec<f32> {
        let (g, u) = (self.mm(gate, ff.clone(), x), self.mm(up, ff, x));
        let act: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| swiglu_act(g, u, l)).collect();
        self.mm(down, out, &act)
    }

    /// KDA over T tokens of normed input h (T x e) -> T x (n_head * dk), before attn_output.
    fn kda(&self, k: &Kda, st: &mut State, h: &[f32]) -> Vec<f32> {
        let (g, nh, d, dc) = (&self.g, self.n_head, self.dk, self.d_conv);
        let di = nh * d;
        let t_n = h.len() / self.n_embd;
        // q, k, v: projection, causal conv over (history | new), SiLU.
        let mut qkv: Vec<Vec<f32>> = (0..3)
            .map(|c| {
                let w = [&k.q, &k.k, &k.v][c];
                let p = self.mm_all(w, h);
                let cw = g.f32s(&k.conv[c]);
                let hist = &mut st.conv[c];
                if hist.is_empty() {
                    *hist = vec![0f32; (dc - 1) * di];
                }
                let mut all = hist.clone();
                all.extend_from_slice(&p);
                let mut out = vec![0f32; t_n * di];
                for ti in 0..t_n {
                    for ch in 0..di {
                        let s: f32 = (0..dc).map(|j| all[(ti + j) * di + ch] * cw[ch * dc + j]).sum();
                        out[ti * di + ch] = s * sigmoid(s);
                    }
                }
                *hist = all[t_n * di..].to_vec();
                out
            })
            .collect();
        let v = qkv.pop().unwrap();
        let (mut q, mut kk) = (qkv.remove(0), qkv.remove(0));
        for x in q.chunks_exact_mut(d).chain(kk.chunks_exact_mut(d)) {
            let s = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() + self.eps).sqrt();
            x.iter_mut().for_each(|v| *v *= s);
        }
        let (dt, a) = (g.f32s(&k.dt_b), g.f32s(&k.a));
        let gate: Vec<f32> = self.mm_all(&k.f_a, h).iter().enumerate().map(|(i, &f)| (self.lower * sigmoid((f + dt[i % di]) * a[i % di / d])).exp()).collect();
        let beta: Vec<f32> = self.mm_all(&k.beta, h).iter().map(|&b| sigmoid(b)).collect();
        if st.s.is_empty() {
            st.s = vec![0f32; nh * d * d];
        }
        let scale = 1.0 / (d as f32).sqrt();
        let mut out = vec![0f32; t_n * di];
        // Per head, sequential over tokens (heads in parallel).
        let heads: Vec<Vec<f32>> = st
            .s
            .par_chunks_mut(d * d)
            .enumerate()
            .map(|(hi, s)| {
                let mut o = vec![0f32; t_n * d];
                let mut delta = vec![0f32; d];
                for ti in 0..t_n {
                    let off = ti * di + hi * d;
                    let (qd, kd, vd, gd) = (&q[off..][..d], &kk[off..][..d], &v[off..][..d], &gate[off..][..d]);
                    let b = beta[ti * nh + hi];
                    for row in s.chunks_exact_mut(d) {
                        row.iter_mut().zip(gd).for_each(|(x, a)| *x *= a);
                    }
                    for (j, row) in s.chunks_exact(d).enumerate() {
                        delta[j] = (vd[j] - dot(row, kd)) * b;
                    }
                    for (j, row) in s.chunks_exact_mut(d).enumerate() {
                        row.iter_mut().zip(kd).for_each(|(x, k)| *x += delta[j] * k);
                    }
                    for (j, row) in s.chunks_exact(d).enumerate() {
                        o[ti * d + j] = dot(row, qd) * scale;
                    }
                }
                o
            })
            .collect();
        let og = self.mm_all(&k.g_a, h);
        let nw = g.f32s(&k.norm);
        for ti in 0..t_n {
            for (hi, ho) in heads.iter().enumerate() {
                let dst = &mut out[ti * di + hi * d..][..d];
                dst.copy_from_slice(&ho[ti * d..][..d]);
                rmsnorm(dst, nw, self.eps);
                dst.iter_mut().zip(&og[ti * di + hi * d..][..d]).for_each(|(x, z)| *x *= sigmoid(*z));
            }
        }
        out
    }

    /// Gated MLA over T tokens of normed input h -> T x (n_head * vd), before attn_output.
    fn mla(&mut self, li: usize, h: &[f32]) -> Vec<f32> {
        let (nh, lat, nope, rd, vd) = (self.n_head, self.lat, self.nope, self.rope, self.vd);
        let (kd, row) = (nope + rd, lat + rd);
        let t_n = h.len() / self.n_embd;
        let Attn::Mla(m) = &self.layers[li].attn else { unreachable!() };
        let g = &self.g;
        let mut q = self.mm_all(&m.q, h);
        let mut kv = self.mm_all(&m.kv_a, h);
        for (ti, (qr, kr)) in q.chunks_exact_mut(nh * kd).zip(kv.chunks_exact_mut(row)).enumerate() {
            let pos = self.n_past + ti;
            qr.chunks_exact_mut(kd).for_each(|hq| self.rope(&mut hq[nope..], pos));
            self.rope(&mut kr[lat..], pos);
            rmsnorm(&mut kr[..lat], g.f32s(&m.kv_a_norm), self.eps);
        }
        let mut qf = vec![0f32; t_n * nh * row];
        for hi in 0..nh {
            let qn: Vec<f32> = (0..t_n).flat_map(|ti| q[(ti * nh + hi) * kd..][..nope].iter().copied()).collect();
            let qabs = self.mm(&m.k_b, hi * lat..(hi + 1) * lat, &qn);
            for ti in 0..t_n {
                let dst = &mut qf[(ti * nh + hi) * row..][..row];
                dst[..lat].copy_from_slice(&qabs[ti * lat..][..lat]);
                dst[lat..].copy_from_slice(&q[(ti * nh + hi) * kd + nope..][..rd]);
            }
        }
        let gate: Vec<f32> = self.mm_all(&m.gate, h).iter().map(|&x| sigmoid(x)).collect();
        let f16 = |x: &f32| half::f16::from_f32(*x).to_f32();
        let mut cache = std::mem::take(&mut self.kv[li]);
        cache.extend(kv.iter().map(f16));
        let scale = 1.0 / (kd as f32).sqrt();
        let n_past = self.n_past;
        let mut att = vec![0f32; t_n * nh * lat];
        att.par_chunks_mut(lat).enumerate().for_each(|(idx, out)| {
            let qv = &qf[idx * row..][..row];
            let pos = n_past + idx / nh;
            let mut sc: Vec<f32> = (0..=pos).map(|p| dot(qv, &cache[p * row..][..row]) * scale).collect();
            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0f32;
            for s in &mut sc {
                *s = (*s - mx).exp();
                sum += *s;
            }
            for (p, s) in sc.iter().enumerate() {
                out.iter_mut().zip(&cache[p * row..][..lat]).for_each(|(o, v)| *o += s / sum * v);
            }
        });
        self.kv[li] = cache;
        let mut o_in = vec![0f32; t_n * nh * vd];
        for hi in 0..nh {
            let a: Vec<f32> = (0..t_n).flat_map(|ti| att[(ti * nh + hi) * lat..][..lat].iter().copied()).collect();
            let v = self.mm(&m.v_b, hi * vd..(hi + 1) * vd, &a);
            for ti in 0..t_n {
                let gw = gate[ti * nh + hi];
                o_in[(ti * nh + hi) * vd..][..vd].iter_mut().zip(&v[ti * vd..][..vd]).for_each(|(o, x)| *o = x * gw);
            }
        }
        o_in
    }
}

impl Engine for CpuModel {
    fn n_vocab(&self) -> usize {
        self.output.dims[1] as usize
    }

    fn n_ctx(&self) -> usize {
        usize::MAX
    }

    fn truncate(&mut self, n_past: usize) {
        if n_past >= self.n_past {
            return;
        }
        assert_eq!(n_past, 0, "ling CPU reference: recurrent state can only be reset");
        self.kv.iter_mut().for_each(Vec::clear);
        self.state.iter_mut().for_each(|s| *s = State::default());
        self.n_past = 0;
    }

    fn rewind(&mut self, n: usize) -> usize {
        let n = if n < self.n_past { 0 } else { n };
        self.truncate(n);
        n
    }

    fn recurrent(&self) -> bool {
        true
    }

    fn forward(&mut self, tokens: &[u32]) -> Vec<f32> {
        let e = self.n_embd;
        let t_n = tokens.len();
        let mut x = vec![0f32; t_n * e];
        for (r, &tok) in x.chunks_exact_mut(e).zip(tokens) {
            dequant_row(self.tok_embd.ty, self.g.row(&self.tok_embd, tok as usize), r);
        }

        for li in 0..self.layers.len() {
            let mut h = x.clone();
            h.chunks_exact_mut(e).for_each(|r| rmsnorm(r, self.g.f32s(&self.layers[li].attn_norm), self.eps));
            let a = match &self.layers[li].attn {
                Attn::Kda(k) => {
                    let mut st = std::mem::take(&mut self.state[li]);
                    let a = self.kda(k, &mut st, &h);
                    self.state[li] = st;
                    a
                }
                Attn::Mla(_) => self.mla(li, &h),
            };
            let l = &self.layers[li];
            let o = self.mm_all(&l.wo, &a);
            x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);

            let mut h = x.clone();
            h.chunks_exact_mut(e).for_each(|r| rmsnorm(r, self.g.f32s(&l.ffn_norm), self.eps));
            let ffn = if let Some([gt, up, dn]) = &l.dense {
                self.swiglu([gt, up, dn], 0..gt.dims[1] as usize, 0..e, &h, l.clamp_sh)
            } else {
                let m = l.moe.as_ref().unwrap();
                let ff = self.n_ff_exp;
                let sh = &m.shared;
                let mut out = self.swiglu([&sh[0], &sh[1], &sh[2]], 0..sh[0].dims[1] as usize, 0..e, &h, l.clamp_sh);
                let logits = self.mm_all(&m.router, &h);
                let mut assign: Vec<Vec<(usize, f32)>> = vec![vec![]; self.n_expert];
                let sel = route_grouped(&logits, self.g.f32s(&m.bias), self.n_expert_used, self.n_group, self.n_group_used, self.w_scale);
                for (ti, s) in sel.into_iter().enumerate() {
                    s.into_iter().for_each(|(i, w)| assign[i].push((ti, w)));
                }
                for (ex, toks) in assign.iter().enumerate().filter(|(_, t)| !t.is_empty()) {
                    let xin: Vec<f32> = toks.iter().flat_map(|&(ti, _)| h[ti * e..][..e].iter().copied()).collect();
                    let d = self.swiglu([&m.gate, &m.up, &m.down], ex * ff..(ex + 1) * ff, ex * e..(ex + 1) * e, &xin, l.clamp_exp);
                    for (j, &(ti, w)) in toks.iter().enumerate() {
                        out[ti * e..][..e].iter_mut().zip(&d[j * e..][..e]).for_each(|(a, b)| *a += w * b);
                    }
                }
                out
            };
            x.iter_mut().zip(&ffn).for_each(|(a, b)| *a += b);
        }
        self.n_past += t_n;

        x.chunks_exact_mut(e).for_each(|r| rmsnorm(r, self.g.f32s(&self.out_norm), self.eps));
        self.mm_all(&self.output, &x)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn grouped_routing_drops_experts_outside_the_best_groups() {
        // 4 groups of 4, keep 2, pick 2. Expert 0 (group 0) has the single best score, but group 0's
        // top-2 sum is low; groups 2 and 3 win, so the picks are their best experts (9, 12).
        let mut l = vec![-4f32; 16];
        l[0] = 3.0;
        l[8] = 2.0;
        l[9] = 2.5;
        l[12] = 2.4;
        l[13] = 2.0;
        let sel = super::route_grouped(&l, &[0.0; 16], 2, 4, 2, 1.0);
        let ids: Vec<usize> = sel[0].iter().map(|p| p.0).collect();
        assert_eq!(ids, vec![9, 12]);
        assert!((sel[0].iter().map(|p| p.1).sum::<f32>() - 1.0).abs() < 1e-6);
    }
}
