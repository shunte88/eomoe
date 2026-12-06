//! Qwen3.6-35B-A3B CPU reference forward (llama.cpp arch `qwen35moe`, src/models/qwen35moe.cpp).
//! f32 activations, f16 KV cache on the full-attention layers. Per layer, x += mixer(norm(x));
//! x += ffn(post_attention_norm(x)), where the mixer is one of:
//! - Gated DeltaNet (3 of every 4 layers): qkv -> causal depthwise conv (kernel 4, over the last 3
//!   raw inputs) -> SiLU -> q, k (16 heads, L2-normed), v (32 heads, 128 wide). Each v head h reads
//!   k head h % 16 and keeps a 128x128 state S: S *= exp(g); S += k (x) beta (v - S^T k);
//!   out = S^T q / sqrt(128), with g = softplus(alpha + dt_bias) * ssm_a, beta = sigmoid(beta).
//!   Then rmsnorm(out, ssm_norm) * silu(z) per head, and ssm_out.
//! - Gated attention: attn_q gives [q | gate] per head (256 each); RMS-normed q/k, NEOX rope on the
//!   first 64 dims (IMRoPE with equal text positions), GQA 16/2, output times sigmoid(gate).
//!
//! FFN: 256 routed experts (softmax, top-8, normalised) plus a shared expert scaled by
//! sigmoid(ffn_gate_inp_shexp . x).
//!
//! Qwen4-35B-A3B (`qwen4exp`, docs/research/qwen4-arch.md) is the same skeleton with:
//! - hyper-connections: the residual is 4 streams; each block reads a gated mean of the RMS-normed
//!   streams and adds its output back to stream s scaled by 2 sigmoid(inject_s). A head mix
//!   replaces output_norm;
//! - a 3-gram engram (PLE) added to the streams before layer 1;
//! - sigmoid(z) instead of silu(z) on the DeltaNet output, and merged qkv|z, beta|alpha tensors;
//! - QSA on the attention layers: an indexer scores 4-position blocks by a pooled key, and past
//!   2051 tokens each query sees only its top 512 blocks plus the incomplete tail (dense below).

use crate::cpu::rmsnorm;
use crate::gguf::{Gguf, TensorInfo, Value};
use crate::quant::{dequant_row, dot, matmul};
use crate::qwen3moe::{glu, Glu, route, Engine};
use rayon::prelude::*;

/// Rows of a tensor: Qwen4 merges qkv|z and beta|alpha.
type Rows = (TensorInfo, std::ops::Range<usize>);

fn all_rows(t: TensorInfo) -> Rows {
    let n = t.dims[1] as usize;
    (t, 0..n)
}

struct Delta {
    qkv: Rows,
    z: Rows,
    beta: Rows,
    alpha: Rows,
    dt_bias: TensorInfo,
    a: TensorInfo,
    conv: TensorInfo,
    norm: TensorInfo,
    out: TensorInfo,
}

struct Attn {
    q: TensorInfo,
    k: TensorInfo,
    v: TensorInfo,
    q_norm: TensorInfo,
    k_norm: TensorInfo,
    wo: TensorInfo,
    idx: Option<Idx>,
}

/// QSA indexer projections (qwen4exp full-attention layers).
struct Idx {
    q: TensorInfo,
    k: TensorInfo,
    q_norm: TensorInfo,
    k_norm: TensorInfo,
}

enum Norm1 {
    Rms(TensorInfo),
    Hc(Box<Hc>),
}

const HC: usize = 4;

enum Mixer {
    Delta(Box<Delta>),
    Attn(Box<Attn>),
}

/// Hyper-connection mix: per-stream RMS gamma {e, 4}, down (+ 4 inject rows) {4e, low (+4)}, up {low, 4e}.
struct Hc {
    norm: TensorInfo,
    /// hc_*_down_inject, or hc_*_down alone when the inject rows ship split (Flash-Next: Q8_0 + BF16).
    down: TensorInfo,
    inject: Option<TensorInfo>,
    up: TensorInfo,
}

struct Ple {
    key: TensorInfo,
    value: TensorInfo,
    norm_key: TensorInfo,
    norm_query: TensorInfo,
    norm_conv: TensorInfo,
    /// {4, 4e} depthwise conv taps, dequantized.
    conv: Vec<f32>,
    table: TensorInfo,
    hash: PleHash,
}

/// The engram's n-gram hash (llm_graph_input_qwen4exp_ple::set_input).
pub struct PleHash {
    pub mult: Vec<u64>,
    pub offsets: Vec<u64>,
    pub vocab: Vec<u64>,
    pub per_gram: usize,
    pub eos: u32,
}

impl PleHash {
    pub fn from_gguf(g: &Gguf, arch: &str) -> Result<Self, String> {
        let k = |k: &str| format!("{arch}.ple.{k}");
        let u64s = |n: &str| -> Result<Vec<u64>, String> {
            let a = g.arr(&k(n)).ok_or(format!("missing {}", k(n)))?;
            a.iter().map(|v| match v { Value::U64(x) => Ok(*x), Value::I64(x) => Ok(*x as u64), _ => Err(format!("{}: not an integer", k(n))) }).collect()
        };
        let u = |n: &str| g.u64(&k(n)).ok_or(format!("missing {}", k(n)));
        Ok(Self { mult: u64s("layer_multipliers")?, offsets: u64s("head_offsets")?, vocab: u64s("head_vocab_sizes")?, per_gram: u("heads_per_ngram")? as usize, eos: u("eos_token_id")? as u32 })
    }

    /// Table rows for the token at position p of `toks` (n-gram = toks[p], toks[p-1], ...).
    /// A missing or <|endoftext|> predecessor cuts the context: it and every older one read as eos.
    pub fn rows(&self, toks: &[u32], p: usize) -> Vec<usize> {
        let n = self.mult.len();
        let mut ctx = vec![toks[p] as u64; n];
        let mut cut = false;
        for s in 1..n {
            cut = cut || p < s || toks[p - s] == self.eos;
            ctx[s] = if cut { self.eos as u64 } else { toks[p - s] as u64 };
        }
        let mut rows = vec![];
        for gram in 2..=n {
            let mixed = (0..gram).fold(0u64, |m, j| m ^ ctx[j].wrapping_mul(self.mult[j]));
            for g in 0..self.per_gram {
                let h = (gram - 2) * self.per_gram + g;
                rows.push((mixed % self.vocab[h] + self.offsets[h]) as usize);
            }
        }
        rows
    }
}

struct Layer {
    /// qwen35moe: attn_norm and post_attention_norm; qwen4exp: the two hyper-connection mixes.
    norms: Norms,
    ple: Option<Box<Ple>>,
    mixer: Mixer,
    router: TensorInfo,
    gate: TensorInfo,
    up: TensorInfo,
    down: TensorInfo,
    shared: [TensorInfo; 3],
    shared_gate: TensorInfo,
}

enum Norms {
    Rms(TensorInfo, TensorInfo),
    Hc(Box<[Hc; 2]>),
}

/// Per-layer sequence state: conv (3 raw qkv rows) + ssm (heads x 128 x 128, stored S^T) for
/// DeltaNet layers, f16-rounded k/v rows for attention layers.
#[derive(Default, Clone)]
struct State {
    conv: Vec<f32>,
    ssm: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    /// PLE conv input history, (kernel - 1) * ngram rows of 4e.
    ple: Vec<f32>,
    /// QSA: f16-rounded raw indexer keys per position, pooled keys per complete block.
    kraw: Vec<f32>,
    kpool: Vec<f32>,
}

pub struct CpuModel {
    g: Gguf,
    layers: Vec<Layer>,
    tok_embd: TensorInfo,
    head: Norm1,
    /// DeltaNet output gate: sigmoid(z) (qwen4exp) instead of silu(z).
    sigmoid_gate: bool,
    /// Every token so far (the engram hashes predecessors).
    toks: Vec<u32>,
    output: TensorInfo,
    n_embd: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    n_rot: usize,
    /// DeltaNet: k heads (group_count), v heads (time_step_rank), head width (state_size), conv kernel.
    nk: usize,
    nv: usize,
    dk: usize,
    d_conv: usize,
    n_expert: usize,
    n_expert_used: usize,
    n_ff_exp: usize,
    eps: f32,
    rope_base: f32,
    state: Vec<State>,
    n_past: usize,
    /// QSA: indexer heads x width, block size, blocks kept per query.
    idx_heads: usize,
    idx_dim: usize,
    kpool: usize,
    idx_top: usize,
}

impl CpuModel {
    pub fn new(g: Gguf) -> Result<Self, String> {
        let arch = g.str("general.architecture").unwrap_or("").to_string();
        if arch != "qwen35moe" && arch != "qwen4exp" {
            return Err(format!("not a qwen35moe / qwen4exp model: {arch:?}"));
        }
        let qwen4 = arch == "qwen4exp";
        let u = |k: &str| g.u64(&format!("{arch}.{k}")).map(|v| v as usize).ok_or(format!("missing {arch}.{k}"));
        let f = |k: &str| g.f64(&format!("{arch}.{k}")).map(|v| v as f32).ok_or(format!("missing {arch}.{k}"));
        let u64s = |k: &str| -> Result<Vec<u64>, String> {
            let a = g.arr(&format!("{arch}.{k}")).ok_or(format!("missing {arch}.{k}"))?;
            a.iter().map(|v| match v { Value::U64(x) => Ok(*x), Value::I64(x) => Ok(*x as u64), _ => Err(format!("{arch}.{k}: not an integer")) }).collect()
        };
        let t = |n: &str| g.tensor(n).cloned().ok_or(format!("missing tensor {n}"));
        let n_layer = u("block_count")?;
        let ple_layers = if qwen4 { u64s("ple.layers")? } else { vec![] };
        let recurrent: Vec<bool> = match g.arr(&format!("{arch}.attention.recurrent_layers")) {
            Some(a) => a.iter().map(|v| matches!(v, Value::Bool(true))).collect(),
            None => (0..n_layer).map(|i| (i + 1) % u("full_attention_interval").unwrap_or(4) != 0).collect(),
        };
        let layers = (0..n_layer)
            .map(|i| {
                let w = |s: &str| t(&format!("blk.{i}.{s}.weight"));
                let hc = |k: &str| -> Result<Hc, String> {
                    let (down, inject) = match w(&format!("hc_{k}_down_inject")) {
                        Ok(m) => (m, None),
                        Err(_) => (w(&format!("hc_{k}_down"))?, Some(w(&format!("hc_{k}_inject"))?)),
                    };
                    Ok(Hc { norm: w(&format!("hc_{k}_norm"))?, down, inject, up: w(&format!("hc_{k}_up"))? })
                };
                // Merged (qwen4exp): attn_qkv_gate = qkv | z, ssm_beta_alpha = beta | alpha.
                let split = |merged: &str, a: &str, b: &str| -> Result<(Rows, Rows), String> {
                    match w(merged) {
                        Ok(m) => {
                            // z is ssm.inner_size wide; beta and alpha are equal halves.
                            let n = m.dims[1] as usize;
                            let cut = if merged == "attn_qkv_gate" { n - u("ssm.inner_size")? } else { n / 2 };
                            Ok(((m.clone(), 0..cut), (m, cut..n)))
                        }
                        Err(_) => Ok((all_rows(w(a)?), all_rows(w(b)?))),
                    }
                };
                let ple = if ple_layers.contains(&(i as u64)) {
                    let conv_t = w("ple_conv1d")?;
                    let mut conv = vec![0f32; (conv_t.dims[0] * conv_t.dims[1]) as usize];
                    crate::quant::dequant_row(conv_t.ty, g.data(&conv_t), &mut conv);
                    Some(Box::new(Ple {
                        key: w("ple_key")?,
                        value: w("ple_value")?,
                        norm_key: w("ple_norm_key")?,
                        norm_query: w("ple_norm_query")?,
                        norm_conv: w("ple_norm_conv")?,
                        conv,
                        table: t("per_layer_token_embd.weight")?,
                        hash: PleHash::from_gguf(&g, &arch)?,
                    }))
                } else {
                    None
                };
                Ok(Layer {
                    norms: if qwen4 { Norms::Hc(Box::new([hc("attn")?, hc("ffn")?])) } else { Norms::Rms(w("attn_norm")?, w("post_attention_norm")?) },
                    ple,
                    mixer: if recurrent[i] {
                        let ((qkv, z), (beta, alpha)) = (split("attn_qkv_gate", "attn_qkv", "attn_gate")?, split("ssm_beta_alpha", "ssm_beta", "ssm_alpha")?);
                        Mixer::Delta(Box::new(Delta {
                            qkv,
                            z,
                            beta,
                            alpha,
                            dt_bias: t(&format!("blk.{i}.ssm_dt.bias"))?,
                            a: t(&format!("blk.{i}.ssm_a"))?,
                            conv: w("ssm_conv1d")?,
                            norm: w("ssm_norm")?,
                            out: w("ssm_out")?,
                        }))
                    } else {
                        Mixer::Attn(Box::new(Attn {
                            q: w("attn_q")?,
                            k: w("attn_k")?,
                            v: w("attn_v")?,
                            q_norm: w("attn_q_norm")?,
                            k_norm: w("attn_k_norm")?,
                            wo: w("attn_output")?,
                            idx: if qwen4 {
                                Some(Idx { q: w("indexer.q_proj")?, k: w("indexer.k_proj")?, q_norm: w("indexer.q_norm")?, k_norm: w("indexer.k_norm")? })
                            } else {
                                None
                            },
                        }))
                    },
                    router: w("ffn_gate_inp")?,
                    gate: w("ffn_gate_exps")?,
                    up: w("ffn_up_exps")?,
                    down: w("ffn_down_exps")?,
                    shared: [w("ffn_gate_shexp")?, w("ffn_up_shexp")?, w("ffn_down_shexp")?],
                    shared_gate: w("ffn_gate_inp_shexp")?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let (idx_heads, idx_dim, kpool, idx_top) = match qwen4 {
            true => {
                let q = crate::qwen3moe::Qsa::read(&g)?;
                (q.heads, q.dim, q.kpool, q.top)
            }
            false => (0, 0, 1, usize::MAX),
        };
        Ok(Self {
            idx_heads,
            idx_dim,
            kpool,
            idx_top,
            tok_embd: t("token_embd.weight")?,
            head: if qwen4 { Norm1::Hc(Box::new(Hc { norm: t("output_hc_norm.weight")?, down: t("output_hc_down.weight")?, inject: None, up: t("output_hc_up.weight")? })) } else { Norm1::Rms(t("output_norm.weight")?) },
            sigmoid_gate: qwen4,
            toks: vec![],
            output: t("output.weight").or_else(|_| t("token_embd.weight"))?,
            n_embd: u("embedding_length")?,
            n_head: u("attention.head_count")?,
            n_head_kv: u("attention.head_count_kv")?,
            head_dim: u("attention.key_length")?,
            n_rot: u("rope.dimension_count")?,
            nk: u("ssm.group_count")?,
            nv: u("ssm.time_step_rank")?,
            dk: u("ssm.state_size")?,
            d_conv: u("ssm.conv_kernel")?,
            n_expert: u("expert_count")?,
            n_expert_used: u("expert_used_count")?,
            n_ff_exp: u("expert_feed_forward_length")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
            rope_base: f("rope.freq_base")?,
            state: vec![State::default(); layers.len()],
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

    /// NEOX rope on the first n_rot dims: pairs (i, i + n_rot/2) rotate by pos * base^(-2i/n_rot).
    fn rope(&self, v: &mut [f32], pos: usize) {
        let half = self.n_rot / 2;
        for i in 0..half {
            let (s, c) = (pos as f32 * self.rope_base.powf(-2.0 * i as f32 / self.n_rot as f32)).sin_cos();
            let (a, b) = (v[i], v[i + half]);
            v[i] = a * c - b * s;
            v[i + half] = a * s + b * c;
        }
    }

    fn swiglu(&self, [gate, up, down]: [&TensorInfo; 3], ff: std::ops::Range<usize>, out: std::ops::Range<usize>, x: &[f32]) -> Vec<f32> {
        let (g, u) = (self.mm(gate, ff.clone(), x), self.mm(up, ff, x));
        let act: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| glu(Glu::Silu, g, u)).collect();
        self.mm(down, out, &act)
    }

    /// Block input: RMS norm (qwen35moe), or the hyper-connection mix and its inject weights.
    fn block_input(&self, norms: &Norms, which: usize, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        match norms {
            Norms::Rms(a, b) => {
                let mut h = x.to_vec();
                let w = self.g.f32s(if which == 0 { a } else { b });
                h.chunks_exact_mut(self.n_embd).for_each(|r| rmsnorm(r, w, self.eps));
                (h, vec![])
            }
            Norms::Hc(hc) => self.hc_mix(&hc[which], x),
        }
    }

    /// x += o, or per HC stream s: x[s] += 2 sigmoid(inject[s]) o.
    fn residual_add(&self, x: &mut [f32], o: &[f32], inject: &[f32]) {
        let e = self.n_embd;
        if inject.is_empty() {
            x.iter_mut().zip(o).for_each(|(a, b)| *a += b);
            return;
        }
        for ((xs, w), ti) in x.chunks_exact_mut(e).zip(inject).zip((0..).map(|i| i / HC)) {
            let w = 2.0 / (1.0 + (-w).exp());
            xs.iter_mut().zip(&o[ti * e..][..e]).for_each(|(a, b)| *a += w * b);
        }
    }

    /// Per-stream RMS norm with a {e, HC} gamma.
    fn group_norm(&self, x: &mut [f32], w: &TensorInfo) {
        let (e, w) = (self.n_embd, self.g.f32s(w));
        x.chunks_exact_mut(e).enumerate().for_each(|(i, r)| rmsnorm(r, &w[(i % HC) * e..][..e], self.eps));
    }

    /// Hyper-connection mix (build_hc_mix): xn = group_norm(x); [lo | inject] = down . xn / HC;
    /// h = mean_s xn[s] * sigmoid((up . silu(lo))[s]). Returns (h, inject), T x e and T x HC.
    fn hc_mix(&self, hc: &Hc, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let e = self.n_embd;
        let mut xn = x.to_vec();
        self.group_norm(&mut xn, &hc.norm);
        let (low, d) = (hc.up.dims[0] as usize, self.mm_all(&hc.down, &xn));
        let (rows, li): (usize, Vec<f32>) = match &hc.inject {
            None => (hc.down.dims[1] as usize, d),
            Some(inj) => {
                let (nd, ni) = (hc.down.dims[1] as usize, inj.dims[1] as usize);
                let j = self.mm_all(inj, &xn);
                (nd + ni, d.chunks_exact(nd).zip(j.chunks_exact(ni)).flat_map(|(a, b)| a.iter().chain(b).copied()).collect())
            }
        };
        let li: Vec<f32> = li.iter().map(|v| v / HC as f32).collect();
        let lo: Vec<f32> = li.chunks_exact(rows).flat_map(|c| c[..low].iter().map(|&v| v / (1.0 + (-v).exp()))).collect();
        let gate = self.mm_all(&hc.up, &lo);
        let mut h = vec![0f32; xn.len() / HC];
        for (i, (xs, gs)) in xn.chunks_exact(e).zip(gate.chunks_exact(e)).enumerate() {
            let hr = &mut h[i / HC * e..][..e];
            hr.iter_mut().zip(xs.iter().zip(gs)).for_each(|(o, (x, g))| *o += x / (1.0 + (-g).exp()) / HC as f32);
        }
        let inject = li.chunks_exact(rows).flat_map(|c| c[low..].to_vec()).collect();
        (h, inject)
    }

    /// The engram (build_ple), on the HC streams x before layer 1's attention mix.
    fn ple(&self, p: &Ple, st: &mut State, x: &mut [f32]) {
        let (e, g) = (self.n_embd, &self.g);
        let t_n = x.len() / (HC * e);
        let p0 = self.toks.len() - t_n;
        let dh = p.table.dims[0] as usize;
        let mut emb = vec![];
        for ti in 0..t_n {
            for r in p.hash.rows(&self.toks, p0 + ti) {
                let mut row = vec![0f32; dh];
                dequant_row(p.table.ty, g.row(&p.table, r), &mut row);
                emb.extend(row);
            }
        }
        let mut key = self.mm_all(&p.key, &emb); // T x HC x e
        self.group_norm(&mut key, &p.norm_key);
        let mut query = x.to_vec();
        self.group_norm(&mut query, &p.norm_query);
        let value = self.mm_all(&p.value, &emb); // T x e
        let mut gated = vec![0f32; x.len()];
        for (i, gr) in gated.chunks_exact_mut(e).enumerate() {
            let s = dot(&key[i * e..][..e], &query[i * e..][..e]) / (e as f32).sqrt();
            let sgn = if s > 0.0 { 1.0 } else if s < 0.0 { -1.0 } else { 0.0 };
            let gate = 1.0 / (1.0 + (-sgn * s.abs().max(1e-6).sqrt()).exp());
            gr.iter_mut().zip(&value[i / HC * e..][..e]).for_each(|(o, v)| *o = v * gate);
        }
        let mut n = gated.clone();
        self.group_norm(&mut n, &p.norm_conv);
        // Causal depthwise conv over [history | n], taps at -9, -6, -3, 0 (dilation = ngram).
        let (w, kern, dil, ch) = (&p.conv, p.conv.len() / (HC * e), p.hash.mult.len(), HC * e);
        let hist = (kern - 1) * dil;
        if st.ple.is_empty() {
            st.ple = vec![0.0; hist * ch];
        }
        let buf = [&st.ple[..], &n[..]].concat();
        for ti in 0..t_n {
            for c in 0..ch {
                let v: f32 = (0..kern).map(|k| w[c * kern + k] * buf[(ti + k * dil) * ch + c]).sum();
                x[ti * ch + c] += gated[ti * ch + c] + v / (1.0 + (-v).exp());
            }
        }
        st.ple = buf[t_n * ch..].to_vec();
    }

    /// Routed experts plus the sigmoid-gated shared expert, on block input h.
    fn ffn(&self, l: &Layer, h: &[f32]) -> Vec<f32> {
        let (e, g, ff) = (self.n_embd, &self.g, self.n_ff_exp);
        let mut out = self.swiglu([&l.shared[0], &l.shared[1], &l.shared[2]], 0..l.shared[0].dims[1] as usize, 0..e, h);
        let sg = g.f32s(&l.shared_gate);
        for (o, hr) in out.chunks_exact_mut(e).zip(h.chunks_exact(e)) {
            let s = 1.0 / (1.0 + (-dot(sg, hr)).exp());
            o.iter_mut().for_each(|v| *v *= s);
        }
        let logits = self.mm_all(&l.router, h);
        let mut assign: Vec<Vec<(usize, f32)>> = vec![vec![]; self.n_expert];
        for (ti, sel) in route(&logits, self.n_expert, self.n_expert_used).into_iter().enumerate() {
            sel.into_iter().for_each(|(i, w)| assign[i].push((ti, w)));
        }
        for (ex, toks) in assign.iter().enumerate().filter(|(_, t)| !t.is_empty()) {
            let xin: Vec<f32> = toks.iter().flat_map(|&(ti, _)| h[ti * e..][..e].iter().copied()).collect();
            let d = self.swiglu([&l.gate, &l.up, &l.down], ex * ff..(ex + 1) * ff, ex * e..(ex + 1) * e, &xin);
            for (j, &(ti, w)) in toks.iter().enumerate() {
                out[ti * e..][..e].iter_mut().zip(&d[j * e..][..e]).for_each(|(a, b)| *a += w * b);
            }
        }
        out
    }

    fn delta_net(&self, d: &Delta, st: &mut State, h: &[f32]) -> Vec<f32> {
        let g = &self.g;
        let (nk, nv, dk) = (self.nk, self.nv, self.dk);
        let ch = 2 * nk * dk + nv * dk;
        let t_n = h.len() / self.n_embd;
        let rows = |r: &Rows| self.mm(&r.0, r.1.clone(), h);
        let (qkv, z, beta, alpha) = (rows(&d.qkv), rows(&d.z), rows(&d.beta), rows(&d.alpha));

        // Causal depthwise conv over [cached raw rows | new rows], then SiLU.
        let hist = self.d_conv - 1;
        if st.conv.is_empty() {
            st.conv = vec![0.0; hist * ch];
            st.ssm = vec![0.0; nv * dk * dk];
        }
        let buf = [&st.conv[..], &qkv[..]].concat();
        let w = g.f32s(&d.conv);
        let mut c = vec![0f32; t_n * ch];
        for (ti, row) in c.chunks_exact_mut(ch).enumerate() {
            for (j, o) in row.iter_mut().enumerate() {
                let s: f32 = (0..self.d_conv).map(|k| buf[(ti + k) * ch + j] * w[j * self.d_conv + k]).sum();
                *o = s / (1.0 + (-s).exp());
            }
            // L2-norm q and k per head: x / sqrt(sum x^2 + eps).
            for hd in row[..2 * nk * dk].chunks_exact_mut(dk) {
                let s = 1.0 / (hd.iter().map(|v| v * v).sum::<f32>() + self.eps).sqrt();
                hd.iter_mut().for_each(|v| *v *= s);
            }
        }
        st.conv = buf[t_n * ch..].to_vec();

        // Gated delta rule, one v head per task. m[j*dk + i] = S[i][j].
        let (dt, a) = (g.f32s(&d.dt_bias), g.f32s(&d.a));
        let scale = 1.0 / (dk as f32).sqrt();
        let heads: Vec<Vec<f32>> = st
            .ssm
            .par_chunks_mut(dk * dk)
            .enumerate()
            .map(|(hi, m)| {
                let kh = hi % nk;
                let mut out = vec![0f32; t_n * dk];
                let mut delta = vec![0f32; dk];
                for ti in 0..t_n {
                    let row = &c[ti * ch..][..ch];
                    let (q, k, v) = (&row[kh * dk..][..dk], &row[(nk + kh) * dk..][..dk], &row[(2 * nk + hi) * dk..][..dk]);
                    let x = alpha[ti * nv + hi] + dt[hi];
                    let sp = if x > 20.0 { x } else { x.exp().ln_1p() };
                    let decay = (sp * a[hi]).exp();
                    let b = 1.0 / (1.0 + (-beta[ti * nv + hi]).exp());
                    m.iter_mut().for_each(|s| *s *= decay);
                    for j in 0..dk {
                        delta[j] = (v[j] - dot(&m[j * dk..][..dk], k)) * b;
                    }
                    for j in 0..dk {
                        m[j * dk..][..dk].iter_mut().zip(k).for_each(|(s, k)| *s += delta[j] * k);
                    }
                    for j in 0..dk {
                        out[ti * dk + j] = dot(&m[j * dk..][..dk], q) * scale;
                    }
                }
                out
            })
            .collect();
        let mut o = vec![0f32; t_n * nv * dk];
        for (hi, ho) in heads.iter().enumerate() {
            for ti in 0..t_n {
                let dst = &mut o[(ti * nv + hi) * dk..][..dk];
                dst.copy_from_slice(&ho[ti * dk..][..dk]);
                rmsnorm(dst, g.f32s(&d.norm), self.eps);
                let gate = |z: f32| if self.sigmoid_gate { 1.0 / (1.0 + (-z).exp()) } else { z / (1.0 + (-z).exp()) };
                dst.iter_mut().zip(&z[(ti * nv + hi) * dk..][..dk]).for_each(|(v, &z)| *v *= gate(z));
            }
        }
        self.mm_all(&d.out, &o)
    }

    fn attention(&self, at: &Attn, st: &mut State, h: &[f32]) -> Vec<f32> {
        let g = &self.g;
        let (nh, nkv, hd) = (self.n_head, self.n_head_kv, self.head_dim);
        let t_n = h.len() / self.n_embd;
        let mut qg = self.mm_all(&at.q, h); // T x nh x [q | gate]
        let mut k = self.mm_all(&at.k, h);
        let v = self.mm_all(&at.v, h);
        for ti in 0..t_n {
            let pos = self.n_past + ti;
            for q in qg[ti * nh * 2 * hd..][..nh * 2 * hd].chunks_exact_mut(2 * hd) {
                rmsnorm(&mut q[..hd], g.f32s(&at.q_norm), self.eps);
                self.rope(&mut q[..hd], pos);
            }
            for kr in k[ti * nkv * hd..][..nkv * hd].chunks_exact_mut(hd) {
                rmsnorm(kr, g.f32s(&at.k_norm), self.eps);
                self.rope(kr, pos);
            }
        }
        let sel = at.idx.as_ref().map(|ix| self.qsa(ix, st, h));
        let f16 = |x: &f32| half::f16::from_f32(*x).to_f32();
        st.k.extend(k.iter().map(f16));
        st.v.extend(v.iter().map(f16));
        let (kc, vc) = (&st.k, &st.v);

        let scale = 1.0 / (hd as f32).sqrt();
        let (n_past, grp) = (self.n_past, nh / nkv);
        let mut att = vec![0f32; t_n * nh * hd];
        att.par_chunks_mut(hd).enumerate().for_each(|(idx, out)| {
            let (ti, hi) = (idx / nh, idx % nh);
            let q = &qg[(ti * nh + hi) * 2 * hd..][..2 * hd];
            let kv = hi / grp;
            let mut sc: Vec<f32> = (0..=n_past + ti).map(|p| dot(&q[..hd], &kc[(p * nkv + kv) * hd..][..hd]) * scale).collect();
            if let Some(Some(vis)) = sel.as_ref().map(|s| &s[ti]) {
                sc.iter_mut().zip(vis).filter(|(_, v)| !**v).for_each(|(s, _)| *s = f32::NEG_INFINITY);
            }
            let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0f32;
            for s in &mut sc {
                *s = (*s - m).exp();
                sum += *s;
            }
            for (p, s) in sc.iter().enumerate() {
                out.iter_mut().zip(&vc[(p * nkv + kv) * hd..][..hd]).for_each(|(o, v)| *o += s / sum * v);
            }
            out.iter_mut().zip(&q[hd..]).for_each(|(o, gt)| *o /= 1.0 + (-gt).exp());
        });
        self.mm_all(&at.wo, &att)
    }
}

impl CpuModel {
    /// QSA selection (docs/research/qwen4-arch.md 1.9) for the tokens of h: appends their raw
    /// indexer keys and the newly completed blocks' pooled keys to st, then per token the visible
    /// positions, or None while every complete block fits in the top idx_top (dense).
    fn qsa(&self, ix: &Idx, st: &mut State, h: &[f32]) -> Vec<Option<Vec<bool>>> {
        let (g, d, kp) = (&self.g, self.idx_dim, self.kpool);
        let t_n = h.len() / self.n_embd;
        let f16 = |x: f32| half::f16::from_f32(x).to_f32();
        st.kraw.extend(self.mm_all(&ix.k, h).into_iter().map(f16));
        // Pooled key of block b: rmsnorm(mean of its raw keys) * k_norm, roped at b's first position.
        while (st.kpool.len() / d + 1) * kp <= self.n_past + t_n {
            let b = st.kpool.len() / d;
            let mut m: Vec<f32> = (0..d).map(|i| (0..kp).map(|j| st.kraw[(b * kp + j) * d + i]).sum::<f32>() / kp as f32).collect();
            rmsnorm(&mut m, g.f32s(&ix.k_norm), self.eps);
            self.rope(&mut m, b * kp);
            st.kpool.extend(m.into_iter().map(f16));
        }
        let mut q = self.mm_all(&ix.q, h);
        for (r, qh) in q.chunks_exact_mut(d).enumerate() {
            rmsnorm(qh, g.f32s(&ix.q_norm), self.eps);
            self.rope(qh, self.n_past + r / self.idx_heads);
        }
        let (kpool, scale) = (&st.kpool, 1.0 / (d as f32).sqrt());
        (0..t_n)
            .into_par_iter()
            .map(|ti| {
                let p = self.n_past + ti;
                let nc = (p + 1) / kp;
                if nc <= self.idx_top {
                    return None;
                }
                let qt = &q[ti * self.idx_heads * d..][..self.idx_heads * d];
                let score: Vec<f32> = (0..nc)
                    .map(|b| qt.chunks_exact(d).map(|qh| dot(qh, &kpool[b * d..][..d]).max(0.0) * scale).sum())
                    .collect();
                let mut ids: Vec<usize> = (0..nc).collect();
                // Ties to the lowest block, as qsa_select on the GPU (relu makes zero ties common).
                ids.select_nth_unstable_by(self.idx_top - 1, |a, b| score[*b].total_cmp(&score[*a]).then(a.cmp(b)));
                let mut vis = vec![false; p + 1];
                ids[..self.idx_top].iter().for_each(|&b| vis[b * kp..][..kp].fill(true));
                vis[nc * kp..].fill(true);
                Some(vis)
            })
            .collect()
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

    /// Recurrent state can't rewind: only "keep everything" or a full reset.
    fn truncate(&mut self, n_past: usize) {
        if n_past >= self.n_past {
            return;
        }
        assert_eq!(n_past, 0, "qwen35 CPU reference: recurrent state can only be reset");
        self.state.iter_mut().for_each(|s| *s = State::default());
        self.toks.clear();
        self.n_past = 0;
    }

    fn forward(&mut self, tokens: &[u32]) -> Vec<f32> {
        let e = self.n_embd;
        let t_n = tokens.len();
        let g = &self.g;
        self.toks.extend_from_slice(tokens);

        let mut x = vec![0f32; t_n * e];
        for (r, &tok) in x.chunks_exact_mut(e).zip(tokens) {
            dequant_row(self.tok_embd.ty, g.row(&self.tok_embd, tok as usize), r);
        }
        // qwen4exp: the residual is HC streams per token, each starting as the embedding.
        if matches!(self.head, Norm1::Hc(_)) {
            x = x.chunks_exact(e).flat_map(|r| r.repeat(HC)).collect();
        }

        let mut state = std::mem::take(&mut self.state);
        for (l, st) in self.layers.iter().zip(&mut state) {
            if let Some(p) = &l.ple {
                self.ple(p, st, &mut x);
            }
            let (h, inject) = self.block_input(&l.norms, 0, &x);
            let o = match &l.mixer {
                Mixer::Delta(d) => self.delta_net(d, st, &h),
                Mixer::Attn(a) => self.attention(a, st, &h),
            };
            self.residual_add(&mut x, &o, &inject);
            let (h, inject) = self.block_input(&l.norms, 1, &x);
            let o = self.ffn(l, &h);
            self.residual_add(&mut x, &o, &inject);
        }
        self.state = state;
        self.n_past += t_n;

        let h = match &self.head {
            Norm1::Rms(w) => {
                x.chunks_exact_mut(e).for_each(|r| rmsnorm(r, g.f32s(w), self.eps));
                x
            }
            Norm1::Hc(hc) => self.hc_mix(hc, &x).0,
        };
        self.mm_all(&self.output, &h)
    }
}

#[cfg(test)]
mod tests {
    use super::PleHash;

    /// Qwen4-35B-A3B's hash parameters; expected rows from docs/research/qwen4-arch.md 1.7
    /// (computed from llama.cpp's formula in Python).
    #[test]
    fn ple_hash_matches_spec_vectors() {
        let h = PleHash {
            mult: vec![23703573157769, 20109073645365, 8052911324071],
            offsets: vec![0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747],
            vocab: vec![10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339],
            per_gram: 8,
            eos: 248044,
        };
        // p = 0: both predecessors missing, read as eos.
        assert_eq!(h.rows(&[100], 0), [5545709, 16755459, 21749681, 38186478, 46929569, 58784278, 66626256, 72945455, 84194063, 90471018, 108727164, 114620943, 120107982, 131727335, 144452681, 158008348]);
        assert_eq!(h.rows(&[100, 200, 300], 2), [6259723, 12723111, 27439337, 33525505, 49653842, 52559602, 63294307, 72452829, 80933319, 92836577, 108572479, 110493220, 123061349, 136282525, 146672077, 158510839]);
        // An eos predecessor cuts everything older: (100, eos, 7) hashes as (100, eos, eos).
        assert_eq!(h.rows(&[7, 248044, 100], 2), h.rows(&[100], 0));
        assert_eq!(h.rows(&[248044], 0), [1179884, 18354432, 27190838, 30055442, 42552116, 57868728, 64784150, 71135977, 87339278, 94072764, 108971965, 118838105, 126544371, 133134963, 144843055, 159640977]);
    }
}
