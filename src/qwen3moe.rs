//! qwen3moe weight map and routing, shared by the CPU reference and the CUDA engine
//! (mirrors llama.cpp src/models/qwen3moe.cpp). The CUDA engine also loads gpt-oss through it
//! (`Hparams::oai`): biases, sinks, sliding window, YaRN rope, see src/gptoss.rs; and
//! GLM-4.7-Flash (`Hparams::glm`): MLA attention, a dense first layer, sigmoid routing with
//! exp_probs_b and a shared expert, see src/glm.rs; and Flint 1.1 (`Hparams::pattern`): per-layer
//! sliding-window RoPE vs global NoPE attention with sinks and QK-norm, two dense leading layers,
//! sigmoid routing without a selection bias, a shared expert (llama.cpp src/models/flint.cpp).

use crate::gguf::{Gguf, TensorInfo};

/// A forward-pass engine: run tokens at positions n_past.. and return T x n_vocab logits.
pub trait Engine {
    fn n_vocab(&self) -> usize;
    /// Positions the KV cache can hold.
    fn n_ctx(&self) -> usize;
    /// Keep the first `n_past` positions of the KV cache, drop the rest.
    fn truncate(&mut self, n_past: usize);
    /// Keep at most the first `n` positions; returns how many were kept. Recurrent engines
    /// (qwen35) keep all or none: their state can't rewind.
    fn rewind(&mut self, n: usize) -> usize {
        self.truncate(n);
        n
    }
    fn reset(&mut self) {
        self.truncate(0)
    }
    /// Recurrent engines: save the current sequence's state at its current position, so a later
    /// `rewind` to at least that position resumes there instead of from 0.
    fn checkpoint(&mut self) {}
    /// Recurrent state (qwen35): `rewind` can only go back to 0 or to a `checkpoint`.
    fn recurrent(&self) -> bool {
        false
    }
    /// Sequences the KV cache can hold at once. They share the `n_ctx` positions.
    fn n_seq(&self) -> usize {
        1
    }
    /// KV is allocated to sequences in pages of this many positions.
    fn kv_page(&self) -> usize {
        1
    }
    /// Make `seq` (< n_seq) the sequence `forward` and `truncate` act on.
    fn select(&mut self, seq: usize) {
        assert_eq!(seq, 0, "single-sequence engine");
    }
    /// One token for each of several sequences, in one pass where the engine can:
    /// rows (seq, token) -> rows x n_vocab logits.
    fn decode_batch(&mut self, rows: &[(usize, u32)]) -> Vec<f32> {
        let mut out = vec![];
        for &(s, t) in rows {
            self.select(s);
            out.extend(self.forward_last(&[t]));
        }
        out
    }
    /// Copy of the selected sequence's whole KV cache, for `kv_restore`. Empty: unsupported.
    fn kv_save(&mut self) -> Vec<u8> {
        vec![]
    }
    /// Load the first `n` positions of a `kv_save` image into the selected, empty sequence.
    fn kv_restore(&mut self, _data: &[u8], _n: usize) {
        unimplemented!("kv_restore without kv_save")
    }
    /// Speculative decoding (MTP): up to `k` greedy draft tokens to follow `tok` (sampled, not
    /// yet forwarded) in the selected sequence. Empty: no drafts.
    fn draft(&mut self, _tok: u32, _k: usize) -> Vec<u32> {
        vec![]
    }
    /// Whether `verify` / `accept` work for drafts from elsewhere (prompt lookup), not only `draft`'s.
    fn verifies(&self) -> bool {
        false
    }
    /// Forward `toks` (a sampled token, then its drafts) for verification: every row's logits.
    /// Commit with `accept` before anything else runs on the engine.
    fn verify(&mut self, _toks: &[u32]) -> Vec<f32> {
        unimplemented!("verify without draft")
    }
    /// Keep the first `n` (>= 1) rows of the last `verify`, drop the rest.
    fn accept(&mut self, _n: usize) {
        unimplemented!("accept without draft")
    }
    fn forward(&mut self, tokens: &[u32]) -> Vec<f32>;
    /// Logits of the last token only: prefill without T x n_vocab logits.
    fn forward_last(&mut self, tokens: &[u32]) -> Vec<f32> {
        let (l, nv) = (self.forward(tokens), self.n_vocab());
        l[l.len() - nv..].to_vec()
    }
}

pub struct Hparams {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub eps: f32,
    pub rope_base: f32,
    pub n_vocab: usize,
    /// gpt-oss: top-k by router logit then softmax over the k, clamped SwiGLU, biases, sinks.
    pub oai: bool,
    /// Sliding window of the even layers (0: none).
    pub swa: usize,
    /// YaRN per-pair rope frequencies and cos/sin scale (None: base^(-2i/hd), scale 1).
    pub rope_yarn: Option<(Vec<f32>, f32)>,
    /// GLM-4.7-Flash (deepseek2). head_dim is then the absorbed MLA cache row (lat + rope) and
    /// n_head_kv 1: every head attends over one shared latent row per position.
    pub glm: Option<Glm>,
    /// Qwen3.6 (qwen35moe): Gated DeltaNet layers, gated attention (attn_q gives [q | gate] per
    /// head), roped dims n_rot of head_dim, sigmoid-gated shared expert (src/qwen35.rs).
    pub qwen35: Option<Qwen35>,
    /// Dims of each head that RoPE rotates (head_dim but for qwen35).
    pub n_rot: usize,
    /// gemma4: per-layer attention shapes (head_dim is then the global layers'), rope, softcap.
    pub gemma: Option<Gemma>,
    /// Flint: per layer, sliding window `swa` with RoPE (true) or global attention without (false).
    pub pattern: Option<Vec<bool>>,
    /// Flint: sigmoid routing with no selection bias, weights renormalized times this scale.
    pub sigmoid: Option<f32>,
    /// qwen4exp: QSA, the indexer that picks each query's visible KV blocks past the dense limit.
    pub qsa: Option<Qsa>,
    /// Muse Glimmer: [logit_scale, softcap]. Also marks its RMSNorm of the embedding, NORM
    /// (interleaved) rope and 1e-8 post norms (llama.cpp src/models/muse-glimmer.cpp).
    pub glimmer: Option<[f32; 2]>,
}

/// qwen4exp's QSA (docs/research/qwen4-arch.md 1.9): `heads` indexer query heads of `dim`, one
/// pooled key per block of `kpool` positions, each query sees its `top` best blocks plus the
/// incomplete tail (every block while there are at most `top`).
#[derive(Clone, Copy)]
pub struct Qsa {
    pub heads: usize,
    pub dim: usize,
    pub kpool: usize,
    pub top: usize,
}

impl Qsa {
    /// Every attention layer shares one compress ratio (the block size); top_k counts positions.
    pub fn read(g: &Gguf) -> Result<Self, String> {
        let k = |n: &str| format!("qwen4exp.{n}");
        let u = |n: &str| g.u64(&k(n)).map(|v| v as usize).ok_or(format!("missing {}", k(n)));
        let ratios = g.arr(&k("attention.compress_ratios")).ok_or(format!("missing {}", k("attention.compress_ratios")))?;
        let kpool = ratios.iter().filter_map(|v| match v { crate::gguf::Value::U64(x) => Some(*x as usize), crate::gguf::Value::I64(x) => Some(*x as usize), _ => None }).max().unwrap_or(0);
        if kpool < 2 {
            return Err(format!("qwen4exp: compress ratio {kpool}"));
        }
        let top_k = u("attention.indexer.top_k")?;
        if top_k < kpool || top_k % kpool != 0 {
            return Err(format!("qwen4exp: indexer top_k {top_k} not a multiple of the compress ratio {kpool}"));
        }
        Ok(Self { heads: u("attention.indexer.head_count")?, dim: u("attention.indexer.key_length")?, kpool, top: top_k / kpool })
    }
}

/// gemma-4 (llama.cpp src/models/gemma4.cpp): sliding-window layers with their own head width,
/// KV heads and rope base; global layers with proportional rope (rope_freqs) and V = K's
/// projection; GELU FFNs; final logit softcap.
pub struct Gemma {
    /// Per layer: sliding-window attention (else global).
    pub swa: Vec<bool>,
    /// head_dim of the SWA layers (global layers: Hparams::head_dim).
    pub hd_swa: usize,
    /// Per layer KV heads.
    pub n_kv: Vec<usize>,
    /// Rope base of the SWA layers.
    pub base_swa: f32,
    /// The global layers' rope frequencies: base^(-2i/head_dim) / rope_freqs[i].
    pub freq_global: Vec<f32>,
    /// Sliding window (positions).
    pub window: usize,
    /// Final logits: softcap * tanh(l / softcap).
    pub softcap: f32,
}

/// The FFN activation of [gate | up]: SiLU, gpt-oss's clamped SwiGLU, or GELU (tanh form, ggml_gelu).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Glu {
    Silu,
    Oai,
    Gelu,
    /// bailingmoe3's late layers: min(silu(g), l) * clamp(u, -l, l).
    Clamp(f32),
}

impl Hparams {
    /// Layer li's attention (head_dim, n_head_kv).
    pub fn attn_shape(&self, li: usize) -> (usize, usize) {
        match &self.gemma {
            Some(g) if g.swa[li] => (g.hd_swa, g.n_kv[li]),
            Some(g) => (self.head_dim, g.n_kv[li]),
            None => (self.head_dim, self.n_head_kv),
        }
    }
    /// Widest K (or V) row of any layer.
    pub fn kvd_max(&self) -> usize {
        (0..self.n_layer).map(|i| self.attn_shape(i).0 * self.attn_shape(i).1).max().unwrap_or(0)
    }
    /// Sliding window of layer li (0: none).
    pub fn window(&self, li: usize) -> usize {
        match &self.gemma {
            Some(g) => if g.swa[li] { g.window } else { 0 },
            None => match &self.pattern {
                Some(p) => if p[li] { self.swa } else { 0 },
                None => if li.is_multiple_of(2) { self.swa } else { 0 },
            },
        }
    }
    /// Layer li's rope: (base, roped dims, per-pair frequency table or None for base^(-2i/n_rot)).
    pub fn rope(&self, li: usize) -> (f32, usize, Option<&[f32]>) {
        match &self.gemma {
            Some(g) if g.swa[li] => (g.base_swa, g.hd_swa, None),
            Some(g) => (self.rope_base, self.head_dim, Some(&g.freq_global)),
            None => {
                let n_rot = if self.pattern.as_ref().is_some_and(|p| !p[li]) { 0 } else { self.n_rot };
                (self.rope_base, n_rot, self.rope_yarn.as_ref().map(|y| &y.0[..]))
            }
        }
    }
    /// This model's FFN activation.
    pub fn glu(&self) -> Glu {
        if self.oai { Glu::Oai } else if self.gemma.is_some() { Glu::Gelu } else { Glu::Silu }
    }
}

/// DeltaNet widths of Qwen3.6: k heads (group_count), v heads (time_step_rank), head width
/// (state_size), conv kernel.
pub struct Qwen35 {
    pub nk: usize,
    pub nv: usize,
    pub dk: usize,
    pub d_conv: usize,
    /// qwen3next (Qwen3-Coder-Next): v head h reads k head h / (nv / nk); qwen35moe: h % nk.
    pub grouped: bool,
    /// qwen4exp: the output gate is sigmoid(z) (qwen35: silu(z)).
    pub sigmoid_gate: bool,
    /// bailingmoe3 KDA: the gate's lower bound (0: qwen35's per-head decay). The decay is then
    /// per channel, exp(kda * sigmoid((alpha + dt) * a[head])), alpha nv * dk wide.
    pub kda: f32,
}

/// MLA widths and the routed experts' weight scale of GLM-4.7-Flash.
pub struct Glm {
    /// kv_lora_rank (the latent, also V), qk_nope and qk_rope head dims, v head dim.
    pub lat: usize,
    pub nope: usize,
    pub rope: usize,
    pub vd: usize,
    pub w_scale: f32,
    /// Expert groups, groups kept (bailingmoe3: 8, 4; GLM: 1, 1).
    pub groups: (usize, usize),
}

/// Grouped-query attention (qwen3moe, gpt-oss, qwen35 full-attention layers), absorbed MLA (GLM,
/// src/glm.rs) or a Gated DeltaNet mixer (qwen35; its ssm_out is the layer's `wo`).
#[allow(clippy::large_enum_variant)] // one per layer
pub enum Attn {
    Gqa { wq: TensorInfo, wk: TensorInfo, wv: TensorInfo },
    /// q_a: the q LoRA and its norm (None: q_b reads h, bailingmoe3); gate: bailingmoe3's per-head
    /// output gate (sigmoid).
    Mla { q_a: Option<(TensorInfo, TensorInfo)>, q_b: TensorInfo, kv_a: TensorInfo, kv_a_norm: TensorInfo, k_b: TensorInfo, v_b: TensorInfo, gate: Option<TensorInfo> },
    /// proj: row pieces of the projection [qkv | z | beta | alpha] (one tensor each in qwen35moe);
    /// conv: its conv weights, one tensor or (bailingmoe3) q, k, v's.
    Delta { proj: Vec<TensorInfo>, dt_bias: TensorInfo, a: TensorInfo, conv: Vec<TensorInfo>, norm: TensorInfo },
}

/// A layer's routed experts (3-D gate/up/down tensors).
pub struct Moe {
    pub router: TensorInfo,
    pub gate: TensorInfo,
    pub up: TensorInfo,
    pub down: TensorInfo,
    /// GLM: selection bias (exp_probs_b). GLM, qwen35: the shared expert's gate, up, down;
    /// qwen35: its sigmoid gate (ffn_gate_inp_shexp).
    pub sel_bias: Option<TensorInfo>,
    pub shared: Option<[TensorInfo; 3]>,
    pub shared_gate: Option<TensorInfo>,
}

pub struct Layer {
    /// qwen4exp: the attention hyper-connection mix's per-stream gamma {e, 4} (see `hc`).
    pub attn_norm: TensorInfo,
    pub attn: Attn,
    pub wo: TensorInfo,
    /// qwen3moe only.
    pub q_norm: Option<TensorInfo>,
    pub k_norm: Option<TensorInfo>,
    /// The MoE input norm (gpt-oss: post_attention_norm; qwen4exp: the FFN mix's gamma).
    pub ffn_norm: TensorInfo,
    /// qwen4exp: the hyper-connection mixes' [down | inject] and up, attention's then the FFN's.
    pub hc: Option<[TensorInfo; 4]>,
    /// Split builds (Flash-Next): hc[0] / hc[2] are the down rows alone and these the inject rows
    /// (attention's, the FFN's), as their own tensors (Q8_0 + BF16 do not concatenate).
    pub hc_inject: Option<[TensorInfo; 2]>,
    /// qwen4exp attention layers: the QSA indexer's q_proj, k_proj, q_norm, k_norm.
    pub idx: Option<[TensorInfo; 4]>,
    /// gpt-oss only: biases of q, k, v, o, router, gate/up/down experts; attention sinks.
    pub bias: Option<[TensorInfo; 8]>,
    pub sinks: Option<TensorInfo>,
    /// None: a dense SwiGLU layer (GLM's first), `dense` holds its gate, up, down.
    pub moe: Option<Moe>,
    pub dense: Option<[TensorInfo; 3]>,
    pub gemma: Option<GemmaLayer>,
    /// bailingmoe3: SwiGLU clamp of the routed experts, of the shared expert / dense FFN (0: none).
    pub clamp: [f32; 2],
    /// Muse Glimmer: attention output gate, sigmoid(attn_gate @ attn_norm(x)) per element.
    pub attn_gate: Option<TensorInfo>,
}

/// gemma4's extra per-layer tensors. Dense gemma4 (31B): the GELU MLP is a one-expert MoE on
/// `Layer::ffn_norm`, and the layer ends x = (x + post_ffw(mlp)) * out_scale.
pub struct GemmaLayer {
    pub post_attn: TensorInfo,
    pub post_ffw: TensorInfo,
    /// None (Muse Glimmer): 1.
    pub out_scale: Option<TensorInfo>,
    pub moe: Option<GemmaMoe>,
}

/// gemma4 26B-A4B: the MoE runs beside a dense GELU MLP (`Moe::shared`, input `mlp_norm`); the
/// experts read `Layer::ffn_norm` (pre_ffw_norm_2); the router reads
/// rms_norm(x) / sqrt(n_embd) * router_scale; down_scale multiplies each expert's output.
pub struct GemmaMoe {
    pub mlp_norm: TensorInfo,
    pub post_mlp: TensorInfo,
    pub post_moe: TensorInfo,
    pub router_scale: TensorInfo,
    pub down_scale: TensorInfo,
}

pub struct Weights {
    pub g: Gguf,
    pub hp: Hparams,
    pub layers: Vec<Layer>,
    pub tok_embd: TensorInfo,
    /// qwen4exp: the head mix's gamma {e, 4}, its down and up in `out_hc`.
    pub out_norm: TensorInfo,
    pub out_hc: Option<[TensorInfo; 2]>,
    pub output: TensorInfo,
    /// qwen4exp: the n-gram engram, before layer `Ple::layer`'s attention mix.
    pub ple: Option<Ple>,
    /// Bonsai 2.5 (prism.hadamard): Hadamard-folded weights, their activation transforms.
    pub had: Option<crate::hadamard::Hadamard>,
    /// qwen35's MTP (nextn) block, a draft head for speculative decoding.
    pub mtp: Option<Mtp>,
}

/// qwen4exp's engram (src/qwen35.rs `CpuModel::ple`): key {e, 4e}, value {e, e} and the per-stream
/// norms over 16 gathered IQ4_NL table rows per token, a dilated depthwise conv (taps dequantized).
pub struct Ple {
    pub layer: usize,
    pub key: TensorInfo,
    pub value: TensorInfo,
    pub norm_key: TensorInfo,
    pub norm_query: TensorInfo,
    pub norm_conv: TensorInfo,
    pub conv: Vec<f32>,
    pub table: TensorInfo,
    pub hash: crate::qwen35::PleHash,
}

/// The MTP block: x = eh_proj([rms(emb(tok)) enorm | rms(h) hnorm]) through `layer` (full
/// attention, dense FFN), then rms(.) head_norm into the main `output`. h is the main model's
/// final-normed hidden state of the previous position, or the MTP's own for a chained draft.
pub struct Mtp {
    pub layer: Layer,
    pub eh_proj: TensorInfo,
    pub enorm: TensorInfo,
    pub hnorm: TensorInfo,
    pub head_norm: TensorInfo,
}

impl Weights {
    pub fn load(g: Gguf) -> Result<Self, String> {
        let arch = g.str("general.architecture").unwrap_or("").to_string();
        if !["qwen3moe", "gpt-oss", "deepseek2", "qwen35moe", "qwen3next", "qwen35", "qwen4exp", "gemma4", "flint", "bailingmoe3", "muse-glimmer", "qwen3"].contains(&arch.as_str()) {
            return Err(format!("unsupported architecture {arch:?}"));
        }
        let oai = arch == "gpt-oss";
        let flint = arch == "flint";
        let glim = arch == "muse-glimmer";
        let ling = arch == "bailingmoe3";
        if ling && (g.u64("bailingmoe3.expert_gating_func").is_some_and(|v| v != 2) || g.arr("bailingmoe3.rope.dimension_sections").is_some()) {
            return Err("bailingmoe3: only sigmoid gating, text-only (no mrope) files are supported".into());
        }
        let u = |k: &str| g.u64(&format!("{arch}.{k}")).map(|v| v as usize).ok_or(format!("missing {arch}.{k}"));
        let glm = if arch == "deepseek2" {
            // ponytail: GLM-4.7-Flash only (sigmoid gating, the llama.cpp default for this shape
            // when the GGUF has no expert_gating_func; one expert group; no YaRN).
            if g.u64("deepseek2.expert_gating_func").is_some_and(|v| v != 2) || u("expert_group_count").unwrap_or(1) != 1 || g.f64("deepseek2.rope.scaling.factor").is_some() {
                return Err("deepseek2: only the GLM-4.7-Flash variant is supported".into());
            }
            let rope = u("rope.dimension_count")?;
            Some(Glm {
                lat: u("attention.kv_lora_rank")?,
                nope: u("attention.key_length_mla")? - rope,
                rope,
                vd: u("attention.value_length_mla")?,
                w_scale: g.f64("deepseek2.expert_weights_scale").unwrap_or(1.0) as f32,
                groups: (1, 1),
            })
        } else if ling {
            let rope = u("rope.dimension_count")?;
            Some(Glm {
                lat: u("attention.kv_lora_rank")?,
                nope: u("attention.key_length_mla")? - rope,
                rope,
                vd: u("attention.value_length_mla")?,
                w_scale: g.f64("bailingmoe3.expert_weights_scale").unwrap_or(1.0) as f32,
                groups: (u("expert_group_count").unwrap_or(1), u("expert_group_used_count").unwrap_or(1)),
            })
        } else {
            None
        };
        let qwen4 = arch == "qwen4exp";
        let qwen35 = if arch.starts_with("qwen35") || arch == "qwen3next" || qwen4 {
            Some(Qwen35 { nk: u("ssm.group_count")?, nv: u("ssm.time_step_rank")?, dk: u("ssm.state_size")?, d_conv: u("ssm.conv_kernel")?, grouped: arch == "qwen3next", sigmoid_gate: qwen4, kda: 0.0 })
        } else if ling {
            let (nh, kda) = (u("attention.head_count")?, g.f64("bailingmoe3.kda.gate_lower_bound").ok_or("missing bailingmoe3.kda.gate_lower_bound")? as f32);
            // kda != 0 is the KDA flag, and the GPU delta kernels assume 128-wide heads.
            if kda >= 0.0 || u("kda.head_dim")? != 128 {
                return Err(format!("bailingmoe3: unsupported KDA (gate_lower_bound {kda}, head_dim {})", u("kda.head_dim")?));
            }
            Some(Qwen35 { nk: nh, nv: nh, dk: u("kda.head_dim")?, d_conv: u("ssm.conv_kernel")?, grouped: false, sigmoid_gate: true, kda })
        } else {
            None
        };
        // Dense qwen35 (Qwen3.8-27B): each FFN is a one-expert MoE, so the expert cache and the
        // CPU hybrid path carry the FFNs that do not fit in VRAM.
        // Dense gemma4 (31B) and qwen3 (Qwen3-14B / 32B) likewise.
        let is_gemma = arch == "gemma4";
        let dense = arch == "qwen35" || arch == "qwen3" || glim || (is_gemma && g.u64("gemma4.expert_count").is_none());
        // The trailing MTP (nextn) blocks are not part of the forward pass.
        let n_layer = u("block_count")? - u("nextn_predict_layers").unwrap_or(0);
        let recurrent: Vec<bool> = match g.arr(&format!("{arch}.attention.recurrent_layers")) {
            // bailingmoe3: KDA layers have no KV heads.
            _ if ling => g.arr("bailingmoe3.attention.head_count_kv").ok_or("missing bailingmoe3.attention.head_count_kv")?.iter().map(|v| matches!(v, crate::gguf::Value::U64(0) | crate::gguf::Value::I64(0))).collect(),
            Some(a) => a.iter().map(|v| matches!(v, crate::gguf::Value::Bool(true))).collect(),
            None => (0..n_layer).map(|i| qwen35.is_some() && (i + 1) % u("full_attention_interval").unwrap_or(4) != 0).collect(),
        };
        let n_dense = if glm.is_some() || flint { u("leading_dense_block_count").unwrap_or(0) } else { 0 };
        let n_embd = u("embedding_length")?;
        let n_head = u("attention.head_count")?;
        let t = |n: String| g.tensor(&n).cloned().ok_or(format!("missing tensor {n}"));
        let output = t("output.weight".into()).or_else(|_| t("token_embd.weight".into()))?;
        let gemma = if is_gemma {
            let n_kv: Vec<usize> = match g.arr("gemma4.attention.head_count_kv") {
                Some(a) => a.iter().map(|v| match v { crate::gguf::Value::U64(n) => usize::try_from(*n).ok(), crate::gguf::Value::I64(n) => usize::try_from(*n).ok(), _ => None }).collect::<Option<_>>().ok_or("gemma4: bad head_count_kv")?,
                None => vec![u("attention.head_count_kv")?; n_layer],
            };
            let swa: Vec<bool> = g.arr("gemma4.attention.sliding_window_pattern").ok_or("gemma4: missing sliding_window_pattern")?.iter().map(|v| matches!(v, crate::gguf::Value::Bool(true))).collect();
            let hd = u("attention.key_length")?;
            let base = g.f64("gemma4.rope.freq_base").unwrap_or(1e6) as f32;
            let ff = g.f32s(&t("rope_freqs.weight".into())?).to_vec();
            if u("embedding_length_per_layer_input").unwrap_or(0) != 0 || u("attention.shared_kv_layers").unwrap_or(0) != 0 || swa.len() != n_layer || n_kv.len() != n_layer {
                return Err("gemma4: only the 26B-A4B layout (no per-layer embeddings or shared KV) is supported".into());
            }
            Some(Gemma {
                hd_swa: u("attention.key_length_swa")?,
                base_swa: g.f64("gemma4.rope.freq_base_swa").unwrap_or(1e4) as f32,
                freq_global: ff.iter().enumerate().map(|(i, f)| base.powf(-2.0 * i as f32 / hd as f32) / f).collect(),
                window: u("attention.sliding_window")?,
                softcap: g.f64("gemma4.final_logit_softcapping").unwrap_or(0.0) as f32,
                swa,
                n_kv,
            })
        } else {
            None
        };
        let (pattern, sigmoid) = if flint {
            // llama.cpp: SWA layers rope, the global ones don't; here both patterns coincide.
            let bools = |k: &str| g.arr(&format!("flint.attention.{k}")).map(|a| a.iter().map(|v| matches!(v, crate::gguf::Value::Bool(true) | crate::gguf::Value::U64(1..) | crate::gguf::Value::I64(1..))).collect::<Vec<_>>());
            let (swa, rope) = (bools("sliding_window_pattern"), bools("rope_pattern"));
            if swa.is_none() || swa != rope || swa.as_ref().is_some_and(|p| p.len() < n_layer) {
                return Err("flint: sliding_window_pattern and rope_pattern must match, one per layer".into());
            }
            if u("expert_gating_func").ok() != Some(2) || g.bool("flint.expert_weights_norm") != Some(true) || g.tensor("blk.2.exp_probs_b.bias").is_some() {
                return Err("flint: only sigmoid gating with normalised weights and no selection bias is supported".into());
            }
            (swa, Some(g.f64("flint.expert_weights_scale").unwrap_or(1.0) as f32))
        } else if glim {
            // Every 4th layer global (NoPE), the rest sliding with rope (llama.cpp load_swa_pattern(4)).
            let p = g.arr("muse-glimmer.attention.sliding_window_pattern")
                .map(|a| a.iter().map(|v| matches!(v, crate::gguf::Value::Bool(true))).collect::<Vec<_>>())
                .unwrap_or_else(|| (0..n_layer).map(|i| (i + 1) % 4 != 0).collect());
            if p.len() < n_layer {
                return Err("muse-glimmer: sliding_window_pattern shorter than block_count".into());
            }
            (Some(p), None)
        } else {
            (None, None)
        };
        let head_dim = glm.as_ref().map_or_else(|| u("attention.key_length").unwrap_or(n_embd / n_head), |m| m.lat + m.rope);
        let hp = Hparams {
            n_layer,
            n_embd,
            n_head,
            n_head_kv: if glm.is_some() { 1 } else if let Some(gm) = &gemma { gm.n_kv.iter().copied().max().unwrap_or(1) } else { u("attention.head_count_kv")? },
            head_dim,
            n_rot: if qwen35.is_some() { u("rope.dimension_count")? } else { head_dim },
            n_expert: if dense { 1 } else { u("expert_count")? },
            n_expert_used: if dense { 1 } else { u("expert_used_count")? },
            n_ff_exp: u(if dense { "feed_forward_length" } else { "expert_feed_forward_length" })?,
            eps: g.f64(&format!("{arch}.attention.layer_norm_rms_epsilon")).ok_or("missing rms eps")? as f32,
            // Muse Glimmer ropes only its sliding layers, at their base.
            rope_base: g.f64(&format!("{arch}.rope.freq_base_swa")).filter(|_| glim).or_else(|| g.f64(&format!("{arch}.rope.freq_base"))).unwrap_or(10000.0) as f32,
            n_vocab: output.dims[1] as usize,
            oai,
            swa: if oai || flint || glim { u("attention.sliding_window")? } else { 0 },
            rope_yarn: if oai { Some(crate::gptoss::yarn(&g)?) } else { None },
            glm,
            qwen35,
            gemma,
            pattern,
            sigmoid,
            qsa: if qwen4 { Some(Qsa::read(&g)?) } else { None },
            glimmer: if glim {
                Some([g.f64("muse-glimmer.logit_scale").ok_or("missing muse-glimmer.logit_scale")? as f32, g.f64("muse-glimmer.final_logit_softcapping").unwrap_or(0.0) as f32])
            } else {
                None
            },
        };
        // Layer i; i = n_layer is qwen35's MTP block: full attention and a dense FFN.
        let layer = |i: usize| -> Result<Layer, String> {
                let b = |s: &str| t(format!("blk.{i}.{s}.weight"));
                let bias = |s: &str| t(format!("blk.{i}.{s}.bias"));
                let mtp = i >= hp.n_layer;
                let (is_glm, is_q35, delta) = (hp.glm.is_some(), hp.qwen35.is_some(), recurrent.get(i).copied().unwrap_or(false));
                let qwen = |s: &str| if oai || is_glm || delta { Ok(None) } else { b(s).map(Some) };
                let clamp = |k: &str| g.arr(&format!("bailingmoe3.{k}")).and_then(|a| match a.get(i) { Some(crate::gguf::Value::F64(v)) => Some(*v as f32), _ => None }).unwrap_or(0.0);
                let ffn_norm = if qwen4 {
                    "hc_ffn_norm"
                } else if (oai || is_q35) && !ling {
                    "post_attention_norm"
                } else if is_gemma && !dense {
                    "pre_ffw_norm_2"
                } else {
                    "ffn_norm"
                };
                Ok(Layer {
                    attn_norm: b(if qwen4 { "hc_attn_norm" } else { "attn_norm" })?,
                    attn: if delta {
                        Attn::Delta {
                            proj: match &hp.qwen35 {
                                Some(q) if q.grouped => unfuse(&b("ssm_in")?, &b("ssm_ba")?, q),
                                // Merged: [qkv | z] and [beta | alpha].
                                _ if qwen4 && b("attn_qkv_gate").is_ok() => vec![b("attn_qkv_gate")?, b("ssm_beta_alpha")?],
                                // KDA: [q | k | v | g_a (z) | beta | f_a (alpha)].
                                _ if ling => ["attn_q", "attn_k", "attn_v", "ssm_g_a", "ssm_beta", "ssm_f_a"].map(b).into_iter().collect::<Result<_, _>>()?,
                                _ => vec![b("attn_qkv")?, b("attn_gate")?, b("ssm_beta")?, b("ssm_alpha")?],
                            },
                            dt_bias: bias("ssm_dt")?,
                            a: t(format!("blk.{i}.ssm_a"))?,
                            conv: if ling { ["ssm_conv1d_q", "ssm_conv1d_k", "ssm_conv1d_v"].map(b).into_iter().collect::<Result<_, _>>()? } else { vec![b("ssm_conv1d")?] },
                            norm: b("ssm_norm")?,
                        }
                    } else if is_glm {
                        let q_a = if ling { None } else { Some((b("attn_q_a")?, b("attn_q_a_norm")?)) };
                        let gate = if ling { Some(b("attn_gate")?) } else { None };
                        Attn::Mla { q_a, q_b: b(if ling { "attn_q" } else { "attn_q_b" })?, kv_a: b("attn_kv_a_mqa")?, kv_a_norm: b("attn_kv_a_norm")?, k_b: b("attn_k_b")?, v_b: b("attn_v_b")?, gate }
                    } else {
                        // gemma4's global layers have no attn_v: V is K's projection (before k_norm).
                        Attn::Gqa { wq: b("attn_q")?, wk: b("attn_k")?, wv: b("attn_v").or_else(|e| if is_gemma { b("attn_k") } else { Err(e) })? }
                    },
                    wo: b(if delta && !ling { "ssm_out" } else { "attn_output" })?,
                    q_norm: qwen("attn_q_norm")?,
                    k_norm: qwen("attn_k_norm")?,
                    ffn_norm: b(ffn_norm)?,
                    hc: match (qwen4, b("hc_attn_down_inject")) {
                        (false, _) => None,
                        (true, Ok(a)) => Some([a, b("hc_attn_up")?, b("hc_ffn_down_inject")?, b("hc_ffn_up")?]),
                        (true, Err(_)) => Some([b("hc_attn_down")?, b("hc_attn_up")?, b("hc_ffn_down")?, b("hc_ffn_up")?]),
                    },
                    hc_inject: if qwen4 && b("hc_attn_down_inject").is_err() { Some([b("hc_attn_inject")?, b("hc_ffn_inject")?]) } else { None },
                    idx: if qwen4 && !delta && !mtp { Some(["indexer.q_proj", "indexer.k_proj", "indexer.q_norm", "indexer.k_norm"].map(b).into_iter().collect::<Result<Vec<_>, _>>()?.try_into().unwrap()) } else { None },
                    bias: if oai {
                        let n = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate_inp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"];
                        Some(n.map(bias).into_iter().collect::<Result<Vec<_>, _>>()?.try_into().unwrap())
                    } else {
                        None
                    },
                    sinks: if oai || flint { Some(b("attn_sinks")?) } else { None },
                    moe: if i < n_dense || mtp {
                        None
                    } else if is_gemma && !dense {
                        // gate | up fused per expert: rows [gate (ff) | up (ff)] of expert ex.
                        let gu = b("ffn_gate_up_exps")?;
                        Some(Moe { router: b("ffn_gate_inp")?, gate: gu.clone(), up: gu, down: b("ffn_down_exps")?, sel_bias: None, shared: Some([b("ffn_gate")?, b("ffn_up")?, b("ffn_down")?]), shared_gate: None })
                    } else {
                        let x = if dense { "" } else { "_exps" };
                        Some(Moe {
                            // ponytail: a dense layer's "router" is any F32 n_embd vector; one
                            // expert softmaxes to weight 1 whatever the logit.
                            router: b(if dense { ffn_norm } else { "ffn_gate_inp" })?,
                            gate: b(&format!("ffn_gate{x}"))?,
                            up: b(&format!("ffn_up{x}"))?,
                            down: b(&format!("ffn_down{x}"))?,
                            sel_bias: if is_glm { Some(bias("exp_probs_b")?) } else { None },
                            shared: if is_glm || flint || (is_q35 && !dense) { Some([b("ffn_gate_shexp")?, b("ffn_up_shexp")?, b("ffn_down_shexp")?]) } else { None },
                            shared_gate: if is_q35 && !dense && !ling { Some(b("ffn_gate_inp_shexp")?) } else { None },
                        })
                    },
                    dense: if i < n_dense || mtp { Some([b("ffn_gate")?, b("ffn_up")?, b("ffn_down")?]) } else { None },
                    gemma: if is_gemma || glim {
                        Some(GemmaLayer {
                            post_attn: b("post_attention_norm")?,
                            post_ffw: b("post_ffw_norm")?,
                            out_scale: if glim { None } else { Some(b("layer_output_scale")?) },
                            moe: if dense {
                                None
                            } else {
                                Some(GemmaMoe {
                                    mlp_norm: b("ffn_norm")?,
                                    post_mlp: b("post_ffw_norm_1")?,
                                    post_moe: b("post_ffw_norm_2")?,
                                    router_scale: t(format!("blk.{i}.ffn_gate_inp.scale"))?,
                                    down_scale: t(format!("blk.{i}.ffn_down_exps.scale"))?,
                                })
                            },
                        })
                    } else {
                        None
                    },
                    clamp: [clamp("swiglu_clamp_exp"), clamp("swiglu_clamp_shexp")],
                    attn_gate: if glim { Some(b("attn_gate")?) } else { None },
                })
        };
        let layers = (0..hp.n_layer).map(layer).collect::<Result<Vec<_>, String>>()?;
        let nb = |s: &str| t(format!("blk.{}.nextn.{s}.weight", hp.n_layer));
        let mtp = if dense && nb("eh_proj").is_ok() {
            Some(Mtp { layer: layer(hp.n_layer)?, eh_proj: nb("eh_proj")?, enorm: nb("enorm")?, hnorm: nb("hnorm")?, head_norm: nb("shared_head_norm")? })
        } else {
            None
        };
        let ple = match g.arr(&format!("{arch}.ple.layers")) {
            Some([v @ (crate::gguf::Value::U64(_) | crate::gguf::Value::I64(_))]) if qwen4 => {
                let l = match v { crate::gguf::Value::U64(l) => *l as usize, crate::gguf::Value::I64(l) => *l as usize, _ => unreachable!() };
                let b = |s: &str| t(format!("blk.{l}.{s}.weight"));
                let conv_t = b("ple_conv1d")?;
                let mut conv = vec![0f32; conv_t.dims.iter().product::<u64>() as usize];
                crate::quant::dequant_row(conv_t.ty, g.data(&conv_t), &mut conv);
                Some(Ple { layer: l, key: b("ple_key")?, value: b("ple_value")?, norm_key: b("ple_norm_key")?, norm_query: b("ple_norm_query")?, norm_conv: b("ple_norm_conv")?, conv, table: t("per_layer_token_embd.weight".into())?, hash: crate::qwen35::PleHash::from_gguf(&g, &arch)? })
            }
            Some(_) if qwen4 => return Err("qwen4exp: exactly one PLE layer is supported".into()),
            _ => None,
        };
        let gdn = hp.qwen35.as_ref().map(|q| (q.nv, q.nk));
        let had = crate::hadamard::Hadamard::load(&g, |n| g.tensor(n).map(|t| t.dims[0] as usize), gdn)?;
        Ok(Self {
            mtp,
            had,
            tok_embd: t("token_embd.weight".into())?,
            out_norm: t(if qwen4 { "output_hc_norm.weight" } else { "output_norm.weight" }.into())?,
            out_hc: if qwen4 { Some([t("output_hc_down.weight".into())?, t("output_hc_up.weight".into())?]) } else { None },
            ple,
            output,
            g,
            hp,
            layers,
        })
    }

    /// Layer li's FFN activation: the routed experts' or (shared) the shared expert's / dense FFN's.
    pub fn glu(&self, li: usize, shared: bool) -> Glu {
        match self.layers.get(li).map_or(0.0, |l| l.clamp[shared as usize]) {
            l if l > 1e-6 => Glu::Clamp(l),
            _ => self.hp.glu(),
        }
    }

    /// Bytes of rows [r0, r1) of a (possibly 3-D, flattened) tensor.
    pub fn rows(&self, t: &TensorInfo, r0: usize, r1: usize) -> &[u8] {
        let rb = t.row_bytes();
        &self.g.data(t)[r0 * rb..r1 * rb]
    }

    /// Raw bytes of expert `ex` in layer `l`: gate, up, down, then (gpt-oss) their f32 biases.
    /// Empty for a dense layer.
    pub fn expert(&self, l: &Layer, ex: usize) -> Vec<&[u8]> {
        let (e, ff) = (self.hp.n_embd, self.hp.n_ff_exp);
        let Some(m) = &l.moe else { return vec![] };
        // gemma4: one [gate | up] tensor, 2 * ff rows per expert.
        let (g0, u0) = if m.gate.offset == m.up.offset { (2 * ex * ff, (2 * ex + 1) * ff) } else { (ex * ff, ex * ff) };
        let mut v = vec![
            self.rows(&m.gate, g0, g0 + ff),
            self.rows(&m.up, u0, u0 + ff),
            self.rows(&m.down, ex * e, (ex + 1) * e),
        ];
        if let Some(b) = &l.bias {
            v.extend(b[5..].iter().map(|t| self.rows(t, ex, ex + 1)));
        }
        v
    }

    /// Layer `li`'s router logits -> per token (expert, weight) pairs, as this architecture routes.
    pub fn route(&self, li: usize, logits: &[f32]) -> Vec<Vec<(usize, f32)>> {
        let (n, k) = (self.hp.n_expert, self.hp.n_expert_used);
        match (&self.hp.glm, self.layers[li].moe.as_ref().and_then(|m| m.sel_bias.as_ref())) {
            (Some(glm), Some(b)) if glm.groups.0 > 1 => crate::ling::route_grouped(logits, self.g.f32s(b), k, glm.groups.0, glm.groups.1, glm.w_scale),
            (Some(glm), Some(b)) => route_sigmoid(logits, self.g.f32s(b), k, glm.w_scale),
            _ if self.hp.sigmoid.is_some() => route_sigmoid(logits, &vec![0.0; n], k, self.hp.sigmoid.unwrap_or(1.0)),
            _ if self.hp.oai => route_oai(logits, n, k),
            _ => {
                let mut r = route(logits, n, k);
                // gemma4: the per-expert output scale folds into the routing weight.
                if let Some(gm) = self.layers[li].gemma.as_ref().and_then(|g| g.moe.as_ref()) {
                    let s = self.g.f32s(&gm.down_scale);
                    r.iter_mut().flatten().for_each(|(ex, w)| *w *= s[*ex]);
                }
                r
            }
        }
    }
}

/// Indices of the k largest `key`s, largest first, ties to the lower index (as a stable sort):
/// a partial select, then a sort of the k.
/// qwen3next fuses the DeltaNet projections per k head: ssm_in rows [q | k | v | z] and ssm_ba
/// rows [beta | alpha], with nv / nk v heads per k head (llama.cpp qwen3next.cpp build_qkvz).
/// Returns them as row pieces in qwen35moe's order [q | k | v | z | beta | alpha].
fn unfuse(qkvz: &TensorInfo, ba: &TensorInfo, q: &Qwen35) -> Vec<TensorInfo> {
    let (dk, r) = (q.dk, q.nv / q.nk);
    let piece = |t: &TensorInfo, stride: usize, (o, n): (usize, usize)| (0..q.nk).map(|h| t.rows(h * stride + o, h * stride + o + n)).collect::<Vec<_>>();
    let g = 2 * dk + 2 * r * dk;
    let mut v: Vec<TensorInfo> = [(0, dk), (dk, dk), (2 * dk, r * dk), (2 * dk + r * dk, r * dk)].into_iter().flat_map(|p| piece(qkvz, g, p)).collect();
    v.extend([(0, r), (r, r)].into_iter().flat_map(|p| piece(ba, 2 * r, p)));
    v
}

pub(crate) fn top_k(n: usize, k: usize, key: impl Fn(usize) -> f32) -> Vec<usize> {
    let cmp = |a: &usize, b: &usize| key(*b).total_cmp(&key(*a)).then(a.cmp(b));
    let mut idx: Vec<usize> = (0..n).collect();
    if (1..n).contains(&k) {
        idx.select_nth_unstable_by(k - 1, cmp);
    }
    idx.truncate(k);
    idx.sort_by(cmp);
    idx
}

type Sel = Vec<(usize, f32)>;

/// `f` over each token's row of router logits; rows split across threads for prefill-sized
/// batches (decode stays on the calling thread: a pool handoff per layer would cost more).
fn per_token(logits: &[f32], n: usize, f: impl Fn(&[f32]) -> Sel + Sync + Send) -> Vec<Sel> {
    use rayon::prelude::*;
    if logits.len() < 64 * n {
        logits.chunks_exact(n).map(f).collect()
    } else {
        logits.par_chunks_exact(n).map(f).collect()
    }
}

/// Router logits (T x n_expert) -> per token, the selected (expert, weight) pairs:
/// softmax, top-k, renormalized over the selected experts (norm_w = true, no scale).
pub fn route(logits: &[f32], n_expert: usize, k: usize) -> Vec<Vec<(usize, f32)>> {
    per_token(logits, n_expert, |lr| {
        let m = lr.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let p: Vec<f32> = lr.iter().map(|v| (v - m).exp()).collect();
        let s: f32 = p.iter().sum();
        let top = top_k(n_expert, k, |i| p[i]);
        let wsum: f32 = top.iter().map(|&i| p[i] / s).sum::<f32>().max(6.103_515_6e-5);
        top.iter().map(|&i| (i, p[i] / s / wsum)).collect()
    })
}

/// GLM routing (llama.cpp build_moe_ffn: SIGMOID, exp_probs_b, norm_w, scale): top-k by
/// sigmoid + selection bias; weights the plain sigmoids, renormalized over the k, times `scale`.
pub fn route_sigmoid(logits: &[f32], bias: &[f32], k: usize, scale: f32) -> Vec<Vec<(usize, f32)>> {
    per_token(logits, bias.len(), |lr| {
        let p: Vec<f32> = lr.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
        let top = top_k(p.len(), k, |i| p[i] + bias[i]);
        let sum = top.iter().map(|&i| p[i]).sum::<f32>().max(6.103_515_6e-5);
        top.iter().map(|&i| (i, p[i] / sum * scale)).collect()
    })
}

/// gpt-oss routing (SOFTMAX_WEIGHT): top-k by router logit, softmax over the chosen k.
pub fn route_oai(logits: &[f32], n_expert: usize, k: usize) -> Vec<Vec<(usize, f32)>> {
    per_token(logits, n_expert, |lr| {
        let top = top_k(n_expert, k, |i| lr[i]);
        let m = lr[top[0]];
        let s: f32 = top.iter().map(|&i| (lr[i] - m).exp()).sum();
        top.iter().map(|&i| (i, (lr[i] - m).exp() / s)).collect()
    })
}

/// gpt-oss clamped SwiGLU (swiglu_oai: alpha 1.702, limit 7, up + 1), `silu(g) * u`, or
/// `gelu(g) * u` (tanh approximation, as ggml_gelu).
pub fn glu(act: Glu, g: f32, u: f32) -> f32 {
    match act {
        Glu::Oai => {
            let (g, u) = (g.min(7.0), u.clamp(-7.0, 7.0));
            g / (1.0 + (-1.702 * g).exp()) * (u + 1.0)
        }
        Glu::Silu => g / (1.0 + (-g).exp()) * u,
        Glu::Gelu => 0.5 * g * (1.0 + (0.797_884_6 * g * (1.0 + 0.044715 * g * g)).tanh()) * u,
        Glu::Clamp(l) => (g / (1.0 + (-g).exp())).min(l) * u.clamp(-l, l),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn top_k_matches_stable_sort() {
        // Coarse values force ties; the old stable descending sort is the reference.
        let v: Vec<f32> = (0..256u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 27) as f32).collect();
        let mut idx: Vec<usize> = (0..v.len()).collect();
        idx.sort_by(|a, b| v[*b].total_cmp(&v[*a]));
        for k in [1, 8, 37, 256] {
            assert_eq!(super::top_k(v.len(), k, |i| v[i]), idx[..k]);
        }
    }

    #[test]
    fn unfuse_reorders_qwen3next_rows() {
        // 2 k heads, 4 v heads, width 1: ssm_in per k head is [q | k | v v | z z], ssm_ba [b b | a a].
        use crate::gguf::{GgmlType, TensorInfo};
        let t = |rows: u64| TensorInfo { name: String::new(), dims: vec![1, rows], ty: GgmlType::F32, offset: 0, file: 0, size: rows as usize * 4 };
        let q = super::Qwen35 { nk: 2, nv: 4, dk: 1, d_conv: 4, grouped: true, sigmoid_gate: false, kda: 0.0 };
        let rows = |v: &[TensorInfo]| v.iter().flat_map(|p| p.offset / 4..(p.offset + p.size) / 4).collect::<Vec<_>>();
        let v = super::unfuse(&t(12), &t(8), &q);
        // 4 pieces per k head from ssm_in, then 2 from ssm_ba.
        assert_eq!(rows(&v[..8]), [0, 6, 1, 7, 2, 3, 8, 9, 4, 5, 10, 11]);
        assert_eq!(rows(&v[8..]), [0, 1, 4, 5, 2, 3, 6, 7]);
    }
}
