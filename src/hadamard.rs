//! Prism ML's Hadamard-folded weights (Bonsai 2.5, GGUF `prism.hadamard.*`, llama.cpp
//! llama-model.cpp load_hparams_hadamard). A folded weight is W_f = W·D·H, with D the ±1 signs of
//! its input width and H the normalized Sylvester-Walsh-Hadamard matrix in blocks of `bs` along the
//! input. H·H = I and D·D = I, so W·x = W_f·(H·(D·x)): the activation x gets D, then H, before
//! the matmul. `token_embd` stores latent rows z = e·D·H; a lookup restores e = D·(H·z).

use crate::gguf::{Gguf, Value};
use std::collections::{HashMap, HashSet};

/// The transform of one folded weight's input.
#[derive(Clone)]
pub struct Had {
    /// Hadamard block (a power of two dividing the width).
    pub bs: usize,
    /// One sign per input feature (all +1 in identity sign mode).
    pub signs: Vec<f32>,
    /// gated DeltaNet `ssm_out` (gdn_v_grouped): (head dim, k heads, v heads per k head). Its
    /// input arrives in tiled head order [hd, nk, rep]; the fold used grouped order [hd, rep, nk].
    pub perm: Option<(usize, usize, usize)>,
}

/// The model's folded weights by tensor name, and the embedding table's inverse.
pub struct Hadamard {
    pub folded: HashMap<String, Had>,
    pub inv_embd: Option<Had>,
}

impl Hadamard {
    /// `prism.hadamard.*` (None without it). `dims` gives a tensor's input width; `gdn` is the
    /// DeltaNet (v heads, k heads) for `ssm_out`'s permutation.
    pub fn load(g: &Gguf, dims: impl Fn(&str) -> Option<usize>, gdn: Option<(usize, usize)>) -> Result<Option<Self>, String> {
        let Some(ver) = g.u64("prism.hadamard.version") else { return Ok(None) };
        // ponytail: version 1 (separate output head) only; v2's tied output adds one more case.
        if ver != 1 {
            return Err(format!("unsupported prism.hadamard.version {ver}"));
        }
        let bs = g.u64("prism.hadamard.block_size").unwrap_or(0) as usize;
        if !bs.is_power_of_two() || g.str("prism.hadamard.transform") != Some("normalized-sylvester-walsh-hadamard") || g.str("prism.hadamard.axis") != Some("input-last-dimension") {
            return Err("unsupported prism.hadamard transform".into());
        }
        let ints = |k: &str| -> Vec<i64> {
            g.arr(k).unwrap_or(&[]).iter().map(|v| match v {
                Value::I64(i) => *i,
                Value::U64(u) => *u as i64,
                _ => 0,
            }).collect()
        };
        let strs = |k: &str| -> Vec<String> {
            g.arr(k).unwrap_or(&[]).iter().filter_map(|v| if let Value::Str(s) = v { Some(s.clone()) } else { None }).collect()
        };
        let mut signs: HashMap<usize, Vec<f32>> = HashMap::new();
        match g.str("prism.hadamard.sign_mode") {
            Some("identity") => {}
            Some("explicit") => {
                let vals = ints("prism.hadamard.sign_values");
                let mut off = 0;
                for w in ints("prism.hadamard.sign_widths") {
                    let w = w as usize;
                    let v = vals.get(off..off + w).ok_or("prism.hadamard.sign_values too short")?;
                    if v.iter().any(|&s| s != 1 && s != -1) {
                        return Err("prism.hadamard sign values must be ±1".into());
                    }
                    signs.insert(w, v.iter().map(|&s| s as f32).collect());
                    off += w;
                }
            }
            m => return Err(format!("unsupported prism.hadamard.sign_mode {m:?}")),
        }
        let had = |name: &str| -> Result<Had, String> {
            let w = dims(name).ok_or(format!("prism.hadamard weight not found: {name}"))?;
            if !w.is_multiple_of(bs) {
                return Err(format!("prism.hadamard block {bs} does not divide {name}'s width {w}"));
            }
            let s = if signs.is_empty() { vec![1.0; w] } else { signs.get(&w).ok_or(format!("prism.hadamard has no signs for width {w}"))?.clone() };
            Ok(Had { bs, signs: s, perm: None })
        };
        let grouped = g.bool("prism.hadamard.gdn_v_grouped").unwrap_or(false);
        let mut folded = HashMap::new();
        for n in strs("prism.hadamard.weight_names") {
            let mut h = had(&n)?;
            if grouped && n.contains(".ssm_out.") {
                let (nv, nk) = gdn.ok_or("gdn_v_grouped without DeltaNet heads")?;
                h.perm = Some((h.signs.len() / nv, nk, nv / nk));
            }
            folded.insert(n, h);
        }
        let inv: HashSet<String> = strs("prism.hadamard.inverse_weight_names").into_iter().collect();
        if inv.iter().any(|n| n != "token_embd.weight") {
            return Err("prism.hadamard: only token_embd may be an inverse table".into());
        }
        let inv_embd = if inv.is_empty() { None } else { Some(had("token_embd.weight")?) };
        Ok(Some(Self { folded, inv_embd }))
    }
}

/// x ← H·x per block of `bs`, normalized (1/√bs): Sylvester order, H[r][c] = (-1)^popcount(r & c).
pub fn fwht(x: &mut [f32], bs: usize) {
    let s = 1.0 / (bs as f32).sqrt();
    for b in x.chunks_exact_mut(bs) {
        let mut h = 1;
        while h < bs {
            for i in (0..bs).step_by(2 * h) {
                for j in i..i + h {
                    let (a, c) = (b[j], b[j + h]);
                    (b[j], b[j + h]) = (a + c, a - c);
                }
            }
            h *= 2;
        }
        b.iter_mut().for_each(|v| *v *= s);
    }
}

impl Had {
    /// A folded weight's input: D then H (rows of the signs' width). No permutation (ssm_out runs on the GPU only).
    pub fn fwd(&self, x: &mut [f32]) {
        assert!(self.perm.is_none(), "ssm_out's permutation is GPU only");
        for r in x.chunks_exact_mut(self.signs.len()) {
            r.iter_mut().zip(&self.signs).for_each(|(v, s)| *v *= s);
            fwht(r, self.bs);
        }
    }

    /// An embedding row back from its latent basis: H then D.
    pub fn inv(&self, x: &mut [f32]) {
        fwht(x, self.bs);
        x.iter_mut().zip(&self.signs).for_each(|(v, s)| *v *= s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fwht_is_the_normalized_sylvester_matrix_and_inv_undoes_fwd() {
        // H4 / 2 on e1 is its column 1: (+, -, +, -) / 2.
        let mut x = [0.0, 1.0, 0.0, 0.0];
        fwht(&mut x, 4);
        assert_eq!(x, [0.5, -0.5, 0.5, -0.5]);
        let h = Had { bs: 4, signs: vec![1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0], perm: None };
        let orig: Vec<f32> = (0..8).map(|i| i as f32 * 0.5 - 1.0).collect();
        let mut y = orig.clone();
        h.fwd(&mut y);
        assert_ne!(y, orig);
        h.inv(&mut y);
        y.iter().zip(&orig).for_each(|(a, b)| assert!((a - b).abs() < 1e-6, "{a} vs {b}"));
    }
}
