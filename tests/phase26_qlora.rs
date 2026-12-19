//! Phase 26: QLoRA adapters. A QLoRA adapter is a plain LoRA (only the base was 4-bit while
//! training), so the gaps were file forms: Q8_0 LoRA GGUFs (Unsloth's default) and Qwen4 adapters
//! for the halves of fused base matrices (llama.cpp's converter writes `attn_qkv` + `attn_gate`,
//! the base has `attn_qkv_gate`).
//! Adapter: dymoo/Qwen4-35B-A3B-Pi-Hermes-Concise-LoRA (QLoRA + DPO, rank 32, alpha 64, attention,
//! DeltaNet and shared expert), its `-f16.gguf` (fused, block-diagonal with B doubled) and
//! `-unmerged-f16.gguf` (split), plus `fused-q8_0.gguf` (the fused file through `tools/lora_q8_0.py`);
//! sha256 fused-f16 7c06997c...9ed8, split-f16 017e35fd...3073, fused-q8_0 99196810...7f19.
//! Oracle: db7654f llama-server, Qwen4-35B-A3B with `--lora-scaled FILE:1`, recipe as
//! greedy_qwen4.json, captured with `tools/capture_greedy_gptoss.py URL qwen4_hermes` (fused F16)
//! and `... qwen4_hermes_q8` (fused Q8_0). llama.cpp cannot load the split file on this base.
//! `cargo test --release --test phase26_qlora -- --include-ignored --test-threads=1`

mod common;
use common::{qwen4_path as path, write_gguf, Kv};
use eomoe::{gguf::Gguf, gpu::GpuModel};

fn adapter(name: &str) -> String {
    let dir = std::env::var("EOMOE_TEST_HERMES").unwrap_or_else(|_| format!("{}/.local/share/eomoe/lora/pi-hermes", std::env::var("HOME").unwrap()));
    format!("{dir}/{name}.gguf")
}

fn attached(name: &str) -> Gguf {
    let mut g = Gguf::open(path()).unwrap();
    g.attach_lora(adapter(name), 1.0).unwrap();
    g
}

/// The split file folds to exactly what the publisher's own fused file gives (no GPU).
#[test]
#[ignore = "needs the Qwen4-35B-A3B model files and the Pi-Hermes adapters"]
fn split_halves_fold_like_the_published_fused_file() {
    let (split, fused) = (attached("split-f16"), attached("fused-f16"));
    assert_eq!(split.lora.len(), 220);
    let mut keys: Vec<_> = split.lora.keys().collect();
    keys.sort();
    let mut fkeys: Vec<_> = fused.lora.keys().collect();
    fkeys.sort();
    assert_eq!(keys, fkeys);
    for k in keys {
        let (s, f) = (&split.lora[k], &fused.lora[k]);
        assert_eq!(s.r, f.r, "{k}");
        // B equals too, except where the publisher doubled B before rounding to f16: the split file
        // lost a bit on f16 subnormals (|b| < 2^-14), one subnormal step 2^-24, times the scale 2.
        let err = s.b.iter().zip(&f.b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        assert!(s.a == f.a && s.b.len() == f.b.len() && err <= 2f32.powi(-23), "{k}: folded adapter differs from the fused file (B off by {err})");
    }
}

/// A Q8_0 adapter loads and lands within Q8_0 rounding of the F16 one (no GPU).
#[test]
#[ignore = "needs the Qwen4-35B-A3B model files and the Pi-Hermes adapters"]
fn q8_0_adapter_loads_within_rounding_of_f16() {
    let (q8, f16) = (attached("fused-q8_0"), attached("fused-f16"));
    assert_eq!(q8.lora.len(), f16.lora.len());
    for (k, f) in &f16.lora {
        let q = &q8.lora[k];
        for (x, y) in [(&q.a, &f.a), (&q.b, &f.b)] {
            let max = y.iter().fold(0f32, |m, v| m.max(v.abs()));
            let err = x.iter().zip(y.iter()).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            // Q8_0 rounds to half a step of amax/127 per block, and the f16 step adds up to 127 * 2^-11
            // of a step: under amax/227, so under 0.5% of the tensor's max.
            assert!(err <= max / 200.0, "{k}: Q8_0 off by {err} (max {max})");
        }
    }
}

/// GPU engine with the adapter merged vs llama.cpp with the same adapter: the split file against
/// the fused oracle (same weights), and the Q8_0 file against its own oracle.
#[test]
#[ignore = "needs the Qwen4-35B-A3B model files, the Pi-Hermes adapters and a GPU"]
fn gpu_qlora_matches_oracle() {
    for (file, golden) in [("split-f16", "greedy_qwen4_hermes.json"), ("fused-q8_0", "greedy_qwen4_hermes_q8.json")] {
        println!("{file} vs {golden}");
        let mut m = GpuModel::new(attached(file), 4096).unwrap();
        common::greedy_floor_gate(&mut m, golden, common::QWEN4_TIE, common::QWEN4_FLOOR_MEAN * 1.3);
    }
}

/// Halves land in their own rows of the fused matrix, block-diagonally, on tiny GGUFs: both
/// halves, only the second, and halves cut at the wrong row (refused, even alone).
#[test]
fn halves_fold_into_rows_of_the_fused_matrix() {
    let dir = std::env::temp_dir().join(format!("eomoe-qlora-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let base = dir.join("base.gguf");
    write_gguf(&base, &[("general.architecture", Kv::Str("qwen4exp"))], &[("blk.0.ssm_beta_alpha.weight", &[32, 4], &[0f32; 128])]);
    let (one, two) = (vec![1f32; 32], vec![2f32; 32]);
    let fold = |name: &str, t: &[(&str, &[u64], &[f32])]| {
        let p = dir.join(name);
        write_gguf(&p, &[("general.architecture", Kv::Str("qwen4exp")), ("general.type", Kv::Str("adapter")), ("adapter.type", Kv::Str("lora"))], t);
        let mut g = Gguf::open(&base).unwrap();
        g.attach_lora(&p, 1.0).map(|()| {
            let l = &g.lora["blk.0.ssm_beta_alpha.weight"];
            (l.r, l.a.clone(), l.b.clone())
        })
    };
    let beta: [(&str, &[u64], &[f32]); 2] = [("blk.0.ssm_beta.weight.lora_a", &[32, 1], &one), ("blk.0.ssm_beta.weight.lora_b", &[1, 2], &[1.0, 2.0])];
    let alpha: [(&str, &[u64], &[f32]); 2] = [("blk.0.ssm_alpha.weight.lora_a", &[32, 1], &two), ("blk.0.ssm_alpha.weight.lora_b", &[1, 2], &[3.0, 4.0])];
    let (r, a, b) = fold("both.gguf", &[beta[0], beta[1], alpha[0], alpha[1]]).unwrap();
    assert_eq!((r, &a[..32], &a[32..]), (2, &one[..], &two[..]));
    assert_eq!(b, [1.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.0, 4.0]);
    assert_eq!(fold("alpha.gguf", &alpha).unwrap(), (1, two.clone(), vec![0.0, 0.0, 3.0, 4.0]));
    let long: (&str, &[u64], &[f32]) = ("blk.0.ssm_beta.weight.lora_b", &[1, 3], &[1.0, 2.0, 3.0]);
    let got = fold("long.gguf", &[beta[0], long, alpha[0], alpha[1]]);
    assert!(got.as_ref().is_err_and(|e| e.contains("do not fit")), "{got:?}");
    let short: (&str, &[u64], &[f32]) = ("blk.0.ssm_alpha.weight.lora_b", &[1, 1], &[3.0]);
    let got = fold("cut.gguf", &[beta[0], long, alpha[0], short]);
    assert!(got.as_ref().is_err_and(|e| e.contains("do not fit")), "wrong cut: {got:?}");
    let alpha3: (&str, &[u64], &[f32]) = ("blk.0.ssm_alpha.weight.lora_b", &[1, 3], &[3.0, 4.0, 5.0]);
    let got = fold("lone.gguf", &[alpha[0], alpha3]);
    assert!(got.as_ref().is_err_and(|e| e.contains("do not fit")), "lone half: {got:?}");
    std::fs::remove_dir_all(&dir).unwrap();
}
