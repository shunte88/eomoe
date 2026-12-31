//! Phase 22: Qwen4-35B-A3B (llama.cpp arch `qwen4exp`; the Qwen3.6 DeltaNet/attention hybrid plus
//! hyper-connections, an indexer over compressed KV, an n-gram engram (PLE) and a separate MTP GGUF).
//! (a) Tokenizer: pre `qwen4` = the qwen35 regex with ignore_merges (llama-vocab.cpp), matching HF
//!     `tokenizers` on tokenizer-compat/tokenizer.json (tests/golden/tokenize_qwen4.json,
//!     tools/capture_tokenize_hf.py).
//! (b) Chat template: the GGUF's template renders as jinja2 configured like HF transformers
//!     (tests/golden/template_qwen4.json, tools/capture_template_jinja.py).
//! (c) CPU reference (qwen35::CpuModel with hyper-connections, the engram and the sigmoid DeltaNet
//!     gate) teacher-forced vs llama.cpp's greedy oracle (tests/golden/greedy_qwen4.json: db7654f
//!     llama-server, GPU, experts on the CPU; `tools/capture_greedy_gptoss.py URL qwen4`).
//! (d) GPU engine vs the same oracle; (e) GPU vs the CPU reference on the short cases.
//! `cargo test --release --test phase22_qwen4 -- --include-ignored --test-threads=1`

mod common;
use common::{golden, qwen4_path as path};
use eomoe::{gguf::Gguf, gpu::GpuModel, qwen35, template::ChatTemplate, tokenizer::Tokenizer};

#[test]
#[ignore = "needs the Qwen4-35B-A3B model files"]
fn tokenize_matches_hf() {
    let tok = Tokenizer::from_gguf(&Gguf::open(path()).unwrap()).unwrap();
    let mut bad = vec![];
    for case in golden("tokenize_qwen4.json").as_array().unwrap() {
        let text = case["text"].as_str().unwrap();
        let want: Vec<u32> = serde_json::from_value(case["tokens"].clone()).unwrap();
        let got = tok.encode(text, true);
        if got != want {
            bad.push(format!("{text:?}\n  want {want:?}\n  got  {got:?}"));
        }
        assert_eq!(tok.decode(&want), text, "decode round trip");
    }
    assert!(bad.is_empty(), "{} mismatches:\n{}", bad.len(), bad.join("\n"));
}

#[test]
#[ignore = "needs the Qwen4-35B-A3B model files"]
fn template_matches_jinja() {
    let tpl = ChatTemplate::from_gguf(&Gguf::open(path()).unwrap()).unwrap();
    for case in golden("template_qwen4.json").as_array().unwrap() {
        let got = tpl.render(&case["request"]);
        match case["prompt"].as_str() {
            Some(want) => assert_eq!(got.unwrap(), want, "request: {}", case["request"]),
            None => assert!(got.is_err(), "template error {} expected, got {got:?}", case["error"]),
        }
    }
}

/// (c) gate: teacher-forced vs llama.cpp greedy_qwen4.json. 0/109 flips, mean 0.49: 1.09x the floor,
/// which compares llama.cpp with itself (q8_1 activations both sides) while this is f32, so 1.1x.
/// Without the engram it fails hard (21 flips, mean 2.45).
#[test]
#[ignore = "needs the Qwen4-35B-A3B model files (CPU, minutes)"]
fn cpu_reference_matches_oracle() {
    let mut m = qwen35::CpuModel::new(Gguf::open(path()).unwrap()).unwrap();
    common::greedy_floor_gate(&mut m, "greedy_qwen4.json", common::QWEN4_TIE, common::QWEN4_FLOOR_MEAN * 1.1);
}

/// (c) past the QSA limit: greedy_qwen4_long.json (3258 tokens), where each query sees its top 512
/// indexer-picked blocks of 4 plus the incomplete tail. 1/32 flips (step 1, a flip llama.cpp's
/// floor run makes too), mean 0.2532 under the floor itself (0.2619), so the bound is 1.0x: dense
/// attention here (mutation) scores 0.2788, max 3.02 (QSA 2.15), and must fail.
#[test]
#[ignore = "needs the Qwen4-35B-A3B model files (CPU, ~10 minutes)"]
fn cpu_long_matches_oracle() {
    let mut m = qwen35::CpuModel::new(Gguf::open(path()).unwrap()).unwrap();
    common::greedy_floor_gate(&mut m, "greedy_qwen4_long.json", common::QWEN4_LONG_TIE, common::QWEN4_LONG_FLOOR_MEAN);
}

/// (d) GPU engine (prefill, then token-by-token decode) vs the same oracle: 0/109 flips, mean 0.5682
/// (prefill) / 0.4846 (decode). 1.3x the floor: past ~100 tokens near-tied expert routes flip
/// with summation order (GEMM kernel choice moved prefill between 0.49 and 0.56; splitting only
/// the Q4_K dot sum in two gave 0.5571; the dequantize-once Q4_K kernel gives 0.5682); (e) is the
/// tight check. Under the QSA limit (2051) attention is dense; past it see gpu_long_matches_oracle.
#[test]
#[ignore = "needs the Qwen4-35B-A3B model files and a GPU"]
fn gpu_matches_oracle() {
    let mut m = GpuModel::new(Gguf::open(path()).unwrap(), 4096).unwrap();
    common::greedy_floor_gate(&mut m, "greedy_qwen4.json", common::QWEN4_TIE, common::QWEN4_FLOOR_MEAN * 1.3);
}

#[test]
#[ignore = "needs the Qwen4-35B-A3B model files and a GPU"]
fn gpu_decode_matches_oracle() {
    let m = GpuModel::with_cache(Gguf::open(path()).unwrap(), 4096, 1000).unwrap();
    common::greedy_floor_gate(&mut common::Decode(m), "greedy_qwen4.json", common::QWEN4_TIE, common::QWEN4_FLOOR_MEAN * 1.25);
}

/// (d) past the QSA limit (greedy_qwen4_long.json, 3258 tokens): the indexer cache shares the KV
/// slots, qsa_select masks the attention kernels. Prefill, then token-by-token decode: 0/32 flips,
/// mean 0.2564 / 0.2546 under the floor (0.2619), so 1.0x as the CPU gate; dense attention here
/// (mutation) scores 0.2921 and fails.
#[test]
#[ignore = "needs the Qwen4-35B-A3B model files and a GPU"]
fn gpu_long_matches_oracle() {
    let mut m = GpuModel::new(Gguf::open(path()).unwrap(), 4096).unwrap();
    common::greedy_floor_gate(&mut m, "greedy_qwen4_long.json", common::QWEN4_LONG_TIE, common::QWEN4_LONG_FLOOR_MEAN);
}

/// Opt-in EOMOE_INT8_EXPERTS: Q4_K experts on int8 tensor cores (activations rounded to Q8_1,
/// the llama.cpp mmq rounding). Its own floors: 0/109 and 0/32 flips, mean 0.5176 (short, under
/// the exact path's 0.5682) and 0.2645 (long, 1% over the exact floor), so the long gate gets
/// 1.05x; the dense attention mutation (0.2921) still fails it.
#[test]
#[ignore = "needs the Qwen4-35B-A3B model files and a GPU"]
fn gpu_int8_experts_match_oracle() {
    let mut m = GpuModel::new(Gguf::open(path()).unwrap(), 4096).unwrap();
    m.set_int8_experts(true);
    common::greedy_floor_gate(&mut m, "greedy_qwen4.json", common::QWEN4_TIE, common::QWEN4_FLOOR_MEAN * 1.3);
    common::greedy_floor_gate(&mut m, "greedy_qwen4_long.json", common::QWEN4_LONG_TIE, common::QWEN4_LONG_FLOOR_MEAN * 1.05);
}

#[test]
#[ignore = "needs the Qwen4-35B-A3B model files and a GPU"]
fn gpu_long_decode_matches_oracle() {
    let m = GpuModel::with_cache(Gguf::open(path()).unwrap(), 4096, 1000).unwrap();
    common::greedy_floor_gate(&mut common::Decode(m), "greedy_qwen4_long.json", common::QWEN4_LONG_TIE, common::QWEN4_LONG_FLOOR_MEAN);
}

/// Lookup speculation: verify [a, b, wrong...] then accept 2 must match plain decode, the engram's
/// conv history included (stashed by verify, replayed by accept).
#[test]
#[ignore = "needs the Qwen4-35B-A3B model files and a GPU"]
fn gpu_accept_matches_plain_decode() {
    // No expert slots: every run takes the same CPU expert path.
    let mut m = GpuModel::with_cache(Gguf::open(path()).unwrap(), 4096, 0).unwrap();
    common::accept_matches_plain(&mut m, "greedy_qwen4.json", 6, 0.01);
}

/// (e) GPU vs the f32 CPU reference, prefill and decode, top-20 |dlogprob| per position. Tighter
/// than (d): plain-f16 Q in the prefill attention cost 0.12 here (1e-4 fixed) but moved (d)'s mean
/// only 0.50 -> 0.54. Short cases only: past ~100 tokens a near-tied expert route flips with
/// summation order (an f32 router GEMM vs GEMV moves case 4 by 0.1; case 2, 261 tokens, sits at
/// 0.03 even in decode), so long rows are (d)'s job. Cases 0, 1, 3: <= 7e-4.
#[test]
#[ignore = "needs the Qwen4-35B-A3B model files and a GPU (CPU reference, minutes)"]
fn gpu_matches_cpu_reference() {
    use eomoe::qwen3moe::Engine;
    let cases = golden("greedy_qwen4.json");
    let seqs: Vec<Vec<u32>> = [0, 1, 3]
        .iter()
        .map(|&i| {
            let c = &cases[i];
            let mut s: Vec<u32> = serde_json::from_value(c["prompt_tokens"].clone()).unwrap();
            let g: Vec<u32> = serde_json::from_value(c["tokens"].clone()).unwrap();
            s.extend_from_slice(&g[..g.len() - 1]);
            s
        })
        .collect();
    let mut cpu = qwen35::CpuModel::new(Gguf::open(path()).unwrap()).unwrap();
    let want: Vec<Vec<f32>> = seqs.iter().map(|s| { cpu.reset(); cpu.forward(s) }).collect();
    drop(cpu);
    let mut g = GpuModel::with_cache(Gguf::open(path()).unwrap(), 4096, 1000).unwrap();
    let nv = g.n_vocab();
    let mut worst_mean = 0f64;
    for (i, s) in seqs.iter().enumerate() {
        g.reset();
        let pre = g.forward(s);
        g.reset();
        let dec: Vec<f32> = s.iter().flat_map(|&t| g.forward_last(&[t])).collect();
        for (name, got) in [("prefill", &pre), ("decode", &dec)] {
            let (mut sum, mut n) = (0f64, 0);
            for p in 0..s.len() {
                let a = common::log_softmax(&want[i][p * nv..][..nv]);
                let b = common::log_softmax(&got[p * nv..][..nv]);
                let mut ids: Vec<usize> = (0..nv).collect();
                ids.select_nth_unstable_by(19, |x, y| a[*y].total_cmp(&a[*x]));
                for &id in &ids[..20] {
                    sum += (a[id] - b[id]).abs() as f64;
                    n += 1;
                }
            }
            let mean = sum / n as f64;
            eprintln!("row {i} ({} tokens) {name}: mean top-20 |dlogprob| {mean:.4}", s.len());
            worst_mean = worst_mean.max(mean);
        }
    }
    assert!(worst_mean < 0.01, "GPU drifts from the CPU reference: {worst_mean:.4}");
}
