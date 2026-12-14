//! Phase 24 gate: Ling-3.0-flash 124B-A5.1B (bailingmoe3, bartowski IQ2_M, one file).
//! (a) IQ3_S (token_embd, blk.2 down experts), IQ2_S (experts) and Q5_K (attn_output, output) rows
//!     dequantize to gguf-py's values (tests/golden/dequant_bailingmoe3.json, tools/capture_dequant.py).
//! (b) Tokenizer and chat template vs the e6443bd oracle (tokenize_ling.json, template_ling.json).
//! (c) CPU reference (src/ling.rs: KDA + gated MLA + grouped sigmoid routing) vs llama.cpp greedy
//!     goldens (GPU llama-server, `-ot exps=CPU`): greedy_ling.json, greedy_ling_long.json.
//! (d) GPU engine vs the same goldens.
//! `systemd-run --user --scope -p MemoryMax=50G -p MemorySwapMax=0 cargo test --release --test
//! phase24_ling -- --include-ignored --nocapture --test-threads=1`

mod common;
use common::golden;
use eomoe::{gguf::Gguf, gpu::GpuModel, ling, template::ChatTemplate, tokenizer::Tokenizer};

fn path() -> String {
    std::env::var("EOMOE_TEST_LING")
        .unwrap_or_else(|_| format!("{}/.local/share/eomoe/models/Ling-3.0-flash-IQ2_M.gguf", std::env::var("HOME").unwrap()))
}

#[test]
#[ignore = "needs the Ling-3.0-flash model file"]
fn dequant_matches_gguf_py() {
    let g = Gguf::open(path()).unwrap();
    for case in golden("dequant_bailingmoe3.json").as_array().unwrap() {
        let t = g.tensor(case["tensor"].as_str().unwrap()).unwrap();
        let row = case["row"].as_u64().unwrap() as usize;
        let want: Vec<f32> = serde_json::from_value(case["values"].clone()).unwrap();
        let mut got = vec![0f32; want.len()];
        eomoe::quant::dequant_row(t.ty, g.row(t, row), &mut got);
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!((a - b).abs() <= 1e-6 * b.abs().max(1e-3), "{} {} row {row} [{i}]: {a} vs {b}", t.name, case["type"]);
        }
    }
}

#[test]
#[ignore = "needs the Ling-3.0-flash model file"]
fn tokenize_matches_oracle() {
    let tok = Tokenizer::from_gguf(&Gguf::open(path()).unwrap()).unwrap();
    let mut bad = vec![];
    for case in golden("tokenize_ling.json").as_array().unwrap() {
        let text = case["text"].as_str().unwrap();
        let want: Vec<u32> = serde_json::from_value(case["tokens"].clone()).unwrap();
        let got = tok.encode(text, case["parse_special"].as_bool().unwrap());
        if got != want {
            bad.push(format!("{text:?}\n  want {want:?}\n  got  {got:?}"));
        }
    }
    assert!(bad.is_empty(), "{} mismatches:\n{}", bad.len(), bad.join("\n"));
}

#[test]
#[ignore = "needs the Ling-3.0-flash model file"]
fn template_matches_oracle() {
    let tpl = ChatTemplate::from_gguf(&Gguf::open(path()).unwrap()).unwrap();
    for case in golden("template_ling.json").as_array().unwrap() {
        let got = tpl.render(&case["request"]);
        match case["prompt"].as_str() {
            Some(want) => assert_eq!(got.unwrap(), want, "request: {}", case["request"]),
            None => assert!(got.is_err(), "template error {} expected, got {got:?}", case["error"]),
        }
    }
}

#[test]
#[ignore = "needs the Ling-3.0-flash model file (CPU, minutes, fence 50G)"]
fn cpu_reference_matches_oracle() {
    let mut m = ling::CpuModel::new(Gguf::open(path()).unwrap()).unwrap();
    common::greedy_floor_gate(&mut m, "greedy_ling.json", common::LING_TIE, common::LING_FLOOR_MEAN * common::LING_PRECISION);
}

#[test]
#[ignore = "needs the Ling-3.0-flash model file (CPU, long, fence 50G)"]
fn cpu_long_matches_oracle() {
    let mut m = ling::CpuModel::new(Gguf::open(path()).unwrap()).unwrap();
    common::greedy_floor_gate(&mut m, "greedy_ling_long.json", common::LING_TIE, common::LING_LONG_FLOOR_MEAN * common::LING_LONG_PRECISION);
}

#[test]
#[ignore = "needs the Ling-3.0-flash model file and a GPU"]
fn gpu_matches_oracle() {
    let mut m = GpuModel::new(Gguf::open(path()).unwrap(), 4096).unwrap();
    common::greedy_floor_gate(&mut m, "greedy_ling.json", common::LING_TIE, common::LING_FLOOR_MEAN * common::LING_PRECISION);
}

#[test]
#[ignore = "needs the Ling-3.0-flash model file and a GPU"]
fn gpu_decode_matches_oracle() {
    let m = GpuModel::with_cache(Gguf::open(path()).unwrap(), 4096, 1000).unwrap();
    common::greedy_floor_gate(&mut common::Decode(m), "greedy_ling.json", common::LING_TIE, common::LING_FLOOR_MEAN * common::LING_PRECISION);
}

#[test]
#[ignore = "needs the Ling-3.0-flash model file and a GPU"]
fn gpu_long_matches_oracle() {
    let mut m = GpuModel::new(Gguf::open(path()).unwrap(), 4096).unwrap();
    common::greedy_floor_gate(&mut m, "greedy_ling_long.json", common::LING_TIE, common::LING_LONG_FLOOR_MEAN * common::LING_LONG_PRECISION);
}
