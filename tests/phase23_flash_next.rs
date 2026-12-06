//! Phase 23 gate: Qwen3.8-Flash-Next 125B-A6B (qwen4exp, Unsloth UD-IQ2_XS, 3 shards: core + engram).
//! (a) IQ4_XS (token_embd), IQ2_S (gate/up experts) and Q5_0 (blk.4 down experts) rows dequantize to
//!     gguf-py's values (tests/golden/dequant_qwen4exp.json, tools/capture_dequant.py ... qwen4exp).
//! (b) Tokenizer and chat template vs the db7654f oracle (tokenize_flash_next.json, template_flash_next.json;
//!     the template defaults to reasoning effort xhigh and opens `<think>\n`, unlike Qwen4's).
//! (c) CPU reference vs llama.cpp greedy goldens (GPU llama-server, `-ot exps=CPU,per_layer_token_embd=CPU`):
//!     greedy_flash_next.json and greedy_flash_next_long.json (3258 tokens, past the QSA dense limit).
//! (d) GPU engine (split hc inject matmuls, mm8_{iq2_xxs,iq2_s,iq4_nl,q5_0}_ids experts) vs the same goldens.
//! `systemd-run --user --scope -p MemoryMax=50G -p MemorySwapMax=0 cargo test --release --test
//! phase23_flash_next -- --include-ignored --nocapture --test-threads=1`

mod common;
use common::golden;
use eomoe::{gguf::Gguf, gpu::GpuModel, qwen35, template::ChatTemplate, tokenizer::Tokenizer};

fn path() -> String {
    std::env::var("EOMOE_TEST_FLASH_NEXT").unwrap_or_else(|_| {
        format!(
            "{}/.local/share/eomoe/models/Qwen3.8-Flash-Next-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf",
            std::env::var("HOME").unwrap()
        )
    })
}

#[test]
#[ignore = "needs the Qwen3.8-Flash-Next model files"]
fn dequant_matches_gguf_py() {
    let g = Gguf::open(path()).unwrap();
    for case in golden("dequant_qwen4exp.json").as_array().unwrap() {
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
#[ignore = "needs the Qwen3.8-Flash-Next model files"]
fn tokenize_matches_oracle() {
    let tok = Tokenizer::from_gguf(&Gguf::open(path()).unwrap()).unwrap();
    let mut bad = vec![];
    for case in golden("tokenize_flash_next.json").as_array().unwrap() {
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
#[ignore = "needs the Qwen3.8-Flash-Next model files"]
fn template_matches_oracle() {
    let tpl = ChatTemplate::from_gguf(&Gguf::open(path()).unwrap()).unwrap();
    for case in golden("template_flash_next.json").as_array().unwrap() {
        let got = tpl.render(&case["request"]);
        match case["prompt"].as_str() {
            Some(want) => assert_eq!(got.unwrap(), want, "request: {}", case["request"]),
            None => assert!(got.is_err(), "template error {} expected, got {got:?}", case["error"]),
        }
    }
}

#[test]
#[ignore = "needs the Qwen3.8-Flash-Next model files (CPU, minutes, fence 50G)"]
fn cpu_reference_matches_oracle() {
    let mut m = qwen35::CpuModel::new(Gguf::open(path()).unwrap()).unwrap();
    common::greedy_floor_gate(&mut m, "greedy_flash_next.json", common::FLASH_NEXT_TIE, common::FLASH_NEXT_FLOOR_MEAN * common::FLASH_NEXT_PRECISION);
}

#[test]
#[ignore = "needs the Qwen3.8-Flash-Next model files (CPU, long, fence 50G)"]
fn cpu_long_matches_oracle() {
    let mut m = qwen35::CpuModel::new(Gguf::open(path()).unwrap()).unwrap();
    common::greedy_floor_gate(&mut m, "greedy_flash_next_long.json", common::FLASH_NEXT_LONG_TIE, common::FLASH_NEXT_LONG_FLOOR_MEAN * common::FLASH_NEXT_LONG_PRECISION);
}

#[test]
#[ignore = "needs the Qwen3.8-Flash-Next model files and a GPU"]
fn gpu_matches_oracle() {
    let mut m = GpuModel::new(Gguf::open(path()).unwrap(), 4096).unwrap();
    common::greedy_floor_gate(&mut m, "greedy_flash_next.json", common::FLASH_NEXT_TIE, common::FLASH_NEXT_FLOOR_MEAN * common::FLASH_NEXT_PRECISION);
}

#[test]
#[ignore = "needs the Qwen3.8-Flash-Next model files and a GPU"]
fn gpu_decode_matches_oracle() {
    let m = GpuModel::with_cache(Gguf::open(path()).unwrap(), 4096, 1000).unwrap();
    common::greedy_floor_gate(&mut common::Decode(m), "greedy_flash_next.json", common::FLASH_NEXT_TIE, common::FLASH_NEXT_FLOOR_MEAN * common::FLASH_NEXT_PRECISION);
}

#[test]
#[ignore = "needs the Qwen3.8-Flash-Next model files and a GPU"]
fn gpu_long_matches_oracle() {
    let mut m = GpuModel::new(Gguf::open(path()).unwrap(), 4096).unwrap();
    common::greedy_floor_gate(&mut m, "greedy_flash_next_long.json", common::FLASH_NEXT_LONG_TIE, common::FLASH_NEXT_LONG_FLOOR_MEAN * common::FLASH_NEXT_LONG_PRECISION);
}
