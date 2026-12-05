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
//! `cargo test --release --test phase22_qwen4 -- --include-ignored --test-threads=1`

mod common;
use common::golden;
use eomoe::{gguf::Gguf, qwen35, template::ChatTemplate, tokenizer::Tokenizer};

fn path() -> String {
    std::env::var("EOMOE_TEST_QWEN4").unwrap_or_else(|_| {
        format!("{}/.local/share/eomoe/models/Qwen4-35B-A3B-Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", std::env::var("HOME").unwrap())
    })
}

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
