//! Phase 22: Qwen4-35B-A3B (llama.cpp arch `qwen4exp`; the Qwen3.6 DeltaNet/attention hybrid plus
//! hyper-connections, an indexer over compressed KV, an n-gram engram (PLE) and a separate MTP GGUF).
//! (a) Tokenizer: pre `qwen4` = the qwen35 regex with ignore_merges (llama-vocab.cpp), matching HF
//!     `tokenizers` on tokenizer-compat/tokenizer.json (tests/golden/tokenize_qwen4.json,
//!     tools/capture_tokenize_hf.py).
//! (b) Chat template: the GGUF's template renders as jinja2 configured like HF transformers
//!     (tests/golden/template_qwen4.json, tools/capture_template_jinja.py).
//! `cargo test --release --test phase22_qwen4 -- --include-ignored --test-threads=1`

mod common;
use common::golden;
use eomoe::{gguf::Gguf, template::ChatTemplate, tokenizer::Tokenizer};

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
