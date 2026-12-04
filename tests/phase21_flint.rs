//! Phase 21: Recursive Flint 1.1 (llama.cpp arch `flint`; 49 layers: 2 dense + 47 MoE (top-6 of
//! 256 Q4_K experts, sigmoid gating, a shared expert), 35 SWA(513) + 14 NoPE global attention
//! layers with sinks and QK-norm; attention / shared experts Q8_0).
//! (a) Tokenizer: the `flint` pre-tokenizer (three regexes, applied in turn) matches HF `tokenizers`
//!     running the model's tokenizer.json (tests/golden/tokenize_flint.json, tools/capture_tokenize_hf.py).
//! (b) Chat template: the GGUF's template renders as jinja2 configured like HF transformers
//!     (tests/golden/template_flint.json, tools/capture_template_jinja.py).
//! `systemd-run --user --scope -p MemoryMax=26G -p MemorySwapMax=0 cargo test --release --test
//! phase21_flint -- --include-ignored --nocapture --test-threads=1`

mod common;
use common::golden;
use eomoe::{gguf::Gguf, template::ChatTemplate, tokenizer::Tokenizer};

fn path() -> String {
    std::env::var("EOMOE_TEST_FLINT").unwrap_or_else(|_| format!("{}/.local/share/eomoe/models/Flint-v1.1-Q4_K_M.gguf", std::env::var("HOME").unwrap()))
}

#[test]
#[ignore = "needs the Flint 1.1 model file"]
fn tokenize_matches_hf() {
    let tok = Tokenizer::from_gguf(&Gguf::open(path()).unwrap()).unwrap();
    let mut bad = vec![];
    for case in golden("tokenize_flint.json").as_array().unwrap() {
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
#[ignore = "needs the Flint 1.1 model file"]
fn template_matches_jinja() {
    let tpl = ChatTemplate::from_gguf(&Gguf::open(path()).unwrap()).unwrap();
    for case in golden("template_flint.json").as_array().unwrap() {
        let got = tpl.render(&case["request"]);
        match case["prompt"].as_str() {
            Some(want) => assert_eq!(got.unwrap(), want, "request: {}", case["request"]),
            None => assert!(got.is_err(), "template error {} expected, got {got:?}", case["error"]),
        }
    }
}
