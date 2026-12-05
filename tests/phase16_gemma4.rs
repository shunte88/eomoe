//! gemma-4-26B-A4B-it (llama.cpp arch `gemma4`, Q4_0) gates.
//! - Tokenizer vs HF `tokenizers` with Google's tokenizer.json (tests/golden/tokenize_gemma4.json,
//!   tools/capture_tokenize_hf.py).
//! - CUDA engine vs llama.cpp's greedy oracle (tests/golden/greedy_gemma4.json: llama-server, GPU,
//!   experts on the CPU; `tools/capture_greedy_gptoss.py URL gemma4`), and greedy_gemma4_long.json
//!   (`... gemma4 long`), past the sliding window.
//!
//! `systemd-run --user --scope -p MemoryMax=26G -p MemorySwapMax=0 cargo test --release --test
//! phase16_gemma4 -- --include-ignored --nocapture --test-threads=1`

mod common;
use common::golden;
use eomoe::{gguf::Gguf, gpu::{GpuModel, KvType}, tokenizer::Tokenizer};

fn path() -> String {
    std::env::var("EOMOE_TEST_GEMMA4").unwrap_or_else(|_| format!("{}/.local/share/eomoe/models/gemma-4-26B-A4B-it-Q4_0.gguf", std::env::var("HOME").unwrap()))
}

#[test]
#[ignore = "needs the gemma-4-26B-A4B model file"]
fn tokenize_matches_hf() {
    let tok = Tokenizer::from_gguf(&Gguf::open(path()).unwrap()).unwrap();
    let mut bad = vec![];
    for case in golden("tokenize_gemma4.json").as_array().unwrap() {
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

/// tests/golden/template_gemma4.json from `tools/capture_template_jinja.py` (jinja2 as HF).
#[test]
#[ignore = "needs the gemma-4-26B-A4B model file"]
fn template_matches_jinja() {
    let tpl = eomoe::template::ChatTemplate::from_gguf(&Gguf::open(path()).unwrap()).unwrap();
    for case in golden("template_gemma4.json").as_array().unwrap() {
        let got = tpl.render(&case["request"]);
        match case["prompt"].as_str() {
            Some(want) => assert_eq!(got.unwrap(), want, "request: {}", case["request"]),
            None => assert!(got.is_err(), "template error {} expected, got {got:?}", case["error"]),
        }
    }
}

/// llama.cpp forces BOS for gemma4 (add_bos override): prompts start with <bos> (id 2).
#[test]
#[ignore = "needs the gemma-4-26B-A4B model file"]
fn prompt_starts_with_bos() {
    let tok = Tokenizer::from_gguf(&Gguf::open(path()).unwrap()).unwrap();
    assert_eq!(tok.encode_prompt("<|turn>user\nHi<turn|>\n"), [2, 105, 2364, 107, 10979, 106, 107]);
}

#[test]
#[ignore = "needs the gemma-4-26B-A4B model file and a CUDA GPU"]
fn gpu_matches_oracle() {
    let _ = env_logger::builder().filter_level(log::LevelFilter::Info).try_init();
    let mut m = GpuModel::new(Gguf::open(path()).unwrap(), 4096).unwrap();
    common::greedy_floor_gate(&mut m, "greedy_gemma4.json", common::GEMMA4_TIE, common::GEMMA4_FLOOR_MEAN);
}

/// Token by token: the cached-expert / CPU hybrid path.
#[test]
#[ignore = "needs the gemma-4-26B-A4B model file and a CUDA GPU"]
fn gpu_decode_matches_oracle() {
    let m = GpuModel::new(Gguf::open(path()).unwrap(), 4096).unwrap();
    common::greedy_floor_gate(&mut common::Decode(m), "greedy_gemma4.json", common::GEMMA4_TIE, common::GEMMA4_FLOOR_MEAN);
}

/// 3552 tokens: the sliding-window layers' KV rings wrap (prefill chunks, then decode).
#[test]
#[ignore = "needs the gemma-4-26B-A4B model file and a CUDA GPU"]
fn gpu_long_matches_oracle() {
    let mut m = GpuModel::new(Gguf::open(path()).unwrap(), 4096).unwrap();
    common::greedy_floor_gate(&mut m, "greedy_gemma4_long.json", common::GEMMA4_LONG_TIE, common::GEMMA4_LONG_FLOOR_MEAN);
    // Hybrid decode at 3.5K sits 2-4% over the fa-off floor with or without ring wrap (no-wrap
    // rings: 0.1943, wrapping 0.1974; prefill identical both ways), and varies run to run (cache
    // admission is timing dependent): gated 5% over.
    common::greedy_floor_gate(&mut common::Decode(m), "greedy_gemma4_long.json", common::GEMMA4_LONG_TIE, common::GEMMA4_LONG_FLOOR_MEAN * 1.05);
}

/// Prompt-lookup drafting: verify of 8 rows (a server step) / accept(2) matches plain decode;
/// no expert slots, so every run takes the same CPU expert path.
#[test]
#[ignore = "needs the gemma-4-26B-A4B model file and a CUDA GPU"]
fn gpu_accept_matches_plain_decode() {
    let mut m = GpuModel::with_cache(Gguf::open(path()).unwrap(), 4096, 0).unwrap();
    common::accept_matches_plain(&mut m, "greedy_gemma4.json", 6, 0.01);
}

/// `--kv-type q8_0`: prefill and decode against the oracle, mean within 1.2x of the f16 floor.
#[test]
#[ignore = "needs the gemma-4-26B-A4B model file and a CUDA GPU"]
fn gpu_q8_kv_matches_oracle() {
    let kv = KvType::Q8;
    let m = || GpuModel::with_kv(Gguf::open(path()).unwrap(), 4096, usize::MAX >> 20, 1, kv).unwrap();
    eprintln!("kv {kv:?} prefill");
    common::greedy_floor_gate(&mut m(), "greedy_gemma4_long.json", common::GEMMA4_LONG_TIE, common::GEMMA4_LONG_FLOOR_MEAN * 1.2);
    eprintln!("kv {kv:?} decode");
    common::greedy_floor_gate(&mut common::Decode(m()), "greedy_gemma4_long.json", common::GEMMA4_LONG_TIE, common::GEMMA4_LONG_FLOOR_MEAN * 1.2);
}
