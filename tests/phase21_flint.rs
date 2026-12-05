//! Phase 21: Recursive Flint 1.1 (llama.cpp arch `flint`; 49 layers: 2 dense + 47 MoE (top-6 of
//! 256 Q4_K experts, sigmoid gating, a shared expert), 35 SWA(513) + 14 NoPE global attention
//! layers with sinks and QK-norm; attention / shared experts Q8_0).
//! (a) Tokenizer: the `flint` pre-tokenizer (three regexes, applied in turn) matches HF `tokenizers`
//!     running the model's tokenizer.json (tests/golden/tokenize_flint.json, tools/capture_tokenize_hf.py).
//! (b) Chat template: the GGUF's template renders as jinja2 configured like HF transformers
//!     (tests/golden/template_flint.json, tools/capture_template_jinja.py).
//! (c) CUDA engine vs llama.cpp's greedy oracle (tests/golden/greedy_flint.json: llama-server, GPU,
//!     experts on the CPU; `tools/capture_greedy_gptoss.py URL flint`), and greedy_flint_long.json
//!     (`... flint long`), 2919 tokens: the SWA layers' KV rings wrap.
//! `systemd-run --user --scope -p MemoryMax=26G -p MemorySwapMax=0 cargo test --release --test
//! phase21_flint -- --include-ignored --nocapture --test-threads=1`

mod common;
use common::golden;
use eomoe::{gguf::Gguf, gpu::{GpuModel, KvType}, template::ChatTemplate, tokenizer::Tokenizer};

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

#[test]
#[ignore = "needs the Flint 1.1 model file and a CUDA GPU"]
fn gpu_matches_oracle() {
    let _ = env_logger::builder().filter_level(log::LevelFilter::Info).try_init();
    let mut m = GpuModel::new(Gguf::open(path()).unwrap(), 4096).unwrap();
    common::greedy_floor_gate(&mut m, "greedy_flint.json", common::FLINT_TIE, common::FLINT_FLOOR_MEAN);
}

/// Token by token: the cached-expert / CPU hybrid path, 5% over the floor as gemma4's long decode
/// (0.3138 vs 0.3056; cache admission is timing dependent).
#[test]
#[ignore = "needs the Flint 1.1 model file and a CUDA GPU"]
fn gpu_decode_matches_oracle() {
    let m = GpuModel::new(Gguf::open(path()).unwrap(), 4096).unwrap();
    common::greedy_floor_gate(&mut common::Decode(m), "greedy_flint.json", common::FLINT_TIE, common::FLINT_FLOOR_MEAN * 1.05);
}

/// Past the 513 window (ring KV wraps 5x). Prefill 0.1353 vs the 0.1477 floor; token by token
/// 0.1610 (0/32 flips, max 0.93): the decode matvecs take f32 x where the oracle (and our prefill
/// GEMMs) quantize it, so decode sits further from the oracle here too (short: +5%), 10% allowed.
/// Regression guard: before DOWN_PRESCALE (gpu.rs) any expert pass >= GEMM_MIN tokens late in the
/// stack overflowed f16 to NaN.
#[test]
#[ignore = "needs the Flint 1.1 model file and a CUDA GPU"]
fn gpu_long_matches_oracle() {
    let mut m = GpuModel::new(Gguf::open(path()).unwrap(), 4096).unwrap();
    common::greedy_floor_gate(&mut m, "greedy_flint_long.json", common::FLINT_TIE, common::FLINT_LONG_FLOOR_MEAN);
    common::greedy_floor_gate(&mut common::Decode(m), "greedy_flint_long.json", common::FLINT_TIE, common::FLINT_LONG_FLOOR_MEAN * 1.10);
}

/// Prompt-lookup drafting: verify of 8 rows (a server step) / accept(2) matches plain decode;
/// no expert slots, so every run takes the same CPU expert path.
#[test]
#[ignore = "needs the Flint 1.1 model file and a CUDA GPU"]
fn gpu_accept_matches_plain_decode() {
    let mut m = GpuModel::with_cache(Gguf::open(path()).unwrap(), 4096, 0).unwrap();
    common::accept_matches_plain(&mut m, "greedy_flint.json", 6, 0.01);
}

/// `--kv-type q8_0`: prefill and decode against the oracle, mean within 1.2x of the f16 floor.
#[test]
#[ignore = "needs the Flint 1.1 model file and a CUDA GPU"]
fn gpu_q8_kv_matches_oracle() {
    let kv = KvType::Q8;
    let m = || GpuModel::with_kv(Gguf::open(path()).unwrap(), 4096, usize::MAX >> 20, 1, kv).unwrap();
    eprintln!("kv {kv:?} prefill");
    common::greedy_floor_gate(&mut m(), "greedy_flint_long.json", common::FLINT_TIE, common::FLINT_LONG_FLOOR_MEAN * 1.2);
    eprintln!("kv {kv:?} decode");
    common::greedy_floor_gate(&mut common::Decode(m()), "greedy_flint_long.json", common::FLINT_TIE, common::FLINT_LONG_FLOOR_MEAN * 1.2);
}
