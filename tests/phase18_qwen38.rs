//! Qwen3.8-27B (llama.cpp arch `qwen35`, dense, Q4_K_M) on the CUDA engine vs llama.cpp's greedy
//! oracle (tests/golden/greedy_qwen38.json: llama-server, GPU, dense FFNs on the CPU). The
//! qwen35moe graph with a dense SwiGLU FFN, run as a one-expert MoE so FFNs that do not fit in
//! VRAM go through the expert cache / CPU hybrid; the MTP block (blk.64) is skipped.
//! `systemd-run --user --scope -p MemoryMax=26G -p MemorySwapMax=0 cargo test --release --test
//! phase18_qwen38 -- --include-ignored --nocapture --test-threads=1`

mod common;
use common::golden;
use eomoe::{gguf::Gguf, gpu::GpuModel, template::ChatTemplate};

fn path() -> String {
    std::env::var("EOMOE_TEST_QWEN38").unwrap_or_else(|_| format!("{}/.local/share/eomoe/models/Qwen3.8-27B-Q4_K_M.gguf", std::env::var("HOME").unwrap()))
}

/// tests/golden/template_qwen35.json from `tools/capture_template_jinja.py` (jinja2 as HF).
#[test]
#[ignore = "needs the Qwen3.8-27B model file"]
fn template_matches_jinja() {
    let tpl = ChatTemplate::from_gguf(&Gguf::open(path()).unwrap()).unwrap();
    for case in golden("template_qwen35.json").as_array().unwrap() {
        let got = tpl.render(&case["request"]);
        match case["prompt"].as_str() {
            Some(want) => assert_eq!(got.unwrap(), want, "request: {}", case["request"]),
            None => assert!(got.is_err(), "template error {} expected, got {got:?}", case["error"]),
        }
    }
}

#[test]
#[ignore = "needs the Qwen3.8-27B model file and a CUDA GPU"]
fn gpu_matches_oracle() {
    let _ = env_logger::builder().filter_level(log::LevelFilter::Info).try_init();
    let mut m = GpuModel::new(Gguf::open(path()).unwrap(), 4096).unwrap();
    log::info!("p18: model built, starting forward");
    common::greedy_floor_gate(&mut m, "greedy_qwen38.json", common::QWEN38_TIE, common::QWEN38_FLOOR_MEAN);
}

/// Token by token: the FFNs that miss the VRAM cache run on the CPU.
#[test]
#[ignore = "needs the Qwen3.8-27B model file and a CUDA GPU"]
fn gpu_decode_matches_oracle() {
    let m = GpuModel::new(Gguf::open(path()).unwrap(), 4096).unwrap();
    common::greedy_floor_gate(&mut common::Decode(m), "greedy_qwen38.json", common::QWEN38_TIE, common::QWEN38_FLOOR_MEAN);
}
