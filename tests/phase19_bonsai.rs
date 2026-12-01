//! Ternary-Bonsai-2.5-27B (Prism ML; llama.cpp arch `qwen35`, Q2_0 ternary, Hadamard-folded
//! weights) on the CUDA engine vs llama.cpp's greedy oracle (tests/golden/greedy_bonsai.json:
//! llama-server, GPU, FFNs on the CPU). Qwen3.8's dense qwen35 graph; every Q2_0 matrix is folded
//! (W·D·H), so its input gets signs then a blockwise Hadamard transform (src/hadamard.rs).
//! `systemd-run --user --scope -p MemoryMax=26G -p MemorySwapMax=0 cargo test --release --test
//! phase19_bonsai -- --include-ignored --nocapture --test-threads=1`

mod common;
use eomoe::{gguf::Gguf, gpu::GpuModel};

fn path() -> String {
    std::env::var("EOMOE_TEST_BONSAI").unwrap_or_else(|_| format!("{}/.local/share/eomoe/models/Ternary-Bonsai-2.5-27B-Q2_0.gguf", std::env::var("HOME").unwrap()))
}

#[test]
#[ignore = "needs the Bonsai 2.5 27B model file and a CUDA GPU"]
fn gpu_matches_oracle() {
    let _ = env_logger::builder().filter_level(log::LevelFilter::Info).try_init();
    let mut m = GpuModel::new(Gguf::open(path()).unwrap(), 4096).unwrap();
    common::greedy_floor_gate(&mut m, "greedy_bonsai.json", common::BONSAI_TIE, common::BONSAI_FLOOR_MEAN);
}

/// Token by token: the FFNs that miss the VRAM cache run on the CPU.
#[test]
#[ignore = "needs the Bonsai 2.5 27B model file and a CUDA GPU"]
fn gpu_decode_matches_oracle() {
    let m = GpuModel::new(Gguf::open(path()).unwrap(), 4096).unwrap();
    common::greedy_floor_gate(&mut common::Decode(m), "greedy_bonsai.json", common::BONSAI_TIE, common::BONSAI_FLOOR_MEAN);
}
