//! Qwen3-Coder-Next 80B-A3B (llama.cpp arch `qwen3next`, Q4_K_M split in 4 GGUFs) on the CUDA
//! engine vs llama.cpp's greedy oracle (tests/golden/greedy_coder-next.json: llama-server, GPU,
//! `-cmoe -nr`). The qwen35moe graph with two differences: fused ssm_in / ssm_ba projections
//! (`qwen3moe::unfuse`) and v head h reading k head h / 2 (`gated_delta` rep).
//! Needs ~50 GB RAM: `systemd-run --user --scope -p MemoryMax=50G -p MemorySwapMax=0 cargo test
//! --release --test phase15_coder_next -- --include-ignored --nocapture --test-threads=1`

mod common;
use eomoe::{gguf::Gguf, gpu::GpuModel};

fn path() -> String {
    std::env::var("EOMOE_TEST_CODER_NEXT").unwrap_or_else(|_| {
        format!("{}/.local/share/eomoe/models/Qwen3-Coder-Next-Q4_K_M/Qwen3-Coder-Next-Q4_K_M-00001-of-00004.gguf", std::env::var("HOME").unwrap())
    })
}

#[test]
#[ignore = "needs the Qwen3-Coder-Next model files, ~50 GB RAM and a CUDA GPU"]
fn gpu_matches_oracle() {
    let mut m = GpuModel::new(Gguf::open(path()).unwrap(), 4096).unwrap();
    common::greedy_floor_gate(&mut m, "greedy_coder-next.json", common::QWEN36_TIE, common::CODER_NEXT_FLOOR_MEAN);
}

/// Token by token through a small expert cache (recurrent state carried per token).
#[test]
#[ignore = "needs the Qwen3-Coder-Next model files, ~50 GB RAM and a CUDA GPU"]
fn gpu_decode_matches_oracle() {
    let m = GpuModel::with_cache(Gguf::open(path()).unwrap(), 4096, 1000).unwrap();
    common::greedy_floor_gate(&mut common::Decode(m), "greedy_coder-next.json", common::QWEN36_TIE, common::CODER_NEXT_FLOOR_MEAN);
}
