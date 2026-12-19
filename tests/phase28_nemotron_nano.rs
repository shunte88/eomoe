//! Phase 28: NVIDIA Nemotron 3 Nano 30B-A3B (llama.cpp arch `nemotron_h_moe`, as Bolt, phase 20;
//! 52 layers: 23 Mamba-2, 23 MoE (top-6 of 128 relu² experts at full width, no latent
//! projections, + a shared expert), 6 GQA attention; unsloth Q4_K_M: Q4_K / Q5_0 / Q5_1 / Q8_0).
//! Greedy oracle: tests/golden/greedy_nano.json (llama-server, GPU, `-ot exps=CPU`).
//! `systemd-run --user --scope -p MemoryMax=26G -p MemorySwapMax=0 cargo test --release --test
//! phase28_nemotron_nano -- --include-ignored --nocapture --test-threads=1`

mod common;
use eomoe::gguf::Gguf;

fn path() -> String {
    std::env::var("EOMOE_TEST_NANO").unwrap_or_else(|_| {
        format!("{}/.local/share/eomoe/models/nemotron3-nano/Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf", std::env::var("HOME").unwrap())
    })
}

#[test]
#[ignore = "needs the Nemotron 3 Nano model file"]
fn cpu_matches_oracle() {
    let mut m = eomoe::nemotron::CpuModel::new(Gguf::open(path()).unwrap()).unwrap();
    common::greedy_floor_gate(&mut m, "greedy_nano.json", common::NANO_TIE, common::NANO_FLOOR_MEAN);
}

#[test]
#[ignore = "needs the Nemotron 3 Nano model file and a CUDA GPU"]
fn gpu_matches_oracle() {
    let mut m = eomoe::nemotron_gpu::GpuModel::new(Gguf::open(path()).unwrap(), 4096).unwrap();
    println!("VRAM {} MiB", m.vram_bytes >> 20);
    common::greedy_floor_gate(&mut m, "greedy_nano.json", common::NANO_TIE, common::NANO_FLOOR_MEAN);
}

/// The same gate one token at a time (the decode kernels: int8-x matvecs, CPU experts).
#[test]
#[ignore = "needs the Nemotron 3 Nano model file and a CUDA GPU"]
fn gpu_decode_matches_oracle() {
    let m = eomoe::nemotron_gpu::GpuModel::new(Gguf::open(path()).unwrap(), 4096).unwrap();
    common::greedy_floor_gate(&mut common::Decode(m), "greedy_nano.json", common::NANO_TIE, common::NANO_FLOOR_MEAN);
}
