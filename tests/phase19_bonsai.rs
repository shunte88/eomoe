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

/// Speed probe (no gate): a 4096-token prefill, then 32 decode steps.
/// Run under `nsys profile` to see where the time goes.
#[test]
#[ignore = "speed probe; needs the Bonsai 2.5 27B model file and a CUDA GPU"]
fn speed_probe() {
    use eomoe::qwen3moe::Engine;
    let _ = env_logger::builder().filter_level(log::LevelFilter::Info).try_init();
    // As `serve --ctx-size 8192 --parallel 1` (llama-server -np 1): all free VRAM to the cache.
    let mut m = GpuModel::with_seqs(Gguf::open(path()).unwrap(), 8192, usize::MAX >> 20, 1).unwrap();
    // EOMOE_PROBE_PREFILL: prompt length (default 4096; small to profile decode alone).
    let n: u32 = std::env::var("EOMOE_PROBE_PREFILL").ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
    let toks: Vec<u32> = (0..n).map(|i| 1000 + (i * 7919) % 50000).collect();
    m.forward_last(&toks[..64]);
    m.truncate(0);
    let t = std::time::Instant::now();
    let mut l = m.forward_last(&toks);
    let pf = t.elapsed().as_secs_f64();
    let t = std::time::Instant::now();
    for _ in 0..32 {
        let next = l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        l = m.forward_last(&[next]);
    }
    let dc = t.elapsed().as_secs_f64();
    eprintln!("SPEED prefill {:.1} tok/s, decode {:.2} tok/s", n as f64 / pf, 32.0 / dc);
}
