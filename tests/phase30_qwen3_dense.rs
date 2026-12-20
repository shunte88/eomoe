//! Qwen3-14B (llama.cpp arch `qwen3`, dense, the official Q4_K_M) on the CUDA engine vs llama.cpp's
//! greedy oracle (tests/golden/greedy_qwen3_14b.json: llama-server, GPU, dense FFNs on the CPU;
//! `tools/capture_greedy_gptoss.py URL qwen3_14b`, thinking off). Qwen3-MoE's attention with a
//! dense SwiGLU FFN, run as a one-expert MoE so FFNs that do not fit in VRAM go through the expert
//! cache / CPU hybrid.
//! `systemd-run --user --scope -p MemoryMax=26G -p MemorySwapMax=0 cargo test --release --test
//! phase30_qwen3_dense -- --include-ignored --nocapture --test-threads=1`

mod common;
use eomoe::{gguf::Gguf, gpu::{GpuModel, KvType}, qwen3moe::Weights};

fn path() -> String {
    std::env::var("EOMOE_TEST_QWEN3_14B").unwrap_or_else(|_| format!("{}/.local/share/eomoe/models/qwen3-14b/Qwen3-14B-Q4_K_M.gguf", std::env::var("HOME").unwrap()))
}

#[test]
#[ignore = "needs the Qwen3-14B model file"]
fn loads_as_one_expert_moe() {
    let w = Weights::load(Gguf::open(path()).unwrap()).unwrap();
    assert_eq!((w.hp.n_layer, w.hp.n_expert, w.hp.n_expert_used, w.hp.n_ff_exp), (40, 1, 1, 17408));
    let l = &w.layers[5];
    assert_eq!(l.ffn_norm.name, "blk.5.ffn_norm.weight");
    assert!(l.q_norm.is_some() && l.gemma.is_none());
    assert_eq!(l.moe.as_ref().unwrap().gate.name, "blk.5.ffn_gate.weight");
}

#[test]
#[ignore = "needs the Qwen3-14B model file and a CUDA GPU"]
fn gpu_matches_oracle() {
    let _ = env_logger::builder().filter_level(log::LevelFilter::Info).try_init();
    let mut m = GpuModel::with_kv(Gguf::open(path()).unwrap(), 4096, 4800, 1, KvType::F16).unwrap();
    common::greedy_floor_gate(&mut m, "greedy_qwen3_14b.json", common::QWEN3_14B_TIE, common::QWEN3_14B_FLOOR_MEAN * 1.3);
}

/// Token by token: the cached-FFN / CPU hybrid path.
#[test]
#[ignore = "needs the Qwen3-14B model file and a CUDA GPU"]
fn gpu_decode_matches_oracle() {
    let m = GpuModel::with_kv(Gguf::open(path()).unwrap(), 4096, 4800, 1, KvType::F16).unwrap();
    common::greedy_floor_gate(&mut common::Decode(m), "greedy_qwen3_14b.json", common::QWEN3_14B_TIE, common::QWEN3_14B_FLOOR_MEAN * 1.25);
}

/// The f32 CPU reference (src/cpu.rs, no GPU code) lands where the GPU does: the gap to the
/// oracle is f32 vs llama.cpp's 8-bit activations, not the CUDA engine.
#[test]
#[ignore = "needs the Qwen3-14B model file"]
fn cpu_reference_matches_oracle() {
    let mut m = eomoe::cpu::CpuModel::new(Gguf::open(path()).unwrap()).unwrap();
    common::greedy_floor_gate(&mut m, "greedy_qwen3_14b.json", common::QWEN3_14B_TIE, common::QWEN3_14B_FLOOR_MEAN * 1.25);
}
