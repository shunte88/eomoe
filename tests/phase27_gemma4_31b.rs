//! Gemma 4 31B (llama.cpp arch `gemma4`, dense, Q4_K_M) on the CUDA engine vs llama.cpp's greedy
//! oracle (tests/golden/greedy_gemma4_31b.json: llama-server, GPU, dense FFNs on the CPU;
//! `tools/capture_greedy_gptoss.py URL gemma4_31b`). The 26B-A4B's attention with a dense GELU
//! MLP and no MoE; the MLP runs as a one-expert MoE so FFNs that do not fit in VRAM go through the
//! expert cache / CPU hybrid. With 5.4 GB of attention and embedding weights resident, an 8 GB
//! card holds one sequence with q8_0 KV (`serve --parallel 1 --kv-type q8_0`): its f16
//! sliding-window rings alone take 1.4 GB.
//! `systemd-run --user --scope -p MemoryMax=26G -p MemorySwapMax=0 cargo test --release --test
//! phase27_gemma4_31b -- --include-ignored --nocapture --test-threads=1`

mod common;
use eomoe::{gguf::Gguf, gpu::{GpuModel, KvType}, qwen3moe::Weights};

fn path() -> String {
    std::env::var("EOMOE_TEST_GEMMA4_31B").unwrap_or_else(|_| format!("{}/.local/share/eomoe/models/gemma-4-31B-it-Q4_K_M.gguf", std::env::var("HOME").unwrap()))
}

/// The dense MLP is one expert of 21504 on ffn_norm; the 26B's MoE-only tensors are absent.
#[test]
#[ignore = "needs the Gemma 4 31B model file"]
fn loads_as_one_expert_moe() {
    let w = Weights::load(Gguf::open(path()).unwrap()).unwrap();
    assert_eq!((w.hp.n_layer, w.hp.n_expert, w.hp.n_expert_used, w.hp.n_ff_exp), (60, 1, 1, 21504));
    let l = &w.layers[5];
    assert_eq!(l.ffn_norm.name, "blk.5.ffn_norm.weight");
    assert!(l.gemma.as_ref().is_some_and(|g| g.moe.is_none()));
    assert_eq!(l.moe.as_ref().unwrap().gate.name, "blk.5.ffn_gate.weight");
}

#[test]
#[ignore = "needs the Gemma 4 31B model file and a CUDA GPU"]
fn gpu_matches_oracle() {
    let _ = env_logger::builder().filter_level(log::LevelFilter::Info).try_init();
    let mut m = GpuModel::with_kv(Gguf::open(path()).unwrap(), 4096, 4800, 1, KvType::Q8).unwrap();
    common::greedy_floor_gate(&mut m, "greedy_gemma4_31b.json", common::GEMMA4_31B_TIE, common::GEMMA4_31B_FLOOR_MEAN);
}

/// Token by token: the cached-FFN / CPU hybrid path.
#[test]
#[ignore = "needs the Gemma 4 31B model file and a CUDA GPU"]
fn gpu_decode_matches_oracle() {
    let m = GpuModel::with_kv(Gguf::open(path()).unwrap(), 4096, 4800, 1, KvType::Q8).unwrap();
    common::greedy_floor_gate(&mut common::Decode(m), "greedy_gemma4_31b.json", common::GEMMA4_31B_TIE, common::GEMMA4_31B_FLOOR_MEAN);
}
