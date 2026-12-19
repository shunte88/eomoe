//! Muse Glimmer 1.5 30B (llama.cpp arch `muse-glimmer`, dense, the official INT4 QAD weights as
//! Q4_K) on the CUDA engine vs llama.cpp's greedy oracle (tests/golden/greedy_glimmer.json:
//! llama-server, GPU, dense FFNs on the CPU; `tools/capture_greedy_gptoss.py URL glimmer`).
//! Three sliding-window (2048, NORM rope) layers then one global NoPE layer; a sigmoid gate on the
//! attention output; sandwich norms; logits times logit_scale then softcapped. The SwiGLU FFN runs
//! as a one-expert MoE, so FFNs that do not fit in VRAM go through the expert cache / CPU hybrid.
//! `systemd-run --user --scope -p MemoryMax=26G -p MemorySwapMax=0 cargo test --release --test
//! phase29_glimmer -- --include-ignored --nocapture --test-threads=1`

mod common;
use eomoe::{gguf::Gguf, gpu::{GpuModel, KvType}, qwen3moe::Weights};

fn path() -> String {
    std::env::var("EOMOE_TEST_GLIMMER").unwrap_or_else(|_| format!("{}/.local/share/eomoe/models/glimmer15/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", std::env::var("HOME").unwrap()))
}

/// One expert of 19968; every 4th layer global; the gate and post norms load.
#[test]
#[ignore = "needs the Muse Glimmer 1.5 model file"]
fn loads_as_one_expert_moe() {
    let w = Weights::load(Gguf::open(path()).unwrap()).unwrap();
    assert_eq!((w.hp.n_layer, w.hp.n_expert, w.hp.n_ff_exp), (52, 1, 19968));
    assert_eq!((w.hp.window(2), w.hp.window(3)), (2048, 0));
    assert_eq!((w.hp.rope(2).1, w.hp.rope(3).1), (128, 0));
    let l = &w.layers[3];
    assert!(l.attn_gate.is_some() && l.gemma.as_ref().is_some_and(|g| g.out_scale.is_none()));
}

#[test]
#[ignore = "needs the Muse Glimmer 1.5 model file and a CUDA GPU"]
fn gpu_matches_oracle() {
    let _ = env_logger::builder().filter_level(log::LevelFilter::Info).try_init();
    let mut m = GpuModel::with_kv(Gguf::open(path()).unwrap(), 4096, 4800, 1, KvType::F16).unwrap();
    common::greedy_floor_gate(&mut m, "greedy_glimmer.json", common::GLIMMER_TIE, common::GLIMMER_FLOOR_MEAN);
}

/// Token by token: the cached-FFN / CPU hybrid path.
#[test]
#[ignore = "needs the Muse Glimmer 1.5 model file and a CUDA GPU"]
fn gpu_decode_matches_oracle() {
    let m = GpuModel::with_kv(Gguf::open(path()).unwrap(), 4096, 4800, 1, KvType::F16).unwrap();
    common::greedy_floor_gate(&mut common::Decode(m), "greedy_glimmer.json", common::GLIMMER_TIE, common::GLIMMER_FLOOR_MEAN);
}

/// A reused prefix then a short suffix gives the same next token as the whole prompt at once
/// (the server's prefix cache). Suffixes of 9..15 rows once read the next layer's expert
/// pointers (dense FFNs: no router readback ordered the pinned meta rewrite), off by 12+;
/// chunking alone moves a logit about 1.
#[test]
#[ignore = "needs the Muse Glimmer 1.5 model file and a CUDA GPU"]
fn prefix_reuse_matches_fresh() {
    use eomoe::qwen3moe::Engine;
    let mut m = GpuModel::with_kv(Gguf::open(path()).unwrap(), 4096, 4800, 1, KvType::F16).unwrap();
    let g = common::golden("greedy_glimmer.json");
    let argmax = |l: &[f32]| l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    let mut bad = vec![];
    for c in g.as_array().unwrap().iter().take(2) {
        let p: Vec<u32> = c["prompt_tokens"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        m.rewind(0);
        let fresh = m.forward_last(&p);
        for s in [1, 4, 8, 9, 12, 13, 14, 15, 16, 24] {
            m.rewind(0);
            m.forward_last(&p[..p.len() - s]);
            let l = m.forward_last(&p[p.len() - s..]);
            let d = l.iter().zip(&fresh).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            println!("suffix {s}: argmax {} vs {} max|dlogit| {d:.3}", argmax(&l), argmax(&fresh));
            if argmax(&l) != argmax(&fresh) || d > 3.0 {
                bad.push(s);
            }
        }
    }
    assert!(bad.is_empty(), "suffix lengths that diverge: {bad:?}");
}
