//! Phase 25: LoRA adapters (llama.cpp adapter GGUFs, `--lora` / `--lora-scale`).
//! Oracle: db7654f llama-server, Qwen4-35B-A3B with AtomicChat/Qwen4-35B-A3B-Pi-LoRA step 070
//! (adapter.gguf, sha256 135fa675...79f7, rank 8 on blk.39 attn_q / attn_v) at
//! `--lora-scaled adapter.gguf:64`, recipe as greedy_qwen4.json, captured with
//! `tools/capture_greedy_gptoss.py URL qwen4_lora` (tests/golden/greedy_qwen4_lora.json).
//! The adapter moves the logprobs less than the engine floor, so the gate is differential:
//! eomoe's shift (LoRA - base) against the oracle's on the steps both goldens share.
//! `cargo test --release --test phase25_lora -- --include-ignored --test-threads=1`

mod common;
use common::{golden, log_softmax};
use eomoe::{gguf::Gguf, gpu::GpuModel, qwen3moe::Engine};

const SCALE: f32 = 64.0;

fn path() -> String {
    std::env::var("EOMOE_TEST_QWEN4").unwrap_or_else(|_| {
        format!("{}/.local/share/eomoe/models/Qwen4-35B-A3B-Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", std::env::var("HOME").unwrap())
    })
}

fn adapter() -> String {
    std::env::var("EOMOE_TEST_LORA").unwrap_or_else(|_| format!("{}/.local/share/eomoe/lora/pi-lora-070/adapter.gguf", std::env::var("HOME").unwrap()))
}

fn model(lora: bool) -> GpuModel {
    let mut g = Gguf::open(path()).unwrap();
    if lora {
        g.attach_lora(adapter(), SCALE).unwrap();
    }
    GpuModel::new(g, 4096).unwrap()
}

/// Per case, log-softmax rows for the steps where the LoRA golden and the base golden share
/// their tokens (teacher-forced on the LoRA golden).
fn shared_rows(m: &mut GpuModel) -> Vec<Vec<Vec<f32>>> {
    let (lo, base) = (golden("greedy_qwen4_lora.json"), golden("greedy_qwen4.json"));
    let mut out = vec![];
    for (c, b) in lo.as_array().unwrap().iter().zip(base.as_array().unwrap()) {
        let prompt: Vec<u32> = serde_json::from_value(c["prompt_tokens"].clone()).unwrap();
        let gen: Vec<u32> = serde_json::from_value(c["tokens"].clone()).unwrap();
        let bgen: Vec<u32> = serde_json::from_value(b["tokens"].clone()).unwrap();
        let shared = 1 + gen.iter().zip(&bgen).take_while(|(x, y)| x == y).count().min(gen.len() - 1);
        let mut seq = prompt.clone();
        seq.extend_from_slice(&gen[..shared - 1]);
        m.reset();
        let logits = m.forward(&seq);
        let nv = m.n_vocab();
        out.push((0..shared).map(|k| log_softmax(&logits[(prompt.len() - 1 + k) * nv..][..nv])).collect());
    }
    out
}

/// (a) the GPU engine with the LoRA merged, vs the LoRA oracle: the usual floor gate, and
/// (b) the shift the adapter makes (eomoe LoRA - eomoe base) against the oracle's shift, on the
/// oracle's top-5 ids present at both scales. Without the LoRA the residual is the whole shift.
#[test]
#[ignore = "needs the Qwen4-35B-A3B model files, the Pi-LoRA adapter and a GPU"]
fn gpu_lora_matches_oracle() {
    let ours_base = shared_rows(&mut model(false));
    let mut m = model(true);
    common::greedy_floor_gate(&mut m, "greedy_qwen4_lora.json", common::QWEN4_TIE, common::QWEN4_FLOOR_MEAN * 1.3);
    let ours_lora = shared_rows(&mut m);

    let (lo, base) = (golden("greedy_qwen4_lora.json"), golden("greedy_qwen4.json"));
    let (mut shift, mut resid, mut eo, mut oo, mut n) = (0f64, 0f64, 0f64, 0f64, 0u32);
    for (ci, (c, b)) in lo.as_array().unwrap().iter().zip(base.as_array().unwrap()).enumerate() {
        for (k, (ol, ob)) in ours_lora[ci].iter().zip(&ours_base[ci]).enumerate() {
            let top = |v: &serde_json::Value| -> Vec<(u64, f64)> {
                v["probs"][k]["top_logprobs"].as_array().unwrap().iter().map(|e| (e["id"].as_u64().unwrap(), e["logprob"].as_f64().unwrap())).collect()
            };
            let bt = top(b);
            for (id, lp) in top(c) {
                let Some(&(_, blp)) = bt.iter().find(|t| t.0 == id) else { continue };
                let (o, e) = (lp - blp, (ol[id as usize] - ob[id as usize]) as f64);
                shift += o.abs();
                resid += (e - o).abs();
                (eo, oo) = (eo + e * o, oo + o * o);
                n += 1;
            }
        }
    }
    let (shift, resid) = (shift / n as f64, resid / n as f64);
    println!("LoRA shift: oracle mean |d| {shift:.4} over {n} logprobs, eomoe residual {resid:.4}, slope {:.3}", eo / oo);
    // eomoe at scale 64 (this): residual 0.58x the shift, slope 0.73; at 32: 0.70x (slope 0.36); at
    // 128: 1.21x; with no LoRA 1.0x, while the floor gate above still passes (0.583 vs 0.589). The
    // oracle's own shift is that noisy: 4x its scale-16 shift leaves 0.95x of its scale-64 one.
    assert!(resid < 0.65 * shift, "eomoe's LoRA shift is off the oracle's: residual {resid:.4} vs shift {shift:.4}");
}
