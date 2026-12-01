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

/// Speed probe (no gate): a 4096-token prefill, then 32 decode steps.
/// Run under `nsys profile` to see where the time goes.
#[test]
#[ignore = "speed probe; needs the Qwen3.8-27B model file and a CUDA GPU"]
fn speed_probe() {
    use eomoe::qwen3moe::Engine;
    // As `serve --ctx-size 8192 --parallel 1`: all free VRAM to the cache.
    let mut m = GpuModel::with_seqs(Gguf::open(path()).unwrap(), 8192, usize::MAX >> 20, 1).unwrap();
    let toks: Vec<u32> = (0..4096u32).map(|i| 1000 + (i * 7919) % 50000).collect();
    m.forward_last(&toks[..64]);
    m.truncate(0);
    let t = std::time::Instant::now();
    m.forward_last(&toks);
    eprintln!("SPEED prefill {:.1} tok/s", toks.len() as f64 / t.elapsed().as_secs_f64());
}

/// Phase 17 P1: the MTP head, teacher-forced over each case (prompt + greedy tokens): row k
/// pairs the target's h_k with token k + 1 and drafts token k + 2. Scored on the greedy tokens;
/// llama.cpp's draft-mtp accepts ~0.55-0.6 of its (chained) drafts on this model.
#[test]
#[ignore = "needs the Qwen3.8-27B model file and a CUDA GPU"]
fn gpu_mtp_drafts_the_greedy_tokens() {
    use eomoe::qwen3moe::Engine;
    let mut m = GpuModel::new(Gguf::open(path()).unwrap(), 4096).unwrap();
    assert!(m.has_mtp());
    let (mut hit, mut n) = (0, 0);
    for case in golden("greedy_qwen38.json").as_array().unwrap() {
        let prompt: Vec<u32> = serde_json::from_value(case["prompt_tokens"].clone()).unwrap();
        let gen: Vec<u32> = serde_json::from_value(case["tokens"].clone()).unwrap();
        let seq = [prompt.clone(), gen].concat();
        m.reset();
        m.forward(&seq);
        let h = std::mem::take(&mut m.h_rows);
        let e = h.len() / seq.len();
        let lg = m.mtp_forward(&seq[1..], &h[..(seq.len() - 1) * e]);
        let nv = m.n_vocab();
        for k in prompt.len().saturating_sub(2)..seq.len() - 2 {
            let row = &lg[k * nv..][..nv];
            let top = (0..nv).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap();
            hit += (top as u32 == seq[k + 2]) as usize;
            n += 1;
        }
    }
    eprintln!("MTP accept {hit}/{n} = {:.3}", hit as f64 / n as f64);
    assert!(hit as f64 >= 0.45 * n as f64, "MTP acceptance {hit}/{n} below 0.45");
}
