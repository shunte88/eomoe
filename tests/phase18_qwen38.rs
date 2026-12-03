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

/// Phase 17 P2: greedy speculative decoding (3 MTP drafts, verify, accept) emits the oracle's
/// greedy tokens (a flip only where the oracle's top two are within the tie margin).
#[test]
#[ignore = "needs the Qwen3.8-27B model file and a CUDA GPU"]
fn gpu_spec_decode_matches_oracle() {
    use eomoe::qwen3moe::Engine;
    let mut m = GpuModel::new(Gguf::open(path()).unwrap(), 4096).unwrap();
    let nv = m.n_vocab();
    let top = |l: &[f32]| (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap() as u32;
    let (mut steps, mut emitted) = (0, 0);
    for (ci, case) in golden("greedy_qwen38.json").as_array().unwrap().iter().enumerate() {
        let prompt: Vec<u32> = serde_json::from_value(case["prompt_tokens"].clone()).unwrap();
        let gen: Vec<u32> = serde_json::from_value(case["tokens"].clone()).unwrap();
        m.reset();
        let mut t = top(&m.forward_last(&prompt));
        let mut out = vec![t];
        while out.len() < gen.len() {
            let toks = [vec![t], m.draft(t, 3)].concat();
            assert!(toks.len() > 1, "no drafts");
            let lg = m.verify(&toks);
            let mut n = 0;
            t = loop {
                let y = top(&lg[n * nv..][..nv]);
                out.push(y);
                n += 1;
                if n == toks.len() || y != toks[n] {
                    break y;
                }
            };
            m.accept(n);
            steps += 1;
        }
        emitted += out.len() - 1;
        for (k, (&o, &g)) in out.iter().zip(&gen).enumerate() {
            if o != g {
                let tl = &case["probs"][k]["top_logprobs"];
                let margin = tl[0]["logprob"].as_f64().unwrap() - tl[1]["logprob"].as_f64().unwrap();
                assert!(margin < common::QWEN38_TIE as f64, "case {ci} step {k}: {o} vs oracle {g} (margin {margin:.3})");
                break;
            }
        }
    }
    eprintln!("SPEC {emitted} tokens in {steps} verify steps = {:.2} per step", emitted as f64 / steps as f64);
}

/// Phase 17 P2: verify(4) / accept(2) leaves the sequence as if the two tokens were decoded one by
/// one: the verify row of the second accepted token and the next decode step after the accept
/// both match a plain run (top-5 |dlogprob| <= 0.002).
#[test]
#[ignore = "needs the Qwen3.8-27B model file and a CUDA GPU"]
fn gpu_accept_matches_plain_decode() {
    use eomoe::qwen3moe::Engine;
    let mut m = GpuModel::new(Gguf::open(path()).unwrap(), 4096).unwrap();
    let nv = m.n_vocab();
    let top = |l: &[f32]| (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap() as u32;
    let logp = |l: &[f32]| {
        let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let lse = mx + l.iter().map(|&x| (x - mx).exp()).sum::<f32>().ln();
        l.iter().map(|&x| x - lse).collect::<Vec<f32>>()
    };
    let dtop5 = |want: &[f32], got: &[f32]| {
        let (w, g) = (logp(want), logp(got));
        let mut ids: Vec<usize> = (0..w.len()).collect();
        ids.sort_by(|&a, &b| w[b].total_cmp(&w[a]));
        ids[..5].iter().map(|&i| (w[i] - g[i]).abs()).fold(0.0f32, f32::max)
    };
    let mut worst = 0.0f32;
    for case in golden("greedy_qwen38.json").as_array().unwrap() {
        let prompt: Vec<u32> = serde_json::from_value(case["prompt_tokens"].clone()).unwrap();
        // Plain: decode a, b, c one at a time.
        m.reset();
        let a = top(&m.forward_last(&prompt));
        let b = top(&m.forward_last(&[a]));
        let after_b = m.forward_last(&[b]);
        let c = top(&after_b);
        let after_c = m.forward_last(&[c]);
        // Spec: verify [a, b, x, y] with two wrong drafts, accept a and b, decode c.
        m.reset();
        m.forward_last(&prompt);
        let (x, y) = ((c + 1) % nv as u32, (c + 2) % nv as u32);
        let lg = m.verify(&[a, b, x, y]);
        m.accept(2);
        let d1 = dtop5(&after_b, &lg[nv..2 * nv]);
        let d2 = dtop5(&after_c, &m.forward_last(&[c]));
        eprintln!("P2: verify row {d1:.5}, next decode {d2:.5}");
        worst = worst.max(d1).max(d2);
    }
    assert!(worst <= 0.002, "accept vs plain decode: top-5 |dlogprob| {worst} > 0.002");
}

/// Speed probe (no gate): a plain decode step vs a speculative one's parts.
#[test]
#[ignore = "speed probe; needs the Qwen3.8-27B model file and a CUDA GPU"]
fn spec_probe() {
    use eomoe::qwen3moe::Engine;
    let mut m = GpuModel::with_seqs(Gguf::open(path()).unwrap(), 8192, usize::MAX >> 20, 1).unwrap();
    let toks: Vec<u32> = (0..512u32).map(|i| 1000 + (i * 7919) % 50000).collect();
    m.forward_last(&toks);
    let el = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
    for _ in 0..4 {
        let t = std::time::Instant::now();
        m.forward_last(&[1234]);
        let plain = el(t);
        let t = std::time::Instant::now();
        let d = m.draft(1234, 3);
        let dr = el(t);
        let t = std::time::Instant::now();
        let v = [vec![1234], d].concat();
        m.verify(&v);
        let ve = el(t);
        let t = std::time::Instant::now();
        m.accept(v.len());
        eprintln!("SPEC ms: plain {plain:.0}, draft {dr:.0}, verify({}) {ve:.0}, accept {:.1}", v.len(), el(t));
    }
}
