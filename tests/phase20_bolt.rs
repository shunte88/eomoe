//! Phase 20: NVIDIA Nemotron 3.5 Bolt 74B-A9B (llama.cpp arch `nemotron_h_moe`; 88 layers: 40
//! Mamba-2, 40 latent MoE (top-9 of 240-496 IQ2_XXS relu² experts + a shared expert), 8 GQA
//! attention; Mamba linears NVFP4, the rest Q8_0).
//! (a) Tokenizer: tekken ("pixtral") pre-tokenizer with ignore_merges matches HF `tokenizers`
//!     running the model's tokenizer.json (tests/golden/tokenize_bolt.json, tools/capture_tokenize_hf.py).
//! (b) Chat template: the GGUF's template renders as jinja2 configured like HF transformers
//!     (tests/golden/template_nemotron_h_moe.json, tools/capture_template_jinja.py).
//! (c) NVFP4 and IQ2_XXS rows dequantize to gguf-py's values (tests/golden/dequant_nemotron_h_moe.json,
//!     tools/capture_dequant.py).
//! (d) Greedy oracle: tests/golden/greedy_bolt.json (llama-server, GPU, `-ot exps=CPU`).
//! `systemd-run --user --scope -p MemoryMax=26G -p MemorySwapMax=0 cargo test --release --test
//! phase20_bolt -- --include-ignored --nocapture --test-threads=1`

mod common;
use common::golden;
use eomoe::{gguf::Gguf, template::ChatTemplate, tokenizer::Tokenizer};

fn path() -> String {
    std::env::var("EOMOE_TEST_BOLT")
        .unwrap_or_else(|_| format!("{}/.local/share/eomoe/models/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf", std::env::var("HOME").unwrap()))
}

#[test]
#[ignore = "needs the Nemotron 3.5 Bolt model file"]
fn tokenize_matches_hf() {
    let tok = Tokenizer::from_gguf(&Gguf::open(path()).unwrap()).unwrap();
    let mut bad = vec![];
    for case in golden("tokenize_bolt.json").as_array().unwrap() {
        let text = case["text"].as_str().unwrap();
        let want: Vec<u32> = serde_json::from_value(case["tokens"].clone()).unwrap();
        let got = tok.encode(text, true);
        if got != want {
            bad.push(format!("{text:?}\n  want {want:?}\n  got  {got:?}"));
        }
        assert_eq!(tok.decode(&want), text, "decode round trip");
    }
    assert!(bad.is_empty(), "{} mismatches:\n{}", bad.len(), bad.join("\n"));
}

#[test]
#[ignore = "needs the Nemotron 3.5 Bolt model file"]
fn template_matches_jinja() {
    let tpl = ChatTemplate::from_gguf(&Gguf::open(path()).unwrap()).unwrap();
    for case in golden("template_nemotron_h_moe.json").as_array().unwrap() {
        let got = tpl.render(&case["request"]);
        match case["prompt"].as_str() {
            Some(want) => assert_eq!(got.unwrap(), want, "request: {}", case["request"]),
            None => assert!(got.is_err(), "template error {} expected, got {got:?}", case["error"]),
        }
    }
}

#[test]
#[ignore = "needs the Nemotron 3.5 Bolt model file"]
fn dequant_matches_gguf_py() {
    let g = Gguf::open(path()).unwrap();
    for case in golden("dequant_nemotron_h_moe.json").as_array().unwrap() {
        let t = g.tensor(case["tensor"].as_str().unwrap()).unwrap();
        let row = case["row"].as_u64().unwrap() as usize;
        let want: Vec<f32> = serde_json::from_value(case["values"].clone()).unwrap();
        let mut got = vec![0f32; want.len()];
        eomoe::quant::dequant_row(t.ty, g.row(t, row), &mut got);
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!((a - b).abs() <= 1e-6 * b.abs().max(1e-3), "{} {} row {row} [{i}]: {a} vs {b}", t.name, case["type"]);
        }
    }
}

#[test]
#[ignore = "needs the Nemotron 3.5 Bolt model file"]
fn cpu_matches_oracle() {
    let mut m = eomoe::nemotron::CpuModel::new(Gguf::open(path()).unwrap()).unwrap();
    common::greedy_floor_gate(&mut m, "greedy_bolt.json", common::BOLT_TIE, common::BOLT_FLOOR_MEAN);
}

#[test]
#[ignore = "needs the Nemotron 3.5 Bolt model file and a CUDA GPU"]
fn gpu_matches_oracle() {
    let mut m = eomoe::nemotron_gpu::GpuModel::new(Gguf::open(path()).unwrap(), 4096).unwrap();
    println!("VRAM {} MiB", m.vram_bytes >> 20);
    common::greedy_floor_gate(&mut m, "greedy_bolt.json", common::BOLT_TIE, common::BOLT_FLOOR_MEAN);
}

/// The same gate one token at a time (the decode kernels: int8-x matvecs, CPU experts).
#[test]
#[ignore = "needs the Nemotron 3.5 Bolt model file and a CUDA GPU"]
fn gpu_decode_matches_oracle() {
    let m = eomoe::nemotron_gpu::GpuModel::new(Gguf::open(path()).unwrap(), 4096).unwrap();
    common::greedy_floor_gate(&mut common::Decode(m), "greedy_bolt.json", common::BOLT_TIE, common::BOLT_FLOOR_MEAN);
}

/// A long prompt in superchunks (each MoE layer staged once, the layer run over UB pieces; 9000
/// tokens is two SB superchunks) against the same tokens fed in 1000-token calls: the same
/// last-row logits and greedy follow-up.
#[test]
#[ignore = "needs the Nemotron 3.5 Bolt model file and a CUDA GPU"]
fn gpu_superchunk_matches_pieces() {
    use eomoe::qwen3moe::Engine;
    let all = Tokenizer::from_gguf(&Gguf::open(path()).unwrap())
        .unwrap()
        .encode(&std::fs::read_to_string("tests/golden/long_prompt.txt").unwrap(), false);
    // Past SB = 8192: one forward_last runs two superchunks; the 1000-token pieces run none.
    let toks = &all[..9000];
    let mut m = eomoe::nemotron_gpu::GpuModel::new(Gguf::open(path()).unwrap(), 9216).unwrap();
    let run = |m: &mut eomoe::nemotron_gpu::GpuModel, pieces: &[&[u32]]| {
        m.truncate(0);
        let mut l = vec![];
        for p in pieces {
            l = m.forward_last(p);
        }
        let first = common::log_softmax(&l);
        let mut out = vec![];
        for _ in 0..8 {
            let next = l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            out.push(next);
            l = m.forward_last(&[next]);
        }
        (first, out)
    };
    let (la, ta) = run(&mut m, &[toks]);
    let (lb, tb) = run(&mut m, &toks.chunks(1000).collect::<Vec<_>>());
    let mut idx: Vec<usize> = (0..la.len()).collect();
    idx.select_nth_unstable_by(4, |x, y| la[*y].total_cmp(&la[*x]));
    let d = idx[..5].iter().map(|&i| (la[i] - lb[i]).abs()).fold(0f32, f32::max);
    println!("superchunk vs pieces: max top-5 |dlogprob| {d:.5}, tokens {ta:?} / {tb:?}");
    assert!(d <= 0.05, "max top-5 |dlogprob| {d}");
    assert_eq!(ta, tb);
}

/// A new turn that diverges after the checkpoint (the template drops the last reply's thinking)
/// resumes from it: same logits as prefilling the new prompt from scratch.
#[test]
#[ignore = "needs the Nemotron 3.5 Bolt model file and a CUDA GPU"]
fn gpu_rewind_resumes_from_checkpoint() {
    use eomoe::qwen3moe::Engine;
    let all = Tokenizer::from_gguf(&Gguf::open(path()).unwrap())
        .unwrap()
        .encode(&std::fs::read_to_string("tests/golden/long_prompt.txt").unwrap(), false);
    let (turn1, reply, turn2) = (&all[..1500], &all[2000..2100], &all[1500..1700]);
    let mut m = eomoe::nemotron_gpu::GpuModel::new(Gguf::open(path()).unwrap(), 4096).unwrap();
    m.forward_last(&turn1[..1496]);
    m.checkpoint();
    m.forward_last(&turn1[1496..]);
    m.forward_last(reply);
    assert_eq!(m.rewind(1500), 1496, "rewinds to the checkpoint");
    let resumed = common::log_softmax(&m.forward_last(&[&turn1[1496..], turn2].concat()));
    m.truncate(0);
    let fresh = common::log_softmax(&m.forward_last(&[turn1, turn2].concat()));
    let d = resumed.iter().zip(&fresh).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    println!("resumed vs fresh: max |dlogprob| {d:.5}");
    assert!(d <= 0.05, "max |dlogprob| {d}");
}

/// Of several checkpoints, rewind restores the latest at or before n; past the CKPTS (4) kept,
/// the oldest is evicted, and with none left it resets to 0.
#[test]
#[ignore = "needs the Nemotron 3.5 Bolt model file and a CUDA GPU"]
fn gpu_rewind_picks_latest_checkpoint() {
    use eomoe::qwen3moe::Engine;
    let toks: Vec<u32> = (0..500).map(|i| 1000 + (i * 7919) % 50000).collect();
    let mut m = eomoe::nemotron_gpu::GpuModel::new(Gguf::open(path()).unwrap(), 1024).unwrap();
    for ch in toks.chunks(100) {
        m.forward_last(ch);
        m.checkpoint();
    }
    assert_eq!(m.rewind(450), 400);
    assert_eq!(m.rewind(250), 200);
    assert_eq!(m.rewind(150), 0, "the checkpoint at 100 was evicted");
}

#[test]
#[ignore = "speed probe: needs the Nemotron 3.5 Bolt model file and a CUDA GPU"]
fn speed_probe() {
    use eomoe::qwen3moe::Engine;
    let mut m = eomoe::nemotron_gpu::GpuModel::new(Gguf::open(path()).unwrap(), 8192).unwrap();
    // EOMOE_PROBE_PREFILL: prompt length (default 2048; small to profile decode alone).
    let n: u32 = std::env::var("EOMOE_PROBE_PREFILL").ok().and_then(|v| v.parse().ok()).unwrap_or(2048);
    let toks: Vec<u32> = (0..n).map(|i| 1000 + (i * 7919) % 50000).collect();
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
