//! Phase 13 gates: gpt-oss-20b.
//! (a) Tokenizer: o200k (`tokenizer.ggml.pre` = gpt-4o) matches HF `tokenizers` running the
//!     model's own tokenizer.json (tests/golden/tokenize_gpt-oss.json, tools/capture_tokenize_hf.py).
//! (b) Harmony chat template: the GGUF's template renders as Python jinja2 configured like HF
//!     transformers (tests/golden/template_gpt-oss.json, tools/capture_template_jinja.py);
//!     "<DATE:fmt>" there is strftime_now(fmt); a case the template itself fails must fail here.
//! (c) CPU reference forward (provisional until the llama.cpp greedy oracle is captured): greedy
//!     decoding through the real tokenizer + template answers a short question, and recalls a
//!     fact stated >128 tokens (one sliding window) before the question.
//! (d) CUDA engine: the oracle floor gate of (c), prefill (staged expert waves) and token by token
//!     through a small expert cache (decode: cache fills, prefetch, hybrid CPU experts).
//! `cargo test --release --test phase13_gptoss -- --include-ignored --nocapture --test-threads=1`

mod common;
use common::{golden, gptoss_path};
use eomoe::qwen3moe::Engine;
use eomoe::{gguf::Gguf, gptoss, gpu::{GpuModel, KvType}, template::ChatTemplate, tokenizer::Tokenizer};
use serde_json::json;

#[test]
#[ignore = "needs the gpt-oss-20b model file"]
fn tokenize_matches_hf() {
    let tok = Tokenizer::from_gguf(&Gguf::open(gptoss_path()).unwrap()).unwrap();
    let mut bad = vec![];
    for case in golden("tokenize_gpt-oss.json").as_array().unwrap() {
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
#[ignore = "needs the gpt-oss-20b model file"]
fn template_matches_jinja() {
    let tpl = ChatTemplate::from_gguf(&Gguf::open(gptoss_path()).unwrap()).unwrap();
    for case in golden("template_gpt-oss.json").as_array().unwrap() {
        let got = tpl.render(&case["request"]);
        match case["prompt"].as_str() {
            Some(want) => assert_eq!(got.unwrap(), want.replace("<DATE:%Y-%m-%d>", &eomoe::template::strftime_now("%Y-%m-%d")), "request: {}", case["request"]),
            None => assert!(got.is_err(), "template error {} expected, got {got:?}", case["error"]),
        }
    }
}

#[test]
#[ignore = "needs the gpt-oss-20b model file (CPU, minutes)"]
fn cpu_reference_answers() {
    answers(&mut gptoss::CpuModel::new(Gguf::open(gptoss_path()).unwrap()).unwrap());
}

#[test]
#[ignore = "needs the gpt-oss-20b model file and a CUDA GPU"]
fn gpu_decode_matches_oracle() {
    // 1000 MiB holds ~3 of 32 experts per layer: decode misses, so cache fills and CPU experts run.
    let m = GpuModel::with_cache(Gguf::open(gptoss_path()).unwrap(), 4096, 1000).unwrap();
    common::greedy_floor_gate(&mut common::Decode(m), "greedy_gpt-oss.json", common::GPTOSS_TIE, common::GPTOSS_FLOOR_MEAN);
}

#[test]
#[ignore = "needs the gpt-oss-20b model file and a CUDA GPU"]
fn gpu_matches_oracle() {
    let mut m = GpuModel::new(Gguf::open(gptoss_path()).unwrap(), 4096).unwrap();
    common::greedy_floor_gate(&mut m, "greedy_gpt-oss.json", common::GPTOSS_TIE, common::GPTOSS_FLOOR_MEAN);
}

/// Greedy chat answers through the real tokenizer + template: a short question, and a fact stated
/// more than one 128-token window before the question.
fn answers(m: &mut impl Engine) {
    let g = Gguf::open(gptoss_path()).unwrap();
    let (tok, tpl) = (Tokenizer::from_gguf(&g).unwrap(), ChatTemplate::from_gguf(&g).unwrap());
    let filler = "The weather that spring was mild, with long grey mornings that burned off into bright afternoons. \
        Farmers in the valley planted barley and beans, and the river ran high with snowmelt from the hills. \
        In the town, the bakery opened an hour earlier than usual, and the library extended its hours on Thursdays. \
        Children walked to school along the canal path, counting herons and arguing about football. \
        By May the orchards were in blossom and the market square filled with stalls selling cheese, honey and wool.";
    let cases = [
        ("What is the capital of France? Answer in one word.".to_string(), "Paris"),
        (format!("Remember this: the vault code is 4817. {filler} {filler}\n\nWhat is the vault code?"), "4817"),
    ];
    for (q, want) in cases {
        let prompt = tpl.render(&json!({"messages": [{"role": "user", "content": q}]})).unwrap();
        let ids = tok.encode(&prompt, true);
        assert!(want != "4817" || ids.len() > 200, "recall prompt must span more than one 128-token window");
        m.reset();
        let mut logits = m.forward_last(&ids);
        let mut out = vec![];
        for _ in 0..48 {
            let t = (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).unwrap() as u32;
            if t == 200002 {
                break; // <|return|>
            }
            out.push(t);
            logits = m.forward_last(&[t]);
        }
        let text = tok.decode(&out);
        println!("{} prompt tokens -> {text:?}", ids.len());
        assert!(text.contains(want), "expected {want:?} in {text:?}");
    }
}

/// (c) proper: teacher-forced CPU logits vs the llama.cpp greedy oracle (tools/capture_greedy_gptoss.py),
/// same floor gate as phase 2 with gpt-oss's own measured llama.cpp floor (GPTOSS_TIE / GPTOSS_FLOOR_MEAN).
#[test]
#[ignore = "needs the gpt-oss-20b model file (CPU, minutes)"]
fn cpu_reference_matches_oracle() {
    let mut m = gptoss::CpuModel::new(Gguf::open(gptoss_path()).unwrap()).unwrap();
    common::greedy_floor_gate(&mut m, "greedy_gpt-oss.json", common::GPTOSS_TIE, common::GPTOSS_FLOOR_MEAN);
}

/// The oracle cases are ~110 tokens, under one 128-position window, so attention there never
/// masks by window, skips tiles or splits. Against the f32 CPU reference: an 1100-token prefill
/// (tensor-core attention in ubatches; windowed layers skip whole tiles, full layers split) and a
/// 16-token follow-up (8 as a chunk, 8 token by token through the decode kernels; split-K, the
/// sinks folded into split 0).
#[test]
#[ignore = "needs the gpt-oss-20b model file and a CUDA GPU (CPU reference, minutes)"]
fn gpu_long_prefill_matches_cpu_reference() {
    const N: usize = 1100;
    const FOLLOW: usize = 16;
    let g = Gguf::open(gptoss_path()).unwrap();
    let all = Tokenizer::from_gguf(&g).unwrap().encode(&std::fs::read_to_string("tests/golden/long_prompt.txt").unwrap(), false);
    let mut c = gptoss::CpuModel::new(Gguf::open(gptoss_path()).unwrap()).unwrap();
    let mut m = GpuModel::new(g, 4096).unwrap();
    let nv = m.n_vocab();
    // |dlogprob| on the CPU's top 5 of every position.
    let (mut d, mut dec) = (vec![], vec![]);
    for toks in [&all[..N], &all[N..N + FOLLOW]] {
        // The follow-up: half as a prefill chunk, half token by token (the decode kernels, past
        // the window, split-K).
        let gpu: Vec<f32> = if toks.len() == FOLLOW {
            let mut v = m.forward(&toks[..FOLLOW / 2]);
            toks[FOLLOW / 2..].iter().for_each(|t| v.extend(m.forward(&[*t])));
            v
        } else {
            m.forward(toks)
        };
        for (i, (ra, rb)) in c.forward(toks).chunks_exact(nv).zip(gpu.chunks_exact(nv)).enumerate() {
            let (la, lb) = (common::log_softmax(ra), common::log_softmax(rb));
            let mut idx: Vec<usize> = (0..nv).collect();
            idx.select_nth_unstable_by(4, |x, y| la[*y].total_cmp(&la[*x]));
            let top = idx[..5].iter().map(|&i| (la[i] - lb[i]).abs());
            if toks.len() == FOLLOW && i >= FOLLOW / 2 { dec.extend(top) } else { d.extend(top) }
        }
    }
    // The token-by-token rows are scored on their own: diluted in the 1100-row pool, a decode
    // attention without its window or with the sinks in every split still passed.
    let dmax = dec.iter().copied().fold(0.0f32, f32::max);
    let dmean = dec.iter().sum::<f32>() / dec.len() as f32;
    println!("gpt-oss decode rows GPU vs CPU: mean {dmean:.5}, max {dmax:.4}");
    d.sort_by(f32::total_cmp);
    let (p50, p99, mean) = (d[d.len() / 2], d[d.len() * 99 / 100], d.iter().sum::<f32>() / d.len() as f32);
    println!("gpt-oss long prefill GPU vs CPU: p50 {p50:.5}, p99 {p99:.4}, mean {mean:.5}, max {:.4}", d[d.len() - 1]);
    // Clean: p50 0.0008, p99 0.10, mean 0.005; sinks folded into every split: p99 0.79, mean 0.035.
    assert!(p50 <= 0.02 && p99 <= 0.3 && mean <= 0.02, "p50 {p50}, p99 {p99}, mean {mean}");
    // Clean: mean 0.0039, max 0.022. No window: mean 4.4; sinks in every split: 0.24; tile start
    // one tile late: mean 0.0116, max 0.062 (the tight one).
    assert!(dmean <= 0.008 && dmax <= 0.05, "decode rows: mean {dmean}, max {dmax}");
}

/// Prompt-lookup drafting: verify of 8 rows (a server step) / accept(2) matches plain decode;
/// no expert slots, so every run takes the same CPU expert path.
#[test]
#[ignore = "needs the gpt-oss-20b model file and a CUDA GPU"]
fn gpu_accept_matches_plain_decode() {
    let mut m = GpuModel::with_cache(Gguf::open(gptoss_path()).unwrap(), 4096, 0).unwrap();
    common::accept_matches_plain(&mut m, "greedy_gpt-oss.json", 6, 0.01);
}

/// `--kv-type q8_0`: prefill and decode against the oracle, mean within 1.2x of the f16 floor.
#[test]
#[ignore = "needs the gpt-oss-20b model file and a CUDA GPU"]
fn gpu_q8_kv_matches_oracle() {
    let kv = KvType::Q8;
    let m = || GpuModel::with_kv(Gguf::open(gptoss_path()).unwrap(), 4096, usize::MAX >> 20, 1, kv).unwrap();
    eprintln!("kv {kv:?} prefill");
    common::greedy_floor_gate(&mut m(), "greedy_gpt-oss.json", common::GPTOSS_TIE, common::GPTOSS_FLOOR_MEAN * 1.2);
    eprintln!("kv {kv:?} decode");
    common::greedy_floor_gate(&mut common::Decode(m()), "greedy_gpt-oss.json", common::GPTOSS_TIE, common::GPTOSS_FLOOR_MEAN * 1.2);
}
