//! Phase 14 gates: GLM-4.7-Flash (deepseek2 arch, ggml-org Q4_K).
//! (a) Tokenizer: glm4 pre-tokenizer with ignore_merges matches HF `tokenizers` running the
//!     model's own tokenizer.json (tests/golden/tokenize_glm.json, tools/capture_tokenize_hf.py).
//! (b) Chat template: the GGUF's template renders as Python jinja2 configured like HF transformers
//!     (tests/golden/template_deepseek2.json, tools/capture_template_jinja.py).
//! (c) CPU reference forward vs llama.cpp's greedy oracle (tests/golden/greedy_glm.json), within
//!     llama.cpp's own -fa off floor; plus greedy chat answers through tokenizer + template.
//! (d) CUDA engine: the same floor gate, prefill and token by token through a small expert cache.
//! `cargo test --release --test phase14_glm -- --include-ignored --nocapture --test-threads=1`

mod common;
use common::{glm_path, golden};
use eomoe::qwen3moe::Engine;
use eomoe::{glm, gguf::Gguf, gpu::GpuModel, template::ChatTemplate, tokenizer::Tokenizer};
use serde_json::json;

#[test]
#[ignore = "needs the GLM-4.7-Flash model file"]
fn tokenize_matches_hf() {
    let tok = Tokenizer::from_gguf(&Gguf::open(glm_path()).unwrap()).unwrap();
    let mut bad = vec![];
    for case in golden("tokenize_glm.json").as_array().unwrap() {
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
#[ignore = "needs the GLM-4.7-Flash model file"]
fn template_matches_jinja() {
    let tpl = ChatTemplate::from_gguf(&Gguf::open(glm_path()).unwrap()).unwrap();
    for case in golden("template_deepseek2.json").as_array().unwrap() {
        let got = tpl.render(&case["request"]);
        match case["prompt"].as_str() {
            Some(want) => assert_eq!(got.unwrap(), want, "request: {}", case["request"]),
            None => assert!(got.is_err(), "template error {} expected, got {got:?}", case["error"]),
        }
    }
}

/// Greedy chat answers through the real tokenizer + template (thinking off): a short question and
/// a fact stated ~250 tokens before the question.
fn answers(m: &mut impl Engine) {
    let g = Gguf::open(glm_path()).unwrap();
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
    let eog = ["<|endoftext|>", "<|user|>", "<|observation|>"].map(|s| tok.token_id(s).unwrap());
    for (q, want) in cases {
        let req = json!({"messages": [{"role": "user", "content": q}], "chat_template_kwargs": {"enable_thinking": false}});
        let ids = tok.encode(&tpl.render(&req).unwrap(), true);
        m.reset();
        let mut logits = m.forward_last(&ids);
        let mut out = vec![];
        for _ in 0..32 {
            let t = (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).unwrap() as u32;
            if eog.contains(&t) {
                break;
            }
            out.push(t);
            logits = m.forward_last(&[t]);
        }
        let text = tok.decode(&out);
        println!("{} prompt tokens -> {text:?}", ids.len());
        assert!(text.contains(want), "expected {want:?} in {text:?}");
    }
}

/// (c) coherence through the real tokenizer + template.
#[test]
#[ignore = "needs the GLM-4.7-Flash model file (CPU, minutes)"]
fn cpu_reference_answers() {
    answers(&mut glm::CpuModel::new(Gguf::open(glm_path()).unwrap()).unwrap());
}

/// (c) gate: teacher-forced vs llama.cpp greedy_glm.json, within llama.cpp's own floor.
#[test]
#[ignore = "needs the GLM-4.7-Flash model file (CPU, minutes)"]
fn cpu_reference_matches_oracle() {
    let mut m = glm::CpuModel::new(Gguf::open(glm_path()).unwrap()).unwrap();
    common::greedy_floor_gate(&mut m, "greedy_glm.json", common::GLM_TIE, common::GLM_FLOOR_MEAN);
}

/// (d) CUDA engine, prefill (staged expert waves).
#[test]
#[ignore = "needs the GLM-4.7-Flash model file and a CUDA GPU"]
fn gpu_matches_oracle() {
    let mut m = GpuModel::new(Gguf::open(glm_path()).unwrap(), 4096).unwrap();
    common::greedy_floor_gate(&mut m, "greedy_glm.json", common::GLM_TIE, common::GLM_FLOOR_MEAN);
}

/// (d) CUDA engine token by token through a small expert cache (cache fills, prefetch, hybrid
/// CPU experts).
#[test]
#[ignore = "needs the GLM-4.7-Flash model file and a CUDA GPU"]
fn gpu_decode_matches_oracle() {
    let m = GpuModel::with_cache(Gguf::open(glm_path()).unwrap(), 4096, 1000).unwrap();
    common::greedy_floor_gate(&mut common::Decode(m), "greedy_glm.json", common::GLM_TIE, common::GLM_FLOOR_MEAN);
}

/// (d) long prefill (the GPU's prefill attention path, past the oracle's short prompts) vs the
/// CPU reference: |dlogprob| over the CPU's top 5 at every position of 1100 tokens + 16 more.
#[test]
#[ignore = "needs the GLM-4.7-Flash model file and a CUDA GPU (CPU reference, minutes)"]
fn gpu_long_prefill_matches_cpu_reference() {
    const N: usize = 1100;
    const FOLLOW: usize = 16;
    let all = Tokenizer::from_gguf(&Gguf::open(glm_path()).unwrap())
        .unwrap()
        .encode(&std::fs::read_to_string("tests/golden/long_prompt.txt").unwrap(), false);
    let parts = [&all[..N], &all[N..N + FOLLOW]];
    // CPU first and dropped before the GPU engine maps the file again.
    let cpu: Vec<Vec<f32>> = {
        let mut c = glm::CpuModel::new(Gguf::open(glm_path()).unwrap()).unwrap();
        parts.iter().map(|t| c.forward(t)).collect()
    };
    let mut m = GpuModel::new(Gguf::open(glm_path()).unwrap(), 4096).unwrap();
    let nv = m.n_vocab();
    let mut d = vec![];
    for (toks, ca) in parts.iter().zip(&cpu) {
        for (ra, rb) in ca.chunks_exact(nv).zip(m.forward(toks).chunks_exact(nv)) {
            let (la, lb) = (common::log_softmax(ra), common::log_softmax(rb));
            let mut idx: Vec<usize> = (0..nv).collect();
            idx.select_nth_unstable_by(4, |x, y| la[*y].total_cmp(&la[*x]));
            d.extend(idx[..5].iter().map(|&i| (la[i] - lb[i]).abs()));
        }
    }
    d.sort_by(f32::total_cmp);
    let (p50, p99, mean) = (d[d.len() / 2], d[d.len() * 99 / 100], d.iter().sum::<f32>() / d.len() as f32);
    println!("GLM long prefill GPU vs CPU: p50 {p50:.5}, p99 {p99:.4}, mean {mean:.5}, max {:.4}", d[d.len() - 1]);
    // GLM's 47 layers amplify rounding: reordering one 4-term f32 sum in the attention moves the
    // mean 0.032 -> 0.039. Measured across scalar / tensor-core attention and matvec / GEMM
    // absorption: p50 0.004-0.008, p99 0.34-0.71, mean 0.021-0.047. The bounds sit over that
    // band; the oracle gates above judge precision, this one catches long-context bugs.
    assert!(p50 <= 0.015 && p99 <= 1.0 && mean <= 0.07, "p50 {p50}, p99 {p99}, mean {mean}");
}

/// Prompt-lookup drafting: verify of 8 rows (a server step) / accept(2) matches plain decode;
/// no expert slots, so every run takes the same CPU expert path.
#[test]
#[ignore = "needs the GLM-4.7-Flash model file and a CUDA GPU"]
fn gpu_accept_matches_plain_decode() {
    let mut m = GpuModel::with_cache(Gguf::open(glm_path()).unwrap(), 4096, 0).unwrap();
    common::accept_matches_plain(&mut m, "greedy_glm.json", 6, 0.01);
}
