//! Shared gate helpers for the golden tests (`mod common;`).
#![allow(dead_code)]

use eomoe::qwen3moe::Engine;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::process::{Child, Command, Stdio};

pub fn model_path() -> String {
    std::env::var("EOMOE_TEST_MODEL").unwrap_or_else(|_| {
        format!(
            "{}/.local/share/local-code-llm/models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
            std::env::var("HOME").unwrap()
        )
    })
}

/// gpt-oss-20b MXFP4 (ggml-org/gpt-oss-20b-GGUF rev 41e8a94d, sha256 27cd6c43...).
pub fn gptoss_path() -> String {
    std::env::var("EOMOE_TEST_GPTOSS").unwrap_or_else(|_| format!("{}/.local/share/eomoe/models/gpt-oss-20b-MXFP4.gguf", std::env::var("HOME").unwrap()))
}

pub fn glm_path() -> String {
    std::env::var("EOMOE_TEST_GLM").unwrap_or_else(|_| format!("{}/.local/share/eomoe/models/GLM-4.7-Flash-Q4_K.gguf", std::env::var("HOME").unwrap()))
}

pub fn qwen36_path() -> String {
    std::env::var("EOMOE_TEST_QWEN36").unwrap_or_else(|_| format!("{}/.local/share/eomoe/models/Qwen3.6-35B-A3B-Q4_K_M.gguf", std::env::var("HOME").unwrap()))
}

pub fn qwen4_path() -> String {
    std::env::var("EOMOE_TEST_QWEN4").unwrap_or_else(|_| {
        format!("{}/.local/share/eomoe/models/Qwen4-35B-A3B-Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", std::env::var("HOME").unwrap())
    })
}

pub fn golden(name: &str) -> serde_json::Value {
    let p = format!("{}/tests/golden/{name}", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

/// Near-tie: oracle top-1/top-2 gap below this exempts the top-1 check.
pub const TIE: f32 = 0.05;
/// llama.cpp's own CPU backend vs its CUDA greedy.json: mean |dlogprob| over the oracle's
/// top-5 (tools/measure_backend_floor.py, 2026-11-25). Activation quantization (Q8_K/q8_1)
/// makes a tighter per-token tolerance unreachable even for llama.cpp across backends.
pub const FLOOR_MEAN: f64 = 0.2414;
/// gpt-oss-20b: llama.cpp with flash attention off, teacher-forced, vs its own greedy_gpt-oss.json
/// (tools/capture_floor_gptoss.py, 2026-11-27): top-1 flips at golden margins up to 0.375 (4/160),
/// mean |dlogprob| 0.2588. gpt-oss's flatter distributions make near-ties wider than qwen's.
pub const GPTOSS_TIE: f32 = 0.4;
pub const GPTOSS_FLOOR_MEAN: f64 = 0.2588;
/// GLM-4.7-Flash: same measurement vs greedy_glm.json (2026-11-27): top-1 flips at a golden
/// margin of 0.061 (1/102), mean |dlogprob| 0.1795.
pub const GLM_TIE: f32 = 0.1;
pub const GLM_FLOOR_MEAN: f64 = 0.1795;

/// Qwen3.6-35B-A3B (tests/golden/greedy_qwen36.json, 109 steps): llama.cpp's control replay gives
/// 0/109 flips, mean 0.0576; its `-fa off` backend floor 0/109 flips, mean |dlogprob| 0.1453.
pub const QWEN36_TIE: f32 = 0.1;
pub const QWEN36_FLOOR_MEAN: f64 = 0.1453;

/// Qwen4-35B-A3B (tests/golden/greedy_qwen4.json, 109 steps): llama.cpp's own `-fa off` floor
/// (GPU, experts and the engram table on the CPU; tools/measure_backend_floor.py) is 2/109
/// top-1 flips, top-5 set differs on 53 steps, mean |dlogprob| 0.4531, max 4.18: a noisy model.
pub const QWEN4_TIE: f32 = 0.1;
pub const QWEN4_FLOOR_MEAN: f64 = 0.4531;
/// greedy_qwen4_long.json (3258-token prompt, past QSA's 2051-token dense limit): the same `-fa off`
/// floor is 2/32 top-1 flips (steps 1 and 14, oracle margins 0.43 and 0.55, so ties up to 0.6),
/// top-5 set differs on 7 steps, mean 0.2619, max 1.12.
pub const QWEN4_LONG_TIE: f32 = 0.6;
pub const QWEN4_LONG_FLOOR_MEAN: f64 = 0.2619;

/// Qwen3.8-Flash-Next UD-IQ2_XS (greedy_flash_next.json, 128 steps): llama.cpp's own `-fa off` floor
/// (db7654f, GPU, experts and the engram table on the CPU) is 0/128 flips, top-5 set differs on 22
/// steps, mean |dlogprob| 0.1302, max 0.90: far quieter than Qwen4-35B-A3B (0.4531).
/// Both sides of that floor round activations to int8 (q8_1) before every quantized matmul; eomoe's
/// CPU reference and GPU engine keep f32/f16 activations and land at 0.1704 (0 flips, per-layer
/// hidden sums tracking llama-eval-callback through layer 46). Emulating the int8 rounding in the CPU
/// reference moves it to 0.1520, so the residual is precision on an IQ2 model, not math:
/// the gates allow FLASH_NEXT_PRECISION x the floor.
pub const FLASH_NEXT_PRECISION: f64 = 1.4;
pub const FLASH_NEXT_TIE: f32 = 0.1;
pub const FLASH_NEXT_FLOOR_MEAN: f64 = 0.1302;
/// greedy_flash_next_long.json (3258 tokens, past the QSA dense limit): 1/32 flips (step 20, oracle
/// margin 0.036), top-5 set differs on 8 steps, mean 0.1651, max 1.77; eomoe GPU 0.2023, CPU 0.2123, both 0/32 flips, so x 1.35 (same precision gap).
pub const FLASH_NEXT_LONG_TIE: f32 = 0.1;
pub const FLASH_NEXT_LONG_FLOOR_MEAN: f64 = 0.1651;
pub const FLASH_NEXT_LONG_PRECISION: f64 = 1.35;

/// Qwen3-Coder-Next (tests/golden/greedy_coder-next.json, 110 steps): llama.cpp's `-fa off` backend
/// floor (GPU, `-cmoe -nr`) 0/110 flips, top-5 set differs on 27 steps, mean |dlogprob| 0.2137.
pub const CODER_NEXT_FLOOR_MEAN: f64 = 0.2137;

/// Qwen3.8-27B (tests/golden/greedy_qwen38.json, 109 steps): llama.cpp's `-fa off` backend floor
/// (GPU, dense FFNs on the CPU) 1/109 flips, top-5 set differs on 11 steps, mean |dlogprob| 0.0927.
/// Its one flip (case 4 step 1, golden margin 0.1012) is the same step and token as eomoe's, so the
/// tie sits above it (as GLM_TIE does).
pub const QWEN38_TIE: f32 = 0.12;
pub const QWEN38_FLOOR_MEAN: f64 = 0.0927;

/// Ternary-Bonsai-2.5-27B Q2_0 (tests/golden/greedy_bonsai.json, 78 steps): llama.cpp's `-fa off`
/// floor (GPU, FFNs on the CPU) 0/78 flips, top-5 set differs on 3 steps, mean |dlogprob| 0.0197.
pub const BONSAI_TIE: f32 = 0.1;
pub const BONSAI_FLOOR_MEAN: f64 = 0.0197;

/// Nemotron 3.5 Bolt (tests/golden/greedy_bolt.json, 109 steps): llama.cpp's `-fa off` floor
/// (GPU, experts on the CPU) 2/109 flips, top-5 set differs on 20 steps, mean |dlogprob| 0.1494.
pub const BOLT_TIE: f32 = 0.1;
pub const BOLT_FLOOR_MEAN: f64 = 0.1494;

/// gemma-4-26B-A4B-it Q4_0 (tests/golden/greedy_gemma4.json, 109 steps, every prompt starting
/// with <bos>): llama.cpp's `-fa off` backend floor (GPU, `-ot exps=CPU`) 2/109 flips, top-5 set
/// differs on 25 steps, mean |dlogprob| 0.2366.
pub const GEMMA4_TIE: f32 = 0.1;
pub const GEMMA4_FLOOR_MEAN: f64 = 0.2366;
/// greedy_gemma4_long.json (3552-token chat, past the 1024 window): fa-off floor 0/32 flips, mean 0.1902.
pub const GEMMA4_LONG_FLOOR_MEAN: f64 = 0.1902;
/// llama.cpp moves this case's logprobs by up to 0.95 against itself (fa on vs off): step 25's
/// 0.29 margin (18710 vs 2455) is a tie at that noise.
pub const GEMMA4_LONG_TIE: f32 = 0.3;

/// Gemma 4 31B Q4_K_M (dense gemma4; tests/golden/greedy_gemma4_31b.json, 108 steps, f16 KV). An
/// 8 GB card only fits it with q8_0 KV, so the floor is llama.cpp's own q8_0 KV run (GPU, `-fa on
/// -ctk q8_0 -ctv q8_0 -ot ffn_(gate|up|down)=CPU`): 2/108 flips (oracle gaps 0.21 and 0.26, hence
/// the tie), top-5 set differs on 42 steps, mean |dlogprob| 0.2651, worst 4.61. Its f16 `-fa off`
/// floor is 0.2126.
pub const GEMMA4_31B_TIE: f32 = 0.3;
pub const GEMMA4_31B_FLOOR_MEAN: f64 = 0.2651;

/// Recursive Flint 1.1 Q4_K_M (tests/golden/greedy_flint.json, 160 steps): llama.cpp's `-fa off`
/// floor (GPU, `-ot exps=CPU`, top 200) 6/160 flips, mean |dlogprob| 0.3056. The model is chaotic
/// at its decision points: llama.cpp flips its own top-1 at golden margins up to 1.144, and fa-off
/// drops golden top-5 ids out of its top 100 (case 4 step 15), as eomoe does, so the tie sits
/// above that margin.
pub const FLINT_TIE: f32 = 1.2;
pub const FLINT_FLOOR_MEAN: f64 = 0.3056;
/// greedy_flint_long.json (2919-token chat, the 513 window wraps 5x): fa-off floor 0/32, mean 0.1477.
pub const FLINT_LONG_FLOOR_MEAN: f64 = 0.1477;

/// Ling-3.0-flash IQ2_M (greedy_ling.json, 128 steps): llama.cpp's `-fa off` floor (GPU,
/// `-ot exps=CPU`) 5/128 flips, top-5 set differs on 23 steps, mean |dlogprob| 0.1812, max 2.21.
/// greedy_ling_long.json (3996-token chat): 1/32 flips, mean 0.1764, max 0.96.
/// eomoe's CPU reference (f32 activations vs llama.cpp's q8_1) lands at 0.1982 with one flip at a
/// golden margin of 0.177 (case 0 step 2, " is" vs " asks"): a tie at this floor's noise, and the
/// same IQ2 precision gap as FLASH_NEXT_PRECISION.
pub const LING_TIE: f32 = 0.2;
pub const LING_FLOOR_MEAN: f64 = 0.1812;
pub const LING_LONG_FLOOR_MEAN: f64 = 0.1764;
pub const LING_PRECISION: f64 = 1.15;
/// The long case: CPU reference 0/32 flips, mean 0.2112 (x 1.20, inside FLASH_NEXT_LONG_PRECISION's gap).
pub const LING_LONG_PRECISION: f64 = 1.25;

pub fn log_softmax(l: &[f32]) -> Vec<f32> {
    let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let lse = m + l.iter().map(|x| ((x - m) as f64).exp()).sum::<f64>().ln() as f32;
    l.iter().map(|x| x - lse).collect()
}

/// verify([a, b, x...]) / accept(2) leaves the sequence as if a and b were decoded one by one:
/// the verify row of b and the decode step after the accept both match a plain run (top-5
/// |dlogprob| <= `tol`). `drafts` wrong tokens follow a and b (a server step verifies up to
/// SPEC_ROWS = 8). Long prompts' prefill is not bit-reproducible on the expert hybrid (plain
/// decode differs from itself by up to 0.4 there), so only cases where a second plain run
/// reproduces the first within 0.005 are judged; at least one must be.
pub fn accept_matches_plain(m: &mut impl Engine, file: &str, drafts: usize, tol: f32) {
    let nv = m.n_vocab();
    let top = |l: &[f32]| (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap() as u32;
    let dtop5 = |want: &[f32], got: &[f32]| {
        let (w, g) = (log_softmax(want), log_softmax(got));
        let mut ids: Vec<usize> = (0..w.len()).collect();
        ids.sort_by(|&a, &b| w[b].total_cmp(&w[a]));
        ids[..5].iter().map(|&i| (w[i] - g[i]).abs()).fold(0.0f32, f32::max)
    };
    let (mut worst, mut judged) = (0.0f32, 0);
    for case in golden(file).as_array().unwrap() {
        let prompt: Vec<u32> = serde_json::from_value(case["prompt_tokens"].clone()).unwrap();
        // Plain: decode a, b, c one at a time.
        m.reset();
        let a = top(&m.forward_last(&prompt));
        let b = top(&m.forward_last(&[a]));
        let after_b = m.forward_last(&[b]);
        let c = top(&after_b);
        let after_c = m.forward_last(&[c]);
        // Spec: verify [a, b, wrong...], accept a and b, decode c.
        m.reset();
        m.forward_last(&prompt);
        let mut toks = vec![a, b];
        toks.extend((1..=drafts as u32).map(|i| (c + i) % nv as u32));
        let lg = m.verify(&toks);
        m.accept(2);
        let d = dtop5(&after_b, &lg[nv..2 * nv]).max(dtop5(&after_c, &m.forward_last(&[c])));
        // Plain again: how far this case reproduces at all.
        m.reset();
        m.forward_last(&prompt);
        m.forward_last(&[a]);
        let noise = dtop5(&after_b, &m.forward_last(&[b])).max(dtop5(&after_c, &m.forward_last(&[c])));
        eprintln!("accept: prompt {:5}  spec {d:.5}  plain again {noise:.5}", prompt.len());
        if noise <= 0.005 {
            worst = worst.max(d);
            judged += 1;
        }
    }
    assert!(judged > 0, "no case reproduces under plain decode");
    assert!(worst <= tol, "accept vs plain decode: top-5 |dlogprob| {worst} > {tol}");
}

/// Teacher-forced: feed prompt + the oracle's own greedy tokens in one pass and compare
/// every step with the oracle (so one divergence can't derail the rest).
/// Gate: top-1 equal on every non-tie step; mean |dlogprob| <= llama.cpp's backend floor.
pub fn greedy_floor_gate(m: &mut impl Engine, file: &str, tie: f32, floor: f64) {
    let mut failures = vec![];
    let (mut worst, mut dsum, mut dn, mut top5_diff, mut steps) = (0f32, 0f64, 0u32, 0u32, 0u32);
    for (ci, case) in golden(file).as_array().unwrap().iter().enumerate() {
        let prompt: Vec<u32> = serde_json::from_value(case["prompt_tokens"].clone()).unwrap();
        let gen: Vec<u32> = serde_json::from_value(case["tokens"].clone()).unwrap();
        let mut seq = prompt.clone();
        seq.extend_from_slice(&gen[..gen.len() - 1]);

        m.reset();
        let t0 = std::time::Instant::now();
        let logits = m.forward(&seq);
        let el = t0.elapsed().as_secs_f32();
        let nv = m.n_vocab();
        let mut case_worst = 0f32;
        for (k, step) in case["probs"].as_array().unwrap().iter().enumerate() {
            let lp = log_softmax(&logits[(prompt.len() - 1 + k) * nv..][..nv]);
            let top: Vec<(u32, f32)> = step["top_logprobs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| (e["id"].as_u64().unwrap() as u32, e["logprob"].as_f64().unwrap() as f32))
                .collect();
            let mut ours: Vec<u32> = (0..nv as u32).collect();
            ours.select_nth_unstable_by(4, |a, b| lp[*b as usize].total_cmp(&lp[*a as usize]));
            ours.truncate(5);
            ours.sort_by(|a, b| lp[*b as usize].total_cmp(&lp[*a as usize]));

            steps += 1;
            if ours[0] != top[0].0 && top[0].1 - top[1].1 >= tie {
                failures.push(format!("case {ci} step {k}: top1 {} vs oracle {}", ours[0], top[0].0));
            }
            for &(id, olp) in &top {
                let d = (lp[id as usize] - olp).abs();
                case_worst = case_worst.max(d);
                dsum += d as f64;
                dn += 1;
            }
            let mut b: Vec<u32> = top.iter().map(|t| t.0).collect();
            ours.sort();
            b.sort();
            top5_diff += (ours != b) as u32;
        }
        worst = worst.max(case_worst);
        println!(
            "case {ci}: {} tokens in {el:.1}s ({:.1} tok/s), max |dlogprob| {case_worst:.4}",
            seq.len(),
            seq.len() as f32 / el
        );
    }
    let mean = dsum / dn as f64;
    println!(
        "top1 fails {}/{steps}, mean |dlogprob| {mean:.4} (floor {floor}), max {worst:.4}, top5 set differs on {top5_diff} steps",
        failures.len()
    );
    if mean.is_nan() || mean > floor {
        failures.push(format!("mean |dlogprob| {mean:.4} > llama.cpp backend floor {floor}"));
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

pub struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        self.0.kill().ok();
        self.0.wait().ok();
    }
}

/// `eomoe serve` on `port`, returned once it is listening; killed on drop.
pub fn start(port: u16) -> Server {
    start_with(port, &[])
}

/// `eomoe serve` on `port` with extra flags.
pub fn start_with(port: u16, extra: &[&str]) -> Server {
    let mut c = Command::new(env!("CARGO_BIN_EXE_eomoe"))
        .args(["serve", "--port", &port.to_string()])
        .args(extra)
        .env("RUST_LOG", "info")
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let err = c.stderr.take().unwrap();
    let s = Server(c);
    for l in BufReader::new(err).lines() {
        let l = l.unwrap();
        eprintln!("{l}");
        if l.contains("listening on") {
            return s;
        }
    }
    panic!("server exited before listening");
}

/// (status, body) over HTTP/1.0, so the body is close-delimited.
pub fn http(port: u16, method: &str, path: &str, body: Option<&Value>) -> (u16, String) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let b = body.map(Value::to_string).unwrap_or_default();
    write!(s, "{method} {path} HTTP/1.0\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{b}", b.len()).unwrap();
    let mut r = String::new();
    s.read_to_string(&mut r).unwrap();
    let (head, body) = r.split_once("\r\n\r\n").unwrap();
    (head[9..12].parse().unwrap(), body.to_owned())
}

/// SSE events as (event line, data JSON).
pub fn events(body: &str) -> Vec<(Option<String>, Value)> {
    let mut out = vec![];
    let mut name = None;
    for l in body.lines() {
        if let Some(n) = l.strip_prefix("event: ") {
            name = Some(n.to_owned());
        } else if let Some(d) = l.strip_prefix("data: ") {
            out.push((name.take(), if d == "[DONE]" { json!("[DONE]") } else { serde_json::from_str(d).unwrap() }));
        }
    }
    out
}


/// Runs `forward` one token at a time, so the floor gate checks the decode path.
pub struct Decode<E>(pub E);
impl<E: Engine> Engine for Decode<E> {
    fn n_vocab(&self) -> usize {
        self.0.n_vocab()
    }
    fn n_ctx(&self) -> usize {
        self.0.n_ctx()
    }
    fn truncate(&mut self, n_past: usize) {
        self.0.truncate(n_past)
    }
    fn forward(&mut self, tokens: &[u32]) -> Vec<f32> {
        tokens.iter().flat_map(|&t| self.0.forward_last(&[t])).collect()
    }
}

/// Minimal GGUF v3 writer: string/u16/f32 metadata, F32 tensors (dims innermost first), 32-byte alignment.
pub fn write_gguf(path: &Path, kv: &[(&str, Kv)], tensors: &[(&str, &[u64], &[f32])]) {
    let mut b = b"GGUF".to_vec();
    let s = |b: &mut Vec<u8>, x: &str| {
        b.extend((x.len() as u64).to_le_bytes());
        b.extend(x.as_bytes());
    };
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend((kv.len() as u64).to_le_bytes());
    for (k, v) in kv {
        s(&mut b, k);
        match v {
            Kv::Str(x) => {
                b.extend(8u32.to_le_bytes());
                s(&mut b, x);
            }
            Kv::U16(x) => {
                b.extend(2u32.to_le_bytes());
                b.extend(x.to_le_bytes());
            }
            Kv::F32(x) => {
                b.extend(6u32.to_le_bytes());
                b.extend(x.to_le_bytes());
            }
        }
    }
    let mut off = 0u64;
    for (name, dims, d) in tensors {
        s(&mut b, name);
        b.extend((dims.len() as u32).to_le_bytes());
        dims.iter().for_each(|x| b.extend(x.to_le_bytes()));
        b.extend(0u32.to_le_bytes());
        b.extend(off.to_le_bytes());
        off += (d.len() * 4).div_ceil(32) as u64 * 32;
    }
    for (_, _, d) in tensors {
        b.resize(b.len().div_ceil(32) * 32, 0);
        d.iter().for_each(|x| b.extend(x.to_le_bytes()));
    }
    std::fs::write(path, b).unwrap();
}

#[derive(Clone, Copy)]
pub enum Kv {
    Str(&'static str),
    U16(u16),
    F32(f32),
}

/// Nemotron 3 Nano 30B-A3B Q4_K_M (tests/golden/greedy_nano.json, 109 steps): llama.cpp's
/// `-fa off` floor (GPU, experts on the CPU) 1/109 flips, top-5 set differs on 21 steps, mean
/// |dlogprob| 0.1312, worst 9.31 (the flip).
pub const NANO_TIE: f32 = 0.1;
pub const NANO_FLOOR_MEAN: f64 = 0.1312;

/// Muse Glimmer 1.5 30B: llama.cpp `-fa off` vs the golden, 0/160 flips, top-5 differs on 29
/// steps, mean |dlogprob| 0.0861, worst 1.77 (tools/measure_backend_floor.py).
pub const GLIMMER_TIE: f32 = 0.1;
pub const GLIMMER_FLOOR_MEAN: f64 = 0.0861;

/// Qwen3-14B Q4_K_M (tests/golden/greedy_qwen3_14b.json, 111 steps): llama.cpp `-fa off` vs the
/// golden, 1/111 flips (golden margin 0.011), mean |dlogprob| 0.0910, worst 1.52 (half the FFNs
/// on the GPU: 0.0926). Both llama.cpp runs quantize activations to 8 bits; eomoe's f32 GPU and
/// its f32 CPU reference both land at 0.102-0.109 and both flip case 1 step 21 (golden margin
/// 0.234), so the tie is 0.25 and the gates bound the mean at 1.25-1.3x (as Qwen4's).
pub const QWEN3_14B_TIE: f32 = 0.25;
pub const QWEN3_14B_FLOOR_MEAN: f64 = 0.0910;
