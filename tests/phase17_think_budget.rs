//! Reasoning budget (`--reasoning-budget`, llama.cpp's name): after N thinking tokens the server
//! writes Qwen's early-exit sentence and `</think>`, so the reply moves on to its answer. A
//! Qwen3.6 think ran into Claude Code's 32K max_tokens in the 2026-11-29 soak.
//!
//! The engine is a stub that always emits token 0 ("!"); tokenizer and template come from the
//! Qwen3.6 file, whose prompts end inside `<think>\n`.
//! `cargo test --release --test phase17_think_budget -- --include-ignored`

mod common;
use common::qwen36_path;
use eomoe::qwen3moe::Engine;
use eomoe::{gguf::Gguf, server, template::ChatTemplate, tokenizer::Tokenizer};
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::TcpStream;

struct Bang;
impl Engine for Bang {
    fn n_vocab(&self) -> usize {
        1
    }
    fn n_ctx(&self) -> usize {
        4096
    }
    fn truncate(&mut self, _: usize) {}
    fn forward(&mut self, t: &[u32]) -> Vec<f32> {
        vec![0.0; t.len()]
    }
}

fn post(port: u16, body: &str) -> Value {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    write!(s, "POST /v1/chat/completions HTTP/1.0\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).ok();
    let mut r = String::new();
    s.read_to_string(&mut r).unwrap();
    serde_json::from_str(r.split_once("\r\n\r\n").unwrap().1).unwrap()
}

#[test]
#[ignore = "needs model file"]
fn reasoning_budget_closes_the_thought() {
    let g = Gguf::open(qwen36_path()).unwrap();
    let (tok, tpl) = (Tokenizer::from_gguf(&g).unwrap(), ChatTemplate::from_gguf(&g).unwrap());
    let limits = server::Limits { think_budget: Some(5), ..Default::default() };
    let app = server::App::new(tok, tpl, "local-code".into(), Value::Null, 0, limits, || Ok(Bang)).unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            listener.set_nonblocking(true).unwrap();
            let l = tokio::net::TcpListener::from_std(listener).unwrap();
            axum::serve(l, server::router(app, vec![])).await.unwrap();
        })
    });

    let r = post(port, &json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 60}).to_string());
    let m = &r["choices"][0]["message"];
    let (think, text) = (m["reasoning_content"].as_str().unwrap_or(""), m["content"].as_str().unwrap_or(""));
    assert!(think.starts_with("!!!!!\n\nConsidering the limited time"), "{r}");
    assert!(!think.contains("</think>") && text.trim_start().starts_with('!'), "{r}");
}
