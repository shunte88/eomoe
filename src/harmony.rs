//! gpt-oss Harmony output (llama.cpp common/parsers/gpt-oss.cpp): messages after the generation
//! prompt's `<|start|>assistant`, each `HEADER<|message|>BODY<|end|><|start|>assistant`. The
//! analysis channel is reasoning, final and commentary are content, and a `to=functions.NAME`
//! recipient makes the body a tool call's JSON arguments (ended by `<|call|>`, an EOG token).
//! Muse Glimmer writes the same shape with recipients for channels: `to=self` reasoning, `to=user`
//! the answer, each message ended by `<|eom|>`; a declared tool's name as recipient makes the body
//! an `<atem:function_calls>` block (llama.cpp common/parsers/muse-glimmer.cpp), several calls
//! joined by `<|eom|>`.

use crate::toolcall::{self, ToolCall};

#[derive(Debug, PartialEq)]
enum Kind {
    Reasoning,
    Content,
    Call(String),
    Drop,
}

/// Streams reasoning and content as they are generated, keeping a tool call for `finish`.
pub struct Harmony {
    held: String,
    /// None: in a header.
    kind: Option<Kind>,
    /// The request's tools (JSON array; null when none).
    tools: serde_json::Value,
    /// Finished calls (Glimmer: a call ended by `<|eom|>` before the next).
    calls: Vec<ToolCall>,
}

const ENDS: [&str; 2] = ["<|end|>", "<|eom|>"];

impl Harmony {
    pub fn new(tools: &serde_json::Value) -> Self {
        Self { held: String::new(), kind: None, tools: tools.clone(), calls: vec![] }
    }

    /// Feed generated text; returns (reasoning, content) safe to stream now.
    pub fn push(&mut self, delta: &str) -> (String, String) {
        self.held.push_str(delta);
        let (mut r, mut c) = (String::new(), String::new());
        loop {
            match &self.kind {
                None => {
                    let Some(p) = self.held.find("<|message|>") else { break };
                    self.kind = Some(self.header(&self.held[..p]));
                    self.held.drain(..p + "<|message|>".len());
                }
                Some(Kind::Call(name)) => {
                    let Some(p) = ENDS.iter().filter_map(|e| self.held.find(e)).min() else { break };
                    let body = self.held[..p].to_owned();
                    self.held.drain(..p + 7); // both end markers are 7 bytes
                    let calls = self.call(name, &body);
                    self.calls.extend(calls);
                    self.kind = None;
                }
                Some(k) => {
                    let (end, cut) = match ENDS.iter().filter_map(|e| self.held.find(e)).min() {
                        Some(p) => (true, p),
                        // Hold back a suffix that could still grow into an end marker.
                        None => (false, self.held.len() - ENDS.iter().flat_map(|e| (1..e.len()).filter(|&n| self.held.ends_with(&e[..n]))).max().unwrap_or(0)),
                    };
                    match k {
                        Kind::Reasoning => r.push_str(&self.held[..cut]),
                        Kind::Content => c.push_str(&self.held[..cut]),
                        _ => {}
                    }
                    self.held.drain(..cut);
                    if !end {
                        break;
                    }
                    self.held.drain(..7); // both end markers are 7 bytes
                    self.kind = None;
                }
            }
        }
        (r, c)
    }

    /// End of generation: (reasoning, content) still held, and the tool call if any.
    pub fn finish(mut self) -> (String, String, Vec<ToolCall>) {
        let held = std::mem::take(&mut self.held);
        match &self.kind {
            Some(Kind::Reasoning) => (held, String::new(), self.calls),
            Some(Kind::Content) => (String::new(), held, self.calls),
            Some(Kind::Call(name)) => {
                let last = self.call(name, &held);
                self.calls.extend(last);
                (String::new(), String::new(), self.calls)
            }
            _ => (String::new(), String::new(), self.calls),
        }
    }

    /// A call's body: gpt-oss JSON arguments, or Glimmer's `<atem:function_calls>` block.
    fn call(&self, name: &str, body: &str) -> Vec<ToolCall> {
        if body.trim_start().starts_with("<atem:") {
            toolcall::parse_atem(body, &self.tools)
        } else {
            vec![ToolCall { name: name.to_owned(), arguments: body.trim_end().to_owned() }]
        }
    }

    /// `[<|start|>assistant][ to=R]<|channel|>CHANNEL[ to=R][ <|constrain|>json]`; a stray
    /// `<|channel|>commentary` before the real channel is skipped (the last channel wins).
    fn header(&self, h: &str) -> Kind {
        let word = |s: &str| s.split(|c: char| c.is_whitespace() || c == '<').next().unwrap_or("").to_owned();
        if let Some(p) = h.find("to=") {
            let to = word(&h[p + 3..]);
            let has = !self.tools.as_array().is_none_or(|t| t.is_empty());
            return match (to.as_str(), to.strip_prefix("functions.")) {
                ("self", _) => Kind::Reasoning,
                ("user", _) => Kind::Content,
                (_, Some(name)) if has => Kind::Call(name.to_owned()),
                (name, None) if toolcall::declared(&self.tools, name) => Kind::Call(name.to_owned()),
                _ => Kind::Drop,
            };
        }
        match h.rfind("<|channel|>").map(|p| word(&h[p + "<|channel|>".len()..])).as_deref() {
            Some("analysis") => Kind::Reasoning,
            Some("final" | "commentary") => Kind::Content,
            _ => Kind::Drop,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// (reasoning, content, calls) from `out` streamed a char at a time.
    fn run(out: &str, tools: bool) -> (String, String, Vec<ToolCall>) {
        let tools = if tools {
            serde_json::json!([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}}])
        } else {
            serde_json::Value::Null
        };
        let mut h = Harmony::new(&tools);
        let (mut r, mut c) = (String::new(), String::new());
        for ch in out.chars() {
            let (a, b) = h.push(&ch.to_string());
            r += &a;
            c += &b;
        }
        let (a, b, calls) = h.finish();
        (r + &a, c + &b, calls)
    }

    #[test]
    fn splits_analysis_from_final() {
        // gpt-oss-20b's greedy answer (tests/phase13_gptoss.rs cpu_reference_answers).
        let out = "<|channel|>analysis<|message|>The answer is \"Paris\". Just output that.<|end|><|start|>assistant<|channel|>final<|message|>Paris";
        assert_eq!(run(out, false), ("The answer is \"Paris\". Just output that.".into(), "Paris".into(), vec![]));
    }

    #[test]
    fn glimmer_self_is_reasoning_user_is_content() {
        // Muse Glimmer 1.5's greedy answer (tests/golden/greedy_glimmer.json case 0, shortened).
        let out = " to=self<|message|>What is capital of France? Paris.<|eom|><|start|>assistant to=user<|message|>The capital of France is Paris.";
        assert_eq!(run(out, false), ("What is capital of France? Paris.".into(), "The capital of France is Paris.".into(), vec![]));
    }

    #[test]
    fn tool_call_in_channel_and_in_role() {
        let want = |n: &str| ("Need the weather.".to_owned(), String::new(), vec![ToolCall { name: n.into(), arguments: "{\"city\":\"Paris\"}".into() }]);
        let out = "<|channel|>analysis<|message|>Need the weather.<|end|><|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\":\"Paris\"}";
        assert_eq!(run(out, true), want("get_weather"));
        let out = "<|channel|>analysis<|message|>Need the weather.<|end|><|start|>assistant to=functions.get_weather<|channel|>commentary json<|message|>{\"city\":\"Paris\"}";
        assert_eq!(run(out, true), want("get_weather"));
        // Without tools a call is unsolicited and dropped.
        let out = "<|channel|>analysis<|message|>Need the weather.<|end|><|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\":\"Paris\"}";
        assert_eq!(run(out, false), ("Need the weather.".into(), String::new(), vec![]));
    }

    #[test]
    fn glimmer_atem_calls() {
        let call = |a: &str| ToolCall { name: "get_weather".into(), arguments: a.into() };
        let atem = |city: &str| format!("<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">{city}</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>");
        let out = format!(" to=self<|message|>Need the weather.<|eom|>{}<|eom|>{}", atem("Paris"), atem("New York"));
        let want = vec![call("{\"city\":\"Paris\",\"days\":3}"), call("{\"city\":\"New York\",\"days\":3}")];
        assert_eq!(run(&out, true), ("Need the weather.".into(), String::new(), want.clone()));
        // An undeclared recipient is not a call.
        assert_eq!(run(&out, false), ("Need the weather.".into(), String::new(), vec![]));
        // An undeclared invoke name, or an invoke cut off by max_tokens, is not a call.
        let odd = out.replace("invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris", "invoke name=\"get_time\">\n<atem:parameter name=\"city\">Paris");
        assert_eq!(run(&odd, true).2, want[1..]);
        let cut = &out[..out.rfind("</atem:parameter>").unwrap()];
        assert_eq!(run(cut, true).2, want[..1]);
    }

    #[test]
    fn preamble_and_stray_commentary_are_content() {
        let out = "<|channel|>commentary<|message|>Checking.<|end|><|start|>assistant<|channel|>commentary<|channel|>analysis<|message|>Hmm.<|end|><|start|>assistant<|channel|>final<|message|>Done.";
        assert_eq!(run(out, false), ("Hmm.".into(), "Checking.Done.".into(), vec![]));
    }
}
