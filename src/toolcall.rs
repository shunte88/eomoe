//! Qwen3-Coder tool calls in model output:
//! `<tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n</function>\n</tool_call>`,
//! GLM's: `<tool_call>NAME<arg_key>P</arg_key><arg_value>VALUE</arg_value></tool_call>`, and gemma4's:
//! `<|tool_call>call:NAME{key:<|"|>text<|"|>,n:3,list:[...]}<tool_call|>` (llama.cpp common/parsers/gemma4.cpp).
//!
//! `Splitter` streams the text before the first `<tool_call>` and keeps the rest, which `parse`
//! turns into calls with JSON arguments typed by the tool's schema.

/// A call starts at `<tool_call>`, or at a bare `<function=` (Qwen3-Coder sometimes omits the
/// wrapper); up to two newlines before it are not content (llama.cpp qwen3-coder parser).
const STARTS: [&str; 2] = ["<tool_call>", "<function="];
const GEMMA_STARTS: [&str; 1] = ["<|tool_call>"];

/// The model family whose reasoning and tool-call tags the output uses.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Dialect {
    /// `<tool_call>{json}` or Qwen3-Coder `<function=…>` (and `<think>`).
    Qwen,
    /// `<tool_call>NAME<arg_key>…` (and `<think>`).
    Glm,
    /// `<|tool_call>call:NAME{…}<tool_call|>`, reasoning in `<|channel>thought`.
    Gemma,
}

/// A parsed call: arguments is a JSON object as text.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: String,
}

/// Separates streamed content from the tool-call block at its end. Disabled (all content)
/// when the request has no tools.
pub struct Splitter {
    held: String,
    in_calls: bool,
    enabled: bool,
    dialect: Dialect,
}

impl Splitter {
    pub fn new(enabled: bool) -> Self {
        Self { held: String::new(), in_calls: false, enabled, dialect: Dialect::Qwen }
    }

    fn starts(&self) -> &'static [&'static str] {
        match self.dialect {
            Dialect::Qwen => &STARTS,
            Dialect::Glm => &STARTS[..1],
            Dialect::Gemma => &GEMMA_STARTS,
        }
    }

    /// Feed generated text; returns content that is safe to stream now.
    pub fn push(&mut self, delta: &str) -> String {
        self.held.push_str(delta);
        if !self.enabled {
            return std::mem::take(&mut self.held);
        }
        if self.in_calls {
            return String::new();
        }
        if let Some(p) = self.starts().iter().filter_map(|m| self.held.find(m)).min() {
            self.in_calls = true;
            let text = strip_nl(&self.held[..p]).to_owned();
            self.held.drain(..p);
            return text;
        }
        // Hold back a suffix that could still grow into a call start, and the newlines before it.
        let held = &self.held;
        let keep = self
            .starts()
            .iter()
            .flat_map(|m| (1..m.len()).filter(move |&n| held.ends_with(&m[..n])))
            .max()
            .unwrap_or(0);
        let cut = self.held.len() - keep;
        let cut = cut - (self.held[..cut].len() - strip_nl(&self.held[..cut]).len());
        let text = self.held[..cut].to_owned();
        self.held.drain(..cut);
        text
    }

    /// The calls so far, for streaming: each `arguments` is a prefix of what `finish` will return
    /// (Qwen `<function=…>` calls only; other dialects' calls arrive whole at `finish`).
    pub fn partial(&self, tools: &serde_json::Value) -> Vec<ToolCall> {
        match (self.in_calls, self.dialect) {
            (true, Dialect::Qwen) => calls(&self.held, tools, true),
            _ => vec![],
        }
    }

    /// End of generation: (remaining content, tool calls). Text after the calls is dropped.
    pub fn finish(self, tools: &serde_json::Value) -> (String, Vec<ToolCall>) {
        if self.in_calls {
            let calls = match self.dialect {
                Dialect::Qwen => parse(&self.held, tools),
                Dialect::Glm => parse_glm(&self.held, tools),
                Dialect::Gemma => parse_gemma(&self.held),
            };
            if !calls.is_empty() {
                return (String::new(), calls);
            }
        }
        (self.held, vec![])
    }
}

/// GLM / Qwen3.6 output: reasoning up to `</think>` when the prompt opened `<think>`, then content
/// and `<tool_call>` blocks in GLM's tags or Qwen3-Coder's (llama.cpp's auto parser). gemma4: the
/// model opens reasoning itself with `<|channel>thought`, closed by `<channel|>` or a tool call.
pub struct ThinkSplit {
    /// The output so far while it may still open reasoning itself (gemma4 `<|channel>thought`;
    /// `<think>` for every other dialect when the prompt left it closed: Qwen3 opens it itself,
    /// the rest only hold back leading text that could still become the tag).
    lead: Option<String>,
    /// Some: still in reasoning, holding a possible partial end tag.
    think: Option<String>,
    calls: Splitter,
}

/// A tool call ends reasoning too (llama.cpp's qwen4 and auto parsers) and stays in the output.
const THINK_END: [&str; 2] = ["</think>", "<tool_call>"];
const GEMMA_THINK: &str = "<|channel>thought";
/// The tool call ends gemma4's reasoning and stays in the output.
const GEMMA_THINK_END: [&str; 2] = ["<channel|>", "<|tool_call>"];

impl ThinkSplit {
    pub fn new(thinking: bool, tools: bool, dialect: Dialect) -> Self {
        let gemma = dialect == Dialect::Gemma;
        Self { lead: (gemma || !thinking).then(String::new), think: thinking.then(String::new), calls: Splitter { dialect, ..Splitter::new(tools) } }
    }

    /// The tag the model opens reasoning with itself.
    fn opener(&self) -> &'static str {
        if self.calls.dialect == Dialect::Gemma { GEMMA_THINK } else { "<think>" }
    }

    /// Feed generated text; returns (reasoning, content) safe to stream now.
    pub fn push(&mut self, delta: &str) -> (String, String) {
        let open = self.opener();
        if let Some(l) = &mut self.lead {
            l.push_str(delta);
            let t = l.trim_start();
            // Undecided until the text departs from the tag, or reasoning text follows it.
            if open.starts_with(t) || t.strip_prefix(open).is_some_and(|r| r.trim().is_empty()) {
                return (String::new(), String::new());
            }
            let l = self.lead.take().unwrap();
            return match l.trim_start().strip_prefix(open) {
                Some(r) => {
                    self.think = Some(String::new());
                    self.push(r.trim_start())
                }
                None => (String::new(), self.calls.push(&l)),
            };
        }
        let gemma = self.calls.dialect == Dialect::Gemma;
        let Some(h) = &mut self.think else { return (String::new(), self.calls.push(delta)) };
        h.push_str(delta);
        let ends: &[&str] = if gemma { &GEMMA_THINK_END } else { &THINK_END };
        if let Some((p, m)) = ends.iter().filter_map(|m| h.find(m).map(|p| (p, *m))).min_by_key(|x| x.0) {
            let cut = if m == GEMMA_THINK_END[1] || m == THINK_END[1] { p } else { p + m.len() };
            let (r, rest) = (h[..p].to_owned(), h[cut..].to_owned());
            self.think = None;
            return (r, self.calls.push(&rest));
        }
        let keep = ends.iter().flat_map(|m| (1..m.len()).filter(|&n| h.ends_with(&m[..n]))).max().unwrap_or(0);
        let r: String = h.drain(..h.len() - keep).collect();
        (r, String::new())
    }

    /// The tool calls so far (`Splitter::partial`).
    pub fn partial(&self, tools: &serde_json::Value) -> Vec<ToolCall> {
        self.calls.partial(tools)
    }

    /// End of generation: (reasoning, content) still held, and the tool calls.
    pub fn finish(self, tools: &serde_json::Value) -> (String, String, Vec<ToolCall>) {
        let open = self.opener();
        if let Some(l) = self.lead {
            // Ended undecided: an empty reasoning opener, or short content (a part of the tag too).
            let opened = l.trim_start().starts_with(open);
            return (String::new(), if opened { String::new() } else { l }, vec![]);
        }
        match self.think {
            Some(h) => (h, String::new(), vec![]),
            None => {
                let (c, calls) = self.calls.finish(tools);
                (String::new(), c, calls)
            }
        }
    }
}

/// Every complete GLM `<tool_call>` block, in order.
fn parse_glm(s: &str, tools: &serde_json::Value) -> Vec<ToolCall> {
    let tag = |b: &str, open: &str, close: &str| -> Option<(String, usize)> {
        let p = b.find(open)? + open.len();
        let e = p + b[p..].find(close)?;
        Some((b[p..e].to_owned(), e + close.len()))
    };
    let mut calls = vec![];
    let mut rest = s;
    while let Some(p) = rest.find("<tool_call>") {
        rest = &rest[p + "<tool_call>".len()..];
        let end = rest.find("</tool_call>").unwrap_or(rest.len());
        let body = &rest[..end];
        rest = &rest[end..];
        let name = body[..body.find("<arg_key>").unwrap_or(body.len())].trim().to_owned();
        let props = schema_props(tools, &name);
        let (mut args, mut b) = (vec![], body);
        while let Some((key, n)) = tag(b, "<arg_key>", "</arg_key>") {
            let Some((v, m)) = tag(&b[n..], "<arg_value>", "</arg_value>") else { break };
            b = &b[n + m..];
            let ty = props.and_then(|s| s[key.trim()]["type"].as_str());
            args.push(format!("{}:{}", json_str(key.trim()), typed(&v, ty)));
        }
        calls.push(ToolCall { name, arguments: format!("{{{}}}", args.join(",")) });
    }
    calls
}

/// Every complete gemma4 `<|tool_call>call:NAME{...}<tool_call|>`, arguments as JSON.
fn parse_gemma(s: &str) -> Vec<ToolCall> {
    let mut calls = vec![];
    let mut rest = s;
    while let Some(p) = rest.find("<|tool_call>call:") {
        rest = &rest[p + "<|tool_call>call:".len()..];
        let Some(b) = rest.find('{') else { break };
        let name = rest[..b].trim().to_owned();
        let Some((args, r)) = gemma_value(&rest[b..], 0) else { break };
        calls.push(ToolCall { name, arguments: args });
        rest = r;
    }
    calls
}

const GQ: &str = "<|\"|>";

/// One gemma4 value at the start of s (after spaces) as JSON, and the text after it. None past
/// 64 levels of nesting (model output: no stack overflow).
fn gemma_value(s: &str, depth: usize) -> Option<(String, &str)> {
    let s = s.trim_start();
    if depth > 64 {
        return None;
    }
    if let Some(r) = s.strip_prefix(GQ) {
        let e = r.find(GQ)?;
        return Some((json_str(&r[..e]), &r[e + GQ.len()..]));
    }
    let (open, close) = match s.as_bytes().first()? {
        b'{' => ('{', '}'),
        b'[' => ('[', ']'),
        _ => {
            // number, true, false, null; anything else as a string.
            let e = s.find([',', '}', ']']).unwrap_or(s.len());
            let v = s[..e].trim();
            let ok = serde_json::from_str::<serde_json::Value>(v).is_ok_and(|x| !x.is_string() && !x.is_object() && !x.is_array());
            return Some((if ok { v.to_owned() } else { json_str(v) }, &s[e..]));
        }
    };
    let (mut out, mut r) = (vec![], s[1..].trim_start());
    while !r.starts_with(close) {
        if open == '{' {
            // Keys are bare, or quoted in <|"|>, " or '.
            let (key, after) = if let Some(k) = r.strip_prefix(GQ) {
                let e = k.find(GQ)?;
                (&k[..e], &k[e + GQ.len()..])
            } else if let Some(q) = r.strip_prefix(['"', '\'']) {
                let e = q.find(r.chars().next()?)?;
                (&q[..e], &q[e + 1..])
            } else {
                let e = r.find(':')?;
                (r[..e].trim(), &r[e..])
            };
            let (v, after) = gemma_value(after.trim_start().strip_prefix(':')?, depth + 1)?;
            out.push(format!("{}:{v}", json_str(key)));
            r = after;
        } else {
            let (v, after) = gemma_value(r, depth + 1)?;
            out.push(v);
            r = after;
        }
        r = r.trim_start();
        r = r.strip_prefix(',').unwrap_or(r).trim_start();
        if r.is_empty() {
            return None;
        }
    }
    Some((format!("{open}{}{close}", out.join(",")), &r[1..]))
}

/// The `properties` of tool `name`'s parameters.
fn schema_props<'a>(tools: &'a serde_json::Value, name: &str) -> Option<&'a serde_json::Value> {
    tools
        .as_array()
        .into_iter()
        .flatten()
        .map(|t| t.get("function").unwrap_or(t))
        .find(|f| f["name"] == name)
        .map(|f| &f["parameters"]["properties"])
}

/// Is `name` one of the request's tools?
pub fn declared(tools: &serde_json::Value, name: &str) -> bool {
    schema_props(tools, name).is_some()
}

/// Muse Glimmer's calls: `<atem:invoke name="N">` blocks of `<atem:parameter name="K">V
/// </atem:parameter>`, V typed by the tool's schema (llama.cpp common/parsers/muse-glimmer.cpp).
pub fn parse_atem(s: &str, tools: &serde_json::Value) -> Vec<ToolCall> {
    let mut calls = vec![];
    for inv in s.split("<atem:invoke name=\"").skip(1) {
        // Undeclared tools and invokes cut off by max_tokens are not calls.
        let Some((name, mut b)) = inv.split_once("\">") else { continue };
        let (Some(schema), true) = (schema_props(tools, name), b.contains("</atem:invoke>")) else { continue };
        let schema = Some(schema);
        let mut args = vec![];
        while let Some((_, r)) = b.split_once("<atem:parameter name=\"") {
            let Some((key, r)) = r.split_once("\">") else { break };
            let Some((v, r)) = r.split_once("</atem:parameter>") else { break };
            args.push(format!("{}:{}", json_str(key), typed(v, schema.and_then(|s| s[key]["type"].as_str()))));
            b = r;
        }
        calls.push(ToolCall { name: name.to_owned(), arguments: format!("{{{}}}", args.join(",")) });
    }
    calls
}

/// Without up to two trailing newlines.
fn strip_nl(s: &str) -> &str {
    let s = s.strip_suffix('\n').unwrap_or(s);
    s.strip_suffix('\n').unwrap_or(s)
}

/// Every complete `<function=…>` block, in order.
pub fn parse(s: &str, tools: &serde_json::Value) -> Vec<ToolCall> {
    if s.contains("<function=") {
        return calls(s, tools, false);
    }
    // Qwen3 (non-Coder): Hermes JSON `<tool_call>{"name", "arguments"}</tool_call>`, declared tools only.
    // ponytail: parsed whole at the end, not streamed; stream it if clients want live arguments.
    s.split("<tool_call>").skip(1).filter_map(|b| {
        let v: serde_json::Value = serde_json::from_str(b.split("</tool_call>").next()?.trim()).ok()?;
        let name = v["name"].as_str()?;
        schema_props(tools, name)?;
        let a = &v["arguments"];
        Some(ToolCall { name: name.into(), arguments: if a.is_null() { "{}".into() } else { a.as_str().map_or_else(|| a.to_string(), str::to_owned) } })
    }).collect()
}

/// Ends of a parameter's value; a held-back suffix of the value may grow into one.
const VALUE_ENDS: [&str; 3] = ["</parameter>", "<parameter=", "</function>"];

/// `parse`; `partial`: `s` is still being written, so the last open call's arguments stop at what
/// is final: closed parameters, then a string parameter's value so far (no closing quote or brace).
fn calls(s: &str, tools: &serde_json::Value, partial: bool) -> Vec<ToolCall> {
    let mut calls = vec![];
    let mut rest = s;
    while let Some(p) = rest.find("<function=") {
        rest = &rest[p + "<function=".len()..];
        let Some(gt) = rest.find('>') else { break };
        let name = rest[..gt].trim().to_owned();
        rest = &rest[gt + 1..];
        let close = rest.find("</function>");
        let open = partial && close.is_none();
        let end = close.unwrap_or(rest.len());
        let body = &rest[..end];
        rest = &rest[end..];
        let schema = schema_props(tools, &name);
        let mut args = vec![];
        let mut b = body;
        while let Some(p) = b.find("<parameter=") {
            b = &b[p + "<parameter=".len()..];
            let Some(gt) = b.find('>') else { break };
            let key = b[..gt].trim();
            b = &b[gt + 1..];
            let ty = schema.and_then(|s| s[key]["type"].as_str());
            let close = b.find("</parameter>");
            if open && close.is_none() {
                // Still being written: a string's text so far, short of what may yet end it (a next
                // `<parameter=` ends it only if no `</parameter>` follows, so stop there either way).
                if ty == Some("string") {
                    let v = &b[..b.find("<parameter=").unwrap_or(b.len())];
                    let keep = VALUE_ENDS.iter().flat_map(|m| (1..m.len()).filter(|&n| v.ends_with(&m[..n]))).max().unwrap_or(0);
                    let v = &v[..v.len() - keep];
                    let v = v.strip_suffix('\n').unwrap_or(v);
                    let v = json_str(v.strip_prefix('\n').unwrap_or(v));
                    args.push(format!("{}:{}", json_str(key), &v[..v.len() - 1]));
                }
                break;
            }
            let end = close.or_else(|| b.find("<parameter=")).unwrap_or(b.len());
            let v = b[..end].strip_prefix('\n').unwrap_or(&b[..end]);
            let v = v.strip_suffix('\n').unwrap_or(v);
            b = &b[end..];
            args.push(format!("{}:{}", json_str(key), typed(v, ty)));
        }
        if open {
            calls.push(ToolCall { name, arguments: format!("{{{}", args.join(",")) });
            break;
        }
        calls.push(ToolCall { name, arguments: format!("{{{}}}", args.join(",")) });
    }
    calls
}

/// A parameter's JSON: a string for string params, else the model's text if it is valid JSON.
fn typed(v: &str, ty: Option<&str>) -> String {
    if ty != Some("string") {
        let t = v.trim();
        if serde_json::from_str::<serde_json::Value>(t).is_ok() {
            return t.to_owned();
        }
    }
    json_str(v)
}

fn json_str(s: &str) -> String {
    serde_json::Value::from(s).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tools() -> serde_json::Value {
        json!([{"type": "function", "function": {"name": "shell", "parameters": {"type": "object", "properties": {
            "command": {"type": "array"}, "note": {"type": "string"}, "n": {"type": "integer"}}}}}])
    }

    #[test]
    fn parses_typed_arguments_like_the_oracle() {
        // Oracle (tests/golden/api.json responses_tool): {"command":["ls", "-l", "/tmp/demo"]}
        let out = "<tool_call>\n<function=shell>\n<parameter=command>\n[\"ls\", \"-l\", \"/tmp/demo\"]\n</parameter>\n<parameter=note>\n42\n</parameter>\n<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>";
        let calls = parse(out, &tools());
        assert_eq!(calls, vec![ToolCall { name: "shell".into(), arguments: r#"{"command":["ls", "-l", "/tmp/demo"],"note":"42","n":3}"#.into() }]);
    }

    #[test]
    fn splitter_streams_text_and_keeps_calls() {
        let mut s = Splitter::new(true);
        let mut text = String::new();
        for d in ["Let me ", "look.\n\n<tool", "_call>\n<function=shell>\n<parameter=note>\na\nb\n</parameter>\n</function>\n</tool_call>"] {
            text += &s.push(d);
        }
        let (rest, calls) = s.finish(&tools());
        assert_eq!((text.as_str(), rest.as_str()), ("Let me look.", ""));
        assert_eq!(calls[0].arguments, r#"{"note":"a\nb"}"#);
        // A '<' that is not a tool call is released.
        let mut s = Splitter::new(true);
        assert_eq!(s.push("a\n<"), "a");
        assert_eq!(s.push("b"), "\n<b");
        // A bare <function= starts a call too.
        let mut s = Splitter::new(true);
        assert_eq!(s.push("ok\n<function=shell>\n</function>"), "ok");
        assert_eq!(s.finish(&tools()).1, vec![ToolCall { name: "shell".into(), arguments: "{}".into() }]);
    }
    /// Fed a character at a time, every partial call is a prefix of the next and of the final call,
    /// and string arguments stream while they are written.
    #[test]
    fn partial_calls_are_prefixes_of_the_final_calls() {
        let outs = [
            "Ok.\n<tool_call>\n<function=shell>\n<parameter=n>\n3\n</parameter>\n<parameter=note>\nline \"1\"\n\nλ <b>\\ </param\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=shell>\n<parameter=note>\n\n</parameter>\n</function>\n</tool_call>",
            // A value that runs into the next parameter with no </parameter>; an unknown tool; cut short.
            "<function=shell>\n<parameter=note>\nab\n<parameter=n>\n4\n</parameter>\n</function>\n<function=other>\n<parameter=x>\ny\n</parameter>\n</function>",
            "<tool_call>\n<function=shell>\n<parameter=note>\nhalf a fi",
        ];
        for out in outs {
            let mut s = Splitter::new(true);
            let mut prev: Vec<ToolCall> = vec![];
            let mut streamed = 0;
            for ch in out.chars() {
                s.push(&ch.to_string());
                let p = s.partial(&tools());
                for (i, c) in prev.iter().enumerate() {
                    assert!(p[i].name == c.name && p[i].arguments.starts_with(&c.arguments), "{out:?}: {p:?} after {prev:?}");
                }
                streamed = streamed.max(p.first().map_or(0, |c| c.arguments.len()));
                prev = p;
            }
            let fin = s.finish(&tools()).1;
            assert_eq!(fin.len(), prev.len(), "{out:?}");
            for (p, f) in prev.iter().zip(&fin) {
                assert!(p.name == f.name && f.arguments.starts_with(&p.arguments), "{out:?}: {p:?} vs {f:?}");
            }
            assert!(streamed > r#"{"note":""#.len(), "{out:?}: no string streamed");
        }
        // Mid-string: the text so far, held back where `</parameter>` may be starting.
        let mut s = Splitter::new(true);
        s.push("<function=shell>\n<parameter=n>\n3\n</parameter>\n<parameter=note>\nsay \"hi\"\n</para");
        assert_eq!(s.partial(&tools())[0].arguments, r#"{"n":3,"note":"say \"hi\""#);
    }

    #[test]
    fn glm_streams_reasoning_then_content_and_calls() {
        let mut g = ThinkSplit::new(true, true, Dialect::Glm);
        let (mut r, mut c) = (String::new(), String::new());
        for d in ["Need ", "the dir.</th", "ink>Listing.<tool_", "call>shell<arg_key>command</arg_key><arg_value>[\"ls\"]</arg_value>",
                  "<arg_key>note</arg_key><arg_value>{\"a\": 1}\nx</arg_value><arg_key>n</arg_key><arg_value> 3 </arg_value></tool_call>",
                  "<tool_call>shell</tool_call>"] {
            let (a, b) = g.push(d);
            (r, c) = (r + &a, c + &b);
        }
        let (r2, rest, calls) = g.finish(&tools());
        assert_eq!((r.as_str(), c.as_str(), r2.as_str(), rest.as_str()), ("Need the dir.", "Listing.", "", ""));
        assert_eq!(calls, vec![
            ToolCall { name: "shell".into(), arguments: r#"{"command":["ls"],"note":"{\"a\": 1}\nx","n":3}"#.into() },
            ToolCall { name: "shell".into(), arguments: "{}".into() },
        ]);
        // Thinking off: all content; unfinished reasoning stays reasoning.
        let mut g = ThinkSplit::new(false, false, Dialect::Glm);
        assert_eq!(g.push("4</think>"), (String::new(), "4</think>".into()));
        let mut g = ThinkSplit::new(true, false, Dialect::Glm);
        assert_eq!(g.push("hmm</"), ("hmm".into(), String::new()));
        assert_eq!(g.finish(&tools()), ("</".into(), String::new(), vec![]));
    }
    #[test]
    fn qwen36_streams_reasoning_then_qwen_calls() {
        let mut g = ThinkSplit::new(true, true, Dialect::Qwen);
        let (mut r, mut c) = (String::new(), String::new());
        for d in ["Check.\n</th", "ink>\n\n<tool_", "call>\n<function=shell>\n<parameter=command>\n[\"ls\"]\n</parameter>\n</function>\n</tool_call>"] {
            let (a, b) = g.push(d);
            (r, c) = (r + &a, c + &b);
        }
        let (r2, rest, calls) = g.finish(&tools());
        assert_eq!((r.as_str(), c.as_str(), r2.as_str(), rest.as_str()), ("Check.\n", "", "", ""));
        assert_eq!(calls, vec![ToolCall { name: "shell".into(), arguments: r#"{"command":["ls"]}"#.into() }]);
        // Qwen4: a tool call ends reasoning without </think>.
        let mut g = ThinkSplit::new(true, true, Dialect::Qwen);
        let (r, c) = g.push("Check.<tool_ca");
        assert_eq!((r.as_str(), c.as_str()), ("Check.", ""));
        let (r, _) = g.push("ll>\n<function=shell>\n</function>\n</tool_call>");
        let (_, _, calls) = g.finish(&tools());
        assert_eq!((r.as_str(), calls), ("", vec![ToolCall { name: "shell".into(), arguments: "{}".into() }]));
    }
    #[test]
    fn gemma_streams_thought_channel_then_calls() {
        let mut g = ThinkSplit::new(false, true, Dialect::Gemma);
        let (mut r, mut c) = (String::new(), String::new());
        for d in ["<|channel>", "thought", "\n", "List it.", "<channel|>", "Sure.", "<|tool_call>call:shell{command:[<|\"|>ls<|\"|>,<|\"|>-l<|\"|>],",
                  "n:3,opts:{deep:true,\"why\":<|\"|>a, b}<|\"|>},z:null}<tool_call|>", "<|tool_call>call:shell{}<tool_call|>"] {
            let (a, b) = g.push(d);
            (r, c) = (r + &a, c + &b);
        }
        let (r2, rest, calls) = g.finish(&tools());
        assert_eq!((r.as_str(), c.as_str(), r2.as_str(), rest.as_str()), ("List it.", "Sure.", "", ""));
        assert_eq!(calls, vec![
            ToolCall { name: "shell".into(), arguments: r#"{"command":["ls","-l"],"n":3,"opts":{"deep":true,"why":"a, b}"},"z":null}"#.into() },
            ToolCall { name: "shell".into(), arguments: "{}".into() },
        ]);
        // A tool call straight from the thought channel; plain content; an empty channel.
        let mut g = ThinkSplit::new(false, true, Dialect::Gemma);
        assert_eq!(g.push("<|channel>thought\nhm<|tool_call>call:shell{}<tool_call|>"), ("hm".into(), String::new()));
        assert_eq!(g.finish(&tools()).2.len(), 1);
        let mut g = ThinkSplit::new(false, false, Dialect::Gemma);
        assert_eq!(g.push("<"), (String::new(), String::new()));
        assert_eq!(g.push("b>Paris"), (String::new(), "<b>Paris".into()));
        let mut g = ThinkSplit::new(false, false, Dialect::Gemma);
        assert_eq!(g.push("<|channel>thought\n"), (String::new(), String::new()));
        assert_eq!(g.finish(&tools()), (String::new(), String::new(), vec![]));
    }
    #[test]
    fn qwen3_opens_think_itself() {
        // Qwen3 (dense) leaves `<think>` for the model to emit.
        let mut g = ThinkSplit::new(false, true, Dialect::Qwen);
        let (mut r, mut c) = (String::new(), String::new());
        for d in ["<th", "ink>\n", "Hm.", "</think>\n\n", "Hi.", "<tool_call>\n{\"name\": \"shell\", \"arguments\": {}}\n</tool_call>"] {
            let (a, b) = g.push(d);
            (r, c) = (r + &a, c + &b);
        }
        let (_, rest, calls) = g.finish(&tools());
        assert_eq!((r.trim(), c.trim(), rest.as_str(), calls.len()), ("Hm.", "Hi.", "", 1));
        let mut g = ThinkSplit::new(false, false, Dialect::Qwen);
        assert_eq!(g.push("<b>Paris"), (String::new(), "<b>Paris".into()));
        // A reply that only starts like the opener is content, not dropped.
        let mut g = ThinkSplit::new(false, false, Dialect::Qwen);
        assert_eq!(g.push("<"), (String::new(), String::new()));
        assert_eq!(g.finish(&tools()).1, "<");
        // A call without arguments has empty ones.
        let c = parse("<tool_call>{\"name\": \"shell\"}</tool_call>", &tools());
        assert_eq!(c[0].arguments, "{}");
    }
}
