//! Command-line interface: the one-stop launcher (serve, check, codex, claude, install),
//! with the same commands, settings and client wiring as the reference `local-code-llm`.

use clap::{Args, Parser, Subcommand};
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::Command as Proc;

pub const MODEL_NAME: &str = "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf";
const MODEL_URL: &str = "https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/resolve/dff23eb494e11eb6508c4964dc909cf97923aabb/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf";
const MODEL_SHA256: &str = "fadc3e5f8d42bf7e894a785b05082e47daee4df26680389817e2093056f088ad";

#[derive(Parser)]
#[clap(name = "eomoe", version = concat!("v", env!("CARGO_PKG_VERSION"), " built ", env!("EOMOE_BUILT")), about = "Local MoE LLM server for Claude Code and Codex")]
pub struct CliArgs {
    /// YAML configuration file (CLI flags and env vars override its values)
    #[clap(long, env = "EOMOE_CONFIG_PATH", global = true)]
    pub config: Option<PathBuf>,

    #[clap(subcommand)]
    pub command: Command,
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)] // parsed once
pub enum Command {
    /// Download the model and install the Codex, Claude Code, opencode, OpenClaw and Hermes Agent clients
    Install,
    /// Start the model server on loopback. Leave it running.
    Serve(ServeArgs),
    /// Test streamed inference over Responses and Messages
    Check(ClientArgs),
    /// Launch Codex CLI on the local Responses endpoint
    Codex(ClientArgs),
    /// Launch Claude Code on the local Messages endpoint
    Claude(ClientArgs),
    /// Launch opencode on the local Chat Completions endpoint
    Opencode(ClientArgs),
    /// Launch OpenClaw on the local Chat Completions endpoint (e.g. `eomoe openclaw chat`)
    Openclaw(ClientArgs),
    /// Launch Hermes Agent on the local Chat Completions endpoint (e.g. `eomoe hermes -z "fix the test"`)
    Hermes(ClientArgs),
    /// Launch Grok Build on the local Chat Completions endpoint (e.g. `eomoe grok -p "fix the test"`)
    Grok(ClientArgs),
    /// Live dashboard of a running server: requests, tokens, cache hits, decode speed, memory
    Top(ClientArgs),
    /// List third-party components and their licenses
    About,
}

#[derive(Args, Clone)]
pub struct ServeArgs {
    /// Model GGUF [config: model.path, default: <home>/models/<Qwen3-Coder Q4_K_M>]
    #[clap(long, env = "MODEL_FILE")]
    pub model: Option<PathBuf>,
    /// Address to bind [config: server.host, default: 127.0.0.1]
    #[clap(long)]
    pub host: Option<String>,
    /// Port [config: server.port, default: 8080]
    #[clap(long, env = "PORT")]
    pub port: Option<u16>,
    /// Context size in tokens [config: model.ctx_size, default: 32768]
    #[clap(long, env = "CTX_SIZE")]
    pub ctx_size: Option<usize>,
    /// VRAM expert cache in MiB; an explicit size may use all but 128 MiB of free VRAM [config: model.cache_mib, default: all free VRAM but 512 MiB of desktop headroom]
    #[clap(long, env = "MOE_CACHE_MIB")]
    pub cache_mib: Option<usize>,
    /// Experts per token, fewer than the model's for speed at some quality cost [config: model.moe_experts, default: the model's]
    #[clap(long = "moeexperts", env = "MOE_EXPERTS")]
    pub moe_experts: Option<usize>,
    /// KV cache format: f16, q8_0 (half the KV VRAM, f16-floor quality) or q4_0 (about a third, lossier) [config: model.kv_type, default: q8_0]
    #[clap(long, env = "KV_TYPE")]
    pub kv_type: Option<String>,
    /// Requests served at once; they share the context's KV pool [config: server.parallel, default: 4]
    #[clap(long, env = "PARALLEL")]
    pub parallel: Option<usize>,
    /// Host-RAM prompt cache in MiB: displaced prompts' KV, restored when they return; 0 off, -1 no limit [config: server.cache_ram, default: 0 until its gate runs]
    #[clap(long, env = "LLAMA_ARG_CACHE_RAM", allow_hyphen_values = true)]
    pub cache_ram: Option<i64>,
    /// Largest request body in MiB; larger gets 413 [config: server.max_request_mb, default: 32]
    #[clap(long, env = "MAX_REQUEST_MB")]
    pub max_request_mb: Option<usize>,
    /// Requests that may wait beyond --parallel; more get 503 [config: server.queue_limit, default: no limit]
    #[clap(long, env = "QUEUE_LIMIT")]
    pub queue_limit: Option<usize>,
    /// Seconds a request may take, queueing included; then generation stops (finish "length") [config: server.req_timeout, default: no limit]
    #[clap(long, env = "REQ_TIMEOUT")]
    pub req_timeout: Option<u64>,
    /// Tokens a reply may think (inside `<think>`) before the server closes the thought; -1 no limit [config: server.reasoning_budget, default: 8192]
    #[clap(long, env = "LLAMA_ARG_THINK_BUDGET", allow_hyphen_values = true)]
    pub reasoning_budget: Option<i64>,
    /// Model name served to clients [config: server.alias, default: local-code]
    #[clap(long)]
    pub alias: Option<String>,
    /// API keys, comma-separated; requests then need one (Bearer or x-api-key) [config: server.api_key]
    #[clap(long, env = "LLAMA_API_KEY")]
    pub api_key: Option<String>,
    /// File of API keys, one per line, `#` comments [config: server.api_key_file]
    #[clap(long, env = "LLAMA_ARG_API_KEY_FILE")]
    pub api_key_file: Option<PathBuf>,
    /// PEM private key: serve HTTPS (with --ssl-cert-file) [config: server.ssl_key_file]
    #[clap(long, env = "LLAMA_ARG_SSL_KEY_FILE")]
    pub ssl_key_file: Option<PathBuf>,
    /// PEM certificate chain for HTTPS [config: server.ssl_cert_file]
    #[clap(long, env = "LLAMA_ARG_SSL_CERT_FILE")]
    pub ssl_cert_file: Option<PathBuf>,
    /// Release check at start: off, notify (log a newer release) or auto (also install it, checksum-verified, used from the next start) [config: update, default: notify]
    #[clap(long, env = "EOMOE_UPDATE")]
    pub update: Option<crate::update::Mode>,
    /// LoRA adapter GGUF (llama.cpp's convert_lora_to_gguf.py), merged into the attention / dense weights at load
    #[clap(long, env = "EOMOE_LORA")]
    pub lora: Option<PathBuf>,
    /// LoRA scale, as llama.cpp's --lora-scaled [default: 1]
    #[clap(long, env = "EOMOE_LORA_SCALE", requires = "lora")]
    pub lora_scale: Option<f32>,
}

#[derive(Args)]
pub struct ClientArgs {
    /// Server port on this machine (ignored with --url)
    #[clap(long, env = "PORT", default_value_t = 8080)]
    pub port: u16,
    /// Server base URL, for a remote or HTTPS server, e.g. https://gpu-box:8080
    #[clap(long, env = "EOMOE_URL")]
    pub url: Option<String>,
    /// API key, if the server was started with --api-key
    #[clap(long, env = "EOMOE_API_KEY")]
    pub api_key: Option<String>,
    /// Context size the clients are told about [default: the server's, from /v1/models]
    #[clap(long, env = "CTX_SIZE")]
    pub ctx_size: Option<usize>,
    /// Arguments passed through to the client
    #[clap(trailing_var_arg = true, allow_hyphen_values = true)]
    pub args: Vec<String>,
}

impl ClientArgs {
    fn base(&self) -> String {
        self.url.as_deref().map_or_else(|| format!("http://127.0.0.1:{}", self.port), |u| u.trim_end_matches('/').to_owned())
    }

    /// --ctx-size, else the running server's n_ctx, else the serve default.
    fn ctx(&self) -> usize {
        self.ctx_size.or_else(|| server_ctx(&self.base(), self.api_key.as_deref())).unwrap_or_else(|| {
            let d = crate::config::DEFAULT_CTX;
            eprintln!("eomoe: couldn't read the context size from {} (not up, or wrong --api-key); assuming {d}. Pass --ctx-size to set it.", self.base());
            d
        })
    }
}

/// n_ctx from the server's /v1/models meta (None if it is down or doesn't say).
fn server_ctx(base: &str, key: Option<&str>) -> Option<usize> {
    get_json(base, "/v1/models", key)?["data"][0]["meta"]["n_ctx"].as_u64().map(|n| n as usize)
}

/// GET a JSON endpoint of the server (None if it is down or the reply isn't JSON).
pub(crate) fn get_json(base: &str, path: &str, key: Option<&str>) -> Option<serde_json::Value> {
    let mut r = ureq::get(&format!("{base}{path}")).timeout(std::time::Duration::from_secs(3));
    if let Some(k) = key {
        r = r.set("Authorization", &format!("Bearer {k}"));
    }
    serde_json::from_str(&r.call().ok()?.into_string().ok()?).ok()
}

/// Live dashboard of a running server (`/api/stats`).
pub fn top(a: &ClientArgs) -> ! {
    crate::top::run(&a.base(), a.api_key.as_deref())
}

/// Where eomoe keeps the model, the clients and their config: $EOMOE_HOME, default
/// ~/.local/share/eomoe. Missing model / clients fall back to a reference install
/// (~/.local/share/local-code-llm), so an existing setup works without re-downloading.
pub fn home() -> PathBuf {
    std::env::var_os("EOMOE_HOME").map(PathBuf::from).unwrap_or_else(|| data_dir().join("eomoe"))
}

fn data_dir() -> PathBuf {
    std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).unwrap_or_default()).join(".local/share"))
}

/// `rel` under eomoe's home, else under the reference install if it exists there.
fn installed(rel: &str) -> PathBuf {
    let own = home().join(rel);
    let reference = data_dir().join("local-code-llm").join(rel);
    if !own.exists() && reference.exists() { reference } else { own }
}

pub fn default_model() -> PathBuf {
    installed(&format!("models/{MODEL_NAME}"))
}

/// Hermes Agent is installed from this tag's lockfile into clients/HERMES_SRC.
const HERMES_TAG: &str = "v0.23.6";
const HERMES_SRC: &str = "hermes-src";

fn client(name: &str) -> Result<PathBuf, String> {
    let p = installed(&format!("clients/node_modules/.bin/{name}"));
    if p.exists() { Ok(p) } else { Err(format!("{} not found: run `eomoe install`", p.display())) }
}

pub(crate) fn run(cmd: &mut Proc) -> Result<(), String> {
    let st = cmd.status().map_err(|e| format!("{cmd:?}: {e}"))?;
    if st.success() { Ok(()) } else { Err(format!("{cmd:?} failed: {st}")) }
}

pub fn install() -> Result<(), String> {
    let h = home();
    for d in ["models", "clients", "codex", "claude"] {
        std::fs::create_dir_all(h.join(d)).map_err(|e| e.to_string())?;
    }
    let model = default_model();
    if !model.exists() {
        let part = model.with_extension("gguf.part");
        // One request per invocation; rerunning resumes the partial file.
        run(Proc::new("curl").args(["--fail", "--location", "--continue-at", "-", "--output"]).arg(&part).arg(MODEL_URL))?;
        let out = Proc::new("sha256sum").arg(&part).output().map_err(|e| e.to_string())?;
        if !String::from_utf8_lossy(&out.stdout).starts_with(MODEL_SHA256) {
            return Err(format!("model checksum mismatch: remove {} and rerun install", part.display()));
        }
        std::fs::rename(&part, &model).map_err(|e| e.to_string())?;
    }
    if ["codex", "claude", "opencode", "openclaw"].iter().any(|c| client(c).is_err()) {
        run(Proc::new("npm").args(["install", "--prefix"]).arg(h.join("clients")).args(["--no-audit", "--no-fund", "@openai/codex", "@anthropic-ai/claude-code", "@opencode/cli", "openclaw"]))?;
    }
    let hermes = h.join("clients").join(HERMES_SRC);
    if !hermes.join(".venv/bin/hermes").exists() {
        // Its PyPI package is stale and a plain pip install hits its own pin conflicts: the lockfile works.
        // A clone without its lockfile was interrupted: start it over.
        if !hermes.join("uv.lock").exists() {
            std::fs::remove_dir_all(&hermes).ok();
        }
        let ok = (hermes.exists() || Proc::new("git").args(["clone", "--quiet", "--depth", "1", "--branch", HERMES_TAG, "https://github.com/NousResearch/hermes-agent"]).arg(&hermes).status().is_ok_and(|s| s.success()))
            && Proc::new("uv").args(["sync", "--frozen", "--quiet"]).current_dir(&hermes).status().is_ok_and(|s| s.success());
        if !ok {
            eprintln!("eomoe: Hermes Agent not installed (needs git and uv); the other clients are.");
        }
    }
    println!("model: {}\nStart the server with `eomoe serve`, then run check, codex or claude from another terminal.", model.display());
    Ok(())
}

/// POST `body` to `base` + `path` and return the `data: ` payloads of the streamed response.
pub fn post_sse(base: &str, key: Option<&str>, path: &str, body: &serde_json::Value) -> Result<Vec<String>, String> {
    let mut r = ureq::post(&format!("{base}{path}")).timeout(std::time::Duration::from_secs(600)).set("Content-Type", "application/json");
    if let Some(k) = key {
        r = r.set("Authorization", &format!("Bearer {k}"));
    }
    let resp = r.send_string(&body.to_string()).map_err(|e| match e {
        ureq::Error::Status(c, r) => format!("{c}: {}", r.into_string().unwrap_or_default()),
        e => format!("{e}. Check that serve is running and ready."),
    })?;
    Ok(BufReader::new(resp.into_reader()).lines().map_while(Result::ok).filter_map(|l| l.strip_prefix("data: ").map(str::to_owned)).collect())
}

/// The reference `check`: both endpoints must stream non-empty text and complete.
pub fn check(a: &ClientArgs) -> Result<(), String> {
    let prompt = "What does len([1, 2]) return in Python? Reply briefly.";
    let cases = [
        ("/v1/responses", serde_json::json!({"input": prompt, "max_output_tokens": 64, "store": false}), "response.output_text.delta", "response.completed"),
        ("/v1/messages", serde_json::json!({"messages": [{"role": "user", "content": prompt}], "max_tokens": 64}), "content_block_delta", "message_stop"),
    ];
    for (path, mut body, delta, done) in cases {
        body["model"] = "local-code".into();
        body["stream"] = true.into();
        let (mut text, mut completed) = (String::new(), false);
        for d in post_sse(&a.base(), a.api_key.as_deref(), path, &body).map_err(|e| format!("{path}: {e}"))? {
            if d == "[DONE]" {
                break;
            }
            let ev: serde_json::Value = serde_json::from_str(&d).map_err(|e| format!("{path}: {e}"))?;
            if ev["type"] == delta {
                let v = &ev["delta"];
                text += v.as_str().or(v["text"].as_str()).unwrap_or("");
            }
            completed |= ev["type"] == done;
        }
        if !completed || text.trim().is_empty() {
            return Err(format!("{path}: no complete streamed text response."));
        }
        println!("{path}: {}", text.trim());
    }
    Ok(())
}

/// Replace this process with Codex, pointed at the local Responses endpoint.
pub fn codex(a: &ClientArgs) -> Result<(), String> {
    let base = a.base();
    let mut c = Proc::new(client("codex")?);
    if let Some(k) = &a.api_key {
        c.env("EOMOE_API_KEY", k).arg("-c").arg("model_providers.local_llama.env_key=\"EOMOE_API_KEY\"");
    }
    c.env("CODEX_HOME", home().join("codex")).args(["-m", "local-code"]);
    for kv in [
        "model_provider=\"local_llama\"".to_owned(),
        "model_providers.local_llama.name=\"Local eomoe\"".to_owned(),
        format!("model_providers.local_llama.base_url=\"{base}/v1\""),
        "model_providers.local_llama.wire_api=\"responses\"".to_owned(),
        "model_providers.local_llama.supports_websockets=false".to_owned(),
        "web_search=\"disabled\"".to_owned(),
        format!("model_context_window={}", a.ctx()),
    ] {
        c.arg("-c").arg(kv);
    }
    exec(c.args(&a.args))
}

const CLAUDE_MIN_CTX: usize = 65536;

/// Replace this process with Claude Code, pointed at the local Messages endpoint.
pub fn claude(a: &ClientArgs) -> Result<(), String> {
    let mut c = Proc::new(client("claude")?);
    for k in ["ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY"] {
        c.env_remove(k);
    }
    c.env("CLAUDE_CONFIG_DIR", home().join("claude"))
        .env("ANTHROPIC_BASE_URL", a.base())
        .env("ANTHROPIC_AUTH_TOKEN", a.api_key.as_deref().unwrap_or("local"));
    for k in ["ANTHROPIC_DEFAULT_HAIKU_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL", "CLAUDE_CODE_SUBAGENT_MODEL"] {
        c.env(k, "local-code");
    }
    c.env("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1").env("ENABLE_TOOL_SEARCH", "false");
    // "local-code" is unknown to Claude Code, which would assume a 1M window and never compact
    // before the server's context overflows.
    let ctx = a.ctx();
    if ctx < CLAUDE_MIN_CTX {
        // Its system prompt + tools are ~20K tokens: below 64K it compacts every few turns, and
        // each compaction re-prefills the whole prompt (hot box: 6m03s at 32K vs 1m13s at 64K).
        eprintln!("eomoe: context is {ctx} tokens; Claude Code needs {CLAUDE_MIN_CTX}+ to avoid constant compaction. Restart the server with --ctx-size {CLAUDE_MIN_CTX}.");
    }
    c.env("CLAUDE_CODE_MAX_CONTEXT_TOKENS", ctx.to_string());
    exec(c.args(["--model", "local-code"]).args(&a.args))
}

/// opencode config for the local server: one provider, one model, the server's context size.
fn opencode_config(base: &str, key: Option<&str>, ctx: usize) -> serde_json::Value {
    serde_json::json!({
        "model": "eomoe/local-code",
        "providers": {"eomoe": {
            "name": "eomoe",
            "package": "@opencode/ai/providers/openai-compatible",
            // headerTimeout: a long cold prefill sends no headers until the first token
            "settings": {"baseURL": format!("{base}/v1"), "apiKey": key.unwrap_or("local"), "headerTimeout": 600_000},
            "models": {"local-code": {
                "modelID": "local-code",
                "capabilities": {"tools": true, "input": ["text"], "output": ["text"], "reasoning": {"supported": true}},
                "limit": {"context": ctx, "output": 8192},
            }},
        }},
    })
}

/// Replace this process with opencode, pointed at the local Chat Completions endpoint.
pub fn opencode(a: &ClientArgs) -> Result<(), String> {
    let mut c = Proc::new(client("opencode")?);
    c.env("OPENCODE_CONFIG_CONTENT", opencode_config(&a.base(), a.api_key.as_deref(), a.ctx()).to_string());
    for k in ["OPENCODE_DISABLE_AUTOUPDATE", "OPENCODE_DISABLE_MODELS_FETCH", "OPENCODE_DISABLE_FREE_MODELS"] {
        c.env(k, "1");
    }
    exec(c.args(&a.args))
}

/// eomoe's OpenClaw config: `cfg` (the user's, or Null) with the eomoe provider and default
/// model set. Other settings, channels included, are kept.
fn openclaw_config(mut cfg: serde_json::Value, base: &str, key: Option<&str>, ctx: usize) -> serde_json::Value {
    use serde_json::json;
    if !cfg.is_object() {
        cfg = json!({});
    }
    for path in [&["models"][..], &["agents", "defaults", "model"]] {
        let v = path.iter().fold(&mut cfg, |v, k| &mut v[*k]);
        if !v.is_object() {
            *v = json!({});
        }
    }
    if cfg["models"]["mode"].is_null() {
        cfg["models"]["mode"] = "merge".into();
    }
    cfg["models"]["providers"]["eomoe"] = json!({
        "baseUrl": format!("{base}/v1"), "apiKey": key.unwrap_or("local"), "api": "openai-completions", "timeoutSeconds": 600,
        "models": [{
            "id": "local-code", "name": "eomoe", "reasoning": true, "input": ["text"],
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            "contextWindow": ctx, "maxTokens": 8192, "compat": {"toolSchemaProfile": "llamacpp"},
        }],
    });
    cfg["agents"]["defaults"]["model"]["primary"] = "eomoe/local-code".into();
    cfg
}

/// Replace this process with OpenClaw, using its own state under eomoe's home and the current
/// directory as the agent workspace (unless the config names one).
pub fn openclaw(a: &ClientArgs) -> Result<(), String> {
    let dir = home().join("openclaw");
    let path = dir.join("openclaw.json");
    let user = match std::fs::read_to_string(&path) {
        Ok(t) => serde_json::from_str(&t).map_err(|e| format!("{}: {e} (eomoe rewrites this file and reads plain JSON only)", path.display()))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => serde_json::Value::Null,
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let cfg = openclaw_config(user, &a.base(), a.api_key.as_deref(), a.ctx());
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    // Private: it can hold the API key, and OpenClaw won't log into a group-writable dir.
    #[cfg(unix)]
    std::fs::set_permissions(&dir, std::os::unix::fs::PermissionsExt::from_mode(0o700)).map_err(|e| e.to_string())?;
    std::fs::write(&path, serde_json::to_string_pretty(&cfg).unwrap()).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut c = Proc::new(client("openclaw")?);
    c.env("OPENCLAW_STATE_DIR", &dir).env("OPENCLAW_CONFIG_PATH", &path).env("OPENCLAW_NO_AUTO_UPDATE", "1");
    if let Ok(cwd) = std::env::current_dir() {
        c.env("OPENCLAW_WORKSPACE_DIR", cwd);
    }
    exec(c.args(&a.args))
}

/// Hermes Agent's config.yaml (the user's, or Null) with its model pointed at the server. Hermes
/// reads the context size from the server's `/props` and refuses less than 64K.
fn hermes_config(mut cfg: serde_yaml::Value, base: &str, key: Option<&str>) -> serde_yaml::Value {
    if !cfg.is_mapping() {
        cfg = serde_yaml::Mapping::new().into();
    }
    let model = serde_yaml::to_value(serde_json::json!({"default": "local-code", "provider": "custom", "base_url": format!("{base}/v1"), "api_key": key.unwrap_or("local")})).unwrap();
    cfg["model"] = model;
    cfg
}

/// Replace this process with Hermes Agent, its state under eomoe's home (HERMES_HOME).
pub fn hermes(a: &ClientArgs) -> Result<(), String> {
    let dir = home().join("hermes");
    let path = dir.join("config.yaml");
    let user = match std::fs::read_to_string(&path) {
        Ok(t) => serde_yaml::from_str(&t).map_err(|e| format!("{}: {e}", path.display()))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => serde_yaml::Value::Null,
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    // Private: it can hold the API key.
    #[cfg(unix)]
    std::fs::set_permissions(&dir, std::os::unix::fs::PermissionsExt::from_mode(0o700)).map_err(|e| e.to_string())?;
    let cfg = serde_yaml::to_string(&hermes_config(user, &a.base(), a.api_key.as_deref())).unwrap();
    std::fs::write(&path, cfg).map_err(|e| format!("{}: {e}", path.display()))?;
    let own = installed(&format!("clients/{HERMES_SRC}/.venv/bin/hermes"));
    let mut c = Proc::new(if own.exists() { own } else { "hermes".into() });
    exec(c.env("HERMES_HOME", &dir).args(&a.args))
}

/// Grok Build's config.toml: one `eomoe` model on the server, made the default.
fn grok_config(base: &str, key: Option<&str>, ctx: usize) -> String {
    let q = |v: &str| serde_json::Value::from(v).to_string(); // a JSON string is a valid TOML string
    format!(
        "# Written by `eomoe grok` on every launch.\n[models]\ndefault = \"eomoe\"\n\n[model.eomoe]\nmodel = \"local-code\"\nname = \"eomoe\"\nbase_url = {}\napi_key = {}\napi_backend = \"chat_completions\"\ncontext_window = {ctx}\nmax_completion_tokens = 8192\n",
        q(&format!("{base}/v1")),
        q(key.unwrap_or("local"))
    )
}

/// Replace this process with Grok Build, its config under eomoe's home (GROK_HOME). Runs the
/// `grok` that xAI's installer puts in ~/.grok/bin, else the one on PATH.
pub fn grok(a: &ClientArgs) -> Result<(), String> {
    let dir = home().join("grok");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    // Private: it holds the API key.
    #[cfg(unix)]
    std::fs::set_permissions(&dir, std::os::unix::fs::PermissionsExt::from_mode(0o700)).map_err(|e| e.to_string())?;
    let path = dir.join("config.toml");
    std::fs::write(&path, grok_config(&a.base(), a.api_key.as_deref(), a.ctx())).map_err(|e| format!("{}: {e}", path.display()))?;
    let own = PathBuf::from(std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).unwrap_or_default()).join(".grok/bin/grok");
    let mut c = Proc::new(if own.exists() { own } else { "grok".into() });
    exec(c.env("GROK_HOME", &dir).env("GROK_DISABLE_AUTOUPDATER", "1").args(&a.args))
}

#[cfg(unix)]
fn exec(c: &mut Proc) -> Result<(), String> {
    use std::os::unix::process::CommandExt;
    let e = c.exec();
    Err(format!("{:?}: {e}", c.get_program()))
}

/// No exec on Windows: run the client and exit with its code.
#[cfg(not(unix))]
fn exec(c: &mut Proc) -> Result<(), String> {
    let st = c.status().map_err(|e| format!("{:?}: {e}", c.get_program()))?;
    std::process::exit(st.code().unwrap_or(1))
}

/// `eomoe about`: third-party components and their licenses.
pub const ABOUT: &str = include_str!("about.txt");

#[cfg(test)]
mod tests {
    #[test]
    fn grok_config_points_the_default_model_at_the_server() {
        let t = super::grok_config("http://127.0.0.1:8080", Some("k\"ey"), 65536);
        assert!(t.contains("default = \"eomoe\""));
        assert!(t.contains("base_url = \"http://127.0.0.1:8080/v1\""));
        assert!(t.contains("api_key = \"k\\\"ey\""));
        assert!(t.contains("context_window = 65536"));
    }

    #[test]
    fn openclaw_config_merges_provider_and_keeps_user_settings() {
        let user = serde_json::json!({"channels": {"telegram": {"enabled": true}}, "agents": {"defaults": {"model": "openai/gpt-5", "timeoutSeconds": 60}}, "models": {"mode": "replace"}});
        let c = super::openclaw_config(user, "http://127.0.0.1:8091", None, 65536);
        assert_eq!(c["channels"]["telegram"]["enabled"], true, "{c}");
        assert_eq!(c["agents"]["defaults"]["timeoutSeconds"], 60, "{c}");
        assert_eq!(c["agents"]["defaults"]["model"]["primary"], "eomoe/local-code", "{c}");
        assert_eq!(c["models"]["mode"], "replace", "the user's mode is kept: {c}");
        let p = &c["models"]["providers"]["eomoe"];
        assert_eq!((p["baseUrl"].as_str(), p["apiKey"].as_str()), (Some("http://127.0.0.1:8091/v1"), Some("local")), "{c}");
        assert_eq!(p["models"][0]["contextWindow"], 65536, "{c}");
        let fresh = super::openclaw_config(serde_json::Value::Null, "http://h:1", Some("k"), 4096);
        assert_eq!((fresh["models"]["mode"].as_str(), fresh["models"]["providers"]["eomoe"]["apiKey"].as_str()), (Some("merge"), Some("k")), "{fresh}");
    }

    #[test]
    fn hermes_config_points_model_at_server_and_keeps_user_settings() {
        let user: serde_yaml::Value = serde_yaml::from_str("model:\n  default: gpt-5\n  provider: openrouter\ndisplay:\n  skin: mono\n").unwrap();
        let c = super::hermes_config(user, "http://127.0.0.1:8091", None);
        assert_eq!(c["display"]["skin"].as_str(), Some("mono"));
        let m = &c["model"];
        assert_eq!((m["provider"].as_str(), m["default"].as_str(), m["base_url"].as_str(), m["api_key"].as_str()), (Some("custom"), Some("local-code"), Some("http://127.0.0.1:8091/v1"), Some("local")));
        let fresh = super::hermes_config(serde_yaml::Value::Null, "http://h:1", Some("k"));
        assert_eq!(fresh["model"]["api_key"].as_str(), Some("k"));
    }

    #[test]
    fn server_ctx_reads_v1_models_meta() {
        use std::io::{Read, Write};
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", l.local_addr().unwrap());
        std::thread::spawn(move || {
            let (mut c, _) = l.accept().unwrap();
            let _request = c.read(&mut [0; 4096]).unwrap();
            let body = r#"{"data":[{"id":"local-code","meta":{"n_vocab":1,"n_ctx":65536}}]}"#;
            write!(c, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        });
        assert_eq!(super::server_ctx(&base, None), Some(65536));
        assert_eq!(super::server_ctx("http://127.0.0.1:1", None), None, "server down");
    }

    #[test]
    fn about_lists_every_dependency() {
        // Stale after a dependency change? Regenerate: sh tools/gen_about.sh
        let toml = include_str!("../Cargo.toml");
        let deps = toml.split("[dependencies]").nth(1).unwrap().split("\n[").next().unwrap();
        for name in deps.lines().filter_map(|l| l.split_once(" = ")).map(|(n, _)| n.trim()) {
            assert!(super::ABOUT.lines().any(|l| l.starts_with(&format!("{name} v"))), "{name} missing from src/about.txt");
        }
        for c in ["ggml", "Qwen3-Coder", "Apache-2.0"] {
            assert!(super::ABOUT.contains(c), "{c}");
        }
    }
}
