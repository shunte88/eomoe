//! Configuration for `serve`. Precedence: CLI flag / env var > YAML config file > default.

use serde::Deserialize;
use std::path::{Path, PathBuf};

use crate::cli::ServeArgs;

/// Fits a stock Claude Code prompt (~19K tokens); with the f16 KV cache it costs what 16K did in f32.
pub const DEFAULT_CTX: usize = 32768;

/// Top-level YAML config. Every key is optional; unknown keys are ignored.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct EomoeConfig {
    pub model: ModelSection,
    pub server: ServerSection,
    pub logging: LoggingSection,
    /// Release check at `serve` start: off | notify | auto.
    pub update: Option<crate::update::Mode>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct ModelSection {
    pub path: Option<PathBuf>,
    pub ctx_size: Option<usize>,
    pub cache_mib: Option<usize>,
    pub moe_experts: Option<usize>,
    pub kv_type: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct ServerSection {
    pub host: Option<String>,
    pub port: Option<u16>,
    pub alias: Option<String>,
    pub parallel: Option<usize>,
    pub cache_ram: Option<i64>,
    pub max_request_mb: Option<usize>,
    pub queue_limit: Option<usize>,
    pub req_timeout: Option<u64>,
    pub reasoning_budget: Option<i64>,
    pub api_key: Option<String>,
    pub api_key_file: Option<PathBuf>,
    pub ssl_key_file: Option<PathBuf>,
    pub ssl_cert_file: Option<PathBuf>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct LoggingSection {
    pub level: Option<String>,
}

/// Fully resolved settings for `serve`.
#[derive(Debug)]
pub struct ServeSettings {
    pub model: PathBuf,
    pub ctx_size: usize,
    /// None: all free VRAM.
    pub cache_mib: Option<usize>,
    /// None: the model's own experts per token.
    pub moe_experts: Option<usize>,
    pub kv_type: crate::gpu::KvType,
    /// LoRA adapter and scale (CLI only).
    pub lora: Option<(PathBuf, f32)>,
    pub host: String,
    pub port: u16,
    pub alias: String,
    pub parallel: usize,
    /// Host-RAM prompt cache in bytes; 0 off.
    pub cache_ram: usize,
    /// Request body limit in MiB.
    pub max_request_mb: usize,
    /// Requests waiting beyond `parallel`; None: no limit.
    pub queue_limit: Option<usize>,
    /// Seconds per request; None: no limit.
    pub req_timeout: Option<u64>,
    /// Thinking tokens per reply; None: no limit.
    pub reasoning_budget: Option<usize>,
    /// Empty: no auth.
    pub api_keys: Vec<String>,
    /// (key, cert): serve HTTPS.
    pub tls: Option<(PathBuf, PathBuf)>,
    pub update: crate::update::Mode,
}

impl EomoeConfig {
    pub fn load(path: &Path) -> Result<Self, String> {
        let content = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        serde_yaml::from_str(&content).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn resolve_serve(&self, cli: &ServeArgs) -> Result<ServeSettings, String> {
        let (m, s) = (&self.model, &self.server);
        // As llama-server: comma-separated keys, plus a file's lines that aren't `#` comments.
        let mut api_keys: Vec<String> = cli.api_key.as_ref().or(s.api_key.as_ref()).map_or(vec![], |k| k.split(',').filter(|k| !k.is_empty()).map(str::to_owned).collect());
        if let Some(f) = cli.api_key_file.as_ref().or(s.api_key_file.as_ref()) {
            let text = std::fs::read_to_string(f).map_err(|e| format!("{}: {e}", f.display()))?;
            api_keys.extend(text.lines().filter(|l| !l.is_empty() && !l.starts_with('#')).map(str::to_owned));
        }
        let tls = match (cli.ssl_key_file.clone().or_else(|| s.ssl_key_file.clone()), cli.ssl_cert_file.clone().or_else(|| s.ssl_cert_file.clone())) {
            (Some(k), Some(c)) => Some((k, c)),
            (None, None) => None,
            _ => return Err("HTTPS needs both --ssl-key-file and --ssl-cert-file".into()),
        };
        Ok(ServeSettings {
            model: cli.model.clone().or_else(|| m.path.clone()).unwrap_or_else(crate::cli::default_model),
            ctx_size: cli.ctx_size.or(m.ctx_size).unwrap_or(DEFAULT_CTX),
            cache_mib: cli.cache_mib.or(m.cache_mib),
            moe_experts: cli.moe_experts.or(m.moe_experts),
            kv_type: cli.kv_type.as_ref().or(m.kv_type.as_ref()).map_or(Ok(Default::default()), |t| t.parse())?,
            lora: cli.lora.clone().map(|p| (p, cli.lora_scale.unwrap_or(1.0))),
            max_request_mb: cli.max_request_mb.or(s.max_request_mb).unwrap_or(32),
            queue_limit: cli.queue_limit.or(s.queue_limit),
            req_timeout: cli.req_timeout.or(s.req_timeout),
            // ponytail: one budget for every request; a long Qwen3.6 think hit Claude Code's 32K
            // max_tokens (soak 2026-11-29). Per-request budgets (thinking.budget_tokens) if needed.
            reasoning_budget: usize::try_from(cli.reasoning_budget.or(s.reasoning_budget).unwrap_or(8192)).ok().filter(|&n| n > 0),
            host: cli.host.clone().or_else(|| s.host.clone()).unwrap_or_else(|| "127.0.0.1".into()),
            port: cli.port.or(s.port).unwrap_or(8080),
            alias: cli.alias.clone().or_else(|| s.alias.clone()).unwrap_or_else(|| "local-code".into()),
            parallel: cli.parallel.or(s.parallel).unwrap_or(4),
            cache_ram: match cli.cache_ram.or(s.cache_ram).unwrap_or(0) { // off until the 11b GPU gate runs (llama-server: 8192)
                n if n < 0 => usize::MAX,
                n => (n as usize) << 20,
            },
            api_keys,
            tls,
            update: cli.update.or(self.update).unwrap_or(crate::update::Mode::Notify),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_overrides_config_overrides_defaults() {
        let cfg: EomoeConfig = serde_yaml::from_str("model:\n  path: /cfg/model.gguf\n  cache_mib: 2000\nserver:\n  host: 0.0.0.0\n  port: 9000\n").unwrap();
        let cli = ServeArgs { model: None, host: None, port: Some(7000), ctx_size: None, cache_mib: None, moe_experts: None, kv_type: None, parallel: None, cache_ram: None, max_request_mb: None, queue_limit: None, req_timeout: None, reasoning_budget: None, alias: None, api_key: None, api_key_file: None, ssl_key_file: None, ssl_cert_file: None, update: None, lora: None, lora_scale: None };
        let s = cfg.resolve_serve(&cli).unwrap();
        assert_eq!(s.model, PathBuf::from("/cfg/model.gguf")); // config
        assert_eq!(s.cache_mib, Some(2000)); // config
        assert_eq!(s.host, "0.0.0.0"); // config
        assert_eq!(s.port, 7000); // CLI beats config
        assert_eq!((s.ctx_size, s.alias.as_str()), (DEFAULT_CTX, "local-code")); // defaults
        assert_eq!(EomoeConfig::default().resolve_serve(&cli).unwrap().cache_mib, None);
        use crate::update::Mode;
        assert_eq!(EomoeConfig::default().resolve_serve(&cli).unwrap().update, Mode::Notify); // default: notify, never auto
        let off: EomoeConfig = serde_yaml::from_str("update: off\n").unwrap();
        assert_eq!(off.resolve_serve(&cli).unwrap().update, Mode::Off);
        use crate::gpu::KvType;
        assert_eq!(off.resolve_serve(&cli).unwrap().kv_type, KvType::Q8); // default
        let f16: EomoeConfig = serde_yaml::from_str("model:\n  kv_type: f16\n").unwrap();
        assert_eq!(f16.resolve_serve(&cli).unwrap().kv_type, KvType::F16);
        assert_eq!(f16.resolve_serve(&ServeArgs { kv_type: Some("q4_0".into()), ..cli.clone() }).unwrap().kv_type, KvType::Q4); // CLI beats config
        assert!(f16.resolve_serve(&ServeArgs { kv_type: Some("q5".into()), ..cli.clone() }).is_err());
        assert_eq!(off.resolve_serve(&ServeArgs { update: Some(Mode::Auto), ..cli }).unwrap().update, Mode::Auto);
    }

    /// Keys as llama-server reads them: CSV from the flag plus the file's non-comment lines.
    #[test]
    fn api_keys_from_flag_and_file() {
        let f = std::env::temp_dir().join(format!("eomoe-keys-{}", std::process::id()));
        std::fs::write(&f, "# team keys\nk3\n\nk4\n").unwrap();
        let cli = ServeArgs { model: None, host: None, port: None, ctx_size: None, cache_mib: None, moe_experts: None, kv_type: None, parallel: None, cache_ram: None, max_request_mb: None, queue_limit: None, req_timeout: None, reasoning_budget: None, alias: None, api_key: Some("k1,,k2".into()), api_key_file: Some(f.clone()), ssl_key_file: None, ssl_cert_file: Some("c.pem".into()), update: None, lora: None, lora_scale: None };
        let cfg = EomoeConfig::default();
        assert!(cfg.resolve_serve(&cli).is_err(), "cert without key");
        let cli = ServeArgs { ssl_cert_file: None, ..cli };
        assert_eq!(cfg.resolve_serve(&cli).unwrap().api_keys, ["k1", "k2", "k3", "k4"]);
        std::fs::remove_file(f).ok();
    }

    #[test]
    fn example_config_parses() {
        let cfg: EomoeConfig = serde_yaml::from_str(include_str!("../config.example.yaml")).unwrap();
        assert!(cfg.model.path.is_some());
    }
}
