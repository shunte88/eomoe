use clap::Parser;
use eomoe::cli::{self, Command};
use eomoe::{config::EomoeConfig, gguf::Gguf, gpu::GpuModel, server, template::ChatTemplate, tokenizer::Tokenizer};

fn main() {
    if let Err(e) = run() {
        eprintln!("eomoe: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args = cli::CliArgs::parse();
    let config = match &args.config {
        Some(p) => EomoeConfig::load(p)?,
        None => EomoeConfig::default(),
    };
    // RUST_LOG still wins over the config file.
    let level = config.logging.level.as_deref().unwrap_or("info");
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or(level)).init();

    match &args.command {
        Command::Install => cli::install(),
        Command::About => {
            print!("{}", cli::ABOUT);
            Ok(())
        }
        Command::Check(a) => cli::check(a),
        Command::Codex(a) => cli::codex(a),
        Command::Claude(a) => cli::claude(a),
        Command::Opencode(a) => cli::opencode(a),
        Command::Top(a) => cli::top(a),
        Command::Openclaw(a) => cli::openclaw(a),
        Command::Hermes(a) => cli::hermes(a),
        Command::Grok(a) => cli::grok(a),
        Command::Serve(a) => {
            let s = config.resolve_serve(a)?;
            log::info!("model={} ctx={} cache={:?} MiB moeexperts={:?} kv={:?} parallel={} cache_ram={}MiB api_keys={} https={}", s.model.display(), s.ctx_size, s.cache_mib, s.moe_experts, s.kv_type, s.parallel, s.cache_ram >> 20, s.api_keys.len(), s.tls.is_some());
            if !(1..=eomoe::gpu::MAX_SEQ).contains(&s.parallel) {
                return Err(format!("--parallel must be 1..={}", eomoe::gpu::MAX_SEQ));
            }
            eomoe::update::spawn(s.update, cli::home());
            let g = Gguf::open(&s.model)?;
            let (tok, tpl) = (Tokenizer::from_gguf(&g)?, ChatTemplate::from_gguf(&g)?);
            let (path, ctx, cache, par, moe, kvt, lora) = (s.model.clone(), s.ctx_size, s.cache_mib.unwrap_or(usize::MAX >> 20), s.parallel, s.moe_experts, s.kv_type, s.lora.clone());
            let limits = server::Limits { max_body: s.max_request_mb << 20, queue: s.queue_limit, timeout: s.req_timeout.map(std::time::Duration::from_secs), think_budget: s.reasoning_budget };
            // The engine is built on, and stays on, the server's model thread.
            let (alias, ollama) = (s.alias.clone(), server::ollama::describe(&g, &s.model));
            let app = if g.str("general.architecture") == Some("nemotron_h_moe") {
                if lora.is_some() {
                    return Err("--lora: not supported for nemotron_h_moe".into());
                }
                // ponytail: one sequence, no expert-count override; add when the engine batches.
                if par != 1 || moe.is_some() || s.cache_mib.is_some() || s.cache_ram > 0 || kvt != Default::default() {
                    log::warn!("nemotron_h_moe: serving one sequence with the model's expert count and f16 KV (--parallel / --moe-experts / --cache-mib / --cache-ram / --kv-type ignored)");
                }
                server::App::new(tok, tpl, alias, ollama, s.cache_ram, limits, move || eomoe::nemotron_gpu::GpuModel::new(Gguf::open(&path)?, ctx))?
            } else {
                server::App::new(tok, tpl, alias, ollama, s.cache_ram, limits, move || {
                    let mut g = Gguf::open(&path)?;
                    if let Some((f, scale)) = &lora {
                        g.attach_lora(f, *scale)?;
                        log::info!("LoRA {}: {} matrices at scale {scale}, merged as Q8_0", f.display(), g.lora.len());
                    }
                    let mut m = GpuModel::with_kv(g, ctx, cache, par, kvt)?;
                    m.set_n_seq(par);
                    if let Some(n) = moe {
                        m.set_n_expert_used(n)?;
                    }
                    Ok(m)
                })?
            };
            let rt = tokio::runtime::Runtime::new().map_err(|e| e.to_string())?;
            rt.block_on(server::serve(app, &s.host, s.port, s.api_keys, s.tls))
        }
    }
}
