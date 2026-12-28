//! `eomoe top`: a terminal dashboard that polls the server's `/api/stats` once a second.
//! Plain ANSI repaint, no TUI crate; Ctrl-C quits.

use serde_json::Value;
use std::fmt::Write;

/// Repaint every second until interrupted. VRAM comes from nvidia-smi when the server is local.
pub fn run(base: &str, key: Option<&str>) -> ! {
    let local = base.contains("://127.0.0.1") || base.contains("://localhost");
    let mut prev: Option<(u64, std::time::Instant)> = None;
    loop {
        let screen = match crate::cli::get_json(base, "/api/stats", key) {
            Some(s) => {
                // Generated tokens, finished plus in flight: never decreases, so its rate is live decode.
                let made = s["totals"]["completion_tokens"].as_u64().unwrap_or(0) + s["live_tokens"].as_u64().unwrap_or(0);
                let now = std::time::Instant::now();
                let rate = prev.map_or(0.0, |(g, t)| made.saturating_sub(g) as f64 / (now - t).as_secs_f64());
                prev = Some((made, now));
                render(&s, rate, if local { vram() } else { None })
            }
            None => format!("eomoe top: no server at {base} (retrying)\n"),
        };
        print!("\x1b[H{}\x1b[J", screen.replace('\n', "\x1b[K\n"));
        std::io::Write::flush(&mut std::io::stdout()).ok();
        std::thread::sleep(std::time::Duration::from_secs(1));
    }
}

/// GPU 0 memory used and total, bytes.
fn vram() -> Option<(u64, u64)> {
    let o = std::process::Command::new("nvidia-smi").args(["--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"]).output().ok()?;
    let line = String::from_utf8(o.stdout).ok()?;
    let (u, t) = line.lines().next()?.split_once(',')?;
    Some((u.trim().parse::<u64>().ok()? << 20, t.trim().parse::<u64>().ok()? << 20))
}

fn gb(b: u64) -> String {
    format!("{:.1}", b as f64 / (1u64 << 30) as f64)
}

/// 1234 -> "1.2K", 5_600_000 -> "5.6M".
fn count(n: u64) -> String {
    match n {
        0..1000 => n.to_string(),
        1000..1_000_000 => format!("{:.1}K", n as f64 / 1e3),
        _ => format!("{:.1}M", n as f64 / 1e6),
    }
}

fn dur(s: u64) -> String {
    match s {
        0..60 => format!("{s}s"),
        60..3600 => format!("{}m{:02}s", s / 60, s % 60),
        _ => format!("{}h{:02}m", s / 3600, s % 3600 / 60),
    }
}

/// A finished request's decode tok/s (None for a one-token reply).
fn decode_rate(r: &Value) -> Option<f64> {
    let (n, ms) = (r["completion_tokens"].as_f64()?, r["decode_ms"].as_f64()?);
    (n > 1.0 && ms > 0.0).then_some((n - 1.0) * 1e3 / ms)
}

/// The dashboard for one `/api/stats` reply; `rate` is live decode tok/s.
pub fn render(s: &Value, rate: f64, vram: Option<(u64, u64)>) -> String {
    let u = |k: &str| s[k].as_u64().unwrap_or(0);
    let t = |k: &str| s["totals"][k].as_u64().unwrap_or(0);
    let mut o = String::new();
    let model = s["model"].as_str().unwrap_or("?");
    let version = s["version"].as_str().unwrap_or("?");
    writeln!(o, "eomoe v{version} · {model} · up {} · ctx {} · slots {}", dur(u("uptime_s")), u("ctx"), u("slots")).ok();
    let state = match u("busy") {
        0 => "Ready".to_owned(),
        b => format!("Writing {b} repl{} · {} tokens · {rate:.1} tok/s", if b == 1 { "y" } else { "ies" }, u("live_tokens")),
    };
    writeln!(o, "state   {state}").ok();
    let sys = &s["system"];
    let mut mem = String::new();
    if let Some((used, total)) = vram {
        write!(mem, "vram {} / {} GB   ", gb(used), gb(total)).ok();
    }
    if let (Some(total), Some(avail)) = (sys["ram_total"].as_u64(), sys["ram_available"].as_u64()) {
        write!(mem, "ram {} / {} GB   ", gb(total - avail), gb(total)).ok();
    }
    if let Some(rss) = sys["rss"].as_u64() {
        write!(mem, "rss {} GB", gb(rss)).ok();
    }
    writeln!(o, "memory  {}", mem.trim_end()).ok();
    let (prompt, cached) = (t("prompt_tokens"), t("cached_tokens"));
    let hit = (cached * 100).checked_div(prompt).unwrap_or(0);
    writeln!(o, "totals  {} requests · prompt {} ({hit}% cached) · out {}", t("requests"), count(prompt), count(t("completion_tokens"))).ok();
    let recent = s["recent"].as_array().map_or(&[][..], Vec::as_slice);
    let rates: Vec<f64> = recent.iter().filter_map(decode_rate).collect();
    if let Some(best) = rates.iter().copied().reduce(f64::max) {
        let bars: String = rates.iter().map(|r| ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'][((r / best * 7.0).round() as usize).min(7)]).collect();
        writeln!(o, "decode  {bars}  best {best:.1} tok/s").ok();
    }
    writeln!(o, "\n{:>7} {:>7} {:>7} {:>6} {:>8} {:>8} {:>7}  finish", "age", "prompt", "cached", "out", "prefill", "pp tok/s", "tok/s").ok();
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    for r in recent.iter().rev().take(12) {
        let n = |k: &str| r[k].as_u64().unwrap_or(0);
        let pre = r["prefill_ms"].as_f64().unwrap_or(0.0) / 1e3;
        let pp = (n("prompt_tokens") - n("cached_tokens")) as f64 / pre.max(1e-6);
        let dec = decode_rate(r).map_or("-".into(), |x| format!("{x:.1}"));
        let age = dur(now.saturating_sub(n("at")));
        let finish = r["finish"].as_str().unwrap_or("");
        writeln!(o, "{age:>7} {:>7} {:>7} {:>6} {:>7.1}s {pp:>8.0} {dec:>7}  {finish}", n("prompt_tokens"), n("cached_tokens"), n("completion_tokens"), pre).ok();
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_shows_state_totals_and_recent() {
        let s = serde_json::json!({
            "model": "local-code", "version": "0.5.0", "ctx": 65536, "slots": 1, "busy": 1, "live_tokens": 312, "uptime_s": 3725,
            "totals": {"requests": 3, "prompt_tokens": 20000, "cached_tokens": 15000, "completion_tokens": 1500},
            "recent": [
                {"at": 0, "prompt_tokens": 13179, "cached_tokens": 13162, "completion_tokens": 85, "prefill_ms": 200.0, "decode_ms": 1768.0, "finish": "Stop"},
                {"at": 0, "prompt_tokens": 9, "cached_tokens": 0, "completion_tokens": 1, "prefill_ms": 20.0, "decode_ms": 0.0, "finish": "Length"},
            ],
            "system": {"ram_total": 64u64 << 30, "ram_available": 40u64 << 30, "rss": 3u64 << 30},
        });
        let o = render(&s, 28.44, Some((7 << 30, 8 << 30)));
        for want in ["up 1h02m", "ctx 65536", "Writing 1 reply · 312 tokens · 28.4 tok/s", "vram 7.0 / 8.0 GB", "ram 24.0 / 64.0 GB", "rss 3.0 GB", "3 requests · prompt 20.0K (75% cached) · out 1.5K", "best 47.5 tok/s", "Stop", "Length"] {
            assert!(o.contains(want), "missing {want:?} in:\n{o}");
        }
        // Newest first: the one-token reply (no decode rate) is the first row.
        let rows: Vec<&str> = o.lines().skip_while(|l| !l.contains("finish")).skip(1).collect();
        assert!(rows[0].ends_with("Length") && rows[0].contains(" - "), "{o}");
        assert!(render(&serde_json::json!({"busy": 0}), 0.0, None).contains("state   Ready"));
    }
}
