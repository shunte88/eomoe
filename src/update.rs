//! Release check at `serve` start (config `update: off | notify | auto`, default notify).
//! One anonymous GET of the latest GitHub release: no user data is sent. `auto` also downloads
//! this platform's archive, checks it against the release's SHA256SUMS and swaps the binary in
//! place; the running server keeps the old one until it restarts. Package managers should set
//! `off`. Source builds (the binary under a `target` directory) never self-replace.

use std::path::{Path, PathBuf};
use std::process::Command as Proc;

const REPO: &str = "shunte88/eomoe";
const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Off,
    Notify,
    Auto,
}

impl std::str::FromStr for Mode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "off" => Ok(Mode::Off),
            "notify" => Ok(Mode::Notify),
            "auto" => Ok(Mode::Auto),
            _ => Err(format!("update: expected off, notify or auto, got {s:?}")),
        }
    }
}

/// `v1.2.3` newer than `cur` (`1.2.3`)? Pre-release tags (`-rc1`) are never offered.
fn newer(tag: &str, cur: &str) -> bool {
    let parse = |s: &str| -> Option<Vec<u64>> { s.trim_start_matches('v').split('.').map(|p| p.parse().ok()).collect() };
    matches!((parse(tag), parse(cur)), (Some(t), Some(c)) if t > c)
}

/// The release asset name for this build, as `release.yml` packages it.
fn asset(tag: &str) -> Option<String> {
    let plat = match (std::env::consts::OS, std::env::consts::ARCH) {
        ("linux", "x86_64") => "linux-x86_64.tar.gz",
        ("linux", "aarch64") => "linux-aarch64.tar.gz",
        ("windows", "x86_64") => "windows-x86_64.zip",
        _ => return None,
    };
    Some(format!("eomoe-{tag}-{plat}"))
}

/// The sha256 that `sums` (sha256sum output) lists for `name`.
fn sum_for<'a>(sums: &'a str, name: &str) -> Option<&'a str> {
    sums.lines().find_map(|l| l.split_once(char::is_whitespace).filter(|(_, n)| n.trim_start().trim_start_matches('*') == name).map(|(h, _)| h))
}

/// Run the check off the serving path; failures only log.
pub fn spawn(mode: Mode, home: PathBuf) {
    if mode == Mode::Off {
        return;
    }
    std::thread::spawn(move || {
        if let Err(e) = check(mode, &home) {
            log::debug!("update check: {e}");
        }
    });
}

fn check(mode: Mode, home: &Path) -> Result<(), String> {
    let body = ureq::get(&format!("https://api.github.com/repos/{REPO}/releases/latest"))
        .set("User-Agent", "eomoe")
        .timeout(std::time::Duration::from_secs(10))
        .call()
        .map_err(|e| e.to_string())?
        .into_string()
        .map_err(|e| e.to_string())?;
    let rel: serde_json::Value = serde_json::from_str(&body).map_err(|e| e.to_string())?;
    let tag = rel["tag_name"].as_str().ok_or("no tag_name")?;
    if !newer(tag, VERSION) {
        return Ok(());
    }
    let url = rel["html_url"].as_str().unwrap_or("");
    if mode == Mode::Notify {
        log::warn!("eomoe {tag} is available (this is v{VERSION}): {url}  [config update: off|notify|auto]");
        return Ok(());
    }
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    if exe.components().any(|c| c.as_os_str() == "target") {
        log::warn!("eomoe {tag} is available (this is v{VERSION}, a source build: not replaced): {url}");
        return Ok(());
    }
    install(&rel, tag, &exe, &home.join("update"))?;
    log::warn!("eomoe {tag} installed to {} (checksum verified); restart the server to use it", exe.display());
    Ok(())
}

fn install(rel: &serde_json::Value, tag: &str, exe: &Path, dir: &Path) -> Result<(), String> {
    let name = asset(tag).ok_or("no release build for this platform")?;
    let link = |n: &str| rel["assets"].as_array().and_then(|a| a.iter().find(|x| x["name"] == n)).and_then(|x| x["browser_download_url"].as_str()).map(str::to_owned);
    let (url, sums_url) = (link(&name).ok_or(format!("{name} not in release"))?, link("SHA256SUMS").ok_or("SHA256SUMS not in release")?);
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let sums = ureq::get(&sums_url).set("User-Agent", "eomoe").call().map_err(|e| e.to_string())?.into_string().map_err(|e| e.to_string())?;
    let want = sum_for(&sums, &name).ok_or(format!("{name} not in SHA256SUMS"))?.to_ascii_lowercase();
    let file = dir.join(&name);
    run(Proc::new("curl").args(["--fail", "--silent", "--location", "--output"]).arg(&file).arg(&url))?;
    if sha256(&file)? != want {
        return Err(format!("{name}: checksum mismatch, not installed"));
    }
    // bsdtar (Windows 10+) reads zip as well as tar.gz.
    run(Proc::new("tar").arg("-xf").arg(&file).arg("-C").arg(dir))?;
    let new = dir.join(name.trim_end_matches(".tar.gz").trim_end_matches(".zip")).join(exe.file_name().ok_or("exe name")?);
    // Rename, never overwrite, the running binary (Windows refuses that); the old one stays
    // beside it as .old until the next update.
    let old = exe.with_extension("old");
    let _ = std::fs::remove_file(&old);
    std::fs::rename(exe, &old).map_err(|e| format!("{}: {e}", exe.display()))?;
    if let Err(e) = std::fs::copy(&new, exe) {
        let _ = std::fs::rename(&old, exe);
        return Err(format!("{}: {e}", exe.display()));
    }
    let _ = std::fs::remove_dir_all(dir);
    Ok(())
}

fn run(cmd: &mut Proc) -> Result<(), String> {
    let st = cmd.status().map_err(|e| format!("{cmd:?}: {e}"))?;
    if st.success() { Ok(()) } else { Err(format!("{cmd:?} failed: {st}")) }
}

/// Lower-case hex sha256 via the platform's tool (sha256sum; certutil on Windows).
fn sha256(f: &Path) -> Result<String, String> {
    let out = if cfg!(windows) { Proc::new("certutil").arg("-hashfile").arg(f).arg("SHA256").output() } else { Proc::new("sha256sum").arg(f).output() }
        .map_err(|e| e.to_string())?;
    let text = String::from_utf8_lossy(&out.stdout);
    // sha256sum: "<hex>  <file>"; certutil: a header line, then the hex (older versions spaced).
    text.lines()
        .map(|l| l.split_whitespace().next().unwrap_or("").to_owned())
        .chain(text.lines().map(|l| l.replace(' ', "")))
        .find(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit()))
        .map(|h| h.to_ascii_lowercase())
        .ok_or(format!("sha256 of {}: no hash in output", f.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_newer_stable_releases() {
        assert!(newer("v0.3.0", "0.2.0"));
        assert!(newer("v0.2.10", "0.2.9"));
        assert!(newer("v1.0.0", "0.9.9"));
        assert!(!newer("v0.2.0", "0.2.0"));
        assert!(!newer("v0.1.9", "0.2.0"));
        assert!(!newer("v0.3.0-rc1", "0.2.0"));
    }

    #[test]
    fn checksum_line_for_asset() {
        let sums = "aa11  eomoe-v0.3.0-linux-x86_64.tar.gz\nbb22 *eomoe-v0.3.0-windows-x86_64.zip\n";
        assert_eq!(sum_for(sums, "eomoe-v0.3.0-linux-x86_64.tar.gz"), Some("aa11"));
        assert_eq!(sum_for(sums, "eomoe-v0.3.0-windows-x86_64.zip"), Some("bb22"));
        assert_eq!(sum_for(sums, "eomoe-v0.3.0-linux-aarch64.tar.gz"), None);
    }

    /// Network: installs the real latest release over a dummy binary in a temp dir
    /// (download, SHA256SUMS check, extraction, rename-and-copy swap).
    #[test]
    #[ignore = "network"]
    fn installs_latest_release_over_a_binary() {
        let dir = std::env::temp_dir().join(format!("eomoe-update-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let exe = dir.join(if cfg!(windows) { "eomoe.exe" } else { "eomoe" });
        std::fs::write(&exe, b"old").unwrap();
        let body = ureq::get(&format!("https://api.github.com/repos/{REPO}/releases/latest")).set("User-Agent", "eomoe").call().unwrap().into_string().unwrap();
        let rel: serde_json::Value = serde_json::from_str(&body).unwrap();
        install(&rel, rel["tag_name"].as_str().unwrap(), &exe, &dir.join("update")).unwrap();
        assert_eq!(std::fs::read(exe.with_extension("old")).unwrap(), b"old");
        assert!(std::fs::metadata(&exe).unwrap().len() > 1 << 20);
        assert!(!dir.join("update").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn modes_parse() {
        assert_eq!("notify".parse::<Mode>(), Ok(Mode::Notify));
        assert!("yes".parse::<Mode>().is_err());
    }
}
