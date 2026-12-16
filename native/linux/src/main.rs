//! LittleBoy AI native launcher (Linux).
//!
//! The backend always runs in a container through the Docker Engine API. Kiri is
//! preferred when its Docker context is present; any other Docker-compatible
//! engine works too. The host side only needs this small binary and a browser.

use std::env;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, UNIX_EPOCH};

const APP: &str = "LittleBoy AI";
const CONTAINER: &str = "littleboy-ai";
const IMAGE: &str = "littleboy-ai:local";
const DEFAULT_URL: &str = "http://127.0.0.1:8765/";
const HEALTH_TIMEOUT: Duration = Duration::from_secs(180);
const REPO_API: &str = "https://api.github.com/repos/raksmeykang/LittleBoy_AI/commits/main";
const REPO_TARBALL: &str = "https://github.com/raksmeykang/LittleBoy_AI/archive/refs/heads/main.tar.gz";
const SHA_FILE: &str = ".littleboy-remote-sha";

const CHROMIUM_BROWSERS: &[&str] = &[
    "google-chrome-stable",
    "google-chrome",
    "chromium",
    "chromium-browser",
    "microsoft-edge",
    "brave-browser",
    "vivaldi",
];

#[derive(Clone, Copy, PartialEq)]
enum BrowserKind {
    Chromium,
    Firefox,
    Xdg,
}

struct Engine {
    program: String,
    context: Option<String>,
}

impl Engine {
    fn detect() -> Engine {
        let program = env::var("LITTLEBIT_DOCKER").unwrap_or_else(|_| "docker".to_string());
        let context = env::var("LITTLEBIT_DOCKER_CONTEXT").ok().or_else(|| {
            let output = Command::new(&program)
                .args(["context", "ls", "--format", "{{.Name}}"])
                .output()
                .ok()?;
            if !output.status.success() {
                return None;
            }
            let names = String::from_utf8_lossy(&output.stdout);
            names
                .lines()
                .any(|line| line.trim() == "kiri")
                .then(|| "kiri".to_string())
        });
        Engine { program, context }
    }

    fn command(&self) -> Command {
        let mut command = Command::new(&self.program);
        if let Some(context) = &self.context {
            command.args(["--context", context]);
        }
        command
    }

    fn compose(&self, root: &Path) -> Command {
        let mut command = self.command();
        command
            .arg("compose")
            .arg("--project-name")
            .arg("littleboy-ai")
            .arg("--file")
            .arg(root.join("docker-compose.yml"));

        // Manual model directories live on the host. Mount them into the
        // container and point the backend at their container paths.
        let (llm, media) = read_host_dirs();
        if let Some(path) = llm {
            command
                .env("LITTLEBIT_LLM_MODELS_HOST_DIR", path)
                .env("LITTLEBIT_LLM_MODELS_DIR", "/host/llm-models");
        }
        if let Some(path) = media {
            command
                .env("LITTLEBIT_COMFY_MODELS_HOST_DIR", path)
                .env("LITTLEBIT_COMFYUI_MODELS_DIR", "/host/comfy-models");
        }
        command
    }

    fn label(&self) -> String {
        match &self.context {
            Some(context) => format!("{} (context: {})", self.program, context),
            None => self.program.clone(),
        }
    }

    fn reachable(&self) -> bool {
        self.command()
            .arg("version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|status| status.success())
            .unwrap_or(false)
    }

    fn image_exists(&self) -> bool {
        self.command()
            .args(["image", "inspect", IMAGE])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|status| status.success())
            .unwrap_or(false)
    }

    fn container_state(&self) -> Option<String> {
        let output = self
            .command()
            .args(["inspect", "--format", "{{.State.Status}}", CONTAINER])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let state = String::from_utf8_lossy(&output.stdout).trim().to_string();
        (!state.is_empty()).then_some(state)
    }
}

fn note(message: &str) {
    println!("{APP}: {message}");
}

fn fail(message: &str) {
    eprintln!("{APP}: {message}");
}

fn find_root() -> Option<PathBuf> {
    if let Ok(raw) = env::var("LITTLEBIT_ROOT") {
        let root = PathBuf::from(raw);
        if root.join("docker-compose.yml").is_file() && root.join("littlebit_launcher").is_dir() {
            return Some(root);
        }
    }

    let mut starts = Vec::new();
    if let Ok(dir) = env::current_dir() {
        starts.push(dir);
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(parent) = exe.parent() {
            starts.push(parent.to_path_buf());
        }
    }

    for start in starts {
        let mut dir = start;
        loop {
            if dir.join("docker-compose.yml").is_file() && dir.join("littlebit_launcher").is_dir() {
                return Some(dir);
            }
            match dir.parent() {
                Some(parent) => dir = parent.to_path_buf(),
                None => break,
            }
        }
    }
    None
}

fn walk_stamp(path: &Path, stamp: &mut u64) {
    if let Ok(metadata) = fs::metadata(path) {
        if let Ok(modified) = metadata.modified() {
            if let Ok(elapsed) = modified.duration_since(UNIX_EPOCH) {
                *stamp = (*stamp).max(elapsed.as_secs());
            }
        }
    }
    if path.is_dir() {
        if let Ok(entries) = fs::read_dir(path) {
            for entry in entries.flatten() {
                walk_stamp(&entry.path(), stamp);
            }
        }
    }
}

/// Newest modification time of the files baked into the container image.
fn source_stamp(root: &Path) -> u64 {
    let mut stamp = 0;
    for name in [
        "Dockerfile",
        "docker-compose.yml",
        "requirements.txt",
        "requirements-llama.txt",
        "requirements-mlx.txt",
    ] {
        walk_stamp(&root.join(name), &mut stamp);
    }
    walk_stamp(&root.join("littlebit_launcher"), &mut stamp);
    stamp
}

fn image_stamp(engine: &Engine) -> Option<u64> {
    let output = engine
        .command()
        .args([
            "image",
            "inspect",
            "--format",
            "{{index .Config.Labels \"littleboy.source-stamp\"}}",
            IMAGE,
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8_lossy(&output.stdout).trim().parse().ok()
}

fn run(command: &mut Command) -> bool {
    match command.status() {
        Ok(status) => status.success(),
        Err(error) => {
            fail(&format!("could not run {command:?}: {error}"));
            false
        }
    }
}

fn parse_http_url(url: &str) -> Option<(String, u16, String)> {
    let rest = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
        .unwrap_or(url);
    let (authority, path) = match rest.find('/') {
        Some(index) => (&rest[..index], &rest[index..]),
        None => (rest, "/"),
    };
    let (host, port) = match authority.rsplit_once(':') {
        Some((host, port)) if !host.ends_with(']') => (host.to_string(), port.parse().ok()?),
        _ => (authority.to_string(), 80),
    };
    Some((host, port, path.to_string()))
}

fn healthy(url: &str) -> bool {
    let Some((host, port, _)) = parse_http_url(url) else {
        return false;
    };
    let Ok(addresses) = format!("{host}:{port}").to_socket_addrs() else {
        return false;
    };

    for address in addresses {
        let Ok(mut stream) = TcpStream::connect_timeout(&address, Duration::from_secs(2)) else {
            continue;
        };
        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
        let request = format!(
            "GET /api/health HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n"
        );
        if stream.write_all(request.as_bytes()).is_err() {
            continue;
        }
        let mut buffer = [0u8; 256];
        let count = stream.read(&mut buffer).unwrap_or(0);
        let head = String::from_utf8_lossy(&buffer[..count]);
        if head.starts_with("HTTP/1.1 200") || head.starts_with("HTTP/1.0 200") {
            return true;
        }
    }
    false
}

fn wait_healthy(url: &str) -> bool {
    let started = Instant::now();
    while started.elapsed() < HEALTH_TIMEOUT {
        if healthy(url) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(500));
    }
    false
}

fn find_in_path(name: &str) -> Option<PathBuf> {
    let path = env::var_os("PATH")?;
    for directory in env::split_paths(&path) {
        let candidate = directory.join(name);
        if candidate.is_file()
            && fs::metadata(&candidate)
                .map(|meta| meta.permissions().mode() & 0o111 != 0)
                .unwrap_or(false)
        {
            return Some(candidate);
        }
    }
    None
}

fn browser_kind(name: &str) -> BrowserKind {
    let lower = name.to_ascii_lowercase();
    if lower.contains("firefox") {
        BrowserKind::Firefox
    } else if lower == "xdg-open" {
        BrowserKind::Xdg
    } else {
        BrowserKind::Chromium
    }
}

fn launcher_data_dir() -> PathBuf {
    if let Ok(raw) = env::var("LITTLEBIT_LAUNCHER_HOME") {
        return PathBuf::from(raw);
    }
    let base = env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|home| PathBuf::from(home).join(".local/share")))
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("littleboy-ai")
}

fn host_dirs_file() -> PathBuf {
    launcher_data_dir().join("model-dirs.txt")
}

fn read_host_dirs() -> (Option<String>, Option<String>) {
    let mut llm = None;
    let mut media = None;
    if let Ok(text) = fs::read_to_string(host_dirs_file()) {
        for line in text.lines() {
            if let Some((key, value)) = line.split_once('=') {
                let value = value.trim().to_string();
                if value.is_empty() {
                    continue;
                }
                match key.trim() {
                    "llm" => llm = Some(value),
                    "media" => media = Some(value),
                    _ => {}
                }
            }
        }
    }
    (llm, media)
}

fn save_host_dirs(llm: Option<String>, media: Option<String>) -> std::io::Result<()> {
    let path = host_dirs_file();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut text = String::new();
    if let Some(value) = llm {
        text.push_str(&format!("llm={value}\n"));
    }
    if let Some(value) = media {
        text.push_str(&format!("media={value}\n"));
    }
    fs::write(path, text)
}

fn firefox_profile() -> PathBuf {
    let profile = launcher_data_dir().join("firefox-profile");
    if let Err(error) = fs::create_dir_all(&profile) {
        fail(&format!("could not create Firefox profile: {error}"));
        return profile;
    }
    let prefs = concat!(
        "user_pref(\"browser.shell.checkDefaultBrowser\", false);\n",
        "user_pref(\"browser.startup.homepage\", \"about:blank\");\n",
        "user_pref(\"browser.taskbarTabs.enabled\", true);\n",
    );
    let _ = fs::write(profile.join("user.js"), prefs);
    profile
}

fn open_app(url: &str, requested: Option<&str>) {
    let chosen = requested
        .map(str::to_string)
        .or_else(|| {
            CHROMIUM_BROWSERS
                .iter()
                .find_map(|name| find_in_path(name).map(|_| (*name).to_string()))
        })
        .or_else(|| find_in_path("firefox").map(|_| "firefox".to_string()))
        .or_else(|| find_in_path("xdg-open").map(|_| "xdg-open".to_string()));

    let Some(browser) = chosen else {
        fail("no browser found; set LITTLEBIT_BROWSER to a Chromium or Firefox executable");
        return;
    };

    let mut command = Command::new(&browser);
    match browser_kind(&browser) {
        BrowserKind::Chromium => {
            command.args([
                format!("--app={url}"),
                "--window-size=1280,860".to_string(),
                "--window-position=80,60".to_string(),
                "--no-first-run".to_string(),
                "--no-default-browser-check".to_string(),
                "--class=littleboy-ai".to_string(),
            ]);
        }
        BrowserKind::Firefox => {
            let mode = env::var("LITTLEBIT_FIREFOX_MODE").unwrap_or_else(|_| "kiosk".to_string());
            command.arg("--profile").arg(firefox_profile());
            if mode.eq_ignore_ascii_case("window") {
                command.args(["--new-window", url]);
            } else {
                // Firefox on Linux has no native --app flag; kiosk gives a
                // chrome-less window until a PWA is installed with firefoxpwa.
                command.arg("--kiosk").arg(url);
            }
        }
        BrowserKind::Xdg => {
            command.arg(url);
        }
    }

    // Let the app window outlive this short-lived launcher.
    command.process_group(0);
    command.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    match command.spawn() {
        Ok(_) => note(&format!("opened {url} in {browser}")),
        Err(error) => fail(&format!("could not launch {browser}: {error}")),
    }
}

#[derive(Default)]
struct Options {
    command: String,
    no_open: bool,
    no_build: bool,
    browser: Option<String>,
    url: Option<String>,
    llm_dir: Option<String>,
    media_dir: Option<String>,
}

fn parse_args() -> Result<Options, String> {
    let mut options = Options {
        command: "start".to_string(),
        ..Options::default()
    };
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => return Err("help".to_string()),
            "-V" | "--version" => return Err("version".to_string()),
            "--no-open" => options.no_open = true,
            "--no-build" => options.no_build = true,
            "--browser" => {
                options.browser = Some(args.next().ok_or("--browser needs a value")?);
            }
            "--url" => {
                options.url = Some(args.next().ok_or("--url needs a value")?);
            }
            "--llm-dir" => {
                options.llm_dir = Some(args.next().ok_or("--llm-dir needs a value")?);
            }
            "--media-dir" => {
                options.media_dir = Some(args.next().ok_or("--media-dir needs a value")?);
            }
            value if value.starts_with('-') => return Err(format!("unknown option: {value}")),
            value => options.command = value.to_string(),
        }
    }
    Ok(options)
}

fn help() {
    println!(
        "\
{APP} native launcher

Usage: littleboy-ai [COMMAND] [OPTIONS]

Commands:
  start       Start the backend container and open the frameless app (default)
  open        Only open the frameless app window
  stop        Stop and remove the backend container
  restart     Stop, then start
  status      Show engine, container and health status
  check-update  Compare the local version with the GitHub repository
  update      Fetch latest sources from GitHub, rebuild and restart
  logs        Follow backend logs
  doctor      Check Kiri/Docker, browser and project prerequisites
  mount-dirs  Set host model directories and restart the backend

Options:
  --no-open       Do not open a browser window after starting
  --no-build      Skip the image build even when the image is missing
  --browser NAME  Use NAME instead of auto-detected browser
  --url URL       Backend URL (default: {DEFAULT_URL})
  --llm-dir DIR   Host directory for downloaded/scanned LLM models
  --media-dir DIR Host directory for ComfyUI media models
  -h, --help      Show this help
  -V, --version   Show version

Environment:
  LITTLEBIT_ROOT             Project directory (auto-detected when omitted)
  LITTLEBIT_URL              Same as --url
  LITTLEBIT_BROWSER          Same as --browser
  LITTLEBIT_DOCKER           Docker-compatible CLI (default: docker)
  LITTLEBIT_DOCKER_CONTEXT   Force a Docker context, e.g. kiri
  LITTLEBIT_BIND             Host bind for port 8765 (default: 127.0.0.1)
  LITTLEBIT_FIREFOX_MODE     kiosk (default) or window
  LITTLEBIT_LAUNCHER_HOME    Launcher profile/data directory
  LITTLEBIT_APP_FILE         Installed app code path (used by source refresh)
"
    );
}

fn is_kiri_engine(engine: &Engine) -> bool {
    engine.context.as_deref() == Some("kiri") || engine.program.contains("kiri")
}

fn kiri_engine_running(kiri: &Path) -> bool {
    if let Ok(output) = Command::new(kiri).args(["engine", "status", "--json"]).output() {
        let text = String::from_utf8_lossy(&output.stdout);
        if text.contains("\"state\":\"running\"") || text.contains("\"awake\":true") {
            return true;
        }
    }
    false
}

fn run_kiri_command(kiri: &Path, args: &[&str]) -> (bool, String) {
    match Command::new(kiri).args(args).output() {
        Ok(output) => {
            let mut msg = String::from_utf8_lossy(&output.stdout).trim().to_string();
            let err = String::from_utf8_lossy(&output.stderr).trim().to_string();
            if !err.is_empty() {
                if !msg.is_empty() { msg.push_str(" | "); }
                msg.push_str(&err);
            }
            (output.status.success(), msg)
        }
        Err(err) => (false, err.to_string()),
    }
}

fn ensure_kiri_running(engine: &Engine) -> bool {
    if !is_kiri_engine(engine) {
        return false;
    }
    let Some(kiri) = find_in_path("kiri") else {
        note("kiri CLI not found; cannot auto-start Kiri engine");
        return false;
    };

    note("checking Kiri service...");
    if kiri_engine_running(&kiri) || engine.reachable() {
        note("Kiri engine is already running");
        return true;
    }

    // Try non-interactive service start first (may work when polkit allows it).
    note("starting Kiri service...");
    let (svc_ok, svc_msg) = run_kiri_command(&PathBuf::from("systemctl"), &["start", "kiri.service"]);
    if !svc_msg.is_empty() {
        for line in svc_msg.lines().take(2) {
            let line = line.trim();
            if !line.is_empty() { note(&format!("systemctl: {line}")); }
        }
    }
    if svc_ok {
        let deadline = Instant::now() + Duration::from_secs(90);
        while Instant::now() < deadline {
            if engine.reachable() || kiri_engine_running(&kiri) {
                if engine.reachable() {
                    note("Kiri engine is ready");
                    return true;
                }
            }
            std::thread::sleep(Duration::from_millis(1000));
        }
    }

    note("starting Kiri engine...");
    let (ok, msg) = run_kiri_command(&kiri, &["engine", "start"]);
    let mut combined = msg.clone();
    if !msg.is_empty() {
        for line in msg.lines().take(3) {
            let line = line.trim();
            if !line.is_empty() {
                note(&format!("kiri: {line}"));
            }
        }
    }
    let lower = combined.to_lowercase();
    let cannot_start = lower.contains("isn't running")
        || lower.contains("open kiri")
        || lower.contains("host-access")
        || lower.contains("sudo kiri daemon");
    if !ok || cannot_start {
        if !cannot_start {
            note("kiri engine start failed; trying 'kiri start'...");
        }
        let (ok2, msg2) = run_kiri_command(&kiri, &["start"]);
        if !msg2.is_empty() {
            for line in msg2.lines().take(2) {
                let line = line.trim();
                if !line.is_empty() {
                    note(&format!("kiri: {line}"));
                }
            }
            if !combined.is_empty() { combined.push_str(" | "); }
            combined.push_str(&msg2);
        }
        let lower2 = combined.to_lowercase();
        let cannot_start2 = lower2.contains("isn't running")
            || lower2.contains("open kiri")
            || lower2.contains("host-access")
            || lower2.contains("sudo kiri daemon");
        if (!ok2 || cannot_start2) && !engine.reachable() && !kiri_engine_running(&kiri) {
            note("Kiri service is not running and cannot be auto-started without privileges.");
            note("Start it once with: sudo systemctl start kiri.service (or open the Kiri app). LittleBoy will not stop Kiri on exit.");
            return false;
        }
    }

    let deadline = Instant::now() + Duration::from_secs(120);
    while Instant::now() < deadline {
        if engine.reachable() {
            note("Kiri engine is ready");
            return true;
        }
        if kiri_engine_running(&kiri) {
            std::thread::sleep(Duration::from_millis(1000));
            if engine.reachable() {
                note("Kiri engine is ready");
                return true;
            }
        }
        std::thread::sleep(Duration::from_millis(1000));
    }
    if engine.reachable() {
        note("Kiri engine is ready");
        return true;
    }
    note("Kiri engine did not become reachable. Start Kiri (sudo systemctl start kiri.service / open Kiri app), then retry.");
    false
}

fn start(root: &Path, engine: &Engine, options: &Options, url: &str) -> i32 {
    if !engine.reachable() {
        let mut recovered = false;
        if is_kiri_engine(engine) {
            recovered = ensure_kiri_running(engine);
        }
        if !recovered && !engine.reachable() {
            fail(&format!(
                "{} is not reachable. Install/start Kiri, or set LITTLEBIT_DOCKER to a working engine.",
                engine.label()
            ));
            return 1;
        }
    }

    if !options.no_build && !engine.image_exists() {
        note("building container image (first run)...");
        let stamp = source_stamp(root).to_string();
        if !run(
            engine
                .compose(root)
                .arg("build")
                .env("LITTLEBIT_SOURCE_STAMP", &stamp),
        ) {
            return 1;
        }
    }

    note("starting backend container...");
    if !run(&mut engine.compose(root).args(["up", "--detach"])) {
        return 1;
    }

    note("waiting for /api/health...");
    if !wait_healthy(url) {
        fail("backend did not become healthy in time; try 'littleboy-ai logs'");
        return 1;
    }
    note(&format!("backend ready at {url}"));

    if !options.no_open {
        open_app(url, options.browser.as_deref());
    }
    0
}

fn http_get(url: &str) -> Option<String> {
    if let Ok(output) = Command::new("curl")
        .args(["-fsSL", "--max-time", "30", url])
        .output()
    {
        if output.status.success() {
            return Some(String::from_utf8_lossy(&output.stdout).into_owned());
        }
    }
    let script = format!(
        "import urllib.request;print(urllib.request.urlopen({url:?}, timeout=30).read().decode())"
    );
    let output = Command::new("python3").args(["-c", &script]).output().ok()?;
    if output.status.success() {
        Some(String::from_utf8_lossy(&output.stdout).into_owned())
    } else {
        None
    }
}

fn extract_sha(body: &str) -> Option<String> {
    for marker in ["\"sha\": \"", "\"sha\":\""] {
        if let Some(index) = body.find(marker) {
            let rest = &body[index + marker.len()..];
            let sha: String = rest
                .chars()
                .take_while(|character| character.is_ascii_hexdigit())
                .take(40)
                .collect();
            if sha.len() == 40 {
                return Some(sha);
            }
        }
    }
    None
}

fn remote_sha() -> Option<String> {
    extract_sha(&http_get(REPO_API)?)
}

fn git_sha(root: &Path) -> Option<String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let sha = String::from_utf8_lossy(&output.stdout).trim().to_string();
    (!sha.is_empty()).then_some(sha)
}

fn sha_path() -> PathBuf {
    launcher_data_dir().join(SHA_FILE)
}

fn stored_sha() -> Option<String> {
    let sha = fs::read_to_string(sha_path()).ok()?.trim().to_string();
    (!sha.is_empty()).then_some(sha)
}

fn bundled_sha(root: &Path) -> Option<String> {
    let sha = fs::read_to_string(root.join(SHA_FILE)).ok()?.trim().to_string();
    (!sha.is_empty()).then_some(sha)
}

fn current_sha(root: &Path) -> Option<String> {
    git_sha(root).or_else(stored_sha).or_else(|| bundled_sha(root))
}

fn write_sha(sha: &str) {
    let path = sha_path();
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let _ = fs::write(path, format!("{sha}\n"));
}

fn download_file(url: &str, path: &Path) -> bool {
    if let Some(target) = path.to_str() {
        if let Ok(status) = Command::new("curl")
            .args(["-fsSL", "--max-time", "120", "-o", target, url])
            .status()
        {
            if status.success() {
                return true;
            }
        }
    }
    let script = format!(
        "import urllib.request;open({path:?},'wb').write(urllib.request.urlopen({url:?},timeout=120).read())"
    );
    match Command::new("python3").args(["-c", &script]).status() {
        Ok(status) => status.success(),
        Err(_) => false,
    }
}

fn copy_dir(source: &Path, destination: &Path) -> std::io::Result<()> {
    fs::create_dir_all(destination)?;
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let from = entry.path();
        let to = destination.join(entry.file_name());
        if entry.metadata()?.is_dir() {
            copy_dir(&from, &to)?;
        } else {
            fs::copy(&from, &to)?;
        }
    }
    Ok(())
}

fn update_sources(root: &Path, remote_sha: &str) -> bool {
    if root.join(".git").exists() {
        note("pulling latest sources from GitHub...");
        let mut pull = Command::new("git");
        pull.arg("-C").arg(root).args(["pull", "--ff-only", "origin", "main"]);
        if !run(&mut pull) {
            return false;
        }
        write_sha(remote_sha);
        return true;
    }

    // Bundled installs have no git checkout: fetch the source archive instead.
    note("downloading latest source from GitHub...");
    let temp = env::temp_dir().join(format!("littleboy-update-{}", std::process::id()));
    let _ = fs::remove_dir_all(&temp);
    if fs::create_dir_all(&temp).is_err() {
        fail("could not create a temporary update directory");
        return false;
    }
    let archive = temp.join("main.tar.gz");
    if !download_file(REPO_TARBALL, &archive) || !run(Command::new("tar").args([
        "-xzf",
        archive.to_str().unwrap_or("main.tar.gz"),
        "-C",
        temp.to_str().unwrap_or("."),
    ])) {
        fail("could not download/extract the GitHub source archive");
        return false;
    }

    let extracted = temp.join("LittleBoy_AI-main");
    for name in [
        "Dockerfile",
        "docker-compose.yml",
        "requirements.txt",
        "requirements-llama.txt",
        "requirements-mlx.txt",
    ] {
        let from = extracted.join(name);
        if from.exists() && fs::copy(&from, root.join(name)).is_err() {
            fail(&format!("could not update {name}; a system-wide install may need root"));
            return false;
        }
    }
    if copy_dir(
        &extracted.join("littlebit_launcher"),
        &root.join("littlebit_launcher"),
    )
    .is_err()
    {
        fail("could not update littlebit_launcher/; a system-wide install may need root");
        return false;
    }

    // Installed bundles keep littleboy_app.py outside the project directory.
    let source_app = extracted.join("native/linux/app/littleboy_app.py");
    let mut candidates = Vec::new();
    if let Ok(configured) = env::var("LITTLEBIT_APP_FILE") {
        candidates.push(PathBuf::from(configured));
    }
    candidates.push(launcher_data_dir().join("littleboy_app.py"));
    candidates.push(PathBuf::from("/usr/share/littleboy-ai/littleboy_app.py"));
    candidates.push(root.join("native/linux/app/littleboy_app.py"));
    for app_file in candidates {
        if app_file.exists() {
            if fs::copy(&source_app, &app_file).is_err() {
                note(&format!("could not refresh app code at {}", app_file.display()));
            } else {
                note(&format!("refreshed app code at {}", app_file.display()));
            }
        }
    }

    write_sha(remote_sha);
    let _ = fs::remove_dir_all(&temp);
    true
}

fn check_update(root: &Path, engine: &Engine) -> i32 {
    if let Some(sha) = remote_sha() {
        println!(
            "{}",
            if current_sha(root).as_deref() == Some(sha.as_str()) {
                "up to date"
            } else {
                "update available"
            }
        );
        println!("local:  {}", current_sha(root).unwrap_or_else(|| "unknown".to_string()));
        println!("remote: {sha}");
        return 0;
    }

    // Offline fallback: compare local sources with the built image label.
    note("GitHub unreachable; comparing local sources with the built image");
    let current = source_stamp(root);
    let built = image_stamp(engine);
    println!(
        "{}",
        if built.map(|stamp| stamp >= current).unwrap_or(false) {
            "up to date"
        } else {
            "update available"
        }
    );
    0
}

fn update(root: &Path, engine: &Engine, options: &Options, url: &str) -> i32 {
    if !engine.reachable() {
        fail(&format!("{} is not reachable", engine.label()));
        return 1;
    }

    if let Some(sha) = remote_sha() {
        if !update_sources(root, &sha) {
            return 1;
        }
    } else {
        note("GitHub unreachable; rebuilding from local sources");
    }

    let stamp = source_stamp(root).to_string();
    note("rebuilding container image...");
    if !run(
        engine
            .compose(root)
            .arg("build")
            .env("LITTLEBIT_SOURCE_STAMP", &stamp),
    ) {
        return 1;
    }

    note("restarting backend...");
    if !run(&mut engine.compose(root).args(["up", "--detach"])) {
        return 1;
    }

    note("waiting for /api/health...");
    if !wait_healthy(url) {
        fail("updated backend did not become healthy; try 'littleboy-ai logs'");
        return 1;
    }
    note(&format!("updated and ready at {url}"));

    if !options.no_open {
        open_app(url, options.browser.as_deref());
    }
    0
}

fn mount_dirs(options: &Options) -> i32 {
    let (mut llm, mut media) = read_host_dirs();
    if let Some(raw) = &options.llm_dir {
        let path = PathBuf::from(raw);
        if raw.trim().is_empty() {
            llm = None;
        } else if !path.is_dir() {
            fail(&format!("LLM model directory does not exist: {}", path.display()));
            return 1;
        } else {
            llm = Some(path.to_string_lossy().into_owned());
        }
    }
    if let Some(raw) = &options.media_dir {
        let path = PathBuf::from(raw);
        if raw.trim().is_empty() {
            media = None;
        } else if !path.is_dir() {
            fail(&format!("ComfyUI model directory does not exist: {}", path.display()));
            return 1;
        } else {
            media = Some(path.to_string_lossy().into_owned());
        }
    }
    if let Err(error) = save_host_dirs(llm, media) {
        fail(&format!("could not save model directories: {error}"));
        return 1;
    }
    note("model directories saved; restarting backend with new mounts");
    0
}

fn doctor(root: &Path, engine: &Engine, url: &str) -> i32 {
    println!("{APP} doctor");
    println!("  project:  {}", root.display());
    println!("  engine:   {}", engine.label());
    println!("  engine ok: {}", if engine.reachable() { "yes" } else { "no" });
    println!("  image:    {}", if engine.image_exists() { "present" } else { "missing" });
    println!(
        "  container: {}",
        engine.container_state().unwrap_or_else(|| "absent".to_string())
    );
    println!("  health:   {}", if healthy(url) { "ok" } else { "unreachable" });
    println!("  url:      {url}");

    let browsers: Vec<&str> = CHROMIUM_BROWSERS
        .iter()
        .copied()
        .filter(|name| find_in_path(name).is_some())
        .chain(
            ["firefox", "xdg-open"]
                .into_iter()
                .filter(|name| find_in_path(name).is_some()),
        )
        .collect();
    println!("  browsers: {}", if browsers.is_empty() { "none found".to_string() } else { browsers.join(", ") });

    if engine.context.is_none() {
        println!();
        println!("Kiri was not detected. On Linux: install Kiri (https://runkiri.com/download),");
        println!("then use `docker context use kiri` or LITTLEBIT_DOCKER_CONTEXT=kiri.");
        println!("Membership of the kiri group is root-equivalent; use it only for trusted users.");
    }
    0
}

fn main() {
    let options = match parse_args() {
        Ok(options) => options,
        Err(message) if message == "help" => {
            help();
            return;
        }
        Err(message) if message == "version" => {
            println!("{APP} launcher {}", env!("CARGO_PKG_VERSION"));
            return;
        }
        Err(message) => {
            fail(&message);
            std::process::exit(2);
        }
    };

    let Some(root) = find_root() else {
        fail("could not find the project (docker-compose.yml + littlebit_launcher/); set LITTLEBIT_ROOT");
        std::process::exit(1);
    };
    let engine = Engine::detect();
    let url = options
        .url
        .clone()
        .or_else(|| env::var("LITTLEBIT_URL").ok())
        .unwrap_or_else(|| DEFAULT_URL.to_string());

    let code = match options.command.as_str() {
        "start" => start(&root, &engine, &options, &url),
        "open" => {
            open_app(&url, options.browser.as_deref());
            0
        }
        "stop" => {
            let mut command = engine.compose(&root);
            command.args(["down", "--remove-orphans"]);
            if run(&mut command) { 0 } else { 1 }
        }
        "restart" => {
            let mut down = engine.compose(&root);
            let _ = run(down.args(["down", "--remove-orphans"]));
            start(&root, &engine, &options, &url)
        }
        "status" => {
            println!(
                "engine:   {} ({})",
                engine.label(),
                if engine.reachable() { "reachable" } else { "unreachable" }
            );
            println!(
                "container: {}",
                engine.container_state().unwrap_or_else(|| "absent".to_string())
            );
            println!("health:   {}", if healthy(&url) { "ok" } else { "unreachable" });
            println!("url:      {url}");
            0
        }
        "logs" => {
            let mut command = engine.compose(&root);
            command.args(["logs", "--follow"]);
            if run(&mut command) { 0 } else { 1 }
        }
        "check-update" => check_update(&root, &engine),
        "update" => update(&root, &engine, &options, &url),
        "mount-dirs" => {
            let mounted = mount_dirs(&options);
            if mounted == 0 { start(&root, &engine, &options, &url) } else { mounted }
        }
        "doctor" => doctor(&root, &engine, &url),
        other => {
            fail(&format!("unknown command: {other}; see --help"));
            2
        }
    };
    std::process::exit(code);
}
