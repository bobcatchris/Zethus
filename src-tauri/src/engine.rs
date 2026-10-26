//! The local engine behind the window: the gateway on 127.0.0.1:<port> and the worker it owns.
//!
//! Nothing here is clever. It asks the repo's own scripts to start or stop an engine
//! (`tools/ops/start_backend.ps1` and `tools/ops/stop_backend.ps1`, the same ones used by hand, so the window and
//! a terminal always agree on what "started" means and the one-GPU-process rule is enforced in one place), and it
//! answers two questions over plain HTTP: is the engine up and idle, and does an address serve the studio page.

use std::fs::File;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

/// CREATE_NO_WINDOW: a script started from the window never flashes a console.
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const START_SCRIPT: &str = "start_backend.ps1";
const STOP_SCRIPT: &str = "stop_backend.ps1";
const CONNECT_TIMEOUT: Duration = Duration::from_millis(400);
const IO_TIMEOUT: Duration = Duration::from_millis(2000);
const MAX_REPLY_BYTES: u64 = 256 * 1024;

/// How long `start_backend.ps1` may wait for the gateway to report healthy. The first start after a reboot
/// loads the models, which takes a minute or two.
pub const START_WAIT_SECONDS: u64 = 240;

#[derive(Clone, Debug)]
pub struct Plan {
    /// The Zethus folder: the one that holds `backend/`, `frontend/` and `tools/`.
    pub root: PathBuf,
    pub engine_port: u16,
    pub dev_port: u16,
    /// ZETHUS_KEEP_ENGINE=1: closing the window leaves an engine it started running.
    pub keep_engine: bool,
}

impl Plan {
    pub fn from_env() -> Plan {
        Plan {
            root: std::env::var_os("ZETHUS_ROOT").map(PathBuf::from).unwrap_or_else(find_root),
            engine_port: env_port("ZETHUS_PORT", 31100),
            dev_port: env_port("ZETHUS_FRONTEND_PORT", 31101),
            keep_engine: std::env::var("ZETHUS_KEEP_ENGINE").map_or(false, |v| v == "1"),
        }
    }

    pub fn start_script(&self) -> PathBuf {
        ops_script(&self.root, START_SCRIPT)
    }

    pub fn stop_script(&self) -> PathBuf {
        ops_script(&self.root, STOP_SCRIPT)
    }

    /// What the start script printed on the last attempt.
    pub fn launch_log(&self) -> PathBuf {
        self.logs_dir().join("desktop-launch.log")
    }

    /// The gateway's own log (written by the start script).
    pub fn engine_log(&self) -> PathBuf {
        self.logs_dir().join(format!("backend-{}.log", self.engine_port))
    }

    /// The studio page served by the gateway itself (needs ZETHUS_SERVE_STUDIO=1 on the gateway).
    pub fn engine_url(&self) -> String {
        format!("http://127.0.0.1:{}/", self.engine_port)
    }

    /// The studio served by the dev server (`npm run dev`), for a gateway that was started without the page.
    pub fn dev_url(&self) -> String {
        format!("http://localhost:{}/", self.dev_port)
    }

    /// Where the window keeps its own browser profile (saved settings, theme): scratch space on the repo's
    /// drive, never the system drive.
    pub fn profile_dir(&self) -> PathBuf {
        self.root.join("Temp").join("desktop-profile")
    }

    fn logs_dir(&self) -> PathBuf {
        self.root.join("backend").join("logs")
    }
}

/// `<root>\tools\ops\<name>`, joined piece by piece so a Windows path never mixes separators.
fn ops_script(root: &Path, name: &str) -> PathBuf {
    root.join("tools").join("ops").join(name)
}

fn env_port(name: &str, default: u16) -> u16 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).filter(|p| *p != 0).unwrap_or(default)
}

/// Where the Zethus folder is when ZETHUS_ROOT is not set: the folder this source tree was built in, else the
/// first folder above the exe that holds the launcher script.
fn find_root() -> PathBuf {
    let built_in = Path::new(env!("CARGO_MANIFEST_DIR")).parent().map(Path::to_path_buf);
    if let Some(dir) = built_in.filter(|d| ops_script(d, START_SCRIPT).is_file()) {
        return dir;
    }
    if let Ok(exe) = std::env::current_exe() {
        for dir in exe.ancestors().skip(1) {
            if ops_script(dir, START_SCRIPT).is_file() {
                return dir.to_path_buf();
            }
        }
    }
    PathBuf::from(".")
}

// ---------------------------------------------------------------------------------------------------
// plain HTTP, std only (two local GET requests do not justify a client library)

#[derive(Debug, PartialEq)]
pub struct Reply {
    pub status: u16,
    pub content_type: String,
    pub body: String,
}

/// GET `path` from `host:port`; None when nothing answers (or what answers is not HTTP).
pub fn http_get(host: &str, port: u16, path: &str) -> Option<Reply> {
    let addrs: Vec<SocketAddr> = (host, port).to_socket_addrs().ok()?.collect();
    addrs.into_iter().find_map(|addr| http_get_at(addr, host, port, path))
}

fn http_get_at(addr: SocketAddr, host: &str, port: u16, path: &str) -> Option<Reply> {
    let mut stream = TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT).ok()?;
    stream.set_read_timeout(Some(IO_TIMEOUT)).ok()?;
    stream.set_write_timeout(Some(IO_TIMEOUT)).ok()?;
    let request = format!("GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nAccept: */*\r\nConnection: close\r\n\r\n");
    stream.write_all(request.as_bytes()).ok()?;
    let mut raw = Vec::new();
    // a server that keeps the socket open ends in a read timeout; whatever arrived until then still counts
    let _ = (&mut stream).take(MAX_REPLY_BYTES).read_to_end(&mut raw);
    parse_reply(&raw)
}

pub fn parse_reply(raw: &[u8]) -> Option<Reply> {
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = String::from_utf8_lossy(&raw[..split]);
    let body = &raw[split + 4..];
    let mut lines = head.split("\r\n");
    let status_line = lines.next()?;
    if !status_line.starts_with("HTTP/") {
        return None;
    }
    let status: u16 = status_line.split_whitespace().nth(1)?.parse().ok()?;
    let mut content_type = String::new();
    let mut chunked = false;
    for line in lines {
        let Some((name, value)) = line.split_once(':') else { continue };
        let value = value.trim();
        match name.trim().to_ascii_lowercase().as_str() {
            "content-type" => content_type = value.to_string(),
            "transfer-encoding" => chunked = value.to_ascii_lowercase().contains("chunked"),
            _ => {}
        }
    }
    let body = if chunked { dechunk(body) } else { body.to_vec() };
    Some(Reply { status, content_type, body: String::from_utf8_lossy(&body).into_owned() })
}

fn dechunk(mut data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let Some(eol) = data.windows(2).position(|w| w == b"\r\n") else { break };
        let size_line = String::from_utf8_lossy(&data[..eol]);
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        let Ok(size) = usize::from_str_radix(size_hex, 16) else { break };
        data = &data[eol + 2..];
        if size == 0 {
            break;
        }
        out.extend_from_slice(&data[..size.min(data.len())]);
        if data.len() < size + 2 {
            break;
        }
        data = &data[size + 2..];
    }
    out
}

// ---------------------------------------------------------------------------------------------------
// what the gateway says about itself

#[derive(Debug, PartialEq)]
pub struct Health {
    /// The worker behind the gateway is alive.
    pub ok: bool,
    /// A generation or an upscale is running right now.
    pub busy: bool,
}

pub fn parse_health(body: &str) -> Option<Health> {
    let v: serde_json::Value = serde_json::from_str(body).ok()?;
    let status = v.get("status")?.as_str()?;
    Some(Health { ok: status == "ok", busy: v.get("active_job_id").map_or(false, |j| !j.is_null()) })
}

/// The gateway's health, or None when nothing answers on its port.
pub fn health(plan: &Plan) -> Option<Health> {
    let reply = http_get("127.0.0.1", plan.engine_port, "/api/v1/system/health")?;
    if reply.status != 200 {
        return None;
    }
    parse_health(&reply.body)
}

/// Poll until the gateway answers or `limit` passes.
pub fn wait_for_health(plan: &Plan, limit: Duration) -> Option<Health> {
    let started = Instant::now();
    loop {
        if let Some(found) = health(plan) {
            return Some(found);
        }
        if started.elapsed() >= limit {
            return None;
        }
        std::thread::sleep(Duration::from_millis(1000));
    }
}

pub fn is_studio_page(reply: &Reply) -> bool {
    reply.status == 200
        && reply.content_type.to_ascii_lowercase().contains("text/html")
        && reply.body.contains("id=\"root\"")
}

/// Does `host:port` serve the studio page at `/`?
pub fn serves_studio(host: &str, port: u16) -> bool {
    http_get(host, port, "/").map_or(false, |reply| is_studio_page(&reply))
}

// ---------------------------------------------------------------------------------------------------
// starting and stopping, through the repo's own scripts

#[derive(Debug)]
pub struct StartFailure {
    pub summary: String,
    pub detail: String,
    /// The launcher refused because a Zethus process is already alive (one GPU process at a time).
    pub already_running: bool,
}

fn powershell(script: &Path) -> Command {
    let mut cmd = Command::new("powershell.exe");
    cmd.args(["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File"]).arg(script);
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    cmd
}

fn failure(summary: &str, detail: String) -> StartFailure {
    StartFailure { summary: summary.to_string(), detail, already_running: false }
}

/// Start the engine and wait until it reports healthy. The gateway it starts also serves the studio page
/// (ZETHUS_SERVE_STUDIO=1), which is how this window opens it. Never restarts a running engine: the launcher
/// refuses while any Zethus process is alive.
pub fn start(plan: &Plan) -> Result<(), StartFailure> {
    let script = plan.start_script();
    if !script.is_file() {
        return Err(failure(
            "The engine launcher was not found",
            format!("{}\nSet ZETHUS_ROOT to the Zethus folder and open the app again.", script.display()),
        ));
    }
    let log_path = plan.launch_log();
    if let Some(dir) = log_path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    // the launcher's output goes to a file, not a pipe: the engine it leaves running must never keep this
    // call waiting for the end of a stream
    let log = File::create(&log_path)
        .map_err(|e| failure("The engine could not be started", format!("{}: {e}", log_path.display())))?;
    let log_err = log
        .try_clone()
        .map_err(|e| failure("The engine could not be started", format!("{}: {e}", log_path.display())))?;
    let status = powershell(&script)
        .args(["-Port", &plan.engine_port.to_string(), "-WaitSeconds", &START_WAIT_SECONDS.to_string()])
        .env("ZETHUS_SERVE_STUDIO", "1")
        .current_dir(&plan.root)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log))
        .stderr(Stdio::from(log_err))
        .status()
        .map_err(|e| failure("The engine could not be started", format!("powershell.exe: {e}")))?;
    if status.success() {
        return Ok(());
    }
    let printed = std::fs::read_to_string(&log_path).unwrap_or_default();
    let text = last_lines(&clean_launcher_output(&printed), 14);
    Err(StartFailure {
        summary: "The engine did not start".to_string(),
        already_running: text.contains("Rule 1:"),
        detail: format!("{text}\n\nEngine log: {}", plan.engine_log().display()),
    })
}

/// Stop every Zethus engine process (gateway, worker and their launcher), and nothing else.
pub fn stop(plan: &Plan) {
    let script = plan.stop_script();
    if !script.is_file() {
        return;
    }
    let _ = powershell(&script)
        .current_dir(&plan.root)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

/// What the launcher printed, without PowerShell's own error decoration (the position of the `throw` and the
/// error category lines), which tells a person nothing.
pub fn clean_launcher_output(text: &str) -> String {
    text.lines()
        .map(str::trim_end)
        .filter(|line| {
            let t = line.trim_start();
            !t.is_empty()
                && !t.starts_with("At ")
                && !t.starts_with("+ ")
                && t != "+"
                && !t.contains("CategoryInfo")
                && !t.contains("FullyQualifiedErrorId")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The last `count` lines of `text`.
pub fn last_lines(text: &str, count: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(count)..].join("\n")
}

// ---------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    fn serve_once(response: &'static [u8]) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            if let Ok((mut conn, _)) = listener.accept() {
                let mut buf = [0u8; 1024];
                let _ = conn.read(&mut buf);
                let _ = conn.write_all(response);
            }
        });
        port
    }

    #[test]
    fn reply_carries_status_type_and_body() {
        let raw = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 15\r\n\r\n{\"status\":\"ok\"}";
        let reply = parse_reply(raw).unwrap();
        assert_eq!(reply.status, 200);
        assert_eq!(reply.content_type, "application/json");
        assert_eq!(reply.body, "{\"status\":\"ok\"}");
    }

    #[test]
    fn chunked_bodies_are_joined() {
        let raw = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: text/html\r\n\r\n5\r\nhello\r\n7;ext=1\r\n, world\r\n0\r\n\r\n";
        assert_eq!(parse_reply(raw).unwrap().body, "hello, world");
    }

    #[test]
    fn not_http_is_no_reply() {
        assert!(parse_reply(b"").is_none());
        assert!(parse_reply(b"SSH-2.0-OpenSSH\r\n\r\nbody").is_none());
        assert!(parse_reply(b"HTTP/1.1 abc\r\n\r\n").is_none());
        assert!(parse_reply(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain").is_none());
    }

    #[test]
    fn health_reads_state_and_busy_flag() {
        assert_eq!(parse_health(r#"{"status":"ok","active_job_id":null}"#), Some(Health { ok: true, busy: false }));
        assert_eq!(parse_health(r#"{"status":"ok","active_job_id":"zethus_job_1"}"#), Some(Health { ok: true, busy: true }));
        assert_eq!(parse_health(r#"{"status":"degraded"}"#), Some(Health { ok: false, busy: false }));
        assert_eq!(parse_health("not json"), None);
        assert_eq!(parse_health(r#"{"detail":"x"}"#), None);
    }

    #[test]
    fn studio_page_needs_html_with_the_root_element() {
        let page = Reply { status: 200, content_type: "text/html; charset=utf-8".into(), body: "<div id=\"root\"></div>".into() };
        assert!(is_studio_page(&page));
        assert!(!is_studio_page(&Reply { status: 404, content_type: "text/html".into(), body: "<div id=\"root\"></div>".into() }));
        assert!(!is_studio_page(&Reply { status: 200, content_type: "application/json".into(), body: "{\"html\":\"<div id=\\\"root\\\">\"}".into() }));
        assert!(!is_studio_page(&Reply { status: 200, content_type: "text/html".into(), body: "<h1>Not Found</h1>".into() }));
    }

    #[test]
    fn http_get_reads_a_local_listener() {
        let port = serve_once(b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: 21\r\nConnection: close\r\n\r\n<div id=\"root\"></div>");
        let reply = http_get("127.0.0.1", port, "/").unwrap();
        assert!(is_studio_page(&reply));
    }

    #[test]
    fn http_get_keeps_what_arrived_when_the_server_never_closes() {
        // no Content-Length, no close: the read ends in a timeout, the page is still read
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            if let Ok((mut conn, _)) = listener.accept() {
                let mut buf = [0u8; 1024];
                let _ = conn.read(&mut buf);
                let _ = conn.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{\"status\":\"ok\"}");
                std::thread::sleep(Duration::from_secs(4));
            }
        });
        let reply = http_get("127.0.0.1", port, "/api/v1/system/health").unwrap();
        assert_eq!(parse_health(&reply.body), Some(Health { ok: true, busy: false }));
    }

    #[test]
    fn a_closed_port_answers_nothing_quickly() {
        let port = {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.local_addr().unwrap().port()
        };
        let started = Instant::now();
        assert!(http_get("127.0.0.1", port, "/").is_none());
        assert!(started.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn plan_addresses_follow_the_ports() {
        let plan = Plan { root: PathBuf::from("S:/Zethus"), engine_port: 31100, dev_port: 31101, keep_engine: false };
        assert_eq!(plan.engine_url(), "http://127.0.0.1:31100/");
        assert_eq!(plan.dev_url(), "http://localhost:31101/");
        assert!(plan.start_script().ends_with("tools/ops/start_backend.ps1"));
        assert!(plan.engine_log().ends_with("backend-31100.log"));
        assert!(plan.profile_dir().starts_with("S:/Zethus"));
    }

    #[test]
    fn the_root_is_found_from_the_source_tree() {
        let plan = Plan::from_env();
        assert!(plan.start_script().is_file(), "{} is not the Zethus folder", plan.root.display());
    }

    #[test]
    fn launcher_errors_lose_their_powershell_decoration() {
        let printed = "[start] gateway on http://127.0.0.1:31100  log: S:\\Zethus\\backend\\logs\\backend-31100.log\r\n\
python not found at S:\\nope\\python.exe (set ZETHUS_PYTHON)\r\n\
At S:\\Zethus\\tools\\ops\\start_backend.ps1:19 char:29\r\n\
+ ... st-Path $py)) { throw \"python not found at $py (set ZETHUS_PYTHON)\" }\r\n\
+                     ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\r\n\
    + CategoryInfo          : OperationStopped: (python not foun... ZETHUS_PYTHON):String) [], RuntimeException\r\n\
    + FullyQualifiedErrorId : python not found at S:\\nope\\python.exe (set ZETHUS_PYTHON)\r\n\
\r\n";
        assert_eq!(
            clean_launcher_output(printed),
            "[start] gateway on http://127.0.0.1:31100  log: S:\\Zethus\\backend\\logs\\backend-31100.log\npython not found at S:\\nope\\python.exe (set ZETHUS_PYTHON)"
        );
        // the refusal that means "someone else's engine is alive" survives, so the window can wait for it
        assert!(clean_launcher_output("Rule 1: a Zethus process is already alive; re-run with -Restart").contains("Rule 1:"));
    }

    #[test]
    fn last_lines_keeps_the_end() {
        assert_eq!(last_lines("a\nb\nc\nd", 2), "c\nd");
        assert_eq!(last_lines("a\nb", 10), "a\nb");
        assert_eq!(last_lines("", 3), "");
    }
}
