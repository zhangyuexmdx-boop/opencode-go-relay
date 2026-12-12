#![windows_subsystem = "windows"]

use std::io::Write;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const SERVICE_PORT: u16 = 18787;
const LOCK_PORT: u16 = 18788;
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const LOG_MAX_BYTES: u64 = 256 * 1024;

fn main() {
    let exe_dir: PathBuf = match std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
    {
        Some(d) => d,
        None => return,
    };
    let relay: PathBuf = exe_dir.join("relay.exe");
    let log: PathBuf = exe_dir.join("relay-launcher.log");

    if std::env::args().any(|a| a == "--check") {
        check_mode(&relay, &log);
        return;
    }
    daemon_mode(&relay, &log);
}

fn service_addr() -> SocketAddr {
    SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), SERVICE_PORT)
}

fn service_listening() -> bool {
    TcpStream::connect_timeout(&service_addr(), Duration::from_millis(500)).is_ok()
}

fn now_string() -> String {
    let d = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let secs = d.as_secs();
    let millis = d.subsec_millis();
    let rem = secs % 86400;
    let (h, mi, s) = (rem / 3600, (rem % 3600) / 60, rem % 60);

    // civil_from_days (Howard Hinnant), UTC
    let z = (secs / 86400) as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let dd = doy - (153 * mp + 2) / 5 + 1;
    let mth = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if mth <= 2 { y + 1 } else { y };

    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02}.{:03}Z",
        y, mth, dd, h, mi, s, millis
    )
}

fn log_line(path: &Path, msg: &str) {
    if let Ok(meta) = std::fs::metadata(path) {
        if meta.len() > LOG_MAX_BYTES {
            let _ = std::fs::write(path, b"");
        }
    }
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let _ = writeln!(f, "[{}] {}", now_string(), msg);
    }
}

fn spawn_hidden(relay: &Path, log: &Path) {
    let cwd = relay.parent().unwrap_or_else(|| Path::new("."));
    match Command::new(relay)
        .current_dir(cwd)
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
    {
        Ok(_) => log_line(log, "spawn: relay.exe launched"),
        Err(e) => log_line(log, &format!("spawn failed: {}", e)),
    }
}

fn check_mode(relay: &Path, log: &Path) {
    if service_listening() {
        std::process::exit(0);
    }
    if !relay.exists() {
        log_line(log, "check: relay.exe missing");
        std::process::exit(1);
    }
    spawn_hidden(relay, log);
    std::process::exit(0);
}

fn daemon_mode(relay: &Path, log: &Path) {
    // Single-instance lock: hold the port forever; bind failure means another daemon runs.
    let _lock = match TcpListener::bind((Ipv4Addr::LOCALHOST, LOCK_PORT)) {
        Ok(l) => l,
        Err(_) => return,
    };
    log_line(log, "start: daemon running (lock 127.0.0.1:18788)");

    let mut was_listening = service_listening();
    if was_listening {
        log_line(log, "listening: relay already up on 18787");
    }
    let mut last_spawn: Option<Instant> = None;

    loop {
        let up = service_listening();
        if up && !was_listening {
            log_line(log, "listening: relay up on 18787");
        }
        if !up
            && relay.exists()
            && last_spawn
                .map_or(true, |t| t.elapsed() >= Duration::from_secs(5))
        {
            last_spawn = Some(Instant::now());
            spawn_hidden(relay, log);
        }
        was_listening = up;
        thread::sleep(Duration::from_secs(1));
    }
}
