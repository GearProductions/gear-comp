//! The local bridge through which other programs call Gear Comp's agent tools: a port on 127.0.0.1
//! and a random token. One TCP connection per call: a JSON line `{"token", "tool", "args"}` in,
//! a JSON line `{"ok": true, "result": …}` or `{"ok": false, "error": "…"}` out.
//!
//! The window serves it for external agents (`live.json`), for the in-app Claude Code (a private
//! bridge) and for the Python script host (another private one); `gear-comp --scene` and
//! `gear-comp --agent` serve one for Python scripts on their own engine. The calls arrive on a
//! channel: whoever owns the scene runs them and answers, nothing here touches the scene.
//!
//! Hardening: the token is compared in constant time; at most `MAX_CONNECTIONS` calls are served
//! at once (more get a "busy" answer); a call's line must arrive whole within
//! `READ_DEADLINE` and is at most `MAX_LINE` bytes, so a slow or silent client cannot hold a
//! thread. A dropped `Bridge` stops listening.

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

/// A call waits at most this long for its answer (a render or a Python script can be long).
pub const CALL_TIMEOUT: Duration = Duration::from_secs(900);
/// Calls served at once; one more gets "busy" at once.
pub const MAX_CONNECTIONS: usize = 32;
/// The whole call line must arrive within this time (not per read: a byte every few seconds
/// does not keep a connection open).
pub const READ_DEADLINE: Duration = Duration::from_secs(30);
/// Longest call line (an import of pixels as JSON stays well below).
pub const MAX_LINE: usize = 64 << 20;

/// A call that came through the bridge, to run on the scene; its result goes back by `reply`
/// (which may be kept and answered later: the caller waits on its connection, not on the scene).
pub struct BridgeCall {
    pub name: String,
    pub args: Value,
    pub reply: mpsc::Sender<Result<Value, String>>,
}

/// The listening side: its port, the token callers must give, and the calls received. Dropped,
/// it stops listening (callers then find no Gear Comp there).
pub struct Bridge {
    pub port: u16,
    pub token: String,
    pub calls: mpsc::Receiver<BridgeCall>,
    closed: Arc<AtomicBool>,
    listening: Option<std::thread::JoinHandle<()>>,
}

/// What a bridge accepts (tests use shorter limits).
#[derive(Clone, Copy)]
struct Limits {
    connections: usize,
    deadline: Duration,
}

impl Bridge {
    pub fn start() -> std::io::Result<Bridge> {
        Self::start_with(Limits { connections: MAX_CONNECTIONS, deadline: READ_DEADLINE })
    }

    fn start_with(limits: Limits) -> std::io::Result<Bridge> {
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let port = listener.local_addr()?.port();
        let token = format!("{:032x}{:016x}", rand_u128(), std::process::id() as u64 ^ port as u64);
        let (tx, rx) = mpsc::channel();
        let tok = token.clone();
        let closed = Arc::new(AtomicBool::new(false));
        let stop = closed.clone();
        let active = Arc::new(AtomicUsize::new(0));
        let listening = std::thread::spawn(move || {
            for s in listener.incoming().flatten() {
                if stop.load(Ordering::SeqCst) {
                    break;
                }
                // one more than allowed: told so at once, the connection closed
                if active.fetch_add(1, Ordering::SeqCst) >= limits.connections {
                    active.fetch_sub(1, Ordering::SeqCst);
                    let _ = s.set_write_timeout(Some(Duration::from_secs(1)));
                    let busy = json!({"ok": false, "error": format!("Gear Comp is busy: {} calls are being served already; try again in a moment", limits.connections)});
                    let _ = (&s).write_all(format!("{busy}\n").as_bytes());
                    continue;
                }
                let (tx, tok, active) = (tx.clone(), tok.clone(), active.clone());
                std::thread::spawn(move || {
                    serve_call(s, &tok, &tx, limits.deadline);
                    active.fetch_sub(1, Ordering::SeqCst);
                });
            }
        });
        Ok(Bridge { port, token, calls: rx, closed, listening: Some(listening) })
    }
}

impl Drop for Bridge {
    fn drop(&mut self) {
        // the listener waits on its next connection: one wakes it, and it sees it must stop
        self.closed.store(true, Ordering::SeqCst);
        let woken = TcpStream::connect_timeout(&std::net::SocketAddr::from(([127, 0, 0, 1], self.port)), Duration::from_secs(1));
        // and the port is closed once dropped, not a moment later (never waited on if not woken)
        if let (Ok(_), Some(t)) = (woken, self.listening.take()) {
            let _ = t.join();
        }
    }
}

/// The tokens are equal, compared in a time that does not depend on where they differ.
fn same_token(given: &str, token: &str) -> bool {
    let (a, b) = (given.as_bytes(), token.as_bytes());
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |d, (x, y)| d | (x ^ y)) == 0
}

/// The call's line, whole within `deadline` (measured from now) and at most `MAX_LINE` bytes.
fn read_call(s: &TcpStream, deadline: Duration) -> Result<String, String> {
    let start = Instant::now();
    let mut line = Vec::new();
    let mut chunk = [0u8; 16 << 10];
    let mut r = s;
    loop {
        let left = deadline.saturating_sub(start.elapsed());
        if left.is_zero() {
            return Err(format!("call not received within {} s", deadline.as_secs_f64()));
        }
        let _ = s.set_read_timeout(Some(left));
        match r.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if let Some(end) = chunk[..n].iter().position(|&b| b == b'\n') {
                    line.extend_from_slice(&chunk[..end]);
                    break;
                }
                line.extend_from_slice(&chunk[..n]);
                if line.len() > MAX_LINE {
                    return Err(format!("call larger than {} MB", MAX_LINE >> 20));
                }
            }
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {
                return Err(format!("call not received within {} s", deadline.as_secs_f64()));
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e.to_string()),
        }
    }
    String::from_utf8(line).map_err(|_| "unreadable call".to_string())
}

/// 128 random bits from the operating system's random source (BCryptGenRandom, getrandom),
/// fit for secrets: session codes, call tokens.
pub fn rand_u128() -> u128 {
    let mut b = [0u8; 16];
    getrandom::fill(&mut b).expect("the system's random source is unavailable");
    u128::from_le_bytes(b)
}

/// One call: a JSON line {token, tool, args} in, a JSON line {ok, result | error} out.
fn serve_call(s: TcpStream, token: &str, tx: &mpsc::Sender<BridgeCall>, deadline: Duration) {
    let _ = s.set_write_timeout(Some(READ_DEADLINE));
    let line = match read_call(&s, deadline) {
        Ok(l) => l,
        Err(e) => {
            let _ = (&s).write_all(format!("{}\n", json!({"ok": false, "error": e})).as_bytes());
            return;
        }
    };
    let reply = match serde_json::from_str::<Value>(&line) {
        Ok(v) if v["token"].as_str().is_some_and(|t| same_token(t, token)) => {
            let (rtx, rrx) = mpsc::channel();
            let call = BridgeCall { name: v["tool"].as_str().unwrap_or_default().to_string(), args: v["args"].clone(), reply: rtx };
            if tx.send(call).is_err() {
                json!({"ok": false, "error": "Gear Comp's assistant is closed"})
            } else {
                match rrx.recv_timeout(CALL_TIMEOUT) {
                    Ok(Ok(v)) => json!({"ok": true, "result": v}),
                    Ok(Err(e)) => json!({"ok": false, "error": e}),
                    Err(_) => json!({"ok": false, "error": "no answer from Gear Comp"}),
                }
            }
        }
        Ok(_) => json!({"ok": false, "error": "bad token"}),
        Err(_) => json!({"ok": false, "error": "unreadable call"}),
    };
    let _ = (&s).write_all(format!("{reply}\n").as_bytes());
}

/// The client side: one tool called on the Gear Comp listening at `port`.
pub fn call(port: u16, token: &str, name: &str, args: &Value) -> Result<Value, String> {
    if port == 0 {
        return Err("Gear Comp unreachable: open Gear Comp and tick Assistant > Let external agents drive the scene".into());
    }
    let mut s = TcpStream::connect(("127.0.0.1", port))
        .map_err(|e| format!("Gear Comp unreachable ({e}): is it open, with Assistant > Let external agents drive the scene ticked?"))?;
    let _ = s.set_read_timeout(Some(CALL_TIMEOUT + Duration::from_secs(30)));
    s.write_all(format!("{}\n", json!({"token": token, "tool": name, "args": args})).as_bytes()).map_err(|e| e.to_string())?;
    let mut line = String::new();
    BufReader::new(s).read_line(&mut line).map_err(|e| e.to_string())?;
    let v: Value = serde_json::from_str(&line).map_err(|_| "unreadable answer from Gear Comp".to_string())?;
    if v["ok"] == true {
        Ok(v["result"].clone())
    } else {
        Err(v["error"].as_str().unwrap_or("error").to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A call goes through with the right token and gets its answer, even one given later from
    /// another thread; a wrong token or a closed bridge is refused with a reason.
    #[test]
    fn appels_par_le_pont() {
        let b = Bridge::start().unwrap();
        let (port, token) = (b.port, b.token.clone());
        assert_eq!(token.len(), 48);
        let server = std::thread::spawn(move || {
            let mut kept = Vec::new();
            for c in b.calls.iter().take(3) {
                match c.name.as_str() {
                    "echo" => {
                        let _ = c.reply.send(Ok(json!({"args": c.args})));
                    }
                    // answered after the next call: the caller just waits
                    "later" => kept.push(c.reply),
                    _ => {
                        let _ = c.reply.send(Err(format!("unknown tool: {}", c.name)));
                        for r in kept.drain(..) {
                            let _ = r.send(Ok(json!("done later")));
                        }
                    }
                }
            }
            b
        });
        assert_eq!(call(port, &token, "echo", &json!({"x": [1, 2]})).unwrap(), json!({"args": {"x": [1, 2]}}));
        let (p2, t2) = (port, token.clone());
        let late = std::thread::spawn(move || call(p2, &t2, "later", &json!({})));
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(call(port, &token, "nope", &json!({})).unwrap_err(), "unknown tool: nope");
        assert_eq!(late.join().unwrap().unwrap(), json!("done later"));
        let b = server.join().unwrap();
        assert_eq!(call(port, "wrong", "echo", &json!({})).unwrap_err(), "bad token");
        // the bridge is gone: refused, not hanging
        drop(b);
        // a process another test starts at that moment can hold the listening socket for an
        // instant (between its fork and its exec): refused once that instant has passed
        let refused = (0..100).any(|_| call(port, &token, "echo", &json!({})).is_err_and(|e| e.contains("Gear Comp unreachable")) || {
            std::thread::sleep(Duration::from_millis(20));
            false
        });
        assert!(refused, "the bridge is gone: refused, not hanging");
        assert!(call(0, &token, "echo", &json!({})).unwrap_err().contains("Gear Comp unreachable"));
    }

    #[test]
    fn tokens_compared_whole() {
        assert!(same_token("abc123", "abc123"));
        assert!(!same_token("abc124", "abc123") && !same_token("abc12", "abc123") && !same_token("", "abc123") && !same_token("abc1234", "abc123"));
    }

    /// The answer a raw connection gets after sending `bytes` (then waiting, without closing).
    fn answer(port: u16, bytes: &[u8]) -> String {
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        s.write_all(bytes).unwrap();
        let mut line = String::new();
        let _ = BufReader::new(s).read_line(&mut line);
        line
    }

    /// Past the connections allowed, a call is told "busy" at once and the others still
    /// work; a client that sends its call too slowly (a byte at a time) is cut off at the
    /// deadline; a dropped bridge stops listening.
    #[test]
    fn busy_slow_and_closed() {
        let b = Bridge::start_with(Limits { connections: 3, deadline: Duration::from_millis(600) }).unwrap();
        let (port, token) = (b.port, b.token.clone());
        // three silent connections hold the three places
        let silent: Vec<TcpStream> = (0..3).map(|_| TcpStream::connect(("127.0.0.1", port)).unwrap()).collect();
        std::thread::sleep(Duration::from_millis(100));
        let busy = answer(port, b"");
        assert!(busy.contains("Gear Comp is busy: 3 calls"), "{busy}");
        // the silent ones are cut off at the deadline, with the reason
        for mut s in silent {
            s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let mut line = String::new();
            let t0 = Instant::now();
            let _ = BufReader::new(&mut s).read_line(&mut line);
            assert!(line.contains("call not received within 0.6 s"), "{line}");
            assert!(t0.elapsed() < Duration::from_secs(3));
        }
        // a slow client: a byte every 100 ms never completes its line
        let s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let t0 = Instant::now();
        let call = format!("{}\n", json!({"token": token, "tool": "echo", "args": {}}));
        let mut w = s.try_clone().unwrap();
        let writer = std::thread::spawn(move || {
            for byte in call.into_bytes() {
                if w.write_all(&[byte]).is_err() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        });
        let mut got = String::new();
        let _ = BufReader::new(&s).read_line(&mut got);
        assert!(got.contains("call not received within"), "{got}");
        assert!(t0.elapsed() < Duration::from_secs(3));
        let _ = s.shutdown(std::net::Shutdown::Both);
        let _ = writer.join();
        // the places are free again: a call goes through (and its token is checked)
        let server = std::thread::spawn(move || {
            let c = b.calls.recv().unwrap();
            let _ = c.reply.send(Ok(json!("pong")));
            b
        });
        assert_eq!(super::call(port, &token, "ping", &json!({})).unwrap(), json!("pong"));
        let b = server.join().unwrap();
        assert!(answer(port, format!("{}\n", json!({"token": "x", "tool": "ping"})).as_bytes()).contains("bad token"));
        // dropped: nobody listens any more
        drop(b);
        std::thread::sleep(Duration::from_millis(100));
        assert!(super::call(port, &token, "ping", &json!({})).unwrap_err().contains("Gear Comp unreachable"));
    }
}
