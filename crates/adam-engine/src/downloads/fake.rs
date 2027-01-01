//! A stand-in file server for the tests of `download`: `Range`, a file's sha256 as Hugging Face
//! sends it, files behind a token.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(Clone, Debug, Default)]
pub struct Spec {
    /// Files served at `/file/<name>` (`?chunk=N&delay_ms=M` to serve slowly) and at
    /// `/gated/<name>` (401 without a token, 403 with one other than `accepted_token`).
    pub files: BTreeMap<String, Vec<u8>>,
    /// Sent as `X-Linked-Etag` for a file, as Hugging Face sends a file's sha256.
    pub file_etags: BTreeMap<String, String>,
    pub accepted_token: String,
}

#[derive(Default)]
pub struct State {
    /// Every `Range` header seen.
    pub ranges: Vec<String>,
    /// Requests served from `files`.
    pub file_requests: u32,
}

pub struct FakeServer {
    pub url: String,
    pub state: Arc<Mutex<State>>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl FakeServer {
    pub fn start(spec: Spec) -> FakeServer {
        let listener = TcpListener::bind("127.0.0.1:0").expect("local port");
        let url = format!("http://{}", listener.local_addr().unwrap());
        listener.set_nonblocking(true).unwrap();
        let state = Arc::new(Mutex::new(State::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let (st, sp) = (state.clone(), stop.clone());
        let thread = std::thread::spawn(move || {
            while !sp.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
                        let _ = read_request(&stream).and_then(|req| serve_file(&mut stream, &req, &spec, &st));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(5)),
                    Err(_) => break,
                }
            }
        });
        FakeServer { url, state, stop, thread: Some(thread) }
    }
}

impl Drop for FakeServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// A request without a body: method, path (without the query), query pairs, headers.
struct Req {
    method: String,
    path: String,
    query: Vec<(String, String)>,
    headers: Vec<(String, String)>,
}

fn read_request(s: &TcpStream) -> std::io::Result<Req> {
    let mut lines = BufReader::new(s).lines();
    let first = lines.next().unwrap_or_else(|| Ok(String::new()))?;
    let mut words = first.split_whitespace();
    let (method, target) = (words.next().unwrap_or_default().to_string(), words.next().unwrap_or_default());
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let pair = |p: &str, by: char| p.split_once(by).map(|(k, v)| (k.trim().to_string(), v.trim().to_string()));
    let mut headers = Vec::new();
    for l in lines {
        let l = l?;
        if l.is_empty() {
            break;
        }
        headers.extend(pair(&l, ':').map(|(k, v)| (k.to_ascii_lowercase(), v)));
    }
    Ok(Req { method, path: path.to_string(), query: query.split('&').filter_map(|p| pair(p, '=')).collect(), headers })
}

/// The status line and headers of an answer (`Content-Length: len`, then `extra`).
fn write_head(s: &mut TcpStream, status: u16, ctype: &str, len: usize, extra: &[(&str, String)]) -> std::io::Result<()> {
    let text = match status {
        200 => "OK",
        206 => "Partial Content",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        _ => "Range Not Satisfiable",
    };
    let mut head = format!("HTTP/1.1 {status} {text}\r\nContent-Type: {ctype}\r\nContent-Length: {len}\r\nConnection: close\r\n");
    for (k, v) in extra {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    s.write_all(head.as_bytes())
}

/// `/file/<name>` and `/gated/<name>`: bytes with `Range` support, served in `chunk`-byte
/// pieces `delay_ms` apart when the query asks for it; a HEAD gives the headers alone.
fn serve_file(s: &mut TcpStream, req: &Req, spec: &Spec, state: &Mutex<State>) -> std::io::Result<()> {
    let header = |k: &str| req.headers.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
    let q = |k: &str| req.query.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone()).unwrap_or_default();
    if req.path.starts_with("/gated/") {
        let hf = [("X-Error-Code", "GatedRepo".to_string())];
        match header("authorization") {
            None => {
                write_head(s, 401, "text/plain", 0, &hf)?;
                return s.flush();
            }
            Some(t) if t != format!("Bearer {}", spec.accepted_token) => {
                write_head(s, 403, "text/plain", 0, &hf)?;
                return s.flush();
            }
            _ => {}
        }
    }
    let name = req.path.rsplit('/').next().unwrap_or_default();
    let Some(data) = spec.files.get(name) else {
        write_head(s, 404, "text/plain", 0, &[])?;
        return s.flush();
    };
    {
        let mut st = state.lock().unwrap();
        st.file_requests += 1;
        if let Some(r) = header("range") {
            st.ranges.push(r);
        }
    }
    let total = data.len();
    let mut extra = vec![("Accept-Ranges", "bytes".to_string()), ("X-Linked-Size", total.to_string())];
    if let Some(e) = spec.file_etags.get(name) {
        extra.push(("X-Linked-Etag", format!("\"{e}\"")));
    }
    let (status, start, end) = match header("range").and_then(|r| r.strip_prefix("bytes=").map(str::to_string)) {
        Some(r) => {
            let (a, b) = r.split_once('-').unwrap_or((r.as_str(), ""));
            let start: usize = a.parse().unwrap_or(0);
            let end: usize = b.parse::<usize>().map(|e| e + 1).unwrap_or(total).min(total);
            if start >= total {
                extra.push(("Content-Range", format!("bytes */{total}")));
                write_head(s, 416, "text/plain", 0, &extra)?;
                return s.flush();
            }
            extra.push(("Content-Range", format!("bytes {start}-{}/{total}", end - 1)));
            (206, start, end)
        }
        None => (200, 0, total),
    };
    write_head(s, status, "application/octet-stream", end - start, &extra)?;
    if req.method == "HEAD" {
        return s.flush();
    }
    let chunk: usize = q("chunk").parse().unwrap_or(0);
    let delay: u64 = q("delay_ms").parse().unwrap_or(0);
    let body = &data[start..end];
    if chunk == 0 {
        s.write_all(body)?;
    } else {
        for piece in body.chunks(chunk) {
            s.write_all(piece)?;
            s.flush()?;
            std::thread::sleep(Duration::from_millis(delay));
        }
    }
    s.flush()
}
