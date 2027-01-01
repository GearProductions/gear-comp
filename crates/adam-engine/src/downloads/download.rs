//! Files over HTTPS (the model files): streamed to `<dest>.part`,
//! resumed where a previous attempt stopped, retried when the network drops, verified by sha256
//! (the caller's, or the one Hugging Face puts in its etag), then renamed into place. A gated
//! model answers 401 without a token and 403 while its licence is not accepted: both become
//! errors that say what to do. The token goes in the request header and nowhere else.

use super::{Cancel, Event, Sink};
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

/// How a file is fetched.
#[derive(Clone, Copy, Debug, Default)]
pub struct Options<'a> {
    /// Sent as `Authorization: Bearer` (Hugging Face).
    pub token: Option<&'a str>,
    /// Hex sha256 the file must have.
    pub sha256: Option<&'a str>,
    /// Continue a `.part` left by an earlier attempt instead of starting over.
    pub resume: bool,
}

#[derive(Debug)]
pub enum Error {
    /// The host wants a token (a gated model, no token given or a token it refused).
    NeedsToken,
    /// The token is fine, the model's licence is not accepted yet.
    NeedsLicence,
    /// Any other HTTP answer: status and reason.
    Http(u16, String),
    /// Network or disk; its text is plain words ("No internet connection, or … is unreachable").
    Io(std::io::Error),
    Checksum {
        expected: String,
        got: String,
    },
    Cancelled,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::NeedsToken => write!(f, "Hugging Face asks for a token to download this file: enter your Hugging Face token beside the model (a free account; the token must have read access), then try again"),
            Error::NeedsLicence => write!(f, "Hugging Face asks you to accept this model's licence first: open the model's page, click Agree, then try again"),
            Error::Http(code, reason) => write!(f, "The server answered {code} {reason}"),
            Error::Io(e) => write!(f, "{e}"),
            Error::Checksum { expected, got } => write!(f, "The downloaded file is damaged (its checksum is {got}, {expected} expected): it was removed, try again"),
            Error::Cancelled => f.write_str("Cancelled"),
        }
    }
}

impl std::error::Error for Error {}

/// A network or disk failure with its explanation.
fn io_error(kind: std::io::ErrorKind, text: String) -> Error {
    Error::Io(std::io::Error::new(kind, text))
}

/// What a HEAD request says about a file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Head {
    pub size: Option<u64>,
    /// From the etag when it is a sha256 (Hugging Face's `X-Linked-Etag`).
    pub sha256: Option<String>,
    /// The HTTP status as answered (a redirect, 302, is not followed: Hugging Face puts the
    /// size and the checksum on it).
    pub status: u16,
}

/// Attempts after the first one on a network failure.
const RETRIES: u32 = 5;
/// Bytes read per chunk.
const CHUNK: usize = 256 * 1024;
/// At most this often, a `Progress` event.
const PROGRESS_EVERY: Duration = Duration::from_millis(200);
/// No byte for this long: the connection is taken as dropped, and the download resumes. A stalled
/// connection (a router that lost the flow) never errors by itself.
const STALL: Duration = if cfg!(test) { Duration::from_millis(1500) } else { Duration::from_secs(30) };
/// The most one connection may take to deliver its body (ureq counts the whole body, not a pause);
/// the download resumes after it. Long, so a large model on a slow line is cut rarely.
const BODY_LIMIT: Duration = Duration::from_secs(6 * 3600);
/// How often the wait for the next bytes looks at Cancel.
const POLL: Duration = Duration::from_millis(200);
/// The rate is measured over this long.
const RATE_WINDOW: Duration = Duration::from_secs(3);

fn agent(follow_redirects: bool) -> ureq::Agent {
    let mut b = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(20)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        // a read blocked on a dead socket ends in the end (the reader thread does not stay for ever);
        // the download then resumes where it stopped
        .timeout_recv_body(Some(BODY_LIMIT))
        .http_status_as_error(false)
        .user_agent("GearComp");
    if !follow_redirects {
        b = b.max_redirects(0).max_redirects_will_error(false);
    }
    b.build().into()
}

/// The host of a URL, lower case, without the port.
pub fn host_of(url: &str) -> String {
    let rest = url.split("://").nth(1).unwrap_or(url);
    let rest = rest.split(['/', '?', '#']).next().unwrap_or_default();
    let rest = rest.rsplit('@').next().unwrap_or_default();
    rest.split(':').next().unwrap_or_default().to_ascii_lowercase()
}

/// Hugging Face, by its hosts.
pub fn is_hugging_face(url: &str) -> bool {
    let h = host_of(url);
    h == "huggingface.co" || h.ends_with(".huggingface.co") || h == "hf.co" || h.ends_with(".hf.co")
}

/// Where a bearer token may go: over https only, to Hugging Face (the user's Hugging Face
/// token, for the model files). A URL comes from a manifest, which any workflow folder can
/// hold: the token is sent to no other address, whatever the manifest says.
pub fn takes_token(url: &str) -> bool {
    // the stand-in server of the tests listens on the loopback, in plain http
    #[cfg(test)]
    if host_of(url) == "127.0.0.1" {
        return true;
    }
    let https = url.get(..8).is_some_and(|s| s.eq_ignore_ascii_case("https://"));
    https && is_hugging_face(url)
}

/// A transport failure in plain words, and whether trying again can help.
fn classify(e: ureq::Error, url: &str) -> (Error, bool) {
    use std::io::ErrorKind;
    let host = host_of(url);
    match e {
        ureq::Error::HostNotFound | ureq::Error::ConnectionFailed | ureq::Error::Timeout(_) => {
            (io_error(ErrorKind::NotConnected, format!("No internet connection, or {host} is unreachable ({e})")), true)
        }
        ureq::Error::Io(io)
            if matches!(
                io.kind(),
                ErrorKind::ConnectionRefused
                    | ErrorKind::HostUnreachable
                    | ErrorKind::NetworkUnreachable
                    | ErrorKind::NetworkDown
                    | ErrorKind::TimedOut
            ) =>
        {
            (io_error(ErrorKind::NotConnected, format!("No internet connection, or {host} is unreachable ({io})")), true)
        }
        ureq::Error::Io(io) => (io_error(io.kind(), format!("The connection to {host} dropped ({io})")), true),
        other => (io_error(ErrorKind::Other, format!("Cannot download from {host}: {other}")), false),
    }
}

/// The sha256 an etag carries, when it is one (64 hex digits, quotes and `W/` stripped).
fn sha_from_etag(etag: &str) -> Option<String> {
    let e = etag.trim().trim_start_matches("W/").trim_matches('"').to_ascii_lowercase();
    (e.len() == 64 && e.bytes().all(|b| b.is_ascii_hexdigit())).then_some(e)
}

fn header(r: &ureq::http::Response<ureq::Body>, name: &str) -> Option<String> {
    r.headers().get(name).and_then(|v| v.to_str().ok()).map(|s| s.trim().to_string())
}

/// Maps a 401 or 403 the way Hugging Face means them: the host, or its `X-Error-Code` header
/// (the stand-in server of the tests sends it), says it is Hugging Face.
fn auth_error(status: u16, url: &str, r: &ureq::http::Response<ureq::Body>) -> Option<Error> {
    if !(status == 401 || status == 403) || !(is_hugging_face(url) || header(r, "x-error-code").is_some()) {
        return None;
    }
    Some(if status == 401 { Error::NeedsToken } else { Error::NeedsLicence })
}

/// A HEAD on `url`: size, checksum when the etag gives one, and the status as answered (a
/// redirect is not followed). Only a transport failure is an error.
pub fn head(url: &str, token: Option<&str>) -> Result<Head, Error> {
    let agent = agent(false);
    let mut req = agent.head(url);
    if let Some(t) = token.filter(|_| takes_token(url)) {
        req = req.header("Authorization", format!("Bearer {t}"));
    }
    let r = req.call().map_err(|e| classify(e, url).0)?;
    let status = r.status().as_u16();
    if !(200..400).contains(&status) {
        // a refusal's content-length is the size of its error text, not the file's
        return Ok(Head { size: None, sha256: None, status });
    }
    let size = header(&r, "x-linked-size").or_else(|| header(&r, "content-length")).and_then(|s| s.parse().ok());
    let sha256 = header(&r, "x-linked-etag").or_else(|| header(&r, "etag")).and_then(|e| sha_from_etag(&e));
    Ok(Head { size, sha256, status })
}

/// `<dest>.part`.
pub fn part_path(dest: &Path) -> PathBuf {
    let mut s = dest.as_os_str().to_os_string();
    s.push(".part");
    PathBuf::from(s)
}

/// Hex sha256 of a file.
pub fn sha256_of(path: &Path) -> std::io::Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex::encode(h.finalize()))
}

/// Progress events, throttled, with the rate over the last seconds.
struct Progress<'a> {
    sink: &'a Sink,
    last: Option<Instant>,
    samples: VecDeque<(Instant, u64)>,
}

impl<'a> Progress<'a> {
    fn new(sink: &'a Sink) -> Self {
        Progress { sink, last: None, samples: VecDeque::new() }
    }

    fn report(&mut self, done: u64, total: Option<u64>, force: bool) {
        let now = Instant::now();
        if !force && self.last.is_some_and(|t| now.duration_since(t) < PROGRESS_EVERY) {
            return;
        }
        self.samples.push_back((now, done));
        while self.samples.len() > 1 && now.duration_since(self.samples[0].0) > RATE_WINDOW {
            self.samples.pop_front();
        }
        let rate = match self.samples.front() {
            Some(&(t0, d0)) if now > t0 => (done.saturating_sub(d0)) as f64 / now.duration_since(t0).as_secs_f64(),
            _ => 0.0,
        };
        self.last = Some(now);
        let _ = self.sink.send(Event::Progress { done, total, rate });
    }
}

/// Waits before a retry; false when cancelled meanwhile.
fn backoff(attempt: u32, cancel: &Cancel) -> bool {
    let secs = 1u64 << attempt.min(4);
    let until = Instant::now() + Duration::from_secs(secs);
    while Instant::now() < until {
        if cancel.load(Ordering::Relaxed) {
            return false;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    true
}

fn io_err(what: &str, path: &Path, e: std::io::Error) -> Error {
    io_error(e.kind(), format!("Cannot {what} {}: {e}", path.display()))
}

/// How the streaming of one response ended.
enum End {
    /// The body ended (whole, or short when the server cut it).
    Done,
    /// The connection dropped: why.
    Dropped(String),
    /// The disk refused the bytes.
    Failed(Error),
    Cancelled,
}

/// Downloads `url` into `dest`. A `dest` already there with the expected checksum is kept.
pub fn fetch(url: &str, dest: &Path, opt: &Options, sink: &Sink, cancel: &Cancel) -> Result<(), Error> {
    let name = dest.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let expected_given = opt.sha256.map(|s| s.trim().to_ascii_lowercase());
    if dest.is_file() {
        match &expected_given {
            Some(exp) if sha256_of(dest).map_err(|e| io_err("read", dest, e))? != *exp => {
                let _ = std::fs::remove_file(dest);
            }
            _ => {
                let _ = sink.send(Event::Line(format!("{name}: already downloaded")));
                return Ok(());
            }
        }
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(|e| io_err("create", parent, e))?;
    }
    let part = part_path(dest);
    if !opt.resume {
        let _ = std::fs::remove_file(&part);
    }
    // what the host knows about the file: its size, and a checksum when none was given. A host
    // that cannot be reached at all is reported now (one more try a second later), not after
    // five retries: the user sees "no internet" at once.
    let mut expected = expected_given;
    let mut total: Option<u64> = None;
    let mut probe = head(url, opt.token);
    if let Err(Error::Io(e)) = &probe {
        if e.kind() == std::io::ErrorKind::NotConnected {
            if !backoff(0, cancel) {
                return Err(Error::Cancelled);
            }
            probe = head(url, opt.token);
        }
    }
    match probe {
        Ok(h) => {
            if is_hugging_face(url) && (h.status == 401 || h.status == 403) {
                return Err(if h.status == 401 { Error::NeedsToken } else { Error::NeedsLicence });
            }
            total = h.size;
            if expected.is_none() {
                expected = h.sha256;
            }
        }
        Err(Error::Io(e)) if e.kind() == std::io::ErrorKind::NotConnected => return Err(Error::Io(e)),
        Err(_) => {}
    }
    let agent = agent(true);
    let mut progress = Progress::new(sink);
    let mut attempt = 0u32;
    let mut hasher = Sha256::new();
    let mut hashed: u64 = 0; // bytes of the part the hasher has seen
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        let mut start = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        if start > 0 && total.is_some_and(|t| start >= t) {
            // the part is whole already (a previous run stopped before the rename)
            break;
        }
        let mut req = agent.get(url);
        if let Some(t) = opt.token.filter(|_| takes_token(url)) {
            req = req.header("Authorization", format!("Bearer {t}"));
        }
        if start > 0 {
            req = req.header("Range", format!("bytes={start}-"));
            let _ = sink.send(Event::Line(format!("{name}: resuming at {start} bytes (Range request)")));
        }
        let r = match req.call() {
            Ok(r) => r,
            Err(e) => {
                let (err, transient) = classify(e, url);
                if transient && attempt < RETRIES {
                    let _ = sink.send(Event::Line(format!("{name}: {err}; trying again")));
                    attempt += 1;
                    if !backoff(attempt, cancel) {
                        return Err(Error::Cancelled);
                    }
                    continue;
                }
                return Err(err);
            }
        };
        let status = r.status().as_u16();
        if let Some(e) = auth_error(status, url, &r) {
            return Err(e);
        }
        let append = match status {
            200 => {
                start = 0;
                false
            }
            206 => true,
            416 => {
                // the server will not serve that range: the part is wrong, start over
                let _ = std::fs::remove_file(&part);
                hasher = Sha256::new();
                hashed = 0;
                if attempt < RETRIES {
                    attempt += 1;
                    continue;
                }
                return Err(Error::Http(416, "the file cannot be resumed".into()));
            }
            429 | 500..=599 if attempt < RETRIES => {
                attempt += 1;
                let _ = sink.send(Event::Line(format!("{name}: the server answered {status}; trying again")));
                if !backoff(attempt, cancel) {
                    return Err(Error::Cancelled);
                }
                continue;
            }
            _ => return Err(Error::Http(status, r.status().canonical_reason().unwrap_or("").to_string())),
        };
        if let Some(len) = header(&r, "content-length").and_then(|s| s.parse::<u64>().ok()) {
            total = Some(start + len);
        }
        if append {
            if let Some(t) = header(&r, "content-range").and_then(|s| s.rsplit('/').next().and_then(|t| t.parse::<u64>().ok())) {
                total = Some(t);
            }
        }
        // the hasher must have seen every byte already in the part
        if !append {
            hasher = Sha256::new();
            hashed = 0;
        } else if hashed < start {
            let mut f = std::fs::File::open(&part).map_err(|e| io_err("read", &part, e))?;
            let mut buf = vec![0u8; 1 << 20];
            hasher = Sha256::new();
            hashed = 0;
            while hashed < start {
                let want = ((start - hashed) as usize).min(buf.len());
                let n = f.read(&mut buf[..want]).map_err(|e| io_err("read", &part, e))?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
                hashed += n as u64;
            }
        }
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(append)
            .write(true)
            .truncate(!append)
            .open(&part)
            .map_err(|e| io_err("write", &part, e))?;
        let mut done = start;
        // the body is read on a thread: a read that never returns (stalled connection) cannot be
        // interrupted, so the wait is here, on the chunks, where Cancel and the stall are looked at
        // (the thread is left to end with its connection)
        let (chunks_tx, chunks) = std::sync::mpsc::sync_channel::<std::io::Result<Vec<u8>>>(4);
        std::thread::spawn(move || {
            let mut r = r;
            let mut reader = r.body_mut().as_reader();
            loop {
                let mut buf = vec![0u8; CHUNK];
                match reader.read(&mut buf) {
                    Ok(0) => {
                        let _ = chunks_tx.send(Ok(Vec::new()));
                        break;
                    }
                    Ok(n) => {
                        buf.truncate(n);
                        if chunks_tx.send(Ok(buf)).is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = chunks_tx.send(Err(e));
                        break;
                    }
                }
            }
        });
        progress.report(done, total, true);
        let mut last_bytes = Instant::now();
        let outcome = loop {
            if cancel.load(Ordering::Relaxed) {
                break End::Cancelled;
            }
            match chunks.recv_timeout(POLL) {
                Ok(Ok(chunk)) if chunk.is_empty() => break End::Done,
                Ok(Ok(chunk)) => {
                    last_bytes = Instant::now();
                    if let Err(e) = file.write_all(&chunk) {
                        break End::Failed(io_err("write", &part, e));
                    }
                    hasher.update(&chunk);
                    done += chunk.len() as u64;
                    hashed = done;
                    progress.report(done, total, false);
                }
                Ok(Err(e)) => break End::Dropped(format!("the connection to {} dropped ({e})", host_of(url))),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if last_bytes.elapsed() > STALL {
                        break End::Dropped(format!("no data from {} for {} s", host_of(url), STALL.as_secs()));
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break End::Dropped(format!("the connection to {} dropped", host_of(url))),
            }
        };
        let _ = file.flush();
        drop(file);
        // dropped, or ended short: resume where it stopped, a few times
        let why = match outcome {
            End::Done if total.is_none_or(|t| done >= t) => {
                progress.report(done, total, true);
                break;
            }
            End::Done => format!("the connection ended at {done} of {} bytes", total.unwrap_or(0)),
            End::Dropped(why) => why,
            End::Cancelled => return Err(Error::Cancelled),
            End::Failed(e) => return Err(e),
        };
        // a connection that moved the part on (cut by BODY_LIMIT, or a drop after a while) gives the
        // retries back: only connections that bring nothing use them up
        if append && done > start {
            attempt = 0;
        }
        if attempt >= RETRIES {
            return Err(io_error(std::io::ErrorKind::Other, format!("{name}: {why}")));
        }
        let _ = sink.send(Event::Line(format!("{name}: {why}; resuming")));
        attempt += 1;
        if !backoff(attempt, cancel) {
            return Err(Error::Cancelled);
        }
    }
    // the checksum, over what the hasher saw (the whole part)
    if let Some(exp) = expected {
        let part_len = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        let got = if hashed == part_len && part_len > 0 {
            hex::encode(hasher.finalize())
        } else {
            sha256_of(&part).map_err(|e| io_err("read", &part, e))?
        };
        if got != exp {
            let _ = std::fs::remove_file(&part);
            return Err(Error::Checksum { expected: exp, got });
        }
    }
    if dest.exists() {
        std::fs::remove_file(dest).map_err(|e| io_err("replace", dest, e))?;
    }
    std::fs::rename(&part, dest).map_err(|e| io_err("move into place", dest, e))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::downloads::fake::{FakeServer, Spec};
    use std::sync::atomic::AtomicBool;
    use std::sync::{mpsc, Arc};

    fn temp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("adam_download_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn payload(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i % 251) as u8 ^ (i / 251) as u8).collect()
    }

    fn server(files: &[(&str, Vec<u8>)]) -> FakeServer {
        let mut spec = Spec::default();
        for (name, data) in files {
            spec.file_etags.insert(name.to_string(), hex::encode(Sha256::digest(data)));
            spec.files.insert(name.to_string(), data.clone());
        }
        spec.accepted_token = "hf_good".into();
        FakeServer::start(spec)
    }

    fn sink() -> (Sink, mpsc::Receiver<Event>, Cancel) {
        let (tx, rx) = mpsc::channel();
        (tx, rx, Arc::new(AtomicBool::new(false)))
    }

    /// A server that sends `first` bytes of `data` and then says nothing (the connection stays open); a
    /// request with a Range gets the rest at once when `serve_rest`.
    fn stalling_server(data: Vec<u8>, first: usize, serve_rest: bool) -> (String, Arc<AtomicBool>) {
        use std::io::{BufRead, BufReader};
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/m.bin", l.local_addr().unwrap());
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = stop.clone();
        std::thread::spawn(move || {
            let mut held = Vec::new();
            for s in l.incoming() {
                let Ok(mut s) = s else { break };
                if stopped.load(Ordering::Relaxed) {
                    break;
                }
                let mut from = 0usize;
                let mut lines = BufReader::new(s.try_clone().unwrap());
                loop {
                    let mut line = String::new();
                    if lines.read_line(&mut line).unwrap_or(0) == 0 || line.trim().is_empty() {
                        break;
                    }
                    if let Some(r) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                        from = r.trim().trim_end_matches('-').parse().unwrap_or(0);
                    }
                }
                let n = data.len();
                if from > 0 && serve_rest {
                    let head = format!("HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {from}-{}/{n}\r\nConnection: close\r\n\r\n", n - from, n - 1);
                    let _ = s.write_all(head.as_bytes());
                    let _ = s.write_all(&data[from..]);
                } else {
                    let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {n}\r\n\r\n");
                    let _ = s.write_all(head.as_bytes());
                    let _ = s.write_all(&data[..first]);
                    held.push(s);
                }
            }
        });
        (url, stop)
    }

    #[test]
    fn a_stalled_connection_is_dropped_and_resumed() {
        let data = payload(300_000);
        let (url, stop) = stalling_server(data.clone(), 100_000, true);
        let root = temp("stall");
        let dest = root.join("m.bin");
        let (tx, rx, cancel) = sink();
        let t = Instant::now();
        fetch(&url, &dest, &Options { resume: true, ..Options::default() }, &tx, &cancel).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), data);
        assert!(t.elapsed() < Duration::from_secs(20), "{:?}", t.elapsed());
        let lines: Vec<String> = rx.try_iter().filter_map(|e| if let Event::Line(l) = e { Some(l) } else { None }).collect();
        assert!(lines.iter().any(|l| l.contains("no data from")), "{lines:?}");
        stop.store(true, Ordering::Relaxed);
        let _ = std::net::TcpStream::connect(url.trim_start_matches("http://").split('/').next().unwrap());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn cancel_works_during_a_stalled_read() {
        let data = payload(300_000);
        let (url, stop) = stalling_server(data, 100_000, false);
        let root = temp("stallcancel");
        let dest = root.join("m.bin");
        let (tx, _rx, cancel) = sink();
        let c2 = cancel.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(600));
            c2.store(true, Ordering::Relaxed);
        });
        let t = Instant::now();
        let r = fetch(&url, &dest, &Options { resume: true, ..Options::default() }, &tx, &cancel);
        assert!(matches!(r, Err(Error::Cancelled)), "{r:?}");
        assert!(t.elapsed() < Duration::from_secs(5), "{:?}", t.elapsed());
        stop.store(true, Ordering::Relaxed);
        let _ = std::net::TcpStream::connect(url.trim_start_matches("http://").split('/').next().unwrap());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn full_download_verified_and_progress_reported() {
        let data = payload(600_000);
        let srv = server(&[("a.bin", data.clone())]);
        let root = temp("full");
        let dest = root.join("sub").join("a.bin");
        let (tx, rx, cancel) = sink();
        let url = format!("{}/file/a.bin?chunk=65536&delay_ms=5", srv.url);
        fetch(&url, &dest, &Options { resume: true, ..Options::default() }, &tx, &cancel).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), data);
        assert!(!part_path(&dest).exists());
        let events: Vec<Event> = rx.try_iter().collect();
        let progress: Vec<(u64, Option<u64>)> =
            events.iter().filter_map(|e| if let Event::Progress { done, total, .. } = e { Some((*done, *total)) } else { None }).collect();
        assert!(progress.len() >= 2, "{progress:?}");
        assert_eq!(progress.last().unwrap(), &(600_000, Some(600_000)));
        assert!(progress.iter().all(|(_, t)| *t == Some(600_000)), "the size is known from the start: {progress:?}");
        assert_eq!(srv.state.lock().unwrap().ranges.len(), 0, "no Range on a fresh download");
        // the head
        let h = head(&format!("{}/file/a.bin", srv.url), None).unwrap();
        assert_eq!(h, Head { size: Some(600_000), sha256: Some(hex::encode(Sha256::digest(&data))), status: 200 });
        // already there: kept, with no request
        let n = srv.state.lock().unwrap().file_requests;
        fetch(&url, &dest, &Options { sha256: Some(&hex::encode(Sha256::digest(&data))), ..Options::default() }, &tx, &cancel).unwrap();
        assert_eq!(srv.state.lock().unwrap().file_requests, n);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn resume_sends_one_range_request() {
        let data = payload(400_000);
        let srv = server(&[("b.bin", data.clone())]);
        let root = temp("resume");
        let dest = root.join("b.bin");
        std::fs::write(part_path(&dest), &data[..200_000]).unwrap();
        let (tx, _rx, cancel) = sink();
        fetch(&format!("{}/file/b.bin", srv.url), &dest, &Options { resume: true, ..Options::default() }, &tx, &cancel).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), data);
        assert_eq!(srv.state.lock().unwrap().ranges, ["bytes=200000-"]);
        // without resume, the part is thrown away
        std::fs::write(part_path(&dest), b"garbage").unwrap();
        std::fs::remove_file(&dest).unwrap();
        fetch(&format!("{}/file/b.bin", srv.url), &dest, &Options::default(), &tx, &cancel).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), data);
        assert_eq!(srv.state.lock().unwrap().ranges.len(), 1);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn checksum_mismatch_is_refused() {
        let data = payload(50_000);
        let srv = server(&[("c.bin", data.clone())]);
        let root = temp("sum");
        let dest = root.join("c.bin");
        let (tx, _rx, cancel) = sink();
        let wrong = "0".repeat(64);
        let e = fetch(&format!("{}/file/c.bin", srv.url), &dest, &Options { sha256: Some(&wrong), ..Options::default() }, &tx, &cancel).unwrap_err();
        assert!(matches!(&e, Error::Checksum { expected, got } if *expected == wrong && *got == hex::encode(Sha256::digest(&data))), "{e:?}");
        assert!(!dest.exists() && !part_path(&dest).exists(), "nothing left behind");
        assert!(e.to_string().contains("damaged"));
        // the host's own etag is trusted when the caller gives none: a wrong one refuses the file
        let mut spec = Spec::default();
        spec.files.insert("d.bin".into(), data.clone());
        spec.file_etags.insert("d.bin".into(), "f".repeat(64));
        let srv2 = FakeServer::start(spec);
        let e = fetch(&format!("{}/file/d.bin", srv2.url), &root.join("d.bin"), &Options::default(), &tx, &cancel).unwrap_err();
        assert!(matches!(e, Error::Checksum { .. }), "{e:?}");
        // a right etag passes
        fetch(&format!("{}/file/c.bin", srv.url), &dest, &Options::default(), &tx, &cancel).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn gated_files_map_401_and_403() {
        let data = payload(1000);
        let srv = server(&[("g.bin", data.clone())]);
        let root = temp("gated");
        let dest = root.join("g.bin");
        let (tx, _rx, cancel) = sink();
        let url = format!("{}/gated/g.bin", srv.url);
        assert!(matches!(fetch(&url, &dest, &Options::default(), &tx, &cancel), Err(Error::NeedsToken)));
        assert!(matches!(fetch(&url, &dest, &Options { token: Some("hf_other"), ..Options::default() }, &tx, &cancel), Err(Error::NeedsLicence)));
        fetch(&url, &dest, &Options { token: Some("hf_good"), ..Options::default() }, &tx, &cancel).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), data);
        assert_eq!(head(&url, None).unwrap().status, 401);
        assert_eq!(head(&url, Some("hf_good")).unwrap().status, 200);
        assert!(Error::NeedsLicence.to_string().contains("Agree"));
        assert!(Error::NeedsToken.to_string().contains("token"));
        // a missing file is a plain HTTP error; an unreachable host says so
        let e = fetch(&format!("{}/file/nope.bin", srv.url), &root.join("n.bin"), &Options::default(), &tx, &cancel).unwrap_err();
        assert!(matches!(&e, Error::Http(404, r) if r == "Not Found"), "{e:?}");
        let e = fetch("http://127.0.0.1:9/file/x", &root.join("x.bin"), &Options::default(), &tx, &cancel).unwrap_err();
        assert!(matches!(&e, Error::Io(s) if s.to_string().contains("127.0.0.1")), "{e:?}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn cancel_keeps_the_part_for_a_later_resume() {
        let data = payload(2_000_000);
        let srv = server(&[("e.bin", data.clone())]);
        let root = temp("cancel");
        let dest = root.join("e.bin");
        let (tx, rx, cancel) = sink();
        let url = format!("{}/file/e.bin?chunk=65536&delay_ms=20", srv.url);
        let c2 = cancel.clone();
        let watcher = std::thread::spawn(move || {
            // cancel once some bytes are in, well before the end
            for e in rx.iter() {
                if let Event::Progress { done, .. } = e {
                    if done >= 200_000 {
                        c2.store(true, Ordering::Relaxed);
                        break;
                    }
                }
            }
        });
        let r = fetch(&url, &dest, &Options { resume: true, ..Options::default() }, &tx, &cancel);
        drop(tx);
        let _ = watcher.join();
        assert!(matches!(r, Err(Error::Cancelled)), "{r:?}");
        let part = std::fs::metadata(part_path(&dest)).map(|m| m.len()).unwrap_or(0);
        assert!(part > 0 && part < 2_000_000, "part of {part} bytes kept");
        // the rest comes with one Range request
        let (tx, _rx, cancel) = sink();
        fetch(&format!("{}/file/e.bin", srv.url), &dest, &Options { resume: true, ..Options::default() }, &tx, &cancel).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), data);
        assert_eq!(srv.state.lock().unwrap().ranges, [format!("bytes={part}-")]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn hosts_and_etags() {
        assert_eq!(host_of("https://huggingface.co/Lightricks/LTX-2.5/resolve/main/x"), "huggingface.co");
        assert_eq!(host_of("http://127.0.0.1:8188/file/a?b=1"), "127.0.0.1");
        assert!(is_hugging_face("https://cdn-lfs.huggingface.co/x") && is_hugging_face("https://hf.co/x"));
        assert!(!is_hugging_face("https://github.com/x"));
        // the token goes to Hugging Face, over https, nowhere else
        for ok in ["https://huggingface.co/a/b/resolve/main/x", "https://cdn-lfs.huggingface.co/x", "HTTPS://hf.co/x"] {
            assert!(takes_token(ok), "{ok}");
        }
        for no in ["http://huggingface.co/x", "https://github.com/a/b/archive/c.tar.gz", "https://example.com/x", "https://huggingface.co.example.com/x", "https://user@evil.example/x", "ftp://hf.co/x", "https://"] {
            assert!(!takes_token(no), "{no}");
        }
        assert!(!takes_token("https://api.github.com/repos/a/b/tarball/c"), "nothing of GitHub's takes a token");
        assert_eq!(
            sha_from_etag("\"f15ec21298c160472217e881c1d33dc8312cec2f152e7fa1f9613d299cad3e3f\""),
            Some("f15ec21298c160472217e881c1d33dc8312cec2f152e7fa1f9613d299cad3e3f".into())
        );
        assert_eq!(sha_from_etag("W/\"7e-ZAf7l9Xd/hW8408S8VqNpR3Q2cQ\""), None);
        assert_eq!(part_path(Path::new("/m/loras/x.safetensors")), PathBuf::from("/m/loras/x.safetensors.part"));
    }
}
