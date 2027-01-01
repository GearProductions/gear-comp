//! Helper programs (feature `helper`): the way an add-on gives an application something that
//! runs in its own process, an AI model or a provider for example. A crash or a hang of the
//! helper is an error the application reports, never the application's own crash.
//!
//! The application starts the program the manifest names. The two exchange one JSON document
//! per line: the application writes calls on the helper's standard input,
//! `{"id":1,"method":"...","params":{...}}`, and the helper answers each on its standard output
//! with `{"id":1,"result":{...}}` or `{"id":1,"error":"..."}`. While it works on a call the
//! helper may write `{"event":"...","params":{...}}` lines (progress). The first call is always
//! `hello`. The helper's standard output carries nothing else; what it wants to log goes on its
//! standard error.
//!
//! Large data never goes through the pipe. The application makes a folder for the session and
//! both sides name files in it: raw little-endian buffers, described in the JSON by a
//! [`Buffer`] (file name, element type, shape). The folder is removed when the [`Helper`] is
//! dropped.
//!
//! [`Helper`] is the application's side; [`serve`] is the helper's side, for helpers written in
//! Rust. docs/ADDONS.md has the protocol for other languages.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::error::{Error, Result};

/// The protocol this crate speaks.
pub const PROTOCOL: u32 = 1;
/// A line longer than this is not an answer: the helper is stopped.
pub const LINE_MAX_BYTES: usize = 8 << 20;
/// How much of the helper's standard error is kept for error reports.
const STDERR_KEPT: usize = 16 << 10;

/// A block of numbers in a file of the session folder: `shape` elements of type `dtype`, in
/// little-endian order, row-major, nothing else in the file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Buffer {
    /// The file's name in the session folder (a name, not a path).
    pub file: String,
    /// `u8`, `i8`, `u16`, `i16`, `f16`, `u32`, `i32`, `f32`, `u64`, `i64` or `f64`.
    pub dtype: String,
    pub shape: Vec<usize>,
}

impl Buffer {
    /// The size in bytes of one element of a type; `None` for a type the protocol does not have.
    pub fn element_size(dtype: &str) -> Option<usize> {
        match dtype {
            "u8" | "i8" => Some(1),
            "u16" | "i16" | "f16" => Some(2),
            "u32" | "i32" | "f32" => Some(4),
            "u64" | "i64" | "f64" => Some(8),
            _ => None,
        }
    }

    /// The size in bytes the file must have.
    pub fn byte_len(&self) -> Option<usize> {
        let element = Buffer::element_size(&self.dtype)?;
        self.shape.iter().try_fold(element, |n, d| n.checked_mul(*d))
    }
}

fn buffer_path(session: &Path, name: &str) -> std::result::Result<PathBuf, String> {
    crate::paths::check_relative(name)?;
    if name.contains('/') {
        return Err(format!("\"{name}\": a buffer is a file of the session folder, not of a folder in it"));
    }
    Ok(session.join(name))
}

/// Writes a buffer in a session folder. Used by both sides.
pub fn write_buffer(session: &Path, name: &str, dtype: &str, shape: &[usize], bytes: &[u8]) -> Result<Buffer> {
    let buffer = Buffer {
        file: name.to_string(),
        dtype: dtype.to_string(),
        shape: shape.to_vec(),
    };
    match buffer.byte_len() {
        Some(n) if n == bytes.len() => {}
        Some(n) => {
            return Err(Error::Mismatch {
                what: "the buffer's size in bytes",
                expected: n.to_string(),
                found: bytes.len().to_string(),
            })
        }
        None => {
            return Err(Error::Invalid(format!(
                "\"{dtype}\" with shape {shape:?} is not a buffer the protocol has"
            )))
        }
    }
    let path = buffer_path(session, name).map_err(Error::Invalid)?;
    std::fs::write(&path, bytes).map_err(|e| Error::io("writing", &path, e))?;
    Ok(buffer)
}

/// Reads a buffer from a session folder, checking that the file has the size its description
/// says. Used by both sides.
pub fn read_buffer(session: &Path, buffer: &Buffer) -> Result<Vec<u8>> {
    let expected = buffer.byte_len().ok_or_else(|| {
        Error::Invalid(format!(
            "\"{}\" with shape {:?} is not a buffer the protocol has",
            buffer.dtype, buffer.shape
        ))
    })?;
    let path = buffer_path(session, &buffer.file).map_err(Error::Invalid)?;
    let size = std::fs::metadata(&path).map_err(|e| Error::io("reading", &path, e))?.len();
    if size != expected as u64 {
        return Err(Error::Mismatch {
            what: "the buffer's size in bytes",
            expected: expected.to_string(),
            found: size.to_string(),
        });
    }
    std::fs::read(&path).map_err(|e| Error::io("reading", &path, e))
}

/// 32-bit floats as the bytes of a buffer.
pub fn f32_to_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The bytes of a buffer as 32-bit floats. A length that is not a multiple of 4 loses its end.
pub fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

/// What a helper says of itself in answer to `hello`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Info {
    pub name: String,
    pub version: String,
    /// The slots of the application it serves (`tracker.guide`, `matte.model`...).
    #[serde(default)]
    pub slots: Vec<String>,
}

/// How a helper is started.
#[derive(Clone, Debug)]
pub struct Options {
    /// The application's id, told to the helper in `hello`.
    pub app: String,
    /// Arguments for the program.
    pub args: Vec<String>,
    /// How long the helper has to answer `hello`.
    pub hello_timeout: Duration,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            app: String::new(),
            args: Vec::new(),
            hello_timeout: Duration::from_secs(30),
        }
    }
}

enum Line {
    Text(String),
    /// A line over the size limit, or bytes that are not UTF-8.
    Unreadable(String),
}

struct Running {
    child: Child,
    stdin: ChildStdin,
    lines: Receiver<Line>,
}

/// A helper program, started and spoken to by the application. One call at a time.
pub struct Helper {
    program: PathBuf,
    session: PathBuf,
    options: Options,
    running: Option<Running>,
    stderr: Arc<Mutex<VecDeque<u8>>>,
    stderr_reader: Option<std::thread::JoinHandle<()>>,
    info: Info,
    next_id: u64,
}

fn read_lines(stdout: impl Read, send: std::sync::mpsc::Sender<Line>) {
    let mut reader = BufReader::new(stdout);
    loop {
        let mut line = Vec::new();
        match (&mut reader).take(LINE_MAX_BYTES as u64 + 1).read_until(b'\n', &mut line) {
            Ok(0) | Err(_) => return,
            Ok(_) => {}
        }
        let whole = line.ends_with(b"\n");
        let message = if !whole && line.len() > LINE_MAX_BYTES {
            Line::Unreadable(format!("a line of more than {LINE_MAX_BYTES} bytes"))
        } else {
            match String::from_utf8(line) {
                Ok(text) => Line::Text(text),
                Err(_) => Line::Unreadable("bytes that are not UTF-8 text".to_string()),
            }
        };
        let stop = matches!(message, Line::Unreadable(_));
        if send.send(message).is_err() || stop {
            return;
        }
    }
}

fn keep_stderr(stderr: impl Read, kept: Arc<Mutex<VecDeque<u8>>>) {
    let mut reader = stderr;
    let mut buffer = [0u8; 4096];
    while let Ok(n) = reader.read(&mut buffer) {
        if n == 0 {
            break;
        }
        let mut kept = kept.lock().unwrap_or_else(|p| p.into_inner());
        kept.extend(&buffer[..n]);
        let over = kept.len().saturating_sub(STDERR_KEPT);
        kept.drain(..over);
    }
}

fn shorten(line: &str) -> String {
    let line = line.trim_end();
    if line.chars().count() > 200 {
        format!("{}...", line.chars().take(200).collect::<String>())
    } else {
        line.to_string()
    }
}

impl Helper {
    /// Starts a helper with the default options. `session_dir` is a folder for this helper
    /// alone: it is created if it is not there, and removed with everything in it when the
    /// `Helper` is dropped.
    pub fn start(program: &Path, session_dir: &Path) -> Result<Helper> {
        Helper::start_with(program, session_dir, Options::default())
    }

    pub fn start_with(program: &Path, session_dir: &Path, options: Options) -> Result<Helper> {
        std::fs::create_dir_all(session_dir).map_err(|e| Error::io("creating", session_dir, e))?;
        // absolute, and as the user would write it: the helper may be written in any language
        let session = std::path::absolute(session_dir).map_err(|e| Error::io("finding", session_dir, e))?;
        let mut helper = Helper {
            program: program.to_path_buf(),
            session,
            options,
            running: None,
            stderr: Arc::new(Mutex::new(VecDeque::new())),
            stderr_reader: None,
            info: Info {
                name: String::new(),
                version: String::new(),
                slots: Vec::new(),
            },
            next_id: 0,
        };
        helper.launch()?;
        Ok(helper)
    }

    fn launch(&mut self) -> Result<()> {
        self.stop();
        let failed = |reason: String| Error::HelperStart {
            path: self.program.clone(),
            reason,
        };
        let mut command = Command::new(&self.program);
        command
            .args(&self.options.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(folder) = self.program.parent().filter(|p| p.is_dir()) {
            // beside its own files, where its libraries and models are
            command.current_dir(folder);
        }
        crate::platform::no_console_window(&mut command);
        let mut child = command.spawn().map_err(|e| failed(e.to_string()))?;
        let (Some(stdin), Some(stdout), Some(stderr)) = (child.stdin.take(), child.stdout.take(), child.stderr.take()) else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(failed("its standard input and output could not be opened".to_string()));
        };
        let (send, lines) = std::sync::mpsc::channel();
        std::thread::spawn(move || read_lines(stdout, send));
        self.stderr = Arc::new(Mutex::new(VecDeque::new()));
        let kept = self.stderr.clone();
        self.stderr_reader = Some(std::thread::spawn(move || keep_stderr(stderr, kept)));
        self.running = Some(Running { child, stdin, lines });

        let hello = json!({ "protocol": PROTOCOL, "app": self.options.app, "session": self.session.to_string_lossy() });
        let answer = match self.call("hello", hello, self.options.hello_timeout) {
            Ok(answer) => answer,
            Err(e) => {
                self.stop();
                return Err(e);
            }
        };
        let protocol = answer.get("protocol").and_then(Value::as_u64);
        if protocol != Some(PROTOCOL as u64) {
            self.stop();
            return Err(Error::HelperProtocol(format!(
                "it speaks protocol {}, this application speaks protocol {PROTOCOL}",
                protocol.map_or("?".to_string(), |p| p.to_string())
            )));
        }
        match serde_json::from_value::<Info>(answer) {
            Ok(info) => self.info = info,
            Err(e) => {
                self.stop();
                return Err(Error::HelperProtocol(format!("its answer to hello is incomplete: {e}")));
            }
        }
        Ok(())
    }

    /// Starts the program again after a crash, a timeout or a protocol error, in the same
    /// session folder. Files already in the folder stay.
    pub fn restart(&mut self) -> Result<()> {
        self.launch()
    }

    /// What the helper said of itself.
    pub fn info(&self) -> &Info {
        &self.info
    }

    pub fn session_dir(&self) -> &Path {
        &self.session
    }

    /// True while the program runs.
    pub fn is_running(&mut self) -> bool {
        match &mut self.running {
            Some(r) => matches!(r.child.try_wait(), Ok(None)),
            None => false,
        }
    }

    /// The end of what the helper wrote on its standard error since it was started.
    pub fn stderr(&self) -> String {
        let kept = self.stderr.lock().unwrap_or_else(|p| p.into_inner());
        let bytes: Vec<u8> = kept.iter().copied().collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Stops the program: its input is closed, it gets two seconds to leave, then it is ended.
    pub fn stop(&mut self) {
        let Some(Running { mut child, stdin, .. }) = self.running.take() else {
            return;
        };
        drop(stdin);
        for _ in 0..40 {
            if !matches!(child.try_wait(), Ok(None)) {
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let _ = child.kill();
        let _ = child.wait();
    }

    fn end_now(&mut self) {
        if let Some(mut r) = self.running.take() {
            let _ = r.child.kill();
            let _ = r.child.wait();
        }
    }

    fn crashed(&mut self) -> Error {
        let status = match self.running.take() {
            Some(mut r) => {
                // its output closed: it is leaving; give it a moment to be gone
                let mut status = None;
                for _ in 0..40 {
                    if let Ok(Some(s)) = r.child.try_wait() {
                        status = Some(s);
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }
                match status {
                    Some(s) => s.to_string(),
                    None => {
                        let _ = r.child.kill();
                        let _ = r.child.wait();
                        "it closed its output".to_string()
                    }
                }
            }
            None => "it is not running".to_string(),
        };
        // its last messages: wait for the thread that reads its standard error to reach the end
        if let Some(reader) = self.stderr_reader.take() {
            for _ in 0..100 {
                if reader.is_finished() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        Error::HelperCrashed {
            status,
            stderr: self.stderr(),
        }
    }

    /// Calls a method and waits for its answer. `timeout` is the longest the helper may stay
    /// silent; when it passes, the helper is stopped. After any error but
    /// [`Error::HelperAnswered`] the helper is no longer running: [`Helper::restart`] it.
    pub fn call(&mut self, method: &str, params: Value, timeout: Duration) -> Result<Value> {
        self.call_with(method, params, timeout, &mut |_, _| {})
    }

    /// As [`Helper::call`], with the helper's events (their name and params) given to `events`
    /// as they come. Each event starts the timeout again.
    pub fn call_with(&mut self, method: &str, params: Value, timeout: Duration, events: &mut dyn FnMut(&str, &Value)) -> Result<Value> {
        let id = self.next_id;
        self.next_id += 1;
        let Some(running) = &mut self.running else { return Err(self.crashed()) };
        let mut line = json!({ "id": id, "method": method, "params": params }).to_string();
        line.push('\n');
        if running.stdin.write_all(line.as_bytes()).and_then(|()| running.stdin.flush()).is_err() {
            return Err(self.crashed());
        }
        loop {
            let Some(running) = &mut self.running else { return Err(self.crashed()) };
            let text = match running.lines.recv_timeout(timeout) {
                Ok(Line::Text(text)) => text,
                Ok(Line::Unreadable(what)) => {
                    self.end_now();
                    return Err(Error::HelperProtocol(format!("it wrote {what}")));
                }
                Err(RecvTimeoutError::Timeout) => {
                    self.end_now();
                    return Err(Error::HelperTimeout {
                        method: method.to_string(),
                        seconds: timeout.as_secs_f64(),
                    });
                }
                Err(RecvTimeoutError::Disconnected) => return Err(self.crashed()),
            };
            if text.trim().is_empty() {
                continue;
            }
            let message: Value = match serde_json::from_str(&text) {
                Ok(Value::Object(map)) => Value::Object(map),
                _ => {
                    self.end_now();
                    return Err(Error::HelperProtocol(format!(
                        "it wrote a line that is not an answer: {}",
                        shorten(&text)
                    )));
                }
            };
            if let Some(name) = message.get("event").and_then(Value::as_str) {
                events(name, message.get("params").unwrap_or(&Value::Null));
                continue;
            }
            if message.get("id").and_then(Value::as_u64) != Some(id) {
                self.end_now();
                return Err(Error::HelperProtocol(format!("it answered a call that was not made: {}", shorten(&text))));
            }
            if let Some(error) = message.get("error") {
                return Err(Error::HelperAnswered(
                    error.as_str().map(str::to_string).unwrap_or_else(|| error.to_string()),
                ));
            }
            return Ok(message.get("result").cloned().unwrap_or(Value::Null));
        }
    }

    /// Writes a buffer in the session folder, to name in a call's params.
    pub fn write_buffer(&self, name: &str, dtype: &str, shape: &[usize], bytes: &[u8]) -> Result<Buffer> {
        write_buffer(&self.session, name, dtype, shape, bytes)
    }

    /// Reads a buffer the helper named in an answer.
    pub fn read_buffer(&self, buffer: &Buffer) -> Result<Vec<u8>> {
        read_buffer(&self.session, buffer)
    }
}

impl Drop for Helper {
    fn drop(&mut self) {
        self.stop();
        let _ = std::fs::remove_dir_all(&self.session);
    }
}

/// One call, as the helper's side sees it.
pub struct Call<'a> {
    pub method: &'a str,
    pub params: &'a Value,
    session: &'a Path,
}

impl Call<'_> {
    /// The session folder the application made.
    pub fn session_dir(&self) -> &Path {
        self.session
    }

    /// Reads a buffer the application named in the params.
    pub fn read_buffer(&self, buffer: &Buffer) -> std::result::Result<Vec<u8>, String> {
        read_buffer(self.session, buffer).map_err(|e| e.to_string())
    }

    /// Writes a buffer in the session folder, to name in the answer.
    pub fn write_buffer(&self, name: &str, dtype: &str, shape: &[usize], bytes: &[u8]) -> std::result::Result<Buffer, String> {
        write_buffer(self.session, name, dtype, shape, bytes).map_err(|e| e.to_string())
    }

    /// Tells the application something while the call is still running (progress).
    pub fn event(&self, name: &str, params: Value) {
        write_line(&json!({ "event": name, "params": params }));
    }
}

fn write_line(message: &Value) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{message}");
    let _ = out.flush();
}

/// The helper's side: answers calls until the application closes the input, then returns.
/// `hello` is answered here with `info`; every other call goes to `handler`, whose `Ok` is the
/// call's result and whose `Err` is its error text. Nothing but this function may write on the
/// program's standard output.
///
/// ```no_run
/// use gear_addon::helper::{serve, Info};
/// let info = Info { name: "example".into(), version: "1.0.0".into(), slots: vec!["example.echo".into()] };
/// serve(info, |call| match call.method {
///     "echo" => Ok(call.params.clone()),
///     other => Err(format!("unknown method {other}")),
/// })
/// .unwrap();
/// ```
pub fn serve(info: Info, mut handler: impl FnMut(&Call<'_>) -> std::result::Result<Value, String>) -> std::io::Result<()> {
    let stdin = std::io::stdin();
    let mut session: Option<PathBuf> = None;
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let Ok(message) = serde_json::from_str::<Value>(&line) else {
            // not a call: nothing to answer to
            eprintln!("ignored a line that is not a call");
            continue;
        };
        let id = message.get("id").cloned().unwrap_or(Value::Null);
        let method = message.get("method").and_then(Value::as_str).unwrap_or("");
        let params = message.get("params").unwrap_or(&Value::Null);
        let answer = if method == "hello" {
            let theirs = params.get("protocol").and_then(Value::as_u64);
            match params.get("session").and_then(Value::as_str) {
                _ if theirs != Some(PROTOCOL as u64) => Err(format!("this helper speaks protocol {PROTOCOL}")),
                Some(folder) => {
                    session = Some(PathBuf::from(folder));
                    Ok(json!({ "protocol": PROTOCOL, "name": info.name, "version": info.version, "slots": info.slots }))
                }
                None => Err("hello names no session folder".to_string()),
            }
        } else if let Some(folder) = &session {
            handler(&Call {
                method,
                params,
                session: folder,
            })
        } else {
            Err("the first call must be hello".to_string())
        };
        match answer {
            Ok(result) => write_line(&json!({ "id": id, "result": result })),
            Err(error) => write_line(&json!({ "id": id, "error": error })),
        }
    }
    Ok(())
}
