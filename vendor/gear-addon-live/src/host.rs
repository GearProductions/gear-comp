//! The application's side: one [`Session`] per program, started at first use.
//! Run commands and renders on worker threads so the window can answer the program.

use crate::commands::{self, Prepared};
use crate::frame::{floats, FrameFile};
use crate::job::{without_addresses, without_addresses_in, Code, End, Fault, Listing, Progress, Request};
use crate::wire::{self, CommandError, CommandResult, FrameJob, Input, Paint, ToApp, ToProgram};
use gear_addon::CommandSpec;
use serde_json::{Map, Value};
use std::collections::{HashMap, VecDeque};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// How long a program has to say it is ready.
const START_LIMIT: Duration = Duration::from_secs(30);
/// How long a frame may take before the program is taken for hung.
const RENDER_LIMIT: Duration = Duration::from_secs(300);
/// A panel that has not answered for this long says so.
const SLOW: Duration = Duration::from_secs(3);
/// How long a program has to leave once it is asked to: its jobs may be on a remote machine, to
/// be taken off it.
const LEAVE_LIMIT: Duration = Duration::from_secs(5);
/// How much of the program's standard error is kept for its failure message.
const STDERR_KEPT: usize = 4096;

/// What the application says of itself to a program.
#[derive(Clone, Debug, Default)]
pub struct AppInfo {
    pub id: String,
    pub version: String,
    /// The interface's language (`en`, `fr`...).
    pub language: String,
}

/// Something the program asks the application. Answer with [`Session::answer`].
#[derive(Clone, Debug)]
pub struct Call {
    pub id: u64,
    pub method: String,
    pub params: Value,
}

impl Call {
    /// Reads a `command` call. The application's command table checks the arguments.
    pub fn command(&self) -> Result<(&str, &Value), CommandError> {
        if self.method != "command" {
            return Err("expected a command call".into());
        }
        let name = self.params["name"]
            .as_str()
            .ok_or_else(|| CommandError::bad_argument("command needs a name"))?;
        let arguments = &self.params["arguments"];
        if !arguments.is_object() {
            return Err(CommandError::bad_argument("command arguments must be an object"));
        }
        Ok((name, arguments))
    }
}

#[test]
fn a_command_needs_a_name_and_an_arguments_object() {
    for params in [
        serde_json::json!({ "arguments": {} }),
        serde_json::json!({ "name": "find" }),
        serde_json::json!({ "name": "find", "arguments": [] }),
    ] {
        let call = Call {
            id: 1,
            method: "command".into(),
            params,
        };
        assert!(call.command().is_err(), "{call:?}");
    }
}

/// A node's frame to render.
#[derive(Clone, Debug, Default)]
pub struct Render {
    pub node: String,
    pub instance: u64,
    pub width: u32,
    pub height: u32,
    pub full: [u32; 2],
    pub scale: f64,
    pub time: f64,
    pub inputs: Vec<bool>,
    pub values: Map<String, Value>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub enum Phase {
    /// Not started, or ended by [`Session::restart`].
    #[default]
    Idle,
    Starting,
    Running,
    /// It ended, or was stopped, with the reason. [`Session::restart`] tries again.
    Failed(String),
}

type Wake = Arc<dyn Fn() + Send + Sync>;
type RenderEnd = Result<f64, String>;

/// What the program says of a job.
pub(crate) enum JobNews {
    Progress(Progress),
    Ended(End),
}

/// A panel's paints that the window has not taken yet.
#[derive(Default)]
struct ViewState {
    paints: VecDeque<(Paint, Vec<u8>)>,
    /// The input waiting for its paint, and since when.
    waiting: Option<(u64, Instant)>,
}

#[derive(Default)]
struct Live {
    /// Counts the starts and stops: what an ended program's threads still say is not taken for the next one's.
    run: u64,
    starts: u64,
    phase: Phase,
    child: Option<Child>,
    out: Option<Sender<(ToProgram, Vec<u8>)>>,
    views: HashMap<u32, ViewState>,
    renders: HashMap<u64, Sender<RenderEnd>>,
    commands: HashMap<u64, Sender<CommandResult>>,
    standalone: bool,
    calls: VecDeque<Call>,
    jobs: HashMap<u64, Sender<JobNews>>,
    imports: HashMap<u64, Sender<Result<Vec<String>, Fault>>>,
    /// The tasks last told, and whether they were asked for.
    tasks: Option<Arc<Listing>>,
    tasks_asked: bool,
    /// The state last sent.
    state: Value,
    stderr: Vec<u8>,
}

struct Shared {
    program: PathBuf,
    app: AppInfo,
    folder: PathBuf,
    live: Mutex<Live>,
    wake: Mutex<Option<Wake>>,
    next: AtomicU64,
    /// Mapped files not in use, with the number of floats they hold.
    free: Mutex<Vec<(String, usize, FrameFile)>>,
}

/// An add-on's program. Clones are the same session; the program ends with the last one.
#[derive(Clone)]
pub struct Session {
    shared: Arc<Shared>,
    _end: Arc<Ender>,
}

/// Ends the program when the last [`Session`] is dropped (the reading threads hold `Shared`).
struct Ender(Arc<Shared>);

impl Drop for Ender {
    fn drop(&mut self) {
        stop(&mut lock(&self.0.live), Phase::Idle, STOPPED);
        lock(&self.0.free).clear();
        let _ = std::fs::remove_dir_all(&self.0.folder);
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

const STOPPED: &str = "the add-on was stopped";

/// Ends the program: asked to, then, if it is still there after [`LEAVE_LIMIT`], killed. `why`
/// is told to what waits for it, unless the phase says it.
fn stop(live: &mut Live, phase: Phase, why: &str) {
    if let Some(out) = live.out.take() {
        let _ = out.send((ToProgram::Quit, Vec::new()));
    }
    if let Some(mut child) = live.child.take() {
        std::thread::spawn(move || {
            let t0 = Instant::now();
            while t0.elapsed() < LEAVE_LIMIT {
                if !matches!(child.try_wait(), Ok(None)) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            let _ = child.kill();
            let _ = child.wait();
        });
    }
    // the end of what the program printed is in it
    let phase = match phase {
        Phase::Failed(why) => Phase::Failed(without_addresses(&why)),
        phase => phase,
    };
    let why = match &phase {
        Phase::Failed(why) => why.clone(),
        _ => why.to_string(),
    };
    for (_, end) in live.renders.drain() {
        let _ = end.send(Err(why.clone()));
    }
    for (_, end) in live.commands.drain() {
        let _ = end.send(Err(CommandError::new("program_ended", &why)));
    }
    let fault = Fault::new(Code::Crashed, why, "run it again: the add-on starts anew");
    for (_, news) in live.jobs.drain() {
        let _ = news.send(JobNews::Ended(End::Failed { fault: fault.clone() }));
    }
    for (_, end) in live.imports.drain() {
        let _ = end.send(Err(fault.clone()));
    }
    live.tasks = None;
    live.tasks_asked = false;
    live.calls.clear();
    for v in live.views.values_mut() {
        *v = ViewState::default();
    }
    live.run += 1;
    live.phase = phase;
}

impl Session {
    /// The session of an add-on's program. Nothing is started yet.
    pub fn new(program: &Path, app: AppInfo) -> Session {
        static SERIAL: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join("gear-addon-live");
        forget_old(&root);
        let folder = root.join(format!("{}-{}", std::process::id(), SERIAL.fetch_add(1, Ordering::Relaxed)));
        let shared = Arc::new(Shared {
            program: program.to_path_buf(),
            app,
            folder,
            live: Mutex::default(),
            wake: Mutex::default(),
            next: AtomicU64::new(1),
            free: Mutex::default(),
        });
        Session {
            _end: Arc::new(Ender(shared.clone())),
            shared,
        }
    }

    /// For the tool. There is no application to take the program's calls.
    pub fn standalone(program: &Path) -> Session {
        let session = Self::new(
            program,
            AppInfo {
                id: "gear-addon".into(),
                version: env!("CARGO_PKG_VERSION").into(),
                language: "en".into(),
            },
        );
        lock(&session.shared.live).standalone = true;
        session
    }

    /// What to call, from another thread, when there is something new to show or to answer.
    pub fn on_news(&self, wake: impl Fn() + Send + Sync + 'static) {
        *lock(&self.shared.wake) = Some(Arc::new(wake));
    }

    pub fn phase(&self) -> Phase {
        lock(&self.shared.live).phase.clone()
    }

    /// The program's process, while it runs.
    pub fn process(&self) -> Option<u32> {
        lock(&self.shared.live).child.as_ref().map(Child::id)
    }

    /// How often the program was started. When it differs from the last time, the program lost what it held
    /// since: tell whoever relies on it.
    pub fn starts(&self) -> u64 {
        lock(&self.shared.live).starts
    }

    /// Stops the program, if it runs, so that it starts again at the next use.
    pub fn restart(&self) {
        self.end(STOPPED);
    }

    /// Lets a program that failed be started again. One that runs is left alone.
    pub(crate) fn revive(&self) {
        let mut live = lock(&self.shared.live);
        if matches!(live.phase, Phase::Failed(_)) {
            live.phase = Phase::Idle;
        }
    }

    /// Stops the program, saying why to the frames and the jobs it leaves.
    pub(crate) fn end(&self, why: &str) {
        stop(&mut lock(&self.shared.live), Phase::Idle, why);
    }

    /// What the application says it is.
    pub fn app(&self) -> &AppInfo {
        &self.shared.app
    }

    /// Starts the program when it has not been. One that failed stays so until [`Session::restart`].
    pub fn start(&self) {
        let mut live = lock(&self.shared.live);
        if live.phase == Phase::Idle {
            if let Err(why) = launch(&self.shared, &mut live) {
                stop(&mut live, Phase::Failed(why), "");
            }
        }
    }

    fn send(&self, message: ToProgram, blob: Vec<u8>) {
        self.start();
        if let Some(out) = &lock(&self.shared.live).out {
            let _ = out.send((message, blob));
        }
    }

    /// Tells the program what the application shows, including `document` (file path or null).
    /// Sent only when it changed, without starting the program.
    pub fn set_state(&self, state: &Value) {
        let mut live = lock(&self.shared.live);
        if live.state != *state {
            live.state = state.clone();
            if let Some(out) = &live.out {
                let _ = out.send((ToProgram::State { state: state.clone() }, Vec::new()));
            }
        }
    }

    /// What the program asks, oldest first.
    pub fn take_calls(&self) -> Vec<Call> {
        lock(&self.shared.live).calls.drain(..).collect()
    }

    pub fn answer(&self, id: u64, result: Result<(Value, Vec<u8>), CommandError>) {
        let (result, blob, error) = match result {
            Ok((v, blob)) => (v, blob, None),
            Err(e) => (Value::Null, Vec::new(), Some(e)),
        };
        // a program that ended meanwhile does not start again for an answer
        if let Some(out) = &lock(&self.shared.live).out {
            let _ = out.send((ToProgram::Answer { id, result, error }, blob));
        }
    }

    /// Runs a declared command on this session, starting the program if needed.
    /// Wait on a worker thread. A timeout gives up the answer, leaving other calls alone.
    pub fn command(&self, commands: &[CommandSpec], name: &str, arguments: &Value, limit: Duration) -> CommandResult {
        self.run_prepared(commands::prepare(commands, name, arguments)?, limit)
    }

    /// Run a call checked by [`commands::prepare`].
    pub fn run_prepared(&self, command: Prepared<'_>, limit: Duration) -> CommandResult {
        let Prepared { name, arguments } = command;
        let (tx, rx) = channel();
        self.revive();
        let id = self
            .ask(
                |id| ToProgram::Command {
                    id,
                    command: name.into(),
                    arguments,
                },
                |live, id| drop(live.commands.insert(id, tx)),
            )
            .map_err(|f| CommandError::new("program_ended", f.message.text))?;
        match rx.recv_timeout(limit) {
            Ok(result) => result,
            Err(RecvTimeoutError::Disconnected) => Err(CommandError::new("program_ended", "the add-on ended")),
            Err(RecvTimeoutError::Timeout) => {
                lock(&self.shared.live).commands.remove(&id);
                Err(CommandError::new("timeout", format!("timed out waiting for \"{name}\"")))
            }
        }
    }

    /// A number no other panel of this session has.
    pub fn new_view(&self) -> u32 {
        self.shared.next.fetch_add(1, Ordering::Relaxed) as u32
    }

    /// Sends a panel's input, unless one is still waiting for its paint. Says whether it went.
    pub fn send_input(&self, view: u32, panel: &str, input: Input) -> bool {
        {
            let mut live = lock(&self.shared.live);
            let v = live.views.entry(view).or_default();
            if v.waiting.is_some() {
                return false;
            }
            v.waiting = Some((input.seq, Instant::now()));
        }
        self.send(
            ToProgram::Input {
                view,
                panel: panel.to_string(),
                input,
            },
            Vec::new(),
        );
        true
    }

    /// The paints that came for a panel, oldest first. Each must be taken: textures build up.
    pub fn take_paints(&self, view: u32) -> Vec<(Paint, Vec<u8>)> {
        lock(&self.shared.live)
            .views
            .get_mut(&view)
            .map(|v| v.paints.drain(..).collect())
            .unwrap_or_default()
    }

    pub fn shown(&self, view: u32, seq: u64) {
        if let Some(out) = &lock(&self.shared.live).out {
            let _ = out.send((ToProgram::Shown { view, seq }, Vec::new()));
        }
    }

    pub fn close_view(&self, view: u32) {
        let mut live = lock(&self.shared.live);
        live.views.remove(&view);
        if let Some(out) = &live.out {
            let _ = out.send((ToProgram::Close { view }, Vec::new()));
        }
    }

    /// Whether a panel's input has waited too long for its paint.
    pub fn is_slow(&self, view: u32) -> bool {
        lock(&self.shared.live)
            .views
            .get(&view)
            .and_then(|v| v.waiting)
            .is_some_and(|(_, t)| t.elapsed() > SLOW)
    }

    /// The tasks, once the program has told them; the first call asks for them.
    pub(crate) fn tasks(&self) -> Option<Arc<Listing>> {
        self.start();
        let mut live = lock(&self.shared.live);
        if !live.tasks_asked {
            if let Some(out) = &live.out {
                let _ = out.send((ToProgram::Tasks, Vec::new()));
                live.tasks_asked = true;
            }
        }
        live.tasks.clone()
    }

    /// Hands a message to the program with what waits for its answer.
    fn ask(&self, message: impl FnOnce(u64) -> ToProgram, wait: impl FnOnce(&mut Live, u64)) -> Result<u64, Fault> {
        self.start();
        let id = self.shared.next.fetch_add(1, Ordering::Relaxed);
        let mut live = lock(&self.shared.live);
        let Some(out) = &live.out else {
            let why = match &live.phase {
                Phase::Failed(why) => why.clone(),
                _ => STOPPED.to_string(),
            };
            return Err(Fault::new(Code::Crashed, why, ""));
        };
        let _ = out.send((message(id), Vec::new()));
        wait(&mut live, id);
        Ok(id)
    }

    pub(crate) fn import(&self, path: String) -> Result<Receiver<Result<Vec<String>, Fault>>, Fault> {
        let (tx, rx) = channel();
        self.ask(|id| ToProgram::Import { id, path }, |live, id| drop(live.imports.insert(id, tx)))?;
        Ok(rx)
    }

    pub(crate) fn start_job(&self, key: String, request: Request, out: String, temp: String) -> Result<(u64, Receiver<JobNews>), Fault> {
        let (tx, rx) = channel();
        let message = |id| ToProgram::Start { id, key, request, out, temp };
        let id = self.ask(message, |live, id| drop(live.jobs.insert(id, tx)))?;
        Ok((id, rx))
    }

    pub(crate) fn cancel_job(&self, id: u64) {
        if let Some(out) = &lock(&self.shared.live).out {
            let _ = out.send((ToProgram::Cancel { id }, Vec::new()));
        }
    }

    pub(crate) fn wake(&self) {
        wake(&self.shared);
    }

    /// Renders a node's frame and waits for it: for a render thread. `fill` writes an input's
    /// pixels, `read` takes the output's. Returns the seconds the program says it took.
    pub fn render(&self, r: &Render, mut fill: impl FnMut(usize, &mut [f32]), read: impl FnOnce(&[f32])) -> Result<f64, String> {
        let n = floats(r.width, r.height);
        let total = n * (r.inputs.len() + 1);
        if n == 0 {
            return Err("an empty frame".into());
        }
        if let Phase::Failed(why) = self.phase() {
            return Err(why);
        }
        let reused = {
            let mut free = lock(&self.shared.free);
            let at = free.iter().position(|(_, len, _)| *len == total);
            at.map(|i| free.swap_remove(i))
        };
        let id = self.shared.next.fetch_add(1, Ordering::Relaxed);
        let (name, _, mut file) = match reused {
            Some(f) => f,
            None => {
                std::fs::create_dir_all(&self.shared.folder).map_err(|e| format!("{}: {e}", self.shared.folder.display()))?;
                let name = format!("f{id}");
                let file = FrameFile::create(&self.shared.folder.join(&name), r.inputs.len() + 1, n)?;
                (name, total, file)
            }
        };
        for (i, connected) in r.inputs.iter().enumerate() {
            let px = &mut file.floats_mut()[i * n..(i + 1) * n];
            if *connected {
                fill(i, px);
            } else {
                px.fill(0.0);
            }
        }
        let frame = FrameJob {
            file: name.clone(),
            width: r.width,
            height: r.height,
            inputs: r.inputs.clone(),
            full: r.full,
            scale: r.scale,
            time: r.time,
            instance: r.instance,
            values: r.values.clone(),
        };
        self.start();
        let (end, ended) = channel();
        {
            let mut live = lock(&self.shared.live);
            match (&live.phase, &live.out) {
                (Phase::Failed(why), _) => return Err(why.clone()),
                (_, Some(out)) => {
                    let _ = out.send((
                        ToProgram::Render {
                            id,
                            node: r.node.clone(),
                            frame,
                        },
                        Vec::new(),
                    ));
                }
                _ => return Err("the add-on is not running".into()),
            }
            live.renders.insert(id, end);
        }
        let seconds = match ended.recv_timeout(RENDER_LIMIT) {
            Ok(result) => result?,
            Err(RecvTimeoutError::Timeout) => {
                let why = format!("the add-on gave no frame in {} seconds and was stopped", RENDER_LIMIT.as_secs());
                stop(&mut lock(&self.shared.live), Phase::Failed(why.clone()), "");
                return Err(why);
            }
            Err(RecvTimeoutError::Disconnected) => return Err("the add-on ended".into()),
        };
        read(&file.floats_mut()[r.inputs.len() * n..]);
        let mut free = lock(&self.shared.free);
        // a few sizes are in use at once (the viewer's, a thumbnail's): past four, the oldest goes
        free.push((name, total, file));
        if free.len() > 4 {
            let (name, _, file) = free.remove(0);
            drop(file);
            let _ = std::fs::remove_file(self.shared.folder.join(name));
        }
        Ok(seconds)
    }
}

/// Removes, a day later, the folders left by applications that were stopped short.
fn forget_old(root: &Path) {
    for e in std::fs::read_dir(root).into_iter().flatten().flatten() {
        let age = e.metadata().and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok());
        if age.is_some_and(|d| d > Duration::from_secs(86_400)) {
            let _ = std::fs::remove_dir_all(e.path());
        }
    }
}

/// Starts the program and the threads that read and write its messages.
fn launch(shared: &Arc<Shared>, live: &mut Live) -> Result<(), String> {
    std::fs::create_dir_all(&shared.folder).map_err(|e| format!("{}: {e}", shared.folder.display()))?;
    let mut c = Command::new(&shared.program);
    c.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    if let Some(dir) = shared.program.parent() {
        c.current_dir(dir);
    }
    // no console window
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut c, 0x0800_0000);
    // Ctrl-C in the application's terminal is the application's: the program ends when its input
    // does, once its jobs have stopped
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut c, 0);
    let mut child = c.spawn().map_err(|e| format!("{} could not be started: {e}", shared.program.display()))?;
    let (Some(mut stdin), Some(stdout), Some(mut stderr)) = (child.stdin.take(), child.stdout.take(), child.stderr.take()) else {
        return Err("the program has no pipes".into());
    };
    live.run += 1;
    live.starts += 1;
    let run = live.run;
    live.stderr.clear();
    live.phase = Phase::Starting;
    live.child = Some(child);

    let (out, messages) = channel::<(ToProgram, Vec<u8>)>();
    let hello = ToProgram::Hello {
        protocol: wire::PROTOCOL,
        app: shared.app.id.clone(),
        app_version: shared.app.version.clone(),
        language: shared.app.language.clone(),
        frames: shared.folder.display().to_string(),
    };
    let _ = out.send((hello, Vec::new()));
    if !live.state.is_null() {
        let _ = out.send((ToProgram::State { state: live.state.clone() }, Vec::new()));
    }
    live.out = Some(out);
    std::thread::spawn(move || {
        for (m, blob) in messages {
            if wire::write(&mut stdin, &m, &blob).is_err() || matches!(m, ToProgram::Quit) {
                break;
            }
        }
    });

    let s = shared.clone();
    let errors = std::thread::spawn(move || {
        let mut part = [0u8; 1024];
        while let Ok(n @ 1..) = stderr.read(&mut part) {
            let mut live = lock(&s.live);
            if live.run != run {
                break;
            }
            live.stderr.extend_from_slice(&part[..n]);
            let extra = live.stderr.len().saturating_sub(STDERR_KEPT);
            live.stderr.drain(..extra);
        }
    });

    let s = shared.clone();
    std::thread::spawn(move || {
        let mut r = BufReader::with_capacity(1 << 20, stdout);
        let why = loop {
            match wire::read::<ToApp>(&mut r) {
                Ok(Some((m, blob))) => {
                    if let Err(why) = take(&s, run, m, blob) {
                        break why;
                    }
                }
                Ok(None) => break "the add-on's program ended".to_string(),
                Err(e) => break format!("the add-on wrote something that is not a message: {e}"),
            }
            wake(&s);
        };
        // what it said last goes with the reason
        let t0 = Instant::now();
        while !errors.is_finished() && t0.elapsed() < Duration::from_millis(300) {
            std::thread::sleep(Duration::from_millis(5));
        }
        {
            let mut live = lock(&s.live);
            if live.run != run {
                return;
            }
            let last = String::from_utf8_lossy(&live.stderr).trim().to_string();
            let why = if last.is_empty() { why } else { format!("{why}: {last}") };
            stop(&mut live, Phase::Failed(why), "");
        }
        wake(&s);
    });

    let s = shared.clone();
    std::thread::spawn(move || {
        std::thread::sleep(START_LIMIT);
        let late = {
            let mut live = lock(&s.live);
            let late = live.run == run && live.phase == Phase::Starting;
            if late {
                stop(
                    &mut live,
                    Phase::Failed(format!("the add-on did not answer in {} seconds", START_LIMIT.as_secs())),
                    "",
                );
            }
            late
        };
        if late {
            wake(&s);
        }
    });
    Ok(())
}

fn wake(s: &Shared) {
    let w = lock(&s.wake).clone();
    if let Some(w) = w {
        w();
    }
}

/// Takes one message of the program. An error ends it.
fn take(s: &Shared, run: u64, m: ToApp, blob: Vec<u8>) -> Result<(), String> {
    if let ToApp::Paint { paint } = &m {
        // checked before the lock: the window may be waiting for it
        paint.check(&blob).map_err(|e| format!("a panel could not be painted: {e}"))?;
    }
    let mut live = lock(&s.live);
    if live.run != run {
        return Err("stopped".into());
    }
    match m {
        ToApp::Ready { protocol, name, version } => {
            if protocol != wire::PROTOCOL {
                return Err(format!(
                    "{name} {version} speaks version {protocol} of the messages; this application speaks {}",
                    wire::PROTOCOL
                ));
            }
            live.phase = Phase::Running;
        }
        ToApp::Paint { paint } => {
            // a panel closed meanwhile has no state here
            if let Some(v) = live.views.get_mut(&paint.view) {
                if v.waiting.is_some_and(|(seq, _)| paint.input >= seq) {
                    v.waiting = None;
                }
                v.paints.push_back((paint, blob));
            }
        }
        ToApp::Rendered { id, error, seconds } => {
            if let Some(end) = live.renders.remove(&id) {
                let _ = end.send(error.map_or(Ok(seconds), Err));
            }
        }
        ToApp::CommandAnswer { id, result, error } => {
            if let Some(end) = live.commands.remove(&id) {
                let _ = end.send(error.map_or_else(|| wire::object(result), Err));
            }
        }
        ToApp::Call { id, .. } if live.standalone => {
            let error = CommandError::new("no_application", "gear-addon command run has no application to answer this call");
            if let Some(out) = &live.out {
                let _ = out.send((
                    ToProgram::Answer {
                        id,
                        result: Value::Null,
                        error: Some(error),
                    },
                    Vec::new(),
                ));
            }
        }
        ToApp::Call { id, method, params } => live.calls.push_back(Call { id, method, params }),
        ToApp::Tasks { listing } => live.tasks = Some(Arc::new(listing.settled())),
        ToApp::Imported { id, tasks, fault } => {
            if let Some(end) = live.imports.remove(&id) {
                let _ = end.send(fault.map_or(Ok(tasks), |f| Err(without_addresses_in(&f))));
            }
        }
        ToApp::Progress { id, progress } => {
            if let Some(news) = live.jobs.get(&id) {
                let _ = news.send(JobNews::Progress(without_addresses_in(&progress)));
            }
        }
        ToApp::Ended { id, end } => {
            let end = match end {
                End::Failed { fault } => End::Failed {
                    fault: without_addresses_in(&fault),
                },
                end => end,
            };
            if let Some(news) = live.jobs.remove(&id) {
                let _ = news.send(JobNews::Ended(end));
            }
        }
    }
    Ok(())
}
