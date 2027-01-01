//! The add-on's side, for a program in Rust.
//!
//! ```no_run
//! use gear_addon_live::program::{Fault, Frame, Job, Kind, Media, Port, Program, Stage, Task};
//! use gear_addon_live::SettingSpec;
//!
//! fn main() {
//!     let copy = Task::new("copy", "Copy", "1")
//!         .input(Port::new(Kind::Clip, "clip", "Clip", &["npy"]))
//!         .setting(SettingSpec::toggle("fast", "Fast", true))
//!         .output(Port::new(Kind::Clip, "result", "Result", &["npy"]));
//!     Program::new("Example", env!("CARGO_PKG_VERSION"))
//!         .node("invert", |frame: &mut Frame| {
//!             for (o, i) in frame.output.iter_mut().zip(frame.inputs[0]) {
//!                 *o = 1.0 - i;
//!             }
//!             Ok(())
//!         })
//!         .task(copy, |job: &Job| -> Result<(), Fault> {
//!             let clip = job.input("clip")?;
//!             for (i, (frame, path)) in clip.paths().enumerate() {
//!                 job.progress(Stage::Running, i, clip.count(), format!("Frame {frame}"))?;
//!                 std::fs::copy(path, job.out(&format!("{frame}.npy")))?;
//!             }
//!             job.give("result", Media { path: "#.npy".into(), ..clip.clone() });
//!             Ok(())
//!         })
//!         .run();
//! }
//! ```
//!
//! Panels are drawn on the main thread, each node's frame is computed on a thread of its own,
//! and so is each command and job ([`Job`]). They can share an `Arc<Mutex<_>>`.
//! The standard output belongs to the messages: write logs with `eprintln!`.
//!
//! Panels (`Program::panel`) are in the feature `panels`: a program with none does without egui.

mod jobs;
#[cfg(feature = "panels")]
mod panels;

pub use crate::job::{Code, Fault, Kind, Media, Message, Port, Stage, Target, Task};
pub use crate::wire::{CommandError, CommandResult};
pub use jobs::{Job, Tasks};

use crate::frame::{floats, FrameFile};
use crate::wire::{self, FrameJob, ToApp, ToProgram};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::io::{BufReader, BufWriter, Stdout};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

#[cfg(feature = "panels")]
type PanelFn = Box<dyn FnMut(&mut egui_037::Ui, &App)>;
type NodeFn = Arc<dyn Fn(&mut Frame) -> Result<(), String> + Send + Sync>;
type CommandFn = Arc<dyn Fn(&Value, &App) -> CommandResult + Send + Sync>;
/// The application's answer to a call: a value, and bytes when it is a picture.
pub type Answer = Result<(Value, Vec<u8>), CommandError>;

/// How long the jobs have to stop, on a remote machine as well, once the application is gone.
const LEAVING: Duration = Duration::from_secs(4);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// A frame to compute. Pixels are four f32 each, scene-linear, premultiplied, the bottom row
/// first.
pub struct Frame<'a> {
    pub width: usize,
    pub height: usize,
    /// How much smaller than the full size this frame is (1, 0.5, 0.25...).
    pub scale: f64,
    pub time: f64,
    /// The node in the scene.
    pub instance: u64,
    pub inputs: Vec<&'a [f32]>,
    pub connected: Vec<bool>,
    pub output: &'a mut [f32],
    /// The settings at this time.
    pub values: Map<String, Value>,
}

impl Frame<'_> {
    pub fn number(&self, id: &str) -> f64 {
        self.values.get(id).and_then(Value::as_f64).unwrap_or(0.0)
    }

    pub fn text(&self, id: &str) -> &str {
        self.values.get(id).and_then(Value::as_str).unwrap_or("")
    }
}

enum Msg {
    From(Box<ToProgram>, Vec<u8>),
    Repaint,
    /// The tasks have changed.
    Relist,
    End,
}

/// The application the program runs in. Clones are the same.
#[derive(Clone)]
pub struct App {
    inner: Arc<AppInner>,
}

struct AppInner {
    id: String,
    version: String,
    language: String,
    state: Mutex<Arc<Value>>,
    changed: Condvar,
    answers: Mutex<HashMap<u64, Pending>>,
    next: AtomicU64,
    out: Mutex<BufWriter<Stdout>>,
    wake: Sender<Msg>,
}

struct Pending {
    reply: Sender<Answer>,
    command: bool,
}

impl App {
    /// `gear-comp`, `gear-view`...
    pub fn id(&self) -> &str {
        &self.inner.id
    }

    pub fn version(&self) -> &str {
        &self.inner.version
    }

    /// The interface's language (`en`, `fr`...).
    pub fn language(&self) -> &str {
        &self.inner.language
    }

    /// What the application shows now: `frame`, and what else this application says.
    pub fn state(&self) -> Value {
        lock(&self.inner.state).as_ref().clone()
    }

    /// From a worker thread, wait for the current or a later state to match.
    /// The condition runs without the lock, so it can also call `document()`.
    pub fn wait_for(&self, limit: Duration, condition: impl Fn(&Value) -> bool) -> Result<(), CommandError> {
        let start = Instant::now();
        let mut state = lock(&self.inner.state);
        loop {
            let seen = state.clone();
            drop(state);
            if condition(&seen) {
                return Ok(());
            }
            let Some(left) = limit.checked_sub(start.elapsed()) else {
                return Err(CommandError::new("timeout", "timed out waiting for the application state"));
            };
            // A change during the check must not get lost before the wait.
            (state, _) = self
                .inner
                .changed
                .wait_timeout_while(lock(&self.inner.state), left, |s| Arc::ptr_eq(s, &seen))
                .unwrap_or_else(|p| p.into_inner());
        }
    }

    /// The open file, or None when there is none.
    pub fn document(&self) -> Option<String> {
        lock(&self.inner.state)["document"].as_str().map(str::to_owned)
    }

    /// The commands available to a panel, as an array of [`crate::wire::CommandInfo`].
    pub fn commands(&self) -> Receiver<Answer> {
        self.call("commands", serde_json::json!({}))
    }

    /// Runs one application command. Its arguments must be a JSON object.
    pub fn command(&self, name: &str, arguments: Value) -> Receiver<Answer> {
        self.call("command", serde_json::json!({ "name": name, "arguments": arguments }))
    }

    /// Asks the application something. The answer comes later: look with `try_recv` from a
    /// panel, which is drawn again when it has come.
    pub fn call(&self, method: &str, params: Value) -> Receiver<Answer> {
        let (tx, rx) = channel();
        let id = self.inner.next.fetch_add(1, Ordering::Relaxed);
        lock(&self.inner.answers).insert(
            id,
            Pending {
                reply: tx,
                command: method == "command",
            },
        );
        self.send(
            &ToApp::Call {
                id,
                method: method.into(),
                params,
            },
            &[],
        );
        rx
    }

    /// Draws the panels again soon: from another thread, when what they show has changed.
    pub fn repaint(&self) {
        let _ = self.inner.wake.send(Msg::Repaint);
    }

    /// Tells the application that the tasks are not what they were: a folder of theirs changed,
    /// what they need came or went. Their list is made again, and sent.
    pub fn tasks_changed(&self) {
        let _ = self.inner.wake.send(Msg::Relist);
    }

    fn send(&self, m: &ToApp, blob: &[u8]) {
        if wire::write(&mut *lock(&self.inner.out), m, blob).is_err() {
            // the application is gone: the program ends too, once its jobs have stopped
            let _ = self.inner.wake.send(Msg::End);
        }
    }
}

/// The program of an add-on.
pub struct Program {
    name: String,
    version: String,
    #[cfg(feature = "panels")]
    panels: panels::Panels,
    nodes: HashMap<String, NodeFn>,
    commands: HashMap<String, CommandFn>,
    jobs: jobs::Runner,
}

impl Program {
    pub fn new(name: &str, version: &str) -> Program {
        Program {
            name: name.into(),
            version: version.into(),
            #[cfg(feature = "panels")]
            panels: panels::Panels::new(),
            nodes: HashMap::new(),
            commands: HashMap::new(),
            jobs: jobs::Runner::default(),
        }
    }

    /// Draws the panel `id` of the manifest.
    #[cfg(feature = "panels")]
    pub fn panel(mut self, id: &str, draw: impl FnMut(&mut egui_037::Ui, &App) + 'static) -> Program {
        self.panels.add(id, Box::new(draw));
        self
    }

    /// Computes the frames of the node `id` of the manifest. Several may be computed at once.
    pub fn node(mut self, id: &str, render: impl Fn(&mut Frame) -> Result<(), String> + Send + Sync + 'static) -> Program {
        self.nodes.insert(id.into(), Arc::new(render));
        self
    }

    /// Each call gets its own thread. It may wait for the application while panels draw.
    pub fn command(mut self, id: &str, run: impl Fn(&Value, &App) -> CommandResult + Send + Sync + 'static) -> Program {
        self.commands.insert(id.into(), Arc::new(run));
        self
    }

    /// Runs a task. Several jobs may run at once, of this task and of others.
    pub fn task(self, task: Task, run: impl Fn(&Job) -> Result<(), Fault> + Send + Sync + 'static) -> Program {
        self.tasks(jobs::One(task, run))
    }

    /// Runs tasks known only once the program runs.
    pub fn tasks(mut self, tasks: impl Tasks) -> Program {
        self.jobs.add(Arc::new(tasks));
        self
    }

    /// The places its jobs can run in, the default first. Asked for each list and again before
    /// each job; when they change, say so with [`App::tasks_changed`]. A program with one place
    /// need not list it. Where each one is stays with the program, in its own configuration.
    pub fn targets(mut self, targets: impl Fn() -> Vec<Target> + Send + Sync + 'static) -> Program {
        self.jobs.on(Box::new(targets));
        self
    }

    /// Runs at most this many jobs at a time; the others wait for their turn. A program that
    /// computes on this machine's graphics card says 1.
    pub fn jobs_at_once(mut self, count: usize) -> Program {
        self.jobs.at_once(count);
        self
    }

    /// Answers the application until it ends.
    pub fn run(mut self) {
        let mut stdin = BufReader::with_capacity(1 << 16, std::io::stdin());
        let (app, version, language, frames) = match wire::read::<ToProgram>(&mut stdin) {
            Ok(Some((
                ToProgram::Hello {
                    app,
                    app_version,
                    language,
                    frames,
                    ..
                },
                _,
            ))) => (app, app_version, language, frames),
            _ => {
                eprintln!("{} {} is an add-on: a Gear application starts it.", self.name, self.version);
                std::process::exit(2);
            }
        };
        let (tx, rx) = channel();
        let app = App {
            inner: Arc::new(AppInner {
                id: app,
                version,
                language,
                state: Mutex::default(),
                changed: Condvar::new(),
                answers: Mutex::default(),
                next: AtomicU64::new(1),
                out: Mutex::new(BufWriter::with_capacity(1 << 16, std::io::stdout())),
                wake: tx.clone(),
            }),
        };
        // an application that speaks another version says so to the user when it reads this one
        app.send(
            &ToApp::Ready {
                protocol: wire::PROTOCOL,
                name: self.name.clone(),
                version: self.version.clone(),
            },
            &[],
        );
        let jobs = Arc::new(std::mem::take(&mut self.jobs));
        jobs.started(&app);
        let (its_app, its_jobs) = (app.clone(), jobs.clone());
        std::thread::spawn(move || loop {
            match wire::read::<ToProgram>(&mut stdin) {
                Ok(Some((ToProgram::Quit, _))) | Ok(None) => {
                    // at once, whatever the main thread is drawing
                    its_jobs.cancel_all();
                    let _ = tx.send(Msg::End);
                    return;
                }
                Ok(Some((m, blob))) => {
                    if let Some(m) = its_jobs.take(m, &its_app) {
                        let _ = tx.send(Msg::From(Box::new(m), blob));
                    }
                }
                Err(e) => {
                    // a message of a later version is skipped; a broken stream ends
                    eprintln!("{e}");
                    if e.kind() != std::io::ErrorKind::InvalidData {
                        its_jobs.cancel_all();
                        let _ = tx.send(Msg::End);
                        return;
                    }
                }
            }
        });
        self.answer(&app, &jobs, &rx, &PathBuf::from(frames));
        jobs.cancel_all();
        jobs.wait(LEAVING);
    }

    /// The main thread's part: the panels and the nodes, until the application ends.
    fn answer(&mut self, app: &App, jobs: &Arc<jobs::Runner>, rx: &Receiver<Msg>, frames: &std::path::Path) {
        loop {
            #[cfg(feature = "panels")]
            let due = self.panels.due();
            #[cfg(not(feature = "panels"))]
            let due: Option<Instant> = None;
            let got = match due {
                Some(t) => rx.recv_timeout(t.saturating_duration_since(Instant::now())),
                None => rx.recv().map_err(|_| RecvTimeoutError::Disconnected),
            };
            let mut news = false;
            let first = match got {
                Ok(m) => Some(m),
                Err(RecvTimeoutError::Timeout) => None,
                Err(RecvTimeoutError::Disconnected) => return,
            };
            // everything that has come is taken before drawing
            for m in first.into_iter().chain(std::iter::from_fn(|| rx.try_recv().ok())) {
                match m {
                    Msg::End => return,
                    Msg::Repaint => news = true,
                    Msg::Relist => jobs.relist(app),
                    Msg::From(m, blob) => match *m {
                        ToProgram::State { state } => {
                            *lock(&app.inner.state) = Arc::new(state);
                            app.inner.changed.notify_all();
                            news = true;
                        }
                        ToProgram::Command { id, command, arguments } => {
                            let run = self.commands.get(&command).cloned();
                            let app = app.clone();
                            std::thread::spawn(move || {
                                let answer = match run {
                                    Some(run) => caught("the command", || run(&arguments, &app)).and_then(wire::object),
                                    None => Err(CommandError::unknown(&command)),
                                };
                                let (result, error) = match answer {
                                    Ok(value) => (value, None),
                                    Err(e) => (Value::Null, Some(e)),
                                };
                                app.send(&ToApp::CommandAnswer { id, result, error }, &[]);
                                app.repaint();
                            });
                        }
                        ToProgram::Answer { id, result, error } => {
                            if let Some(call) = lock(&app.inner.answers).remove(&id) {
                                let answer = match error {
                                    Some(e) => Err(e),
                                    None if call.command => wire::object(result),
                                    None => Ok(result),
                                };
                                let _ = call.reply.send(answer.map(|v| (v, blob)));
                            }
                            news = true;
                        }
                        ToProgram::Render { id, node, frame } => {
                            let (app, frames, render) = (app.clone(), frames.to_path_buf(), self.nodes.get(&node).cloned());
                            std::thread::spawn(move || {
                                let t0 = Instant::now();
                                let done = match render {
                                    Some(render) => compute(&frames, frame, &*render),
                                    None => Err(format!("this add-on has no node \"{node}\"")),
                                };
                                app.send(
                                    &ToApp::Rendered {
                                        id,
                                        error: done.err(),
                                        seconds: t0.elapsed().as_secs_f64(),
                                    },
                                    &[],
                                );
                            });
                        }
                        #[cfg(feature = "panels")]
                        m => self.panels.take(m),
                        #[cfg(not(feature = "panels"))]
                        _ => {}
                    },
                }
            }
            #[cfg(feature = "panels")]
            {
                if news {
                    self.panels.refresh();
                }
                self.panels.draw(app);
            }
            #[cfg(not(feature = "panels"))]
            let _ = news;
        }
    }
}

/// Computes a frame in its mapped file. A panic in the node is its error, not the program's end.
fn compute(folder: &std::path::Path, job: FrameJob, render: &(dyn Fn(&mut Frame) -> Result<(), String> + Send + Sync)) -> Result<(), String> {
    let mut file = FrameFile::open(folder, &job)?;
    let n = floats(job.width, job.height);
    let (inputs, output) = file.floats_mut().split_at_mut(n * job.inputs.len());
    let mut frame = Frame {
        width: job.width as usize,
        height: job.height as usize,
        scale: job.scale,
        time: job.time,
        instance: job.instance,
        inputs: inputs.chunks_exact(n).collect(),
        connected: job.inputs,
        output: &mut output[..n],
        values: job.values,
    };
    caught("the node", || render(&mut frame))
}

/// What the work gives; a panic in it is its error.
fn caught<T, E: From<String>>(what: &str, work: impl FnOnce() -> Result<T, E>) -> Result<T, E> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_else(|p| {
        let why = p
            .downcast_ref::<String>()
            .map(String::as_str)
            .or(p.downcast_ref::<&str>().copied())
            .unwrap_or("no reason given");
        Err(format!("{what} failed: {why}").into())
    })
}
