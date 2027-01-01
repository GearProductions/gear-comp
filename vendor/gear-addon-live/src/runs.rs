//! Jobs, on the application's side: [`Jobs`] lists the tasks of an add-on and runs them.
//!
//! The result of a job is a folder. The program never writes in it: it works in a folder beside
//! it, and only when it has said that it is done, and every output it names has been found
//! there, does that folder get its record and then its name. A program that crashes, an
//! application that is closed, a disk that is full leave no result, or the one before.
//!
//! ```no_run
//! # use gear_addon_live::{host::{AppInfo, Session}, job::{Fault, Request}, runs::{Jobs, Options, State}};
//! # fn example(program: &std::path::Path, app: AppInfo, request: Request, folder: &std::path::Path) -> Result<(), Fault> {
//! let session = Session::new(program, app);
//! let jobs = Jobs::new(&session, "example.frame-average", "0.1.0");
//! let run = jobs.start(request, folder, Options::default());
//! match run.wait(|status| println!("{}", status.progress.message)) {
//!     State::Done(record) => println!("{:?}", record.file(folder, "result", 1001)),
//!     State::Failed(fault) => return Err(fault),
//!     _ => println!("cancelled"),
//! }
//! # Ok(())
//! # }
//! ```
//!
//! What is beside a result `shots/relit` while it is made is in `shots/.gear-jobs`:
//!
//! - `relit.lock`: held by the one that makes this result, on this machine or on another that
//!   shares the folder. The others wait, then find the result made. The system lets it go when
//!   its holder ends, however it does.
//! - `relit.part-...`: what is being made. Found by the next holder of the lock, it is a leftover,
//!   and removed. Its name is new each time: a program that is still ending writes in its own.
//! - `relit.cancel`: made by anyone, it cancels the job ([`cancel`]).
//! - `relit.made`: a result that was made while the one before was being read, and could not
//!   take its place. The next holder of the lock puts it there, and so does [`sweep`].
//!
//! While a result replaces another, there is a moment with neither: one that reads a result
//! while it may be replaced looks again when it finds none.

use crate::host::{JobNews, Phase, Session};
use crate::job::Listing;
use crate::job::{self, check_outcome, Code, End, Fault, Media, Message, Progress, Record, Request, Stage, Task, RECORD, RECORD_FILE};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs::TryLockError;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::RecvTimeoutError;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime};

/// How long a program has to list its tasks: it may have a server to ask.
const LIST_LIMIT: Duration = Duration::from_secs(60);
/// How often a job looks whether it is asked to stop.
const LOOK_EVERY: Duration = Duration::from_millis(50);
/// How often it looks for a `.cancel` file, or for the lock to be free.
const LOOK_AT_FILES_EVERY: Duration = Duration::from_millis(250);
/// The folder of what is being made, beside the results.
const SIDE: &str = ".gear-jobs";
/// How long a finished result waits, unless [`Options::publish_limit`] says otherwise, for the
/// one before to be let go by what reads it: on Windows a folder cannot move while one of its
/// files is open.
pub const PUBLISH_LIMIT: Duration = Duration::from_secs(300);

/// How long a job that is asked to stop has to do so, unless [`Options::stop_limit`] says
/// otherwise. Long on purpose: work on a graphics card stops between two steps, and a step may
/// take many seconds; a model being loaded stops between two files.
pub const STOP_LIMIT: Duration = Duration::from_secs(60);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// The jobs of one add-on.
#[derive(Clone)]
pub struct Jobs {
    session: Session,
    addon: String,
    version: String,
}

/// How a job is run.
#[derive(Clone)]
pub struct Options {
    /// Makes the result again when the folder already has this one.
    pub again: bool,
    /// Kept in the result's record as it is: what the application wants to find with it (the
    /// camera, the scene). It is not in the key, and the program does not see it.
    pub note: Value,
    /// How long the job has to stop once asked. Then the program itself is stopped, and with it
    /// its other jobs, which fail and say so.
    pub stop_limit: Duration,
    /// How long a finished result waits for the one it replaces to be let go ([`PUBLISH_LIMIT`]).
    /// Then it is kept beside it, and the job fails and says so.
    pub publish_limit: Duration,
    /// Writes the inputs, once it is known that they are needed: the lock is held and the result
    /// is not there. Of an input it writes, the request gives the fingerprint, and may give no
    /// path: the key is known before. It may set the paths, and change nothing else.
    pub prepare: Option<Prepare>,
    /// A folder on a disk of this machine for the program's `temp`, which is otherwise beside the
    /// result: only `out` needs to be on the result's disk, for the result to take its name
    /// there. The job's own folder in it is removed when the job ends.
    pub temp: Option<PathBuf>,
}

/// An application's step that writes a job's inputs ([`Options::prepare`]). Its error ends the
/// job as failed, with its words, before the program is told anything.
pub type Prepare = Arc<dyn Fn(&mut BTreeMap<String, Media>, &Preparing) -> Result<(), Fault> + Send + Sync>;

impl Default for Options {
    fn default() -> Options {
        Options {
            again: false,
            note: Value::Null,
            stop_limit: STOP_LIMIT,
            publish_limit: PUBLISH_LIMIT,
            prepare: None,
            temp: None,
        }
    }
}

impl std::fmt::Debug for Options {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Options")
            .field("again", &self.again)
            .field("note", &self.note)
            .field("stop_limit", &self.stop_limit)
            .field("publish_limit", &self.publish_limit)
            .field("prepare", &self.prepare.is_some())
            .field("temp", &self.temp)
            .finish()
    }
}

/// What a [`Prepare`] step is given beside the inputs: a way to show how far it is, and to know
/// that it is asked to stop.
pub struct Preparing<'a> {
    run: &'a Inner,
    session: &'a Session,
}

impl Preparing<'_> {
    /// How far it is: `total` 0 when it is not known.
    pub fn progress(&self, done: u64, total: u64, message: impl Into<Message>) {
        let message = message.into();
        self.run.change(self.session, |live| {
            live.heard = Instant::now();
            if live.state == State::Running {
                live.progress = Progress {
                    stage: Stage::Preparing,
                    done,
                    total,
                    message,
                    ..Default::default()
                };
            }
        });
    }

    /// An error when the job is asked to stop: return it.
    pub fn go(&self) -> Result<(), Fault> {
        self.run.go()
    }
}

/// Where a job is.
#[derive(Clone, Debug, PartialEq)]
pub enum State {
    Running,
    /// Asked to stop, and not stopped yet.
    Cancelling,
    Done(Arc<Record>),
    Failed(Fault),
    /// Stopped because it was asked to. Never a failure.
    Cancelled,
}

impl State {
    pub fn ended(&self) -> bool {
        !matches!(self, State::Running | State::Cancelling)
    }
}

/// What an application shows of a job.
#[derive(Clone, Debug)]
pub struct Status {
    pub state: State,
    pub progress: Progress,
    /// The result's key, once known.
    pub key: String,
    /// The result was there already: nothing was computed.
    pub reused: bool,
    /// Since the program last said anything. A long silence is worth showing; it is not an error,
    /// for only the program knows how long its steps are.
    pub silent: Duration,
}

struct Live {
    state: State,
    progress: Progress,
    key: String,
    reused: bool,
    heard: Instant,
    cancel: bool,
    /// Counts the changes, for the one that waits.
    news: u64,
}

struct Inner {
    folder: PathBuf,
    live: Mutex<Live>,
    changed: Condvar,
}

/// A job under way. Dropped before its end, it is cancelled.
pub struct Run(Arc<Inner>);

impl Drop for Run {
    fn drop(&mut self) {
        self.cancel();
    }
}

impl Run {
    /// The folder the result goes to.
    pub fn folder(&self) -> &Path {
        &self.0.folder
    }

    pub fn status(&self) -> Status {
        let live = lock(&self.0.live);
        Status {
            state: live.state.clone(),
            progress: live.progress.clone(),
            key: live.key.clone(),
            reused: live.reused,
            silent: live.heard.elapsed(),
        }
    }

    /// Asks the job to stop. It says [`State::Cancelling`] until it has.
    pub fn cancel(&self) {
        let mut live = lock(&self.0.live);
        if !live.state.ended() {
            live.cancel = true;
        }
    }

    /// Waits for the end, showing the progress as it comes: for a program without a window.
    pub fn wait(&self, mut show: impl FnMut(&Status)) -> State {
        let mut seen = 0;
        loop {
            {
                let live = lock(&self.0.live);
                let live = self.0.changed.wait_while(live, |l| l.news == seen);
                seen = live.unwrap_or_else(|p| p.into_inner()).news;
            }
            let status = self.status();
            if status.state.ended() {
                return status.state;
            }
            show(&status);
        }
    }
}

impl Inner {
    fn change(&self, session: &Session, change: impl FnOnce(&mut Live)) {
        {
            let mut live = lock(&self.live);
            change(&mut live);
            live.news += 1;
        }
        self.changed.notify_all();
        session.wake();
    }

    fn cancelled(&self) -> bool {
        lock(&self.live).cancel
    }

    fn go(&self) -> Result<(), Fault> {
        match self.cancelled() {
            true => Err(Fault::cancelled()),
            false => Ok(()),
        }
    }
}

impl Jobs {
    /// The jobs of an add-on whose program is this session. `addon` is its id: it is in every key.
    pub fn new(session: &Session, addon: &str, version: &str) -> Jobs {
        Jobs {
            session: session.clone(),
            addon: addon.into(),
            version: version.into(),
        }
    }

    /// What the add-on can do now, and where. None until it has said so: the first call starts it
    /// and asks, and [`Session::on_news`] is called when the answer comes, then each time it changes.
    pub fn listing(&self) -> Option<Arc<Listing>> {
        self.session.tasks()
    }

    /// The same, waiting for the answer: never on the interface's thread. A program that had
    /// failed is started again.
    pub fn wait_listing(&self) -> Result<Arc<Listing>, Fault> {
        self.wait_listing_while(&|| Ok(()))
    }

    fn wait_listing_while(&self, go: &dyn Fn() -> Result<(), Fault>) -> Result<Arc<Listing>, Fault> {
        self.session.revive();
        let t0 = Instant::now();
        loop {
            if let Some(tasks) = self.session.tasks() {
                return Ok(tasks);
            }
            if let Phase::Failed(why) = self.session.phase() {
                return Err(Fault::new(Code::Crashed, why, ""));
            }
            if t0.elapsed() > LIST_LIMIT {
                let why = format!("the add-on did not list its tasks in {} seconds", LIST_LIMIT.as_secs());
                return Err(Fault::new(Code::Crashed, why, ""));
            }
            go()?;
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Hands the add-on a file to make tasks of, and gives their ids: they are then in
    /// [`Jobs::listing`]. Waits for the answer.
    pub fn import(&self, file: &Path) -> Result<Vec<String>, Fault> {
        self.wait_listing()?;
        let path = std::path::absolute(file)?;
        if !path.is_file() {
            return Err(Fault::new(Code::BadInput, format!("{} is not a file", path.display()), ""));
        }
        let answer = self.session.import(path.display().to_string())?;
        answer
            .recv_timeout(LIST_LIMIT)
            .unwrap_or_else(|_| Err("the add-on did not say what it made of the file".into()))
    }

    /// The key of a request's result, as [`job::key`] computes it, for the tasks as they are.
    pub fn key(&self, request: &Request) -> Result<String, Fault> {
        let listing = self.wait_listing()?;
        job::key(&self.addon, &listing, request)
    }

    /// Runs a request; its result goes to `folder`, which is not there, empty, or a result. All
    /// of it is done on another thread, the checks included: this returns at once.
    pub fn start(&self, request: Request, folder: &Path, options: Options) -> Run {
        let folder = std::path::absolute(folder).unwrap_or_else(|_| folder.to_path_buf());
        let inner = Arc::new(Inner {
            folder,
            live: Mutex::new(Live {
                state: State::Running,
                progress: Progress::default(),
                key: String::new(),
                reused: false,
                heard: Instant::now(),
                cancel: false,
                news: 0,
            }),
            changed: Condvar::new(),
        });
        let (jobs, run) = (self.clone(), inner.clone());
        std::thread::spawn(move || {
            let done = jobs.make(&run, request, &options);
            run.change(&jobs.session, |live| {
                live.state = match done {
                    // the record is there: the job was done before anyone asked it to stop
                    Ok(record) => State::Done(Arc::new(record)),
                    Err(f) if f.code == Code::Cancelled || live.cancel => State::Cancelled,
                    Err(f) => State::Failed(f),
                };
            });
        });
        Run(inner)
    }

    fn make(&self, run: &Inner, request: Request, options: &Options) -> Result<Record, Fault> {
        let t0 = Instant::now();
        let started = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let say = |stage: Stage, id: &str, text: &str| {
            let message = Message::new(id, text, Value::Null);
            run.change(&self.session, |live| {
                live.progress = Progress {
                    stage,
                    message,
                    ..Default::default()
                }
            });
        };
        say(Stage::Preparing, "asking-the-add-on", "Asking the add-on");
        let listing = self.wait_listing_while(&|| run.go())?;
        let place = Place::of(&run.folder, options.temp.as_deref())?;
        let task = listing.task(&request.task)?;
        // what does not fit the task is refused; a target that is not here may have made the result
        let mut request = match job::check_as_asked(&listing, &request) {
            Ok(settled) => settled,
            Err(fault) if fault.code == Code::UnknownTarget => request,
            Err(fault) => return Err(fault),
        };
        absolute(task, &mut request)?;
        say(Stage::Preparing, "reading-the-inputs", "Reading the inputs");
        job::fingerprint(task, &mut request, &|| !run.cancelled())?;
        let reuse = |record| {
            run.change(&self.session, |live| live.reused = true);
            Ok(record)
        };
        // a result that is there is used, whatever this machine can run now
        if !options.again {
            let made = job::key_as_asked(&self.addon, &listing, &request);
            if let Some(record) = Record::open(&place.folder).ok().filter(|r| made.as_ref().is_ok_and(|k| *k == r.key)) {
                run.change(&self.session, |live| live.key = record.key.clone());
                return reuse(record);
            }
        }
        let mut request = job::check(&listing, &request)?;
        if let Some(fault) = listing.refusal(&request) {
            return Err(fault);
        }
        let key = job::key(&self.addon, &listing, &request)?;
        run.change(&self.session, |live| live.key = key.clone());

        let found = || Record::open(&place.folder).ok().filter(|r| r.key == key);
        let before = found();
        let mut told = false;
        let _held = loop {
            if let Some(held) = place.hold()? {
                break held;
            }
            if !told {
                say(Stage::Waiting, "waiting-for-the-same", "Waiting: this result is being made elsewhere");
                told = true;
            }
            run.go()?;
            std::thread::sleep(LOOK_AT_FILES_EVERY);
        };
        // made by the one this waited for, or kept by one that could not put it in place
        if let Some(record) = found().filter(|r| !options.again || Some(r) != before.as_ref()) {
            return reuse(record);
        }
        let done = self
            .prepare(run, &mut request, options)
            .and_then(|()| self.compute(run, &place, task, &key, request, options));
        let record = done.and_then(|(request, outcome)| {
            let record = Record {
                record: RECORD,
                key,
                run: place.run.clone(),
                addon: self.addon.clone(),
                addon_version: self.version.clone(),
                task: task.id.clone(),
                hash: task.hash.clone(),
                backend: request.backend,
                target: request.target,
                inputs: request.inputs,
                settings: request.settings,
                formats: request.formats,
                fingerprints: request.fingerprints,
                outcome,
                started,
                seconds: (t0.elapsed().as_secs_f64() * 1000.0).round() / 1000.0,
                app: self.session.app().id.clone(),
                note: options.note.clone(),
            };
            let record = without_paths(task, record);
            let text = serde_json::to_vec_pretty(&record).map_err(|e| e.to_string())?;
            std::fs::write(place.out().join(RECORD_FILE), text).map_err(|e| place.refused(e))?;
            self.publish(run, &place, options.publish_limit)?;
            Ok(record)
        });
        place.clear();
        record
    }

    /// Has the application write the inputs, then checks that they are all there.
    fn prepare(&self, run: &Inner, request: &mut Request, options: &Options) -> Result<(), Fault> {
        if let Some(prepare) = &options.prepare {
            run.change(&self.session, |live| {
                live.progress = Progress {
                    stage: Stage::Preparing,
                    message: Message::new("preparing-the-inputs", "Preparing the inputs", Value::Null),
                    ..Default::default()
                }
            });
            let asked = request.inputs.clone();
            prepare(&mut request.inputs, &Preparing { run, session: &self.session })?;
            run.go()?;
            let pathless = |inputs: &BTreeMap<String, Media>| {
                let mut inputs = inputs.clone();
                inputs.values_mut().for_each(|m| m.path.clear());
                inputs
            };
            if pathless(&asked) != pathless(&request.inputs) {
                let why = "the application's prepare step changed the inputs, not only their paths";
                return Err(Fault::new(Code::BadInput, why, "this is a mistake of the application"));
            }
        }
        for m in request.inputs.values_mut().filter(|m| !m.path.is_empty()) {
            m.path = std::path::absolute(&m.path)?.display().to_string();
        }
        present(request, true)
    }

    /// Puts the result in its folder, waiting for what reads the one before to let it go. If it
    /// does not, the result is kept beside the folder, for the next job there to put in place.
    fn publish(&self, run: &Inner, place: &Place, limit: Duration) -> Result<(), Fault> {
        let t0 = Instant::now();
        let mut told = false;
        loop {
            let e = match place.publish(&place.out()) {
                Ok(()) => return Ok(()),
                Err(e) => e,
            };
            if t0.elapsed() > limit || run.cancelled() {
                let kept = place.keep();
                let why = format!(
                    "the result is made, but the one in {} is being read and could not be replaced: {e}",
                    place.folder.display()
                );
                let fix = match kept {
                    true => {
                        "close what reads it: the new result is kept beside it, and goes in its place at the next run there, without being made again"
                    }
                    false => "close what reads it, then run the job again",
                };
                return Err(Fault::new(Code::BadFolder, why, fix));
            }
            if !told {
                run.change(&self.session, |live| {
                    live.progress.stage = Stage::Writing;
                    live.progress.message = Message::new("waiting-for-readers", "Waiting: the result before is being read", Value::Null);
                });
                told = true;
            }
            std::thread::sleep(LOOK_AT_FILES_EVERY);
        }
    }

    /// Has the program do the work in the folder beside the result.
    fn compute(
        &self,
        run: &Inner,
        place: &Place,
        task: &Task,
        key: &str,
        request: Request,
        options: &Options,
    ) -> Result<(Request, job::Outcome), Fault> {
        for folder in [place.out(), place.temp()] {
            std::fs::create_dir_all(folder).map_err(|e| place.refused(e))?;
        }
        run.go()?;
        let text = |p: PathBuf| p.display().to_string();
        let (id, news) = self
            .session
            .start_job(key.into(), request.clone(), text(place.out()), text(place.temp()))?;
        let mut asked: Option<Instant> = None;
        let mut looked = Instant::now();
        let end = loop {
            match news.recv_timeout(LOOK_EVERY) {
                Ok(JobNews::Ended(end)) => break end,
                Ok(JobNews::Progress(mut p)) => {
                    p.preview = p.preview.filter(|name| gear_addon::paths::check_relative(name).is_ok());
                    p.preview = p.preview.map(|name| text(place.temp().join(name)));
                    run.change(&self.session, |live| {
                        live.heard = Instant::now();
                        if live.state == State::Running {
                            live.progress = p;
                        }
                    });
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    break End::Failed {
                        fault: "the add-on ended".into(),
                    }
                }
            }
            if asked.is_none() && looked.elapsed() > LOOK_AT_FILES_EVERY {
                looked = Instant::now();
                if place.side("cancel").exists() {
                    lock(&run.live).cancel = true;
                }
            }
            if asked.is_none() && run.cancelled() {
                asked = Some(Instant::now());
                self.session.cancel_job(id);
                run.change(&self.session, |live| {
                    live.state = State::Cancelling;
                    live.progress.stage = Stage::Cancelling;
                    live.progress.message = Message::new("cancelling", "Stopping at the end of the current step", Value::Null);
                });
            }
            if asked.is_some_and(|t| t.elapsed() > options.stop_limit) {
                self.session
                    .end("the add-on was stopped because another of its jobs did not stop when asked");
                break End::Cancelled;
            }
        };
        // asked to stop, it gives no result, whatever it answered
        run.go()?;
        match end {
            End::Done { mut outcome } => {
                check_outcome(task, &request, &place.out(), &mut outcome)
                    .map_err(|e| Fault::new(Code::BadOutput, e, "this is a mistake of the add-on"))?;
                Ok((request, outcome))
            }
            End::Failed { fault } => Err(fault),
            End::Cancelled => Err(Fault::cancelled()),
        }
    }
}

/// Makes the paths absolute, the program being elsewhere, and checks that the files are there,
/// but those of an input whose fingerprint is given: the application may write them later.
fn absolute(task: &Task, request: &mut Request) -> Result<(), Fault> {
    let whole = |path: &str| std::path::absolute(path).map(|p| p.display().to_string());
    for m in request.inputs.values_mut().filter(|m| !m.path.is_empty()) {
        m.path = whole(&m.path)?;
    }
    present(request, false)?;
    for s in task.settings.iter().filter(|s| s.kind == "file") {
        if let Some(v) = request.settings.get_mut(&s.id) {
            if let Some(path) = v.as_str().filter(|p| !p.is_empty()) {
                *v = json!(whole(path)?);
            }
        }
    }
    if !request.ocio.is_empty() {
        request.ocio = whole(&request.ocio)?;
    }
    Ok(())
}

/// Whether the files of the inputs are there: all of them, or those that have no fingerprint.
fn present(request: &Request, all: bool) -> Result<(), Fault> {
    for (id, m) in &request.inputs {
        if m.text.is_some() || (!all && request.fingerprints.contains_key(id)) {
            continue;
        }
        if m.path.is_empty() {
            let why = format!("the input \"{id}\" names no file");
            return Err(Fault::new(Code::BadInput, why, "give its path, or have Options::prepare write it"));
        }
        let missing: Vec<String> = m.paths().map(|p| p.1).filter(|p| !Path::new(p).is_file()).collect();
        if let Some(first) = missing.first() {
            let why = match (missing.len(), m.count()) {
                (_, 1) => format!("the input \"{id}\" is not there: {first}"),
                (n, of) => format!("{n} of the {of} files of the input \"{id}\" are not there, the first being {first}"),
            };
            return Err(Fault::new(Code::BadInput, why, ""));
        }
    }
    Ok(())
}

/// The record as it is written: no path of this machine.
fn without_paths(task: &Task, mut r: Record) -> Record {
    for m in r.inputs.values_mut() {
        m.path.clear();
    }
    for s in task.settings.iter().filter(|s| s.kind == "file") {
        if let Some(v) = r.settings.get_mut(&s.id) {
            let name = v
                .as_str()
                .and_then(|p| Path::new(p).file_name())
                .map(|n| n.to_string_lossy().into_owned());
            *v = json!(name.unwrap_or_default());
        }
    }
    r
}

/// A result's folder and what is beside it.
struct Place {
    folder: PathBuf,
    beside: PathBuf,
    name: String,
    part: PathBuf,
    /// This job's own, in [`Options::temp`].
    temp: Option<PathBuf>,
    /// Tells this making from any other of the same result.
    run: String,
}

impl Place {
    fn of(folder: &Path, temp: Option<&Path>) -> Result<Place, Fault> {
        let bad = |why: String, fix: &str| Err(Fault::new(Code::BadFolder, why, fix));
        let (Some(parent), Some(name)) = (folder.parent(), folder.file_name().and_then(|n| n.to_str())) else {
            return bad(format!("{} cannot be the folder of a result", folder.display()), "");
        };
        // what is not a result is not this crate's to replace
        let used = std::fs::read_dir(folder).is_ok_and(|mut d| d.next().is_some());
        if folder.is_file() || (used && !folder.join(RECORD_FILE).is_file()) {
            return bad(
                format!("{} holds something that is not a job's result", folder.display()),
                "name a new folder",
            );
        }
        static SERIAL: AtomicU64 = AtomicU64::new(0);
        let now = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_millis());
        let run = format!("{now:x}-{:x}-{}", std::process::id(), SERIAL.fetch_add(1, Ordering::Relaxed));
        let own = format!("{name}.part-{run}");
        let beside = parent.join(SIDE);
        Ok(Place {
            folder: folder.to_path_buf(),
            part: beside.join(&own),
            temp: temp.map(|t| t.join(&own)),
            beside,
            name: name.to_string(),
            run,
        })
    }

    fn side(&self, what: &str) -> PathBuf {
        self.beside.join(format!("{}.{what}", self.name))
    }

    /// Where the program writes the outputs.
    fn out(&self) -> PathBuf {
        self.part.join("out")
    }

    fn temp(&self) -> PathBuf {
        self.temp.clone().unwrap_or_else(|| self.part.join("temp"))
    }

    fn refused(&self, e: std::io::Error) -> Fault {
        Fault::new(Code::BadFolder, format!("{} could not be written: {e}", self.folder.display()), "")
    }

    fn try_lock(&self) -> Result<Option<std::fs::File>, Fault> {
        let mut o = std::fs::File::options();
        let file = o.read(true).write(true).create(true).truncate(false).open(self.side("lock"));
        let file = file.map_err(|e| self.refused(e))?;
        match file.try_lock() {
            Ok(()) => Ok(Some(file)),
            Err(TryLockError::WouldBlock) => Ok(None),
            Err(TryLockError::Error(e)) => Err(self.refused(e)),
        }
    }

    /// Takes the lock, unless another holds it, and puts in order what a stopped one left.
    fn hold(&self) -> Result<Option<std::fs::File>, Fault> {
        std::fs::create_dir_all(&self.beside).map_err(|e| self.refused(e))?;
        let Some(file) = self.try_lock()? else { return Ok(None) };
        self.tidy();
        Ok(Some(file))
    }

    /// With the lock held: the result before is put back if a job stopped between the two moves
    /// of `publish`, a result kept by `keep` takes its place, and the rest goes.
    fn tidy(&self) {
        let old = self.side("old");
        if old.is_dir() && !self.folder.exists() {
            let _ = std::fs::rename(&old, &self.folder);
        }
        let made = self.side("made");
        if Record::open(&made).is_ok() {
            let _ = self.publish(&made);
        }
        self.clear();
    }

    /// Removes what is beside the result but the lock and a result that is kept.
    fn clear(&self) {
        let _ = std::fs::remove_file(self.side("cancel"));
        let parts = format!("{}.part-", self.name);
        let found = std::fs::read_dir(&self.beside).into_iter().flatten().flatten();
        let found = found.filter(|e| e.file_name().to_string_lossy().starts_with(&parts)).map(|e| e.path());
        let made = Some(self.side("made")).filter(|m| Record::open(m).is_err());
        for folder in found.chain([self.side("old")]).chain(made).chain(self.temp.clone()) {
            // a program that is ending may still hold a file; what stays goes the next time
            let _ = patiently(|| match std::fs::remove_dir_all(&folder) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
                _ => Ok(()),
            });
        }
    }

    /// Gives a finished folder the result's name, in place of the result before.
    fn publish(&self, from: &Path) -> std::io::Result<()> {
        if !self.folder.exists() {
            return patiently(|| std::fs::rename(from, &self.folder));
        }
        let old = self.side("old");
        patiently(|| std::fs::rename(&self.folder, &old))?;
        patiently(|| std::fs::rename(from, &self.folder)).inspect_err(|_| {
            let _ = std::fs::rename(&old, &self.folder);
        })
    }

    /// Keeps the finished folder beside the result, in place of one kept before. False when it
    /// could not be.
    fn keep(&self) -> bool {
        let made = self.side("made");
        let _ = std::fs::remove_dir_all(&made);
        std::fs::rename(self.out(), &made).is_ok()
    }
}

/// Puts in order the results of a folder that no job is making now: a result kept beside one
/// goes in its place, and what stopped jobs left is removed. Gives how many results it looked at.
pub fn sweep(parent: &Path) -> Result<usize, Fault> {
    let beside = std::path::absolute(parent)?.join(SIDE);
    let mut names = std::collections::BTreeSet::new();
    for entry in std::fs::read_dir(&beside).into_iter().flatten().flatten() {
        let file = entry.file_name().to_string_lossy().into_owned();
        let ends = [".lock", ".old", ".made", ".cancel"];
        let name = ends
            .iter()
            .find_map(|end| file.strip_suffix(end))
            .or_else(|| file.rsplit_once(".part-").map(|p| p.0));
        names.extend(name.map(str::to_string));
    }
    let mut looked = 0;
    for name in names {
        let Ok(place) = Place::of(&beside.with_file_name(&name), None) else {
            continue;
        };
        if let Some(_held) = place.try_lock()? {
            place.tidy();
            looked += 1;
        }
    }
    Ok(looked)
}

/// Tries again for a second: on Windows a folder cannot move while something reads a file of it.
fn patiently(mut act: impl FnMut() -> std::io::Result<()>) -> std::io::Result<()> {
    for _ in 0..20 {
        if act().is_ok() {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    act()
}

/// Cancels the job that makes the result of a folder, whichever program runs it, and waits until
/// it has stopped. False when none is made there. An error when it has not stopped in time.
pub fn cancel(folder: &Path, limit: Duration) -> Result<bool, Fault> {
    let place = Place::of(&std::path::absolute(folder)?, None)?;
    if !place.side("lock").is_file() || place.try_lock()?.is_some() {
        return Ok(false);
    }
    let file = place.side("cancel");
    std::fs::write(&file, b"").map_err(|e| place.refused(e))?;
    let t0 = Instant::now();
    // the job removes the file as it leaves; one that was already leaving does not see it
    while file.exists() {
        if place.try_lock()?.is_some() {
            let _ = std::fs::remove_file(&file);
            break;
        }
        if t0.elapsed() > limit {
            let why = format!("the job was asked to stop and has not after {} seconds", limit.as_secs());
            return Err(Fault::from(why).fix("it stops at the end of its step"));
        }
        std::thread::sleep(LOOK_EVERY);
    }
    Ok(true)
}
