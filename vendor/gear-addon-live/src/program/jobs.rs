//! The jobs of a program: each on a thread of its own, followed and stopped through its [`Job`].

use super::{caught, lock, App};
use crate::job::{check, Code, End, Fault, Listing, Media, Message, Outcome, Progress, Request, Stage, Target, Task};
use crate::wire::{ToApp, ToProgram};
use gear_addon::NEW_SEED;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Progress goes to the application at most this often, unless the stage changes.
const NEWS_EVERY: Duration = Duration::from_millis(50);

/// Tasks known once the program runs: read from a folder, asked of a server.
pub trait Tasks: Send + Sync + 'static {
    /// The tasks there are now. May take its time: it is asked on a thread of its own. When the
    /// answer would change, say so with [`App::tasks_changed`].
    fn list(&self) -> Vec<Task>;

    /// Runs one of them. `Ok` when every output is written and given ([`Job::give`]).
    fn run(&self, job: &Job) -> Result<(), Fault>;

    /// Makes tasks of a file the user hands over, and gives their ids. It only takes the
    /// description of tasks in: a file that would have something installed or started is
    /// refused, that being for a person to do in the add-on's panel.
    fn import(&self, file: &Path) -> Result<Vec<String>, Fault> {
        let _ = file;
        Err("this add-on makes no task of a file".into())
    }

    /// Called once, when the program has started.
    fn started(&self, app: &App) {
        let _ = app;
    }
}

/// A task written in the program.
pub(super) struct One<F>(pub Task, pub F);

impl<F: Fn(&Job) -> Result<(), Fault> + Send + Sync + 'static> Tasks for One<F> {
    fn list(&self) -> Vec<Task> {
        vec![self.0.clone()]
    }

    fn run(&self, job: &Job) -> Result<(), Fault> {
        (self.1)(job)
    }
}

type Hook = Box<dyn FnOnce() + Send>;

/// What stops a job.
#[derive(Default)]
struct Stop {
    asked: AtomicBool,
    hooks: Mutex<Vec<Hook>>,
}

/// A job under way: what it was asked, and what it says and gives.
pub struct Job {
    id: u64,
    key: String,
    task: Task,
    target: Option<Target>,
    request: Request,
    out: PathBuf,
    temp: PathBuf,
    app: App,
    stop: Arc<Stop>,
    runner: Arc<Runner>,
    t0: Instant,
    said: Mutex<Said>,
    outcome: Mutex<Outcome>,
}

/// What the application was last told.
struct Said {
    at: Option<Instant>,
    stage: Stage,
    /// The part of the whole job the present steps are.
    span: (f64, f64),
    /// The task says how far it is in all.
    whole: bool,
    preview: Option<String>,
}

impl Job {
    /// The task, as it was listed.
    pub fn task(&self) -> &Task {
        &self.task
    }

    /// Where it runs, when the program lists targets: the one asked, or the default. The program
    /// runs there or fails: another is never taken in its place.
    pub fn target(&self) -> Option<&Target> {
        self.target.as_ref()
    }

    /// Everything that was asked, each setting with its value.
    pub fn request(&self) -> &Request {
        &self.request
    }

    /// The name of the result: a good name for what a server keeps of this job.
    pub fn key(&self) -> &str {
        &self.key
    }

    /// An input. A required one is always there.
    pub fn input(&self, id: &str) -> Result<&Media, Fault> {
        let missing = || Fault::new(Code::BadInput, format!("the input \"{id}\" is not given"), "");
        self.request.inputs.get(id).ok_or_else(missing)
    }

    fn setting(&self, id: &str) -> &Value {
        self.request.settings.get(id).unwrap_or(&Value::Null)
    }

    pub fn number(&self, id: &str) -> f64 {
        self.setting(id).as_f64().unwrap_or(0.0)
    }

    pub fn integer(&self, id: &str) -> i64 {
        self.setting(id).as_i64().unwrap_or(0)
    }

    pub fn toggle(&self, id: &str) -> bool {
        self.setting(id).as_bool().unwrap_or(false)
    }

    /// A text, a choice or a file.
    pub fn text(&self, id: &str) -> &str {
        self.setting(id).as_str().unwrap_or("")
    }

    /// The seed to use: the one asked, or one drawn now, the same each time it is asked in this
    /// job and told with the result. An omitted extra seed uses its declared default.
    pub fn seed(&self, id: &str) -> i64 {
        let default = || self.task.settings.iter().find(|s| s.id == id).map(|s| &s.default);
        let asked = self.request.settings.get(id).or_else(default).and_then(Value::as_i64).unwrap_or(0);
        if asked != NEW_SEED {
            return asked;
        }
        let mut outcome = lock(&self.outcome);
        if let Some(drawn) = outcome.used.get(id).and_then(Value::as_i64) {
            return drawn;
        }
        // the standard library's own random numbers; up to 2^53, which every language holds
        let drawn = (std::collections::hash_map::RandomState::new().build_hasher().finish() >> 11) as i64;
        outcome.used.insert(id.into(), json!(drawn));
        drawn
    }

    /// The format an output is wanted in.
    pub fn format(&self, output: &str) -> &str {
        let first = || self.task.outputs.iter().find(|p| p.id == output).and_then(|p| p.formats.first());
        self.request.formats.get(output).or_else(first).map_or("", String::as_str)
    }

    /// Where to write a file of the result; its folder is made.
    pub fn out(&self, name: &str) -> PathBuf {
        let path = self.out.join(name);
        if let Some(folder) = path.parent() {
            let _ = std::fs::create_dir_all(folder);
        }
        path
    }

    /// A folder for what the job needs meanwhile. It goes with the job.
    pub fn temp(&self) -> &Path {
        &self.temp
    }

    /// Stops the work when it was asked to stop: `job.go()?` between two steps.
    pub fn go(&self) -> Result<(), Fault> {
        match self.stop.asked.load(Ordering::SeqCst) {
            true => Err(Fault::cancelled()),
            false => Ok(()),
        }
    }

    /// What to do as soon as the job is asked to stop, while its thread waits elsewhere: take the
    /// work off a remote machine. Done at once if it already was.
    pub fn on_cancel(&self, stop: impl FnOnce() + Send + 'static) {
        lock(&self.stop.hooks).push(Box::new(stop));
        if self.stop.asked.load(Ordering::SeqCst) {
            self.runner.run_hooks(&self.stop);
        }
    }

    /// The steps told from now on are this part of the whole job (0 to 1).
    pub fn span(&self, from: f64, to: f64) {
        let mut said = lock(&self.said);
        said.span = (from, to);
        said.whole = true;
    }

    /// Says how far this stage is (`total` 0: not known), and stops the work when it was asked
    /// to stop. The time left is worked out from it.
    pub fn progress(&self, stage: Stage, done: usize, total: usize, message: impl Into<Message>) -> Result<(), Fault> {
        self.go()?;
        let mut said = lock(&self.said);
        let news = said.stage != stage || said.preview.is_some() || done == total;
        if !news && said.at.is_some_and(|t| t.elapsed() < NEWS_EVERY) {
            return Ok(());
        }
        said.at = Some(Instant::now());
        said.stage = stage;
        let part = if total == 0 { 0.0 } else { (done as f64 / total as f64).min(1.0) };
        let fraction = (said.whole || total > 0).then(|| said.span.0 + (said.span.1 - said.span.0) * part);
        let spent = self.t0.elapsed().as_secs_f64();
        let progress = Progress {
            stage,
            done: done as u64,
            total: total as u64,
            fraction,
            eta: fraction.filter(|f| *f > 0.02).map(|f| spent / f - spent),
            message: message.into(),
            preview: said.preview.take(),
        };
        drop(said);
        self.app.send(&ToApp::Progress { id: self.id, progress }, &[]);
        Ok(())
    }

    /// A picture of the work so far, shown with the next progress. `name` is a file of
    /// [`Job::temp`], written whole and not written again: the next one has another name.
    pub fn preview(&self, name: &str) {
        lock(&self.said).preview = Some(name.into());
    }

    /// An output that is written: its path is relative to the result's folder ([`Job::out`]).
    pub fn give(&self, output: &str, media: Media) {
        lock(&self.outcome).outputs.insert(output.into(), media);
    }

    /// A setting whose value was not the one asked.
    pub fn used(&self, setting: &str, value: Value) {
        lock(&self.outcome).used.insert(setting.into(), value);
    }

    /// Something the user should know of a result that is there.
    pub fn warn(&self, message: impl Into<Message>) {
        lock(&self.outcome).warnings.push(message.into());
    }

    /// Adds to the seconds a step took.
    pub fn time(&self, step: &str, seconds: f64) {
        *lock(&self.outcome).times.entry(step.into()).or_default() += seconds;
    }

    /// Something else to keep with the result. Never an address or a secret.
    pub fn meta(&self, name: &str, value: Value) {
        lock(&self.outcome).meta.insert(name.into(), value);
    }
}

/// Starts, counts and stops the jobs.
#[derive(Default)]
pub(super) struct Runner {
    sources: Vec<Arc<dyn Tasks>>,
    targets: Option<Box<Targets>>,
    at_once: usize,
    /// The tasks last sent, with what runs them. None: the application has not asked.
    listed: Mutex<Option<Listed>>,
    jobs: Mutex<HashMap<u64, Arc<Stop>>>,
    /// Threads at work, and jobs computing.
    busy: Mutex<Busy>,
    freed: Condvar,
}

type Targets = dyn Fn() -> Vec<Target> + Send + Sync;
type Prepared = (Task, Option<Target>, Request, Arc<dyn Tasks>);
type Listed = Vec<(Task, Arc<dyn Tasks>)>;

#[derive(Default)]
struct Busy {
    threads: usize,
    computing: usize,
}

impl Runner {
    pub fn add(&mut self, tasks: Arc<dyn Tasks>) {
        self.sources.push(tasks);
    }

    pub fn on(&mut self, targets: Box<Targets>) {
        self.targets = Some(targets);
    }

    fn targets(&self) -> Vec<Target> {
        self.targets.as_ref().map_or(Vec::new(), |t| t())
    }

    pub fn at_once(&mut self, count: usize) {
        self.at_once = count;
    }

    pub fn started(&self, app: &App) {
        self.sources.iter().for_each(|s| s.started(app));
    }

    /// Does the work on a thread the end of the program waits for.
    fn spawn(self: &Arc<Runner>, work: impl FnOnce() + Send + 'static) {
        lock(&self.busy).threads += 1;
        let runner = self.clone();
        std::thread::spawn(move || {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work));
            lock(&runner.busy).threads -= 1;
            runner.freed.notify_all();
        });
    }

    fn list(&self, app: &App) {
        let listed: Listed = self.sources.iter().flat_map(|s| s.list().into_iter().map(|t| (t, s.clone()))).collect();
        let listing = Listing {
            tasks: listed.iter().map(|t| t.0.clone()).collect(),
            targets: self.targets(),
        };
        let listing = listing.settled();
        // sent before the lock goes, so that the list kept is the last one sent
        let mut kept = lock(&self.listed);
        *kept = Some(listed);
        app.send(&ToApp::Tasks { listing }, &[]);
    }

    /// Makes the list again, if the application has asked for one.
    pub fn relist(self: &Arc<Runner>, app: &App) {
        if lock(&self.listed).is_some() {
            let (runner, app) = (self.clone(), app.clone());
            self.spawn(move || runner.list(&app));
        }
    }

    /// Takes the messages about jobs; gives back the others.
    pub fn take(self: &Arc<Runner>, m: ToProgram, app: &App) -> Option<ToProgram> {
        let (runner, app) = (self.clone(), app.clone());
        match m {
            ToProgram::Tasks => self.spawn(move || runner.list(&app)),
            ToProgram::Import { id, path } => self.spawn(move || {
                let mut fault = Fault::from("this add-on makes no task of a file");
                for s in &runner.sources {
                    match s.import(Path::new(&path)) {
                        Ok(tasks) => {
                            // the list first: the application knows the tasks when it reads their ids
                            runner.list(&app);
                            return app.send(&ToApp::Imported { id, tasks, fault: None }, &[]);
                        }
                        Err(e) => fault = e,
                    }
                }
                let tasks = Vec::new();
                app.send(
                    &ToApp::Imported {
                        id,
                        tasks,
                        fault: Some(fault),
                    },
                    &[],
                );
            }),
            ToProgram::Start { id, key, request, out, temp } => {
                let stop = Arc::new(Stop::default());
                lock(&self.jobs).insert(id, stop.clone());
                self.spawn(move || {
                    let end = match runner.prepare(&request, &app) {
                        Ok((task, target, request, source)) => {
                            let job = Job {
                                id,
                                key,
                                task,
                                target,
                                request,
                                out: out.into(),
                                temp: temp.into(),
                                app: app.clone(),
                                stop: stop.clone(),
                                runner: runner.clone(),
                                t0: Instant::now(),
                                said: Mutex::new(Said {
                                    at: None,
                                    stage: Stage::Preparing,
                                    span: (0.0, 1.0),
                                    whole: false,
                                    preview: None,
                                }),
                                outcome: Mutex::default(),
                            };
                            runner.run(&job, &*source)
                        }
                        Err(fault) => End::Failed { fault },
                    };
                    // asked to stop is stopped, also when the last step was already done
                    let cancelled = stop.asked.load(Ordering::SeqCst);
                    lock(&runner.jobs).remove(&id);
                    let end = if cancelled { End::Cancelled } else { end };
                    app.send(&ToApp::Ended { id, end }, &[]);
                });
            }
            ToProgram::Cancel { id } => {
                let stop = lock(&self.jobs).get(&id).cloned();
                if let Some(stop) = stop {
                    self.cancel(&stop);
                }
            }
            other => return Some(other),
        }
        None
    }

    /// Checks a job against what there is now, and not when it was listed: a person may have taken
    /// back a target's leave since.
    fn prepare(&self, request: &Request, app: &App) -> Result<Prepared, Fault> {
        if lock(&self.listed).is_none() {
            self.list(app);
        }
        // the application has checked it against its list: a refusal here means that list is old
        self.settle(request).inspect_err(|_| self.list(app))
    }

    fn settle(&self, request: &Request) -> Result<Prepared, Fault> {
        let listed = lock(&self.listed).clone().unwrap_or_default();
        let listing = Listing {
            tasks: listed.iter().map(|t| t.0.clone()).collect(),
            targets: self.targets(),
        };
        let listing = listing.settled();
        let request = check(&listing, request)?;
        if let Some(fault) = listing.refusal(&request) {
            return Err(fault);
        }
        let task = listing.task(&request.task)?;
        let target = listing.target(task, &request.target)?.cloned();
        let source = listed.iter().find(|(t, _)| t.id == task.id).map(|t| t.1.clone());
        let source = source.ok_or("the task is gone")?;
        Ok((task.clone(), target, request, source))
    }

    fn run(&self, job: &Job, source: &dyn Tasks) -> End {
        let turn = self.turn(job);
        let done = turn.and_then(|_turn| caught("the task", || source.run(job)));
        match done {
            Ok(()) => End::Done {
                outcome: std::mem::take(&mut *lock(&job.outcome)),
            },
            Err(fault) if fault.code == Code::Cancelled => End::Cancelled,
            Err(fault) => End::Failed { fault },
        }
    }

    /// Waits for the job's turn to compute.
    fn turn(&self, job: &Job) -> Result<Turn<'_>, Fault> {
        let mut busy = lock(&self.busy);
        while self.at_once > 0 && busy.computing >= self.at_once {
            drop(busy);
            let why = Message::new("waiting-for-a-job", "Waiting for another job to end", Value::Null);
            job.progress(Stage::Waiting, 0, 0, why)?;
            busy = lock(&self.busy);
            if busy.computing >= self.at_once {
                let waited = self.freed.wait_timeout(busy, Duration::from_millis(100));
                busy = waited.unwrap_or_else(|p| p.into_inner()).0;
            }
        }
        busy.computing += 1;
        Ok(Turn(self))
    }

    fn cancel(self: &Arc<Runner>, stop: &Arc<Stop>) {
        stop.asked.store(true, Ordering::SeqCst);
        self.run_hooks(stop);
    }

    fn run_hooks(self: &Arc<Runner>, stop: &Stop) {
        for hook in lock(&stop.hooks).drain(..) {
            self.spawn(hook);
        }
    }

    pub fn cancel_all(self: &Arc<Runner>) {
        let all: Vec<Arc<Stop>> = lock(&self.jobs).values().cloned().collect();
        all.iter().for_each(|stop| self.cancel(stop));
    }

    /// Waits until nothing is at work, no longer than this.
    pub fn wait(&self, limit: Duration) {
        let busy = lock(&self.busy);
        let _ = self.freed.wait_timeout_while(busy, limit, |b| b.threads > 0);
    }
}

/// A place among the jobs that compute.
struct Turn<'a>(&'a Runner);

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        lock(&self.0.busy).computing -= 1;
        self.0.freed.notify_all();
    }
}
