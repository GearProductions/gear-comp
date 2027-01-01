//! Background renders: `gear-comp` run on a copy of the scene, one job after another, while
//! the interface stays free. A thread reads each job's lines (`gear-comp --json`) into a
//! shared progress the Renders panel shows. The process is an ordinary child, not tied to Gear
//! Comp's life: when the interface closes or crashes, the render goes on by itself.

use crate::gutter::Gutter;
use crate::i18n::{fill, t, t_dyn};
use eframe::egui;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Where a job stands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Status {
    #[default]
    Queued,
    Running,
    Done,
    Failed,
    Cancelled,
}

impl Status {
    pub fn ended(self) -> bool {
        matches!(self, Status::Done | Status::Failed | Status::Cancelled)
    }
}

/// What `gear-comp`'s lines said so far (written by the reader thread, shown by the panel).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Progress {
    pub percent: u32,
    /// Frames written: files, or frames encoded into a clip.
    pub rendered: usize,
    /// Frames left as they were (already on disk).
    pub skipped: usize,
    /// Missing input files reported.
    pub missing: usize,
    /// Last file written or skipped.
    pub last_path: String,
    /// Last error, kernel error or missing input, in `gear-comp`'s own English words.
    pub last_error: String,
    /// Last informative line (graphics card, timing, warning).
    pub info: String,
    pub status: Status,
    pub exit_code: Option<i32>,
    /// The render has begun (a progress line): the scene copy has been read and is not needed
    /// any more.
    pub rendering: bool,
}

/// One line of `gear-comp --json` (see `Report::emit` in adam-render's farm.rs) taken into the
/// progress. A line that is not JSON (a stray print) is kept as information.
pub fn apply_line(p: &mut Progress, line: &str) {
    let line = line.trim();
    if line.is_empty() {
        return;
    }
    let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
        p.info = line.to_string();
        return;
    };
    let text = |k: &str| v[k].as_str().unwrap_or("").to_string();
    match v["event"].as_str().unwrap_or("") {
        "progress" => {
            p.percent = v["percent"].as_u64().unwrap_or(0).min(100) as u32;
            p.rendering = true;
        }
        // a clip closed at the end names its frame count, not a frame: not one more frame
        "rendered" => {
            if v.get("frame").is_some() {
                p.rendered += 1;
            }
            p.last_path = text("path");
        }
        "encoded" => {
            p.rendered += 1;
            p.last_path = text("path");
        }
        "skipped" => {
            p.skipped += 1;
            p.last_path = text("path");
        }
        "missing" => {
            p.missing += 1;
            let file = text("file");
            p.last_error = format!("Missing input: {}", if file.is_empty() { "(a Read with no file)" } else { file.as_str() });
        }
        "kernel_error" => p.last_error = format!("Kernel error: {}: {}:{}: {}", text("node"), v["line"], v["col"], text("message")),
        "error" => {
            p.last_error = text("message");
            if let Some(c) = v["exit_code"].as_i64() {
                p.exit_code = Some(c as i32);
            }
        }
        "warning" | "info" => p.info = text("message"),
        _ => {}
    }
}

/// The process ended: its exit code (None: killed, or unknown) and what it printed on stderr
/// decide the status. A cancelled job stays cancelled, unless the process had finished on its
/// own (code 0) before the kill reached it: then every frame is there and the job is done.
pub fn finish(p: &mut Progress, code: Option<i32>, stderr: &str) {
    if code == Some(0) {
        p.exit_code = code;
        p.status = Status::Done;
        return;
    }
    if p.status == Status::Cancelled {
        return;
    }
    p.exit_code = code.or(p.exit_code);
    p.status = Status::Failed;
    if p.last_error.is_empty() {
        // a crash or a panic says why on stderr; its last line is the one that counts
        p.last_error = stderr.lines().map(str::trim).filter(|l| !l.is_empty()).next_back().map(str::to_string).unwrap_or_else(|| match code {
            Some(c) => format!("exit code {c}"),
            None => "stopped before the end".to_string(),
        });
    }
}

/// `gear-comp`'s arguments for the Precache of DiskCache node `node`: the frames of the range
/// computed into its folder, a missing input frame cached as the scene shows it (not a stop).
pub fn precache_args(copy: &Path, scene: &Path, node: &str, first: i32, last: i32) -> Vec<String> {
    vec![
        "--scene".to_string(),
        copy.to_string_lossy().to_string(),
        "--scene-name".to_string(),
        scene.to_string_lossy().to_string(),
        "--precache".to_string(),
        node.to_string(),
        "--frames".to_string(),
        format!("{first}-{last}"),
        "--no-strict".to_string(),
        "--json".to_string(),
    ]
}

/// `gear-comp`'s arguments for a job: the scene copy rendered under the scene's own name
/// ({vers}, relative paths), one Write, its frame range, JSON lines, and the skip of the frames
/// already on disk when the Write asks for it.
pub fn job_args(copy: &Path, scene: &Path, write: &str, first: i32, last: i32, skip_existing: bool) -> Vec<String> {
    let mut a = vec![
        "--scene".to_string(),
        copy.to_string_lossy().to_string(),
        "--scene-name".to_string(),
        scene.to_string_lossy().to_string(),
        "--write".to_string(),
        write.to_string(),
        "--frames".to_string(),
        format!("{first}-{last}"),
        "--json".to_string(),
    ];
    if skip_existing {
        a.push("--skip-existing".into());
    }
    a
}

/// The scene copy a job renders: `<stem>.render-<n>.<ext>` beside the scene (so its relative
/// paths still resolve), the first `n` whose file is not `taken`.
pub fn copy_path(scene: &Path, taken: impl Fn(&Path) -> bool) -> PathBuf {
    let stem = scene.file_stem().map(|s| s.to_string_lossy().to_string()).filter(|s| !s.is_empty()).unwrap_or_else(|| "scene".into());
    let dir = scene.parent().map(Path::to_path_buf).unwrap_or_default();
    let ext = adam_core::scene::copy_extension(scene);
    (1..).map(|n| dir.join(format!("{stem}.render-{n}.{ext}"))).find(|p| !taken(p)).unwrap_or_else(|| dir.join(format!("{stem}.render.{ext}")))
}

/// What a background render takes on the graphics card besides its tile pool: the frame's
/// inputs and outputs, the readback, the driver's own (bytes).
pub const RENDER_EXTRA: u64 = 2 << 30;
/// Below this tile pool (MB) a background render is not started: too slow, and a sign the card
/// is full anyway.
pub const MIN_RENDER_POOL_MB: u64 = 1500;

/// Room on the graphics card for a background render, decided before it starts (two programs
/// filling the card make the driver take it away from both, issue #186).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Room {
    /// The window's tile pool buffers to lend while the render runs (`Engine::lend_pool`).
    pub lend: usize,
    /// The render's own tile pool (`gear-comp --pool`, MB).
    pub pool_mb: u64,
}

/// The room for a render that wants `want_mb` of tile pool, on a card of `total` bytes with
/// `free` free now: the window lends some of its `lendable` pool buffers (`slice` bytes each)
/// only when the card lacks room, and the render's pool is made smaller when even that is not
/// enough. Always keeps the card under the "almost full" warning. `Err`: the most the card could
/// free (bytes), too little for even `MIN_RENDER_POOL_MB`.
pub fn plan_room(want_mb: u64, free: u64, total: u64, slice: u64, lendable: usize) -> Result<Room, u64> {
    let margin = (total as f64 * (1.0 - crate::gpu_use::FULL_SHARE)) as u64;
    let need = (want_mb << 20) + RENDER_EXTRA + margin;
    let lend = if slice == 0 { 0 } else { (need.saturating_sub(free).div_ceil(slice) as usize).min(lendable) };
    let room = (free + lend as u64 * slice).saturating_sub(RENDER_EXTRA + margin);
    // in steps of 500 MB, as the settings do
    let pool_mb = ((room >> 20) / 500 * 500).min(want_mb);
    if pool_mb < MIN_RENDER_POOL_MB {
        return Err(free + lendable as u64 * slice);
    }
    Ok(Room { lend, pool_mb })
}

pub fn render_exe() -> PathBuf {
    std::env::current_exe().unwrap_or_else(|_| PathBuf::from("gear-comp"))
}

/// `m:ss` of a duration in seconds.
pub fn mmss(sec: f32) -> String {
    format!("{}:{:02}", (sec / 60.0) as u32, (sec % 60.0) as u32)
}

/// One Write to render in the background.
pub struct Job {
    pub id: u64,
    pub write: String,
    /// The output as the Write names it (`####` standing for the frame number).
    pub output: String,
    pub first: i32,
    pub last: i32,
    /// The copy of the scene the job renders, until it is removed: once the render has read it
    /// (its first progress line), or when the job ends or will never start.
    pub scene_copy: Option<PathBuf>,
    args: Vec<String>,
    pub progress: Arc<Mutex<Progress>>,
    /// The process, to kill on Cancel (the reader thread polls for its end without holding it).
    child: Option<Arc<Mutex<Child>>>,
    pub started: Option<Instant>,
    pub ended: Option<Instant>,
    /// A DiskCache node's Precache (`gear-comp --precache`): `write` is the node's name and
    /// `output` its folder.
    pub precache: bool,
}

impl Job {
    pub fn frames(&self) -> usize {
        (self.last as i64 - self.first as i64 + 1).max(1) as usize
    }

    /// Removes the scene copy (once).
    fn remove_copy(&mut self) {
        if let Some(c) = self.scene_copy.take() {
            let _ = std::fs::remove_file(c);
        }
    }

    pub fn snapshot(&self) -> Progress {
        self.progress.lock().map(|p| p.clone()).unwrap_or_default()
    }

    /// Seconds since the start (up to the end for a finished job).
    pub fn elapsed(&self) -> Option<f32> {
        let s = self.started?;
        Some(self.ended.unwrap_or_else(Instant::now).duration_since(s).as_secs_f32())
    }
}

/// A job that just ended, for the status bar.
pub struct Ended {
    pub write: String,
    pub output: String,
    pub progress: Progress,
    pub precache: bool,
}

/// The background renders of this session, in the order they were asked for; one runs at a time.
#[derive(Default)]
pub struct RenderQueue {
    pub jobs: Vec<Job>,
    next_id: u64,
}

impl RenderQueue {
    /// A job at the end of the queue (started by `tick` when its turn comes). The scene copy
    /// must already be written.
    pub fn enqueue(&mut self, write: String, output: String, first: i32, last: i32, scene_copy: PathBuf, args: Vec<String>) -> u64 {
        self.next_id += 1;
        let id = self.next_id;
        self.jobs.push(Job {
            id,
            write,
            output,
            first,
            last,
            scene_copy: Some(scene_copy),
            args,
            progress: Default::default(),
            child: None,
            started: None,
            ended: None,
            precache: false,
        });
        id
    }

    /// A DiskCache node's Precache at the end of the queue (`args`: `precache_args`).
    pub fn enqueue_precache(&mut self, node: String, folder: String, first: i32, last: i32, scene_copy: PathBuf, args: Vec<String>) -> u64 {
        let id = self.enqueue(node, folder, first, last, scene_copy, args);
        if let Some(j) = self.jobs.iter_mut().find(|j| j.id == id) {
            j.precache = true;
        }
        id
    }

    /// The Precache of DiskCache node `node` running or waiting: (job, its progress, its frames,
    /// whether it has started).
    pub fn precache_job(&self, node: &str) -> Option<(u64, Progress, usize, bool)> {
        self.jobs.iter().find(|j| j.precache && j.ended.is_none() && j.write == node).map(|j| (j.id, j.snapshot(), j.frames(), j.started.is_some()))
    }

    /// Jobs running or waiting.
    pub fn active(&self) -> usize {
        self.jobs.iter().filter(|j| j.ended.is_none()).count()
    }

    pub fn running(&self) -> usize {
        self.jobs.iter().filter(|j| j.ended.is_none() && j.started.is_some()).count()
    }

    pub fn queued(&self) -> usize {
        self.jobs.iter().filter(|j| j.ended.is_none() && j.started.is_none()).count()
    }

    /// Every frame of the interface: the jobs that ended are reported once, the scene copies
    /// that are no longer needed go, then the next waiting job starts when none runs. `prepare`
    /// is asked just before a job starts: the arguments to add (room on the graphics card), or
    /// why it cannot start (the job then fails with that reason, without starting a process).
    pub fn tick(&mut self, mut prepare: impl FnMut() -> Result<Vec<String>, String>) -> Vec<Ended> {
        let mut ended = Vec::new();
        for j in self.jobs.iter_mut().filter(|j| j.ended.is_none()) {
            let p = j.snapshot();
            // the render read its copy before its first progress line: nothing left to read
            if p.rendering {
                j.remove_copy();
            }
            if p.status.ended() {
                j.ended = Some(Instant::now());
                j.child = None;
                j.remove_copy();
                adam_core::session_log::line(
                    "render",
                    &format!(
                        "background {}: {:?} after {:.1} s, {} frame(s), {} skipped: {}",
                        j.write,
                        p.status,
                        j.elapsed().unwrap_or(0.0),
                        p.rendered,
                        p.skipped,
                        p.last_error
                    ),
                );
                ended.push(Ended { write: j.write.clone(), output: j.output.clone(), progress: p, precache: j.precache });
            }
        }
        if self.running() == 0 {
            if let Some(j) = self.jobs.iter_mut().find(|j| j.ended.is_none() && j.started.is_none()) {
                match prepare() {
                    Ok(extra) => {
                        j.args.extend(extra);
                        start(j);
                    }
                    Err(why) => {
                        // reported (and its scene copy removed) on the next tick, as any end
                        j.started = Some(Instant::now());
                        adam_core::session_log::line("render", &format!("background {}: not started: {why}", j.write));
                        if let Ok(mut p) = j.progress.lock() {
                            p.status = Status::Failed;
                            p.last_error = why;
                        }
                    }
                }
            }
        }
        ended
    }

    /// Stops a running job (its process is killed) or takes a waiting one out of the queue.
    pub fn cancel(&mut self, id: u64) {
        let Some(j) = self.jobs.iter_mut().find(|j| j.id == id && j.ended.is_none()) else { return };
        let child = j.child.clone();
        if let Ok(mut p) = j.progress.lock() {
            if p.status.ended() {
                return;
            }
            p.status = Status::Cancelled;
        }
        // (the reader thread sees the end of the pipe and the exit code: Cancelled stays, unless
        // the process had already finished on its own)
        if let Some(c) = child {
            if let Ok(mut c) = c.lock() {
                let _ = c.kill();
            }
        }
    }

    /// Gear Comp closes: the scene copies of the jobs that will not start go, and those of the
    /// running jobs that have read theirs. A job still opening its copy keeps it (it reads it now).
    pub fn leave(&mut self) {
        for j in self.jobs.iter_mut().filter(|j| j.ended.is_none()) {
            if j.started.is_none() || j.snapshot().rendering {
                j.remove_copy();
            }
        }
    }

    /// Takes a finished job off the list.
    pub fn remove(&mut self, id: u64) {
        self.jobs.retain(|j| j.id != id || j.ended.is_none());
    }

    /// The Renders panel: one box per job with its progress and its buttons.
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        if self.jobs.is_empty() {
            ui.add_space(8.0);
            ui.weak(t("No background render yet. Render menu: “Render … in the background” renders a Write here while you keep working."));
            return;
        }
        let (mut cancel, mut remove, mut reveal) = (None, None, None);
        let mut remove_finished = false;
        ui.horizontal(|ui| {
            ui.weak(fill(
                t("{} rendering · {} waiting · {} finished"),
                &[&self.running(), &self.queued(), &self.jobs.iter().filter(|j| j.ended.is_some()).count()],
            ));
            if self.jobs.iter().any(|j| j.ended.is_some()) && crate::guide_ui::button(ui, "Remove finished").clicked() {
                remove_finished = true;
            }
        });
        egui::ScrollArea::vertical().auto_shrink([false, false]).show_gutter(ui, |ui| {
            for j in &self.jobs {
                let p = j.snapshot();
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.strong(if j.precache { fill(t("{} (precache)"), &[&j.write]) } else { j.write.clone() });
                        ui.weak(if j.first == j.last { fill(t("frame {}"), &[&j.first]) } else { fill(t("frames {} to {}"), &[&j.first, &j.last]) });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let (text, color) = match p.status {
                                Status::Queued => (t("waiting").to_string(), egui::Color32::GRAY),
                                Status::Running => (t("rendering…").to_string(), egui::Color32::from_rgb(110, 200, 120)),
                                Status::Done if p.skipped > 0 => {
                                    (fill(t("done ({} already on disk)"), &[&p.skipped]), egui::Color32::from_rgb(110, 200, 120))
                                }
                                Status::Done => (t("done").to_string(), egui::Color32::from_rgb(110, 200, 120)),
                                Status::Failed => (t("failed").to_string(), egui::Color32::from_rgb(230, 120, 60)),
                                Status::Cancelled => (t("cancelled").to_string(), egui::Color32::GRAY),
                            };
                            ui.colored_label(color, text);
                        });
                    });
                    ui.add(egui::Label::new(egui::RichText::new(&j.output).weak()).truncate()).on_hover_text(&j.output);
                    let frac = match p.status {
                        Status::Done => 1.0,
                        _ => p.percent as f32 / 100.0,
                    };
                    ui.add(egui::ProgressBar::new(frac).show_percentage().text(fill(t("{} / {} frames"), &[&(p.rendered + p.skipped), &j.frames()])));
                    if let Some(elapsed) = j.elapsed() {
                        let remain = if p.status == Status::Running && frac > 0.02 { elapsed / frac * (1.0 - frac) } else { f32::NAN };
                        ui.weak(if remain.is_finite() {
                            fill(t("elapsed {} · remaining about {}"), &[&mmss(elapsed), &mmss(remain)])
                        } else {
                            fill(t("elapsed {}"), &[&mmss(elapsed)])
                        });
                    }
                    if !p.last_error.is_empty() {
                        ui.add(egui::Label::new(egui::RichText::new(t_dyn(&p.last_error)).color(crate::theme::error())).wrap());
                    } else if p.status == Status::Running && !p.info.is_empty() {
                        ui.add(egui::Label::new(egui::RichText::new(t_dyn(&p.info)).weak()).truncate());
                    }
                    ui.horizontal(|ui| {
                        if !p.status.ended() && crate::guide_ui::button(ui, "Cancel").clicked() {
                            cancel = Some(j.id);
                        }
                        if crate::guide_ui::button(ui, "Open folder")
                            .on_hover_text(t("Opens the output folder in the file manager (the last frame written selected)"))
                            .clicked()
                        {
                            reveal = Some(if p.last_path.is_empty() {
                                adam_render::resolve_path(&j.output, j.first).to_string_lossy().to_string()
                            } else {
                                p.last_path.clone()
                            });
                        }
                        if p.status.ended() && crate::guide_ui::button(ui, "Remove").clicked() {
                            remove = Some(j.id);
                        }
                    });
                });
            }
        });
        if let Some(id) = cancel {
            self.cancel(id);
        }
        if let Some(id) = remove {
            self.remove(id);
        }
        if remove_finished {
            self.jobs.retain(|j| j.ended.is_none());
        }
        if let Some(p) = reveal {
            crate::open_in_explorer(&p);
        }
    }
}

/// Starts a job's process and the thread that reads its lines. A process that cannot start is
/// a failed job (the panel shows why).
fn start(job: &mut Job) {
    let exe = render_exe();
    let mut cmd = Command::new(&exe);
    cmd.args(&job.args).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    adam_core::platform::no_console(&mut cmd);
    job.started = Some(Instant::now());
    adam_core::session_log::line("render", &format!("background {}: {} {}", job.write, exe.display(), job.args.join(" ")));
    match cmd.spawn() {
        Ok(mut child) => {
            let stdout = child.stdout.take();
            let stderr = child.stderr.take();
            let child = Arc::new(Mutex::new(child));
            job.child = Some(child.clone());
            if let Ok(mut p) = job.progress.lock() {
                p.status = Status::Running;
            }
            let progress = job.progress.clone();
            let _ = std::thread::Builder::new().name("render-queue".into()).spawn(move || read_child(child, stdout, stderr, progress));
        }
        Err(e) => {
            if let Ok(mut p) = job.progress.lock() {
                p.status = Status::Failed;
                p.last_error = format!("cannot start {}: {e}", exe.display());
            }
        }
    }
}

/// The reader thread: the lines of stdout into the progress, stderr kept for a crash, then the
/// exit code once the process is gone. Dies with the interface; the process does not.
fn read_child(child: Arc<Mutex<Child>>, stdout: Option<ChildStdout>, stderr: Option<ChildStderr>, progress: Arc<Mutex<Progress>>) {
    // stderr drained apart: a full pipe would stall the render
    let err = std::thread::spawn(move || {
        // read as bytes: a crash text that is not UTF-8 is kept, with replacement characters
        let mut b = Vec::new();
        if let Some(mut e) = stderr {
            let _ = e.read_to_end(&mut b);
        }
        String::from_utf8_lossy(&b).into_owned()
    });
    if let Some(out) = stdout {
        drain_lines(out, |line| {
            if let Ok(mut p) = progress.lock() {
                apply_line(&mut p, line);
            }
        });
    }
    let stderr = err.join().unwrap_or_default();
    // the exit, polled: the process is held only for an instant each time, so a Cancel from the
    // interface is never kept waiting behind it (the end of a render can take a while: the
    // hooks' handlers are waited for)
    let code = loop {
        match child.lock().map(|mut c| c.try_wait()) {
            Ok(Ok(Some(status))) => break status.code(),
            Ok(Ok(None)) => std::thread::sleep(Duration::from_millis(50)),
            _ => break None,
        }
    };
    if let Ok(mut p) = progress.lock() {
        finish(&mut p, code, &stderr);
    }
}

/// Every line of `out` to `each`, until the end of the stream: read as bytes, so a line that is
/// not UTF-8 (a file name in another encoding in a message) is shown with replacement characters
/// and the pipe stays drained; stopping at it would fill the pipe and block the render.
fn drain_lines(out: impl Read, mut each: impl FnMut(&str)) {
    let mut rd = BufReader::new(out);
    let mut buf = Vec::new();
    loop {
        buf.clear();
        match rd.read_until(b'\n', &mut buf) {
            Ok(0) | Err(_) => break,
            Ok(_) => {
                let line = String::from_utf8_lossy(&buf);
                each(line.trim_end_matches(['\n', '\r']));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1 << 30;

    /// Issue #186's card (23.6 GB, 14.2 GB held by the window, 8 pool buffers of 1.75 GB): the
    /// window lends what the render's 8000 MB pool needs, the card stays under "almost full".
    #[test]
    fn room_lends_the_window_pool_when_the_card_lacks_it() {
        let total = (23.6 * GB as f64) as u64;
        let free = total - (15 * GB);
        let slice = (1.75 * GB as f64) as u64;
        let r = plan_room(8000, free, total, slice, 7).unwrap();
        assert_eq!(r.pool_mb, 8000);
        assert!(r.lend > 0 && r.lend <= 7);
        let margin = (total as f64 * (1.0 - crate::gpu_use::FULL_SHARE)) as u64;
        assert!(free + r.lend as u64 * slice >= (8000 << 20) + RENDER_EXTRA + margin);
        // enough room already: nothing lent
        assert_eq!(plan_room(8000, 20 * GB, total, slice, 7), Ok(Room { lend: 0, pool_mb: 8000 }));
    }

    /// Not enough even with all the window can lend: a smaller render pool, in steps of 500 MB;
    /// below the floor the render does not start.
    #[test]
    fn room_shrinks_the_render_pool_then_refuses() {
        let total = 24 * GB;
        let slice = GB;
        let r = plan_room(8000, 3 * GB, total, slice, 3).unwrap();
        assert_eq!(r.lend, 3);
        assert!(r.pool_mb < 8000 && r.pool_mb >= MIN_RENDER_POOL_MB && r.pool_mb % 500 == 0);
        assert_eq!(plan_room(8000, GB, total, slice, 0), Err(GB));
        // no lendable buffer size known (processor): only the free memory counts
        assert!(plan_room(8000, 20 * GB, total, 0, 0).is_ok());
    }

    /// A line that is not UTF-8 does not stop the reading: the lines after it still reach the
    /// progress.
    #[test]
    fn lines_past_bad_utf8() {
        let mut bytes = b"{\"event\":\"info\",\"message\":\"start\"}\n".to_vec();
        bytes.extend_from_slice(b"{\"event\":\"info\",\"message\":\"fichier \xe9t\xe9.exr\"}\r\n");
        bytes.extend_from_slice(b"{\"event\":\"progress\",\"percent\":50}\n");
        let mut seen = Vec::new();
        drain_lines(&bytes[..], |l| seen.push(l.to_string()));
        assert_eq!(seen.len(), 3);
        assert!(seen[1].contains("fichier \u{FFFD}t\u{FFFD}.exr"), "{}", seen[1]);
        let mut p = Progress::default();
        for l in &seen {
            apply_line(&mut p, l);
        }
        assert_eq!(p.percent, 50);
    }

    /// The lines gear-comp prints with --json, as they are, into the progress.
    #[test]
    fn lines_into_progress() {
        let mut p = Progress::default();
        apply_line(&mut p, r#"{"event":"info","message":"GPU NVIDIA (Vulkan); scene shot.adam opened in 0.52 s"}"#);
        apply_line(&mut p, r#"{"event":"info","message":"3 frame(s) to render"}"#);
        apply_line(&mut p, r#"{"event":"progress","percent":0}"#);
        apply_line(&mut p, r#"{"event":"skipped","write":"Comp","frame":1,"path":"X:/out/comp.0001.exr"}"#);
        apply_line(&mut p, r#"{"event":"progress","percent":33}"#);
        apply_line(&mut p, r#"{"event":"rendered","write":"Comp","frame":2,"path":"X:/out/comp.0002.exr","seconds":0.41}"#);
        apply_line(&mut p, r#"{"event":"progress","percent":66}"#);
        apply_line(&mut p, "");
        apply_line(&mut p, "not json at all");
        assert_eq!((p.percent, p.rendered, p.skipped, p.missing), (66, 1, 1, 0));
        assert_eq!(p.last_path, "X:/out/comp.0002.exr");
        assert_eq!(p.info, "not json at all");
        assert!(p.last_error.is_empty() && p.status == Status::Queued);
        // a video: one line per encoded frame, then the clip closed without a frame number
        apply_line(&mut p, r#"{"event":"encoded","write":"Dailies","frame":3,"path":"X:/out/dailies.mov","seconds":0.2}"#);
        apply_line(&mut p, r#"{"event":"rendered","write":"Dailies","path":"X:/out/dailies.mov","frames":10,"encoder":"prores_ks"}"#);
        assert_eq!((p.rendered, p.last_path.as_str()), (2, "X:/out/dailies.mov"));
        finish(&mut p, Some(0), "");
        assert_eq!((p.status, p.exit_code), (Status::Done, Some(0)));
    }

    /// Errors: a missing input (code 3), a Kernel node that does not compile and a render error
    /// (code 1) keep their message; a GPU retry is an error line the render survives; a crash
    /// with no error line takes the last line of stderr; a kill after Cancel stays cancelled.
    #[test]
    fn errors_into_progress() {
        let mut p = Progress::default();
        apply_line(&mut p, r#"{"event":"missing","write":"Comp","frame":2,"file":"X:/plates/sh010.0002.exr"}"#);
        assert_eq!((p.missing, p.last_error.as_str()), (1, "Missing input: X:/plates/sh010.0002.exr"));
        apply_line(&mut p, r#"{"event":"error","message":"Comp frame 2: 1 missing input(s); --no-strict renders them anyway","exit_code":3}"#);
        finish(&mut p, Some(3), "");
        assert_eq!((p.status, p.exit_code), (Status::Failed, Some(3)));
        assert_eq!(p.last_error, "Comp frame 2: 1 missing input(s); --no-strict renders them anyway");

        let mut p = Progress::default();
        apply_line(
            &mut p,
            r#"{"event":"kernel_error","write":"Out","frame":1,"node":"Kernel1","line":3,"col":12,"message":"unknown identifier: nope","snippet":"    return A(p) * nope;"}"#,
        );
        assert_eq!(p.last_error, "Kernel error: Kernel1: 3:12: unknown identifier: nope");
        apply_line(
            &mut p,
            r#"{"event":"error","message":"Out frame 1: Kernel node(s) Kernel1 do not compile (3:12: unknown identifier: nope); fix the code (gear-comp --check-kernel) or disable the node","exit_code":1}"#,
        );
        finish(&mut p, Some(1), "");
        assert_eq!(p.status, Status::Failed);
        assert!(p.last_error.starts_with("Out frame 1: Kernel node(s) Kernel1"));

        let mut p = Progress::default();
        apply_line(&mut p, r#"{"event":"error","message":"Comp frame 5: device lost","retrying":true}"#);
        apply_line(&mut p, r#"{"event":"rendered","write":"Comp","frame":5,"path":"X:/out/comp.0005.exr","seconds":2.0}"#);
        finish(&mut p, Some(0), "");
        assert_eq!((p.status, p.rendered), (Status::Done, 1));

        let mut p = Progress::default();
        apply_line(&mut p, r#"{"event":"progress","percent":40}"#);
        finish(&mut p, Some(-1073741819), "thread 'main' panicked at farm.rs:12:3:\nout of memory\n\n");
        assert_eq!((p.status, p.last_error.as_str()), (Status::Failed, "out of memory"));
        let mut p = Progress::default();
        finish(&mut p, Some(7), "");
        assert_eq!(p.last_error, "exit code 7");

        // cancelled: killed (no code, or Windows' 1) stays cancelled; a process that had finished
        // on its own before the kill reached it is done, every frame being there
        for code in [None, Some(1)] {
            let mut p = Progress { status: Status::Cancelled, ..Default::default() };
            finish(&mut p, code, "");
            assert_eq!(p.status, Status::Cancelled, "{code:?}");
        }
        let mut p = Progress { status: Status::Cancelled, ..Default::default() };
        finish(&mut p, Some(0), "");
        assert_eq!((p.status, p.exit_code), (Status::Done, Some(0)));
        // the scene copy is read before the first progress line: that line says it may go
        let mut p = Progress::default();
        apply_line(&mut p, r#"{"event":"info","message":"GPU NVIDIA (Vulkan); scene shot.adam opened in 0.52 s"}"#);
        assert!(!p.rendering);
        apply_line(&mut p, r#"{"event":"progress","percent":0}"#);
        assert!(p.rendering);
    }

    /// The command line of a job: a Custom range as `--frames`, the Write's skip of frames on
    /// disk as `--skip-existing`, the copy rendered under the scene's name.
    #[test]
    fn arguments_of_a_job() {
        let copy = Path::new("X:/shots/sh010_v03.render-1.adam");
        let scene = Path::new("X:/shots/sh010_v03.adam");
        let a = job_args(copy, scene, "Comp", 1001, 1010, false);
        assert_eq!(
            a,
            [
                "--scene",
                "X:/shots/sh010_v03.render-1.adam",
                "--scene-name",
                "X:/shots/sh010_v03.adam",
                "--write",
                "Comp",
                "--frames",
                "1001-1010",
                "--json"
            ]
        );
        let a = job_args(copy, scene, "Dailies", -5, -1, true);
        assert_eq!(&a[6..], ["--frames", "-5--1", "--json", "--skip-existing"]);
        // gear-comp reads them back as given
        let o = adam_render::farm::parse_args(&a).unwrap();
        assert_eq!((o.writes, o.frames.as_deref(), o.skip_existing, o.json), (vec!["Dailies".to_string()], Some("-5--1"), true, true));
        assert_eq!((o.scene.as_deref(), o.scene_name.as_deref()), (Some(copy), Some(scene)));
        let a = precache_args(copy, scene, "DiskCache1", 1001, 1100);
        let o = adam_render::farm::parse_args(&a).unwrap();
        assert_eq!((o.precache.as_deref(), o.frames.as_deref(), o.strict, o.json), (Some("DiskCache1"), Some("1001-1100"), false, true));
        assert!(o.writes.is_empty());
    }

    /// The scene copy is numbered beside the scene, past the copies still there.
    #[test]
    fn scene_copy_name() {
        let scene = Path::new("X:/shots/sh010_v03.adam");
        assert_eq!(copy_path(scene, |_| false), PathBuf::from("X:/shots/sh010_v03.render-1.adam"));
        let taken = |p: &Path| p.ends_with("sh010_v03.render-1.adam") || p.ends_with("sh010_v03.render-2.adam");
        assert_eq!(copy_path(Path::new("shot.GComp"), |_| false), PathBuf::from("shot.render-1.GComp"));
        assert_eq!(copy_path(scene, taken), PathBuf::from("X:/shots/sh010_v03.render-3.adam"));
        assert_eq!(mmss(125.7), "2:05");
    }
}
