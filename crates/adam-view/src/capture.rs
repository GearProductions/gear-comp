//! The window's launch options (`gear-comp --help`) and the frame-by-frame capture of the window
//! (`--capture`).
//!
//! For a making-of, Gear Comp plays the shot one media frame at a time: each frame is shown
//! complete (decoded at the resolution the viewer needs, no proxy standing in, nothing still
//! computing in the background), the whole window is captured into `capture.<frame>.png`, and
//! only then is the next frame asked for. Real time is not kept, but every frame of the range is
//! captured exactly once, none skipped or doubled, so the images play back at the given rate as
//! the real interface would at full speed. `capture.json` describes the set (rewritten after each
//! frame, so an interrupted capture still says what it holds).
//!
//! The step logic is `Stepper`, testable without a window: frame asked → wait until it is complete
//! → capture → written → next frame. The App feeds it once per pass (`capture_pass`), hands it
//! the screenshots as they arrive (`capture_shots`), and watches its clocks from the App's logic
//! (`capture_watch`), which also runs while the window is minimised or covered: the waits pause
//! then, and every wait has a limit, so a capture with --exit always ends.
//!
//! Capture suspends routine backups and recovery prompts. If the device is lost, the window
//! still saves an emergency copy before stopping the capture.

use crate::i18n::{fill, t};
use eframe::egui;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// The modes that work without a window: whatever follows them is theirs.
pub const HEADLESS_MODES: [&str; 5] = ["--agent", "--agent-chat", "--mcp-relay", "--mcp", "--call"];

/// Seconds the window must stay ready and the same size (the splash handed over, the window
/// maximised) before the first frame is captured.
pub const SETTLE_SECS: f64 = 1.0;
/// Visible seconds per frame by default. A capture may choose up to one day.
pub const FRAME_TIMEOUT_SECS: f64 = 600.0;
const MAX_FRAME_TIMEOUT_SECS: u32 = 86_400;
/// Seconds after which a screenshot that never arrived is asked for again.
pub const SHOT_RETRY_SECS: f64 = 5.0;
/// Seconds the scene may take to open, and the window to be ready once it is, before the capture
/// stops (visible time only).
pub const OPEN_TIMEOUT_SECS: f64 = 600.0;
pub const SETTLE_TIMEOUT_SECS: f64 = 120.0;
/// Seconds the window may stay minimised or covered (nothing drawn, the capture paused) before
/// the capture stops.
pub const HIDDEN_TIMEOUT_SECS: f64 = 600.0;

/// The commit the program was built from (build.rs), or "unknown".
pub const COMMIT: &str = match option_env!("GEAR_COMP_GIT_COMMIT") {
    Some(c) => c,
    None => "unknown",
};

#[derive(Debug, Default, Clone, PartialEq)]
pub struct CaptureArgs {
    pub dir: PathBuf,
    /// The rate the images are meant to be played at, as an exact fraction; None: the scene's.
    pub fps: Option<(u32, u32)>,
    /// First and last frame; None: the In / Out points, else the scene's range.
    pub frames: Option<(i32, i32)>,
    /// Optional per-frame wait for this capture only, in whole visible seconds.
    pub frame_timeout_secs: Option<u32>,
    /// Quit once the last frame is written.
    pub exit: bool,
}

#[derive(Debug, Default, Clone, PartialEq)]
pub struct Launch {
    pub home: Option<PathBuf>,
    pub play: bool,
    pub frame: Option<i32>,
    pub capture: Option<CaptureArgs>,
    pub help: bool,
    /// The arguments left for the program, in order: the file to open first (`--open`'s value
    /// goes there), or a mode without a window and its own arguments.
    pub rest: Vec<String>,
}

/// `gear-comp --help`.
pub fn help_text() -> String {
    format!(
        "Gear Comp {version}

Usage:
  gear-comp [options] [scene.gcomp | image | clip | score.json]
  gear-comp [--home <dir>] --agent <scene.gcomp> <script.json> [--allow-python]
  gear-comp [--home <dir>] --call [--scene <scene>] <tool> [json arguments] | --call --list
  gear-comp [--home <dir>] --agent-chat <scene.gcomp> <provider> <model> <address> <message>
  gear-comp [--home <dir>] --mcp | --mcp-relay
  gear-comp --synthetic WxH

Options:
  --open <file>         Open a scene, image, clip or review score (the same as its path alone).
  --home <dir>          Isolated session: settings, data and caches all go under <dir>
                        (<dir>/config, <dir>/data, <dir>/cache) for this run only; the user's
                        own folders are neither read nor written.
  --background          Open behind the other windows, not maximised, without taking the
                        keyboard, until someone clicks on it. GEAR_BACKGROUND=1 does the same.
  --play                Start playback once the scene is open, over the In / Out points or
                        else the whole range.
  --frame <n>           Open a file paused at a signed timeline frame. Values outside the
                        timeline select its nearest end. Use separately from --play and --capture.
  --capture <dir>       Play the range one frame at a time and capture the whole window for
                        each media frame, once the frame is complete (no proxy, nothing still
                        computing): <dir>/capture.<frame>.png (at least 4 digits, with its sign
                        when negative: capture.1001.png, capture.-0003.png) and
                        <dir>/capture.json. Real time is not kept; no frame is skipped or doubled.
                        The folder must not hold an earlier capture. A minimised or covered
                        window pauses the capture (nothing is drawn); every wait has a limit.
  --fps <rate>          With --capture: the rate the images are meant for (25, 23.976,
                        24000/1001...). Default: the scene's.
  --frames <a-b>        With --capture: the frames to capture (1001-1100, -10-20). Default: the
                        In / Out points, else the scene's range.
  --capture-frame-timeout <seconds>
                        With --capture, allow this much visible time for each complete frame
                        and its screenshot. Use 1 to {MAX_FRAME_TIMEOUT_SECS} whole seconds (default {FRAME_TIMEOUT_SECS:.0}).
  --exit                With --capture: quit once the last frame is written. Exit code 1 if the
                        scene could not be opened, the device was lost or capture stopped early.
                        Without --exit the window stays open.
  --help                This text.

Capture leaves the scene file untouched and suspends routine backups. If the rendering device
is lost, Gear Comp tries to save an emergency copy and stops the capture immediately.
For a saved scene, the copy is beside it (Scene.backup.<session>.gcomp).
",
        version = env!("CARGO_PKG_VERSION")
    )
}

/// The launch options among the program's arguments (without the program's own name).
pub fn parse(args: &[String]) -> Result<Launch, String> {
    let mut l = Launch::default();
    let mut i = 0;
    let value = |i: usize, name: &str| args.get(i + 1).filter(|v| !v.is_empty()).cloned().ok_or_else(|| format!("{name} needs a value"));
    // --home first also serves the modes without a window
    if args.first().is_some_and(|a| a == "--home") {
        l.home = Some(PathBuf::from(value(0, "--home")?));
        i = 2;
    }
    if args.get(i).is_some_and(|a| HEADLESS_MODES.contains(&a.as_str())) {
        l.rest = args[i..].to_vec();
        return Ok(l);
    }
    let (mut open, mut positional) = (None::<String>, Vec::new());
    let (mut dir, mut fps, mut frames, mut exit) = (None, None, None, false);
    let mut frame_timeout_secs = None;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--help" | "-h" | "/?" => l.help = true,
            "--home" => {
                l.home = Some(PathBuf::from(value(i, a)?));
                i += 1;
            }
            "--open" => {
                if open.is_some() {
                    return Err("--open is given twice".into());
                }
                open = Some(value(i, a)?);
                i += 1;
            }
            "--play" => l.play = true,
            "--frame" => {
                if l.frame.is_some() {
                    return Err("--frame is given twice".into());
                }
                l.frame = Some(value(i, a)?.parse().map_err(|_| "--frame needs a signed whole number")?);
                i += 1;
            }
            // read by background.rs, which also takes the variable
            crate::background::FLAG => {}
            "--capture" => {
                dir = Some(PathBuf::from(value(i, a)?));
                i += 1;
            }
            "--fps" => {
                fps = Some(parse_fps(&value(i, a)?)?);
                i += 1;
            }
            "--frames" => {
                frames = Some(parse_frames(&value(i, a)?)?);
                i += 1;
            }
            "--capture-frame-timeout" => {
                let seconds = value(i, a)?.trim().parse::<u32>().ok().filter(|s| (1..=MAX_FRAME_TIMEOUT_SECS).contains(s));
                frame_timeout_secs = Some(seconds.ok_or_else(|| format!("{a} needs a whole number of seconds from 1 to {MAX_FRAME_TIMEOUT_SECS}"))?);
                i += 1;
            }
            "--exit" => exit = true,
            // the synthetic image and its size stay together
            "--synthetic" => {
                positional.push(a.to_string());
                positional.push(value(i, a)?);
                i += 1;
            }
            _ if HEADLESS_MODES.contains(&a) => return Err(format!("{a} comes first (only --home may come before it)")),
            _ if a.starts_with("--") => return Err(format!("unknown option {a} (gear-comp --help)")),
            _ => positional.push(a.to_string()),
        }
        i += 1;
    }
    if let Some(o) = open {
        if !positional.is_empty() {
            return Err(format!("two files to open: --open {o} and {}", positional[0]));
        }
        positional.push(o);
    }
    l.rest = positional;
    if l.frame.is_some() {
        if l.play || dir.is_some() {
            return Err("--frame cannot be combined with --play or --capture".into());
        }
        if l.rest.len() != 1 {
            return Err("--frame needs one file to open".into());
        }
    }
    match dir {
        Some(dir) => l.capture = Some(CaptureArgs { dir, fps, frames, frame_timeout_secs, exit }),
        None if frame_timeout_secs.is_some() => return Err("--capture-frame-timeout needs --capture".into()),
        None if fps.is_some() || frames.is_some() || exit => return Err("--fps, --frames and --exit go with --capture".into()),
        None => {}
    }
    Ok(l)
}

/// Consume the request once the file has opened, even for a still with no timeline.
/// A later tab or a user scrub must never inherit the startup frame.
fn take_initial_frame(request: &mut Option<i32>, open: bool, range: Option<(i32, i32)>) -> Option<i32> {
    if !open {
        return None;
    }
    let frame = request.take()?;
    let (first, last) = range?;
    Some(frame.clamp(first, last))
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// `num / den` reduced, both kept within u32.
fn reduced(num: u64, den: u64) -> Option<(u32, u32)> {
    let g = gcd(num, den).max(1);
    Some((u32::try_from(num / g).ok()?, u32::try_from(den / g).ok()?))
}

/// The video rates written as decimals that are really n × 1000 / 1001.
fn ntsc(f: f64) -> Option<(u32, u32)> {
    [24u32, 30, 48, 60, 120].into_iter().find(|&n| (f - n as f64 * 1000.0 / 1001.0).abs() < 0.0015).map(|n| (n * 1000, 1001))
}

/// A rate as an exact fraction: "25", "23.976" (24000/1001), "24000/1001", "12.5".
pub fn parse_fps(s: &str) -> Result<(u32, u32), String> {
    let bad = || format!("--fps {s}: a rate such as 25, 23.976 or 24000/1001 is needed");
    let s = s.trim();
    let r = if let Some((n, d)) = s.split_once('/') {
        let (n, d): (u64, u64) = (n.trim().parse().map_err(|_| bad())?, d.trim().parse().map_err(|_| bad())?);
        if n == 0 || d == 0 {
            return Err(bad());
        }
        reduced(n, d).ok_or_else(bad)?
    } else {
        let f: f64 = s.parse().map_err(|_| bad())?;
        if !(f > 0.0 && f <= 1000.0) {
            return Err(bad());
        }
        match ntsc(f) {
            Some(r) => r,
            None => {
                // the decimal as written: 12.5 → 25/2
                let (whole, frac) = s.split_once('.').unwrap_or((s, ""));
                let frac = frac.trim_end_matches('0');
                if frac.len() > 6 || !whole.chars().chain(frac.chars()).all(|c| c.is_ascii_digit()) {
                    return Err(bad());
                }
                let num: u64 = format!("{whole}{frac}").parse().map_err(|_| bad())?;
                reduced(num, 10u64.pow(frac.len() as u32)).ok_or_else(bad)?
            }
        }
    };
    if r.0 as f64 / r.1 as f64 > 1000.0 {
        return Err(bad());
    }
    Ok(r)
}

/// The scene's rate as an exact fraction (the NTSC rates as n × 1000 / 1001, the others to a
/// thousandth).
pub fn fps_fraction(f: f32) -> (u32, u32) {
    let f = if f > 0.0 { f as f64 } else { 25.0 };
    ntsc(f).unwrap_or_else(|| reduced((f * 1000.0).round().max(1.0) as u64, 1000).unwrap_or((25, 1)))
}

/// "1001-1100", "-10-20", "-20--10" or a single frame "1001".
pub fn parse_frames(s: &str) -> Result<(i32, i32), String> {
    let bad = || format!("--frames {s}: a range such as 1001-1100 is needed");
    let t = s.trim();
    let b = t.as_bytes();
    // the dash between the two numbers is the first one that follows a digit
    let (a, z) = match (1..b.len()).find(|&k| b[k] == b'-' && b[k - 1].is_ascii_digit()) {
        Some(k) => (&t[..k], &t[k + 1..]),
        None => (t, t),
    };
    let (a, z): (i32, i32) = (a.parse().map_err(|_| bad())?, z.parse().map_err(|_| bad())?);
    if a > z {
        return Err(format!("--frames {s}: the first frame comes after the last"));
    }
    Ok((a, z))
}

/// The image of a media frame: at least 4 digits, and its sign when negative.
pub fn frame_file(frame: i32) -> String {
    let f = frame as i64;
    if f < 0 {
        format!("capture.-{:04}.png", -f)
    } else {
        format!("capture.{f:04}.png")
    }
}

/// What `capture.json` says.
pub struct Manifest<'a> {
    pub fps: (u32, u32),
    /// The window's size in pixels, as captured.
    pub window: [usize; 2],
    pub scale_factor: f32,
    pub range: (i32, i32),
    /// The frames written, in order.
    pub frames: &'a [i32],
    pub scene: Option<&'a Path>,
    /// Why the capture stopped before the end.
    pub error: Option<&'a str>,
}

pub fn manifest(m: &Manifest) -> Value {
    let len = (m.range.1 as i64 - m.range.0 as i64 + 1).max(0) as usize;
    let mut v = json!({
        "version": 1,
        "tool": "gear-comp",
        "app": {"version": env!("CARGO_PKG_VERSION"), "commit": COMMIT},
        "fps": [m.fps.0, m.fps.1],
        "window": {"width": m.window[0], "height": m.window[1], "scale_factor": (m.scale_factor as f64 * 1e4).round() / 1e4},
        "range": [m.range.0, m.range.1],
        "frames": m.frames,
        "files": "capture.<frame>.png",
        "color": "srgb-8bit-ui",
        "scene": m.scene.map(|p| p.to_string_lossy().to_string()),
        "complete": m.error.is_none() && m.frames.len() == len,
    });
    if let Some(e) = m.error {
        v["error"] = json!(e);
    }
    v
}

#[derive(Debug, Clone, PartialEq)]
enum State {
    /// The scene is being opened (its range not known yet), since `start`.
    Open { start: Option<f64> },
    /// Before the first frame: the window must be ready for SETTLE_SECS in a row, which it must
    /// manage within SETTLE_TIMEOUT_SECS of `start`.
    Settle { since: Option<f64>, start: Option<f64> },
    /// `frame` asked for since `since`, not complete yet.
    Show { frame: i32, since: f64 },
    /// `frame` complete, its screenshot `id` asked for at `asked`; `valid` turns false if the
    /// frame stops being complete before the image arrives (the image is then not kept).
    Shoot { frame: i32, since: f64, id: u64, asked: f64, valid: bool },
    Done,
    Failed(String),
}

/// What the window does after a pass.
#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    Wait,
    /// Ask for a screenshot carrying this id.
    Shoot(u64),
    /// The last frame is written (said once).
    Finished,
    /// The capture stopped (said once).
    Failed(String),
}

/// Frame by frame: a frame is captured only once it is shown complete, and the next one is asked
/// for only once its image is written.
///
/// Its clocks only run while the window is visible: a minimised or covered window draws nothing
/// (the toolkit then only runs the App's logic, which calls `watch`), so the waits are paused and
/// resume where they were once it is shown again; hidden for HIDDEN_TIMEOUT_SECS, the capture stops.
#[derive(Debug, Clone)]
pub struct Stepper {
    first: i32,
    last: i32,
    frame_timeout_secs: f64,
    state: State,
    next_id: u64,
    written: Vec<i32>,
    said: bool,
    /// Since when the window is hidden.
    hidden_since: Option<f64>,
}

impl Stepper {
    /// A capture of `first`..`last` (the range is settled once the scene is open: `opened`).
    pub fn new(first: i32, last: i32) -> Stepper {
        Stepper {
            first,
            last: last.max(first),
            frame_timeout_secs: FRAME_TIMEOUT_SECS,
            state: State::Open { start: None },
            next_id: 1,
            written: Vec::new(),
            said: false,
            hidden_since: None,
        }
    }

    /// The scene is open: the frames to capture are `first`..`last`.
    pub fn opened(&mut self, first: i32, last: i32) {
        if self.waiting_open() {
            (self.first, self.last) = (first, last.max(first));
            self.state = State::Settle { since: None, start: None };
        }
    }

    /// The scene is still being opened.
    pub fn waiting_open(&self) -> bool {
        matches!(self.state, State::Open { .. })
    }

    pub fn range(&self) -> (i32, i32) {
        (self.first, self.last)
    }

    pub fn written(&self) -> &[i32] {
        &self.written
    }

    /// Why the capture stopped, if it did.
    pub fn error(&self) -> Option<&str> {
        match &self.state {
            State::Failed(w) => Some(w),
            _ => None,
        }
    }

    /// The frame the window must show now (the first one while settling); None while the scene
    /// opens and once over.
    pub fn wanted(&self) -> Option<i32> {
        match &self.state {
            State::Settle { .. } => Some(self.first),
            State::Show { frame, .. } | State::Shoot { frame, .. } => Some(*frame),
            State::Open { .. } | State::Done | State::Failed(_) => None,
        }
    }

    pub fn is_over(&self) -> bool {
        matches!(self.state, State::Done | State::Failed(_))
    }

    /// Over, and its end already said: nothing left to do.
    pub fn ended(&self) -> bool {
        self.is_over() && self.said
    }

    /// The window is hidden (its clocks paused).
    pub fn hidden(&self) -> bool {
        self.hidden_since.is_some()
    }

    /// One pass of the window at `now` (seconds): `ready`, the window can be captured (open, its
    /// size settled); `shown`, the frame on screen; `complete`, that frame entirely computed.
    pub fn pass(&mut self, now: f64, ready: bool, shown: i32, complete: bool) -> Action {
        self.start_clocks(now);
        self.timeouts(now);
        let good = |frame: i32| ready && complete && shown == frame;
        match &mut self.state {
            State::Settle { since, .. } => {
                if !ready {
                    *since = None;
                } else if now - *since.get_or_insert(now) >= SETTLE_SECS {
                    self.state = State::Show { frame: self.first, since: now };
                }
            }
            State::Show { frame, since } => {
                let (frame, since) = (*frame, *since);
                if good(frame) {
                    let id = self.next_id;
                    self.next_id += 1;
                    self.state = State::Shoot { frame, since, id, asked: now, valid: true };
                    return Action::Shoot(id);
                }
            }
            State::Shoot { frame, since, asked, valid, .. } => {
                let (frame, since, asked) = (*frame, *since, *asked);
                if !good(frame) {
                    *valid = false;
                }
                // the image never came: the frame is shown again and asked for anew
                if now - asked > SHOT_RETRY_SECS {
                    self.state = State::Show { frame, since };
                }
            }
            _ => {}
        }
        self.outcome()
    }

    /// The App's logic at `now`, whether the window is drawn or not: `visible`, it is (not
    /// minimised nor covered). Pauses the clocks while it is hidden, and stops the capture on a
    /// wait that went on too long; says the end once.
    pub fn watch(&mut self, now: f64, visible: bool) -> Action {
        if !self.is_over() {
            if !visible {
                let h = *self.hidden_since.get_or_insert(now);
                if now - h > HIDDEN_TIMEOUT_SECS {
                    self.fail(format!("the window stayed hidden (minimised or covered) for {HIDDEN_TIMEOUT_SECS:.0} s"));
                }
            } else {
                if let Some(h) = self.hidden_since.take() {
                    self.pause(now - h);
                }
                self.start_clocks(now);
                self.timeouts(now);
            }
        }
        self.outcome()
    }

    /// The waits started (the scene's opening, the window settling) when first seen.
    fn start_clocks(&mut self, now: f64) {
        if let State::Open { start } | State::Settle { start, .. } = &mut self.state {
            start.get_or_insert(now);
        }
    }

    /// The window was hidden for `d` seconds: the waits resume where they were (the settling
    /// starts over: the window must be seen ready again).
    fn pause(&mut self, d: f64) {
        match &mut self.state {
            State::Open { start } => {
                if let Some(s) = start {
                    *s += d;
                }
            }
            State::Settle { since, start } => {
                *since = None;
                if let Some(s) = start {
                    *s += d;
                }
            }
            State::Show { since, .. } => *since += d,
            State::Shoot { since, asked, .. } => {
                *since += d;
                *asked += d;
            }
            State::Done | State::Failed(_) => {}
        }
    }

    fn timeouts(&mut self, now: f64) {
        let why = match &self.state {
            State::Open { start: Some(s) } if now - s > OPEN_TIMEOUT_SECS => Some(format!("the scene was not open after {OPEN_TIMEOUT_SECS:.0} s")),
            State::Settle { start: Some(s), .. } if now - s > SETTLE_TIMEOUT_SECS => Some(format!("the window was not ready to be captured after {SETTLE_TIMEOUT_SECS:.0} s")),
            State::Show { frame, since } | State::Shoot { frame, since, .. } if now - since > self.frame_timeout_secs => {
                Some(format!("frame {frame} was not complete after {:.0} s", self.frame_timeout_secs))
            }
            _ => None,
        };
        if let Some(w) = why {
            self.fail(w);
        }
    }

    /// The end, said once.
    fn outcome(&mut self) -> Action {
        let a = match &self.state {
            State::Done if !self.said => Action::Finished,
            State::Failed(why) if !self.said => Action::Failed(why.clone()),
            _ => return Action::Wait,
        };
        self.said = true;
        a
    }

    /// A screenshot `id` arrived: the frame it is for when it is to be written; None when it is
    /// not the one asked for, or the frame changed meanwhile (it is then asked for again).
    pub fn accept(&mut self, id: u64) -> Option<i32> {
        match self.state {
            State::Shoot { frame, since, id: want, valid, .. } if id == want => {
                if valid {
                    Some(frame)
                } else {
                    self.state = State::Show { frame, since };
                    None
                }
            }
            _ => None,
        }
    }

    /// `frame`'s image is written: the next frame, or the end.
    pub fn wrote(&mut self, frame: i32, now: f64) {
        self.written.push(frame);
        self.state = if frame >= self.last { State::Done } else { State::Show { frame: frame + 1, since: now } };
    }

    pub fn fail(&mut self, why: String) {
        if !self.is_over() {
            self.state = State::Failed(why);
        }
    }

    /// There may never be another drawn frame to report the outcome.
    fn device_lost(&mut self, failure: String) -> Action {
        self.fail(failure);
        self.outcome()
    }
}

/// Why a capture cannot run on what was opened: the file given at start could not be opened
/// (missing, unreadable), so the window shows an empty scene instead.
pub fn open_failure(startup_error: Option<&str>) -> Option<String> {
    startup_error.map(|e| format!("nothing to capture: {e}"))
}

/// Writes the window's image as an 8-bit PNG (RGBA, or RGB without its alpha).
pub fn write_png(path: &Path, img: &egui::ColorImage, alpha: bool) -> std::io::Result<()> {
    let (w, h) = (img.size[0] as u32, img.size[1] as u32);
    let bytes: Vec<u8> = img.pixels.iter().flat_map(|c| { let a = c.to_array(); if alpha { a.to_vec() } else { a[..3].to_vec() } }).collect();
    // written beside it, then renamed: a full disk leaves no truncated capture.NNNN.png that a
    // sequence pattern would pick up
    let tmp = path.with_extension("png.part");
    let written = (|| {
        let f = std::fs::File::create(&tmp)?;
        let mut enc = png::Encoder::new(std::io::BufWriter::new(f), w, h);
        enc.set_color(if alpha { png::ColorType::Rgba } else { png::ColorType::Rgb });
        enc.set_depth(png::BitDepth::Eight);
        enc.set_compression(png::Compression::Fast);
        let mut wr = enc.write_header().map_err(std::io::Error::other)?;
        wr.write_image_data(&bytes).map_err(std::io::Error::other)?;
        wr.finish().map_err(std::io::Error::other)?;
        adam_core::platform::rename_replacing(&tmp, path)
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

/// Whether `dir` already holds a capture (its images or its description): a new one would mix with it.
fn holds_capture(dir: &Path) -> std::io::Result<bool> {
    for entry in std::fs::read_dir(dir)? {
        let n = entry?.file_name().to_string_lossy().to_ascii_lowercase();
        if n == "capture.json" || (n.starts_with("capture.") && n.ends_with(".png")) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The launch options the window acts on once it is up.
#[derive(Default)]
pub struct Live {
    /// --play, not started yet.
    pub play: bool,
    frame: Option<i32>,
    pub capture: Option<Run>,
}

impl Live {
    pub fn new(launch: &Launch) -> Live {
        Live { play: launch.play && launch.capture.is_none(), frame: launch.frame, capture: launch.capture.clone().map(Run::new) }
    }
}

/// A capture under way.
pub struct Run {
    pub args: CaptureArgs,
    pub stepper: Stepper,
    /// The window's size in pixels at the last pass, and the first image's.
    size: [usize; 2],
    shot_size: Option<[usize; 2]>,
    scale: f32,
    /// What the viewer showed at this pass: the frame, and whether it was complete.
    pub view: Option<(i32, bool)>,
    /// Check the folder before the first write, even if the device dies while opening the scene.
    /// Later writes may replace our own manifest, never an earlier capture's.
    output: std::sync::OnceLock<Result<(), String>>,
    /// The capture's own clock (the window's input time stands still while it is hidden).
    t0: std::time::Instant,
    /// The scene open when the capture started: another one opened meanwhile stops it.
    scene: Option<Option<PathBuf>>,
}

impl Run {
    pub fn new(args: CaptureArgs) -> Run {
        let (a, b) = args.frames.unwrap_or((0, 0));
        let mut stepper = Stepper::new(a, b);
        if let Some(seconds) = args.frame_timeout_secs {
            stepper.frame_timeout_secs = f64::from(seconds);
        }
        Run {
            args,
            stepper,
            size: [0, 0],
            shot_size: None,
            scale: 1.0,
            view: None,
            output: Default::default(),
            t0: std::time::Instant::now(),
            scene: None,
        }
    }

    fn now(&self) -> f64 {
        self.t0.elapsed().as_secs_f64()
    }

    fn prepare_output(&self) -> Result<(), String> {
        let dir = &self.args.dir;
        self.output
            .get_or_init(|| {
                let occupied = std::fs::create_dir_all(dir).and_then(|_| holds_capture(dir)).map_err(|e| format!("{}: {e}", dir.display()))?;
                if occupied {
                    return Err(format!("{} already holds a capture", dir.display()));
                }
                Ok(())
            })
            .clone()
    }

    /// The scene is open: the range to capture, and whether the capture can run at all.
    fn start(&mut self, range: (i32, i32), startup_error: Option<&str>) {
        let (a, b) = self.args.frames.unwrap_or(range);
        self.stepper.opened(a, b);
        // (the folder made first: a capture that cannot run still says why in its capture.json)
        if let Err(e) = self.prepare_output() {
            self.stepper.fail(e);
        } else if let Some(why) = open_failure(startup_error) {
            self.stepper.fail(why);
        }
    }

    fn write_manifest(&self, scene_fps: f32, scene: Option<&Path>) -> std::io::Result<()> {
        if self.prepare_output().is_err() {
            return Ok(());
        }
        let st = &self.stepper;
        let m = Manifest {
            fps: self.args.fps.unwrap_or_else(|| fps_fraction(scene_fps)),
            window: self.shot_size.unwrap_or(self.size),
            scale_factor: self.scale,
            range: st.range(),
            frames: st.written(),
            scene,
            error: st.error(),
        };
        let text = serde_json::to_string_pretty(&manifest(&m)).unwrap_or_default();
        // beside it first, then renamed: a reader never sees half a file
        let path = self.args.dir.join("capture.json");
        let tmp = self.args.dir.join("capture.json.tmp");
        std::fs::write(&tmp, text)?;
        adam_core::platform::rename_replacing(&tmp, &path)
    }
}

/// The screenshot request of a capture (the window's other screenshots carry no such mark).
struct Shot(u64);

impl crate::App {
    /// The frame a capture wants on screen, while one runs.
    pub(crate) fn capture_frame(&self) -> Option<i32> {
        self.launch.capture.as_ref()?.stepper.wanted()
    }

    /// A capture runs (frames are driven by it, not by the clock).
    pub(crate) fn capturing(&self) -> bool {
        self.launch.capture.as_ref().is_some_and(|r| !r.stepper.is_over())
    }

    /// A lost device cannot supply another frame. Finish the capture before any restart
    /// dialog, including when the window is still opening and capture_pass has never run.
    pub(crate) fn capture_device_lost(&mut self, failure: String) {
        let Some(run) = self.launch.capture.as_mut() else { return };
        let end = run.stepper.device_lost(failure);
        if end != Action::Wait {
            self.capture_end(end);
        }
    }

    /// The App's logic, also run while the window is minimised or covered (nothing is drawn then,
    /// `ui` does not run): the capture's clocks paused, said in the log, and a wait that went on
    /// too long ended (with --exit, the program quits with code 1).
    pub(crate) fn capture_watch(&mut self, ctx: &egui::Context) {
        // A covered window only runs this logic. Save the scene and stop the capture here too.
        if self.capturing() && self.record_device_loss() {
            return;
        }
        let Some(run) = self.launch.capture.as_mut() else { return };
        if run.stepper.ended() {
            return;
        }
        let visible = ctx.input(|i| i.viewport().visible().unwrap_or(true));
        let was_hidden = run.stepper.hidden();
        let action = run.stepper.watch(run.now(), visible);
        if run.stepper.hidden() != was_hidden {
            let what = if was_hidden { "capture resumed: the window is shown again" } else { "capture paused: the window is minimised or covered, the frame clock waits" };
            adam_core::session_log::line("capture", what);
            note!("{what}");
        }
        // the logic keeps ticking while nothing is drawn (drawn, the pass asks for the next one)
        if !visible {
            ctx.request_repaint_after(std::time::Duration::from_millis(250));
        }
        if matches!(action, Action::Finished | Action::Failed(_)) {
            self.capture_end(action);
        }
    }

    /// Start of a pass: the capture's screenshots that arrived, written.
    pub(crate) fn capture_shots(&mut self, ctx: &egui::Context) {
        let Some(run) = self.launch.capture.as_mut() else { return };
        let shots: Vec<(u64, std::sync::Arc<egui::ColorImage>)> = ctx.input(|i| {
            i.raw
                .events
                .iter()
                .filter_map(|e| match e {
                    egui::Event::Screenshot { user_data, image, .. } => user_data.data.as_ref().and_then(|d| d.downcast_ref::<Shot>()).map(|s| (s.0, image.clone())),
                    _ => None,
                })
                .collect()
        });
        for (id, img) in shots {
            let Some(frame) = run.stepper.accept(id) else { continue };
            let size = img.size;
            run.shot_size.get_or_insert(size);
            let path = run.args.dir.join(frame_file(frame));
            match write_png(&path, &img, false) {
                Ok(()) => {
                    run.stepper.wrote(frame, run.now());
                    crate::trace(&format!("capture: frame {frame} written"));
                }
                Err(e) => run.stepper.fail(format!("{}: {e}", path.display())),
            }
            if run.shot_size != Some(size) {
                crate::trace(&format!("capture: the window changed size at frame {frame} ({}x{})", size[0], size[1]));
            }
            let _ = run.write_manifest(self.engine.graph.fps, self.graph_path.as_deref());
        }
    }

    /// End of a pass: initial seek, playback or the capture's next step.
    pub(crate) fn capture_pass(&mut self, ctx: &egui::Context) {
        let open = self.boot.is_none() && self.opening.is_none() && self.caching_wait.is_none();
        if let Some(frame) = take_initial_frame(&mut self.launch.frame, open, self.tl_range) {
            self.goto_frame(frame);
            ctx.request_repaint();
        }
        if self.launch.play && open {
            self.launch.play = false;
            if let Some(range) = self.tl_range {
                let (a, _) = self.engine.graph.in_out.unwrap_or(range);
                self.engine.set_frame(a);
                self.timeline.play(1);
            }
        }
        let ppp = ctx.pixels_per_point();
        let px = ctx.viewport_rect().size() * ppp;
        let size = [px.x.round() as usize, px.y.round() as usize];
        // the whole window ready to be filmed: open, nothing in front, nothing computing aside
        // (the film grain, the plug-ins, RAW developing and meshes come on threads of their own:
        // asked as late as this, a job this pass's viewer started counts)
        let busy = self.capturing() && (self.matte.busy() || self.aicrypto.busy() || self.engine.ofx_busy() || self.engine.raw_jobs_pending() || self.engine.readgeo_busy() || self.engine.texture_busy() || self.engine.dfilm_poll());
        let shown = self.tl_pending.unwrap_or(self.engine.graph.frame);
        let pending = self.tl_pending.is_some();
        let fps = self.engine.graph.fps;
        let (range_now, in_out, frame_now) = (self.tl_range, self.engine.graph.in_out, self.engine.graph.frame);
        let scene_now = self.graph_path.clone();
        let Some(run) = self.launch.capture.as_mut() else { return };
        if run.stepper.ended() {
            return;
        }
        let view = run.view.take();
        let ready = open && run.size == size && size[0] > 0 && size[1] > 0;
        run.size = size;
        run.scale = ppp;
        // another scene opened, or another tab shown, mid-capture: its frames are not this one's
        if run.scene.as_ref().is_some_and(|s| *s != scene_now) {
            run.stepper.fail("another scene was opened during the capture".into());
        }
        if open && run.stepper.waiting_open() {
            run.scene = Some(scene_now.clone());
            run.start(in_out.or(range_now).unwrap_or((frame_now, frame_now)), crate::STARTUP_ERROR.get().map(String::as_str));
        }
        // during the capture the timeline reads the rate the images are meant for
        let rate = run.args.fps.unwrap_or_else(|| fps_fraction(fps));
        self.timeline.rate_override = Some(rate.0 as f32 / rate.1 as f32);
        // playing, as far as the interface shows (the frames come from the capture)
        if self.timeline.playing == 0 && range_now.is_some() && !run.stepper.waiting_open() {
            self.timeline.play(1);
        }
        ctx.request_repaint();
        let complete = !busy && !pending && view.is_some_and(|(f, ok)| ok && f == shown);
        match run.stepper.pass(run.now(), ready, shown, complete) {
            Action::Wait => {}
            Action::Shoot(id) => {
                crate::trace(&format!("capture: frame {shown} complete, screenshot {id} asked"));
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::new(Shot(id))));
            }
            end => self.capture_end(end),
        }
    }

    /// The capture's end (Finished or Failed): its description written, playback stopped, and
    /// with --exit the program quits (code 1 when it stopped).
    fn capture_end(&mut self, end: Action) {
        let fps = self.engine.graph.fps;
        let scene = self.graph_path.clone();
        let Some(run) = self.launch.capture.as_mut() else { return };
        let (n, dir, exit) = (run.stepper.written().len(), run.args.dir.display().to_string(), run.args.exit);
        let (message, code) = match end {
            Action::Failed(why) => {
                adam_core::session_log::line("capture", &format!("stopped: {why}"));
                note!("capture stopped: {why}");
                (fill(t("Capture stopped: {}"), &[&why]), 1)
            }
            _ => {
                adam_core::session_log::line("capture", &format!("{n} frames written to {dir}"));
                (fill(t("Capture finished: {} frames in {}"), &[&n, &dir]), 0)
            }
        };
        let _ = run.write_manifest(fps, scene.as_deref());
        self.timeline.play(0);
        self.timeline.rate_override = None;
        if exit {
            self.capture_quit(code);
        }
        self.message = message;
    }

    /// The window closed before the last frame: the capture said stopped in capture.json and the
    /// log. True when the program must then end with code 1 (--exit).
    pub(crate) fn capture_interrupted(&mut self) -> bool {
        if !self.capturing() {
            return false;
        }
        let (fps, scene) = (self.engine.graph.fps, self.graph_path.clone());
        let Some(run) = self.launch.capture.as_mut() else { return false };
        let why = "the window was closed before the last frame";
        run.stepper.fail(why.into());
        adam_core::session_log::line("capture", &format!("stopped: {why}"));
        let _ = run.write_manifest(fps, scene.as_deref());
        run.args.exit
    }

    /// --exit: the end of a proper quit (plug-in hosts, render jobs), without the save question
    /// (the capture changed nothing) nor the layout written back.
    fn capture_quit(&mut self, code: i32) -> ! {
        self.render_queue.leave();
        adam_ofx::client::shutdown();
        std::process::exit(code)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &[&str]) -> Vec<String> {
        s.iter().map(|a| a.to_string()).collect()
    }

    /// An image that cannot be put in place leaves nothing beside it (no truncated frame for a
    /// sequence pattern to pick up); one that can is whole.
    #[test]
    fn an_image_is_written_whole_or_not_at_all() {
        let dir = std::env::temp_dir().join(format!("adam_capture_png_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("capture.0002.png").join("kept")).unwrap();
        let img = egui::ColorImage::new([4, 3], vec![egui::Color32::from_rgb(10, 20, 30); 12]);
        write_png(&dir.join("capture.0001.png"), &img, false).unwrap();
        assert!(std::fs::metadata(dir.join("capture.0001.png")).unwrap().len() > 0);
        // a folder in the way: an error, the folder kept, no .part left
        assert!(write_png(&dir.join("capture.0002.png"), &img, false).is_err());
        assert!(dir.join("capture.0002.png").join("kept").is_dir());
        let left: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name().to_string_lossy().to_string()).filter(|n| n.ends_with(".part")).collect();
        assert!(left.is_empty(), "{left:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_scene_alone_opens_as_before() {
        let l = parse(&args(&["shot.adam"])).unwrap();
        assert_eq!(l.rest, args(&["shot.adam"]));
        assert!(!l.play && l.capture.is_none() && l.home.is_none() && !l.help);
        assert_eq!(parse(&args(&[])).unwrap(), Launch::default());
        assert_eq!(parse(&args(&["--synthetic", "64x32"])).unwrap().rest, args(&["--synthetic", "64x32"]));
    }

    #[test]
    fn open_is_the_scene_given_alone() {
        assert_eq!(parse(&args(&["--open", "a.adam", "--play"])).unwrap().rest, args(&["a.adam"]));
        assert!(parse(&args(&["--play"])).unwrap().play);
        assert_eq!(parse(&args(&["--background", "a.adam"])).unwrap().rest, args(&["a.adam"]));
        assert!(parse(&args(&["--open", "a.adam", "b.adam"])).is_err());
        assert!(parse(&args(&["--open"])).is_err());
    }

    #[test]
    fn a_paused_frame_accepts_a_file_and_waits_for_its_timeline_once() {
        let mut launch = parse(&args(&["--home", "H", "--background", "--open", "shot.adam", "--frame", "1042"])).unwrap();
        assert_eq!(launch.rest, args(&["shot.adam"]));
        assert!(!launch.play && launch.capture.is_none());
        assert_eq!(take_initial_frame(&mut launch.frame, false, Some((1, 10))), None);
        assert_eq!(take_initial_frame(&mut launch.frame, true, Some((1001, 1100))), Some(1042));
        assert_eq!(take_initial_frame(&mut launch.frame, true, Some((1001, 1100))), None);
        for (requested, expected) in [("-37", -10), ("-2", -2), ("0", 0), ("50", 20)] {
            let mut l = parse(&args(&["--frame", requested, "shot.adam"])).unwrap();
            assert_eq!(take_initial_frame(&mut l.frame, true, Some((-10, 20))), Some(expected));
        }
        let mut still = parse(&args(&["still.exr", "--frame", "2"])).unwrap();
        assert_eq!(take_initial_frame(&mut still.frame, true, None), None);
        assert_eq!(take_initial_frame(&mut still.frame, true, Some((1, 10))), None);
    }

    #[test]
    fn a_paused_frame_rejects_ambiguous_or_invalid_requests() {
        assert!(help_text().contains("--frame <n>"));
        for bad in [
            &["--frame", "1"][..],
            &["shot.adam", "--frame"],
            &["shot.adam", "--frame", "2.5"],
            &["shot.adam", "--frame", "2147483648"],
            &["shot.adam", "--frame", "1", "--frame", "2"],
            &["--play", "--frame", "1", "shot.adam"],
            &["--frame", "1", "shot.adam", "--capture", "out"],
            &["--frame", "1", "a.adam", "b.adam"],
        ] {
            assert!(parse(&args(bad)).is_err(), "{bad:?}");
        }
        let call = args(&["--call", "example", "--frame", "-3"]);
        assert_eq!(parse(&call).unwrap().rest, call);
    }

    #[test]
    fn a_capture_takes_its_folder_rate_frames_and_exit() {
        let l = parse(&args(&["--home", "H", "--open", "s.adam", "--capture", "out", "--fps", "25", "--frames", "1001-1010", "--exit"])).unwrap();
        assert_eq!(l.home, Some(PathBuf::from("H")));
        assert_eq!(l.rest, args(&["s.adam"]));
        assert_eq!(
            l.capture,
            Some(CaptureArgs { dir: PathBuf::from("out"), fps: Some((25, 1)), frames: Some((1001, 1010)), frame_timeout_secs: None, exit: true })
        );
        // defaults: the scene's rate and range, the window stays
        let c = parse(&args(&["s.adam", "--capture", "out"])).unwrap().capture.unwrap();
        assert_eq!((c.fps, c.frames, c.exit), (None, None, false));
        // their options need it
        for bad in [&["--fps", "25"][..], &["--frames", "1-2"], &["--exit"], &["--capture"]] {
            assert!(parse(&args(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn a_frame_timeout_needs_a_capture_and_bounded_whole_seconds() {
        let flag = "--capture-frame-timeout";
        assert!(help_text().contains(flag));
        assert!(parse(&args(&[flag, "1800"])).is_err());
        assert!(parse(&args(&["--capture", "out", flag])).is_err());
        for bad in ["", "0", "-1", "1.5", "NaN", "inf", "86401", "4294967296", "--exit"] {
            assert!(parse(&args(&["--capture", "out", flag, bad])).is_err(), "{bad:?}");
        }
        for (value, seconds) in [("1", 1), ("600", 600), ("86400", 86400)] {
            let l = parse(&args(&[flag, value, "--capture", "out"])).unwrap();
            assert_eq!(l.capture.unwrap().frame_timeout_secs, Some(seconds));
        }
    }

    #[test]
    fn home_also_serves_the_modes_without_a_window() {
        let l = parse(&args(&["--home", "H", "--call", "playback", "{\"play\": 1}"])).unwrap();
        assert_eq!(l.home, Some(PathBuf::from("H")));
        assert_eq!(l.rest, args(&["--call", "playback", "{\"play\": 1}"]));
        // their own arguments are left alone, even ones that look like the window's
        assert_eq!(parse(&args(&["--agent", "s.adam", "x.json", "--play"])).unwrap().rest, args(&["--agent", "s.adam", "x.json", "--play"]));
        assert!(parse(&args(&["--play", "--call", "x"])).is_err());
    }

    #[test]
    fn unknown_options_and_help() {
        assert!(parse(&args(&["--captur", "x"])).is_err());
        assert!(parse(&args(&["--help"])).unwrap().help);
        assert!(parse(&args(&["-h"])).unwrap().help);
        let h = help_text();
        assert!(h.contains("emergency copy"));
        for opt in [
            "--open",
            "--home",
            "--background",
            "GEAR_BACKGROUND=1",
            "--play",
            "--capture",
            "--fps",
            "--frames",
            "--exit",
            "Scene.backup.<session>.gcomp",
        ] {
            assert!(h.contains(opt), "{opt}");
        }
    }

    #[test]
    fn rates_are_exact_fractions() {
        assert_eq!(parse_fps("25"), Ok((25, 1)));
        assert_eq!(parse_fps("23.976"), Ok((24000, 1001)));
        assert_eq!(parse_fps("29.97"), Ok((30000, 1001)));
        assert_eq!(parse_fps("59.94"), Ok((60000, 1001)));
        assert_eq!(parse_fps("24000/1001"), Ok((24000, 1001)));
        assert_eq!(parse_fps("50/2"), Ok((25, 1)));
        assert_eq!(parse_fps("12.5"), Ok((25, 2)));
        assert_eq!(parse_fps("24.0"), Ok((24, 1)));
        for bad in ["0", "-25", "x", "25/0", "1e3", "", "nan", "2000"] {
            assert!(parse_fps(bad).is_err(), "{bad}");
        }
        assert_eq!(fps_fraction(25.0), (25, 1));
        assert_eq!(fps_fraction(23.976), (24000, 1001));
        assert_eq!(fps_fraction(0.0), (25, 1));
    }

    #[test]
    fn frame_ranges_with_negative_frames() {
        assert_eq!(parse_frames("1001-1100"), Ok((1001, 1100)));
        assert_eq!(parse_frames("-10-20"), Ok((-10, 20)));
        assert_eq!(parse_frames("-20--10"), Ok((-20, -10)));
        assert_eq!(parse_frames("7"), Ok((7, 7)));
        assert_eq!(parse_frames("-3"), Ok((-3, -3)));
        for bad in ["10-1", "a-b", "", "1-", "-"] {
            assert!(parse_frames(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn file_names_carry_the_media_frame() {
        assert_eq!(frame_file(1001), "capture.1001.png");
        assert_eq!(frame_file(7), "capture.0007.png");
        assert_eq!(frame_file(0), "capture.0000.png");
        assert_eq!(frame_file(-3), "capture.-0003.png");
        assert_eq!(frame_file(123456), "capture.123456.png");
        assert_eq!(frame_file(-12345), "capture.-12345.png");
        assert_eq!(frame_file(i32::MIN), "capture.-2147483648.png");
        // in a listing, a sequence's names sort by frame
        let mut names: Vec<String> = (995..1005).map(frame_file).collect();
        let sorted = names.clone();
        names.sort();
        assert_eq!(names, sorted);
    }

    #[test]
    fn the_description_of_a_capture() {
        let frames = [1001, 1002, 1003];
        let v = manifest(&Manifest { fps: (25, 1), window: [1920, 1080], scale_factor: 1.25, range: (1001, 1003), frames: &frames, scene: Some(Path::new("shot.adam")), error: None });
        assert_eq!(v["version"], 1);
        assert_eq!(v["tool"], "gear-comp");
        assert_eq!(v["app"]["version"], env!("CARGO_PKG_VERSION"));
        assert!(v["app"]["commit"].as_str().is_some_and(|c| !c.is_empty()));
        assert_eq!(v["fps"], json!([25, 1]));
        assert_eq!(v["window"], json!({"width": 1920, "height": 1080, "scale_factor": 1.25}));
        assert_eq!(v["range"], json!([1001, 1003]));
        assert_eq!(v["frames"], json!([1001, 1002, 1003]));
        assert_eq!(v["color"], "srgb-8bit-ui");
        assert_eq!(v["complete"], true);
        assert!(v.get("error").is_none());
        // stopped half-way: says so, and why
        let v = manifest(&Manifest { fps: (24000, 1001), window: [800, 600], scale_factor: 1.0, range: (1, 10), frames: &[1, 2], scene: None, error: Some("frame 3 was not complete") });
        assert_eq!(v["complete"], false);
        assert_eq!(v["error"], "frame 3 was not complete");
        assert_eq!(v["fps"], json!([24000, 1001]));
    }

    /// A stepper whose scene is open.
    fn open_stepper(first: i32, last: i32) -> Stepper {
        let mut s = Stepper::new(first, last);
        s.opened(first, last);
        s
    }

    /// Settles the stepper: ready for SETTLE_SECS. Returns the time reached.
    fn settled(s: &mut Stepper) -> f64 {
        let first = s.range().0;
        let mut now = 0.0;
        while matches!(s.state, State::Settle { .. }) {
            assert_eq!(s.pass(now, true, first, false), Action::Wait);
            now += 0.1;
        }
        now
    }

    #[test]
    fn nothing_is_captured_before_the_window_settles() {
        let mut s = open_stepper(1, 3);
        assert_eq!(s.wanted(), Some(1));
        // complete but not ready (the splash, the window growing): no shot, and the wait starts over
        for k in 0..30 {
            assert_eq!(s.pass(k as f64, false, 1, true), Action::Wait);
        }
        assert_eq!(s.pass(30.0, true, 1, true), Action::Wait);
        assert_eq!(s.pass(30.5, true, 1, true), Action::Wait);
        assert_eq!(s.pass(30.6, false, 1, true), Action::Wait);
        assert_eq!(s.pass(31.2, true, 1, true), Action::Wait);
        assert!(matches!(s.state, State::Settle { .. }));
        assert_eq!(s.pass(32.3, true, 1, true), Action::Wait);
        assert!(matches!(s.pass(32.4, true, 1, true), Action::Shoot(_)));
    }

    #[test]
    fn a_frame_is_never_left_while_incomplete() {
        let mut s = open_stepper(10, 12);
        let mut now = settled(&mut s);
        // incomplete, or another frame on screen: no shot, the frame stays asked for
        for _ in 0..100 {
            assert_eq!(s.pass(now, true, 10, false), Action::Wait);
            assert_eq!(s.pass(now, true, 9, true), Action::Wait);
            assert_eq!(s.wanted(), Some(10));
            now += 0.5;
        }
        let Action::Shoot(id) = s.pass(now, true, 10, true) else { panic!() };
        // the frame stops being complete before its image arrives: the image is not kept
        assert_eq!(s.pass(now + 0.01, true, 10, false), Action::Wait);
        assert_eq!(s.accept(id), None);
        assert_eq!(s.wanted(), Some(10));
        assert!(s.written().is_empty());
        // asked again once complete, with a new mark; the old image arriving late is ignored
        let Action::Shoot(id2) = s.pass(now + 0.02, true, 10, true) else { panic!() };
        assert_ne!(id, id2);
        assert_eq!(s.accept(id), None);
        assert_eq!(s.accept(id2), Some(10));
    }

    #[test]
    fn every_frame_is_captured_once_in_order_then_it_ends() {
        let mut s = open_stepper(1001, 1010);
        let mut now = settled(&mut s);
        let mut shown = 1001;
        let mut slow = 0;
        let mut finished = 0;
        for _ in 0..10_000 {
            now += 0.01;
            // the window follows the frame asked for, each one taking a few passes to compute
            if let Some(w) = s.wanted() {
                if w != shown {
                    shown = w;
                    slow = 3 + (w % 4);
                }
            }
            let complete = slow == 0;
            slow = slow.saturating_sub(1);
            match s.pass(now, true, shown, complete) {
                Action::Shoot(id) => {
                    // the image arrives a pass later; another screenshot of the window too
                    assert_eq!(s.pass(now + 0.005, true, shown, true), Action::Wait);
                    assert_eq!(s.accept(id + 1000), None);
                    let f = s.accept(id).expect("the shot asked for");
                    assert_eq!(f, shown);
                    s.wrote(f, now);
                }
                Action::Finished => finished += 1,
                Action::Failed(w) => panic!("{w}"),
                Action::Wait => {}
            }
        }
        assert_eq!(s.written(), &(1001..=1010).collect::<Vec<_>>()[..]);
        assert_eq!(finished, 1, "said once");
        assert!(s.is_over());
        assert_eq!(s.wanted(), None);
    }

    #[test]
    fn a_lost_screenshot_is_asked_for_again() {
        let mut s = open_stepper(5, 5);
        let now = settled(&mut s);
        let Action::Shoot(id) = s.pass(now, true, 5, true) else { panic!() };
        assert_eq!(s.pass(now + 1.0, true, 5, true), Action::Wait);
        assert_eq!(s.pass(now + SHOT_RETRY_SECS + 0.1, true, 5, true), Action::Wait);
        let Action::Shoot(id2) = s.pass(now + SHOT_RETRY_SECS + 0.2, true, 5, true) else { panic!() };
        assert_eq!(s.accept(id), None);
        assert_eq!(s.accept(id2), Some(5));
        s.wrote(5, now + 6.0);
        assert_eq!(s.pass(now + 6.1, true, 5, true), Action::Finished);
        assert_eq!(s.pass(now + 6.2, true, 5, true), Action::Wait);
        assert_eq!(s.written(), &[5]);
    }

    #[test]
    fn a_frame_that_never_completes_stops_the_capture() {
        let mut s = open_stepper(1, 2);
        let now = settled(&mut s);
        assert_eq!(s.pass(now, true, 1, false), Action::Wait);
        let a = s.pass(now + FRAME_TIMEOUT_SECS + 1.0, true, 1, false);
        assert_eq!(a, Action::Failed("frame 1 was not complete after 600 s".into()));
        assert_eq!(s.pass(now + FRAME_TIMEOUT_SECS + 2.0, true, 1, true), Action::Wait);
        assert!(s.is_over() && s.written().is_empty() && s.wanted().is_none());
    }

    fn timed_stepper(seconds: &str) -> Stepper {
        let launch = parse(&args(&["--capture", "out", "--capture-frame-timeout", seconds, "--exit"])).unwrap();
        Live::new(&launch).capture.unwrap().stepper
    }

    #[test]
    fn a_longer_wait_requires_a_complete_frame_and_resets_only_after_writing_it() {
        let mut s = timed_stepper("1200");
        s.opened(1, 2);
        let t = settled(&mut s);
        assert_eq!(s.watch(t + 601.0, true), Action::Wait);
        assert_eq!(s.pass(t + 602.0, true, 1, false), Action::Wait);
        assert_eq!(s.pass(t + 603.0, false, 1, true), Action::Wait);
        assert_eq!(s.pass(t + 604.0, true, 2, true), Action::Wait);
        let Action::Shoot(id) = s.pass(t + 605.0, true, 1, true) else { panic!() };
        assert_eq!(s.accept(id), Some(1));
        let next = t + 606.0;
        s.wrote(1, next);

        // Frame 2 has a fresh wait, shared with the screenshot and its retries.
        let Action::Shoot(old) = s.pass(next + 1190.0, true, 2, true) else { panic!() };
        assert_eq!(s.pass(next + 1196.0, true, 2, true), Action::Wait);
        assert_eq!(s.accept(old), None);
        assert!(matches!(s.pass(next + 1197.0, true, 2, true), Action::Shoot(_)));
        assert_eq!(s.watch(next + 1201.0, true), Action::Failed("frame 2 was not complete after 1200 s".into()));
        assert_eq!(s.written(), &[1]);
    }

    #[test]
    fn a_long_frame_wait_keeps_the_other_window_limits() {
        let mut s = timed_stepper("86400");
        assert_eq!(s.watch(0.0, true), Action::Wait);
        assert!(matches!(s.clone().watch(OPEN_TIMEOUT_SECS + 1.0, true), Action::Failed(w) if w.contains("not open")));
        s.opened(1, 1);
        assert_eq!(s.pass(0.0, false, 1, false), Action::Wait);
        assert!(matches!(s.clone().watch(SETTLE_TIMEOUT_SECS + 1.0, true), Action::Failed(w) if w.contains("not ready")));
        assert_eq!(s.watch(0.0, false), Action::Wait);
        assert!(matches!(s.watch(HIDDEN_TIMEOUT_SECS + 1.0, false), Action::Failed(w) if w.contains("hidden")));
    }

    #[test]
    fn a_short_frame_wait_counts_only_visible_time_after_opening_and_settling() {
        let mut s = timed_stepper("1");
        assert_eq!(s.watch(0.0, true), Action::Wait);
        assert_eq!(s.watch(2.0, true), Action::Wait);
        s.opened(3, 3);
        assert_eq!(s.pass(3.0, false, 3, false), Action::Wait);
        assert_eq!(s.pass(5.0, true, 3, false), Action::Wait);
        assert_eq!(s.pass(6.0, true, 3, false), Action::Wait);
        assert_eq!(s.watch(6.5, false), Action::Wait);
        assert_eq!(s.watch(16.5, true), Action::Wait);
        assert_eq!(s.pass(17.0, true, 3, false), Action::Wait);
        assert_eq!(s.pass(17.1, true, 3, true), Action::Failed("frame 3 was not complete after 1 s".into()));
        assert!(s.written().is_empty());
    }

    #[test]
    fn a_write_that_fails_stops_the_capture() {
        let mut s = open_stepper(1, 3);
        let now = settled(&mut s);
        let Action::Shoot(id) = s.pass(now, true, 1, true) else { panic!() };
        assert_eq!(s.accept(id), Some(1));
        s.fail("disk full".into());
        assert_eq!(s.pass(now + 0.1, true, 1, true), Action::Failed("disk full".into()));
        assert!(s.written().is_empty());
    }

    #[test]
    fn nothing_is_asked_for_while_the_scene_opens_and_a_scene_that_never_opens_stops_it() {
        let mut s = Stepper::new(0, 0);
        assert!(s.waiting_open());
        assert_eq!(s.wanted(), None);
        assert_eq!(s.watch(0.0, true), Action::Wait);
        assert_eq!(s.pass(1.0, false, 0, false), Action::Wait);
        let a = s.watch(OPEN_TIMEOUT_SECS + 1.0, true);
        assert!(matches!(&a, Action::Failed(w) if w.contains("not open")), "{a:?}");
        assert_eq!(s.watch(OPEN_TIMEOUT_SECS + 2.0, true), Action::Wait, "said once");
        // opened in time: the range is the scene's
        let mut s = Stepper::new(0, 0);
        s.opened(1001, 1010);
        assert_eq!((s.range(), s.wanted()), ((1001, 1010), Some(1001)));
    }

    #[test]
    fn a_window_that_never_settles_stops_the_capture() {
        let mut s = open_stepper(1, 2);
        for k in 0..=(SETTLE_TIMEOUT_SECS as usize) {
            // ready one pass, then not (the window keeps changing size)
            assert_eq!(s.pass(k as f64, k % 2 == 0, 1, true), Action::Wait);
        }
        let a = s.pass(SETTLE_TIMEOUT_SECS + 1.5, false, 1, true);
        assert!(matches!(&a, Action::Failed(w) if w.contains("not ready")), "{a:?}");
    }

    #[test]
    fn a_hidden_window_pauses_the_frame_clock() {
        let mut s = open_stepper(1, 2);
        let t = settled(&mut s);
        assert_eq!(s.pass(t, true, 1, false), Action::Wait);
        // minimised for most of the frame timeout, nothing drawn: only the logic runs
        assert_eq!(s.watch(t + 10.0, false), Action::Wait);
        assert!(s.hidden());
        assert_eq!(s.watch(t + FRAME_TIMEOUT_SECS - 1.0, false), Action::Wait);
        // shown again: the frame did not fail at once, its wait goes on from where it was
        let back = t + FRAME_TIMEOUT_SECS + 100.0;
        assert_eq!(s.watch(back, true), Action::Wait);
        assert!(!s.hidden());
        assert_eq!(s.pass(back + 1.0, true, 1, false), Action::Wait);
        assert_eq!(s.wanted(), Some(1));
        // about 10 s of visible time used: the timeout comes that much before the full span
        assert_eq!(s.pass(back + FRAME_TIMEOUT_SECS - 20.0, true, 1, false), Action::Wait);
        assert!(matches!(s.pass(back + FRAME_TIMEOUT_SECS, true, 1, false), Action::Failed(_)));
    }

    #[test]
    fn a_window_hidden_too_long_stops_the_capture_from_the_logic_alone() {
        let mut s = open_stepper(1, 2);
        let t = settled(&mut s);
        assert_eq!(s.watch(t, false), Action::Wait);
        let a = s.watch(t + HIDDEN_TIMEOUT_SECS + 1.0, false);
        assert!(matches!(&a, Action::Failed(w) if w.contains("hidden")), "{a:?}");
        assert!(s.is_over());
        // the same while the scene is still opening
        let mut s = Stepper::new(0, 0);
        assert_eq!(s.watch(0.0, false), Action::Wait);
        assert!(matches!(s.watch(HIDDEN_TIMEOUT_SECS + 1.0, false), Action::Failed(_)));
    }

    #[test]
    fn a_lost_device_ends_a_hidden_capture_before_the_scene_opens() {
        let d = std::env::temp_dir().join(format!("adam_capture_lost_open_{}", std::process::id()));
        assert!(!d.exists());
        let mut run = Run::new(CaptureArgs { dir: d.clone(), frames: Some((12, 14)), exit: true, ..Default::default() });
        assert_eq!(run.stepper.watch(0.0, false), Action::Wait);
        let why = "GPU device lost: driver error";
        assert_eq!(run.stepper.device_lost(why.into()), Action::Failed(why.into()));
        assert!(run.stepper.ended());
        assert_eq!(run.stepper.watch(HIDDEN_TIMEOUT_SECS + 1.0, false), Action::Wait);
        run.write_manifest(24.0, None).unwrap();
        let v: Value = serde_json::from_slice(&std::fs::read(d.join("capture.json")).unwrap()).unwrap();
        assert_eq!(v["complete"], false);
        assert_eq!(v["error"], why);
        assert_eq!(v["range"], json!([12, 14]));
        assert_eq!(v["frames"], json!([]));
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn a_loss_during_startup_leaves_an_existing_capture_untouched() {
        let d = std::env::temp_dir().join(format!("adam_capture_lost_earlier_{}", std::process::id()));
        std::fs::create_dir(&d).unwrap();
        let earlier = d.join("capture.json");
        std::fs::write(&earlier, b"earlier capture").unwrap();
        let mut run = Run::new(CaptureArgs { dir: d.clone(), ..Default::default() });
        assert!(matches!(run.stepper.device_lost("driver error".into()), Action::Failed(_)));
        run.write_manifest(24.0, None).unwrap();
        assert_eq!(std::fs::read(earlier).unwrap(), b"earlier capture");
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn a_lost_device_keeps_written_frames_and_rejects_late_screenshots() {
        let d = std::env::temp_dir().join(format!("adam_capture_lost_mid_{}", std::process::id()));
        assert!(!d.exists());
        let mut run = Run::new(CaptureArgs { dir: d.clone(), ..Default::default() });
        run.start((3, 5), None);
        let t = settled(&mut run.stepper);
        let Action::Shoot(first) = run.stepper.pass(t, true, 3, true) else { panic!() };
        assert_eq!(run.stepper.accept(first), Some(3));
        run.stepper.wrote(3, t);
        run.write_manifest(24.0, None).unwrap();
        let Action::Shoot(second) = run.stepper.pass(t + 0.1, true, 4, true) else { panic!() };
        let why = "GPU device lost: reset";
        assert_eq!(run.stepper.device_lost(why.into()), Action::Failed(why.into()));
        assert_eq!(run.stepper.accept(second), None);
        assert_eq!(run.stepper.device_lost("second report".into()), Action::Wait);
        run.write_manifest(24.0, None).unwrap();
        let v: Value = serde_json::from_slice(&std::fs::read(d.join("capture.json")).unwrap()).unwrap();
        assert_eq!(v["complete"], false);
        assert_eq!(v["frames"], json!([3]));
        assert_eq!(v["error"], why);
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn a_late_loss_does_not_replace_a_terminal_result() {
        let mut finished = open_stepper(1, 1);
        finished.wrote(1, 0.0);
        assert_eq!(finished.device_lost("late".into()), Action::Finished);
        assert_eq!(finished.device_lost("later".into()), Action::Wait);
        let mut failed = open_stepper(1, 1);
        failed.fail("disk full".into());
        assert_eq!(failed.device_lost("late".into()), Action::Failed("disk full".into()));
    }

    #[test]
    fn a_file_that_could_not_be_opened_fails_the_capture() {
        assert_eq!(open_failure(None), None);
        let why = open_failure(Some("shot.adam could not be opened: the file does not exist")).unwrap();
        assert!(why.contains("the file does not exist"), "{why}");
        let d = std::env::temp_dir().join(format!("adam_capture_open_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let mut run = Run::new(CaptureArgs { dir: d.clone(), exit: true, ..Default::default() });
        run.start((1, 1), Some("shot.adam could not be opened: the file does not exist"));
        assert!(matches!(run.stepper.pass(0.0, true, 1, true), Action::Failed(_)));
        assert_eq!(run.stepper.wanted(), None);
        // the description says so: not complete, and why
        run.write_manifest(25.0, None).unwrap();
        let v: Value = serde_json::from_str(&std::fs::read_to_string(d.join("capture.json")).unwrap()).unwrap();
        assert_eq!(v["complete"], false);
        assert!(v["error"].as_str().unwrap().contains("could not be opened"));
        assert_eq!(v["frames"], json!([]));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_refused_capture_leaves_the_earlier_one_whole() {
        let d = std::env::temp_dir().join(format!("adam_capture_refused_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let earlier = r#"{"version": 1, "frames": [1, 2, 3]}"#;
        std::fs::write(d.join("capture.json"), earlier).unwrap();
        std::fs::write(d.join(frame_file(1)), b"png").unwrap();
        let mut run = Run::new(CaptureArgs { dir: d.clone(), ..Default::default() });
        run.start((1, 3), None);
        assert!(matches!(run.stepper.pass(0.0, true, 1, true), Action::Failed(w) if w.contains("already holds")));
        run.write_manifest(25.0, None).unwrap();
        assert_eq!(std::fs::read_to_string(d.join("capture.json")).unwrap(), earlier);
        assert_eq!(std::fs::read(d.join(frame_file(1))).unwrap(), b"png");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_end_is_said_once_by_whichever_comes_first() {
        // the last image written: the logic says the end, then nothing more
        let mut s = open_stepper(7, 7);
        let t = settled(&mut s);
        let Action::Shoot(id) = s.pass(t, true, 7, true) else { panic!() };
        assert_eq!(s.accept(id), Some(7));
        s.wrote(7, t);
        assert!(s.is_over() && !s.ended());
        assert_eq!(s.watch(t + 0.1, true), Action::Finished);
        assert!(s.ended());
        assert_eq!(s.pass(t + 0.2, true, 7, true), Action::Wait);
        assert_eq!(s.watch(t + 0.3, false), Action::Wait);
        // a failure, the same (the window hidden: only the logic runs)
        let mut s = open_stepper(1, 2);
        s.fail("disk full".into());
        assert_eq!(s.watch(0.0, false), Action::Failed("disk full".into()));
        assert!(s.ended());
    }

    #[test]
    fn a_capture_folder_holding_one_is_refused() {
        let d = std::env::temp_dir().join(format!("adam_capture_holds_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        assert!(!holds_capture(&d).unwrap());
        std::fs::write(d.join("notes.txt"), b"").unwrap();
        assert!(!holds_capture(&d).unwrap());
        std::fs::write(d.join(frame_file(1)), b"").unwrap();
        assert!(holds_capture(&d).unwrap());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_png_is_the_window_without_alpha() {
        let d = std::env::temp_dir().join(format!("adam_capture_rgb_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let img = egui::ColorImage::new([3, 2], vec![egui::Color32::from_rgb(10, 20, 30); 6]);
        let p = d.join(frame_file(-3));
        write_png(&p, &img, false).unwrap();
        let dec = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(&p).unwrap()));
        let mut r = dec.read_info().unwrap();
        let mut buf = vec![0; r.output_buffer_size().unwrap()];
        let info = r.next_frame(&mut buf).unwrap();
        assert_eq!((info.width, info.height, info.color_type, info.bit_depth), (3, 2, png::ColorType::Rgb, png::BitDepth::Eight));
        assert_eq!(&buf[..3], &[10, 20, 30]);
        let _ = std::fs::remove_dir_all(&d);
    }
}
