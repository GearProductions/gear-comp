//! Timeline under the viewer, in the style of editing software: timecode, transport, frame rate,
//! ruler with playhead, in / out points and cache bar.
//! Shortcuts (mouse over the viewer or the timeline): Space play / pause, J reverse,
//! K stop, L forward, ← / → frame by frame, Shift+← / → a skip of several frames (the viewer
//! settings' count), Ctrl+← / → half-way to the in / out point, Home / End, I / O in / out,
//! Alt+I / Alt+O clear the in / the out point only, Alt+X clears both,
//! Alt+Shift+← / → / Home the previous / next / first frame a Matte's model doubts.
//! The rail shows the whole range or a zoomed part of it: the wheel or a middle-button drag
//! zooms, Shift+wheel slides it, a middle or right click goes from one to the other.

use crate::i18n::{fill, t};
use crate::shortcuts::{self as keys, Act};
use eframe::egui::{self, Color32, Pos2, Rect, Sense, Stroke, Vec2};
use std::time::Instant;

pub const FPS_CHOICES: [f32; 13] = [23.976, 24.0, 25.0, 29.97, 30.0, 48.0, 50.0, 59.94, 60.0, 96.0, 100.0, 119.88, 120.0];
pub const HEIGHT: f32 = 40.0;

pub struct Timeline {
    /// 0 stopped, 1 forward, -1 reverse.
    pub playing: i8,
    pub loop_on: bool,
    /// The next frame is not decoded yet: playback waits.
    pub buffering: bool,
    /// Requested frame being loaded (scrub, jump).
    pub loading: bool,
    /// Keyframes of the selected node (diamonds on the ruler).
    pub keys: Vec<f32>,
    /// Frames the selected node has computed (a Matte's mattes) and whether they are doubtful:
    /// a line under the cache bar.
    pub done: Vec<(i32, bool)>,
    /// Animation range, adjustable in the header (without sequence); updated by ui().
    pub anim_range: Option<(i32, i32)>,
    last_step: Instant,
    shown: std::collections::VecDeque<Instant>,
    /// Playback start and frames shown since: the frames late on the project's rate.
    play_t0: Instant,
    shown_total: u32,
    /// The reached rate as displayed: refreshed 4 times a second.
    fps_shown: Option<(Instant, f32)>,
    /// Marks and frame fields in frames (0), seconds (1) or timecode (2); set from the
    /// preferences by the App, saved back when changed here.
    pub units: u8,
    /// The part of the range the rail shows (frames, fractional): None, the whole range.
    pub view: Option<(f32, f32)>,
    /// The last zoomed part, which a middle or right click on the rail brings back.
    pub last_view: Option<(f32, f32)>,
    /// Middle-button drag on the rail: where it started (frame under it) and the part shown then.
    zoom_drag: Option<(f32, (f32, f32))>,
    /// A window capture under way (capture.rs): the rate its images are meant to be played at,
    /// shown as the rate reached (they play back at it, whatever each frame took to compute).
    pub rate_override: Option<f32>,
}

impl Default for Timeline {
    fn default() -> Self {
        Timeline {
            playing: 0,
            loop_on: true,
            buffering: false,
            loading: false,
            keys: Vec::new(),
            done: Vec::new(),
            anim_range: None,
            last_step: Instant::now(),
            shown: Default::default(),
            play_t0: Instant::now(),
            shown_total: 0,
            fps_shown: None,
            units: 0,
            view: None,
            last_view: None,
            zoom_drag: None,
            rate_override: None,
        }
    }
}

fn fps_label(f: f32) -> String {
    if (f - f.round()).abs() < 1e-3 {
        fill(t("{} fps"), &[&format!("{f:.0}")])
    } else {
        fill(t("{} fps"), &[&format!("{f:.3}").trim_end_matches('0').to_string()])
    }
}

/// HH:MM:SS:FF timecode of a frame (integer base closest to the frame rate).
pub fn timecode(frame: i32, fps: f32) -> String {
    let base = fps.round().max(1.0) as i32;
    let f = frame.max(0);
    let (ff, s) = (f % base, f / base);
    format!("{:02}:{:02}:{:02}:{:02}", s / 3600, (s / 60) % 60, s % 60, ff)
}

/// A frame in the chosen units, counted from the range's start for seconds and timecode:
/// "175", "6 s 24", "00:00:06:24".
pub fn frame_text(frame: i32, start: i32, fps: f32, units: u8) -> String {
    let base = fps.round().max(1.0) as i32;
    let rel = (frame - start).max(0);
    match units {
        1 => {
            let (s, ff) = (rel / base, rel % base);
            if ff == 0 { format!("{s} s") } else { format!("{s} s {ff:02}") }
        }
        2 => timecode(rel, fps),
        _ => frame.to_string(),
    }
}

/// The widest text of a frame field in these units (its fixed room).
pub fn frame_text_widest(units: u8) -> &'static str {
    match units {
        1 => "0000 s 00",
        2 => "00:00:00:00",
        _ => "000000",
    }
}

/// The timeline's major step, in frames: the smallest round step whose marks stand `min_px`
/// apart or more (frames: 1, 2, 5, 10, 20, 25, 50, 100…; seconds and timecode: 1, 2, 5, 10,
/// 30 s, 1, 2, 5, 10, 30 min…), with `px_per` pixels per frame.
pub fn major_step(units: u8, fps: f32, px_per: f32, min_px: f32) -> f32 {
    let base = fps.round().max(1.0);
    let steps: Vec<f32> = if units == 0 {
        let mut v = Vec::new();
        let mut m = 1.0;
        while m < 1e7 {
            for k in [1.0, 2.0, 5.0] {
                v.push(k * m);
            }
            v.push(25.0 * m);
            m *= 10.0;
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v
    } else {
        [1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1800.0, 3600.0, 7200.0].iter().map(|s| s * base).collect()
    };
    steps.iter().copied().find(|s| s * px_per >= min_px).unwrap_or(*steps.last().unwrap())
}

/// The frame half-way from `frame` to `target` (Ctrl+← / →: towards the in / out point), a half
/// frame rounded towards the target, so that the playhead always reaches it in the end.
pub fn halfway(frame: i32, target: i32) -> i32 {
    frame + ((target - frame) as f32 / 2.0).round() as i32
}

/// The part of the range `full` shown on the rail after zooming `view` by `factor` (below 1: in)
/// around frame `at`, kept inside the range and at least 4 frames wide; the whole range again
/// (None) once it would show all of it.
pub fn zoom_view(view: Option<(f32, f32)>, full: (i32, i32), at: f32, factor: f32) -> Option<(f32, f32)> {
    let (f0, f1) = (full.0 as f32, full.1 as f32);
    let (v0, v1) = view.unwrap_or((f0, f1));
    let span = ((v1 - v0) * factor).max(4.0);
    if span >= f1 - f0 {
        return None;
    }
    let k = if v1 > v0 { ((at - v0) / (v1 - v0)).clamp(0.0, 1.0) } else { 0.5 };
    let a = (at - span * k).clamp(f0, f1 - span);
    Some((a, a + span))
}

/// `view` slid by `by` frames, kept inside the range.
pub fn slide_view(view: (f32, f32), full: (i32, i32), by: f32) -> (f32, f32) {
    let span = view.1 - view.0;
    let a = (view.0 + by).clamp(full.0 as f32, (full.1 as f32 - span).max(full.0 as f32));
    (a, a + span)
}

impl Timeline {
    /// Frame rate actually displayed (average over the last second).
    pub fn measured_fps(&self) -> f32 {
        if self.shown.len() < 2 {
            return 0.0;
        }
        let dt = self.shown.back().unwrap().duration_since(*self.shown.front().unwrap()).as_secs_f32();
        if dt > 0.0 {
            (self.shown.len() - 1) as f32 / dt
        } else {
            0.0
        }
    }

    /// Rate reached over the last half second (the timeline's display).
    fn recent_fps(&self) -> f32 {
        let Some(&last) = self.shown.back() else { return 0.0 };
        let recent: Vec<&Instant> = self.shown.iter().filter(|t| last.duration_since(**t).as_secs_f32() <= 0.5).collect();
        let dt = recent.first().map_or(0.0, |t| last.duration_since(**t).as_secs_f32());
        if recent.len() < 2 || dt <= 0.0 {
            return self.measured_fps();
        }
        (recent.len() - 1) as f32 / dt
    }

    /// The reached rate shown during playback: averaged over ~0.5 s, refreshed 4 times a second
    /// (GEAR_COMP_TEST_FPS=x forces it, captures of the late colours).
    fn shown_fps(&mut self) -> f32 {
        if let Some(v) = std::env::var("GEAR_COMP_TEST_FPS").ok().and_then(|v| v.parse::<f32>().ok()).or(self.rate_override) {
            return v;
        }
        let now = Instant::now();
        match self.fps_shown {
            Some((at, v)) if now.duration_since(at).as_secs_f32() < 0.25 => v,
            _ => {
                let v = self.recent_fps();
                self.fps_shown = Some((now, v));
                v
            }
        }
    }

    /// Frames playback is behind the project's rate since it started (it waits rather than skip:
    /// each one is a frame not shown on time).
    fn frames_late(&self, fps: f32) -> u32 {
        // a capture shows every frame, none skipped
        if self.rate_override.is_some() {
            return 0;
        }
        let due = (self.play_t0.elapsed().as_secs_f32() * fps).floor() as i64;
        (due - self.shown_total as i64).max(0) as u32
    }

    /// Playback: returns the next frame when its turn has come (without skipping frames: if
    /// computation is slower than the frame rate, playback slows down and the real frame rate is shown).
    pub fn tick(&mut self, frame: i32, range: (i32, i32), fps: f32) -> Option<i32> {
        if self.playing == 0 {
            return None;
        }
        let now = Instant::now();
        let interval = 1.0 / fps.max(1.0);
        if now.duration_since(self.last_step).as_secs_f32() < interval {
            return None;
        }
        // keep the average frame rate: the clock advances by one interval, without accumulating delay
        let late = now.duration_since(self.last_step).as_secs_f32() - interval;
        self.last_step = if late < interval { self.last_step + std::time::Duration::from_secs_f32(interval) } else { now };
        self.shown.push_back(now);
        self.shown_total += 1;
        while self.shown.len() > 2 && now.duration_since(*self.shown.front().unwrap()).as_secs_f32() > 1.0 {
            self.shown.pop_front();
        }
        let (a, b) = range;
        let mut f = frame + self.playing as i32;
        // started outside the range (a frame stepped to past the In / Out points): it enters
        // where the direction meets it, not at its other end
        if self.playing > 0 && f < a {
            f = a;
        } else if self.playing < 0 && f > b {
            f = b;
        } else if f > b {
            if self.loop_on {
                f = a;
            } else {
                self.playing = 0;
                f = b;
            }
        } else if f < a {
            if self.loop_on {
                f = b;
            } else {
                self.playing = 0;
                f = a;
            }
        }
        Some(f)
    }

    /// The requested frame is not ready: retry on the next pass, without falling behind.
    pub fn wait(&mut self) {
        self.last_step = Instant::now() - std::time::Duration::from_secs(1);
        if self.shown.pop_back().is_some() {
            self.shown_total = self.shown_total.saturating_sub(1);
        }
    }

    pub fn play(&mut self, dir: i8) {
        self.playing = dir;
        self.last_step = Instant::now();
        self.shown.clear();
        self.play_t0 = Instant::now();
        self.shown_total = 0;
        self.fps_shown = None;
    }

    /// In / out points (I, O, Alt+X by default; I and O with Shift or not). Read wherever the pointer is, as
    /// long as nothing is being typed (the caller checks): a point set from the node graph or the
    /// properties must work too. Returns true when the range changed.
    pub fn in_out_keys(ctx: &egui::Context, frame: i32, full: (i32, i32), in_out: &mut Option<(i32, i32)>) -> bool {
        let (i_k, o_k, clear) = ctx.input(|i| (keys::pressed(i, Act::InPoint), keys::pressed(i, Act::OutPoint), keys::pressed(i, Act::ClearInOut)));
        let before = *in_out;
        if i_k {
            *in_out = Some((frame, in_out.map_or(full.1, |x| x.1).max(frame)));
        }
        if o_k {
            *in_out = Some((in_out.map_or(full.0, |x| x.0).min(frame), frame));
        }
        if clear {
            *in_out = None;
        }
        *in_out != before
    }

    /// Transport shortcuts; returns the new requested frame. `skip`: the frames Shift+← / →
    /// jump (the viewer settings'), and Shift with the numeric keypad's ← / →.
    pub fn keys(&mut self, ctx: &egui::Context, frame: i32, full: (i32, i32), in_out: &mut Option<(i32, i32)>, skip: i32) -> Option<i32> {
        let (space, j, k, l, left, right, home, end) = ctx.input(|i| {
            let p = |a| keys::pressed(i, a);
            (p(Act::PlayPause), p(Act::PlayBackward), p(Act::Stop), p(Act::PlayForward), p(Act::PrevFrame), p(Act::NextFrame), p(Act::GoToIn), p(Act::GoToOut))
        });
        // Shift+← / →: `skip` frames back / on; Ctrl+← / →: half-way to the in / out point;
        // Alt+I / Alt+O: only the in / only the out point back to the shot's own
        let (skip_back, skip_on, half_in, half_out, clear_in, clear_out) = ctx.input(|i| {
            let p = |a| keys::pressed(i, a);
            (p(Act::SkipBack), p(Act::SkipOn), p(Act::HalfwayIn), p(Act::HalfwayOut), p(Act::ClearIn), p(Act::ClearOut))
        });
        if clear_in || clear_out {
            *in_out = adam_engine::agent::clear_range_end(*in_out, full, clear_in, clear_out);
        }
        // the numeric keypad's ← / → (Num Lock off): one frame back / on, with Shift `skip` frames;
        // read first, since they are ← / → as well
        let nudge = ctx.input(|i| {
            let p = |a| keys::pressed(i, a);
            [(Act::NudgeBack, -1), (Act::NudgeOn, 1), (Act::NudgeSkipBack, -skip.max(1)), (Act::NudgeSkipOn, skip.max(1))].into_iter().find(|(a, _)| p(*a)).map(|(_, n)| n)
        });
        if let Some(n) = nudge {
            self.play(0);
            return Some((frame + n).clamp(full.0, full.1));
        }
        if skip_back || skip_on {
            self.play(0);
            let n = skip.max(1);
            return Some(if skip_back { frame - n } else { frame + n }.clamp(full.0, full.1));
        }
        if half_in || half_out {
            self.play(0);
            let (a, b) = in_out.unwrap_or(full);
            return Some(halfway(frame, if half_in { a } else { b }).clamp(full.0, full.1));
        }
        // Alt + ← / →: previous / next key of the selected node
        let (kp, kn) = ctx.input(|i| (keys::pressed(i, Act::PrevKey), keys::pressed(i, Act::NextKey)));
        if kp || kn {
            if let Some(f) = self.key_near(frame, kp) {
                self.play(0);
                return Some(f);
            }
        }
        // Alt+Shift+← / → / Home: the previous / next / first frame a Matte's model doubts
        let doubt = ctx.input(|i| {
            if keys::pressed(i, Act::FirstDoubt) {
                2
            } else if keys::pressed(i, Act::PrevDoubt) {
                -1
            } else if keys::pressed(i, Act::NextDoubt) {
                1
            } else {
                0
            }
        });
        if doubt != 0 {
            let mut d = self.done.iter().filter(|(_, d)| *d).map(|(f, _)| *f);
            let to = match doubt {
                2 => d.next().filter(|f| *f != frame),
                -1 => d.filter(|f| *f < frame).last(),
                _ => d.find(|f| *f > frame),
            };
            if to.is_some() {
                self.play(0);
                return to;
            }
        }
        let (a, b) = in_out.unwrap_or(full);
        if space {
            if self.playing != 0 {
                self.play(0);
            } else {
                self.play(1);
            }
        }
        if l {
            self.play(1);
        }
        if j {
            self.play(-1);
        }
        if k {
            self.play(0);
        }
        if left {
            self.play(0);
            return Some((frame - 1).max(full.0));
        }
        if right {
            self.play(0);
            return Some((frame + 1).min(full.1));
        }
        if home {
            return Some(a);
        }
        if end {
            return Some(b);
        }
        None
    }

    /// The selected node's key before (`back`) or after `frame`, the closest one.
    fn key_near(&self, frame: i32, back: bool) -> Option<i32> {
        let f = frame as f32;
        let k = self.keys.iter().copied();
        let to = if back { k.filter(|&x| x < f - 0.5).max_by(|a, b| a.total_cmp(b)) } else { k.filter(|&x| x > f + 0.5).min_by(|a, b| a.total_cmp(b)) };
        to.map(|x| x.round() as i32)
    }

    /// The playback controls (Gear: in the viewer's info bar): the frame (or timecode, a click
    /// switches), start, previous key, previous frame, play / pause in the accent, next frame,
    /// next key, end. Returns the frame to go to.
    pub fn transport(&mut self, ui: &mut egui::Ui, frame: i32, full: (i32, i32), in_out: &Option<(i32, i32)>, fps: f32) -> Option<i32> {
        let pal = crate::gear_theme::look().pal;
        let mut out = None;
        let (a, b) = in_out.unwrap_or(full);
        // the frame in the timeline's units (a click goes to the next ones)
        let shown = frame_text(frame, full.0, fps, self.units);
        // as wide as its widest form: the buttons after it never move (Gear)
        let widest = frame_text_widest(self.units);
        let fw = ui.painter().layout_no_wrap(widest.into(), egui::TextStyle::Monospace.resolve(ui.style()), pal.ink).size().x + 2.0 * ui.spacing().button_padding.x;
        let field = egui::Button::new(egui::RichText::new(shown).monospace().color(pal.ink)).fill(pal.sunken).corner_radius(255).min_size(Vec2::new(fw.max(48.0), 22.0));
        if ui.add(field).on_hover_text(t("Click: frames, seconds or timecode")).clicked() {
            self.units = (self.units + 1) % 3;
        }
        // the clicked button gives back keyboard focus, otherwise Space would retrigger it on top of the shortcut
        let done = |ui: &mut egui::Ui, r: egui::Response| {
            if r.clicked() {
                ui.memory_mut(|m| m.surrender_focus(r.id));
            }
            r.clicked()
        };
        let r = crate::icons::button(ui, "debut", 14.0, t("Go to start (Home)"));
        if done(ui, r) {
            out = Some(a);
        }
        let prev_key = self.key_near(frame, true);
        let r = crate::icons::button_ex(ui, "cle-precedente", 14.0, t("previous key (Alt+←)"), prev_key.is_some(), false);
        if done(ui, r) {
            self.play(0);
            out = prev_key;
        }
        let r = crate::icons::button(ui, "image-precedente", 14.0, t("Previous frame (←)"));
        if done(ui, r) {
            self.play(0);
            out = Some((frame - 1).max(full.0));
        }
        let playing = self.playing != 0;
        let r = crate::icons::button_ex(ui, if playing { "pause" } else { "lecture" }, 14.0, t("Play / pause (Space)"), true, true);
        if done(ui, r) {
            self.play(if playing { 0 } else { 1 });
        }
        let r = crate::icons::button(ui, "image-suivante", 14.0, t("Next frame (→)"));
        if done(ui, r) {
            self.play(0);
            out = Some((frame + 1).min(full.1));
        }
        let next_key = self.key_near(frame, false);
        let r = crate::icons::button_ex(ui, "cle-suivante", 14.0, t("next key (Alt+→)"), next_key.is_some(), false);
        if done(ui, r) {
            self.play(0);
            out = next_key;
        }
        let r = crate::icons::button(ui, "fin", 14.0, t("Go to end (End)"));
        if done(ui, r) {
            out = Some(b);
        }
        out
    }

    /// The timeline on one line (Gear: its own card): the ruler with the played part in the
    /// accent, in / out handles to drag, the cache bar, the selected node's keys; at its right
    /// the frame rate (in `warn` when playback falls behind), the loop when on, and a `⋯` menu.
    /// Returns the frame to go to.
    #[allow(clippy::too_many_arguments)]
    pub fn ruler_line(
        &mut self,
        ui: &mut egui::Ui,
        rect: Rect,
        frame: i32,
        full: (i32, i32),
        in_out: &mut Option<(i32, i32)>,
        fps: &mut f32,
        // 0: on the network, 1: copied locally, 2: decoded in RAM
        cached: &dyn Fn(i32) -> u8,
    ) -> Option<i32> {
        let mut out = None;
        let pal = crate::gear_theme::look().pal;
        // the rail and its marks: a band of 40 px centred in the card (Gear: rail at +10, marks
        // and their labels under it); taller, the major marks run over the whole height
        let band_top = rect.min.y + ((rect.height() - 40.0) * 0.5).max(0.0);
        let track_y = band_top + 12.0;
        let tall = rect.height() > 44.0;
        // right part: units, frame rate, loop, menu, laid out right to left in the middle of the
        // band's height (they stood on the rail's line, at the top: 14 px empty under them, 1
        // above), then the end of the range, left of them, on the rail's line it belongs to
        let right_w = 300.0;
        let mid_y = band_top + 20.0;
        let right = Rect::from_min_max(Pos2::new(rect.max.x - right_w, mid_y - 13.0), Pos2::new(rect.max.x, mid_y + 13.0));
        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(right).layout(egui::Layout::right_to_left(egui::Align::Center)));
        child.spacing_mut().item_spacing.x = 8.0;
        let menu = child.menu_button(egui::RichText::new("    "), |ui| {
            if ui.button(t("Play reverse (J)")).clicked() {
                self.play(-1);
                ui.close();
            }
            ui.checkbox(&mut self.loop_on, t("Loop playback"));
            ui.menu_button(t("Marks"), |ui| {
                for (k, name) in [(0u8, "Frames"), (1, "Seconds"), (2, "Timecode")] {
                    if crate::theme::radio(ui, self.units == k, t(name)).clicked() {
                        self.units = k;
                        ui.close();
                    }
                }
            });
            ui.menu_button(t("Frame rate"), |ui| {
                for f in FPS_CHOICES {
                    if crate::theme::radio(ui, *fps == f, fps_label(f)).clicked() {
                        *fps = f;
                        ui.close();
                    }
                }
            });
            ui.separator();
            if ui.button(t("In here (I)")).clicked() {
                let o = in_out.map_or(full.1, |io| io.1).max(frame);
                *in_out = Some((frame, o));
                ui.close();
            }
            if ui.button(t("Out here (O)")).clicked() {
                let i = in_out.map_or(full.0, |io| io.0).min(frame);
                *in_out = Some((i, frame));
                ui.close();
            }
            if ui.add_enabled(in_out.is_some(), egui::Button::new(t("Clear in (Alt+I)"))).clicked() {
                *in_out = adam_engine::agent::clear_range_end(*in_out, full, true, false);
                ui.close();
            }
            if ui.add_enabled(in_out.is_some(), egui::Button::new(t("Clear out (Alt+O)"))).clicked() {
                *in_out = adam_engine::agent::clear_range_end(*in_out, full, false, true);
                ui.close();
            }
            if ui.add_enabled(in_out.is_some(), egui::Button::new(t("Clear in / out (Alt+X)"))).clicked() {
                *in_out = None;
                ui.close();
            }
            ui.separator();
            // the rail: the whole range or the zoomed part (wheel, middle drag)
            let zoomed = self.view.is_some();
            let label = if zoomed { t("Show the whole range") } else { t("Show the zoomed part") };
            if ui.add_enabled(zoomed || self.last_view.is_some() || in_out.is_some(), egui::Button::new(label)).on_hover_text(t("Middle or right click on the rail. The wheel or a middle drag zooms it, Shift+wheel slides it.")).clicked() {
                if !zoomed && self.last_view.is_none() {
                    self.last_view = in_out.map(|(a, b)| (a as f32, b as f32));
                }
                self.toggle_view();
                ui.close();
            }
        });
        // the Gear `menu` icon (three dots) over the pill
        crate::icons::paint(child.painter(), Rect::from_center_size(menu.response.rect.center(), Vec2::splat(18.0)), "menu", pal.ink, pal.ink);
        // the loop's place is kept when it is off (the frame rate and the end do not move)
        let (r, _) = child.allocate_exact_size(Vec2::new(16.0, 16.0), Sense::hover());
        if self.loop_on {
            crate::icons::paint(child.painter(), r, "boucle", pal.accent, pal.accent);
        }
        // frame rate (Gear board Adam_07): stopped, the project's; playing, the rate reached before
        // it ("● 24.8 / 25 fps"), its point and value green, amber or red against the project's.
        // A fixed room (118, or the widest "100.0 / 119.88 fps"), right-aligned: nothing moves.
        let mono = egui::FontId::monospace(12.0);
        let widest = FPS_CHOICES.iter().map(|f| child.painter().layout_no_wrap(format!("100.0 / {}", fps_label(*f)), mono.clone(), pal.ink).size().x).fold(0.0, f32::max);
        let (r, resp) = child.allocate_exact_size(Vec2::new(118f32.max(widest + 12.0), 16.0), Sense::hover());
        let p = child.painter();
        let at = |w: f32, h: f32, right: f32| egui::pos2(right - w, r.center().y - h * 0.5);
        if self.playing == 0 {
            let g = p.layout_no_wrap(fps_label(*fps), mono.clone(), if self.loading { pal.warn } else { pal.ink });
            p.galley(at(g.size().x, g.size().y, r.right()), g, pal.ink);
            resp.on_hover_text(t("Project frame rate"));
        } else {
            let real = self.shown_fps();
            let k = real / fps.max(1.0);
            let (dot, value) = if k >= 0.98 { (pal.ok, pal.ink) } else if k >= 0.8 { (pal.warn, pal.warn) } else { (pal.error, pal.error) };
            let tail = p.layout_no_wrap(format!(" / {}", fps_label(*fps)), mono.clone(), pal.ink_muted);
            let v = p.layout_no_wrap(format!("{real:.1}"), mono.clone(), value);
            let x_tail = r.right() - tail.size().x;
            let x_v = x_tail - v.size().x;
            p.galley(at(0.0, tail.size().y, x_tail), tail, pal.ink_muted);
            p.galley(at(0.0, v.size().y, x_v), v, value);
            p.circle_filled(egui::pos2(x_v - 7.0, r.center().y), 3.0, dot);
            resp.on_hover_text(fill(t("Real frame rate / project frame rate · frames skipped: {}"), &[&self.frames_late(*fps).to_string()]));
        }
        // the units of the marks: img · s · TC
        let mut units = self.units;
        let opts = [(0u8, "img"), (1, "s"), (2, "TC")];
        child.scope(|ui| {
            ui.spacing_mut().interact_size.y = 22.0;
            if crate::theme::segmented(ui, &mut units, &opts, false) {
                self.units = units;
            }
        })
        .response
        .on_hover_text(t("Marks: frames, seconds or timecode"));
        // the range's ends: a double-click edits them (an animation without sequence)
        let edit_end = |ui: &mut egui::Ui, v: i32, end: bool| -> Option<i32> {
            // in the units (the start always as a frame number), as wide as its widest form
            let units = if end { self.units } else { 0 };
            let mono = egui::TextStyle::Monospace.resolve(ui.style());
            // the end in the room of the widest of all units ("00:00:00:00"): the rail never
            // changes length with the units
            let w = ui.painter().layout_no_wrap(frame_text_widest(if end { 2 } else { 0 }).into(), mono.clone(), pal.ink).size().x;
            let (rr, r) = ui.allocate_exact_size(Vec2::new(w, 16.0), Sense::click());
            let txt = frame_text(v, full.0, *fps, units);
            ui.painter().text(egui::pos2(if end { rr.left() } else { rr.right() }, rr.center().y), if end { egui::Align2::LEFT_CENTER } else { egui::Align2::RIGHT_CENTER }, txt, mono, pal.ink_muted);
            if self.anim_range.is_some() {
                let id = ui.id().with(("range_edit", end));
                if r.double_clicked() {
                    open_range_field(ui.ctx(), id);
                }
                r.on_hover_text(t("Double-click: change the range"));
                if let Some(x) = range_field(ui, id, v) {
                    return Some(x);
                }
            }
            None
        };
        let controls_w = child.min_rect().width();
        let end_rect = Rect::from_min_max(Pos2::new(rect.max.x - right_w, track_y - 13.0), Pos2::new(rect.max.x - controls_w - 8.0, track_y + 13.0));
        let mut end_child = ui.new_child(egui::UiBuilder::new().max_rect(end_rect).layout(egui::Layout::right_to_left(egui::Align::Center)));
        let new_end = edit_end(&mut end_child, self.anim_range.map_or(full.1, |r| r.1), true);
        let right_used = controls_w + 8.0 + end_child.min_rect().width();
        // left part: start of range
        let left = Rect::from_min_max(Pos2::new(rect.min.x + 28.0, track_y - 13.0), Pos2::new(rect.min.x + 90.0, track_y + 13.0));
        let mut lchild = ui.new_child(egui::UiBuilder::new().max_rect(left).layout(egui::Layout::left_to_right(egui::Align::Center)));
        let new_start = edit_end(&mut lchild, self.anim_range.map_or(full.0, |r| r.0), false);
        let left_used = lchild.min_rect().width();
        if let Some((a, b)) = self.anim_range {
            let (a2, b2) = (new_start.unwrap_or(a), new_end.unwrap_or(b));
            if b2 > a2 {
                self.anim_range = Some((a2, b2));
            }
        }
        // the grip of the card (its tab bar is hidden): the window moves from the Window menu
        let grip = Rect::from_center_size(Pos2::new(rect.min.x + 12.0, track_y), Vec2::new(10.0, 14.0));
        crate::icons::paint(ui.painter(), grip, "grip", pal.ink_muted, pal.ink_muted);

        // --- the rail
        let rail = Rect::from_min_max(
            Pos2::new(rect.min.x + 28.0 + left_used + 10.0, track_y - 2.0),
            Pos2::new(rect.max.x - right_used - 14.0, track_y + 2.0),
        );
        if rail.width() < 20.0 {
            return out;
        }
        // the part of the range shown (zoomed: the wheel, a middle drag; a middle or right click
        // goes between the whole range and the zoomed part)
        if self.view.is_some_and(|(a, b)| a < full.0 as f32 || b > full.1 as f32 || b <= a) {
            self.view = None;
        }
        let (v0, v1) = self.view.unwrap_or((full.0 as f32, full.1 as f32));
        // the rail's contents stay on the rail (a zoomed range runs past its ends)
        let p = ui.painter_at(Rect::from_x_y_ranges((rail.min.x - 7.0)..=(rail.max.x + 7.0), rect.y_range()));
        let n = (v1 - v0).max(1.0);
        let x_of = |f: i32| rail.min.x + (f as f32 - v0) / n * rail.width();
        let px_per = rail.width() / n;
        // marks right under the rail: majors 6 px with their label, minors 3 px (Gear); the
        // cache's thread goes under the labels, so the numbers sit next to the playhead
        {
            let xf = |f: f32| rail.min.x + (f - v0) / n * rail.width();
            let major = major_step(self.units, *fps, px_per, if self.units == 2 { 90.0 } else { 60.0 });
            let minor = if major / 5.0 * px_per >= 6.0 { major / 5.0 } else { major / 2.0 };
            let label_font = egui::FontId::monospace(if rect.height() > 80.0 { 10.5 } else { 9.5 });
            let line = pal.line_control;
            let faint = line.gamma_multiply(0.45);
            // seconds and timecode count from the range's start; frames are numbered as they are
            let origin = if self.units == 0 { 0.0 } else { full.0 as f32 };
            let first_minor = ((v0.max(full.0 as f32) - origin) / minor).ceil() * minor + origin;
            let mut f = first_minor;
            while f <= v1.min(full.1 as f32) + 1e-3 && minor * px_per >= 2.0 {
                let x = xf(f).round() + 0.5;
                p.line_segment([Pos2::new(x, band_top + 17.0), Pos2::new(x, band_top + 20.0)], Stroke::new(1.0, faint));
                f += minor;
            }
            let mut last_right = f32::NEG_INFINITY;
            let put = |f: i32, last_right: &mut f32| {
                let x = xf(f as f32).round() + 0.5;
                if tall {
                    p.line_segment([Pos2::new(x, rect.min.y + 4.0), Pos2::new(x, rect.max.y - 4.0)], Stroke::new(1.0, pal.line));
                }
                p.line_segment([Pos2::new(x, band_top + 16.0), Pos2::new(x, band_top + 22.0)], Stroke::new(1.0, line));
                let txt = match self.units {
                    0 => f.to_string(),
                    1 => format!("{} s", ((f - full.0) as f32 / fps.round().max(1.0)).round() as i32),
                    _ => timecode(f - full.0, *fps),
                };
                let g = ui.painter().layout_no_wrap(txt, label_font.clone(), pal.ink_muted);
                // tall, the mark's line runs over the whole height: its label 2 points right of it,
                // so that no line ever crosses a number (the designer, 18/11); else centred under it
                let left = if tall { x + 2.0 } else { x - g.size().x * 0.5 };
                if left >= *last_right + 4.0 {
                    *last_right = left + g.size().x;
                    p.galley(Pos2::new(left, band_top + 22.0), g, pal.ink_muted);
                }
            };
            // the first frame shown always has its label
            let first = (v0.ceil() as i32).max(full.0);
            put(first, &mut last_right);
            let mut m = ((first as f32 - origin) / major).floor() * major + origin + major;
            while m <= v1.min(full.1 as f32) + 1e-3 {
                put(m.round() as i32, &mut last_right);
                m += major;
            }
        }
        p.rect_filled(rail, 2.0, pal.line);
        // the played part (from the in point) in the accent
        let start = in_out.map_or(full.0, |io| io.0);
        let hx = x_of(frame);
        if hx > x_of(start) {
            p.rect_filled(Rect::from_min_max(Pos2::new(x_of(start), rail.min.y), Pos2::new(hx, rail.max.y)), 2.0, pal.accent);
        }
        // cache: bright green = decoded in RAM, dark green = copied locally, a thread under the
        // marks' labels
        let cy = band_top + 36.0;
        // one frame per pixel at most: every frame of a long range was asked on each frame drawn
        // (an hour of clip, 90 000 frames: about a second each time)
        let stride = ((1.0 / px_per).floor() as i64).clamp(1, n as i64 + 1);
        let mut f = (v0.floor() as i64).max(full.0 as i64);
        while f <= (v1.ceil() as i64).min(full.1 as i64) {
            let c = match cached(f as i32) {
                2 => Some(Color32::from_rgb(70, 190, 90)),
                1 => Some(Color32::from_rgb(40, 90, 55)),
                _ => None,
            };
            if let Some(c) = c {
                let x0 = x_of(f as i32) - px_per * 0.5;
                p.line_segment([Pos2::new(x0.max(rail.min.x), cy), Pos2::new((x0 + px_per * stride as f32).min(rail.max.x), cy)], Stroke::new(2.0, c));
            }
            f += stride;
        }
        // frames computed by the selected node (Matte)
        let dy = cy + 3.0;
        for &(f, doubt) in self.done.iter().filter(|(f, _)| (full.0..=full.1).contains(f) && (v0..=v1).contains(&(*f as f32))) {
            let x0 = x_of(f) - px_per * 0.5;
            let s = if doubt { Stroke::new(3.0, crate::matte_ui::DOUBT_COLOR) } else { Stroke::new(2.0, crate::matte_ui::FOLLOWED_COLOR) };
            // a doubtful frame stays visible however many frames share a pixel
            let w = if doubt { px_per.max(2.0) } else { px_per };
            p.line_segment([Pos2::new(x0.max(rail.min.x), dy), Pos2::new((x0 + w).min(rail.max.x), dy)], s);
        }
        // the selected node's keys: diamonds on the rail
        for &k in self.keys.iter().filter(|k| (v0..=v1).contains(*k)) {
            let x = rail.min.x + (k - v0) / n * rail.width();
            let c = Pos2::new(x, rail.center().y);
            let d = 5.0;
            p.add(egui::Shape::convex_polygon(vec![c + Vec2::new(0.0, -d), c + Vec2::new(d, 0.0), c + Vec2::new(0.0, d), c + Vec2::new(-d, 0.0)], pal.ink, Stroke::new(1.0, pal.surface)));
        }
        // in / out handles: bars to drag
        let handle = |x: f32| Rect::from_center_size(Pos2::new(x, rail.center().y), Vec2::new(4.0, 16.0));
        let mut grabbed: Option<bool> = None;
        if let Some((ia, ib)) = *in_out {
            for (k, x) in [(false, x_of(ia)), (true, x_of(ib))] {
                // (a handle out of the zoomed part is neither drawn nor grabbed)
                if x < rail.min.x - 1.0 || x > rail.max.x + 1.0 {
                    continue;
                }
                let hr = handle(x);
                p.rect_filled(hr, 2.0, pal.ink);
                let r = ui.interact(hr.expand(4.0), ui.id().with(("tl_handle", k)), Sense::drag()).on_hover_cursor(egui::CursorIcon::ResizeHorizontal);
                if r.dragged() {
                    grabbed = Some(k);
                    if let Some(pos) = r.interact_pointer_pos() {
                        let f = ((v0 + ((pos.x - rail.min.x) / rail.width()) * n).round() as i32).clamp(full.0, full.1);
                        *in_out = Some(if k { (ia, f.max(ia)) } else { (f.min(ib), ib) });
                    }
                }
            }
        }
        // playhead: a ringed disc in the accent (taller: a 1 px accent line over the whole height)
        if tall {
            p.line_segment([Pos2::new(hx, rect.min.y + 4.0), Pos2::new(hx, rect.max.y - 4.0)], Stroke::new(1.0, pal.accent));
        }
        p.circle(Pos2::new(hx, rail.center().y), 6.0, pal.accent, Stroke::new(2.0, pal.surface));
        // click / drag on the rail, its marks or their numbers: seek
        if grabbed.is_none() {
            let zone = Rect::from_min_max(Pos2::new(rail.min.x - 6.0, rail.min.y - 10.0), Pos2::new(rail.max.x + 6.0, band_top + 40.0));
            let resp = ui.interact(zone, ui.id().with("tl_ruler"), Sense::click_and_drag());
            let resp = resp.on_hover_text(fill(t("frame {}"), &[&frame]));
            let at = |x: f32| v0 + ((x - rail.min.x) / rail.width()) * n;
            if resp.dragged_by(egui::PointerButton::Primary) || resp.clicked() {
                if let Some(pos) = resp.interact_pointer_pos() {
                    self.play(0);
                    out = Some((at(pos.x).round() as i32).clamp(full.0, full.1));
                }
            }
            self.zoom_input(ui, &resp, full, &at);
        }
        out
    }

    /// Zoom of the rail: the wheel zooms around the frame under the mouse (Shift+wheel slides the
    /// part shown), a middle-button drag zooms around where it started (right: in, left: out), a
    /// middle or right click goes from the whole range to the zoomed part and back.
    fn zoom_input(&mut self, ui: &egui::Ui, resp: &egui::Response, full: (i32, i32), at: &dyn Fn(f32) -> f32) {
        if resp.hovered() {
            // (the wheel's own notches, not the smoothed scroll: one zoom step per notch)
            let (wheel, shift) = ui.input(|i| {
                let w: f32 = i.events.iter().map(|e| if let egui::Event::MouseWheel { delta, .. } = e { delta.x + delta.y } else { 0.0 }).sum();
                (w, i.modifiers.shift)
            });
            if wheel != 0.0 {
                if let Some(pos) = resp.hover_pos() {
                    if shift {
                        if let Some(v) = self.view {
                            self.view = Some(slide_view(v, full, -wheel.signum() * (v.1 - v.0) * 0.1));
                        }
                    } else {
                        self.view = zoom_view(self.view, full, at(pos.x), if wheel > 0.0 { 0.8 } else { 1.25 });
                    }
                    if self.view.is_some() {
                        self.last_view = self.view;
                    }
                }
            }
        }
        if resp.drag_started_by(egui::PointerButton::Middle) {
            if let Some(pos) = resp.interact_pointer_pos() {
                self.zoom_drag = Some((at(pos.x), self.view.unwrap_or((full.0 as f32, full.1 as f32))));
            }
        }
        if resp.dragged_by(egui::PointerButton::Middle) {
            if let Some((anchor, start)) = self.zoom_drag {
                let dx = resp.total_drag_delta().map_or(0.0, |d| d.x);
                self.view = zoom_view(Some(start), full, anchor, (-dx * 0.01).exp());
                if self.view.is_some() {
                    self.last_view = self.view;
                }
            }
        } else {
            self.zoom_drag = None;
        }
        if resp.middle_clicked() || resp.secondary_clicked() {
            self.toggle_view();
        }
    }

    /// The rail goes from the whole range to the last zoomed part (or the in / out part when
    /// it was never zoomed), and back.
    pub fn toggle_view(&mut self) {
        self.view = if self.view.is_some() { None } else { self.last_view };
    }
}

/// Opens the range end's field `id` (a double-click on the end); it takes the keyboard when
/// first drawn.
fn open_range_field(ctx: &egui::Context, id: egui::Id) {
    ctx.data_mut(|d| {
        d.insert_temp(id, true);
        d.insert_temp(id.with("focus"), true);
    });
}

/// The range end's field `id` while it is open: the value it holds (`v` until typed), None once
/// closed. It has the keyboard from its first frame and closes on its own Enter or when it loses
/// the keyboard (it opened without it, and an Enter pressed anywhere, or the end of a drag on it,
/// closed it).
fn range_field(ui: &mut egui::Ui, id: egui::Id, v: i32) -> Option<i32> {
    if !ui.data(|d| d.get_temp::<bool>(id)).unwrap_or(false) {
        return None;
    }
    let mut x = v;
    let resp = crate::numfield::add(ui, egui::DragValue::new(&mut x).speed(0.2));
    if ui.data_mut(|d| d.remove_temp::<bool>(id.with("focus"))).unwrap_or(false) {
        crate::numfield::focus_selected(ui.ctx(), resp.id);
    } else if resp.lost_focus() {
        ui.data_mut(|d| d.insert_temp(id, false));
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The range end's field takes the keyboard as it opens (it opened without it, and any Enter
    /// pressed elsewhere closed it); its own Enter gives the value typed and closes it.
    #[test]
    fn range_end_field_takes_the_keyboard_and_closes_on_its_own_enter() {
        let ctx = egui::Context::default();
        crate::theme::install_fonts(&ctx);
        let id = egui::Id::new("range_test");
        let key = |k| egui::Event::Key { key: k, physical_key: None, pressed: true, repeat: false, modifiers: egui::Modifiers::NONE };
        // (the end shown is the value the field gave, as on the timeline)
        let mut end = 100;
        let mut frame = |events: Vec<egui::Event>| {
            let mut got = None;
            let mut field = None;
            let _ = crate::test_frame(&ctx, egui::RawInput { events, ..Default::default() }, |ui| {
                got = range_field(ui, id, end);
                field = ui.ctx().memory(|m| m.focused());
            });
            end = got.unwrap_or(end);
            (got, field)
        };
        open_range_field(&ctx, id);
        let (got, _) = frame(vec![]);
        assert_eq!(got, Some(100));
        let (got, focused) = frame(vec![]);
        assert_eq!(got, Some(100));
        assert!(focused.is_some(), "the field has the keyboard once open");
        let (got, _) = frame(vec![egui::Event::Text("12".into())]);
        assert!(got.is_some());
        let (got, _) = frame(vec![key(egui::Key::Enter)]);
        assert_eq!(got, Some(12), "its own Enter gives the value typed, replacing the one shown");
        let (got, _) = frame(vec![]);
        assert_eq!(got, None, "and closes it");
    }

    /// The cache bar asks one frame per pixel of the rail at most: on a long range every frame
    /// was asked on each frame drawn (an hour of clip, 90 000 frames, took about a second each
    /// time); a short range still has each of its frames asked.
    #[test]
    fn cache_bar_asks_one_frame_per_pixel() {
        let ctx = egui::Context::default();
        crate::theme::install_fonts(&ctx);
        let mut tl = Timeline::default();
        let asked = |tl: &mut Timeline, range: (i32, i32)| {
            let n = std::cell::Cell::new(0usize);
            let raw = egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1600.0, 60.0))), ..Default::default() };
            let _ = crate::test_frame(&ctx, raw, |ui| {
                let rect = ui.available_rect_before_wrap();
                let (mut io, mut fps) = (None, 25.0);
                tl.ruler_line(ui, rect, range.0, range, &mut io, &mut fps, &|f| {
                    n.set(n.get() + 1);
                    if f % 2 == 0 { 2 } else { 0 }
                });
            });
            n.get()
        };
        let long = asked(&mut tl, (1, 90_000));
        assert!((100..=1600).contains(&long), "{long} frames asked for a rail under 1600 px");
        assert_eq!(asked(&mut tl, (1, 100)), 100);
    }

    /// The marks' step: the smallest round one 60 px apart; frames in frames, seconds in
    /// whole seconds of the frame rate.
    #[test]
    fn marks_step_and_text() {
        assert_eq!(major_step(0, 25.0, 6.0, 60.0), 10.0);
        assert_eq!(major_step(0, 25.0, 2.6, 60.0), 25.0);
        assert_eq!(major_step(0, 25.0, 100.0, 60.0), 1.0);
        assert_eq!(major_step(1, 25.0, 6.0, 60.0), 25.0);
        // timecode: 90 px apart (2 s = 75 px is too close at 1.5 px a frame, 5 s is not)
        assert_eq!(major_step(2, 25.0, 1.5, 90.0), 125.0);
        assert_eq!(frame_text(175, 1, 25.0, 0), "175");
        assert_eq!(frame_text(175, 1, 25.0, 1), "6 s 24");
        assert_eq!(frame_text(26, 1, 25.0, 1), "1 s");
        assert_eq!(frame_text(175, 1, 25.0, 2), "00:00:06:24");
    }

    /// Ctrl+← / →: half-way to the in / out point, a half frame rounded towards it (the playhead
    /// reaches it in the end); the rail's zoom stays inside the range and goes back to all of it.
    #[test]
    fn halfway_and_rail_zoom() {
        assert_eq!(halfway(10, 1), 5);
        assert_eq!(halfway(10, 21), 16);
        assert_eq!(halfway(10, 11), 11);
        assert_eq!(halfway(10, 9), 9);
        assert_eq!(halfway(10, 10), 10);
        let full = (1, 101);
        // zoomed in around frame 51 by half: 50 frames wide, 51 kept at its place
        let v = zoom_view(None, full, 51.0, 0.5).unwrap();
        assert!((v.1 - v.0 - 50.0).abs() < 1e-3 && (v.0 - 26.0).abs() < 1e-3, "{v:?}");
        // at an end: kept inside the range
        let v = zoom_view(None, full, 1.0, 0.5).unwrap();
        assert_eq!(v, (1.0, 51.0));
        // no closer than 4 frames; zoomed back out past the range: the whole range again
        assert_eq!(zoom_view(Some((10.0, 12.0)), full, 11.0, 0.1).map(|v| v.1 - v.0), Some(4.0));
        assert_eq!(zoom_view(Some((10.0, 60.0)), full, 30.0, 4.0), None);
        assert_eq!(slide_view((90.0, 100.0), full, 20.0), (91.0, 101.0));
        assert_eq!(slide_view((5.0, 15.0), full, -20.0), (1.0, 11.0));
        let mut tl = Timeline { last_view: Some((10.0, 20.0)), ..Default::default() };
        tl.toggle_view();
        assert_eq!(tl.view, Some((10.0, 20.0)));
        tl.toggle_view();
        assert_eq!(tl.view, None);
    }

    /// Playback started outside the In / Out range enters it where the direction meets it: forward
    /// from before In at In, backward from after Out at Out (forward went to Out first, or
    /// stopped at once without the loop; backward went to In).
    #[test]
    fn playback_enters_the_range_from_outside() {
        let past = |tl: &mut Timeline| tl.last_step -= std::time::Duration::from_secs(1);
        for loop_on in [true, false] {
            let mut tl = Timeline { loop_on, ..Default::default() };
            tl.play(1);
            past(&mut tl);
            assert_eq!(tl.tick(10, (50, 80), 25.0), Some(50), "loop {loop_on}");
            assert_eq!(tl.playing, 1, "loop {loop_on}: still playing");
            tl.play(-1);
            past(&mut tl);
            assert_eq!(tl.tick(100, (50, 80), 25.0), Some(80), "loop {loop_on}");
            assert_eq!(tl.playing, -1, "loop {loop_on}: still playing");
        }
        // the ends of the range as before: looped, or held where playback stops
        let mut tl = Timeline::default();
        tl.play(1);
        past(&mut tl);
        assert_eq!(tl.tick(80, (50, 80), 25.0), Some(50));
        tl.play(-1);
        past(&mut tl);
        assert_eq!(tl.tick(50, (50, 80), 25.0), Some(80));
        let mut tl = Timeline { loop_on: false, ..Default::default() };
        tl.play(1);
        past(&mut tl);
        assert_eq!(tl.tick(80, (50, 80), 25.0), Some(80));
        assert_eq!(tl.playing, 0);
        tl.play(1);
        past(&mut tl);
        assert_eq!(tl.tick(60, (50, 80), 25.0), Some(61));
    }
}
