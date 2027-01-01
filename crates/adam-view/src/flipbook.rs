//! Flipbook (Alt+F): the selected node's frame range rendered in the background (a `gear-comp`
//! process, as the background renders, through a Write added to a copy of the scene, with the
//! viewer's display transform), each frame read into memory as soon as it is written (its file
//! then deleted), and played in a window of its own at the scene's frame rate, in real time: a
//! frame that is late is skipped, never slowed down.

use crate::i18n::{fill, t};
use adam_engine::NodeKind;
use eframe::egui;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::Arc;

/// The frames' file names in the flipbook's folder.
const PREFIX: &str = "flip.";

/// The frame number of a file of the flipbook's folder (`flip.0012.png`, `flip.-0003.png`).
pub fn frame_of(name: &str) -> Option<i32> {
    name.strip_prefix(PREFIX)?.strip_suffix(".png")?.parse().ok()
}

/// The frame shown `elapsed` seconds after playback started on `start` at `fps`, in `first..=last`;
/// past the end it loops round, or stops on the last frame (second value: ended).
pub fn frame_at(first: i32, last: i32, start: i32, elapsed: f64, fps: f32, looping: bool) -> (i32, bool) {
    let len = (last as i64 - first as i64 + 1).max(1);
    let k = (elapsed.max(0.0) * fps.max(0.1) as f64).floor() as i64 + (start as i64 - first as i64);
    if looping {
        ((first as i64 + k.rem_euclid(len)) as i32, false)
    } else if k >= len {
        (last, true)
    } else {
        ((first as i64 + k) as i32, false)
    }
}

/// How much each side of the frames is divided by so that `frames` frames of `w` × `h` hold in
/// `budget` bytes (1: full size; up to 8).
pub fn shrink_for(w: u32, h: u32, frames: usize, budget: u64) -> u32 {
    let mut k = 1u32;
    while k < 8 {
        let (fw, fh) = ((w / k).max(1) as u64, (h / k).max(1) as u64);
        if fw * fh * 4 * frames as u64 <= budget {
            break;
        }
        k *= 2;
    }
    k
}

/// An 8-bit PNG frame as an opaque image over black (its straight alpha multiplied in), each side
/// divided by `shrink` (box filter).
pub fn decode_frame(bytes: &[u8], shrink: u32) -> Result<egui::ColorImage, String> {
    let mut dec = png::Decoder::new(std::io::Cursor::new(bytes));
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut r = dec.read_info().map_err(|e| e.to_string())?;
    let mut buf = vec![0u8; r.output_buffer_size().ok_or("frame too large")?];
    let info = r.next_frame(&mut buf).map_err(|e| e.to_string())?;
    let (w, h, ch) = (info.width as usize, info.height as usize, info.color_type.samples());
    let px = |x: usize, y: usize| -> [u32; 3] {
        let p = &buf[(y * w + x) * ch..(y * w + x) * ch + ch];
        let (rgb, a) = match ch {
            1 => ([p[0]; 3], 255),
            2 => ([p[0]; 3], p[1]),
            3 => ([p[0], p[1], p[2]], 255),
            _ => ([p[0], p[1], p[2]], p[3]),
        };
        let a = a as u32;
        [rgb[0] as u32 * a / 255, rgb[1] as u32 * a / 255, rgb[2] as u32 * a / 255]
    };
    let k = shrink.max(1) as usize;
    let (ow, oh) = ((w / k).max(1), (h / k).max(1));
    let mut out = Vec::with_capacity(ow * oh * 3);
    for y in 0..oh {
        for x in 0..ow {
            let mut s = [0u32; 3];
            let mut n = 0u32;
            for yy in (y * k)..((y * k + k).min(h)) {
                for xx in (x * k)..((x * k + k).min(w)) {
                    let p = px(xx, yy);
                    s[0] += p[0];
                    s[1] += p[1];
                    s[2] += p[2];
                    n += 1;
                }
            }
            let n = n.max(1);
            out.extend([(s[0] / n) as u8, (s[1] / n) as u8, (s[2] / n) as u8]);
        }
    }
    Ok(egui::ColorImage::from_rgb([ow, oh], &out))
}

/// The reader: every frame written in `dir` read into memory and its file deleted, until `stop`,
/// or until the render is over (`done`) and no frame is left to read; the folder goes at the end.
fn read_frames(dir: PathBuf, shrink: u32, tx: Sender<(i32, Arc<egui::ColorImage>)>, stop: Arc<AtomicBool>, done: Arc<AtomicBool>) {
    let fresh = std::time::Duration::from_millis(150);
    loop {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let finished = done.load(Ordering::Relaxed);
        let mut files: Vec<(i32, PathBuf)> = std::fs::read_dir(&dir)
            .map(|rd| rd.flatten().filter_map(|e| Some((frame_of(&e.file_name().to_string_lossy())?, e.path()))).collect())
            .unwrap_or_default();
        files.sort();
        let mut read = 0;
        for (f, p) in files {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            // a file still being written: read at the next look (once the render is over, all are whole)
            let young = std::fs::metadata(&p).and_then(|m| m.modified()).ok().and_then(|m| m.elapsed().ok()).is_some_and(|age| age < fresh);
            if young && !finished {
                continue;
            }
            let Ok(bytes) = std::fs::read(&p) else { continue };
            match decode_frame(&bytes, shrink) {
                Ok(img) => {
                    let _ = std::fs::remove_file(&p);
                    if tx.send((f, Arc::new(img))).is_err() {
                        stop.store(true, Ordering::Relaxed);
                    }
                    read += 1;
                }
                // cut short: read again later, unless the render is over
                Err(_) if finished => {
                    let _ = std::fs::remove_file(&p);
                }
                Err(_) => {}
            }
        }
        if finished && read == 0 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(120));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// One flipbook: its frames in memory, its render, its player.
pub struct Flipbook {
    pub id: u64,
    pub name: String,
    pub first: i32,
    pub last: i32,
    pub fps: f32,
    /// The background render (render queue job) writing its frames; None once it ended.
    pub job: Option<u64>,
    /// Why the render failed, if it did.
    pub error: Option<String>,
    frames: Vec<Option<Arc<egui::ColorImage>>>,
    rx: Receiver<(i32, Arc<egui::ColorImage>)>,
    stop: Arc<AtomicBool>,
    done: Arc<AtomicBool>,
    /// Playback: playing, looping, the frame shown, the clock (time, frame) it started from.
    pub playing: bool,
    pub looping: bool,
    pub cur: i32,
    clock: Option<(f64, i32)>,
    texture: Option<egui::TextureHandle>,
    shown: Option<i32>,
    /// Frames shown in the last second, to show the rate reached.
    ticks: Vec<f64>,
}

impl Flipbook {
    pub fn loaded(&self) -> usize {
        self.frames.iter().filter(|f| f.is_some()).count()
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    fn frame(&self, f: i32) -> Option<&Arc<egui::ColorImage>> {
        self.frames.get((f as i64 - self.first as i64) as usize).and_then(Option::as_ref)
    }

    /// The frames read since the last look.
    fn take_frames(&mut self) {
        while let Ok((f, img)) = self.rx.try_recv() {
            let k = f as i64 - self.first as i64;
            if (0..self.frames.len() as i64).contains(&k) {
                self.frames[k as usize] = Some(img);
            }
        }
    }

    /// The render ended (`error`: why it failed): the reader reads what is left, then stops.
    fn render_ended(&mut self, error: Option<String>) {
        self.job = None;
        self.error = error;
        self.done.store(true, Ordering::Relaxed);
    }

    /// The player's frame at `now`: playing, the clock's frame (real time; a frame not read yet
    /// waits, the clock with it).
    fn advance(&mut self, now: f64) {
        if !self.playing {
            self.clock = None;
            return;
        }
        let (t0, f0) = *self.clock.get_or_insert((now, self.cur));
        let (f, ended) = frame_at(self.first, self.last, f0, now - t0, self.fps, self.looping);
        if self.frame(f).is_some() {
            if f != self.cur {
                self.ticks.push(now);
            }
            self.cur = f;
        } else {
            // not read yet: playback waits there
            self.clock = Some((now, self.cur));
        }
        if ended {
            self.playing = false;
        }
        self.ticks.retain(|&t| now - t < 1.0);
    }

    /// Stops the reader (its folder goes with it).
    fn close(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    /// The player: the frame fitted, the transport, the frame bar, what is read and rendered.
    /// Returns false when its window is closed.
    fn ui(&mut self, ui: &mut egui::Ui) -> bool {
        let ctx = ui.ctx().clone();
        let now = ctx.input(|i| i.time);
        // keys: Space play / pause, arrows a frame, Home / End
        let (space, left, right, home, end) = ctx.input(|i| (i.key_pressed(egui::Key::Space), i.key_pressed(egui::Key::ArrowLeft), i.key_pressed(egui::Key::ArrowRight), i.key_pressed(egui::Key::Home), i.key_pressed(egui::Key::End)));
        if space {
            self.toggle_play();
        }
        if left || right {
            self.playing = false;
            self.step(if left { -1 } else { 1 });
        }
        if home || end {
            self.playing = false;
            self.cur = if home { self.first } else { self.last };
        }
        self.advance(now);
        let pal = crate::gear_theme::look().pal;
        egui::Panel::bottom(egui::Id::new(("flipbook_bar", self.id))).exact_size(64.0).frame(egui::Frame::new().fill(pal.surface).inner_margin(egui::Margin::symmetric(10, 6))).show(ui, |ui| {
            let mut f = self.cur;
            let bar = egui::Slider::new(&mut f, self.first..=self.last.max(self.first)).show_value(true).clamping(egui::SliderClamping::Always);
            ui.spacing_mut().slider_width = (ui.available_width() - 80.0).max(80.0);
            if ui.add(bar).changed() {
                self.playing = false;
                self.cur = f;
            }
            ui.horizontal(|ui| {
                if ui.button("|◀").on_hover_text(t("First frame (Home)")).clicked() {
                    self.playing = false;
                    self.cur = self.first;
                }
                if ui.button("◀").on_hover_text(t("Previous frame (←)")).clicked() {
                    self.playing = false;
                    self.step(-1);
                }
                if ui.button(if self.playing { "⏸" } else { "▶" }).on_hover_text(t("Play / pause (Space)")).clicked() {
                    self.toggle_play();
                }
                if ui.button("▶|").on_hover_text(t("Next frame (→)")).clicked() {
                    self.playing = false;
                    self.step(1);
                }
                ui.checkbox(&mut self.looping, t("loop"));
                ui.add(egui::DragValue::new(&mut self.fps).range(1.0..=240.0).speed(0.1).suffix(" fps"));
                let rate = self.ticks.len();
                let mut status = fill(t("frame {} · {} / {} in memory"), &[&self.cur, &self.loaded(), &self.len()]);
                if self.playing {
                    status = format!("{status} · {}", fill(t("{} fps reached"), &[&rate]));
                }
                if self.job.is_some() {
                    status = format!("{status} · {}", t("rendering…"));
                }
                if let Some(e) = &self.error {
                    status = format!("{status} · {}", fill(t("render failed: {}"), &[&crate::i18n::t_dyn(e)]));
                }
                ui.weak(status);
            });
        });
        egui::CentralPanel::default().frame(egui::Frame::NONE.fill(egui::Color32::BLACK)).show(ui, |ui| {
            let area = ui.max_rect();
            // the frame shown, or the nearest one read before it
            let show = (self.first..=self.cur).rev().find(|&f| self.frame(f).is_some());
            match show {
                Some(f) => {
                    let img = self.frame(f).cloned();
                    if self.shown != Some(f) {
                        if let Some(img) = img {
                            match self.texture.as_mut() {
                                Some(tex) => tex.set(img, egui::TextureOptions::LINEAR),
                                None => self.texture = Some(ctx.load_texture(format!("adam_flipbook_{}", self.id), img, egui::TextureOptions::LINEAR)),
                            }
                        }
                        self.shown = Some(f);
                    }
                    if let Some(tex) = &self.texture {
                        let s = tex.size_vec2();
                        let k = (area.width() / s.x).min(area.height() / s.y);
                        let r = egui::Rect::from_center_size(area.center(), s * k);
                        ui.painter().image(tex.id(), r, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), egui::Color32::WHITE);
                    }
                }
                None => {
                    ui.painter().text(area.center(), egui::Align2::CENTER_CENTER, t("Rendering the first frame…"), egui::FontId::proportional(14.0), egui::Color32::GRAY);
                }
            }
        });
        if self.playing || self.job.is_some() {
            ctx.request_repaint();
        }
        !ctx.input(|i| i.viewport().close_requested())
    }

    fn toggle_play(&mut self) {
        self.playing = !self.playing;
        self.clock = None;
        if self.playing && self.cur >= self.last && !self.looping {
            self.cur = self.first;
        }
    }

    fn step(&mut self, d: i32) {
        let span = (self.last - self.first + 1).max(1);
        self.cur = self.first + (self.cur - self.first + d).rem_euclid(span);
    }
}

/// Every open flipbook.
#[derive(Default)]
pub struct Flipbooks {
    pub list: Vec<Flipbook>,
    next: u64,
}

/// The folder a flipbook's frames are written to (removed when it closes).
fn folder(n: u64) -> PathBuf {
    std::env::temp_dir().join("gear-comp-flipbook").join(format!("{}-{n}", std::process::id()))
}

impl crate::App {
    /// Alt+F: node `id`'s frame range (the in / out points, else its own range, else the
    /// timeline's) rendered into memory in the background, its player opened.
    pub(crate) fn start_flipbook(&mut self, id: usize) {
        let Some(node) = self.engine.graph.get(id) else { return };
        let name = node.name.clone();
        if matches!(node.kind, NodeKind::Write { .. }) && node.inputs.first().copied().flatten().is_none() {
            self.message = fill(t("Flipbook: {} has no input"), &[&name]);
            return;
        }
        let f = self.engine.graph.frame;
        let (a, b) = self.engine.graph.in_out.or_else(|| self.engine.frame_range_of(id)).or(self.tl_range).unwrap_or((f, f));
        let (first, last) = (a.min(b), a.max(b));
        let frames = (last as i64 - first as i64 + 1).clamp(1, 100_000) as usize;
        let last = first + frames as i32 - 1;
        // the frames in memory: within half of the RAM left, each side halved until they fit
        let (w, h) = self.engine.graph.size(id, &self.engine.sources);
        let budget = crate::ram_headroom().unwrap_or(8 << 30) / 2;
        let shrink = shrink_for(w, h, frames, budget.max(256 << 20));
        self.flipbooks.next += 1;
        let n = self.flipbooks.next;
        let dir = folder(n);
        if let Err(e) = std::fs::create_dir_all(&dir) {
            self.message = fill(t("Flipbook: the folder {} could not be made: {}"), &[&dir.display(), &e]);
            return;
        }
        // a copy of the scene with a Write under the node, in the viewer's display transform
        let (display, view) = match self.display_mode {
            2 => (self.ocio_display.clone(), self.ocio_view.clone()),
            1 => (adam_render::icc::SRGB_TEXTURE.to_string(), String::new()),
            _ => (String::new(), String::new()),
        };
        self.engine.resolve_reads();
        let mut g = self.engine.graph.clone();
        let taken = |s: &str| g.ids().any(|i| g.get(i).is_some_and(|n| n.name == s));
        let write_name = (1..).map(|k| format!("Flipbook_{k}")).find(|s| !taken(s)).unwrap_or_default();
        let pattern = dir.join(format!("{PREFIX}####.png")).to_string_lossy().replace('\\', "/");
        let pos = g.get(id).map(|n| [n.pos[0], n.pos[1] + 120.0]).unwrap_or_default();
        let kind = NodeKind::Write {
            path: pattern.clone(),
            format: "png8".into(),
            display,
            view,
            extra: String::new(),
            proj_id: 0,
            cam_id: 2,
            follow_viewer: false,
            range: 3,
            exr_compression: String::new(),
            out_space: String::new(),
            custom_first: first,
            custom_last: last,
            skip_existing: false,
            keep_source: false,
        };
        g.add(&write_name, kind, vec![Some(id)], pos);
        // beside the scene, so that its relative paths still resolve; an untitled one in the folder
        let scene = self.graph_path.clone();
        let copy = match &scene {
            Some(s) => crate::render_queue::copy_path(s, |p| p.exists()),
            None => dir.join("scene").with_extension(adam_core::scene::EXT),
        };
        if let Err(e) = g.save(&copy) {
            let _ = std::fs::remove_dir_all(&dir);
            self.message = fill(t("Background render: the scene copy could not be written: {}"), &[&e]);
            return;
        }
        let args = crate::render_queue::job_args(&copy, scene.as_deref().unwrap_or(&copy), &write_name, first, last, false);
        let job = self.render_queue.enqueue(fill(t("Flipbook of {}"), &[&name]), pattern, first, last, copy, args);
        let (tx, rx) = std::sync::mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));
        {
            let (dir, stop, done) = (dir.clone(), stop.clone(), done.clone());
            let _ = std::thread::Builder::new().name("flipbook reader".into()).spawn(move || read_frames(dir, shrink, tx, stop, done));
        }
        self.flipbooks.list.push(Flipbook {
            id: n,
            name: name.clone(),
            first,
            last,
            fps: adam_render::scene_fps(self.engine.graph.fps) as f32,
            job: Some(job),
            error: None,
            frames: vec![None; frames],
            rx,
            stop,
            done,
            playing: true,
            looping: true,
            cur: first,
            clock: None,
            texture: None,
            shown: None,
            ticks: Vec::new(),
        });
        self.message = if shrink > 1 {
            fill(t("Flipbook of {}: frames {} to {} at 1/{} size (memory), rendering in the background"), &[&name, &first, &last, &shrink])
        } else {
            fill(t("Flipbook of {}: frames {} to {}, rendering in the background"), &[&name, &first, &last])
        };
    }

    /// Every frame: the flipbooks' frames taken in, their renders followed, their players drawn.
    pub(crate) fn flipbook_frame(&mut self, ctx: &egui::Context) {
        if let Some(id) = self.graph_ui.flipbook_request.take() {
            self.start_flipbook(id);
        }
        let mut closed = Vec::new();
        for k in 0..self.flipbooks.list.len() {
            let job = self.flipbooks.list[k].job;
            if let Some(j) = job {
                let state = self.render_queue.jobs.iter().find(|x| x.id == j).map(|x| (x.ended.is_some(), x.snapshot()));
                match state {
                    Some((true, p)) => {
                        let err = (p.status != crate::render_queue::Status::Done).then(|| if p.last_error.is_empty() { format!("{:?}", p.status) } else { p.last_error.clone() });
                        self.flipbooks.list[k].render_ended(err);
                    }
                    None => self.flipbooks.list[k].render_ended(None),
                    _ => {}
                }
            }
            let fb = &mut self.flipbooks.list[k];
            fb.take_frames();
            let title = fill(t("Flipbook — {} ({} to {})"), &[&fb.name, &fb.first, &fb.last]);
            let builder = egui::ViewportBuilder::default().with_title(title).with_inner_size([960.0, 600.0]).with_icon(crate::window_icon());
            let mut open = true;
            let id = egui::ViewportId::from_hash_of(("adam_flipbook", fb.id));
            let (builder, made) = crate::background::extra(ctx, id, builder);
            ctx.show_viewport_immediate(id, builder, |ui, _| {
                crate::background::frame(ui.ctx());
                open = fb.ui(ui);
            });
            if made {
                crate::background::show(ctx, id);
            }
            if !open {
                closed.push(k);
            }
        }
        for k in closed.into_iter().rev() {
            let mut fb = self.flipbooks.list.remove(k);
            if let Some(j) = fb.job {
                self.render_queue.cancel(j);
            }
            fb.close();
        }
    }

    /// Gear Comp closes: the readers stop, their folders go.
    pub(crate) fn close_flipbooks(&mut self) {
        for fb in &mut self.flipbooks.list {
            if let Some(j) = fb.job {
                self.render_queue.cancel(j);
            }
            fb.close();
        }
    }
}

/// The folder of a flipbook, for the tests.
#[cfg(test)]
fn folder_for_test(n: u64) -> PathBuf {
    folder(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_names() {
        assert_eq!(frame_of("flip.0012.png"), Some(12));
        assert_eq!(frame_of("flip.-0003.png"), Some(-3));
        assert_eq!(frame_of("flip.0012.png.tmp-4"), None);
        assert_eq!(frame_of("scene.adam"), None);
        assert!(folder_for_test(3).to_string_lossy().contains("gear-comp-flipbook"));
    }

    /// Real time: the frame follows the clock (frames skipped when late), loops round or stops on
    /// the last one.
    #[test]
    fn the_clock_gives_the_frame() {
        assert_eq!(frame_at(1, 10, 1, 0.0, 24.0, true), (1, false));
        assert_eq!(frame_at(1, 10, 1, 0.5, 24.0, true), (3, false));
        assert_eq!(frame_at(1, 10, 1, 0.5, 24.0, false), (10, true));
        assert_eq!(frame_at(1, 10, 5, 0.25, 4.0, false), (6, false));
        // looping round from the middle
        assert_eq!(frame_at(1, 10, 8, 1.0, 5.0, true), (3, false));
        // a single frame
        assert_eq!(frame_at(7, 7, 7, 3.0, 24.0, true), (7, false));
    }

    #[test]
    fn frames_shrink_to_fit_the_memory() {
        let gb = 1u64 << 30;
        assert_eq!(shrink_for(1920, 1080, 100, 4 * gb), 1);
        assert_eq!(shrink_for(3840, 2160, 200, 4 * gb), 2);
        assert_eq!(shrink_for(8000, 8000, 10_000, gb), 8);
    }

    /// A PNG frame with straight alpha comes out over black, halved by a box filter.
    #[test]
    fn a_frame_is_read_over_black_and_halved() {
        let mut bytes = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut bytes, 2, 2);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut w = enc.write_header().unwrap();
            // white opaque, white half transparent, black, red opaque
            w.write_image_data(&[255, 255, 255, 255, 255, 255, 255, 128, 0, 0, 0, 255, 255, 0, 0, 255]).unwrap();
        }
        let full = decode_frame(&bytes, 1).unwrap();
        assert_eq!(full.size, [2, 2]);
        assert_eq!(full.pixels[1], egui::Color32::from_rgb(128, 128, 128));
        let half = decode_frame(&bytes, 2).unwrap();
        assert_eq!(half.size, [1, 1]);
        // (255 + 128 + 0 + 255) / 4, (255 + 128 + 0 + 0) / 4
        assert_eq!(half.pixels[0], egui::Color32::from_rgb(159, 95, 95));
        assert!(decode_frame(&bytes[..20], 1).is_err());
    }
}
