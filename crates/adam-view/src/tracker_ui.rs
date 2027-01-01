//! Tracker panel (tracks, tracking buttons, settings, transform) and its viewer handles
//! (track centre, pattern and search boxes, trajectory).

use crate::i18n::{fill, t};
use adam_engine::tracker::{Lost, LostTrack};
use adam_engine::{Track, TrackSample, TrackerParams};
use eframe::egui::{self, Color32, Pos2, Stroke};

/// What the panel or the viewer asks the application to do.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TrackCmd {
    /// Track the selected tracks: direction (+1 / −1), one frame only.
    Run { dir: i32, single: bool },
    Stop,
    /// New node baked from the tracks (one key per tracked frame).
    Export { cornerpin: bool, stabilize: bool },
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Part {
    Center,
    /// Pattern / search box corner (sign of x, sign of y in screen space).
    Pattern(f32, f32),
    Search(f32, f32),
}

#[derive(Default)]
pub struct TrackerEdit {
    drag: Option<(usize, Part)>,
    /// Selected tracks (the ones the buttons track).
    pub selected: Vec<bool>,
}

impl TrackerEdit {
    fn sync(&mut self, n: usize) {
        if self.selected.len() != n {
            self.selected.resize(n, true);
        }
    }

    /// Selected tracks that are enabled.
    pub fn chosen(&self, tp: &TrackerParams) -> Vec<usize> {
        (0..tp.tracks.len()).filter(|&i| tp.tracks[i].enabled && self.selected.get(i).copied().unwrap_or(true)).collect()
    }

    /// Viewer handles. Image coordinates of the viewer are y down; tracks are y up.
    #[allow(clippy::too_many_arguments)]
    pub fn ui(&mut self, ctx: &egui::Context, resp: &egui::Response, painter: &egui::Painter, tp: &mut TrackerParams, frame: i32, size: (u32, u32), to_img: &dyn Fn(Pos2) -> [f32; 2], to_scr: &dyn Fn([f32; 2]) -> Pos2) {
        self.sync(tp.tracks.len());
        let hf = size.1 as f32;
        let up2img = |p: [f32; 2]| [p[0], hf - p[1]];
        // scale of one image pixel on screen
        let px = (to_scr([1.0, 0.0]) - to_scr([0.0, 0.0])).x.abs().max(1e-3);
        let pointer = ctx.input(|i| i.pointer.interact_pos());
        let ctrl = ctx.input(|i| i.modifiers.command);
        let yellow = Color32::from_rgb(255, 210, 60);
        let mut hover: Option<(usize, Part)> = None;
        for (i, tr) in tp.tracks.iter().enumerate() {
            if !tr.enabled {
                continue;
            }
            let Some(p) = tr.pos_at(frame) else { continue };
            let sel = self.selected.get(i).copied().unwrap_or(true);
            let col = if sel { yellow } else { Color32::from_gray(170) };
            let c = to_scr(up2img(p));
            // trajectory: 30 frames around the current one
            let pts: Vec<Pos2> = tr.samples.range(frame - 30..=frame + 30).map(|(_, s)| to_scr(up2img(s.pos))).collect();
            if pts.len() > 1 {
                painter.add(egui::Shape::line(pts, Stroke::new(1.0, col.gamma_multiply(0.6))));
            }
            for (f, s) in tr.samples.range(frame - 30..=frame + 30) {
                if s.key {
                    painter.circle_filled(to_scr(up2img(s.pos)), 3.0, if *f == frame { Color32::WHITE } else { col });
                }
            }
            let boxr = |h: [f32; 2]| egui::Rect::from_center_size(c, egui::vec2(2.0 * h[0] * px, 2.0 * h[1] * px));
            let (pr, sr) = (boxr(tr.pattern), boxr(tr.search));
            painter.rect_stroke(pr, 0.0, Stroke::new(1.2, col), egui::StrokeKind::Middle);
            painter.rect_stroke(sr, 0.0, Stroke::new(1.0, col.gamma_multiply(0.5)), egui::StrokeKind::Middle);
            painter.line_segment([c - egui::vec2(6.0, 0.0), c + egui::vec2(6.0, 0.0)], Stroke::new(1.5, col));
            painter.line_segment([c - egui::vec2(0.0, 6.0), c + egui::vec2(0.0, 6.0)], Stroke::new(1.5, col));
            let err = tr.samples.get(&frame).map(|s| s.error);
            let label = match err {
                Some(e) if !tr.samples[&frame].key => format!("{}  {:.3}", tr.name, e),
                _ => tr.name.clone(),
            };
            painter.text(sr.left_top() + egui::vec2(0.0, -3.0), egui::Align2::LEFT_BOTTOM, label, egui::FontId::proportional(12.0), col);
            if let Some(m) = pointer {
                let corners = |r: egui::Rect, f: fn(f32, f32) -> Part| [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(sx, sy)| (Pos2::new(if sx < 0.0 { r.min.x } else { r.max.x }, if sy < 0.0 { r.min.y } else { r.max.y }), f(sx, sy)));
                for (q, part) in corners(pr, Part::Pattern).into_iter().chain(corners(sr, Part::Search)) {
                    if q.distance(m) < 7.0 {
                        hover = Some((i, part));
                    }
                }
                if c.distance(m) < 8.0 || (hover.is_none() && pr.contains(m)) {
                    hover = Some((i, Part::Center));
                }
            }
        }
        if hover.is_some() || self.drag.is_some() {
            ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        if resp.drag_started() {
            self.drag = hover;
            if let Some((i, _)) = hover {
                if !ctrl {
                    self.selected.iter_mut().for_each(|s| *s = false);
                }
                if let Some(s) = self.selected.get_mut(i) {
                    *s = true;
                }
            }
        }
        if let (Some((i, part)), Some(m)) = (self.drag, pointer) {
            if resp.dragged() {
                let im = to_img(m);
                let tr = &mut tp.tracks[i];
                let c = tr.pos_at(frame).map(up2img).unwrap_or(im);
                match part {
                    // moving the centre sets a key frame at this frame (new reference pattern)
                    Part::Center => {
                        tr.samples.insert(frame, TrackSample { pos: [im[0], hf - im[1]], error: 0.0, key: true });
                    }
                    Part::Pattern(..) => {
                        tr.pattern = [(im[0] - c[0]).abs().max(3.0), (im[1] - c[1]).abs().max(3.0)];
                        tr.search = [tr.search[0].max(tr.pattern[0] + 2.0), tr.search[1].max(tr.pattern[1] + 2.0)];
                    }
                    Part::Search(..) => {
                        tr.search = [(im[0] - c[0]).abs().max(tr.pattern[0] + 2.0), (im[1] - c[1]).abs().max(tr.pattern[1] + 2.0)];
                    }
                }
            }
        }
        if resp.drag_stopped() {
            self.drag = None;
        }
        // Ctrl + click on the image: new track there (key frame at this frame)
        if resp.clicked() && ctrl && hover.is_none() {
            if let Some(m) = pointer {
                let im = to_img(m);
                let mut tr = Track::sized_for(tp.new_track_name(), size.0, size.1);
                tr.samples.insert(frame, TrackSample { pos: [im[0], hf - im[1]], error: 0.0, key: true });
                tp.tracks.push(tr);
                self.selected.push(true);
            }
        }
    }
}

/// Panel. `frame`: current frame; `running`: a tracking is in progress; `guides`: the state of
/// each guide model.
#[allow(clippy::too_many_arguments)]
pub fn panel(ui: &mut egui::Ui, tp: &mut TrackerParams, ed: &mut TrackerEdit, frame: i32, size: (u32, u32), running: bool, guides: &[(String, crate::track_guide::GuideState)]) -> Option<TrackCmd> {
    crate::sections::band(ui, "Tracks");
    ed.sync(tp.tracks.len());
    let mut cmd = None;
    ui.horizontal(|ui| {
        // Each button is also listed under a plain name, so an external agent can press it
        // (list_ui / click_ui) although it shows only an icon.
        let b = |ui: &mut egui::Ui, txt: &str, name: &str, tip: &'static str| {
            let r = ui.add_enabled(!running, egui::Button::new(txt)).on_hover_text(t(tip));
            crate::guide_ui::mark_response(ui, name, &r);
            r.clicked()
        };
        if b(ui, "◀|", "Track one frame backward", "Track the selected tracks one frame backward.") {
            cmd = Some(TrackCmd::Run { dir: -1, single: true });
        }
        if b(ui, "◀", "Track backward", "Track the selected tracks backward (Esc stops).") {
            cmd = Some(TrackCmd::Run { dir: -1, single: false });
        }
        let stop = ui.add_enabled(running, egui::Button::new("■")).on_hover_text(t("Stop tracking (Esc)."));
        crate::guide_ui::mark_response(ui, "Stop tracking", &stop);
        if stop.clicked() {
            cmd = Some(TrackCmd::Stop);
        }
        if b(ui, "▶", "Track forward", "Track the selected tracks forward (Esc stops).") {
            cmd = Some(TrackCmd::Run { dir: 1, single: false });
        }
        if b(ui, "|▶", "Track one frame forward", "Track the selected tracks one frame forward.") {
            cmd = Some(TrackCmd::Run { dir: 1, single: true });
        }
    });
    ui.horizontal(|ui| {
        let sel = ed.chosen(tp);
        if crate::guide_ui::button(ui, "Add track").on_hover_text(t("New track at the image centre (or Ctrl + click in the viewer).")).clicked() {
            let mut tr = Track::sized_for(tp.new_track_name(), size.0, size.1);
            tr.samples.insert(frame, TrackSample { pos: [size.0 as f32 / 2.0, size.1 as f32 / 2.0], error: 0.0, key: true });
            tp.tracks.push(tr);
            ed.selected.push(true);
        }
        if crate::guide_ui::button(ui, "Key").on_hover_text(t("Key frame here for the selected tracks: their pattern at this frame becomes a reference.")).clicked() {
            for &i in &sel {
                if let Some(p) = tp.tracks[i].pos_at(frame) {
                    tp.tracks[i].samples.insert(frame, TrackSample { pos: p, error: 0.0, key: true });
                }
            }
        }
        ui.add_enabled_ui(!running, |ui| {
            crate::guide_ui::menu_button(ui, "Export", |ui| {
                for (label, cornerpin, stabilize) in [
                    (t("Transform (match-move)"), false, false),
                    (t("Transform (stabilize)"), false, true),
                    (t("CornerPin (match-move, 4 tracks)"), true, false),
                    (t("CornerPin (stabilize, 4 tracks)"), true, true),
                ] {
                    if ui.button(label).clicked() {
                        cmd = Some(TrackCmd::Export { cornerpin, stabilize });
                        ui.close();
                    }
                }
            })
            .response
            .on_hover_text(t("New node keyed at every tracked frame, relative to the reference frame. CornerPin: the first four enabled tracks."));
        });
        // (not while a run follows the tracks: it holds their places in the list)
        ui.add_enabled_ui(!running, |ui| {
            crate::guide_ui::menu_button(ui, "Clear", |ui| {
                for (label, dir) in [(t("after this frame"), 1), (t("before this frame"), -1), (t("all (keys kept)"), 0)] {
                    if ui.button(label).clicked() {
                        for &i in &sel {
                            tp.tracks[i].clear_dir(frame, dir);
                        }
                        ui.close();
                    }
                }
            });
        });
    });
    // track list
    let mut remove = None;
    egui::Grid::new("trk_list").num_columns(7).striped(true).show(ui, |ui| {
        ui.label("");
        crate::guide_ui::label(ui, "name");
        ui.label("T").on_hover_text(t("Used for the translation."));
        ui.label("R").on_hover_text(t("Used for the rotation (two tracks or more)."));
        ui.label("S").on_hover_text(t("Used for the scale (two tracks or more)."));
        crate::guide_ui::label(ui, "error");
        ui.label("");
        ui.end_row();
        for (i, tr) in tp.tracks.iter_mut().enumerate() {
            ui.checkbox(&mut tr.enabled, "").on_hover_text(t("Track enabled"));
            let sel = &mut ed.selected[i];
            if ui.selectable_label(*sel, &tr.name).clicked() {
                *sel = !*sel;
            }
            ui.checkbox(&mut tr.use_t, "");
            ui.checkbox(&mut tr.use_r, "");
            ui.checkbox(&mut tr.use_s, "");
            match tr.samples.get(&frame) {
                Some(s) if s.key => crate::guide_ui::label(ui, "key"),
                Some(s) => ui.label(format!("{:.3}", s.error)),
                None => ui.weak("—"),
            };
            // a run in progress follows the tracks by their place in the list
            if ui.add_enabled(!running, egui::Button::new("✕").small()).on_hover_text(t("Delete this track")).clicked() {
                remove = Some(i);
            }
            ui.end_row();
        }
    });
    if let Some(i) = remove {
        tp.tracks.remove(i);
        ed.selected.remove(i);
    }
    if tp.tracks.is_empty() {
        ui.weak(t("Ctrl + click in the viewer to place a track on a contrasted detail, then ▶."));
    }
    if let Some(i) = ed.chosen(tp).first().copied() {
        let tr = &mut tp.tracks[i];
        ui.horizontal(|ui| {
            ui.label(fill(t("{}: pattern"), &[&tr.name]));
            let (pmax, smax) = (adam_engine::tracker::PATTERN_MAX, adam_engine::tracker::SEARCH_MAX);
            crate::numfield::add(ui, egui::DragValue::new(&mut tr.pattern[0]).speed(0.5).range(3.0..=pmax).prefix("w ")).on_hover_text(t("Half width, in pixels"));
            crate::numfield::add(ui, egui::DragValue::new(&mut tr.pattern[1]).speed(0.5).range(3.0..=pmax).prefix("h "));
            crate::guide_ui::label(ui, "search");
            crate::numfield::add(ui, egui::DragValue::new(&mut tr.search[0]).speed(0.5).range(5.0..=smax).prefix("w "));
            crate::numfield::add(ui, egui::DragValue::new(&mut tr.search[1]).speed(0.5).range(5.0..=smax).prefix("h "));
        });
    }
    crate::sections::band(ui, "Tracking");
    crate::track_guide::row(ui, &mut tp.guide, guides);
    egui::CollapsingHeader::new(t("Tracking settings")).id_salt("trk_settings").show(ui, |ui| {
        crate::knob(ui, &mut tp.error_max, 0.01..=1.0, "max error", 0.2).on_hover_text(t("A track stops when its error (1 − correlation with its pattern) goes above this."));
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "warp type");
            let label = |w: &str| match w {
                "translate_rotate" => t("translate / rotate"),
                "translate_scale" => t("translate / scale"),
                "translate_rotate_scale" => t("translate / rotate / scale"),
                "affine" => t("affine"),
                _ => t("translate"),
            };
            crate::combo::show(ui, egui::ComboBox::from_id_salt("trk_warp").selected_text(label(&tp.warp)), |ui| {
                for w in adam_engine::tracker::WARP_TYPES {
                    crate::combo::value(ui, &mut tp.warp, w.to_string(), label(w));
                }
            });
        })
        .response
        .on_hover_text(t("Deformations of the pattern followed besides its position: choose rotate / scale when the detail turns or changes size along the shot."));
        crate::guide_ui::checkbox(ui, &mut tp.adjust_luminance, "adjust for luminance changes").on_hover_text(t("Tolerates brightness and contrast changes of the pattern."));
        crate::guide_ui::checkbox(ui, &mut tp.predict, "predict motion").on_hover_text(t("Starts the search where the track's speed leads."));
        let mut g = tp.grab_every as f32;
        if crate::knob_int(ui, &mut g, 0.0..=50.0, "new pattern every (frames)", 0.0).on_hover_text(t("0: the pattern of the key frames only. Otherwise a new pattern every N frames (follows slow changes, but can drift).")).changed() {
            tp.grab_every = g.round().max(0.0) as u32;
        }
    });
    crate::sections::band(ui, "Transform");
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "transform");
        ui.selectable_value(&mut tp.mode, "none".to_string(), t("none"));
        ui.selectable_value(&mut tp.mode, "matchmove".to_string(), t("match-move")).on_hover_text(t("Moves the input like the tracks (to stick an element onto the plate)."));
        ui.selectable_value(&mut tp.mode, "stabilize".to_string(), t("stabilize")).on_hover_text(t("Cancels the motion of the tracks (the plate stays still)."));
    });
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "reference frame");
        crate::numfield::add(ui, egui::DragValue::new(&mut tp.reference_frame).speed(0.2));
        if crate::guide_ui::button(ui, "this frame").clicked() {
            tp.reference_frame = frame;
        }
    })
    .response
    .on_hover_text(t("Frame where the transform is the identity."));
    crate::geo_ui::warp_filter_combo(ui, "trk_filter", &mut tp.filter);
    crate::guide_ui::checkbox(ui, &mut tp.black_outside, "black outside");
    crate::geo_ui::motion_blur_ui(ui, "trk_shutter_mode", &mut tp.motion_samples, &mut tp.shutter, &mut tp.shutter_mode, &mut tp.shutter_offset);
    if let Some((d, rot, sc, _)) = tp.motion(frame) {
        ui.weak(fill(t("at this frame: translate {} {}, rotate {}°, scale {}"), &[&format!("{:.2}", d[0]), &format!("{:.2}", d[1]), &format!("{:.3}", rot), &format!("{:.4}", sc)]));
    }
    cmd
}

/// The tracks that stopped during a run, each with its frame and why: "track1 at frame 3
/// (error 0.431 above the limit), track4 at frame 113 (…)".
pub fn lost_text(lost: &[LostTrack]) -> String {
    lost.iter()
        .map(|l| match l.why {
            Lost::Error(e) => fill(t("{} at frame {} (error {} above the limit)"), &[&l.name, &l.frame, &format!("{e:.3}")]),
            Lost::NotFound => fill(t("{} at frame {} (nothing like its pattern in its search area)"), &[&l.name, &l.frame]),
            Lost::Jump(d) => fill(t("{} at frame {} (the match jumped {} px away from where its motion led: another detail that looks the same?)"), &[&l.name, &l.frame, &format!("{d:.0}")]),
            Lost::Deformed(r) => fill(t("{} at frame {} (the surface's outline changed {}× in area in one frame, or turned over: the fit took hold of something else)"), &[&l.name, &l.frame, &format!("{r:.2}")]),
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// The frames each track got no position on during a guided run: "track1 4 frames, track3 1
/// frame" (a planar run: "12 frames").
pub fn gaps_text(gaps: &[(String, u32)]) -> String {
    gaps.iter()
        .map(|(name, n)| if name.is_empty() { fill(t("{} frame(s)"), &[n]) } else { fill(t("{} {} frame(s)"), &[name, n]) })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Whether putting the graph `after` in place of `before` (an undo, a redo) changes node `node`,
/// the one a run follows: the run holds places in its lists, so it must stop first.
pub fn run_node_changed(before: &adam_engine::Graph, after: &adam_engine::Graph, node: usize) -> bool {
    before.get(node).map(|n| (n.uid, &n.kind)) != after.get(node).map(|n| (n.uid, &n.kind))
}

/// The node a job running over several frames writes into, as it was when the job started: its
/// place, its uid and the scene it belongs to. A scene opened meanwhile can have another node at
/// that place, which the job's result must not go into.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RunTarget {
    pub node: usize,
    pub uid: u64,
    pub session: u64,
}

impl RunTarget {
    /// Node `node` of the graph `g` of scene `session`.
    pub fn of(g: &adam_engine::Graph, session: u64, node: usize) -> Option<RunTarget> {
        g.get(node).map(|n| RunTarget { node, uid: n.uid, session })
    }

    /// Where the node is now in the graph `g` of scene `session`: None when that is another
    /// scene, or the node is gone.
    pub fn find(&self, g: &adam_engine::Graph, session: u64) -> Option<usize> {
        if session != self.session {
            return None;
        }
        if g.get(self.node).is_some_and(|n| n.uid == self.uid) {
            return Some(self.node);
        }
        g.ids().find(|&i| g.get(i).is_some_and(|n| n.uid == self.uid))
    }
}

/// Tracking in progress, one frame per interface update (the viewer follows).
pub struct TrackRunUi {
    /// The node the run writes into: the run stops when it is not at its place any more.
    pub target: RunTarget,
    pub run: Box<dyn adam_engine::tracker::StepRun>,
    pub single: bool,
    pub frames: i32,
    /// Last frame of the sequence in the tracking direction.
    pub limit: i32,
    /// First frame and start time, for the progress bar.
    pub start: i32,
    pub t0: std::time::Instant,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One frame of the panel with `events`: where the delete buttons of the tracks are drawn.
    fn frame(ctx: &egui::Context, tp: &mut TrackerParams, ed: &mut TrackerEdit, running: bool, events: Vec<egui::Event>) -> Vec<egui::Rect> {
        let raw = egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(Pos2::ZERO, egui::vec2(900.0, 700.0))), events, ..Default::default() };
        let out = crate::test_frame(ctx, raw, |ui| {
            let _ = panel(ui, tp, ed, 1, (100, 100), running, &[]);
        });
        let nodes = out.platform_output.accesskit_update.map(|u| u.nodes).unwrap_or_default();
        nodes
            .iter()
            .filter(|(_, n)| n.label() == Some("✕"))
            .filter_map(|(_, n)| n.bounds())
            .map(|b| egui::Rect::from_min_max(egui::pos2(b.x0 as f32, b.y0 as f32), egui::pos2(b.x1 as f32, b.y1 as f32)))
            .collect()
    }

    /// The tracks left after a click on the first track's delete button.
    fn tracks_after_delete_click(running: bool) -> usize {
        let ctx = egui::Context::default();
        crate::theme::install_fonts(&ctx);
        ctx.enable_accesskit();
        let mut tp = TrackerParams::default();
        for _ in 0..2 {
            let mut tr = Track::sized_for(tp.new_track_name(), 100, 100);
            tr.samples.insert(1, TrackSample { pos: [50.0, 50.0], error: 0.0, key: true });
            tp.tracks.push(tr);
        }
        let mut ed = TrackerEdit::default();
        let crosses = frame(&ctx, &mut tp, &mut ed, running, vec![]);
        assert_eq!(crosses.len(), 2, "one delete button per track");
        let at = crosses[0].center();
        let button =
            |pressed| egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: egui::Modifiers::NONE };
        frame(&ctx, &mut tp, &mut ed, running, vec![egui::Event::PointerMoved(at)]);
        frame(&ctx, &mut tp, &mut ed, running, vec![button(true)]);
        frame(&ctx, &mut tp, &mut ed, running, vec![button(false)]);
        frame(&ctx, &mut tp, &mut ed, running, vec![]);
        tp.tracks.len()
    }

    /// A track is deleted by its ✕, but not while a tracking runs: the run indexes the tracks
    /// it follows, and a track taken from under it made it read past the list.
    #[test]
    fn no_track_is_deleted_while_tracking_runs() {
        assert_eq!(tracks_after_delete_click(false), 1);
        assert_eq!(tracks_after_delete_click(true), 2);
    }

    /// An undo or redo that changes the node a run follows (a track less, say) stops the run;
    /// one that leaves that node as it is does not.
    #[test]
    fn an_undo_that_changes_the_tracked_node_stops_the_run() {
        let mut before = adam_engine::Graph::default();
        let mut tp = TrackerParams::default();
        tp.tracks.push(Track::sized_for(tp.new_track_name(), 100, 100));
        tp.tracks.push(Track::sized_for(tp.new_track_name(), 100, 100));
        let node = before.add("Tracker1", adam_engine::NodeKind::Tracker(Box::new(tp)), vec![None], [0.0, 0.0]);
        let other = before.add("Grade1", adam_engine::NodeKind::ColorGrade(Box::default()), vec![None, None], [0.0, 100.0]);
        let mut same = before.clone();
        if let Some(n) = same.get_mut(other) {
            n.pos = [50.0, 100.0];
        }
        assert!(!run_node_changed(&before, &same, node));
        let mut fewer = before.clone();
        if let Some(adam_engine::NodeKind::Tracker(tp)) = fewer.get_mut(node).map(|n| &mut n.kind) {
            tp.tracks.pop();
        }
        assert!(run_node_changed(&before, &fewer, node));
        assert!(run_node_changed(&before, &adam_engine::Graph::default(), node));
    }

    /// A job's node is found again in its own scene, even moved in the list; never in another
    /// scene, though a node of that scene sits at the same place.
    #[test]
    fn a_job_finds_its_node_in_its_own_scene_only() {
        let mut g = adam_engine::Graph::default();
        let a = g.add("Grade1", adam_engine::NodeKind::ColorGrade(Box::default()), vec![None, None], [0.0, 0.0]);
        let tracker = g.add("CameraTracker1", adam_engine::NodeKind::CameraTracker(Box::default()), vec![None], [0.0, 100.0]);
        let target = RunTarget::of(&g, 7, tracker).unwrap();
        assert_eq!(target.find(&g, 7), Some(tracker));
        // another scene opened meanwhile, with a node at the same place
        let mut other = adam_engine::Graph::default();
        other.add("Grade1", adam_engine::NodeKind::ColorGrade(Box::default()), vec![None, None], [0.0, 0.0]);
        let there = other.add("CameraTracker1", adam_engine::NodeKind::CameraTracker(Box::default()), vec![None], [0.0, 100.0]);
        assert_eq!(there, tracker);
        assert_eq!(target.find(&other, 8), None);
        // the same scene, the node deleted
        g.remove(tracker);
        assert_eq!(target.find(&g, 7), None);
        let _ = a;
    }
}
