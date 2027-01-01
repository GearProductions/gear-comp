//! CameraTracker panel (automatic tracking, solve, tracks and their errors, scene placement,
//! outputs) and its viewer layer: the tracks at the current frame, their recent trail, the
//! solved points reprojected; a click selects the nearest track (Shift adds to the selection),
//! the track a click would pick ringed under the pointer.

use crate::i18n::{fill, t};
use adam_engine::camtrack::{CameraTrackerParams, FOCAL_MODES, MASK_MODES, MOTIONS};
use eframe::egui::{self, Color32, Pos2, Stroke};
use std::collections::BTreeSet;

/// What the panel asks the application to do.
#[derive(Clone, Debug, PartialEq)]
pub enum CamCmd {
    /// Tracks the whole range automatically, from its first frame.
    Track,
    Stop,
    /// Solves the camera (in the background).
    Solve,
    /// Bundle adjustment again from the current solve.
    Refine,
    /// Calls the solve off.
    StopSolve,
    /// New Camera node (and LensDistortion when distortion was solved).
    CreateCamera,
    /// New Axis node at each selected track's point.
    Locators,
    ExportUsd,
}

#[derive(Default)]
pub struct CamTrackEdit {
    /// Selected tracks (indices).
    pub selected: BTreeSet<usize>,
    /// Tracks whose error is above this are deleted by "Delete above".
    pub error_limit: f32,
    /// Real distance between the two selected points, for the scale.
    pub distance: f32,
    pub message: String,
}

fn motion_label(m: &str) -> &'static str {
    match m {
        "free" => t("free move"),
        "rotation" => t("rotation only (tripod)"),
        _ => t("automatic"),
    }
}

fn focal_label(m: &str) -> &'static str {
    match m {
        "approximate" => t("approximate"),
        "known" => t("known"),
        _ => t("unknown"),
    }
}

/// How far (screen pixels) from a track's point a click still picks it.
const PICK_RADIUS: f32 = 20.0;

fn mask_label(m: &str) -> &'static str {
    match m {
        "inverted" => t("alpha inverted"),
        "none" => t("none"),
        _ => t("alpha"),
    }
}

impl CamTrackEdit {
    fn keep_valid(&mut self, n: usize) {
        self.selected.retain(|&i| i < n);
        if self.error_limit <= 0.0 {
            self.error_limit = 2.0;
        }
        if self.distance <= 0.0 {
            self.distance = 1.0;
        }
    }

    /// Viewer layer. Image coordinates of the viewer are y down; tracks are y up.
    #[allow(clippy::too_many_arguments)]
    pub fn ui(
        &mut self,
        ctx: &egui::Context,
        resp: &egui::Response,
        painter: &egui::Painter,
        cp: &CameraTrackerParams,
        frame: i32,
        size: (u32, u32),
        to_img: &dyn Fn(Pos2) -> [f32; 2],
        to_scr: &dyn Fn([f32; 2]) -> Pos2,
    ) {
        self.keep_valid(cp.tracks.len());
        let hf = size.1 as f32;
        let up2img = |p: [f32; 2]| [p[0], hf - p[1]];
        let solve = cp.solve.as_deref();
        let yellow = Color32::from_rgb(255, 210, 60);
        // the track a click picks: the nearest at this frame, within PICK_RADIUS
        let pick = |m: Pos2| {
            cp.tracks
                .iter()
                .enumerate()
                .filter_map(|(i, tr)| tr.at(frame).map(|p| (i, to_scr(up2img(p)).distance(m))))
                .filter(|c| c.1 < PICK_RADIUS)
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|c| c.0)
        };
        let hovered = resp.hover_pos().and_then(pick);
        for (i, tr) in cp.tracks.iter().enumerate() {
            let Some(p) = tr.at(frame) else { continue };
            let sel = self.selected.contains(&i);
            let err = solve.and_then(|s| s.track_error.get(i).copied()).filter(|e| *e >= 0.0);
            // light grey while tracked (before any solve), then by error: green below 1 px,
            // orange to 3 px, red above; grey left out of the solve
            let green = Color32::from_rgb(90, 210, 120);
            let col = if sel {
                yellow
            } else {
                match (solve, err) {
                    (None, _) => Color32::from_gray(200),
                    (Some(_), Some(e)) if e < 1.0 => green,
                    (Some(_), Some(e)) if e < 3.0 => Color32::from_rgb(240, 150, 50),
                    (Some(_), Some(_)) => Color32::from_rgb(235, 60, 60),
                    (Some(_), None) => Color32::from_gray(150),
                }
            };
            let c = to_scr(up2img(p));
            if cp.show_tracks {
                let trail: Vec<Pos2> = ((frame - 10).max(tr.first)..=frame).filter_map(|f| tr.at(f)).map(|q| to_scr(up2img(q))).collect();
                if trail.len() > 1 {
                    painter.add(egui::Shape::line(trail, Stroke::new(1.0, col.gamma_multiply(0.6))));
                }
                painter.circle_stroke(c, if sel { 4.0 } else { 2.5 }, Stroke::new(1.2, col));
            }
            if cp.show_points {
                if let Some(q) = solve.and_then(|s| s.reproject(i, frame)) {
                    let r = to_scr(up2img(q));
                    let red = Color32::from_rgb(235, 70, 70);
                    painter.line_segment([r - egui::vec2(3.0, 0.0), r + egui::vec2(3.0, 0.0)], Stroke::new(1.0, red));
                    painter.line_segment([r - egui::vec2(0.0, 3.0), r + egui::vec2(0.0, 3.0)], Stroke::new(1.0, red));
                }
            }
            if sel {
                painter.text(
                    c + egui::vec2(6.0, -6.0),
                    egui::Align2::LEFT_BOTTOM,
                    format!("{i}{}", err.map_or(String::new(), |e| format!("  {e:.2} px"))),
                    egui::FontId::proportional(11.0),
                    yellow,
                );
            }
        }
        // the track under the pointer: ringed in cyan, its number shown, a pointing hand
        if let Some(i) = hovered {
            let cyan = Color32::from_rgb(120, 220, 255);
            if let Some(p) = cp.tracks[i].at(frame) {
                let c = to_scr(up2img(p));
                painter.circle_stroke(c, 7.0, Stroke::new(1.5, cyan));
                if !self.selected.contains(&i) {
                    painter.text(
                        c + egui::vec2(9.0, -9.0),
                        egui::Align2::LEFT_BOTTOM,
                        format!("{i}"),
                        egui::FontId::proportional(11.0),
                        cyan,
                    );
                }
            }
            ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        // a click selects the nearest track at this frame (Shift: adds or removes)
        if resp.clicked() {
            if let Some(m) = ctx.input(|i| i.pointer.interact_pos()) {
                let shift = ctx.input(|i| i.modifiers.shift);
                let _ = to_img;
                match pick(m) {
                    Some(i) => {
                        if shift {
                            if !self.selected.remove(&i) {
                                self.selected.insert(i);
                            }
                        } else {
                            self.selected.clear();
                            self.selected.insert(i);
                        }
                    }
                    _ if !shift => self.selected.clear(),
                    _ => {}
                }
            }
        }
    }
}

/// The frame errors as bars (the current frame marked); a click there goes to that frame.
fn frame_error_plot(ui: &mut egui::Ui, errors: &std::collections::BTreeMap<i32, f32>, frame: i32) -> Option<i32> {
    let (first, last) = (*errors.keys().next()?, *errors.keys().next_back()?);
    let w = ui.available_width().max(60.0);
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, 44.0), egui::Sense::click());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, 2.0, Color32::from_gray(28));
    let max = errors.values().fold(1.0f32, |m, e| m.max(*e));
    let n = (last - first + 1).max(1) as f32;
    let x_of = |f: i32| rect.min.x + (f - first) as f32 / n * rect.width();
    let bw = (rect.width() / n).max(1.0);
    for (f, e) in errors {
        let h = e / max * (rect.height() - 4.0);
        let col = if *e < 1.0 {
            Color32::from_rgb(90, 180, 110)
        } else if *e < 3.0 {
            Color32::from_rgb(220, 140, 50)
        } else {
            Color32::from_rgb(220, 60, 60)
        };
        p.rect_filled(egui::Rect::from_min_max(egui::pos2(x_of(*f), rect.max.y - h), egui::pos2(x_of(*f) + bw, rect.max.y)), 0.0, col);
    }
    if (first..=last).contains(&frame) {
        let x = x_of(frame) + bw / 2.0;
        p.line_segment([egui::pos2(x, rect.min.y), egui::pos2(x, rect.max.y)], Stroke::new(1.0, Color32::WHITE));
    }
    p.text(
        rect.min + egui::vec2(4.0, 2.0),
        egui::Align2::LEFT_TOP,
        format!("{max:.2} px"),
        egui::FontId::proportional(10.0),
        Color32::from_gray(190),
    );
    if resp.clicked() {
        let x = resp.interact_pointer_pos()?.x;
        return Some(first + ((x - rect.min.x) / rect.width() * n) as i32);
    }
    resp.on_hover_text(t("Reprojection error of each frame (rms, pixels); click to go to a frame."));
    None
}

/// Panel. `running`: an automatic tracking is in progress; `solving`: a solve runs, with how far
/// it is (None when it cannot tell: a Refine).
#[allow(clippy::too_many_arguments)]
pub fn panel(
    ui: &mut egui::Ui,
    cp: &mut CameraTrackerParams,
    ed: &mut CamTrackEdit,
    frame: i32,
    size: (u32, u32),
    running: bool,
    solving: Option<Option<f32>>,
    goto: &mut Option<i32>,
) -> Option<CamCmd> {
    ed.keep_valid(cp.tracks.len());
    let mut cmd = None;
    let busy = running || solving.is_some();
    crate::sections::band(ui, "Automatic tracking");
    ui.horizontal(|ui| {
        if crate::guide_ui::button_enabled(ui, !busy, "Auto track")
            .on_hover_text(t("Tracks points automatically over the whole range, from its first frame (Esc stops). The tracks there are replaced."))
            .clicked()
        {
            cmd = Some(CamCmd::Track);
        }
        if ui.add_enabled(running, egui::Button::new("■")).on_hover_text(t("Stop tracking (Esc).")).clicked() {
            cmd = Some(CamCmd::Stop);
        }
        let here = cp.tracks.iter().filter(|tr| tr.at(frame).is_some()).count();
        ui.weak(fill(t("{} tracks, {} at this frame"), &[&cp.tracks.len(), &here]));
    });
    egui::CollapsingHeader::new(t("Tracking settings")).id_salt("ct_settings").show(ui, |ui| {
        let mut n = cp.features as f32;
        if crate::knob_int(ui, &mut n, 20.0..=2000.0, "tracks at once", 400.0)
            .on_hover_text(t("Points followed at the same time; new ones replace those that end."))
            .changed()
        {
            cp.features = n.max(8.0) as u32;
        }
        crate::knob(ui, &mut cp.pattern, 0.0..=60.0, "pattern size", 0.0)
            .on_hover_text(t("Half size of the pattern followed, in pixels of the plate (0: from the plate size)."));
        crate::knob(ui, &mut cp.search, 0.0..=400.0, "search", 0.0)
            .on_hover_text(t("Largest motion between two frames, in pixels of the plate (0: from the plate size)."));
        crate::knob(ui, &mut cp.error_max, 0.01..=1.0, "max error", 0.25)
            .on_hover_text(t("A track ends when its error (1 − correlation with its pattern) goes above this."));
        let mut m = cp.min_length as f32;
        if crate::knob_int(ui, &mut m, 2.0..=100.0, "min length (frames)", 10.0)
            .on_hover_text(t("Shorter tracks are left out of the solve."))
            .changed()
        {
            cp.min_length = m.max(2.0) as u32;
        }
        crate::knob(ui, &mut cp.jump, 0.5..=20.0, "jump (px)", 3.0).on_hover_text(t(
            "A track is cut where its motion changes by more than this from one frame to the next (a detail sliding onto another).",
        ));
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "mask");
            crate::combo::show(ui, egui::ComboBox::from_id_salt("ct_mask").selected_text(mask_label(&cp.mask)), |ui| {
                for m in MASK_MODES {
                    crate::combo::value(ui, &mut cp.mask, m.to_string(), mask_label(m));
                }
            });
        })
        .response
        .on_hover_text(t("The mask input marks what moves (people, cars): no point is tracked there."));
    });
    crate::sections::band(ui, "Solve");
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "focal length");
        crate::combo::show(ui, egui::ComboBox::from_id_salt("ct_focal").selected_text(focal_label(&cp.focal_mode)), |ui| {
            for m in FOCAL_MODES {
                crate::combo::value(ui, &mut cp.focal_mode, m.to_string(), focal_label(m));
            }
        });
    })
    .response
    .on_hover_text(t("Unknown: solved. Approximate: the lens's marked focal length, solved near it. Known: held."));
    if cp.focal_mode != "unknown" {
        crate::knob(ui, &mut cp.focal, 4.0..=300.0, "focal length (mm)", 35.0);
    }
    crate::knob(ui, &mut cp.haperture, 4.0..=70.0, "film back width (mm)", 24.576)
        .on_hover_text(t("Width of the sensor area the plate covers: turns the focal length into millimetres."));
    let mut d = cp.distortion as f32;
    if crate::knob_int(ui, &mut d, 0.0..=2.0, "distortion terms", 1.0)
        .on_hover_text(t("Radial distortion solved: 0 none, 1 (k1), 2 (k1, k2)."))
        .changed()
    {
        cp.distortion = d.clamp(0.0, 2.0) as u32;
    }
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "camera motion");
        crate::combo::show(ui, egui::ComboBox::from_id_salt("ct_motion").selected_text(motion_label(&cp.motion)), |ui| {
            for m in MOTIONS {
                crate::combo::value(ui, &mut cp.motion, m.to_string(), motion_label(m));
            }
        });
    })
    .response
    .on_hover_text(t("Automatic: a shot a rotation explains (a tripod pan) is solved as a pure rotation, others as a free move."));
    ui.horizontal(|ui| {
        if crate::guide_ui::button_enabled(ui, !busy && !cp.tracks.is_empty(), "Solve")
            .on_hover_text(t(
                "Short and jumping tracks left out, then the camera, its lens and the points solved (on every core, in the background).",
            ))
            .clicked()
        {
            cmd = Some(CamCmd::Solve);
        }
        if crate::guide_ui::button_enabled(ui, !busy && cp.solve.is_some(), "Refine")
            .on_hover_text(t("Bundle adjustment again from the current solve (after deleting tracks, or with other lens settings)."))
            .clicked()
        {
            cmd = Some(CamCmd::Refine);
        }
        if crate::guide_ui::button_enabled(ui, matches!(solving, Some(Some(_))), "Stop solve")
            .on_hover_text(t("Stops the solve; the camera is not solved."))
            .clicked()
        {
            cmd = Some(CamCmd::StopSolve);
        }
    });
    match solving {
        Some(Some(f)) => {
            ui.add(egui::ProgressBar::new(f).text(fill(t("solving… {} %"), &[&((f * 100.0).round() as i32)])).animate(true));
        }
        Some(None) => {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.weak(t("solving…"));
            });
        }
        None => {}
    }
    if let Some(s) = cp.solve.as_deref() {
        let mm = s.focal * cp.haperture as f64 / s.width.max(1) as f64;
        let solved = s.points.iter().filter(|p| p.is_some()).count();
        ui.label(fill(
            t("solve: {} px rms, focal length {} px ({} mm), {} frames, {} points"),
            &[&format!("{:.3}", s.rms), &format!("{:.1}", s.focal), &format!("{mm:.2}"), &s.poses.len(), &solved],
        ));
        if s.focal_sigma > 0.0 {
            ui.weak(fill(t("focal length known within ± {} px"), &[&format!("{:.1}", s.focal_sigma)]));
        }
        if s.focal_sigma != 0.0 {
            if s.focal_sigma < 0.0 || s.focal_sigma > 0.05 * s.focal {
                ui.colored_label(Color32::from_rgb(240, 150, 50), t("The shot hardly shows the focal length: give it if it is known."));
            }
        }
        ui.weak(if s.rotation_only { t("rotation only: the points are directions, without depth") } else { t("free move") });
        if s.k1 != 0.0 || s.k2 != 0.0 {
            ui.weak(fill(t("distortion k1 {}, k2 {}"), &[&format!("{:.4}", s.k1), &format!("{:.4}", s.k2)]));
        }
        if let Some(f) = frame_error_plot(ui, &s.frame_error, frame) {
            *goto = Some(f);
        }
        egui::CollapsingHeader::new(t("Solve log")).id_salt("ct_log").show(ui, |ui| {
            for l in &s.log {
                ui.weak(l);
            }
        });
    } else if !cp.tracks.is_empty() {
        ui.weak(t("Not solved yet."));
    }
    crate::sections::band(ui, "Tracks and errors");
    ui.horizontal(|ui| {
        ui.label(fill(t("{} selected"), &[&ed.selected.len()]));
        if crate::guide_ui::button_enabled(ui, !busy && !ed.selected.is_empty(), "Delete selected").clicked() {
            let v: Vec<usize> = ed.selected.iter().copied().collect();
            cp.delete_tracks(&v);
            ed.selected.clear();
        }
        if crate::guide_ui::button(ui, "Clear selection").clicked() {
            ed.selected.clear();
        }
    });
    if let Some(track_error) = cp.solve.as_deref().map(|s| s.track_error.clone()) {
        ui.horizontal(|ui| {
            crate::numfield::add(ui, egui::DragValue::new(&mut ed.error_limit).speed(0.05).range(0.1..=50.0).suffix(" px"));
            let worse: Vec<usize> = track_error.iter().enumerate().filter(|(_, e)| **e > ed.error_limit).map(|(i, _)| i).collect();
            if ui
                .add_enabled(!busy && !worse.is_empty(), egui::Button::new(fill(t("Delete the {} above"), &[&worse.len()])))
                .on_hover_text(t("Deletes the tracks whose error is above this; then Refine."))
                .clicked()
            {
                cp.delete_tracks(&worse);
                ed.selected.clear();
            }
            if crate::guide_ui::button_enabled(ui, !worse.is_empty(), "Select them").clicked() {
                ed.selected = worse.into_iter().collect();
            }
        });
        // the worst tracks
        let mut worst: Vec<(usize, f32)> = track_error.iter().copied().enumerate().filter(|(_, e)| *e >= 0.0).collect();
        worst.sort_by(|a, b| b.1.total_cmp(&a.1));
        egui::CollapsingHeader::new(t("Worst tracks")).id_salt("ct_worst").show(ui, |ui| {
            egui::Grid::new("ct_worst_grid").num_columns(3).striped(true).show(ui, |ui| {
                for (i, e) in worst.iter().take(15) {
                    let sel = ed.selected.contains(i);
                    if ui.selectable_label(sel, format!("#{i}")).clicked() {
                        if sel {
                            ed.selected.remove(i);
                        } else {
                            ed.selected.insert(*i);
                        }
                    }
                    ui.label(format!("{e:.2} px"));
                    let tr = &cp.tracks[*i];
                    ui.weak(fill(t("frames {} to {}"), &[&tr.first, &tr.last()]));
                    ui.end_row();
                }
            });
        });
    }
    crate::sections::band(ui, "Scene");
    ui.weak(t("Click a track's point in the viewer to select it (Shift + click adds or removes one); the selected points turn yellow."));
    let sel: Vec<usize> = ed.selected.iter().copied().collect();
    let solved = cp.solve.is_some();
    // why a placement button is off: no solve yet, or not the points it needs
    let why = |need: usize| -> Option<String> {
        if !solved {
            Some(t("Solve first: the points need their 3D positions.").to_string())
        } else if sel.len() != need {
            Some(fill(t("Select exactly {} points (now {})."), &[&need, &sel.len()]))
        } else {
            None
        }
    };
    let count = |ui: &mut egui::Ui, text: &str, need: usize| {
        let done = sel.len() == need;
        let col = if done { Color32::from_rgb(90, 210, 120) } else { ui.visuals().weak_text_color() };
        ui.colored_label(col, fill(text, &[&sel.len(), &need]));
    };
    egui::Grid::new("ct_scene_grid").num_columns(2).show(ui, |ui| {
        let off = why(3);
        if crate::guide_ui::button_enabled(ui, off.is_none(), "Ground plane")
            .on_hover_text(t("The three selected points lie on the ground (y = 0), the first one at the origin."))
            .on_disabled_hover_text(off.unwrap_or_default())
            .clicked()
        {
            ed.message = cp.set_ground(sel[0], sel[1], sel[2]).err().unwrap_or_default();
        }
        count(ui, t("Click 3 points on the ground (Shift + click to add): {} / {}"), 3);
        ui.end_row();
        let off = why(1);
        if crate::guide_ui::button_enabled(ui, off.is_none(), "Origin")
            .on_hover_text(t("The selected point at the origin."))
            .on_disabled_hover_text(off.unwrap_or_default())
            .clicked()
        {
            ed.message = cp.set_origin(sel[0]).err().unwrap_or_default();
        }
        count(ui, t("Click 1 point for the origin: {} / {}"), 1);
        ui.end_row();
        let off = why(2);
        if crate::guide_ui::button_enabled(ui, off.is_none(), "Scale")
            .on_hover_text(t("The two selected points this far apart (scene units: metres for a USD export)."))
            .on_disabled_hover_text(off.unwrap_or_default())
            .clicked()
        {
            ed.message = cp.set_scale(sel[0], sel[1], ed.distance as f64).err().unwrap_or_default();
        }
        ui.horizontal(|ui| {
            count(ui, t("Click 2 points a known distance apart: {} / {}, distance"), 2);
            crate::numfield::add(ui, egui::DragValue::new(&mut ed.distance).speed(0.01).range(0.001..=100000.0));
        });
        ui.end_row();
    });
    if crate::guide_ui::button_enabled(ui, solved, "Reset")
        .on_hover_text(t("The scene as solved (no ground, origin or scale)."))
        .on_disabled_hover_text(t("Solve first: the points need their 3D positions."))
        .clicked()
    {
        cp.scene = Default::default();
    }
    if !ed.message.is_empty() {
        ui.colored_label(Color32::from_rgb(240, 150, 50), crate::i18n::t_dyn(&ed.message));
    }
    crate::sections::band(ui, "Output");
    ui.horizontal(|ui| {
        crate::guide_ui::checkbox(ui, &mut cp.show_tracks, "tracks");
        crate::guide_ui::checkbox(ui, &mut cp.show_points, "points reprojected");
    });
    ui.horizontal(|ui| {
        if crate::guide_ui::button_enabled(ui, solved && !busy, "Create Camera")
            .on_hover_text(t("A Camera node animated with the solve (and a LensDistortion node when distortion was solved)."))
            .clicked()
        {
            cmd = Some(CamCmd::CreateCamera);
        }
        if crate::guide_ui::button_enabled(ui, solved && !sel.is_empty(), "Locators")
            .on_hover_text(t("An Axis node at each selected point, to place things on the plate."))
            .clicked()
        {
            cmd = Some(CamCmd::Locators);
        }
        if crate::guide_ui::button_enabled(ui, solved && !busy, "Export USD…")
            .on_hover_text(t("The camera and the points as a USD scene (.usda)."))
            .clicked()
        {
            cmd = Some(CamCmd::ExportUsd);
        }
    });
    let _ = size;
    cmd
}
