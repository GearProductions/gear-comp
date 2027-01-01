//! Editing Roto node shapes in the viewer:
//! V Bézier tool (click = point, click-drag = tangents, click on the first point or Enter
//! = close), Q / Esc selection; drag a point, a tangent (Ctrl: broken tangents)
//! or the inside of a shape; Ctrl+Alt+click on the outline adds a point; Delete erases.
//! Z smooth (tangents opened), Shift+Z sharp; E pushes the feather outward, Shift+E
//! removes it; Ctrl+drag a point (or drag its feather point) sets its feather.
//! With no point selected, Z / E act on the whole selected shape.
//! Drag in empty space: point selection rectangle (Shift: add / remove); dragging a
//! point of the selection moves them all; Delete, Z, E act on all selected points.
//! V again cycles the shape tools: Bézier, B-spline, ellipse, rectangle (S too, while one is
//! active); ellipse and rectangle are dragged out (Shift: circle, square). Ctrl+drag with the
//! Bézier tool sketches a shape. Ctrl+A selects every point. Several points (or a whole shape)
//! selected: a transform box around them, or a jack (T switches); Shift keeps the proportions
//! and turns by 15° steps; Ctrl+Shift+drag moves the centre of the transform. On a B-spline,
//! Ctrl+Shift+drag a point sets its tension (Z: softer, Shift+Z: through the point).

use crate::i18n::{fill, t};
use crate::shortcuts::{self as keys, Act};
use adam_engine::{Affine2, Lifetime, RotoPoint, RotoShape, ROTO_TENSION_MAX};
use eframe::egui::{self, Color32, Pos2, Stroke, Vec2};

/// Shape creation tools, in the order V cycles them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShapeTool {
    #[default]
    Bezier,
    BSpline,
    Ellipse,
    Rectangle,
}

impl ShapeTool {
    pub const ALL: [ShapeTool; 4] = [ShapeTool::Bezier, ShapeTool::BSpline, ShapeTool::Ellipse, ShapeTool::Rectangle];

    pub fn next(self) -> ShapeTool {
        let k = ShapeTool::ALL.iter().position(|&t| t == self).unwrap_or(0);
        ShapeTool::ALL[(k + 1) % ShapeTool::ALL.len()]
    }

    /// Panel label (with its key).
    pub fn label(self) -> &'static str {
        match self {
            ShapeTool::Bezier => "Bezier (V)",
            ShapeTool::BSpline => "B-Spline (V)",
            ShapeTool::Ellipse => "Ellipse (V)",
            ShapeTool::Rectangle => "Rectangle (V)",
        }
    }

    /// Base of a new shape's name.
    fn base_name(self) -> &'static str {
        match self {
            ShapeTool::Bezier => "Bezier",
            ShapeTool::BSpline => "Bspline",
            ShapeTool::Ellipse => "Ellipse",
            ShapeTool::Rectangle => "Rectangle",
        }
    }

    /// Dragged out as a box (ellipse, rectangle) rather than placed point by point.
    pub fn dragged(self) -> bool {
        matches!(self, ShapeTool::Ellipse | ShapeTool::Rectangle)
    }
}

/// How the selection's transform shows: a box around it, or a jack at its centre (T).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum XformStyle {
    #[default]
    Box,
    Jack,
}

/// A part of the transform box or jack that the mouse drags.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Handle {
    /// Box corner or edge middle: (x side, y side) each -1, 0 or 1; the opposite side stays.
    Scale(i8, i8),
    /// Rotation (box: the handle above it; jack: its ring).
    Rotate,
    /// Jack: its centre moves the selection.
    Move,
    /// Jack: the end of its x (0) or y (1) axis scales along it.
    Axis(u8),
}

/// A transform drag in progress: the selection as it was, where the drag started.
struct XformDrag {
    handle: Handle,
    start: [f32; 2],
    pivot: [f32; 2],
    /// box, image pixels (x0, y0, x1, y1), at the start
    bbox: [f32; 4],
    points: Vec<(usize, usize, RotoPoint)>,
}

/// Pick radius of a point or handle, in screen pixels.
const HIT: f32 = 8.0;

#[derive(Clone, Copy)]
enum Drag {
    Point(usize, usize),
    TanIn(usize, usize),
    TanOut(usize, usize),
    Shape(usize),
    /// Feather point (Ctrl+drag on the point, or drag the feather handle).
    Feather(usize, usize),
    /// Point just placed: dragging it pulls its two tangents.
    NewTangent(usize, usize),
    /// All points of the multiple selection.
    Multi,
    /// B-spline point: Ctrl+Shift+drag sets its tension (horizontal).
    Tension(usize, usize),
}

#[derive(Default)]
pub struct RotoEdit {
    /// Edited Roto node (the state resets when the node changes).
    pub node: Option<usize>,
    /// Bézier tool active (V): clicks place points on `shape`.
    pub creating: bool,
    pub shape: Option<usize>,
    pub point: Option<usize>,
    drag: Option<Drag>,
    last_img: [f32; 2],
    /// Multiple selection (shape, point); selection rectangle in progress (screen start corner).
    pub multi: Vec<(usize, usize)>,
    marquee: Option<Pos2>,
    /// The shape tool V starts (and cycles).
    pub tool: ShapeTool,
    /// Ellipse / rectangle tool active: a drag draws a shape; the drag's start (image pixels).
    pub boxing: bool,
    box_from: Option<[f32; 2]>,
    /// Ctrl+drag with the Bézier tool: the path drawn so far (image pixels).
    sketch: Option<Vec<[f32; 2]>>,
    /// Transform of the selection: box or jack (T), its centre moved by Ctrl+Shift+drag
    /// (None: the middle of the selection), the drag in progress.
    pub xform: XformStyle,
    pivot: Option<[f32; 2]>,
    pivot_drag: bool,
    xdrag: Option<XformDrag>,
    /// The selection the pivot was set for (a new selection puts it back in the middle).
    pivot_for: Vec<(usize, usize)>,
    /// What was deleted, in order: (None, shape) a shape, (Some(shape), point) a point. The caller
    /// moves the node's curves the same way (`take_removed`): they are kept by number.
    pub removed: Vec<(Option<usize>, usize)>,
}

fn add(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] + b[0], a[1] + b[1]]
}
fn sub(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] - b[0], a[1] - b[1]]
}
fn len(a: [f32; 2]) -> f32 {
    (a[0] * a[0] + a[1] * a[1]).sqrt()
}

/// Point in a polygon (even-odd).
fn inside(pl: &[[f32; 2]], p: [f32; 2]) -> bool {
    let mut c = false;
    for i in 0..pl.len() {
        let (a, b) = (pl[i], pl[(i + 1) % pl.len()]);
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]) {
            c = !c;
        }
    }
    c
}

/// The Roto panel's tools: the shape tool V starts, the transform style (T), select all,
/// the tension of the selected B-spline point; a line on their keys.
pub fn tools_ui(ui: &mut egui::Ui, edit: &mut RotoEdit, shapes: &mut Vec<RotoShape>, frame: i32) {
    ui.horizontal_wrapped(|ui| {
        for tool in ShapeTool::ALL {
            if ui.selectable_label(edit.tool == tool && (edit.creating || edit.boxing), t(tool.label())).clicked() {
                edit.finish(shapes);
                edit.tool = tool;
                edit.activate(shapes);
            }
        }
    });
    ui.horizontal(|ui| {
        let label = keys::with_key(t("Transform ({})"), Act::RotoTransform);
        let r = ui.label(&label);
        crate::guide_ui::mark_response(ui, &label, &r);
        ui.selectable_value(&mut edit.xform, XformStyle::Box, t("box"));
        ui.selectable_value(&mut edit.xform, XformStyle::Jack, t("jack"));
        let label = keys::with_key(t("Select all ({})"), Act::SelectAll);
        let r = ui.button(&label);
        crate::guide_ui::mark_response(ui, &label, &r);
        if r.clicked() {
            edit.finish(shapes);
            edit.boxing = false;
            edit.select_all(shapes, frame);
        }
    });
    if let (Some(s), Some(i)) = (edit.shape, edit.point) {
        if let Some(pt) = shapes.get_mut(s).filter(|sh| sh.bspline).and_then(|sh| sh.points.get_mut(i)) {
            ui.horizontal(|ui| {
                crate::guide_ui::label(ui, "tension");
                crate::numfield::add(ui, egui::DragValue::new(&mut pt.tension).range(-ROTO_TENSION_MAX..=ROTO_TENSION_MAX).speed(0.05));
            });
        }
    }
    ui.weak(t("V again: next shape tool (Bézier, B-spline, ellipse, rectangle). Ctrl+drag with the Bézier tool: sketch a shape.\nCtrl+A: every point. Several points or a shape selected: drag the box or the jack (T switches), Shift keeps the proportions,\nCtrl+Shift+drag: its centre. B-spline: Ctrl+Shift+drag a point = tension, Z softer, Shift+Z through the point."));
}

/// Radius of the transform jack and length of the box's rotation arm, screen pixels.
const JACK: f32 = 50.0;
const ROT_ARM: f32 = 24.0;

/// Second corner of a dragged ellipse or rectangle: with `square`, the larger side both ways.
fn box_end(a: [f32; 2], b: [f32; 2], square: bool) -> [f32; 2] {
    if !square {
        return b;
    }
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let side = dx.abs().max(dy.abs());
    [a[0] + side * if dx < 0.0 { -1.0 } else { 1.0 }, a[1] + side * if dy < 0.0 { -1.0 } else { 1.0 }]
}

/// A name not used by another shape: `base` followed by the first free number.
fn unique_name(shapes: &[RotoShape], base: &str) -> String {
    (1..).map(|n| format!("{base}{n}")).find(|n| !shapes.iter().any(|s| &s.name == n)).unwrap_or_default()
}

fn box_centre(b: [f32; 4]) -> [f32; 2] {
    [(b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5]
}

/// The selection's box on screen, a little wider than its points (its handles stay off them).
fn screen_box(shapes: &[RotoShape], targets: &[(usize, usize)], to_scr: &dyn Fn([f32; 2]) -> Pos2) -> egui::Rect {
    let b = points_box(shapes, targets);
    egui::Rect::from_two_pos(to_scr([b[0], b[1]]), to_scr([b[2], b[3]])).expand(10.0)
}

/// The box's handles: corners and edge middles (scale), the rotation knob above it.
fn box_handles(r: egui::Rect) -> Vec<(Handle, Pos2)> {
    let (x, y) = ([r.min.x, r.center().x, r.max.x], [r.min.y, r.center().y, r.max.y]);
    let mut out = Vec::with_capacity(9);
    for (j, sy) in [-1i8, 0, 1].iter().enumerate() {
        for (i, sx) in [-1i8, 0, 1].iter().enumerate() {
            if *sx != 0 || *sy != 0 {
                out.push((Handle::Scale(*sx, *sy), Pos2::new(x[i], y[j])));
            }
        }
    }
    out.push((Handle::Rotate, Pos2::new(r.center().x, r.min.y - ROT_ARM)));
    out
}

/// Combo and fields editing the frames a stroke or shape shows on. `new_strokes`: the choice
/// for the strokes to come, whose single frame is always the current one (no field to type).
/// Returns true when it changed.
pub fn lifetime_editor(ui: &mut egui::Ui, id: impl egui::AsId, life: &mut Lifetime, frame: i32, new_strokes: bool) -> bool {
    let before = *life;
    let single = if new_strokes { "This frame only" } else { "One frame" };
    let current = match life {
        Lifetime::All => "All frames",
        Lifetime::Single(_) => single,
        Lifetime::Range(..) => "From–to",
    };
    ui.horizontal(|ui| {
        crate::combo::show(ui, egui::ComboBox::from_id_salt(egui::Id::new(id)).selected_text(t(current)), |ui| {
            if crate::combo::label(ui, life.is_all(), t("All frames")) {
                *life = Lifetime::All;
            }
            if crate::combo::label(ui, matches!(life, Lifetime::Single(_)), t(single)) {
                *life = Lifetime::Single(frame);
            }
            if crate::combo::label(ui, matches!(life, Lifetime::Range(..)), t("From–to")) && !matches!(life, Lifetime::Range(..)) {
                *life = Lifetime::Range(frame, frame);
            }
        });
        match life {
            Lifetime::All => {}
            Lifetime::Single(f) if new_strokes => *f = frame,
            Lifetime::Single(f) => {
                crate::guide_ui::label(ui, "frame");
                crate::numfield::add(ui, egui::DragValue::new(f));
            }
            Lifetime::Range(a, b) => {
                crate::guide_ui::label(ui, "first frame");
                crate::numfield::add(ui, egui::DragValue::new(a));
                crate::guide_ui::label(ui, "last frame");
                crate::numfield::add(ui, egui::DragValue::new(b));
            }
        }
    });
    *life != before
}

/// Z on a B-spline point: softer (less tension); Shift+Z: the curve passes through it.
fn bspline_z(pt: &mut RotoPoint, sharp: bool) {
    pt.tension = if sharp { ROTO_TENSION_MAX } else { (pt.tension - 1.0).max(-ROTO_TENSION_MAX) };
}

/// The points a transform acts on: the multiple selection, or every point of the selected
/// shape when no single point is selected. Empty: no transform (one point, or nothing).
fn xform_targets(multi: &[(usize, usize)], shape: Option<usize>, point: Option<usize>, shapes: &[RotoShape]) -> Vec<(usize, usize)> {
    if multi.len() > 1 {
        return multi.to_vec();
    }
    match (shape, point) {
        (Some(s), None) if s < shapes.len() && shapes[s].points.len() > 1 => (0..shapes[s].points.len()).map(|i| (s, i)).collect(),
        _ => Vec::new(),
    }
}

/// Box (x0, y0, x1, y1) of the points, image pixels.
fn points_box(shapes: &[RotoShape], targets: &[(usize, usize)]) -> [f32; 4] {
    let mut b = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
    for &(s, i) in targets {
        let p = shapes[s].points[i].p;
        b = [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])];
    }
    b
}

/// The transform a handle dragged from `start` to `now` gives (image pixels). `bbox`: the
/// selection's box at the start, `pivot` the centre of rotation (and of the jack's scaling).
/// `keep`: Shift, proportions kept and rotation by 15° steps.
fn handle_affine(h: Handle, bbox: [f32; 4], pivot: [f32; 2], start: [f32; 2], now: [f32; 2], keep: bool) -> Affine2 {
    match h {
        Handle::Move => Affine2 { translate: [now[0] - start[0], now[1] - start[1]], ..Affine2::identity() },
        Handle::Rotate => {
            let a0 = (start[1] - pivot[1]).atan2(start[0] - pivot[0]);
            let a1 = (now[1] - pivot[1]).atan2(now[0] - pivot[0]);
            let mut a = a1 - a0;
            if keep {
                let step = 15f32.to_radians();
                a = (a / step).round() * step;
            }
            Affine2::about(pivot, a, 1.0, 1.0)
        }
        Handle::Axis(k) => {
            let k = k as usize;
            let d0 = start[k] - pivot[k];
            let f = if d0.abs() > 1e-3 { (now[k] - pivot[k]) / d0 } else { 1.0 };
            if keep {
                Affine2::about(pivot, 0.0, f, f)
            } else if k == 0 {
                Affine2::about(pivot, 0.0, f, 1.0)
            } else {
                Affine2::about(pivot, 0.0, 1.0, f)
            }
        }
        Handle::Scale(sx, sy) => {
            // the opposite side (or corner) stays where it is
            let anchor = [if sx > 0 { bbox[0] } else { bbox[2] }, if sy > 0 { bbox[1] } else { bbox[3] }];
            let scale = |side: i8, k: usize| {
                if side == 0 {
                    return 1.0;
                }
                let d0 = start[k] - anchor[k];
                if d0.abs() > 1e-3 {
                    (now[k] - anchor[k]) / d0
                } else {
                    1.0
                }
            };
            let (mut fx, mut fy) = (scale(sx, 0), scale(sy, 1));
            if keep {
                // corner: the larger change for both; edge: the same on the other axis
                let f = if sx != 0 && sy != 0 {
                    if (fx - 1.0).abs() > (fy - 1.0).abs() {
                        fx
                    } else {
                        fy
                    }
                } else if sx != 0 {
                    fx
                } else {
                    fy
                };
                (fx, fy) = (f, f);
            }
            let anchor = [if sx == 0 { (bbox[0] + bbox[2]) * 0.5 } else { anchor[0] }, if sy == 0 { (bbox[1] + bbox[3]) * 0.5 } else { anchor[1] }];
            Affine2::about(anchor, 0.0, fx, fy)
        }
    }
}

impl RotoEdit {
    /// Shape tool keys (mouse over the viewer): V starts the shape tool, or cycles to the next
    /// one when a tool is already active (S too), T switches the transform between box and
    /// jack, Ctrl+A selects every point. Returns a message for the status bar.
    fn handle_roto_keys(&mut self, ctx: &egui::Context, shapes: &mut Vec<RotoShape>, v: bool, frame: i32) -> Option<String> {
        let (s_key, t_key, all) = ctx.input(|i| (keys::pressed(i, Act::RotoNextMode), keys::pressed(i, Act::RotoTransform), keys::pressed(i, Act::SelectAll)));
        let active = self.creating || self.boxing;
        let mut msg = None;
        if (v || s_key) && active {
            self.finish(shapes);
            self.tool = self.tool.next();
            msg = Some(self.activate(shapes));
        } else if v {
            msg = Some(self.activate(shapes));
        }
        if t_key {
            self.xform = match self.xform {
                XformStyle::Box => XformStyle::Jack,
                XformStyle::Jack => XformStyle::Box,
            };
            msg = Some(t(if self.xform == XformStyle::Box { "Transform: box" } else { "Transform: jack" }).into());
        }
        if all {
            self.finish(shapes);
            self.boxing = false;
            self.select_all(shapes, frame);
            msg = Some(fill(t("{} point(s) selected"), &[&self.multi.len()]));
        }
        msg
    }

    /// Selects every point of the shapes shown on `frame`.
    pub fn select_all(&mut self, shapes: &[RotoShape], frame: i32) {
        self.multi = shapes.iter().enumerate().filter(|(_, sh)| sh.visible && sh.lifetime.alive_at(frame)).flat_map(|(s, sh)| (0..sh.points.len()).map(move |i| (s, i))).collect();
        self.shape = self.multi.first().map(|m| m.0);
        self.point = None;
    }

    /// Turns the current shape tool on: Bézier and B-spline place points (a new shape), ellipse
    /// and rectangle wait for a drag. Returns the hint for the status bar.
    pub fn activate(&mut self, shapes: &mut Vec<RotoShape>) -> String {
        self.finish(shapes);
        self.box_from = None;
        if self.tool.dragged() {
            self.boxing = true;
            self.shape = None;
            self.multi.clear();
            return t("Ellipse / rectangle: drag on the image (Shift: circle, square). V: next tool").into();
        }
        self.boxing = false;
        self.start(shapes);
        if self.tool == ShapeTool::BSpline {
            t("B-spline: click = control point, click first point or Enter = close. Ctrl+Shift+drag a point: tension").into()
        } else {
            t("Bezier: click = point, click-drag = tangents, click first point or Enter = close").into()
        }
    }

    /// Handles keyboard and mouse on the viewer, then draws the shapes over the image. Shapes
    /// that do not show on `frame` (their lifetime) are neither drawn nor picked.
    /// Returns a message for the status bar when an action warrants it.
    pub fn ui(
        &mut self,
        ctx: &egui::Context,
        resp: &egui::Response,
        painter: &egui::Painter,
        shapes: &mut Vec<RotoShape>,
        frame: i32,
        to_img: &dyn Fn(Pos2) -> [f32; 2],
        to_scr: &dyn Fn([f32; 2]) -> Pos2,
    ) -> Option<String> {
        let mut msg = None;
        let shown = |sh: &RotoShape| sh.visible && sh.lifetime.alive_at(frame);
        // selection that no longer points to anything (undo, deletion)
        if self.shape.is_some_and(|s| s >= shapes.len()) {
            self.shape = None;
            self.point = None;
            self.creating = false;
        }
        if let (Some(s), Some(p)) = (self.shape, self.point) {
            if p >= shapes[s].points.len() {
                self.point = None;
            }
        }
        self.multi.retain(|&(s, p)| s < shapes.len() && p < shapes[s].points.len());
        // the selected shape is not on this frame (its lifetime): it is neither drawn nor edited
        if self.shape.is_some_and(|s| !shapes[s].lifetime.alive_at(frame)) {
            self.shape = None;
            self.point = None;
            self.creating = false;
        }
        self.multi.retain(|&(s, _)| shapes[s].lifetime.alive_at(frame));
        // the transform's centre goes back to the middle when the selection changes
        let targets = if self.creating || self.boxing { Vec::new() } else { xform_targets(&self.multi, self.shape, self.point, shapes) };
        if targets != self.pivot_for {
            self.pivot = None;
            self.pivot_for = targets.clone();
        }

        // --- keyboard (mouse over the viewer, no text input) ---
        // Ctrl+Alt: align / distribute the selected points (like graph nodes)
        if resp.hovered() && !crate::graph_ui::text_field_focused(ctx) && self.multi.len() > 1 {
            if let Some(a) = ctx.input(crate::graph_ui::align_shortcut) {
                let mut pts: Vec<[f32; 2]> = self.multi.iter().map(|&(s, i)| shapes[s].points[i].p).collect();
                let anchor = self.shape.zip(self.point).and_then(|sp| self.multi.iter().position(|&m| m == sp));
                crate::graph_ui::align_points(&mut pts, a, anchor);
                for (&(s, i), p) in self.multi.iter().zip(pts) {
                    shapes[s].points[i].p = p;
                }
            }
        }
        if resp.hovered() && !crate::graph_ui::text_field_focused(ctx) {
            // Esc ends the shape being drawn (consumed: it closes no window)
            let (v, q, esc, enter, del) = ctx.input_mut(|i| {
                (
                    keys::pressed(i, Act::RotoBezier),
                    keys::pressed(i, Act::RotoFinish),
                    i.consume_key(egui::Modifiers::NONE, egui::Key::Escape),
                    i.key_pressed(egui::Key::Enter),
                    keys::pressed(i, Act::DeletePoints),
                )
            });
            if let Some(m) = self.handle_roto_keys(ctx, shapes, v, frame) {
                msg = Some(m);
            }
            if q || esc || enter {
                self.finish(shapes);
                self.boxing = false;
                self.box_from = None;
                self.sketch = None;
            }
            let (z, e, shift) = ctx.input(|i| (keys::pressed(i, Act::RotoTangents), keys::pressed(i, Act::RotoFeather), i.modifiers.shift));
            if (z || e) && !self.creating && self.multi.len() > 1 {
                let px_img = len(sub(to_img(Pos2::new(12.0, 0.0)), to_img(Pos2::ZERO)));
                for &(s, i) in &self.multi {
                    let sh = &mut shapes[s];
                    let n = sh.points.len();
                    if z && sh.bspline {
                        bspline_z(&mut sh.points[i], shift);
                    } else if z && shift {
                        sh.points[i].tin = [0.0; 2];
                        sh.points[i].tout = [0.0; 2];
                    } else if z {
                        let pt = sh.points[i];
                        if pt.tout == [0.0; 2] && pt.tin == [0.0; 2] && n >= 2 {
                            let a = sh.points[(i + n - 1) % n].p;
                            let b = sh.points[(i + 1) % n].p;
                            let t = [(b[0] - a[0]) / 6.0, (b[1] - a[1]) / 6.0];
                            sh.points[i].tout = t;
                            sh.points[i].tin = [-t[0], -t[1]];
                        } else {
                            sh.points[i].tout = [pt.tout[0] * 1.3, pt.tout[1] * 1.3];
                            sh.points[i].tin = [pt.tin[0] * 1.3, pt.tin[1] * 1.3];
                        }
                    } else if e && shift {
                        sh.points[i].feather = [0.0; 2];
                    } else if e {
                        let nrm = sh.outward_normal(i);
                        let f = sh.points[i].feather;
                        sh.points[i].feather = [f[0] + nrm[0] * px_img, f[1] + nrm[1] * px_img];
                    }
                }
            } else if (z || e) && !self.creating {
                if let Some(s) = self.shape {
                    let targets: Vec<usize> = match self.point {
                        Some(p) => vec![p],
                        None => (0..shapes[s].points.len()).collect(),
                    };
                    // feather step: 12 screen pixels, whatever the zoom
                    let px_img = len(sub(to_img(Pos2::new(12.0, 0.0)), to_img(Pos2::ZERO)));
                    let sh = &mut shapes[s];
                    let n = sh.points.len();
                    for i in targets {
                        if z && sh.bspline {
                            bspline_z(&mut sh.points[i], shift);
                        } else if z && shift {
                            sh.points[i].tin = [0.0; 2];
                            sh.points[i].tout = [0.0; 2];
                        } else if z {
                            let pt = sh.points[i];
                            if pt.tout == [0.0; 2] && pt.tin == [0.0; 2] && n >= 2 {
                                // first press: Catmull-Rom tangents (neighbors)
                                let a = sh.points[(i + n - 1) % n].p;
                                let b = sh.points[(i + 1) % n].p;
                                let t = [(b[0] - a[0]) / 6.0, (b[1] - a[1]) / 6.0];
                                sh.points[i].tout = t;
                                sh.points[i].tin = [-t[0], -t[1]];
                            } else {
                                // following presses: wider tangents
                                sh.points[i].tout = [pt.tout[0] * 1.3, pt.tout[1] * 1.3];
                                sh.points[i].tin = [pt.tin[0] * 1.3, pt.tin[1] * 1.3];
                            }
                        } else if e && shift {
                            sh.points[i].feather = [0.0; 2];
                        } else if e {
                            let nrm = sh.outward_normal(i);
                            let f = sh.points[i].feather;
                            sh.points[i].feather = [f[0] + nrm[0] * px_img, f[1] + nrm[1] * px_img];
                        }
                    }
                }
            }
            if del && !self.creating && self.multi.len() > 1 {
                // from last to first, to keep indices valid; a closed shape
                // reduced to fewer than 3 points disappears
                let mut sel = self.multi.clone();
                sel.sort();
                for &(s, i) in sel.iter().rev() {
                    shapes[s].points.remove(i);
                    self.removed.push((Some(s), i));
                }
                let mut gone: Vec<usize> = sel.iter().map(|&(s, _)| s).filter(|&s| shapes[s].points.len() < 3 && shapes[s].closed || shapes[s].points.is_empty()).collect();
                gone.sort();
                gone.dedup();
                for s in gone.into_iter().rev() {
                    shapes.remove(s);
                    self.removed.push((None, s));
                }
                self.multi.clear();
                self.shape = None;
                self.point = None;
            } else if del && !self.creating {
                if let Some(s) = self.shape {
                    match self.point {
                        Some(p) if shapes[s].points.len() > 3 => {
                            shapes[s].points.remove(p);
                            self.removed.push((Some(s), p));
                            self.point = None;
                        }
                        _ => {
                            shapes.remove(s);
                            self.removed.push((None, s));
                            self.shape = None;
                            self.point = None;
                        }
                    }
                }
            }
        }

        // --- mouse ---
        // (the keys above may have changed the selection or deleted points)
        let targets = if self.creating || self.boxing { Vec::new() } else { xform_targets(&self.multi, self.shape, self.point, shapes) };
        let pointer = ctx.input(|i| i.pointer.interact_pos());
        let pressed = resp.hovered() && ctx.input(|i| i.pointer.primary_pressed());
        let (ctrl, alt) = ctx.input(|i| (i.modifiers.command, i.modifiers.alt));
        if let (true, Some(pos)) = (pressed, pointer) {
            let ip = to_img(pos);
            self.last_img = ip;
            let near = |q: [f32; 2]| to_scr(q).distance(pos) < HIT;
            let shift_now = ctx.input(|i| i.modifiers.shift);
            if self.boxing {
                // ellipse / rectangle: the drag draws it
                self.box_from = Some(ip);
            } else if self.creating && ctrl && !alt && self.shape.is_some_and(|s| shapes[s].points.is_empty()) {
                // Ctrl+drag with the Bézier tool: sketch the shape
                self.sketch = Some(vec![ip]);
            } else if self.creating {
                let s = self.shape.unwrap();
                let sh = &mut shapes[s];
                if sh.points.len() >= 3 && near(sh.points[0].p) {
                    sh.closed = true;
                    self.creating = false;
                    self.point = None;
                    msg = Some(fill(t("{} closed"), &[&sh.name]));
                } else {
                    sh.points.push(RotoPoint { p: ip, ..Default::default() });
                    let i = sh.points.len() - 1;
                    self.point = Some(i);
                    // a B-spline point has no tangents: dragging it moves it
                    self.drag = Some(if sh.bspline { Drag::Point(s, i) } else { Drag::NewTangent(s, i) });
                }
            } else {
                self.drag = None;
                // 0. Ctrl+Shift: a B-spline point's tension, else the transform's centre
                if ctrl && shift_now && !alt {
                    let hit = (0..shapes.len())
                        .filter(|&k| shown(&shapes[k]) && shapes[k].bspline)
                        .find_map(|k| shapes[k].points.iter().position(|pt| near(pt.p)).map(|i| (k, i)));
                    if let Some((k, i)) = hit {
                        self.shape = Some(k);
                        self.point = Some(i);
                        self.multi.clear();
                        self.drag = Some(Drag::Tension(k, i));
                    } else if !targets.is_empty() {
                        self.pivot = Some(ip);
                        self.pivot_drag = true;
                    }
                }
                // 0b. the transform box or jack of the selection
                if self.drag.is_none() && !self.pivot_drag {
                    if let Some(h) = self.handle_at(shapes, &targets, pos, to_scr) {
                        let bbox = points_box(shapes, &targets);
                        let pivot = self.pivot.unwrap_or_else(|| box_centre(bbox));
                        let points = targets.iter().map(|&(s, i)| (s, i, shapes[s].points[i])).collect();
                        self.xdrag = Some(XformDrag { handle: h, start: ip, pivot, bbox, points });
                    }
                }
                let held = self.drag.is_some() || self.pivot_drag || self.xdrag.is_some();
                // 1. tangent handles of the selected point
                if let (Some(s), Some(i), false) = (self.shape, self.point, held) {
                    let pt = shapes[s].points[i];
                    if near(add(pt.p, pt.tout)) && pt.tout != [0.0; 2] {
                        self.drag = Some(Drag::TanOut(s, i));
                    } else if near(add(pt.p, pt.tin)) && pt.tin != [0.0; 2] {
                        self.drag = Some(Drag::TanIn(s, i));
                    }
                }
                // 1b. feather handles of the selected shape
                if self.drag.is_none() && !held {
                    if let Some(s) = self.shape {
                        for (i, pt) in shapes[s].points.iter().enumerate() {
                            if pt.feather != [0.0; 2] && near(add(pt.p, pt.feather)) {
                                self.point = Some(i);
                                self.drag = Some(Drag::Feather(s, i));
                                break;
                            }
                        }
                    }
                }
                // 2. points (selected shape first); Ctrl: pull the point's feather
                if self.drag.is_none() && !held {
                    let order: Vec<usize> = self.shape.into_iter().chain((0..shapes.len()).filter(|&k| Some(k) != self.shape)).collect();
                    'find: for s in order {
                        if !shown(&shapes[s]) {
                            continue;
                        }
                        for (i, pt) in shapes[s].points.iter().enumerate() {
                            if near(pt.p) {
                                let shift = ctx.input(|i| i.modifiers.shift);
                                if shift && !ctrl {
                                    // Shift+click: adds / removes the point from the selection
                                    if self.multi.is_empty() {
                                        if let (Some(ps), Some(pp)) = (self.shape, self.point) {
                                            self.multi.push((ps, pp));
                                        }
                                    }
                                    match self.multi.iter().position(|&m| m == (s, i)) {
                                        Some(k) => {
                                            self.multi.remove(k);
                                        }
                                        None => self.multi.push((s, i)),
                                    }
                                    self.shape = Some(s);
                                    self.point = Some(i);
                                    self.drag = Some(Drag::Multi);
                                } else if self.multi.len() > 1 && self.multi.contains(&(s, i)) && !ctrl {
                                    self.drag = Some(Drag::Multi);
                                } else {
                                    self.multi.clear();
                                    self.shape = Some(s);
                                    self.point = Some(i);
                                    self.drag = Some(if ctrl && !alt { Drag::Feather(s, i) } else { Drag::Point(s, i) });
                                }
                                break 'find;
                            }
                        }
                    }
                }
                // 3. Ctrl+Alt+click on the outline of the selected shape: new point
                if self.drag.is_none() && !held && ctrl && alt {
                    if let Some(s) = self.shape {
                        let mut best: Option<(usize, f32, f32)> = None; // (segment, t, screen distance)
                        for seg in 0..shapes[s].curve_segments() {
                            for k in 0..=64 {
                                let t = k as f32 / 64.0;
                                let q = shapes[s].curve_point(seg, t);
                                let d = to_scr(q).distance(pos);
                                if best.is_none_or(|b| d < b.2) {
                                    best = Some((seg, t, d));
                                }
                            }
                        }
                        if let Some((seg, t, d)) = best {
                            if d < HIT * 1.5 && t > 0.0 && t < 1.0 {
                                let i = shapes[s].add_point_on_curve(seg, t);
                                self.point = Some(i);
                                self.drag = Some(Drag::Point(s, i));
                            }
                        }
                    }
                }
                // 4. inside of a closed shape: move it
                if self.drag.is_none() && !held {
                    let hit = (0..shapes.len()).rev().find(|&s| shown(&shapes[s]) && shapes[s].closed && inside(&shapes[s].polyline(), ip));
                    match hit {
                        Some(s) => {
                            self.shape = Some(s);
                            self.point = None;
                            self.drag = Some(Drag::Shape(s));
                        }
                        None => {
                            // in empty space: point selection rectangle
                            if !ctx.input(|i| i.modifiers.shift) {
                                self.shape = None;
                                self.point = None;
                                self.multi.clear();
                            }
                            self.marquee = Some(pos);
                        }
                    }
                }
            }
        }
        let down = ctx.input(|i| i.pointer.primary_down());
        if let (true, Some(pos)) = (down, pointer) {
            let ip = to_img(pos);
            if let Some(path) = self.sketch.as_mut() {
                if path.last().is_none_or(|l| to_scr(*l).distance(pos) >= 2.0) {
                    path.push(ip);
                }
            }
            if self.pivot_drag {
                self.pivot = Some(ip);
            }
            if let Some(x) = &self.xdrag {
                let keep = ctx.input(|i| i.modifiers.shift);
                let a = handle_affine(x.handle, x.bbox, x.pivot, x.start, ip, keep);
                for &(s, i, pt) in &x.points {
                    if let Some(q) = shapes.get_mut(s).and_then(|sh| sh.points.get_mut(i)) {
                        *q = a.roto_point(&pt);
                    }
                }
                // the jack's centre follows a move
                if x.handle == Handle::Move && self.pivot.is_some() {
                    self.pivot = Some(a.point(x.pivot));
                }
            }
        }
        if let (true, Some(pos), Some(d)) = (down, pointer, self.drag) {
            let ip = to_img(pos);
            let delta = sub(ip, self.last_img);
            let dx_scr = pos.x - to_scr(self.last_img).x;
            self.last_img = ip;
            match d {
                Drag::Tension(s, i) => {
                    if let Some(pt) = shapes.get_mut(s).and_then(|sh| sh.points.get_mut(i)) {
                        pt.tension = (pt.tension + dx_scr / 40.0).clamp(-ROTO_TENSION_MAX, ROTO_TENSION_MAX);
                    }
                }
                Drag::Point(s, i) => {
                    if let Some(pt) = shapes.get_mut(s).and_then(|sh| sh.points.get_mut(i)) {
                        pt.p = add(pt.p, delta);
                    }
                }
                Drag::Feather(s, i) => {
                    if let Some(pt) = shapes.get_mut(s).and_then(|sh| sh.points.get_mut(i)) {
                        pt.feather = sub(ip, pt.p);
                    }
                }
                Drag::Shape(s) => {
                    if let Some(sh) = shapes.get_mut(s) {
                        for pt in &mut sh.points {
                            pt.p = add(pt.p, delta);
                        }
                    }
                }
                Drag::Multi => {
                    for &(s, i) in &self.multi {
                        if let Some(pt) = shapes.get_mut(s).and_then(|sh| sh.points.get_mut(i)) {
                            pt.p = add(pt.p, delta);
                        }
                    }
                }
                Drag::NewTangent(s, i) | Drag::TanOut(s, i) | Drag::TanIn(s, i) => {
                    if let Some(pt) = shapes.get_mut(s).and_then(|sh| sh.points.get_mut(i)) {
                        let v = sub(ip, pt.p);
                        let incoming = matches!(d, Drag::TanIn(..));
                        let (moved, other) = if incoming { (&mut pt.tin, &mut pt.tout) } else { (&mut pt.tout, &mut pt.tin) };
                        *moved = v;
                        let lv = len(v);
                        if matches!(d, Drag::NewTangent(..)) {
                            *other = [-v[0], -v[1]];
                        } else if !ctrl && lv > 0.0 {
                            // linked tangents: same direction, each keeps its length
                            let lo = len(*other).max(1e-3);
                            *other = [-v[0] / lv * lo, -v[1] / lv * lo];
                        }
                    }
                }
            }
        }
        // selection rectangle: on release, the points inside (visible shapes)
        if let (Some(a), Some(pos)) = (self.marquee, pointer) {
            let r = egui::Rect::from_two_pos(a, pos);
            if down {
                painter.rect_filled(r, 0.0, Color32::from_rgba_unmultiplied(120, 200, 255, 25));
                painter.rect_stroke(r, 0.0, Stroke::new(1.0, Color32::from_rgb(120, 200, 255)), egui::StrokeKind::Middle);
            } else {
                if r.width() > 3.0 || r.height() > 3.0 {
                    for (s, sh) in shapes.iter().enumerate() {
                        if !shown(sh) {
                            continue;
                        }
                        for (i, pt) in sh.points.iter().enumerate() {
                            if r.contains(to_scr(pt.p)) && !self.multi.contains(&(s, i)) {
                                self.multi.push((s, i));
                            }
                        }
                    }
                    if let Some(&(s, i)) = self.multi.first() {
                        self.shape = Some(s);
                        self.point = if self.multi.len() == 1 { Some(i) } else { None };
                    }
                }
                self.marquee = None;
            }
        }
        if !down {
            // ellipse / rectangle dragged out: the new shape (Shift: circle, square)
            if let (Some(a), Some(pos)) = (self.box_from.take(), pointer) {
                let b = box_end(a, to_img(pos), ctx.input(|i| i.modifiers.shift));
                if to_scr(a).distance(to_scr(b)) > 3.0 && (a[0] - b[0]).abs() > 0.5 && (a[1] - b[1]).abs() > 0.5 {
                    let mut sh = if self.tool == ShapeTool::Ellipse { RotoShape::ellipse(a, b) } else { RotoShape::rectangle(a, b) };
                    sh.name = unique_name(shapes, self.tool.base_name());
                    msg = Some(fill(t("{} added"), &[&sh.name]));
                    shapes.push(sh);
                    self.shape = Some(shapes.len() - 1);
                    self.point = None;
                    self.multi.clear();
                }
            }
            // sketch released: the shape through the drawn path
            if let Some(path) = self.sketch.take() {
                let tol = len(sub(to_img(Pos2::new(3.0, 0.0)), to_img(Pos2::ZERO)));
                if let (Some(s), Some(mut new)) = (self.shape.filter(|&s| s < shapes.len()), RotoShape::sketch(&path, tol)) {
                    let sh = &mut shapes[s];
                    if sh.bspline {
                        for p in &mut new.points {
                            (p.tin, p.tout) = ([0.0; 2], [0.0; 2]);
                        }
                    }
                    sh.points = new.points;
                    sh.closed = true;
                    self.creating = false;
                    self.point = None;
                    msg = Some(fill(t("{} closed"), &[&sh.name]));
                }
            }
            self.drag = None;
            self.marquee = None;
            self.xdrag = None;
            self.pivot_drag = false;
        }

        // --- drawing (the shape being drawn always shows: it is on this frame or on every one) ---
        for (s, sh) in shapes.iter().enumerate() {
            if !shown(sh) || sh.points.is_empty() {
                continue;
            }
            let sel = self.shape == Some(s);
            let col = if sel { Color32::from_rgb(255, 190, 60) } else { Color32::from_rgb(120, 200, 255) };
            let pts: Vec<Pos2> = sh.polyline().iter().map(|q| to_scr(*q)).collect();
            let stroke = Stroke::new(if sel { 1.6 } else { 1.0 }, col);
            if sh.closed && pts.len() > 2 {
                painter.add(egui::Shape::closed_line(pts, stroke));
            } else if pts.len() > 1 {
                painter.add(egui::Shape::line(pts, stroke));
            }
            // feather curve (the ramp) dotted, links point → feather point
            if let Some(fl) = sh.feather_polyline() {
                let mut fp: Vec<Pos2> = fl.iter().map(|q| to_scr(*q)).collect();
                if sh.closed && !fp.is_empty() {
                    fp.push(fp[0]);
                }
                let fcol = col.gamma_multiply(0.75);
                painter.extend(egui::Shape::dashed_line(&fp, Stroke::new(1.0, fcol), 6.0, 4.0));
                for pt in &sh.points {
                    if pt.feather != [0.0; 2] {
                        let (c, f) = (to_scr(pt.p), to_scr(add(pt.p, pt.feather)));
                        painter.line_segment([c, f], Stroke::new(1.0, fcol.gamma_multiply(0.6)));
                        if sel {
                            painter.circle_filled(f, 3.0, fcol);
                        }
                    }
                }
            }
            for (i, pt) in sh.points.iter().enumerate() {
                let c = to_scr(pt.p);
                let on = (sel && self.point == Some(i)) || self.multi.contains(&(s, i));
                if on || (sel && self.creating && i + 1 == sh.points.len()) {
                    for t in [pt.tin, pt.tout] {
                        if t != [0.0; 2] {
                            let h = to_scr(add(pt.p, t));
                            painter.line_segment([c, h], Stroke::new(1.0, Color32::from_gray(200)));
                            painter.circle_filled(h, 3.5, Color32::from_rgb(255, 120, 200));
                        }
                    }
                }
                let r = egui::Rect::from_center_size(c, Vec2::splat(if on { 8.0 } else { 6.0 }));
                painter.rect_filled(r, 0.0, if on { Color32::WHITE } else { col });
                painter.rect_stroke(r, 0.0, Stroke::new(1.0, Color32::BLACK), egui::StrokeKind::Outside);
            }
            // Bézier tool: line to the cursor and first point highlighted for closing
            if sel && self.creating {
                if let (Some(last), Some(h)) = (sh.points.last(), resp.hover_pos()) {
                    painter.line_segment([to_scr(last.p), h], Stroke::new(1.0, col.gamma_multiply(0.6)));
                }
                if sh.points.len() >= 3 {
                    painter.circle_stroke(to_scr(sh.points[0].p), HIT, Stroke::new(1.0, col));
                }
            }
        }
        // B-spline: the control polygon of the selected shape
        if let Some(sh) = self.shape.and_then(|s| shapes.get(s)).filter(|sh| sh.bspline && shown(sh) && sh.points.len() > 1) {
            let mut pts: Vec<Pos2> = sh.points.iter().map(|pt| to_scr(pt.p)).collect();
            if sh.closed {
                pts.push(pts[0]);
            }
            painter.extend(egui::Shape::dashed_line(&pts, Stroke::new(1.0, Color32::from_gray(150)), 4.0, 4.0));
        }
        // ellipse / rectangle being dragged out, sketch being drawn
        if let (Some(a), Some(pos)) = (self.box_from, pointer) {
            let b = box_end(a, to_img(pos), ctx.input(|i| i.modifiers.shift));
            let sh = if self.tool == ShapeTool::Ellipse { RotoShape::ellipse(a, b) } else { RotoShape::rectangle(a, b) };
            let pts: Vec<Pos2> = sh.polyline().iter().map(|q| to_scr(*q)).collect();
            if pts.len() > 2 {
                painter.add(egui::Shape::closed_line(pts, Stroke::new(1.5, Color32::from_rgb(255, 190, 60))));
            }
        }
        if let Some(path) = &self.sketch {
            let pts: Vec<Pos2> = path.iter().map(|q| to_scr(*q)).collect();
            painter.add(egui::Shape::line(pts, Stroke::new(1.5, Color32::from_rgb(255, 190, 60))));
        }
        // the transform of the selection (after the edits of this frame)
        let targets = if self.creating || self.boxing { Vec::new() } else { xform_targets(&self.multi, self.shape, self.point, shapes) };
        self.draw_xform(painter, shapes, &targets, to_scr);
        if (self.creating || self.boxing) && resp.hovered() {
            ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
        }
        msg
    }

    /// The deletions since the last call moved onto the node's curves `anim`, whose shapes are at
    /// `shapes` ("/kind/Roto/shapes"): each shape and point keeps its own keys.
    pub fn take_removed(&mut self, anim: &mut adam_engine::anim::Anim, shapes: &str) {
        for (s, i) in std::mem::take(&mut self.removed) {
            match s {
                None => adam_engine::anim::list_item_removed(anim, shapes, i),
                Some(s) => adam_engine::anim::list_item_removed(anim, &format!("{shapes}/{s}/points"), i),
            }
        }
    }

    /// The shape's transform handles under `pos` (screen), for the transform of `targets`.
    fn handle_at(&self, shapes: &[RotoShape], targets: &[(usize, usize)], pos: Pos2, to_scr: &dyn Fn([f32; 2]) -> Pos2) -> Option<Handle> {
        if targets.is_empty() {
            return None;
        }
        let near = |q: Pos2| q.distance(pos) < HIT;
        match self.xform {
            XformStyle::Box => {
                let r = screen_box(shapes, targets, to_scr);
                for (h, q) in box_handles(r) {
                    if near(q) {
                        return Some(h);
                    }
                }
                None
            }
            XformStyle::Jack => {
                let c = to_scr(self.pivot.unwrap_or_else(|| box_centre(points_box(shapes, targets))));
                if near(c) {
                    return Some(Handle::Move);
                }
                if near(c + Vec2::new(JACK, 0.0)) {
                    return Some(Handle::Axis(0));
                }
                if near(c + Vec2::new(0.0, JACK)) {
                    return Some(Handle::Axis(1));
                }
                if (c.distance(pos) - JACK).abs() < HIT * 0.75 {
                    return Some(Handle::Rotate);
                }
                None
            }
        }
    }

    /// Draws the transform box or jack of `targets`.
    fn draw_xform(&self, painter: &egui::Painter, shapes: &[RotoShape], targets: &[(usize, usize)], to_scr: &dyn Fn([f32; 2]) -> Pos2) {
        if targets.is_empty() {
            return;
        }
        let col = Color32::from_rgb(255, 210, 60);
        let st = Stroke::new(1.0, col);
        let pivot = to_scr(self.pivot.unwrap_or_else(|| box_centre(points_box(shapes, targets))));
        match self.xform {
            XformStyle::Box => {
                let r = screen_box(shapes, targets, to_scr);
                painter.rect_stroke(r, 0.0, st, egui::StrokeKind::Middle);
                painter.line_segment([Pos2::new(r.center().x, r.min.y), Pos2::new(r.center().x, r.min.y - ROT_ARM)], st);
                for (h, q) in box_handles(r) {
                    if h == Handle::Rotate {
                        painter.circle_filled(q, 4.0, col);
                    } else {
                        painter.rect_filled(egui::Rect::from_center_size(q, Vec2::splat(6.0)), 0.0, col);
                    }
                }
                if self.pivot.is_some() {
                    painter.circle_stroke(pivot, 4.0, st);
                }
            }
            XformStyle::Jack => {
                painter.circle_stroke(pivot, JACK, st);
                painter.line_segment([pivot, pivot + Vec2::new(JACK, 0.0)], Stroke::new(1.5, Color32::from_rgb(255, 90, 90)));
                painter.line_segment([pivot, pivot + Vec2::new(0.0, JACK)], Stroke::new(1.5, Color32::from_rgb(110, 220, 110)));
                painter.rect_filled(egui::Rect::from_center_size(pivot + Vec2::new(JACK, 0.0), Vec2::splat(7.0)), 0.0, Color32::from_rgb(255, 90, 90));
                painter.rect_filled(egui::Rect::from_center_size(pivot + Vec2::new(0.0, JACK), Vec2::splat(7.0)), 0.0, Color32::from_rgb(110, 220, 110));
                painter.circle_filled(pivot, 4.0, col);
            }
        }
    }

    /// Changes Roto node: start again from a blank state.
    pub fn bind(&mut self, node: usize) {
        if self.node != Some(node) {
            *self = RotoEdit { node: Some(node), ..Default::default() };
        }
    }

    /// Bézier (or B-spline) tool: new empty shape, clicks place points on it.
    pub fn start(&mut self, shapes: &mut Vec<RotoShape>) {
        self.finish(shapes);
        if self.tool.dragged() {
            self.tool = ShapeTool::Bezier;
        }
        let bspline = self.tool == ShapeTool::BSpline;
        let name = unique_name(shapes, self.tool.base_name());
        shapes.push(RotoShape { name, bspline, ..Default::default() });
        self.shape = Some(shapes.len() - 1);
        self.point = None;
        self.creating = true;
    }

    /// Ends the Bézier tool: closes the current shape if it has 3 points, otherwise removes it.
    pub fn finish(&mut self, shapes: &mut Vec<RotoShape>) {
        if self.creating {
            if let Some(s) = self.shape.filter(|&s| s < shapes.len()) {
                if shapes[s].points.len() >= 3 {
                    shapes[s].closed = true;
                } else {
                    shapes.remove(s);
                    self.removed.push((None, s));
                    self.shape = None;
                }
            }
        }
        self.creating = false;
        self.point = None;
        self.drag = None;
    }
}
