//! Tools of the viewer's 3D view: orthographic views, the view settings (grid, clipping
//! planes, lens, background, what is drawn), soft selection, the transform handles of the
//! selected object, and the camera moved by the view when the view is locked to it.
//!
//! Keys (mouse over the 3D view, shortcut context « 3D view », defaults): C / Shift+C top /
//! bottom, X / Shift+X left / right, Z / Shift+Z front / back, V perspective; W / E / R
//! translate / rotate / scale handles; N soft selection (N held + drag: its radius); Ctrl+L
//! locks the view to the camera looked through; Shift+S the settings window. Ctrl+Shift + left
//! drag rolls the view.

use crate::geo3d_ui::View3d;
use crate::i18n::{fill, t};
use crate::shortcuts::{self as keys, Act};
use adam_engine::geo3d::{self, Cam, M4};
use adam_engine::warp::{self, M3};
use adam_engine::{Graph, Node, NodeKind, Source};
use eframe::egui::{self, Color32, Pos2, Stroke};
use std::sync::Arc;

/// The orthographic views, each looking along a world axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ortho {
    Top,
    Bottom,
    Left,
    Right,
    Front,
    Back,
}

impl Ortho {
    pub const ALL: [Ortho; 6] = [Ortho::Top, Ortho::Bottom, Ortho::Left, Ortho::Right, Ortho::Front, Ortho::Back];

    /// Turn and tilt (degrees) of the view looking that way: top looks down −y (x to the right,
    /// −z up the screen), left looks towards +x, front towards −z.
    pub fn angles(self) -> (f64, f64) {
        match self {
            Ortho::Top => (0.0, -90.0),
            Ortho::Bottom => (0.0, 90.0),
            Ortho::Left => (-90.0, 0.0),
            Ortho::Right => (90.0, 0.0),
            Ortho::Front => (0.0, 0.0),
            Ortho::Back => (180.0, 0.0),
        }
    }

    /// The name agents and scripts use.
    pub fn name(self) -> &'static str {
        match self {
            Ortho::Top => "top",
            Ortho::Bottom => "bottom",
            Ortho::Left => "left",
            Ortho::Right => "right",
            Ortho::Front => "front",
            Ortho::Back => "back",
        }
    }

    pub fn from_name(s: &str) -> Option<Ortho> {
        Ortho::ALL.into_iter().find(|o| o.name().eq_ignore_ascii_case(s.trim()))
    }

    /// Interface text.
    pub fn label(self) -> &'static str {
        match self {
            Ortho::Top => "Top view",
            Ortho::Bottom => "Bottom view",
            Ortho::Left => "Left view",
            Ortho::Right => "Right view",
            Ortho::Front => "Front view",
            Ortho::Back => "Back view",
        }
    }

    /// Its shortcut (C, Shift+C, X, Shift+X, Z, Shift+Z by default).
    pub fn act(self) -> Act {
        match self {
            Ortho::Top => Act::ViewTop,
            Ortho::Bottom => Act::ViewBottom,
            Ortho::Left => Act::ViewLeft,
            Ortho::Right => Act::ViewRight,
            Ortho::Front => Act::ViewFront,
            Ortho::Back => Act::ViewBack,
        }
    }

    /// The world axis the view looks along (0 x, 1 y, 2 z): the grid lies across it.
    pub fn normal_axis(self) -> usize {
        match self {
            Ortho::Top | Ortho::Bottom => 1,
            Ortho::Left | Ortho::Right => 0,
            Ortho::Front | Ortho::Back => 2,
        }
    }
}

/// How the soft selection's pull fades with the distance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Falloff {
    /// Full near the centre, easing to nothing at the radius.
    #[default]
    Smooth,
    /// Straight from full at the centre to nothing at the radius.
    Linear,
}

impl Falloff {
    pub fn name(self) -> &'static str {
        match self {
            Falloff::Smooth => "smooth",
            Falloff::Linear => "linear",
        }
    }
}

/// Soft selection (N): moving the selected object moves the objects around it too, less and
/// less up to `radius` (world units).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct SoftSelection {
    pub on: bool,
    pub radius: f32,
    pub falloff: Falloff,
}

impl Default for SoftSelection {
    fn default() -> Self {
        SoftSelection { on: false, radius: 2.0, falloff: Falloff::Smooth }
    }
}

impl SoftSelection {
    /// The share of the move given to an object `d` away from the selected one (0 outside).
    pub fn weight(&self, d: f64) -> f64 {
        let r = self.radius.max(1e-6) as f64;
        if d >= r {
            return 0.0;
        }
        let x = (d / r).clamp(0.0, 1.0);
        match self.falloff {
            Falloff::Linear => 1.0 - x,
            Falloff::Smooth => 1.0 - x * x * (3.0 - 2.0 * x),
        }
    }
}

/// The 3D view's settings (Shift+S), kept in the preferences.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct View3dSettings {
    /// Grid in the ground plane (in an orthographic view: across the axis looked along).
    pub grid: bool,
    /// Distance between two lines, lines on each side of the origin.
    pub grid_spacing: f32,
    pub grid_lines: u32,
    /// Clipping planes of the free view (world units); 0: from the distance to the target.
    pub near: f32,
    pub far: f32,
    /// Focal length of the free view (mm, 36 mm wide film).
    pub focal: f32,
    /// Background of the view: None, the viewer's; else this colour.
    pub background: Option<[f32; 3]>,
    pub show_cards: bool,
    pub show_cameras: bool,
    pub show_lights: bool,
    pub show_axes: bool,
    pub show_points: bool,
    /// The handles' axes: the object's own (true) or the world's. Scale is always the object's.
    pub handles_local: bool,
    pub soft: SoftSelection,
}

impl Default for View3dSettings {
    fn default() -> Self {
        View3dSettings {
            grid: true,
            grid_spacing: 1.0,
            grid_lines: 10,
            near: 0.0,
            far: 0.0,
            focal: 24.0,
            background: None,
            show_cards: true,
            show_cameras: true,
            show_lights: true,
            show_axes: true,
            show_points: true,
            handles_local: false,
            soft: SoftSelection::default(),
        }
    }
}

/// Which transform handle shows on the selected object (W, E, R).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HandleMode {
    #[default]
    Translate,
    Rotate,
    Scale,
    Off,
}

impl HandleMode {
    pub fn name(self) -> &'static str {
        match self {
            HandleMode::Translate => "translate",
            HandleMode::Rotate => "rotate",
            HandleMode::Scale => "scale",
            HandleMode::Off => "off",
        }
    }

    pub fn from_name(s: &str) -> Option<HandleMode> {
        [HandleMode::Translate, HandleMode::Rotate, HandleMode::Scale, HandleMode::Off].into_iter().find(|m| m.name().eq_ignore_ascii_case(s.trim()))
    }
}

/// A part of a handle: one axis, or its centre (free move in the view's plane, uniform scale).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Axis(usize),
    Centre,
}

/// The transform settings of a Card, Axis, Light or Camera node.
#[derive(Clone, Debug, PartialEq)]
pub struct Xform {
    pub translate: [f32; 3],
    pub rotate: [f32; 3],
    /// Scale and uniform scale (Card, Axis); None for cameras and lights.
    pub scale: Option<([f32; 3], f32)>,
    pub pivot: [f32; 3],
    pub order: String,
}

impl Xform {
    pub fn matrix(&self) -> M4 {
        let (s, u) = self.scale.unwrap_or(([1.0; 3], 1.0));
        geo3d::trs(self.translate, self.rotate, s, u, &self.order, self.pivot)
    }
}

/// The node's transform settings and its type's name in setting paths, when the handles can
/// move it (a camera read from a file cannot).
pub fn read_xform(n: &Node) -> Option<(&'static str, Xform)> {
    match &n.kind {
        NodeKind::Card(p) => Some(("Card", Xform { translate: p.translate, rotate: p.rotate, scale: Some((p.scale, p.uniform_scale)), pivot: p.pivot, order: p.rot_order.clone() })),
        NodeKind::Axis(p) => Some(("Axis", Xform { translate: p.translate, rotate: p.rotate, scale: Some((p.scale, p.uniform_scale)), pivot: p.pivot, order: p.rot_order.clone() })),
        NodeKind::Light(p) => Some(("Light", Xform { translate: p.translate, rotate: p.rotate, scale: None, pivot: [0.0; 3], order: p.rot_order.clone() })),
        NodeKind::Camera(p) if !p.from_file() => Some(("Camera", Xform { translate: p.translate, rotate: p.rotate, scale: None, pivot: [0.0; 3], order: p.rot_order.clone() })),
        _ => None,
    }
}

/// Writes the transform into the node. Each setting that changed and is animated gets a key at
/// `frame` (all its components), like a change made in the node's panel.
pub fn write_xform(n: &mut Node, x: &Xform, frame: i32) {
    let Some((kind, old)) = read_xform(n) else { return };
    match &mut n.kind {
        NodeKind::Card(p) | NodeKind::Axis(p) => {
            p.translate = x.translate;
            p.rotate = x.rotate;
            if let Some((s, u)) = x.scale {
                p.scale = s;
                p.uniform_scale = u;
            }
        }
        NodeKind::Light(p) => {
            p.translate = x.translate;
            p.rotate = x.rotate;
        }
        NodeKind::Camera(p) => {
            p.translate = x.translate;
            p.rotate = x.rotate;
        }
        _ => return,
    }
    let mut keyed: Vec<(String, f32)> = Vec::new();
    let mut vec3 = |field: &str, a: [f32; 3], b: [f32; 3]| {
        if a != b {
            keyed.extend((0..3).map(|i| (format!("/kind/{kind}/{field}/{i}"), b[i])));
        }
    };
    vec3("translate", old.translate, x.translate);
    vec3("rotate", old.rotate, x.rotate);
    if let (Some((s0, u0)), Some((s1, u1))) = (old.scale, x.scale) {
        vec3("scale", s0, s1);
        if u0 != u1 {
            keyed.push((format!("/kind/{kind}/uniform_scale"), u1));
        }
    }
    for (path, v) in keyed {
        if let Some(c) = n.anim.get_mut(&path).filter(|c| !c.has_expr() && !c.keys.is_empty()) {
            c.set_key(frame as f32, v);
        }
    }
}

/// The world matrix of what the node's own transform sits in: its parent axes (a Card: as
/// found in the scene viewed, `scene`).
pub fn parent_of(g: &Graph, sources: &[Arc<Source>], scene: Option<usize>, id: usize) -> M4 {
    let Some(n) = g.get(id) else { return geo3d::IDENT4 };
    match &n.kind {
        NodeKind::Card(cp) => scene
            .and_then(|s| geo3d::scene_objects(g, sources, s).0.into_iter().find(|c| c.node == id))
            .and_then(|c| geo3d::inv4(&cp.matrix()).map(|i| geo3d::mul4(&c.world, &i)))
            .unwrap_or(geo3d::IDENT4),
        _ => geo3d::axis_of(g, n.inputs.first().copied().flatten()),
    }
}

/// Where the handle of a transform sits in the world: its pivot.
fn centre_of(parent: &M4, x: &Xform) -> [f64; 3] {
    geo3d::apply4(parent, [0, 1, 2].map(|i| (x.translate[i] + x.pivot[i]) as f64))
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn norm(a: [f64; 3]) -> [f64; 3] {
    let l = dot(a, a).sqrt().max(1e-12);
    a.map(|v| v / l)
}

fn len3(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

/// The matrix's linear part (its translation dropped).
fn linear(m: &M4) -> M4 {
    let mut l = *m;
    for row in l.iter_mut().take(3) {
        row[3] = 0.0;
    }
    l
}

/// A world vector in the parent's space.
fn vec_in(parent: &M4, v: [f64; 3]) -> [f64; 3] {
    geo3d::inv4(&linear(parent)).map_or(v, |i| geo3d::apply4(&i, v))
}

/// Rotation of `deg` degrees around the unit axis `a` (right hand).
pub fn axis_angle(a: [f64; 3], deg: f64) -> M4 {
    let a = norm(a);
    let (s, c) = deg.to_radians().sin_cos();
    let k = 1.0 - c;
    let [x, y, z] = a;
    [
        [c + x * x * k, x * y * k - z * s, x * z * k + y * s, 0.0],
        [y * x * k + z * s, c + y * y * k, y * z * k - x * s, 0.0],
        [z * x * k - y * s, z * y * k + x * s, c + z * z * k, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// The rotation settings of `x` turned `deg` degrees around the world axis `a`, its parent
/// being `parent`; each angle stays the nearest turn to the one it had.
pub fn rotated(x: &Xform, parent: &M4, a: [f64; 3], deg: f64) -> [f32; 3] {
    let pl = linear(parent);
    let Some(pi) = geo3d::inv4(&pl) else { return x.rotate };
    let r0 = geo3d::rotation(x.rotate, &x.order);
    let r = geo3d::mul4(&pi, &geo3d::mul4(&axis_angle(a, deg), &geo3d::mul4(&pl, &r0)));
    // the parent's scale cancels out (uniform) or leaves a shear the decomposition fits
    let mut rr = r;
    for i in 0..3 {
        let c = norm([rr[0][i], rr[1][i], rr[2][i]]);
        for (j, v) in c.iter().enumerate() {
            rr[j][i] = *v;
        }
    }
    euler(&rr, &x.order, x.rotate)
}

/// The angles (degrees) of the rotation matrix `m` in the rotation order `order` (first letter
/// applied first), of the two solutions the one nearest to `near`, each angle on the turn
/// nearest to it.
pub fn euler(m: &M4, order: &str, near: [f32; 3]) -> [f32; 3] {
    let axis = |c: char| match c {
        'X' | 'x' => 0,
        'Y' | 'y' => 1,
        _ => 2,
    };
    let ax: Vec<usize> = order.chars().map(axis).collect();
    let (i, j, k) = match ax.as_slice() {
        [a, b, c] if a != b && b != c && a != c => (*a, *b, *c),
        _ => return near,
    };
    // R = Rk · Rj · Ri; s: +1 when (i, j, k) turns like (x, y, z)
    let s = if (j + 3 - i) % 3 == 1 { 1.0 } else { -1.0 };
    let sj = (-s * m[k][i]).clamp(-1.0, 1.0);
    let unwrap = |v: f64, n: f32| {
        let v = v.to_degrees() as f32;
        v + 360.0 * ((n - v) / 360.0).round()
    };
    let mut out = [0.0f32; 3];
    if sj.abs() > 1.0 - 1e-9 {
        // gimbal: the first angle kept, the last one takes the rest
        let tj = sj.asin();
        // Rk = R · Ri⁻¹ · Rj⁻¹, a turn around axis k
        let rk = geo3d::mul4(&geo3d::mul4(m, &geo3d::rot4(i, -(near[i] as f64))), &geo3d::rot4(j, -tj.to_degrees()));
        let (p, q) = match k {
            0 => (1, 2),
            1 => (2, 0),
            _ => (0, 1),
        };
        out[i] = near[i];
        out[j] = unwrap(tj, near[j]);
        out[k] = unwrap(rk[q][p].atan2(rk[p][p]), near[k]);
        return out;
    }
    let solve = |flip: bool| {
        let tj = if flip { std::f64::consts::PI - sj.asin() } else { sj.asin() };
        let c = tj.cos().signum();
        let ti = (s * m[k][j] * c).atan2(m[k][k] * c);
        let tk = (s * m[j][i] * c).atan2(m[i][i] * c);
        let mut r = [0.0f32; 3];
        r[i] = unwrap(ti, near[i]);
        r[j] = unwrap(tj, near[j]);
        r[k] = unwrap(tk, near[k]);
        r
    };
    let (a, b) = (solve(false), solve(true));
    let d = |r: [f32; 3]| (0..3).map(|q| (r[q] - near[q]).abs()).sum::<f32>();
    if d(b) < d(a) {
        b
    } else {
        a
    }
}

/// The view's camera seen on screen: world points to screen points and back.
pub struct Screen {
    pub cam: Cam,
    view: M4,
    k: M3,
    kinv: M3,
    rect: egui::Rect,
    ppp: f32,
}

impl Screen {
    /// `size`: the view in pixels, drawn in `rect` (points), `ppp` pixels per point.
    pub fn new(cam: Cam, size: (u32, u32), rect: egui::Rect, ppp: f32) -> Option<Screen> {
        let view = geo3d::inv4(&cam.world)?;
        let k = cam.k(size.0.max(1), size.1.max(1));
        let kinv = warp::inv(&k)?;
        Some(Screen { cam, view, k, kinv, rect, ppp })
    }

    pub fn eye(&self) -> [f64; 3] {
        geo3d::apply4(&self.cam.world, [0.0; 3])
    }

    /// The way the view looks (unit).
    pub fn forward(&self) -> [f64; 3] {
        norm(sub(geo3d::apply4(&self.cam.world, [0.0, 0.0, -1.0]), self.eye()))
    }

    pub fn right_up(&self) -> ([f64; 3], [f64; 3]) {
        let o = self.eye();
        (norm(sub(geo3d::apply4(&self.cam.world, [1.0, 0.0, 0.0]), o)), norm(sub(geo3d::apply4(&self.cam.world, [0.0, 1.0, 0.0]), o)))
    }

    /// Distance in front of the camera.
    pub fn depth(&self, p: [f64; 3]) -> f64 {
        -geo3d::apply4(&self.view, p)[2]
    }

    /// The screen point of `p`; None behind the camera.
    pub fn pt(&self, p: [f64; 3]) -> Option<Pos2> {
        let c = geo3d::apply4(&self.view, p);
        if c[2] > -1e-9 {
            return None;
        }
        let r = warp::apply(&self.k, [c[0] / -c[2], c[1] / -c[2]]);
        Some(egui::pos2(self.rect.min.x + r[0] as f32 / self.ppp, self.rect.min.y + r[1] as f32 / self.ppp))
    }

    /// The ray under the screen point `s`: origin and unit direction.
    pub fn ray(&self, s: Pos2) -> ([f64; 3], [f64; 3]) {
        let px = [((s.x - self.rect.min.x) * self.ppp) as f64, ((s.y - self.rect.min.y) * self.ppp) as f64];
        let q = warp::apply(&self.kinv, px);
        let o = self.eye();
        (o, norm(sub(geo3d::apply4(&self.cam.world, [q[0], q[1], -1.0]), o)))
    }

    /// World length that shows `points` long at `p`.
    pub fn world_len(&self, p: [f64; 3], points: f32) -> f64 {
        let fx = self.k[0][0].abs().max(1e-9);
        points as f64 * self.ppp as f64 * self.depth(p).max(1e-9) / fx
    }
}

/// Handle size on screen (points).
const HANDLE_PT: f32 = 90.0;
/// Pick distance of a handle part (points).
const PICK_PT: f32 = 8.0;

/// The handle of the selected object this frame.
pub struct Rig {
    pub node: usize,
    pub xf: Xform,
    pub parent: M4,
    pub centre: [f64; 3],
    /// Its three axes in the world (unit).
    pub axes: [[f64; 3]; 3],
    /// Its length in the world.
    pub len: f64,
}

/// The handle of the node `id`, when it has one in `mode`.
pub fn rig(g: &Graph, sources: &[Arc<Source>], scene: Option<usize>, id: usize, mode: HandleMode, local: bool, scr: &Screen) -> Option<Rig> {
    if mode == HandleMode::Off {
        return None;
    }
    let (_, xf) = read_xform(g.get(id)?)?;
    if mode == HandleMode::Scale && xf.scale.is_none() {
        return None;
    }
    let parent = parent_of(g, sources, scene, id);
    let centre = centre_of(&parent, &xf);
    scr.pt(centre)?;
    let world = geo3d::mul4(&parent, &xf.matrix());
    let axes = if local || mode == HandleMode::Scale { [0, 1, 2].map(|i| norm([world[0][i], world[1][i], world[2][i]])) } else { [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] };
    let len = scr.world_len(centre, HANDLE_PT);
    Some(Rig { node: id, xf, parent, centre, axes, len })
}

fn seg_dist(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let l2 = ab.length_sq();
    let t = if l2 > 0.0 { ((p - a).dot(ab) / l2).clamp(0.0, 1.0) } else { 0.0 };
    (p - (a + ab * t)).length()
}

/// Two unit vectors across the axis `a`.
fn across(a: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let h = if a[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let u = norm(cross(a, h));
    (u, cross(a, u))
}

/// The ring of the rotation handle around axis `i`.
fn ring(r: &Rig, i: usize, scr: &Screen) -> Vec<Option<Pos2>> {
    let (u, w) = across(r.axes[i]);
    (0..=64)
        .map(|k| {
            let a = k as f64 / 64.0 * std::f64::consts::TAU;
            let (s, c) = a.sin_cos();
            scr.pt([0, 1, 2].map(|j| r.centre[j] + r.len * (c * u[j] + s * w[j])))
        })
        .collect()
}

/// The part of the handle under the screen point `m`.
pub fn hit(r: &Rig, mode: HandleMode, scr: &Screen, m: Pos2) -> Option<Part> {
    let c = scr.pt(r.centre)?;
    if mode != HandleMode::Rotate && (m - c).length() <= PICK_PT {
        return Some(Part::Centre);
    }
    let mut best: Option<(f32, usize)> = None;
    for i in 0..3 {
        let d = match mode {
            HandleMode::Rotate => ring(r, i, scr).windows(2).filter_map(|w| Some(seg_dist(m, w[0]?, w[1]?))).fold(f32::MAX, f32::min),
            _ => match scr.pt([0, 1, 2].map(|j| r.centre[j] + r.axes[i][j] * r.len)) {
                Some(tip) => seg_dist(m, c, tip),
                None => f32::MAX,
            },
        };
        if d <= PICK_PT && best.is_none_or(|b| d < b.0) {
            best = Some((d, i));
        }
    }
    best.map(|(_, i)| Part::Axis(i))
}

/// An object the soft selection moves with the selected one.
#[derive(Clone, Debug)]
pub struct SoftObj {
    pub node: usize,
    pub start: Xform,
    pub parent: M4,
    pub weight: f64,
}

/// The objects around `centre` (other than `node`) and their share of the move.
pub fn soft_objects(g: &Graph, sources: &[Arc<Source>], scene: Option<usize>, node: usize, centre: [f64; 3], soft: &SoftSelection) -> Vec<SoftObj> {
    let cards: Vec<(usize, M4)> = scene.map(|s| geo3d::scene_objects(g, sources, s).0.into_iter().map(|c| (c.node, c.world)).collect()).unwrap_or_default();
    let mut out = Vec::new();
    for id in g.ids() {
        if id == node {
            continue;
        }
        let Some((_, xf)) = g.get(id).and_then(read_xform) else { continue };
        let parent = match (&g.get(id).map(|n| &n.kind), cards.iter().find(|c| c.0 == id)) {
            (Some(NodeKind::Card(_)), Some((_, w))) => geo3d::inv4(&xf.matrix()).map_or(geo3d::IDENT4, |i| geo3d::mul4(w, &i)),
            (Some(NodeKind::Card(_)), None) => geo3d::IDENT4,
            _ => parent_of(g, sources, scene, id),
        };
        let w = soft.weight(len3(sub(centre_of(&parent, &xf), centre)));
        if w > 0.0 {
            out.push(SoftObj { node: id, start: xf, parent, weight: w });
        }
    }
    out
}

/// A handle being dragged: everything taken when the drag started.
#[derive(Clone, Debug)]
pub struct HandleDrag {
    pub node: usize,
    pub mode: HandleMode,
    pub part: Part,
    pub start: Xform,
    pub parent: M4,
    pub centre: [f64; 3],
    pub axis: [f64; 3],
    pub len: f64,
    pub press: Pos2,
    /// Translate: position along the axis, or the point of the view's plane, under the press.
    s0: f64,
    hit0: [f64; 3],
    /// Rotate: angle of the pointer around the centre on screen (last, and turned so far).
    last: f64,
    turned: f64,
    pub soft: Vec<SoftObj>,
}

/// Parameter of the point of the line (c, a) nearest to the ray (o, d); None when they are
/// parallel.
fn along(c: [f64; 3], a: [f64; 3], o: [f64; 3], d: [f64; 3]) -> Option<f64> {
    let w0 = sub(c, o);
    let b = dot(a, d);
    let (aa, dd) = (dot(a, a), dot(d, d));
    let den = aa * dd - b * b;
    if den.abs() < 1e-9 {
        return None;
    }
    let (e, f) = (dot(a, w0), dot(d, w0));
    Some((b * f - dd * e) / den)
}

/// Where the ray (o, d) meets the plane through `c` facing `n`.
fn on_plane(c: [f64; 3], n: [f64; 3], o: [f64; 3], d: [f64; 3]) -> Option<[f64; 3]> {
    let den = dot(n, d);
    if den.abs() < 1e-9 {
        return None;
    }
    let t = dot(n, sub(c, o)) / den;
    Some([0, 1, 2].map(|i| o[i] + d[i] * t))
}

fn screen_angle(c: Pos2, m: Pos2) -> f64 {
    ((c.y - m.y) as f64).atan2((m.x - c.x) as f64)
}

impl HandleDrag {
    pub fn start(r: &Rig, mode: HandleMode, part: Part, press: Pos2, scr: &Screen, soft: Vec<SoftObj>) -> HandleDrag {
        let axis = match part {
            Part::Axis(i) => r.axes[i],
            Part::Centre => scr.forward(),
        };
        let (o, d) = scr.ray(press);
        let s0 = along(r.centre, axis, o, d).unwrap_or(0.0);
        let hit0 = on_plane(r.centre, scr.forward(), o, d).unwrap_or(r.centre);
        let last = scr.pt(r.centre).map_or(0.0, |c| screen_angle(c, press));
        HandleDrag { node: r.node, mode, part, start: r.xf.clone(), parent: r.parent, centre: r.centre, axis, len: r.len, press, s0, hit0, last, turned: 0.0, soft }
    }

    /// The transforms for the pointer at `m`: the dragged node's, then the soft selection's.
    pub fn update(&mut self, scr: &Screen, m: Pos2) -> Vec<(usize, Xform)> {
        let mut out = Vec::new();
        match self.mode {
            HandleMode::Translate => {
                let (o, d) = scr.ray(m);
                let delta = match self.part {
                    Part::Axis(_) => match along(self.centre, self.axis, o, d) {
                        Some(s) => self.axis.map(|a| a * (s - self.s0)),
                        None => return out,
                    },
                    Part::Centre => match on_plane(self.centre, scr.forward(), o, d) {
                        Some(h) => sub(h, self.hit0),
                        None => return out,
                    },
                };
                let moved = |x: &Xform, parent: &M4, w: f64| {
                    let v = vec_in(parent, delta.map(|c| c * w));
                    Xform { translate: [0, 1, 2].map(|i| x.translate[i] + v[i] as f32), ..x.clone() }
                };
                out.push((self.node, moved(&self.start, &self.parent, 1.0)));
                for s in &self.soft {
                    out.push((s.node, moved(&s.start, &s.parent, s.weight)));
                }
            }
            HandleMode::Rotate => {
                let Some(c) = scr.pt(self.centre) else { return out };
                let a = screen_angle(c, m);
                let mut step = a - self.last;
                step = (step + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
                self.turned += step;
                self.last = a;
                // seen from the axis' tip, a turn to the left is positive
                let sign = if dot(self.axis, sub(scr.eye(), self.centre)) >= 0.0 { 1.0 } else { -1.0 };
                let deg = self.turned.to_degrees() * sign;
                out.push((self.node, Xform { rotate: rotated(&self.start, &self.parent, self.axis, deg), ..self.start.clone() }));
                // the soft selection turns around the same centre, by its share
                for s in &self.soft {
                    let d = deg * s.weight;
                    let p0 = centre_of(&s.parent, &s.start);
                    let p1 = geo3d::apply4(&axis_angle(self.axis, d), sub(p0, self.centre));
                    let p1 = [0, 1, 2].map(|i| p1[i] + self.centre[i]);
                    let v = vec_in(&s.parent, sub(p1, p0));
                    let t = [0, 1, 2].map(|i| s.start.translate[i] + v[i] as f32);
                    out.push((s.node, Xform { translate: t, rotate: rotated(&s.start, &s.parent, self.axis, d), ..s.start.clone() }));
                }
            }
            HandleMode::Scale => {
                let Some((s0, u0)) = self.start.scale else { return out };
                let Some(c) = scr.pt(self.centre) else { return out };
                let x = match self.part {
                    Part::Axis(i) => {
                        let Some(tip) = scr.pt([0, 1, 2].map(|j| self.centre[j] + self.axis[j] * self.len)) else { return out };
                        let u = tip - c;
                        let l = u.length().max(1.0);
                        let f = (1.0 + (m - self.press).dot(u) / (l * l)).max(1e-3);
                        let mut s = s0;
                        s[i] = s0[i] * f;
                        Xform { scale: Some((s, u0)), ..self.start.clone() }
                    }
                    Part::Centre => {
                        let f = (1.0 + (m.x - self.press.x) / HANDLE_PT).max(1e-3);
                        Xform { scale: Some((s0, u0 * f)), ..self.start.clone() }
                    }
                };
                out.push((self.node, x));
            }
            HandleMode::Off => {}
        }
        out
    }
}

/// Writes the transforms of a handle's drag (keys at `frame` for animated settings).
pub fn apply(g: &mut Graph, moves: &[(usize, Xform)]) {
    let frame = g.frame;
    for (id, x) in moves {
        if let Some(n) = g.get_mut(*id) {
            write_xform(n, x, frame);
        }
    }
}

/// Moves the Camera node `id` so that it stands at `world` (under its parent axes): the view
/// locked to it was moved. Err: why it cannot move (read from a file); no such camera: nothing.
pub fn set_camera_world(g: &mut Graph, id: usize, world: &M4) -> Result<(), &'static str> {
    let frame = g.frame;
    let parent = geo3d::axis_of(g, g.get(id).and_then(|n| n.inputs.first().copied().flatten()));
    let Some(pinv) = geo3d::inv4(&parent) else { return Ok(()) };
    let Some(n) = g.get_mut(id).filter(|n| matches!(n.kind, NodeKind::Camera(_))) else { return Ok(()) };
    let Some((_, x)) = read_xform(n) else { return Err("This camera comes from a file: uncheck “use the file” in its panel to move it.") };
    let local = geo3d::mul4(&pinv, world);
    let mut rigid = local;
    for i in 0..3 {
        let c = norm([rigid[0][i], rigid[1][i], rigid[2][i]]);
        for (j, v) in c.iter().enumerate() {
            rigid[j][i] = *v;
        }
    }
    let tr = [0, 1, 2].map(|i| local[i][3] as f32);
    let rot = euler(&rigid, &x.order, x.rotate);
    write_xform(n, &Xform { translate: tr, rotate: rot, ..x }, frame);
    Ok(())
}

/// The keys of the 3D view (mouse over it, nothing typed): views, handles, soft selection,
/// lock, settings. A message to show, if any.
pub fn handle_view3d_keys(ctx: &egui::Context, v: &mut View3d, g: &Graph) -> Option<String> {
    let pressed = |a: Act| ctx.input(|i| keys::pressed(i, a));
    let mut msg = None;
    for o in Ortho::ALL {
        if pressed(o.act()) {
            v.set_ortho(Some(o), g);
        }
    }
    if pressed(Act::ViewPerspective) {
        v.set_ortho(None, g);
    }
    for (a, m) in [(Act::HandleTranslate, HandleMode::Translate), (Act::HandleRotate, HandleMode::Rotate), (Act::HandleScale, HandleMode::Scale)] {
        if pressed(a) {
            v.handle = m;
        }
    }
    if pressed(Act::View3dSettings) {
        v.settings_open = !v.settings_open;
    }
    // soft selection: on / off when its key is released without a drag (held + drag: the radius)
    if pressed(Act::SoftSelection) {
        v.n_armed = true;
    }
    let soft_key = soft_key();
    if v.n_armed && soft_key.is_some_and(|k| ctx.input(|i| i.key_released(k))) {
        if !v.n_used {
            v.opts.soft.on = !v.opts.soft.on;
            msg = Some(if v.opts.soft.on { fill(t("Soft selection on ({} held + drag: radius)"), &[&keys::keymap().label(Act::SoftSelection)]) } else { t("Soft selection off").to_string() });
        }
        v.n_used = false;
        v.n_armed = false;
    }
    if pressed(Act::LockCamera) {
        msg = Some(toggle_lock(v, g));
    }
    msg
}

/// The key of the soft selection's shortcut (N by default), held to change its radius.
fn soft_key() -> Option<egui::Key> {
    keys::keymap().combos(Act::SoftSelection).first().map(|c| c.key)
}

/// Ctrl+L: locks the view to the camera looked through, or unlocks it. The message to show.
pub fn toggle_lock(v: &mut View3d, g: &Graph) -> String {
    match v.through.and_then(|id| g.get(id)) {
        Some(n) if v.lock => {
            v.lock = false;
            fill(t("View unlocked from {}"), &[&n.name])
        }
        Some(n) => {
            v.lock = true;
            fill(t("View locked to {}: moving the view moves the camera"), &[&n.name])
        }
        None => {
            v.lock = false;
            fill(t("Look through a camera first (viewer bar), then {} locks the view to it"), &[&keys::keymap().label(Act::LockCamera)])
        }
    }
}

/// N held over the 3D view and a left drag: the soft selection's radius follows the drag
/// (right: larger). True while it takes the drag.
pub fn soft_radius_drag(ctx: &egui::Context, resp: &egui::Response, v: &mut View3d) -> bool {
    if !v.n_armed || !soft_key().is_some_and(|k| ctx.input(|i| i.key_down(k))) {
        return false;
    }
    if resp.dragged_by(egui::PointerButton::Primary) {
        let d = resp.drag_delta();
        v.opts.soft.radius = (v.opts.soft.radius * (d.x * 0.01).exp()).clamp(1e-3, 1e5);
        v.opts.soft.on = true;
        v.n_used = true;
    }
    true
}

/// The handles of the selected object, under the pointer and dragged: moves the node (and the
/// soft selection). True while the pointer belongs to the handle (no orbit, no pick).
#[allow(clippy::too_many_arguments)]
pub fn handles_input(ctx: &egui::Context, resp: &egui::Response, v: &mut View3d, g: &mut Graph, sources: &[Arc<Source>], scene: Option<usize>, selected: Option<usize>, scr: &Screen) -> bool {
    if let Some(mut d) = v.drag.take() {
        let down = ctx.input(|i| i.pointer.primary_down());
        if let (true, Some(m)) = (down, ctx.input(|i| i.pointer.latest_pos())) {
            let moves = d.update(scr, m);
            apply(g, &moves);
            v.drag = Some(d);
        }
        return true;
    }
    let Some(id) = selected else {
        v.hover = None;
        return false;
    };
    let Some(r) = rig(g, sources, scene, id, v.handle, v.opts.handles_local, scr) else {
        v.hover = None;
        return false;
    };
    let shift_or_ctrl = ctx.input(|i| i.modifiers.shift || i.modifiers.command || i.modifiers.alt);
    v.hover = if shift_or_ctrl { None } else { resp.hover_pos().and_then(|m| hit(&r, v.handle, scr, m)) };
    if resp.drag_started_by(egui::PointerButton::Primary) && !shift_or_ctrl {
        let press = ctx.input(|i| i.pointer.press_origin()).or(resp.interact_pointer_pos());
        if let Some((press, part)) = press.and_then(|p| hit(&r, v.handle, scr, p).map(|h| (p, h))) {
            // the soft selection follows moves and turns
            let soft = if v.opts.soft.on && v.handle != HandleMode::Scale { soft_objects(g, sources, scene, id, r.centre, &v.opts.soft) } else { Vec::new() };
            let mut d = HandleDrag::start(&r, v.handle, part, press, scr, soft);
            if let Some(m) = ctx.input(|i| i.pointer.latest_pos()) {
                let moves = d.update(scr, m);
                apply(g, &moves);
            }
            v.drag = Some(d);
            return true;
        }
    }
    v.hover.is_some()
}

const AXIS_COLOURS: [Color32; 3] = [Color32::from_rgb(220, 70, 70), Color32::from_rgb(90, 200, 90), Color32::from_rgb(80, 130, 235)];
const LIT: Color32 = Color32::from_rgb(255, 210, 60);

/// Draws the handle of the selected object and the soft selection around it.
#[allow(clippy::too_many_arguments)]
pub fn draw_handles(painter: &egui::Painter, v: &View3d, g: &Graph, sources: &[Arc<Source>], scene: Option<usize>, selected: Option<usize>, scr: &Screen) {
    let Some(id) = selected else { return };
    let Some(r) = rig(g, sources, scene, id, v.handle, v.opts.handles_local, scr) else { return };
    let Some(c) = scr.pt(r.centre) else { return };
    let active = v.drag.as_ref().map(|d| d.part).or(v.hover);
    let col = |p: Part, base: Color32| if active == Some(p) { LIT } else { base };
    // soft selection: its radius around the object, the objects it pulls (brighter: more)
    if v.opts.soft.on {
        let (right, up) = scr.right_up();
        let rad = v.opts.soft.radius as f64;
        let pts: Vec<Pos2> = (0..=72)
            .filter_map(|k| {
                let a = k as f64 / 72.0 * std::f64::consts::TAU;
                scr.pt([0, 1, 2].map(|i| r.centre[i] + rad * (a.cos() * right[i] + a.sin() * up[i])))
            })
            .collect();
        painter.add(egui::Shape::line(pts, Stroke::new(1.0, Color32::from_rgb(255, 150, 60).gamma_multiply(0.8))));
        for s in soft_objects(g, sources, scene, id, r.centre, &v.opts.soft) {
            if let Some(p) = scr.pt(centre_of(&s.parent, &s.start)) {
                painter.circle_filled(p, 4.0, Color32::from_rgb(255, 150, 60).gamma_multiply(0.25 + 0.75 * s.weight as f32));
            }
        }
    }
    let tip = |i: usize| scr.pt([0, 1, 2].map(|j| r.centre[j] + r.axes[i][j] * r.len));
    match v.handle {
        HandleMode::Translate | HandleMode::Scale => {
            for i in 0..3 {
                let Some(e) = tip(i) else { continue };
                let k = col(Part::Axis(i), AXIS_COLOURS[i]);
                painter.line_segment([c, e], Stroke::new(2.2, k));
                if v.handle == HandleMode::Translate {
                    // an arrow head along the axis
                    let dir = (e - c).normalized();
                    let side = egui::vec2(-dir.y, dir.x);
                    painter.add(egui::Shape::convex_polygon(vec![e + dir * 10.0, e + side * 4.5, e - side * 4.5], k, Stroke::NONE));
                } else {
                    painter.rect_filled(egui::Rect::from_center_size(e, egui::vec2(8.0, 8.0)), 1.0, k);
                }
            }
            let k = col(Part::Centre, Color32::from_gray(230));
            painter.rect_stroke(egui::Rect::from_center_size(c, egui::vec2(10.0, 10.0)), 1.0, Stroke::new(1.6, k), egui::StrokeKind::Middle);
        }
        HandleMode::Rotate => {
            for i in 0..3 {
                let k = col(Part::Axis(i), AXIS_COLOURS[i]);
                let pts = ring(&r, i, scr);
                for w in pts.windows(2) {
                    if let (Some(a), Some(b)) = (w[0], w[1]) {
                        painter.line_segment([a, b], Stroke::new(if active == Some(Part::Axis(i)) { 2.6 } else { 1.8 }, k));
                    }
                }
            }
            painter.circle_filled(c, 2.5, Color32::from_gray(230));
        }
        HandleMode::Off => {}
    }
}

/// The grid of the 3D view: `spacing` apart, `lines` on each side of the origin, across world
/// axis `normal` (1: the ground). The two axes through the origin in their colours.
pub fn grid_lines(spacing: f64, lines: i32, normal: usize) -> Vec<([f64; 3], [f64; 3], Option<usize>)> {
    let (i, j) = match normal {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    };
    let ext = lines as f64 * spacing;
    let mut out = Vec::new();
    for m in -lines..=lines {
        let f = m as f64 * spacing;
        // along axis i, at j = f; along axis j, at i = f
        let mut a = [0.0; 3];
        let mut b = [0.0; 3];
        (a[i], a[j], b[i], b[j]) = (-ext, f, ext, f);
        out.push((a, b, (m == 0).then_some(i)));
        let mut a = [0.0; 3];
        let mut b = [0.0; 3];
        (a[j], a[i], b[j], b[i]) = (-ext, f, ext, f);
        out.push((a, b, (m == 0).then_some(j)));
    }
    out
}

pub fn axis_colour(i: usize) -> Color32 {
    AXIS_COLOURS[i.min(2)]
}

/// The 3D view's entries of the viewer's right-click menu.
pub fn context_menu(ui: &mut egui::Ui, v: &mut View3d, g: &Graph) -> Option<String> {
    let mut msg = None;
    ui.label(egui::RichText::new(t("3D view")).strong());
    if crate::theme::radio(ui, v.ortho.is_none(), format!("{}   {}", t("Perspective"), keys::keymap().label(Act::ViewPerspective))).clicked() {
        v.set_ortho(None, g);
        ui.close();
    }
    for o in Ortho::ALL {
        if crate::theme::radio(ui, v.ortho == Some(o), format!("{}   {}", t(o.label()), keys::keymap().label(o.act()))).clicked() {
            v.set_ortho(Some(o), g);
            ui.close();
        }
    }
    ui.separator();
    let km = keys::keymap();
    for (m, label, key) in [
        (HandleMode::Translate, "Translate", km.label(Act::HandleTranslate)),
        (HandleMode::Rotate, "Rotate", km.label(Act::HandleRotate)),
        (HandleMode::Scale, "Scale", km.label(Act::HandleScale)),
        (HandleMode::Off, "No handles", String::new()),
    ] {
        if crate::theme::radio(ui, v.handle == m, format!("{}   {key}", t(label))).clicked() {
            v.handle = m;
            ui.close();
        }
    }
    if crate::theme::checkbox(ui, &mut v.opts.handles_local, t("Handles on the object's own axes")).clicked() {
        ui.close();
    }
    if crate::theme::checkbox(ui, &mut v.opts.soft.on, &format!("{}   {}", t("Soft selection"), km.label(Act::SoftSelection))).clicked() {
        ui.close();
    }
    let mut lock = v.lock;
    if ui.add_enabled(v.through.is_some(), egui::Checkbox::new(&mut lock, format!("{}   {}", t("Lock the view to the camera"), km.label(Act::LockCamera)))).clicked() {
        msg = Some(toggle_lock(v, g));
        ui.close();
    }
    if ui.button(format!("{}   {}", t("3D view settings…"), km.label(Act::View3dSettings))).clicked() {
        v.settings_open = true;
        ui.close();
    }
    ui.separator();
    msg
}

fn num(ui: &mut egui::Ui, label: &'static str, v: &mut f32, speed: f64, range: std::ops::RangeInclusive<f32>) {
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, label);
        crate::numfield::add(ui, egui::DragValue::new(v).speed(speed).range(range));
    });
}

/// The 3D view's settings window (Shift+S over the 3D view).
pub fn settings_window(ctx: &egui::Context, v: &mut View3d, g: &Graph) -> Option<String> {
    if !v.settings_open {
        return None;
    }
    let mut open = true;
    let mut msg = None;
    egui::Window::new(t("3D view settings")).id(egui::Id::new("view3d_settings")).open(&mut open).resizable(false).collapsible(false).show(ctx, |ui| {
        let o = &mut v.opts;
        crate::sections::band(ui, "Grid");
        crate::guide_ui::checkbox(ui, &mut o.grid, "show the grid");
        num(ui, "spacing", &mut o.grid_spacing, 0.01, 0.001..=1e5);
        let mut lines = o.grid_lines as f32;
        num(ui, "lines on each side", &mut lines, 0.2, 1.0..=200.0);
        o.grid_lines = lines.round().clamp(1.0, 200.0) as u32;
        crate::sections::band(ui, "Camera of the view");
        num(ui, "focal length (mm)", &mut o.focal, 0.2, 2.0..=1000.0);
        num(ui, "near (0: automatic)", &mut o.near, 0.01, 0.0..=1e6);
        num(ui, "far (0: automatic)", &mut o.far, 1.0, 0.0..=1e9);
        crate::sections::band(ui, "Background");
        ui.horizontal(|ui| {
            let mut own = o.background.is_some();
            if crate::theme::radio(ui, !own, t("the viewer's")).clicked() {
                own = false;
            }
            if crate::theme::radio(ui, own, t("colour")).clicked() {
                own = true;
            }
            match (own, o.background) {
                (false, Some(_)) => o.background = None,
                (true, None) => o.background = Some([0.13, 0.13, 0.13]),
                _ => {}
            }
            if let Some(b) = o.background.as_mut() {
                let mut c = [b[0], b[1], b[2], 1.0];
                if crate::color_picker::button(ui, egui::Id::new("view3d_bg"), &mut c, 1.0, false, t("3D view background")) {
                    *b = [c[0], c[1], c[2]];
                }
            }
        });
        crate::sections::band(ui, "Display");
        crate::guide_ui::checkbox(ui, &mut o.show_cards, "card outlines");
        crate::guide_ui::checkbox(ui, &mut o.show_cameras, "cameras");
        crate::guide_ui::checkbox(ui, &mut o.show_lights, "lights");
        crate::guide_ui::checkbox(ui, &mut o.show_axes, "axes");
        crate::guide_ui::checkbox(ui, &mut o.show_points, "solved points (CameraTracker)");
        crate::sections::band(ui, "Handles");
        ui.horizontal(|ui| {
            for (m, label) in [(HandleMode::Translate, "Translate"), (HandleMode::Rotate, "Rotate"), (HandleMode::Scale, "Scale"), (HandleMode::Off, "No handles")] {
                crate::theme::radio_value(ui, &mut v.handle, m, t(label));
            }
        });
        let o = &mut v.opts;
        ui.horizontal(|ui| {
            crate::theme::radio_value(ui, &mut o.handles_local, false, t("world axes"));
            crate::theme::radio_value(ui, &mut o.handles_local, true, t("object's axes"));
        });
        crate::sections::band(ui, "Soft selection");
        crate::guide_ui::checkbox(ui, &mut o.soft.on, "Soft selection");
        num(ui, "radius (its key held + drag)", &mut o.soft.radius, 0.01, 0.001..=1e5);
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "falloff");
            crate::theme::radio_value(ui, &mut o.soft.falloff, Falloff::Smooth, t("smooth"));
            crate::theme::radio_value(ui, &mut o.soft.falloff, Falloff::Linear, t("linear"));
        });
        ui.weak(t("Moving or turning the selected object with its handle moves the cards, axes, lights and cameras within the radius too, less and less towards its edge."));
        crate::sections::band(ui, "Camera");
        let mut lock = v.lock;
        if ui.add_enabled(v.through.is_some(), egui::Checkbox::new(&mut lock, t("Lock the view to the camera"))).clicked() {
            msg = Some(toggle_lock(v, g));
        }
        ui.weak(t("Locked, orbiting, panning, zooming and rolling the view move the camera looked through (undoable, keyed when its settings are animated)."));
        if ui.button(t("Default settings")).clicked() {
            v.opts = View3dSettings::default();
        }
    });
    if !open {
        v.settings_open = false;
    }
    msg
}

/// Assistant tool viewer_settings, `view_3d` part: reads and changes the 3D view.
pub fn apply_json(a: &serde_json::Value, view3d: &mut Option<View3d>, keep: &mut View3d, g: &Graph) -> Result<serde_json::Value, String> {
    use serde_json::Value;
    if let Some(on) = a.get("on").and_then(Value::as_bool) {
        match (on, view3d.is_some()) {
            (true, false) => *view3d = Some(std::mem::take(keep)),
            (false, true) => *keep = view3d.take().unwrap_or_default(),
            _ => {}
        }
    }
    let v = match view3d.as_mut() {
        Some(v) => v,
        None => &mut *keep,
    };
    if let Some(c) = a.get("through") {
        match c.as_u64() {
            Some(id) if matches!(g.get(id as usize).map(|n| &n.kind), Some(NodeKind::Camera(_))) => {
                v.ortho = None;
                v.through = Some(id as usize);
            }
            Some(id) => return Err(format!("node {id} is not a Camera")),
            None => {
                v.through = None;
                v.lock = false;
            }
        }
    }
    if let Some(s) = a.get("view").and_then(Value::as_str) {
        if s.eq_ignore_ascii_case("perspective") {
            v.set_ortho(None, g);
        } else {
            let o = Ortho::from_name(s).ok_or_else(|| format!("unknown view “{s}” (perspective, top, bottom, left, right, front, back)"))?;
            v.set_ortho(Some(o), g);
        }
    }
    if let Some(l) = a.get("lock").and_then(Value::as_bool) {
        if l && v.through.is_none() {
            return Err("lock: look through a camera first (`through`: its node id)".into());
        }
        v.lock = l;
    }
    if let Some(s) = a.get("handles").and_then(Value::as_str) {
        v.handle = HandleMode::from_name(s).ok_or_else(|| format!("unknown handles “{s}” (translate, rotate, scale, off)"))?;
    }
    if let Some(s) = a.get("handle_axes").and_then(Value::as_str) {
        v.opts.handles_local = match s {
            "local" | "object" => true,
            "world" => false,
            _ => return Err(format!("unknown handle_axes “{s}” (world, local)")),
        };
    }
    let f = |k: &str| a.get(k).and_then(Value::as_f64).map(|x| x as f32);
    if let Some(b) = a.get("soft_selection").and_then(Value::as_bool) {
        v.opts.soft.on = b;
    }
    if let Some(r) = f("soft_radius") {
        v.opts.soft.radius = r.clamp(1e-3, 1e5);
    }
    if let Some(s) = a.get("soft_falloff").and_then(Value::as_str) {
        v.opts.soft.falloff = match s {
            "smooth" => Falloff::Smooth,
            "linear" => Falloff::Linear,
            _ => return Err(format!("unknown soft_falloff “{s}” (smooth, linear)")),
        };
    }
    if let Some(b) = a.get("grid").and_then(Value::as_bool) {
        v.opts.grid = b;
    }
    if let Some(x) = f("grid_spacing") {
        v.opts.grid_spacing = x.clamp(1e-3, 1e5);
    }
    if let Some(x) = f("grid_lines") {
        v.opts.grid_lines = x.round().clamp(1.0, 200.0) as u32;
    }
    if let Some(x) = f("near") {
        v.opts.near = x.max(0.0);
    }
    if let Some(x) = f("far") {
        v.opts.far = x.max(0.0);
    }
    if let Some(x) = f("focal") {
        v.opts.focal = x.clamp(2.0, 1000.0);
    }
    if let Some(b) = a.get("background") {
        v.opts.background = match b {
            Value::String(s) if s == "viewer" => None,
            Value::Array(c) if c.len() >= 3 => Some([0, 1, 2].map(|i| c[i].as_f64().unwrap_or(0.0) as f32)),
            _ => return Err("background: \"viewer\" or [r, g, b]".into()),
        };
    }
    Ok(state_json(view3d.is_some(), view3d.as_ref().unwrap_or(&*keep)))
}

/// The 3D view's state as agents read it.
pub fn state_json(on: bool, v: &View3d) -> serde_json::Value {
    serde_json::json!({
        "on": on,
        "view": v.ortho.map_or("perspective", Ortho::name),
        "through": v.through,
        "lock": v.lock,
        "handles": v.handle.name(),
        "handle_axes": if v.opts.handles_local { "local" } else { "world" },
        "soft_selection": v.opts.soft.on,
        "soft_radius": v.opts.soft.radius,
        "soft_falloff": v.opts.soft.falloff.name(),
        "grid": v.opts.grid,
        "grid_spacing": v.opts.grid_spacing,
        "grid_lines": v.opts.grid_lines,
        "near": v.opts.near,
        "far": v.opts.far,
        "focal": v.opts.focal,
        "background": v.opts.background.map_or(serde_json::json!("viewer"), |c| serde_json::json!(c)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use adam_engine::{AxisParams, CameraParams, CardParams};

    fn close(a: [f32; 3], b: [f32; 3], eps: f32) -> bool {
        (0..3).all(|i| (a[i] - b[i]).abs() < eps)
    }

    /// The orthographic views look along their axis, V gives the perspective back as it was.
    #[test]
    fn orthographic_views() {
        let g = Graph::default();
        let mut v = View3d { yaw: 30.0, pitch: -20.0, ..Default::default() };
        let ahead = |v: &View3d| {
            let c = v.cam();
            norm(sub(geo3d::apply4(&c.world, [0.0, 0.0, -1.0]), geo3d::apply4(&c.world, [0.0; 3])))
        };
        for (o, want) in [(Ortho::Top, [0.0, -1.0, 0.0]), (Ortho::Bottom, [0.0, 1.0, 0.0]), (Ortho::Left, [1.0, 0.0, 0.0]), (Ortho::Right, [-1.0, 0.0, 0.0]), (Ortho::Front, [0.0, 0.0, -1.0]), (Ortho::Back, [0.0, 0.0, 1.0])] {
            v.set_ortho(Some(o), &g);
            let f = ahead(&v);
            assert!((0..3).all(|i| (f[i] - want[i]).abs() < 1e-9), "{o:?}: {f:?}");
        }
        // top: x to the right, −z up the screen
        v.set_ortho(Some(Ortho::Top), &g);
        let c = v.cam();
        let o = geo3d::apply4(&c.world, [0.0; 3]);
        let right = sub(geo3d::apply4(&c.world, [1.0, 0.0, 0.0]), o);
        let up = sub(geo3d::apply4(&c.world, [0.0, 1.0, 0.0]), o);
        assert!((right[0] - 1.0).abs() < 1e-9 && (up[2] + 1.0).abs() < 1e-9);
        // nearly no perspective: a unit square at the target and one a whole view distance
        // nearer show within 1 % of the same size
        let size = (800, 600);
        let w = |z: f64| {
            let a = c.project([0.0, z, 0.0], size.0, size.1).unwrap().0;
            let b = c.project([1.0, z, 0.0], size.0, size.1).unwrap().0;
            (b[0] - a[0]).abs()
        };
        assert!((w(v.dist) / w(0.0) - 1.0).abs() < 0.01);
        v.set_ortho(None, &g);
        assert_eq!((v.yaw, v.pitch, v.ortho), (30.0, -20.0, None));
    }

    /// Soft selection: full share at the centre, none from the radius on, smooth in between.
    #[test]
    fn soft_selection_falloff() {
        let s = SoftSelection { on: true, radius: 2.0, falloff: Falloff::Smooth };
        assert_eq!(s.weight(0.0), 1.0);
        assert_eq!(s.weight(2.0), 0.0);
        assert!((s.weight(1.0) - 0.5).abs() < 1e-12);
        assert!(s.weight(0.5) > 0.75 && s.weight(1.5) < 0.25);
        let l = SoftSelection { falloff: Falloff::Linear, ..s };
        assert!((l.weight(0.5) - 0.75).abs() < 1e-12);
    }

    /// The translate handle dragged along x: the card moves along x only, the axis within the
    /// radius by its share, the one outside not at all; an animated setting gets a key.
    #[test]
    fn translate_handle_and_soft_selection() {
        let mut g = Graph::default();
        let card = g.add("Card1", NodeKind::Card(Box::default()), vec![None], [0.0, 0.0]);
        let near = g.add("Axis1", NodeKind::Axis(Box::new(AxisParams { translate: [0.0, 1.0, 0.0], ..Default::default() })), vec![None], [0.0, 0.0]);
        let far = g.add("Axis2", NodeKind::Axis(Box::new(AxisParams { translate: [0.0, 5.0, 0.0], ..Default::default() })), vec![None], [0.0, 0.0]);
        g.frame = 12;
        g.get_mut(card).unwrap().anim.entry("/kind/Card/translate/0".into()).or_default().set_key(1.0, 0.0);
        let v = View3d { target: [0.0; 3], dist: 6.0, yaw: 0.0, pitch: 0.0, ..Default::default() };
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0));
        let scr = Screen::new(v.cam(), (800, 600), rect, 1.0).unwrap();
        let r = rig(&g, &[], None, card, HandleMode::Translate, false, &scr).unwrap();
        // the x arrow's middle is under the pointer
        let press = scr.pt([r.len * 0.6, 0.0, 0.0]).unwrap();
        assert_eq!(hit(&r, HandleMode::Translate, &scr, press), Some(Part::Axis(0)));
        let soft = SoftSelection { on: true, radius: 2.0, falloff: Falloff::Linear };
        let objs = soft_objects(&g, &[], None, card, r.centre, &soft);
        assert_eq!(objs.iter().map(|o| o.node).collect::<Vec<_>>(), vec![near]);
        let mut d = HandleDrag::start(&r, HandleMode::Translate, Part::Axis(0), press, &scr, objs);
        let to = scr.pt([r.len * 0.6 + 1.0, 0.0, 0.0]).unwrap();
        let moves = d.update(&scr, to);
        apply(&mut g, &moves);
        let t = |id: usize| match &g.get(id).unwrap().kind {
            NodeKind::Card(p) | NodeKind::Axis(p) => p.translate,
            _ => unreachable!(),
        };
        assert!(close(t(card), [1.0, 0.0, 0.0], 1e-4), "{:?}", t(card));
        assert!(close(t(near), [0.5, 1.0, 0.0], 1e-4), "{:?}", t(near));
        assert!(close(t(far), [0.0, 5.0, 0.0], 1e-6));
        let c = &g.get(card).unwrap().anim["/kind/Card/translate/0"];
        assert!(c.key_at(12.0).is_some_and(|k| (c.keys[k].value - 1.0).abs() < 1e-4));
        // rotate was not changed: no curve made for it
        assert!(!g.get(card).unwrap().anim.contains_key("/kind/Card/rotate/1"));
    }

    /// The rotate handle turned a quarter turn around y on screen: the card's rotation follows,
    /// in its own rotation order, under a parent that is itself turned.
    #[test]
    fn rotate_handle() {
        let x = Xform { translate: [0.0; 3], rotate: [10.0, 0.0, 0.0], scale: Some(([1.0; 3], 1.0)), pivot: [0.0; 3], order: "ZXY".into() };
        let parent = geo3d::rot4(2, 30.0);
        let r = rotated(&x, &parent, [0.0, 1.0, 0.0], 90.0);
        let want = geo3d::mul4(&geo3d::rot4(1, 90.0), &geo3d::mul4(&parent, &geo3d::rotation(x.rotate, &x.order)));
        let got = geo3d::mul4(&parent, &geo3d::rotation(r, &x.order));
        for i in 0..3 {
            for j in 0..3 {
                assert!((want[i][j] - got[i][j]).abs() < 1e-3, "{r:?}");
            }
        }
        // dragging the y ring a quarter turn on screen, seen from above
        let mut g = Graph::default();
        let card = g.add("Card1", NodeKind::Card(Box::default()), vec![None], [0.0, 0.0]);
        let mut v = View3d::default();
        v.set_ortho(Some(Ortho::Top), &g);
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0));
        let scr = Screen::new(v.cam(), (800, 600), rect, 1.0).unwrap();
        let rg = rig(&g, &[], None, card, HandleMode::Rotate, false, &scr).unwrap();
        let c = scr.pt(rg.centre).unwrap();
        // on the y ring, down right on screen (away from the x and z rings, seen edge on)
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let press = scr.pt([rg.len * h, 0.0, rg.len * h]).unwrap();
        assert_eq!(hit(&rg, HandleMode::Rotate, &scr, press), Some(Part::Axis(1)));
        let mut d = HandleDrag::start(&rg, HandleMode::Rotate, Part::Axis(1), press, &scr, Vec::new());
        // a quarter turn to the left on screen, in two steps
        let r0 = (press - c).length();
        d.update(&scr, c + egui::vec2(r0, 0.0));
        let moves = d.update(&scr, c + egui::vec2(r0 * 0.70710677, -r0 * 0.70710677));
        assert!(close(moves[0].1.rotate, [0.0, 90.0, 0.0], 0.05), "{:?}", moves[0].1.rotate);
    }

    /// The scale handle along y doubles the y scale when dragged its own length further.
    #[test]
    fn scale_handle() {
        let mut g = Graph::default();
        let card = g.add("Card1", NodeKind::Card(Box::new(CardParams { rotate: [0.0, 0.0, 90.0], ..Default::default() })), vec![None], [0.0, 0.0]);
        let v = View3d { yaw: 0.0, pitch: 0.0, ..Default::default() };
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0));
        let scr = Screen::new(v.cam(), (800, 600), rect, 1.0).unwrap();
        let r = rig(&g, &[], None, card, HandleMode::Scale, false, &scr).unwrap();
        // turned 90° around z: its own y points along −x
        assert!((r.axes[1][0] + 1.0).abs() < 1e-9);
        let c = scr.pt(r.centre).unwrap();
        let tip = scr.pt([-r.len, 0.0, 0.0]).unwrap();
        let mut d = HandleDrag::start(&r, HandleMode::Scale, Part::Axis(1), tip, &scr, Vec::new());
        let moves = d.update(&scr, tip + (tip - c));
        let (s, u) = moves[0].1.scale.unwrap();
        assert!(close(s, [1.0, 2.0, 1.0], 1e-3) && u == 1.0, "{s:?}");
    }

    /// Locked to a camera under a parent axis: the view moved, the camera's settings put it
    /// where the view went (a file camera refuses).
    #[test]
    fn locked_camera_follows_the_view() {
        let mut g = Graph::default();
        let ax = g.add("Axis1", NodeKind::Axis(Box::new(AxisParams { translate: [1.0, 0.0, 0.0], rotate: [0.0, 20.0, 0.0], ..Default::default() })), vec![None], [0.0, 0.0]);
        let cp = CameraParams { translate: [0.0, 1.0, 6.0], rotate: [-5.0, 10.0, 3.0], ..Default::default() };
        let cam = g.add("Camera1", NodeKind::Camera(Box::new(cp)), vec![Some(ax)], [0.0, 0.0]);
        let world = geo3d::camera_of(&g, cam).unwrap().world;
        // the view built from the camera gives the camera back (roll included)
        let fv = View3d::from_world(&world, 4.0);
        let back = fv.cam_world();
        for i in 0..3 {
            for j in 0..4 {
                assert!((back[i][j] - world[i][j]).abs() < 1e-9, "{back:?} / {world:?}");
            }
        }
        // orbited 15° and rolled 5°
        let mut moved = fv;
        moved.yaw += 15.0;
        moved.roll += 5.0;
        let want = moved.cam_world();
        set_camera_world(&mut g, cam, &want).unwrap();
        let got = geo3d::camera_of(&g, cam).unwrap().world;
        for i in 0..3 {
            for j in 0..4 {
                assert!((got[i][j] - want[i][j]).abs() < 1e-3, "{got:?} / {want:?}");
            }
        }
        if let Some(NodeKind::Camera(p)) = g.get_mut(cam).map(|n| &mut n.kind) {
            p.samples.insert(1, Default::default());
            p.use_file = true;
        }
        assert!(set_camera_world(&mut g, cam, &world).is_err());
    }

    /// Angles read back from a rotation matrix give that matrix, in every order (and the
    /// nearest solution comes first).
    #[test]
    fn euler_angles() {
        for order in geo3d::ROT_ORDERS {
            for r in [[10.0f32, 20.0, 30.0], [-70.0, 45.0, 160.0], [120.0, -30.0, -95.0], [0.0, 89.0, 0.0]] {
                let m = geo3d::rotation(r, order);
                let got = euler(&m, order, r);
                let back = geo3d::rotation(got, order);
                for i in 0..3 {
                    for j in 0..3 {
                        assert!((m[i][j] - back[i][j]).abs() < 1e-4, "{order} {r:?} -> {got:?}");
                    }
                }
                assert!(close(got, r, 1e-3), "{order} {r:?} -> {got:?}");
            }
            // gimbal lock: still the same matrix
            let mut r = [30.0f32, 0.0, 40.0];
            let mid = order.chars().nth(1).map(|c| match c { 'X' => 0, 'Y' => 1, _ => 2 }).unwrap();
            r[mid] = 90.0;
            let m = geo3d::rotation(r, order);
            let back = geo3d::rotation(euler(&m, order, [0.0; 3]), order);
            for i in 0..3 {
                for j in 0..3 {
                    assert!((m[i][j] - back[i][j]).abs() < 1e-4, "gimbal {order}");
                }
            }
        }
    }

    /// Grid across each axis: 2 × (2n + 1) lines, the two through the origin tagged.
    #[test]
    fn grid_planes() {
        for normal in 0..3 {
            let l = grid_lines(0.5, 4, normal);
            assert_eq!(l.len(), 18);
            assert!(l.iter().all(|(a, b, _)| a[normal] == 0.0 && b[normal] == 0.0));
            let tagged: Vec<usize> = l.iter().filter_map(|x| x.2).collect();
            assert_eq!(tagged.len(), 2);
            assert!(!tagged.contains(&normal));
        }
    }

    /// The agents' view_3d settings: on, an orthographic view, handles, soft selection; a bad
    /// view name is refused.
    #[test]
    fn agents_view_3d() {
        let g = Graph::default();
        let (mut on, mut keep) = (None, View3d::default());
        let out = apply_json(&serde_json::json!({"on": true, "view": "left", "handles": "rotate", "soft_selection": true, "soft_radius": 3.0, "background": [0.1, 0.2, 0.3]}), &mut on, &mut keep, &g).unwrap();
        assert!(on.is_some());
        assert_eq!(out["view"], "left");
        assert_eq!(out["handles"], "rotate");
        assert_eq!(out["soft_radius"], 3.0);
        assert!(apply_json(&serde_json::json!({"view": "sideways"}), &mut on, &mut keep, &g).is_err());
        assert!(apply_json(&serde_json::json!({"lock": true}), &mut on, &mut keep, &g).is_err());
        let out = apply_json(&serde_json::json!({"on": false}), &mut on, &mut keep, &g).unwrap();
        assert_eq!(out["on"], false);
        assert_eq!(keep.ortho, Some(Ortho::Left));
    }

    /// The settings saved in the preferences read back the same; older preferences without
    /// them get the defaults.
    #[test]
    fn settings_round_trip() {
        let s = View3dSettings { grid_spacing: 0.25, background: Some([0.2, 0.3, 0.4]), soft: SoftSelection { on: true, radius: 4.0, falloff: Falloff::Linear }, ..Default::default() };
        let txt = ron::to_string(&s).unwrap();
        assert_eq!(ron::from_str::<View3dSettings>(&txt).unwrap(), s);
        assert_eq!(ron::from_str::<View3dSettings>("()").unwrap(), View3dSettings::default());
    }
}
