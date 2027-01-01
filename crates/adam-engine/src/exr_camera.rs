//! A Camera made from a render's EXR metadata. Many renders arrive as EXR sequences without their
//! 3D scene, but each frame's header carries the camera: `worldToCamera` and `worldToNDC` (the
//! standard 4 × 4 attributes), and often the focal length, film back, f-stop, focus distance and
//! clipping planes under names that vary. Read header by header (no pixel is decoded), they give
//! the Camera node one sample per frame, so cards, points, the Bokeh's lens and projections line
//! up with the render.
//!
//! Conventions. EXR matrices act on row vectors (`[x y z 1] · M`, the translation in the last
//! row), as the decal's reading of `worldToNDC` says. A sample's `world` is camera to world, row
//! major, for column vectors, the camera looking down −Z with Y up. So:
//!
//! ```text
//! camera to world (row vectors)    = worldToCamera⁻¹
//! sample.world (column vectors)    = (worldToCamera⁻¹)ᵀ
//! projection of the camera space   = worldToCamera⁻¹ · worldToNDC   (row vectors)
//! ```
//!
//! A camera space that looks down +Z (the left-handed one the EXR standard describes) is turned
//! to look down −Z (its Z negated) before that: the projection's depth term says which (a point in
//! front divides by −Z), else the sign of the matrix's determinant. NDC is read as the decal reads
//! it, −1..1 across the display window with y up; a projection whose y goes down is the standard's
//! 0..1 one with y down, and is read as such. Lengths stay in the render's scene units.

use crate::geo3d::{flat4, inv4, mul4, CamSample, CameraParams, M4};
use crate::{seq, Graph, NodeKind};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::path::Path;

/// Film back width assumed when no frame gives one (the Camera node's default), mm.
pub const ASSUMED_FILM_WIDTH: f64 = 24.576;

/// Where a value of the camera came from (the report counts the frames of each).
pub const METADATA: &str = "metadata";
pub const PROJECTION: &str = "derived from the projection";
pub const FIELD_OF_VIEW: &str = "derived from the field of view";
pub const OTHER_FRAME: &str = "from another frame";
pub const ASSUMED: &str = "assumed";
pub const SETTINGS: &str = "the Camera's setting";
pub const UNKNOWN: &str = "unknown";

/// A lens value a header may carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lens {
    /// mm.
    Focal,
    /// Film back, mm: width and height (a single number: the width).
    FilmBack,
    FilmWidth,
    FilmHeight,
    /// Horizontal field of view, degrees.
    Fov,
    /// Clipping planes, scene units.
    Near,
    Far,
    /// f-number.
    FStop,
    /// Scene units.
    Focus,
}

/// The attribute names read for each value, first found first. Compared without case and without
/// what is not a letter or a digit (`focal_length` is `focalLength`). `near`, `far`, `focus`,
/// `aperture` (an f-number), `fieldOfViewHorizontal`, `nominalFocalLength`, `pinholeFocalLength`
/// and `sensorOverallDimensions` (width and height, mm) are the EXR standard's own.
pub const ATTRIBUTES: &[(Lens, &[&str])] = &[
    (Lens::Focal, &["focalLength", "cameraFocalLength", "pinholeFocalLength", "nominalFocalLength"]),
    (Lens::FilmBack, &["cameraAperture", "cameraFilmback", "filmback", "sensorSize", "sensorOverallDimensions"]),
    (Lens::FilmWidth, &["horizontalAperture", "cameraApertureWidth", "filmbackWidth", "sensorWidth"]),
    (Lens::FilmHeight, &["verticalAperture", "cameraApertureHeight", "filmbackHeight", "sensorHeight"]),
    (Lens::Fov, &["cameraFov", "fov", "fieldOfViewHorizontal"]),
    (Lens::Near, &["cameraNearClip", "nearClip", "near"]),
    (Lens::Far, &["cameraFarClip", "farClip", "far"]),
    (Lens::FStop, &["fStop", "fNumber", "cameraFNumber", "cameraFStop", "aperture"]),
    (Lens::Focus, &["focusDistance", "cameraFocusDistance", "focus"]),
];

fn norm(name: &str) -> String {
    name.chars().filter(|c| c.is_ascii_alphanumeric()).map(|c| c.to_ascii_lowercase()).collect()
}

/// What one frame's header says of its camera.
#[derive(Clone, Debug, Default)]
pub struct HeaderCamera {
    /// As in the file, row by row (row vectors).
    pub world_to_camera: Option<[f32; 16]>,
    pub world_to_ndc: Option<[f32; 16]>,
    /// Numeric attributes by name.
    pub numbers: Vec<(String, Vec<f64>)>,
    /// Display window, pixels.
    pub size: (u32, u32),
}

impl HeaderCamera {
    /// The camera of a file's headers: the first part that has one (every part of a render
    /// carries the same), else the first part.
    pub fn of_info(info: &adam_exr::ExrInfo) -> HeaderCamera {
        let find = |p: &adam_exr::PartInfo, name: &str| p.matrices.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, m)| *m);
        let Some(part) = info.parts.iter().find(|p| find(p, "worldToCamera").is_some()).or(info.parts.first()) else {
            return HeaderCamera::default();
        };
        HeaderCamera {
            world_to_camera: find(part, "worldToCamera"),
            world_to_ndc: find(part, "worldToNDC"),
            numbers: part.numbers.clone(),
            size: (part.display_window.width() as u32, part.display_window.height() as u32),
        }
    }

    /// The headers of `path` (no pixel read).
    pub fn read(path: &Path) -> Result<HeaderCamera, String> {
        adam_exr::info(path).map(|i| HeaderCamera::of_info(&i)).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// The value of `lens`, by the first of its names the header has (finite numbers only).
    pub fn value(&self, lens: Lens) -> Option<&[f64]> {
        let names = ATTRIBUTES.iter().find(|(l, _)| *l == lens)?.1;
        names.iter().find_map(|want| {
            let want = norm(want);
            self.numbers.iter().find(|(k, v)| norm(k) == want && !v.is_empty() && v.iter().all(|x| x.is_finite())).map(|(_, v)| v.as_slice())
        })
    }

    /// The first number of `lens` when it lies in `range` (a value out of it is not one this
    /// attribute can mean: an unset 0, another unit).
    fn number(&self, lens: Lens, range: std::ops::Range<f64>) -> Option<f64> {
        self.value(lens).map(|v| v[0]).filter(|v| range.contains(v))
    }
}

/// The projection of the camera space, as the Camera node draws it (horizontal fit, no screen
/// window): a point (X, Y, Z) lands at x = sx · X / −Z − ox, y = sy · Y / −Z − oy, −1..1 across
/// the image, y up.
#[derive(Clone, Copy, Debug)]
struct Proj {
    sx: f64,
    sy: f64,
    ox: f64,
    oy: f64,
}

/// One frame's camera, before the sequence's film back is known.
#[derive(Clone, Debug)]
struct FrameCam {
    /// Camera to world, column vectors, looking down −Z.
    world: M4,
    proj: Option<Proj>,
    size: (u32, u32),
    focal: Option<f64>,
    film_w: Option<f64>,
    film_h: Option<f64>,
    fov: Option<f64>,
    near: Option<f64>,
    far: Option<f64>,
    fstop: Option<f64>,
    focus: Option<f64>,
    /// Its camera space looked down +Z.
    flipped: bool,
    /// Its NDC went 0..1 with y down.
    zero_to_one: bool,
}

fn m4_of(m: &[f32; 16]) -> M4 {
    std::array::from_fn(|r| std::array::from_fn(|c| m[r * 4 + c] as f64))
}

fn transpose(m: &M4) -> M4 {
    std::array::from_fn(|r| std::array::from_fn(|c| m[c][r]))
}

fn det3(m: &M4) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn frame_camera(h: &HeaderCamera) -> Result<FrameCam, String> {
    let w2c = h.world_to_camera.ok_or("no worldToCamera")?;
    let mut m = m4_of(&w2c);
    let to_world = inv4(&m).ok_or("worldToCamera cannot be inverted")?;
    // the camera space's projection (a render rewritten after its tiles were stitched can carry
    // worldToCamera under the NDC name: no projection then, as the caustics bake says)
    let mut p = h
        .world_to_ndc
        .filter(|n| *n != w2c)
        .map(|n| mul4(&to_world, &m4_of(&n)))
        .filter(|p| p.iter().flatten().all(|v| v.is_finite()) && p[2][3].abs() > 1e-12);
    // a point in front divides by its depth: −Z for a camera that looks down −Z (the w column's
    // Z term is −1, scaled), +Z for one that looks down +Z
    let flipped = match &p {
        Some(p) => p[2][3] > 0.0,
        None => det3(&m) < 0.0,
    };
    if flipped {
        // camera Z negated: worldToCamera · diag(1, 1, −1, 1), and the projection's Z row with it
        for row in m.iter_mut() {
            row[2] = -row[2];
        }
        if let Some(p) = p.as_mut() {
            for v in p[2].iter_mut() {
                *v = -*v;
            }
        }
    }
    let world = transpose(&inv4(&m).ok_or("worldToCamera cannot be inverted")?);
    let mut zero_to_one = false;
    let proj = p.and_then(|p| {
        let s = -p[2][3];
        let (mut sx, mut sy, mut ox, mut oy) = (p[0][0] / s, p[1][1] / s, p[2][0] / s, p[2][1] / s);
        // y going down: the standard's NDC, 0..1 from the top left corner; to −1..1 with y up
        if sy < 0.0 {
            zero_to_one = true;
            (sx, ox) = (2.0 * sx, 2.0 * ox + 1.0);
            (sy, oy) = (-2.0 * sy, -(2.0 * oy + 1.0));
        }
        (sx > 0.0 && sy > 0.0 && [sx, sy, ox, oy].iter().all(|v| v.is_finite())).then_some(Proj { sx, sy, ox, oy })
    });
    let (film_w, film_h) = match h.value(Lens::FilmBack) {
        Some(v) => (Some(v[0]), v.get(1).copied()),
        None => (h.number(Lens::FilmWidth, 0.0..f64::MAX), h.number(Lens::FilmHeight, 0.0..f64::MAX)),
    };
    let positive = |v: Option<f64>| v.filter(|x| *x > 0.0 && *x < 1e6);
    Ok(FrameCam {
        world,
        proj,
        size: h.size,
        focal: h.number(Lens::Focal, 0.0..1e6).filter(|f| *f > 0.0),
        film_w: positive(film_w),
        film_h: positive(film_h),
        fov: h.number(Lens::Fov, 0.0..180.0).filter(|f| *f > 0.0),
        near: h.number(Lens::Near, 0.0..f64::MAX),
        far: h.number(Lens::Far, 0.0..f64::MAX).filter(|f| *f > 0.0),
        fstop: h.number(Lens::FStop, 0.0..1000.0).filter(|f| *f > 0.0),
        focus: h.number(Lens::Focus, 0.0..f64::MAX).filter(|f| *f > 0.0),
        flipped,
        zero_to_one: zero_to_one && proj.is_some(),
    })
}

/// A frame's own film back width and where it comes from: its metadata, or its focal length and
/// projection together (a film back in other units, or for another fit, disagrees with the
/// projection by more than 1 %: the projection's is taken, the image must line up).
fn own_film(c: &FrameCam) -> Option<(f64, &'static str)> {
    match (c.film_w, c.focal, c.proj) {
        (Some(w), Some(f), Some(p)) => {
            let d = 2.0 * f / p.sx;
            Some(if (d / w - 1.0).abs() > 0.01 { (d, PROJECTION) } else { (w, METADATA) })
        }
        (Some(w), _, _) => Some((w, METADATA)),
        (None, Some(f), Some(p)) => Some((2.0 * f / p.sx, PROJECTION)),
        _ => None,
    }
}

/// What the sequence gave, and where each value came from.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct ExrCameraReport {
    /// The EXR path read (resolved).
    pub pattern: String,
    /// Frames with a camera (samples made), and the first and last sample's frame.
    pub frames: usize,
    pub first: i32,
    pub last: i32,
    /// File frames whose header has no camera, and those whose header did not read.
    pub skipped: Vec<i32>,
    pub unreadable: Vec<i32>,
    /// Source → frames, for each value.
    pub focal: BTreeMap<&'static str, usize>,
    pub film_back: BTreeMap<&'static str, usize>,
    pub fstop: BTreeMap<&'static str, usize>,
    pub focus_distance: BTreeMap<&'static str, usize>,
    pub clipping: BTreeMap<&'static str, usize>,
    /// The first sample's film back, mm.
    pub film_width: f64,
    pub film_height: f64,
    /// Frames whose camera space looked down +Z, whose NDC went 0..1 with y down, whose
    /// projection's pixels are not square (the Camera fits the width: the height is off).
    pub flipped: usize,
    pub zero_to_one: usize,
    pub non_square: usize,
}

fn sources(m: &BTreeMap<&'static str, usize>) -> String {
    m.iter().map(|(k, n)| if m.len() == 1 { k.to_string() } else { format!("{k} ({n})") }).collect::<Vec<_>>().join(", ")
}

impl ExrCameraReport {
    /// The focal length's sources: "metadata", or "metadata (1), derived from the projection (2)".
    pub fn focal_sources(&self) -> String {
        sources(&self.focal)
    }

    /// One line for a person.
    pub fn summary(&self) -> String {
        let mut s = format!("{} frames with a camera ({} to {})", self.frames, self.first, self.last);
        if !self.skipped.is_empty() {
            s += &format!(", {} without one skipped", self.skipped.len());
        }
        if !self.unreadable.is_empty() {
            s += &format!(", {} unreadable", self.unreadable.len());
        }
        s += &format!(
            "; focal length: {}; film back {:.3} x {:.3} mm: {}; f-stop: {}; focus distance: {}",
            sources(&self.focal),
            self.film_width,
            self.film_height,
            sources(&self.film_back),
            sources(&self.fstop),
            sources(&self.focus_distance)
        );
        if self.flipped > 0 {
            s += "; camera space looking down +Z, turned to look down -Z";
        }
        if self.zero_to_one > 0 {
            s += "; NDC from 0 to 1 with y down";
        }
        if self.non_square > 0 {
            s += "; the projection's pixels are not square: the Camera fits the width";
        }
        s
    }
}

/// A sequence's camera: one sample per frame with a camera (by timeline frame), and the report.
#[derive(Clone, Debug)]
pub struct ExrCamera {
    pub samples: BTreeMap<i32, CamSample>,
    pub report: ExrCameraReport,
}

/// The camera of a sequence's headers (file frame, its header or why it did not read). Samples
/// are keyed by timeline frame: file frame + `frame_offset`. What no header gives (clipping) comes
/// from `base`, the Camera's settings; an unknown f-stop or focus distance is 0.
pub fn camera_from_headers(frames: &[(i32, Result<HeaderCamera, String>)], frame_offset: i32, base: &CameraParams) -> Result<ExrCamera, String> {
    let mut report = ExrCameraReport::default();
    let mut cams = Vec::new();
    let mut why = None;
    for (f, h) in frames {
        match h.as_ref().map(frame_camera) {
            Ok(Ok(c)) => cams.push((*f, c)),
            Ok(Err(e)) => {
                report.skipped.push(*f);
                why.get_or_insert(e);
            }
            Err(e) => {
                report.unreadable.push(*f);
                why.get_or_insert(e.clone());
            }
        }
    }
    if cams.is_empty() {
        return Err(format!("no camera in the EXR metadata of its {} frame(s) ({})", frames.len(), why.unwrap_or_default()));
    }
    // the film back of the frames that give none: the first one a frame gives (a render keeps one)
    let seq_film = cams.iter().find_map(|(_, c)| own_film(c).map(|(w, src)| (w, if src == METADATA { c.film_h } else { None })));
    let mut samples = BTreeMap::new();
    let bump = |m: &mut BTreeMap<&'static str, usize>, k: &'static str| *m.entry(k).or_default() += 1;
    for (f, c) in &cams {
        let (w, film_src, own_h) = match (own_film(c), seq_film) {
            (Some((w, src)), _) => (w, src, if src == METADATA { c.film_h } else { None }),
            (None, Some((w, h))) => (w, OTHER_FRAME, h),
            (None, None) => (ASSUMED_FILM_WIDTH, ASSUMED, None),
        };
        let (focal, focal_src) = match (c.focal, c.proj, c.fov) {
            (Some(f), _, _) => (f, METADATA),
            (None, Some(p), _) => (p.sx * w / 2.0, PROJECTION),
            (None, None, Some(fov)) => (w / 2.0 / (fov.to_radians() / 2.0).tan(), FIELD_OF_VIEW),
            _ => (base.focal as f64, SETTINGS),
        };
        // image height over width: the film height the horizontal fit spans
        let aspect =
            if c.size.0 > 0 && c.size.1 > 0 { c.size.1 as f64 / c.size.0 as f64 } else { base.vaperture as f64 / base.haperture.max(0.01) as f64 };
        let film_h = own_h.unwrap_or(w * aspect);
        // the Camera's offsets (mm): x shifts by 2 · hoffset / width, y by 2 · voffset / (width · aspect)
        let (hoffset, voffset) = c.proj.map(|p| (p.ox * w / 2.0, p.oy * w * aspect / 2.0)).unwrap_or((0.0, 0.0));
        if c.proj.is_some_and(|p| (p.sy * aspect / p.sx - 1.0).abs() > 1e-3) {
            report.non_square += 1;
        }
        report.flipped += c.flipped as usize;
        report.zero_to_one += c.zero_to_one as usize;
        bump(&mut report.focal, focal_src);
        bump(&mut report.film_back, film_src);
        bump(&mut report.fstop, if c.fstop.is_some() { METADATA } else { UNKNOWN });
        bump(&mut report.focus_distance, if c.focus.is_some() { METADATA } else { UNKNOWN });
        bump(&mut report.clipping, if c.near.is_some() || c.far.is_some() { METADATA } else { SETTINGS });
        let s = CamSample {
            world: flat4(&c.world),
            focal,
            haperture: w,
            vaperture: film_h,
            hoffset,
            voffset,
            near: c.near.unwrap_or(base.near as f64),
            far: c.far.unwrap_or(base.far as f64),
            fstop: c.fstop.unwrap_or(0.0),
            focus_distance: c.focus.unwrap_or(0.0),
        };
        if samples.is_empty() {
            (report.film_width, report.film_height) = (w, film_h);
        }
        samples.insert(f.saturating_add(frame_offset), s);
    }
    report.frames = samples.len();
    report.first = samples.keys().next().copied().unwrap_or(0);
    report.last = samples.keys().next_back().copied().unwrap_or(0);
    Ok(ExrCamera { samples, report })
}

/// Is `path` an EXR (a frame or a sequence pattern)?
pub fn is_exr(path: &str) -> bool {
    Path::new(path).extension().is_some_and(|e| e.eq_ignore_ascii_case("exr"))
}

/// Does the EXR at `path` carry a camera (its headers only)?
pub fn has_camera(path: &Path) -> bool {
    HeaderCamera::read(path).is_ok_and(|h| h.world_to_camera.is_some())
}

/// The headers of the frames of `pattern` (resolved; a frame token, or one file) within `range`,
/// read in parallel: (file frame, header). One file is frame 1.
pub fn read_headers(pattern: &str, range: Option<(i32, i32)>) -> Result<Vec<(i32, Result<HeaderCamera, String>)>, String> {
    if !seq::is_pattern(pattern) {
        if !Path::new(pattern).is_file() {
            return Err(format!("{pattern}: file not found"));
        }
        return Ok(vec![(1, HeaderCamera::read(Path::new(pattern)))]);
    }
    let frames: Vec<i32> = seq::scan_frames(pattern).into_iter().filter(|f| range.is_none_or(|(a, b)| (a..=b).contains(f))).collect();
    if frames.is_empty() {
        return Err(format!("{pattern}: no frame found"));
    }
    Ok(frames.par_iter().map(|&f| (f, HeaderCamera::read(Path::new(&seq::frame_path(pattern, f))))).collect())
}

/// The camera of the EXR `pattern` (resolved) within `range` (file frames), keyed by file frame
/// + `frame_offset`; `base`: the Camera's settings (see `camera_from_headers`).
pub fn camera_from_exr(pattern: &str, range: Option<(i32, i32)>, frame_offset: i32, base: &CameraParams) -> Result<ExrCamera, String> {
    let headers = read_headers(pattern, range)?;
    let mut cam = camera_from_headers(&headers, frame_offset, base).map_err(|e| format!("{pattern}: {e}"))?;
    cam.report.pattern = pattern.to_string();
    Ok(cam)
}

/// The EXR files a Read shows: its path as written (the Camera keeps it: the scene moves with its
/// renders), resolved, the file frames it is limited to and its frame offset.
#[derive(Clone, Debug)]
pub struct ReadExr {
    pub written: String,
    pub resolved: String,
    pub range: Option<(i32, i32)>,
    pub frame_offset: i32,
}

/// The EXR files of Read `read` (a path relative to the scene resolved from `scene_dir`).
pub fn read_exr(g: &Graph, read: usize, scene_dir: Option<&Path>) -> Result<ReadExr, String> {
    let n = g.get(read).ok_or_else(|| format!("no node with id {read}"))?;
    let NodeKind::Read { path, first, last, frame_offset, .. } = &n.kind else { return Err(format!("{} is not a Read", n.name)) };
    if path.trim().is_empty() {
        return Err(format!("{} has no file", n.name));
    }
    let resolved = crate::paths::resolve(&crate::views::substitute(path, g.current_view()), scene_dir);
    if !is_exr(&resolved) {
        return Err(format!("{}: not an EXR (the camera is read from EXR metadata)", n.name));
    }
    let pattern = seq::is_pattern(path);
    let range = (pattern && (first.is_some() || last.is_some())).then(|| {
        let (a, b) = (first.unwrap_or(i32::MIN), last.unwrap_or(i32::MAX));
        (a.min(b), a.max(b))
    });
    Ok(ReadExr { written: path.clone(), resolved, range, frame_offset: if pattern { *frame_offset } else { 0 } })
}

/// Does Read `read` show an EXR whose first frame carries a camera? (One folder listing for a
/// sequence and one header: for a button, asked once per path.)
pub fn read_has_camera(g: &Graph, read: usize, scene_dir: Option<&Path>) -> bool {
    let Ok(src) = read_exr(g, read, scene_dir) else { return false };
    let file = if seq::is_pattern(&src.resolved) {
        match seq::scan_frames(&src.resolved).into_iter().find(|f| src.range.is_none_or(|(a, b)| (a..=b).contains(f))) {
            Some(f) => seq::frame_path(&src.resolved, f),
            None => return false,
        }
    } else {
        src.resolved
    };
    has_camera(Path::new(&file))
}

/// The camera of Read `read`'s EXR files, by timeline frame.
pub fn camera_of_read(g: &Graph, read: usize, scene_dir: Option<&Path>, base: &CameraParams) -> Result<(ReadExr, ExrCamera), String> {
    let src = read_exr(g, read, scene_dir)?;
    let cam = camera_from_exr(&src.resolved, src.range, src.frame_offset, base)?;
    Ok((src, cam))
}

/// Gives Camera `cp` the render's camera: its samples, used, and `file` (the EXR path as written)
/// as its file. The fit and the screen window go back to the plain ones the samples were made for
/// (horizontal, no offset, no scale): another would move the image off the render.
pub fn apply(cp: &mut CameraParams, cam: &ExrCamera, file: &str) {
    cp.samples = cam.samples.clone();
    cp.use_file = true;
    cp.file = file.to_string();
    cp.prim.clear();
    cp.fit = "horizontal".into();
    cp.win_translate = [0.0; 2];
    cp.win_scale = [1.0; 2];
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::geo3d::{trs, unflat4};

    /// A known camera: world matrix (column vectors), focal length, film width (mm), film offsets.
    struct Known {
        world: M4,
        focal: f64,
        film: f64,
        hoffset: f64,
        voffset: f64,
    }

    const W: u32 = 1920;
    const H: u32 = 1080;

    impl Known {
        fn at(t: [f32; 3], r: [f32; 3]) -> Known {
            Known { world: trs(t, r, [1.0; 3], 1.0, "ZXY", [0.0; 3]), focal: 35.0, film: 36.0, hoffset: 0.0, voffset: 0.0 }
        }

        /// worldToCamera and worldToNDC as a render writes them (row vectors, −1..1 y up, the
        /// convention the decal reads), f32 row by row.
        fn matrices(&self) -> ([f32; 16], [f32; 16]) {
            let w2c = inv4(&self.world).unwrap();
            let aspect = H as f64 / W as f64;
            let sx = 2.0 * self.focal / self.film;
            let sy = sx / aspect;
            let (ox, oy) = (2.0 * self.hoffset / self.film, 2.0 * self.voffset / (self.film * aspect));
            // camera space → clip, column vectors: x = sx X + ox Z, y = sy Y + oy Z, w = −Z
            let (n, f) = (0.1, 1000.0);
            let clip: M4 = [[sx, 0.0, ox, 0.0], [0.0, sy, oy, 0.0], [0.0, 0.0, -(f + n) / (f - n), -2.0 * f * n / (f - n)], [0.0, 0.0, -1.0, 0.0]];
            let row = |m: &M4| -> [f32; 16] { std::array::from_fn(|k| transpose(m)[k / 4][k % 4] as f32) };
            (row(&w2c), row(&mul4(&clip, &w2c)))
        }
    }

    fn write_frame(path: &Path, cam: Option<&Known>, numbers: &[(&str, f32)]) {
        use exr::meta::attribute::{AttributeValue, Text};
        use exr::prelude::*;
        let mut attrs = LayerAttributes::default();
        if let Some(c) = cam {
            let (w2c, ndc) = c.matrices();
            attrs.world_to_camera = Some(w2c);
            attrs.world_to_normalized_device = Some(ndc);
        }
        for (k, v) in numbers {
            attrs.other.insert(Text::new_or_panic(*k), AttributeValue::F32(*v));
        }
        // a small image of the render's shape (16:9, as 1920 x 1080): only its aspect counts
        let ch = SpecificChannels::rgba(|_: Vec2<usize>| (0.5f32, 0.5f32, 0.5f32, 1.0f32));
        Image::from_layer(Layer::new((16, 9), attrs, Encoding::FAST_LOSSLESS, ch)).write().to_file(path).unwrap();
    }

    pub(crate) fn temp_dir(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("adam_exr_camera_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn known_sequence() -> Vec<Known> {
        vec![
            Known::at([1.5, 2.0, 10.0], [-10.0, 25.0, 3.0]),
            Known::at([1.0, 2.2, 9.0], [-12.0, 30.0, 2.0]),
            Known::at([0.5, 2.4, 8.0], [-14.0, 35.0, 1.0]),
            Known::at([0.0, 2.6, 7.0], [-16.0, 40.0, 0.0]),
        ]
    }

    /// Writes frames 1-5: 1-3 with the camera's matrices only, 4 with focalLength and fStop too,
    /// 5 without a camera.
    pub(crate) fn write_sequence(dir: &Path) -> String {
        let cams = known_sequence();
        for (k, c) in cams.iter().enumerate() {
            let extra: &[(&str, f32)] = if k == 3 { &[("focalLength", 35.0), ("fStop", 2.8)] } else { &[] };
            write_frame(&dir.join(format!("beauty.{:04}.exr", k + 1)), Some(c), extra);
        }
        write_frame(&dir.join("beauty.0005.exr"), None, &[]);
        dir.join("beauty.####.exr").to_string_lossy().replace('\\', "/")
    }

    fn max_diff(a: &[f64; 16], b: &[f64; 16]) -> f64 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
    }

    /// The camera of a synthetic sequence is the known camera on each frame: world matrix within
    /// 1e-4, focal within 0.01 mm (the film back of the one frame that writes its focal length
    /// serves the frames that write none), the f-stop as written; the frame without a camera is
    /// skipped and counted.
    #[test]
    fn sequence_gives_the_known_camera() {
        let dir = temp_dir("seq");
        let pattern = write_sequence(&dir);
        let cam = camera_from_exr(&pattern, None, 0, &CameraParams::default()).unwrap();
        let known = known_sequence();
        assert_eq!(cam.samples.len(), 4);
        assert_eq!(cam.report.skipped, vec![5]);
        for (k, c) in known.iter().enumerate() {
            let s = &cam.samples[&(k as i32 + 1)];
            assert!(max_diff(&s.world, &flat4(&c.world)) < 1e-4, "frame {}: {:?}", k + 1, s.world);
            assert!((s.focal - 35.0).abs() < 0.01, "frame {}: focal {}", k + 1, s.focal);
            assert!((s.haperture - 36.0).abs() < 0.01, "frame {}: film {}", k + 1, s.haperture);
            assert!(s.hoffset.abs() < 1e-4 && s.voffset.abs() < 1e-4);
        }
        assert!((cam.samples[&4].fstop - 2.8).abs() < 1e-6);
        assert_eq!(cam.samples[&1].fstop, 0.0, "unknown where not written");
        assert_eq!(cam.report.focal.get(METADATA), Some(&1));
        assert_eq!(cam.report.focal.get(PROJECTION), Some(&3));
        assert_eq!(cam.report.film_back.get(OTHER_FRAME), Some(&3));
        assert_eq!((cam.report.flipped, cam.report.zero_to_one, cam.report.non_square), (0, 0, 0));
        let summary = cam.report.summary();
        assert!(summary.contains("4 frames") && summary.contains("1 without one skipped"), "{summary}");
        // a frame offset moves the samples on the timeline; a range keeps its frames
        let cam = camera_from_exr(&pattern, Some((2, 3)), 100, &CameraParams::default()).unwrap();
        assert_eq!(cam.samples.keys().copied().collect::<Vec<_>>(), vec![102, 103]);
        // no frame of those has a focal length: the film back is assumed, the projection still
        // gives the field of view
        assert_eq!(cam.report.film_back.get(ASSUMED), Some(&2));
        let s = &cam.samples[&102];
        assert!((s.focal / s.haperture - 35.0 / 36.0).abs() < 1e-5 && (s.haperture - ASSUMED_FILM_WIDTH).abs() < 1e-9);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A sequence where no header has a camera: a clear error.
    #[test]
    fn no_camera_is_an_error() {
        let dir = temp_dir("none");
        for f in 1..=2 {
            write_frame(&dir.join(format!("plate.{f:04}.exr")), None, &[]);
        }
        let pattern = dir.join("plate.####.exr").to_string_lossy().replace('\\', "/");
        let e = camera_from_exr(&pattern, None, 0, &CameraParams::default()).unwrap_err();
        assert!(e.contains("no camera") && e.contains("2 frame") && e.contains("worldToCamera"), "{e}");
        assert!(camera_from_exr(&dir.join("nothing.####.exr").to_string_lossy(), None, 0, &CameraParams::default())
            .unwrap_err()
            .contains("no frame"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A point projected by the new Camera lands where worldToNDC puts it, as the decal reads it
    /// (row vectors, −1..1, y up): within 0.01 px on a 1920 × 1080 frame. The decal's ray through
    /// that pixel passes through the point.
    #[test]
    fn projection_matches_world_to_ndc() {
        let dir = temp_dir("proj");
        let mut c = Known::at([2.0, 1.0, 12.0], [-8.0, 20.0, 5.0]);
        (c.hoffset, c.voffset) = (1.2, -0.7);
        write_frame(&dir.join("r.exr"), Some(&c), &[("cameraFocalLength", 35.0), ("cameraAperture", 36.0)]);
        let (_, ndc) = c.matrices();
        let mut cp = CameraParams::default();
        let made = camera_from_exr(&dir.join("r.exr").to_string_lossy(), None, 0, &cp).unwrap();
        apply(&mut cp, &made, "r.exr");
        let s = &cp.samples[&1];
        assert!((s.hoffset - 1.2).abs() < 1e-3 && (s.voffset + 0.7).abs() < 1e-3, "{} {}", s.hoffset, s.voffset);
        let cam = cp.at(1);
        let rc = crate::decal::RenderCamera::from_matrix(&ndc, W, H).unwrap();
        for p in [[0.0, 0.0, 0.0], [1.0, 0.5, -2.0], [-3.0, 2.0, 1.0], [4.0, -1.0, -6.0]] {
            let (q, _) = cam.project(p, W, H).unwrap();
            let (x, y) = (q[0], H as f64 - q[1]);
            let v = [p[0], p[1], p[2], 1.0];
            let r: [f64; 4] = std::array::from_fn(|k| (0..4).map(|i| v[i] * ndc[i * 4 + k] as f64).sum());
            let (ex, ey) = ((r[0] / r[3] + 1.0) / 2.0 * W as f64, (1.0 - r[1] / r[3]) / 2.0 * H as f64);
            assert!((x - ex).abs() < 0.01 && (y - ey).abs() < 0.01, "{p:?}: ({x}, {y}) against ({ex}, {ey})");
            let (o, d) = rc.ray(x, y);
            let to = [p[0] - o[0], p[1] - o[1], p[2] - o[2]];
            let along: f64 = (0..3).map(|k| to[k] * d[k]).sum();
            let off = (0..3).map(|k| (to[k] - along * d[k]).powi(2)).sum::<f64>().sqrt();
            assert!(off < 1e-3 * along.abs().max(1.0), "{p:?}: {off} off the decal's ray");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The EXR standard's conventions: a camera space looking down +Z (left-handed) and NDC 0..1
    /// with y down. Turned and read as such, the camera is the same; the attributes are matched
    /// without case or separators.
    #[test]
    fn standard_conventions() {
        let c = Known::at([1.0, -2.0, 6.0], [15.0, -30.0, 10.0]);
        let (w2c, ndc) = c.matrices();
        let (w2c, ndc) = (m4_of(&w2c), m4_of(&ndc));
        // +Z forward: worldToCamera · diag(1, 1, −1, 1); NDC 0..1 y down: x' = (x + 1) / 2,
        // y' = (1 − y) / 2 (row vectors: · S on the right)
        let mut flip = crate::geo3d::IDENT4;
        flip[2][2] = -1.0;
        let s: M4 = [[0.5, 0.0, 0.0, 0.0], [0.0, -0.5, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.5, 0.5, 0.0, 1.0]];
        let f32s = |m: &M4| -> [f32; 16] { std::array::from_fn(|k| m[k / 4][k % 4] as f32) };
        let h = HeaderCamera {
            world_to_camera: Some(f32s(&mul4(&w2c, &flip))),
            world_to_ndc: Some(f32s(&mul4(&ndc, &s))),
            numbers: vec![("camera_focal_length".into(), vec![35.0]), ("FSTOP".into(), vec![4.0]), ("near".into(), vec![0.5])],
            size: (W, H),
        };
        let cam = camera_from_headers(&[(7, Ok(h))], 0, &CameraParams::default()).unwrap();
        let s7 = &cam.samples[&7];
        assert!(max_diff(&s7.world, &flat4(&c.world)) < 1e-4, "{:?}", unflat4(&s7.world));
        assert!((s7.focal - 35.0).abs() < 0.01 && (s7.haperture - 36.0).abs() < 0.01, "{} {}", s7.focal, s7.haperture);
        assert_eq!((s7.fstop, s7.near), (4.0, 0.5));
        assert_eq!((cam.report.flipped, cam.report.zero_to_one), (1, 1));
        // no projection: the determinant tells the way the camera looks, the focal length comes
        // from the field of view
        let h = HeaderCamera {
            world_to_camera: Some(f32s(&mul4(&w2c, &flip))),
            numbers: vec![("fov".into(), vec![54.0])],
            size: (W, H),
            ..Default::default()
        };
        let cam = camera_from_headers(&[(1, Ok(h))], 0, &CameraParams::default()).unwrap();
        let s1 = &cam.samples[&1];
        assert!(max_diff(&s1.world, &flat4(&c.world)) < 1e-4);
        let want = ASSUMED_FILM_WIDTH / 2.0 / 27f64.to_radians().tan();
        assert!((s1.focal - want).abs() < 1e-6 && cam.report.focal.get(FIELD_OF_VIEW) == Some(&1));
    }

    /// A film back the projection disagrees with (inches written as millimetres): the projection's
    /// is taken, the image lines up.
    #[test]
    fn film_back_the_projection_disagrees_with() {
        let c = Known::at([0.0, 1.0, 5.0], [0.0, 10.0, 0.0]);
        let (w2c, ndc) = c.matrices();
        let h = HeaderCamera {
            world_to_camera: Some(w2c),
            world_to_ndc: Some(ndc),
            numbers: vec![("focalLength".into(), vec![35.0]), ("cameraAperture".into(), vec![1.417, 0.945])],
            size: (W, H),
        };
        let cam = camera_from_headers(&[(1, Ok(h))], 0, &CameraParams::default()).unwrap();
        assert!((cam.samples[&1].haperture - 36.0).abs() < 0.01);
        assert_eq!(cam.report.film_back.get(PROJECTION), Some(&1));
    }

    /// The EXR standard's photographic attributes, as a renderer that follows it writes them:
    /// camera space looking down +Z, NDC 0..1 with y down, `pinholeFocalLength` and
    /// `nominalFocalLength` in mm, `sensorOverallDimensions` (width, width / image aspect),
    /// `aperture` as an f-number, and no `focus` when the render has no depth of field: the focus
    /// distance stays unknown (0) and a Bokeh linked to this Camera keeps its own.
    #[test]
    fn standard_photographic_attributes() {
        let c = Known::at([1.0, 1.5, 8.0], [-5.0, 15.0, 0.0]);
        let (w2c, ndc) = c.matrices();
        let (w2c, ndc) = (m4_of(&w2c), m4_of(&ndc));
        let mut flip = crate::geo3d::IDENT4;
        flip[2][2] = -1.0;
        let s: M4 = [[0.5, 0.0, 0.0, 0.0], [0.0, -0.5, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.5, 0.5, 0.0, 1.0]];
        let f32s = |m: &M4| -> [f32; 16] { std::array::from_fn(|k| m[k / 4][k % 4] as f32) };
        let numbers = |focus: bool| {
            let mut n: Vec<(String, Vec<f64>)> = vec![
                ("nominalFocalLength".into(), vec![35.0]),
                ("pinholeFocalLength".into(), vec![35.0]),
                ("sensorOverallDimensions".into(), vec![36.0, 20.25]),
                ("aperture".into(), vec![2.8]),
            ];
            if focus {
                n.push(("focus".into(), vec![4.5]));
            }
            n
        };
        let header = |focus: bool| HeaderCamera {
            world_to_camera: Some(f32s(&mul4(&w2c, &flip))),
            world_to_ndc: Some(f32s(&mul4(&ndc, &s))),
            numbers: numbers(focus),
            size: (W, H),
        };
        let cam = camera_from_headers(&[(1, Ok(header(false))), (2, Ok(header(true)))], 0, &CameraParams::default()).unwrap();
        for f in [1, 2] {
            let s = &cam.samples[&f];
            assert!(max_diff(&s.world, &flat4(&c.world)) < 1e-4, "frame {f}");
            assert!((s.focal - 35.0).abs() < 0.01 && (s.haperture - 36.0).abs() < 0.01, "frame {f}: {} {}", s.focal, s.haperture);
            assert!((s.fstop - 2.8).abs() < 1e-6, "frame {f}: {}", s.fstop);
        }
        assert_eq!(cam.samples[&1].focus_distance, 0.0, "no focus written: unknown");
        assert!((cam.samples[&2].focus_distance - 4.5).abs() < 1e-6);
        assert_eq!(cam.report.focal.get(METADATA), Some(&2));
    }

    /// A scene saved before: its Camera (a .chan file's samples) opens and saves as it was.
    #[test]
    fn an_old_scene_loads_unchanged() {
        let mut g = Graph::default();
        let mut cp = CameraParams { use_file: true, file: "X:/shot/cam.chan".into(), focal: 40.0, ..Default::default() };
        cp.samples.insert(1, CamSample { focal: 40.0, ..Default::default() });
        g.add("Camera1", NodeKind::Camera(Box::new(cp.clone())), vec![None], [0.0, 0.0]);
        let text = g.to_ron_string();
        let back = Graph::from_ron_str(&text).unwrap();
        let id = back.ids().next().unwrap();
        assert!(matches!(&back.get(id).unwrap().kind, NodeKind::Camera(c) if **c == cp));
        assert_eq!(back.to_ron_string(), text);
    }
}
