//! A shot is one uninterrupted array of RGB + camera-Z plates.
use anyhow::{bail, ensure, Context, Result};
use glam::{Vec2, Vec3, Vec4};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Plate {
    file: PathBuf,
    eye: [f32; 3],
    aim: [f32; 3],
    up: [f32; 3],
    focal_px: f32,
    /// Number of the output patch for this plate. Default: the number at the end of the file
    /// name (`lit.0102.exr` gives 102), else the plate's index in `frames`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    frame: Option<u32>,
}
impl Plate {
    fn number(&self, index: usize) -> u32 {
        self.frame.or_else(|| trailing_number(&self.file)).unwrap_or(index as u32)
    }
}
/// The digits ending a file name before its extension (`lit.0102.exr` gives 102).
fn trailing_number(file: &Path) -> Option<u32> {
    let stem = file.file_stem()?.to_str()?;
    let digits = stem.len() - stem.trim_end_matches(|c: char| c.is_ascii_digit()).len();
    stem[stem.len() - digits..].parse().ok()
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    min: [f32; 3],
    max: [f32; 3],
    feather: f32,
    /// Largest difference between a tap's depth and the expected depth, as a fraction of the
    /// expected depth (0.02: 2 %), so near and far parts of a surface are judged alike.
    tolerance: f32,
    #[serde(default)]
    drift: [f32; 3],
    radius: usize,
    strength: f32,
    rgb_part: usize,
    depth_part: usize,
    depth_channel: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Job {
    output: PathBuf,
    frames: Vec<Plate>,
    settings: Settings,
    #[serde(default)]
    select: Option<Vec<usize>>,
}
struct Camera {
    eye: Vec3,
    axis: Vec3,
    right: Vec3,
    up: Vec3,
    focal: f32,
    center: Vec2,
}
impl Camera {
    fn new(p: &Plate, w: usize, h: usize) -> Result<Self> {
        let eye = Vec3::from(p.eye);
        let axis = (Vec3::from(p.aim) - eye).try_normalize().context("invalid camera direction")?;
        let right = axis.cross(p.up.into()).try_normalize().context("degenerate camera up")?;
        ensure!(p.focal_px.is_finite() && p.focal_px > 0. && eye.is_finite(), "invalid focal length or eye");
        Ok(Self { eye, axis, right, up: right.cross(axis), focal: p.focal_px, center: Vec2::new(w as f32 - 1., h as f32 - 1.) * 0.5 })
    }
    fn hit(&self, p: Vec2, z: f32) -> Vec3 {
        let d = (p - self.center) / self.focal;
        self.eye + z * (self.axis + self.right * d.x - self.up * d.y)
    }
    fn screen(&self, p: Vec3) -> Option<(Vec2, f32)> {
        let d = p - self.eye;
        let z = d.dot(self.axis);
        if z <= 0. || !z.is_finite() {
            return None;
        }
        let uv = self.center + Vec2::new(d.dot(self.right), -d.dot(self.up)) * (self.focal / z);
        Some((uv, z))
    }
}
struct Frame {
    cam: Camera,
    w: usize,
    h: usize,
    pixels: Vec<Vec4>, // straight RGB, then camera-space Z
    mask: Vec<f32>,
}
impl Settings {
    fn validate(&self) -> Result<()> {
        ensure!(self.radius <= 8 && (0.0..=1.).contains(&self.strength), "expected radius 0..8 and strength 0..1");
        ensure!(
            self.feather >= 0. && self.tolerance > 0. && self.tolerance < 1. && self.feather.is_finite(),
            "invalid feather, or depth tolerance outside 0..1 (a fraction of the depth)"
        );
        for i in 0..3 {
            ensure!(
                self.min[i].is_finite() && self.max[i].is_finite() && self.min[i] < self.max[i] && self.drift[i].is_finite(),
                "invalid world box or drift"
            );
        }
        Ok(())
    }
    fn mask(&self, p: Vec3) -> f32 {
        let d = (p - Vec3::from(self.min)).min(Vec3::from(self.max) - p).min_element();
        if d < 0. || !p.is_finite() {
            return 0.;
        }
        if self.feather == 0. {
            return 1.;
        }
        let t = (d / self.feather).min(1.);
        t * t * (3. - 2. * t)
    }
}
impl Frame {
    fn load(dir: &Path, plate: &Plate, s: &Settings) -> Result<Self> {
        let path = dir.join(&plate.file);
        let info = adam_exr::info(&path)?;
        for part in [s.rgb_part, s.depth_part] {
            let aspect = info.parts.get(part).with_context(|| format!("no part {part}"))?.pixel_aspect;
            square_pixels(aspect, part)?;
        }
        // one read when colour and depth share a part
        let planes = if s.rgb_part == s.depth_part {
            adam_exr::read_part_channels(&path, s.rgb_part, &["R", "G", "B", &s.depth_channel])?.0
        } else {
            let mut rgb = adam_exr::read_part_channels(&path, s.rgb_part, &["R", "G", "B"])?.0;
            rgb.extend(adam_exr::read_part_channels(&path, s.depth_part, &[&s.depth_channel])?.0);
            rgb
        };
        let z = &planes[3];
        let (w, h) = (z.width(), z.height());
        ensure!(
            w > 0 && h > 0 && z.window.x0 == 0 && z.window.y0 == 0 && planes.iter().all(|p| p.window == z.window),
            "expected matching zero-origin windows"
        );
        let cam = Camera::new(plate, w, h)?;
        Ok(Self::from_planes(cam, w, h, [&planes[0].data, &planes[1].data, &planes[2].data, &z.data], s))
    }
    /// The plate's pixels and box matte. A pixel whose colour or depth is not a finite number
    /// (renders often have a few, in the sky or at edges) is no sample: matte 0, so it is
    /// neither resolved nor used by the other frames.
    fn from_planes(cam: Camera, w: usize, h: usize, [r, g, b, z]: [&[f32]; 4], s: &Settings) -> Self {
        let mut pixels = Vec::with_capacity(w * h);
        let mut mask = Vec::with_capacity(w * h);
        for i in 0..w * h {
            let c = Vec4::new(r[i], g[i], b[i], z[i]);
            if !c.is_finite() || c.w <= 0. {
                pixels.push(Vec4::ZERO);
                mask.push(0.);
                continue;
            }
            pixels.push(c);
            mask.push(s.mask(cam.hit(Vec2::new((i % w) as f32, (i / w) as f32), c.w)));
        }
        Self { cam, w, h, pixels, mask }
    }
    /// The colour this frame sees at world point `p`, and how much of the box matte it has
    /// there (0..1). Each of the four bilinear taps is judged alone before interpolating, so a
    /// foreground tap (nearer than expected) or a tap outside the box never mixes in.
    fn sample(&self, p: Vec3, tolerance: f32) -> Option<(Vec3, f32)> {
        let (uv, z) = self.cam.screen(p)?;
        if !uv.is_finite() || uv.x < 0. || uv.y < 0. || uv.x > (self.w - 1) as f32 || uv.y > (self.h - 1) as f32 {
            return None;
        }
        let x = uv.x as usize;
        let y = uv.y as usize;
        let f = uv - uv.floor();
        let mut rgb = Vec3::ZERO;
        // coverage: bilinear weight of the accepted taps; matted: the same weighted by matte
        let (mut coverage, mut matted) = (0., 0.);
        for (iy, wy) in [(y, 1. - f.y), (y + 1, f.y)] {
            for (ix, wx) in [(x, 1. - f.x), (x + 1, f.x)] {
                if ix >= self.w || iy >= self.h {
                    continue;
                }
                let i = iy * self.w + ix;
                let v = self.pixels[i];
                if self.mask[i] <= 0. || (v.w - z).abs() > tolerance * z {
                    continue;
                }
                coverage += wx * wy;
                let a = wx * wy * self.mask[i];
                rgb += a * v.truncate();
                matted += a;
            }
        }
        // most of the footprint must be the same surface; the matte then only weighs the sample,
        // so the feathered edge of the box contributes in proportion instead of not at all
        (coverage > 0.6 && matted > 1e-6).then(|| (rgb / matted, matted / coverage))
    }
    fn resolve(&self, index: usize, frames: &BTreeMap<usize, Frame>, s: &Settings) -> Vec<f32> {
        let mut output = vec![0.; self.w * self.h * 4];
        output.par_chunks_mut(4).enumerate().for_each(|(i, dst)| {
            let alpha = self.mask[i];
            if alpha == 0. {
                return;
            }
            let src = self.pixels[i];
            let base = src.truncate();
            let point = self.cam.hit(Vec2::new((i % self.w) as f32, (i / self.w) as f32), src.w);
            let mut sum = base;
            let mut norm = 1.;
            for (&n, f) in frames {
                if n == index {
                    continue;
                }
                let dt = (n as i64 - index as i64) as f32;
                if let Some((c, matte)) = f.sample(point + Vec3::from(s.drift) * dt, s.tolerance) {
                    // temporal weight: smooth fall-off to 0 just past the radius
                    let a = (1. - (dt / (s.radius + 1) as f32).powi(2)).powi(2) * matte;
                    sum += a * c;
                    norm += a;
                }
            }
            // the matte is applied once, by the premultiplication below: the patch over the plate
            // gives plate + strength × alpha × (average − plate)
            let color = base.lerp(sum / norm, s.strength);
            dst.copy_from_slice(&(color * alpha).extend(alpha).to_array());
        });
        output
    }
}
/// Cameras are given in square pixels: an anamorphic plate would reproject wrongly.
fn square_pixels(aspect: f32, part: usize) -> Result<()> {
    ensure!((aspect - 1.).abs() < 1e-4, "part {part} has non-square pixels (aspect {aspect}); unsqueeze the plates first");
    Ok(())
}
fn fingerprint(path: &Path) -> Result<blake3::Hash> {
    let mut h = blake3::Hasher::new();
    h.update_reader(fs::File::open(path).with_context(|| path.display().to_string())?)?;
    Ok(h.finalize())
}
fn run(path: &Path) -> Result<()> {
    let dir = path.parent().context("missing manifest directory")?;
    let job: Job = serde_json::from_slice(&fs::read(path).with_context(|| path.display().to_string())?)?;
    let s = &job.settings;
    s.validate()?;
    ensure!(
        job.output.is_relative() && job.output.components().all(|c| matches!(c, std::path::Component::Normal(_) | std::path::Component::CurDir)),
        "the output folder must be inside the manifest's folder (relative, without ..)"
    );
    let out = dir.join(&job.output);
    let select = job.select.unwrap_or_else(|| (0..job.frames.len()).collect());
    ensure!(
        !select.is_empty() && select.iter().all(|i| *i < job.frames.len()) && select.windows(2).all(|p| p[0] < p[1]),
        "expected ascending unique shot indices"
    );
    let numbers: Vec<u32> = select.iter().map(|&i| job.frames[i].number(i)).collect();
    ensure!(numbers.iter().collect::<std::collections::BTreeSet<_>>().len() == numbers.len(), "two plates give the same output number");
    fs::create_dir_all(&out)?;
    let mut loaded = BTreeMap::<usize, Frame>::new();
    let mut hashes = BTreeMap::new();
    let mut built = 0;
    for (&i, &number) in select.iter().zip(&numbers) {
        let start = i.saturating_sub(s.radius);
        let end = (i + s.radius).min(job.frames.len() - 1);
        loaded.retain(|n, _| (start..=end).contains(n));
        let mut h = blake3::Hasher::new();
        h.update(include_bytes!("main.rs"));
        h.update(&serde_json::to_vec(&(s, i, start, end))?);
        for n in start..=end {
            let plate = &job.frames[n];
            if let std::collections::btree_map::Entry::Vacant(slot) = hashes.entry(n) {
                slot.insert(fingerprint(&dir.join(&plate.file)).with_context(|| format!("source {}", plate.file.display()))?);
            }
            h.update(&serde_json::to_vec(plate)?);
            h.update(hashes[&n].as_bytes());
        }
        let key = h.finalize();
        let image = out.join(format!("surface.{number:04}.exr"));
        let stamp = image.with_extension("blake3");
        let record = |hash: blake3::Hash| format!("{key} {hash}");
        let mut cached = false;
        if let Ok(old) = fs::read_to_string(&stamp) {
            if image.is_file() && old.starts_with(&key.to_string()) && old == record(fingerprint(&image)?) {
                cached = true
            }
        }
        if !cached {
            ensure!(!image.exists() || stamp.is_file(), "refusing to overwrite an untracked {}", image.display());
            for n in start..=end {
                if let std::collections::btree_map::Entry::Vacant(slot) = loaded.entry(n) {
                    slot.insert(Frame::load(dir, &job.frames[n], s).with_context(|| format!("reading shot index {n}"))?);
                }
            }
            let center = &loaded[&i];
            ensure!(loaded.values().all(|p| p.w == center.w && p.h == center.h), "resolution changed inside temporal window");
            let pixels = center.resolve(i, &loaded, s);
            ensure!(pixels.iter().all(|v| v.is_finite()), "nonfinite output at index {i}");
            adam_exr::write_rgba(&image, center.w, center.h, &pixels, false)?;
            fs::write(stamp, record(fingerprint(&image)?))?;
            built += 1;
        }
        println!("{}", json!({"ok":true,"index":i,"frame":number,"cached":cached,"source_window":[start,end],"image":image}));
    }
    println!("{}", json!({"ok":true,"rendered":built,"cached":select.len()-built}));
    Ok(())
}
fn execute() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let Some(path) = args.next() else { bail!("usage: gear-comp-surface shot.json") };
    ensure!(args.next().is_none(), "expected a single shot manifest");
    if path == "--help" {
        println!("gear-comp-surface shot.json\nResolve a single shot to premultiplied RGBA EXR patches. See crates/adam-surface/README.md for camera, depth and cache conventions.");
        return Ok(());
    }
    run(Path::new(&path))
}
fn main() {
    if let Err(e) = execute() {
        println!("{}", json!({"ok":false,"error":format!("{e:#}")}));
        std::process::exit(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn camera(x: f32) -> Camera {
        let p = Plate { file: "plate.exr".into(), eye: [x, 0., 0.], aim: [x, 0., -1.], up: [0., 1., 0.], focal_px: 2., frame: None };
        Camera::new(&p, 3, 1).unwrap()
    }
    fn settings() -> Settings {
        Settings {
            min: [-2., -2., -3.],
            max: [2., 2., -1.],
            feather: 0.25,
            tolerance: 0.05,
            drift: [0.; 3],
            radius: 1,
            strength: 1.,
            rgb_part: 0,
            depth_part: 1,
            depth_channel: "Z".into(),
        }
    }
    fn frame(x: f32, values: [f32; 3]) -> Frame {
        Frame { cam: camera(x), w: 3, h: 1, pixels: values.map(|r| Vec4::new(r, 0., 0., 2.)).to_vec(), mask: vec![1.; 3] }
    }
    #[test]
    fn shifted_camera_follows_surface_and_rejects_occlusion() {
        let mut frames = BTreeMap::from([(0, frame(-1., [0., 30., 1.])), (1, frame(0., [0., 1., 0.])), (2, frame(1., [1., 60., 0.]))]);
        let s = settings();
        let render = |frames: &BTreeMap<usize, Frame>| frames[&1].resolve(1, frames, &s)[4];
        assert_eq!(render(&frames), 1.);
        frames.get_mut(&2).unwrap().pixels[0] = Vec4::new(40., 0., 0., 0.2);
        assert_eq!(render(&frames), 1.);
        frames.get_mut(&1).unwrap().pixels[1].x = 4.;
        assert!((render(&frames) - 2.92).abs() < 1e-5);
        frames.get_mut(&0).unwrap().mask[2] = 0.;
        assert_eq!(render(&frames), 4.);
    }
    #[test]
    fn reject_invalid_boxes_and_cameras() {
        let mut s = settings();
        assert_eq!(s.mask(Vec3::new(0., 0., -2.)), 1.);
        assert_eq!(s.mask(Vec3::new(0., 0., -1.125)), 0.5);
        assert_eq!(s.mask(Vec3::ZERO), 0.);
        s.radius = 9;
        assert!(s.validate().is_err());
        s.radius = 0;
        s.max[0] = s.min[0];
        assert!(s.validate().is_err());
        assert!(camera(0.).screen(Vec3::Z).is_none());
    }
    #[test]
    fn depth_tolerance_is_a_fraction_of_depth() {
        let s = settings(); // tolerance 0.05
        let at = |depth: f32, neighbour: f32| {
            let mut far = frame(0., [1.; 3]);
            let mut other = frame(0., [3.; 3]);
            for (p, d) in far.pixels.iter_mut().zip([depth; 3]).chain(other.pixels.iter_mut().zip([neighbour; 3])) {
                p.w = d;
            }
            let point = far.cam.hit(Vec2::new(1., 0.), depth);
            other.sample(point, s.tolerance).map(|(c, _)| c.x)
        };
        // half a unit off: accepted 20 units away (2.5 %), refused 2 units away (25 %)
        assert_eq!(at(20., 20.5), Some(3.));
        assert_eq!(at(2., 2.5), None);
    }
    #[test]
    fn nonfinite_pixels_are_no_sample() {
        let s = settings();
        let f = Frame::from_planes(camera(0.), 3, 1, [&[f32::NAN, 1., 1.], &[0.; 3], &[0.; 3], &[2., f32::INFINITY, 2.]], &s);
        assert_eq!(f.mask[0], 0.);
        assert_eq!(f.mask[1], 0.);
        assert!(f.mask[2] > 0.);
        assert!(f.pixels.iter().all(|p| p.is_finite()));
    }
    #[test]
    fn anamorphic_plates_are_refused() {
        assert!(square_pixels(1., 0).is_ok());
        assert!(square_pixels(2., 1).is_err());
    }
    #[test]
    fn feathered_edge_is_matted_once_and_contributes() {
        let mut s = settings();
        s.strength = 1.;
        let mut centre = frame(0., [0., 1., 0.]);
        centre.mask[1] = 0.5;
        let mut other = frame(0., [0., 3., 0.]);
        other.mask[1] = 0.3;
        let frames = BTreeMap::from([(0, other), (1, centre)]);
        let out = frames[&1].resolve(1, &frames, &s);
        // neighbour weight: temporal (1 - (1/2)²)² = 0.5625, times its matte 0.3
        let a = 0.5625 * 0.3;
        let average = (1. + a * 3.) / (1. + a);
        assert!((out[4] - average * 0.5).abs() < 1e-5, "{}", out[4]);
        assert_eq!(out[7], 0.5);
    }
    #[test]
    fn output_numbers_follow_the_plates() {
        let plate = |file: &str, frame| Plate { file: file.into(), eye: [0.; 3], aim: [0., 0., -1.], up: [0., 1., 0.], focal_px: 1., frame };
        assert_eq!(plate("lit.0102.exr", None).number(1), 102);
        assert_eq!(plate("lit.exr", None).number(1), 1);
        assert_eq!(plate("lit.0102.exr", Some(7)).number(1), 7);
    }
    #[test]
    fn temporal_filter_preserves_hdr_and_does_not_bleed_through_mask() {
        let mut f = frame(0., [3., 1., 25.]);
        f.mask[0] = 0.;
        let mut s = settings();
        let frames = BTreeMap::from([(0, frame(0., [9., 0., 3.])), (1, f)]);
        let result = frames[&1].resolve(1, &frames, &s);
        assert_eq!(&result[0..4], &[0.; 4]);
        assert!(result[8] > 1. && result[8] < 25.);
        s.strength = 0.;
        assert_eq!(frames[&1].resolve(1, &frames, &s)[8], 25.);
    }
}
