//! The trackers' learned guide: TAPNext++ (Google DeepMind, Apache 2.0), an online point
//! tracker. Given points on a first frame, it follows them frame by frame and says where each
//! one is and whether it is visible, through occlusions, fast motion and changes of look, and
//! finds a point again when it comes back. The Tracker and PlanarTracker search where it says
//! and refine the position themselves (sub-pixel correlation on the full-resolution plate), so
//! the model only has to be roughly right: its picture is 256 or 512 pixels square.
//!
//! The model is one ONNX step (exported by `tools/track/export_onnx.py`): a frame and the
//! recurrent state left by the previous one in, the points and the new state out. Each token
//! of the model (one per 8 × 8 patch of its picture, one per point) carries that state: its
//! gated linear recurrence (float32) and its last three inputs (a temporal convolution). ONNX
//! Runtime runs it on the graphics card through DirectML (Windows, the feature `onnx`), or a
//! helper program does in its own process when the application registered one
//! (`adam_matte::helper`, the slot `tracker.guide`: an add-on gives it); with neither the crate
//! says the model is not available (`no_runtime`). The `net` module is the only code that runs
//! the model, in one of three ways chosen when it loads: `local`, `remote` or none.

#[cfg(feature = "engine")]
use adam_engine::tracker::PointGuide;
#[cfg(feature = "engine")]
use adam_engine::Engine;
use anyhow::{bail, Context, Result};
use half::f16;
use rayon::prelude::*;
use std::path::{Path, PathBuf};
#[cfg(feature = "engine")]
use std::sync::{Arc, Mutex};

#[cfg(feature = "serve")]
pub mod serve;

pub use adam_matte::helper::{set_helper, Program, GUIDE};
pub use adam_matte::NoRuntime;

/// None when the model can run here: this build has ONNX Runtime (Windows), or the application
/// registered a helper program for the guide; else why not.
pub fn no_runtime() -> Option<NoRuntime> {
    adam_matte::no_runtime_of(GUIDE)
}

/// True when the model's memory of a run is kept here (ONNX Runtime in this process), not in a
/// helper program.
fn state_here() -> bool {
    adam_matte::helper::helper(GUIDE).is_none()
}

/// The models (folder under `models/track`) and what the interface calls them: the 512 one
/// sees finer and follows better, the 256 one is about four times faster.
pub const MODELS: [(&str, &str); 2] = [("tapnextpp_512", "Fine"), ("tapnextpp_256", "Fast")];

/// What a model folder holds.
pub const FILES: [&str; 2] = ["step.onnx", "info.json"];

/// Folders where a model is looked for: beside the program, then the user's data folder.
/// Only a name of `MODELS` has folders: any other text (unknown name, network or local path,
/// `..`) has none, so a scene can never make the Tracker or PlanarTracker read a guide
/// elsewhere. Does not know the scene's paths or trusted machines. Used by `find_model`
/// (track_guide's load and download check).
pub fn model_dirs(name: &str, data_dir: &Path) -> Vec<PathBuf> {
    let mut v = Vec::new();
    if !MODELS.iter().any(|(m, _)| *m == name) {
        return v;
    }
    if let Some(d) = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)) {
        v.push(d.join("models").join("track").join(name));
    }
    v.push(data_dir.join("models").join("track").join(name));
    v
}

/// The first folder holding the whole model `name`; None, without touching the disk, for a name
/// not in `MODELS`.
pub fn find_model(name: &str, data_dir: &Path) -> Option<PathBuf> {
    model_dirs(name, data_dir).into_iter().find(|d| FILES.iter().all(|f| d.join(f).is_file()))
}

/// The model's shape (info.json, written by the export).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Info {
    /// Side of the square picture the model looks at.
    pub resolution: usize,
    /// Patches per side (resolution / 8).
    pub grid: usize,
    /// Width of a token.
    pub width: usize,
    /// Number of blocks.
    pub depth: usize,
    /// Side of the square the query points are expressed in.
    pub query_space: f32,
    /// "float16" when the convolution state is float16 (the float16 export).
    #[serde(default)]
    pub conv_dtype: String,
}

impl Info {
    pub fn read(dir: &Path) -> Result<Info> {
        let p = dir.join("info.json");
        serde_json::from_str(&std::fs::read_to_string(&p).with_context(|| format!("{}", p.display()))?).with_context(|| format!("{}", p.display()))
    }

    fn conv_f16(&self) -> bool {
        self.conv_dtype == "float16"
    }

    /// Is this a shape the model can run with: no side or width of 0 (the frame, the points'
    /// memory and the answers' sizes all come from them), a grid of `resolution / 8`, a positive
    /// query space (the answers are divided by it).
    pub fn check(&self) -> Result<()> {
        if self.resolution == 0 || self.grid == 0 || self.width == 0 || self.depth == 0 || self.grid.checked_mul(8) != Some(self.resolution) {
            bail!("unexpected model shape (resolution {}, grid {}, width {}, depth {})", self.resolution, self.grid, self.width, self.depth);
        }
        if !(self.query_space.is_finite() && self.query_space > 0.0) {
            bail!("unexpected model shape (query space {})", self.query_space);
        }
        Ok(())
    }
}

/// Points the model is always given (the run's own, then points spread over the frame): the
/// graphics card runs the model at its speed only for the number of points it was first run
/// with (DirectML, with a different count every run, takes about twice as long), and the extra
/// points give the model the motion around (the support points of the model's authors).
pub const SLOTS: usize = 128;

/// The points followed in one run, and the model's memory of the frames seen. When a helper
/// program runs the model, the memory (hundreds of megabytes) stays there (`kept`, made at the
/// first step) and `lru` and `conv` are empty here.
#[cfg_attr(not(all(windows, feature = "onnx")), allow(dead_code))]
pub struct Points {
    /// Query positions, (y, x) in the query space: the run's points, then the padding.
    q: Vec<f32>,
    /// The run's own points.
    real: usize,
    n: usize,
    lru: Vec<f32>,
    conv: Conv,
    first: bool,
    kept: Option<adam_matte::helper::Kept>,
}

#[cfg_attr(not(all(windows, feature = "onnx")), allow(dead_code))]
enum Conv {
    F32(Vec<f32>),
    F16(Vec<f16>),
}

/// Where the model sees a point on a frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seen {
    /// 0..1 across the frame, y down.
    pub pos: [f32; 2],
    pub visible: bool,
}

impl Points {
    /// Points to follow from the next frame given to the model (0..1 across the frame, y down).
    pub fn new(info: &Info, pts: &[[f32; 2]]) -> Points {
        let s = info.query_space;
        let slots = pts.len().div_ceil(SLOTS).max(1) * SLOTS;
        let pad = slots - pts.len();
        // the padding on a grid of about pad points over the frame
        let side = (pad as f32).sqrt().ceil().max(1.0) as usize;
        let spread = (0..pad).map(|k| [((k % side) as f32 + 0.5) / side as f32, ((k / side) as f32 + 0.5) / side as f32]);
        let q = pts.iter().copied().chain(spread).flat_map(|p| [p[1] * s, p[0] * s]).collect();
        let n = info.grid * info.grid + slots;
        let size = if state_here() { info.depth * n * info.width } else { 0 };
        let conv = if info.conv_f16() { Conv::F16(vec![f16::ZERO; size * 3]) } else { Conv::F32(vec![0.0; size * 3]) };
        Points { q, real: pts.len(), n, lru: vec![0.0; size], conv, first: true, kept: None }
    }

    /// The run's own points.
    pub fn len(&self) -> usize {
        self.real
    }

    pub fn is_empty(&self) -> bool {
        self.real == 0
    }

    /// Every point given to the model (padding included).
    #[cfg_attr(not(all(windows, feature = "onnx")), allow(dead_code))]
    fn slots(&self) -> usize {
        self.q.len() / 2
    }
}

/// The frame for the model: linear ACEScg rgba (`w` × `h`, y down) to display RGB in −1..1,
/// `s` × `s` (squashed, as the model's own preprocessing; bilinear: the caller reads a pyramid
/// level close to `s`, already filtered). A pixel that is not a number counts as black: one
/// would spread through the model's state and blind it for the rest of the run.
pub fn prepare(px: &[[f32; 4]], w: usize, h: usize, s: usize) -> Result<Vec<f32>> {
    if w == 0 || h == 0 || s == 0 || w.checked_mul(h) != Some(px.len()) {
        bail!("a frame of {} pixels for {w} x {h}, to a picture of {s} x {s}", px.len());
    }
    let view = adam_matte::image::view();
    let disp: Vec<[f32; 3]> =
        px.par_iter().map(|c| adam_matte::image::display(view.as_deref(), *c).map(|v| if v.is_finite() { v } else { 0.0 })).collect();
    let (sx, sy) = (w as f32 / s as f32, h as f32 / s as f32);
    let mut out = vec![0f32; s * s * 3];
    out.par_chunks_mut(s * 3).enumerate().for_each(|(y, row)| {
        let fy = ((y as f32 + 0.5) * sy - 0.5).clamp(0.0, (h - 1) as f32);
        let (y0, ty) = (fy.floor() as usize, fy.fract());
        let y1 = (y0 + 1).min(h - 1);
        for x in 0..s {
            let fx = ((x as f32 + 0.5) * sx - 0.5).clamp(0.0, (w - 1) as f32);
            let (x0, tx) = (fx.floor() as usize, fx.fract());
            let x1 = (x0 + 1).min(w - 1);
            for k in 0..3 {
                let a = disp[y0 * w + x0][k] * (1.0 - tx) + disp[y0 * w + x1][k] * tx;
                let b = disp[y1 * w + x0][k] * (1.0 - tx) + disp[y1 * w + x1][k] * tx;
                row[x * 3 + k] = (a * (1.0 - ty) + b * ty) * 2.0 - 1.0;
            }
        }
    });
    Ok(out)
}

/// The model in this process, with ONNX Runtime.
#[cfg(all(windows, feature = "onnx"))]
pub(crate) mod local {
    use super::*;
    use ort::execution_providers::DirectMLExecutionProvider;
    use ort::session::builder::GraphOptimizationLevel;
    use ort::session::Session;
    use ort::value::TensorRef;

    pub struct Net {
        sess: Session,
    }

    impl Net {
        pub fn load(dir: &Path) -> Result<Net> {
            let sess = Session::builder()?
                .with_optimization_level(GraphOptimizationLevel::Level3)?
                .with_execution_providers([DirectMLExecutionProvider::default().build().error_on_failure()])?
                .commit_from_file(dir.join("step.onnx"))?;
            Ok(Net { sess })
        }

        pub fn step(&mut self, info: &Info, p: &mut Points, frame: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
            let (s, d, c, n, q) = (info.resolution, info.depth, info.width, p.n, p.slots());
            let first = [if p.first { 1.0f32 } else { 0.0 }];
            let frame = TensorRef::from_array_view(([1usize, s, s, 3], frame))?;
            let queries = TensorRef::from_array_view(([q, 2usize], &p.q[..]))?;
            let first_t = TensorRef::from_array_view(([1usize], &first[..]))?;
            let lru = TensorRef::from_array_view(([d, n, c], &p.lru[..]))?;
            let o = match &p.conv {
                Conv::F32(v) => {
                    let conv = TensorRef::from_array_view(([d, n, 3, c], &v[..]))?;
                    self.sess.run(ort::inputs!["frame" => frame, "queries" => queries, "first" => first_t, "lru" => lru, "conv" => conv])?
                }
                Conv::F16(v) => {
                    let conv = TensorRef::from_array_view(([d, n, 3, c], &v[..]))?;
                    self.sess.run(ort::inputs!["frame" => frame, "queries" => queries, "first" => first_t, "lru" => lru, "conv" => conv])?
                }
            };
            let tracks = o["tracks"].try_extract_tensor::<f32>()?.1.to_vec();
            let visible = o["visible"].try_extract_tensor::<f32>()?.1.to_vec();
            // a model whose memory is not the size info.json says is refused, not a panic
            let same = |got: usize, want: usize| if got == want { Ok(()) } else { Err(anyhow::anyhow!("the model's memory is {got} values, info.json says {want}")) };
            let lru = o["lru_out"].try_extract_tensor::<f32>()?.1;
            same(lru.len(), p.lru.len())?;
            match &mut p.conv {
                Conv::F32(v) => {
                    let out = o["conv_out"].try_extract_tensor::<f32>()?.1;
                    same(out.len(), v.len())?;
                    v.copy_from_slice(out);
                }
                Conv::F16(v) => {
                    let out = o["conv_out"].try_extract_tensor::<f16>()?.1;
                    same(out.len(), v.len())?;
                    v.copy_from_slice(out);
                }
            }
            p.lru.copy_from_slice(lru);
            Ok((tracks, visible))
        }
    }
}

/// The model in a helper program (`adam_matte::helper`). The run's memory stays there: the
/// first step of some points sends them and gets the number they are kept under.
pub(crate) mod remote {
    use super::*;
    use adam_matte::helper::Conn;
    use serde_json::json;

    pub struct Net {
        pub(crate) conn: Conn,
    }

    impl Net {
        pub fn load(program: Program, dir: &Path) -> Result<Net> {
            let mut conn = Conn::new(program, "the tracking guide add-on", "guide.release");
            conn.load("guide.load", json!({ "dir": dir }))?;
            Ok(Net { conn })
        }

        pub fn step(&mut self, info: &Info, p: &mut Points, frame: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
            self.conn.ready()?;
            let s = info.resolution;
            let mut params = json!({ "frame": self.conn.put_f32(&[1, s, s, 3], frame)? });
            match p.kept.as_ref() {
                // the first frame of these points: the helper makes their memory
                None => {
                    params["info"] = serde_json::to_value(info)?;
                    params["queries"] = self.conn.put_f32(&[p.slots(), 2], &p.q)?;
                }
                Some(k) => params["points"] = json!(self.conn.handle(k)?),
            }
            let a = self.conn.call("guide.step", params)?;
            if p.kept.is_none() {
                p.kept = Some(self.conn.kept(&a, "points")?);
            }
            Ok((self.conn.take_f32(&a, "tracks")?, self.conn.take_f32(&a, "visible")?))
        }
    }
}

/// A registered helper takes precedence over the built-in model.
mod net {
    use super::*;

    pub enum Net {
        #[cfg(all(windows, feature = "onnx"))]
        Local(local::Net),
        Remote(remote::Net),
    }

    impl Net {
        pub fn load(dir: &Path) -> Result<Net> {
            if let Some(program) = adam_matte::helper::helper(GUIDE) {
                return Ok(Net::Remote(remote::Net::load(program, dir)?));
            }
            #[cfg(all(windows, feature = "onnx"))]
            { Ok(Net::Local(local::Net::load(dir)?)) }
            #[cfg(not(all(windows, feature = "onnx")))]
            if cfg!(feature = "onnx") {
                bail!("the tracking model runs on Windows only for now")
            } else {
                bail!("the learned guide needs the add-on Masks and tracking (gear.ai-models, on Windows), which is not installed")
            }
        }
        pub fn step(&mut self, info: &Info, p: &mut Points, frame: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
            match self {
                #[cfg(all(windows, feature = "onnx"))]
                Net::Local(n) => n.step(info, p, frame),
                Net::Remote(n) => n.step(info, p, frame),
            }
        }
    }
}

/// What the model answered, as the positions on the frame of the run's own points. An answer
/// that is not one position and one visibility per point given to the model (a model that does
/// not match its info.json) is an error, not a shorter list.
fn seen_from(tracks: &[f32], visible: &[f32], slots: usize, real: usize, query_space: f32) -> Result<Vec<Seen>> {
    if tracks.len() != slots * 2 || visible.len() != slots {
        bail!("the model answered {} positions and {} visibilities for {slots} points (does it match its info.json?)", tracks.len() / 2, visible.len());
    }
    Ok(tracks.chunks_exact(2).zip(visible).take(real).map(|(t, v)| Seen { pos: [t[1] / query_space, t[0] / query_space], visible: *v > 0.0 }).collect())
}

/// The loaded model.
pub struct Model {
    net: net::Net,
    pub info: Info,
    pub dir: PathBuf,
}

impl Model {
    pub fn load(dir: &Path) -> Result<Model> {
        let info = Info::read(dir)?;
        info.check().with_context(|| dir.join("info.json").display().to_string())?;
        Ok(Model { net: net::Net::load(dir)?, info, dir: dir.to_path_buf() })
    }

    /// One frame (from `prepare`): where each point of `p` is on it. The first frame given
    /// after `Points::new` is the one the points were placed on.
    pub fn step(&mut self, p: &mut Points, frame: &[f32]) -> Result<Vec<Seen>> {
        let s = self.info.resolution;
        if frame.len() != s * s * 3 {
            bail!("frame of {} values, {} expected", frame.len(), s * s * 3);
        }
        if p.is_empty() {
            return Ok(Vec::new());
        }
        let (tracks, visible) = self.net.step(&self.info, p, frame)?;
        p.first = false;
        seen_from(&tracks, &visible, p.slots(), p.real, self.info.query_space)
    }

    /// One step on a blank frame: the graphics card prepares its programs on the first run
    /// (about a second), so the first frame tracked then answers at its usual speed.
    pub fn warm(&mut self) -> Result<()> {
        let s = self.info.resolution;
        let mut p = Points::new(&self.info, &[[0.5, 0.5]]);
        self.step(&mut p, &vec![0.0; s * s * 3])?;
        self.step(&mut p, &vec![0.0; s * s * 3])?;
        Ok(())
    }
}

/// The model as a tracker's guide: started on the points of a run, then one step per frame,
/// each frame read from the engine at the pyramid level nearest the model's picture.
#[cfg(feature = "engine")]
pub struct Guide {
    model: Arc<Mutex<Model>>,
    points: Option<Points>,
    /// The plate's size (full resolution).
    size: (u32, u32),
}

#[cfg(feature = "engine")]
impl Guide {
    pub fn new(model: Arc<Mutex<Model>>) -> Guide {
        Guide { model, points: None, size: (1, 1) }
    }

    /// The engine's current frame of `input` as the model sees it.
    fn frame(&self, e: &mut Engine, input: usize, res: usize) -> Result<Vec<f32>, String> {
        let level = adam_engine::matte::read_level_for(self.size.0, self.size.1, res as u32);
        let (lw, lh, px) = e.read_level(input, level);
        prepare(&px, lw as usize, lh as usize, res).map_err(|e| e.to_string())
    }
}

#[cfg(feature = "engine")]
impl PointGuide for Guide {
    fn start(&mut self, e: &mut Engine, input: usize, points: &[[f32; 2]]) -> Result<(), String> {
        self.size = e.graph.size(input, &e.sources);
        let (w, h) = (self.size.0 as f32, self.size.1 as f32);
        let model = self.model.clone();
        let mut m = model.lock().map_err(|_| "the tracking model is unavailable".to_string())?;
        let frame = self.frame(e, input, m.info.resolution)?;
        let norm: Vec<[f32; 2]> = points.iter().map(|p| [p[0] / w, p[1] / h]).collect();
        let mut pts = Points::new(&m.info, &norm);
        m.step(&mut pts, &frame).map_err(|e| e.to_string())?;
        self.points = Some(pts);
        Ok(())
    }

    fn step(&mut self, e: &mut Engine, input: usize) -> Result<Vec<([f32; 2], bool)>, String> {
        let (w, h) = (self.size.0 as f32, self.size.1 as f32);
        let model = self.model.clone();
        let mut m = model.lock().map_err(|_| "the tracking model is unavailable".to_string())?;
        let t0 = std::time::Instant::now();
        let frame = self.frame(e, input, m.info.resolution)?;
        let t1 = t0.elapsed();
        let pts = self.points.as_mut().ok_or("the guide was not started")?;
        let seen = m.step(pts, &frame).map_err(|e| e.to_string())?;
        if std::env::var_os("GEAR_COMP_TRACK_DEBUG").is_some() {
            eprintln!("guide: frame read {t1:?}, model {:?}", t0.elapsed() - t1);
        }
        Ok(seen.into_iter().map(|s| ([s.pos[0] * w, s.pos[1] * h], s.visible)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dossiers_des_noms_livres() {
        let data = Path::new("data");
        for (name, _) in MODELS {
            let dirs = model_dirs(name, data);
            // the data folder's one comes last, the program's (when known) first
            assert_eq!(dirs.last(), Some(&data.join("models/track").join(name)));
            assert!(dirs.iter().all(|d| d.ends_with(Path::new("models/track").join(name))), "{dirs:?}");
        }
        assert_eq!(model_dirs("tapnextpp_512", data).len(), model_dirs("tapnextpp_256", data).len());
    }

    #[test]
    fn aucun_dossier_hors_de_la_liste() {
        let data = Path::new("data");
        for name in [
            "",
            "tapnextpp_1024",
            r"\\host\share\m",
            "//host/share/m",
            "C:/models/m",
            "/tmp/m",
            "..",
            "tapnextpp_256/../..",
            // close to a shipped name, but not it
            "TAPNEXTPP_512",
            " tapnextpp_512",
            "tapnextpp_512 ",
            "tapnextpp_512/",
            "tapnextpp_512\0",
        ] {
            assert!(model_dirs(name, data).is_empty(), "{name:?}");
            assert_eq!(find_model(name, data), None, "{name:?}");
        }
    }

    #[test]
    fn image_du_modele() {
        // a ramp left to right, 64 × 32 in linear grey: squashed to 16 × 16, display values
        let (w, h) = (64, 32);
        let px: Vec<[f32; 4]> = (0..w * h).map(|i| [(i % w) as f32 / (w - 1) as f32; 4]).collect();
        let v = prepare(&px, w, h, 16).unwrap();
        assert_eq!(v.len(), 16 * 16 * 3);
        // left edge dark, right edge light, rows alike, values in −1..1
        assert!(v[0] < -0.5 && v[15 * 3] > 0.9, "{} {}", v[0], v[45]);
        assert!((v[0] - v[16 * 3 * 7]).abs() < 1e-6);
        assert!(v.iter().all(|x| (-1.0..=1.0).contains(x)));
        // a pixel that is not a number counts as black
        let bad = vec![[f32::NAN, f32::INFINITY, 0.5, 1.0]; 4];
        assert!(prepare(&bad, 2, 2, 2).unwrap().iter().all(|x| x.is_finite()));
    }

    #[test]
    fn a_degenerate_frame_or_shape_is_an_error_not_a_panic() {
        // no size of 0 (it underflowed `h - 1`), and as many pixels as the size says
        assert!(prepare(&[], 0, 0, 16).is_err());
        assert!(prepare(&[[0.0; 4]; 4], 2, 2, 0).is_err());
        assert!(prepare(&[[0.0; 4]; 3], 2, 2, 2).is_err());
        assert!(prepare(&[[0.0; 4]; 4], 2, 2, 2).is_ok());
        let ok = Info { resolution: 256, grid: 32, width: 768, depth: 12, query_space: 256.0, conv_dtype: String::new() };
        assert!(ok.check().is_ok());
        for bad in [
            Info { resolution: 0, grid: 0, ..ok.clone() },
            Info { query_space: 0.0, ..ok.clone() },
            Info { query_space: f32::NAN, ..ok.clone() },
            Info { grid: 31, ..ok.clone() },
            Info { grid: usize::MAX / 8 + 1, resolution: usize::MAX, ..ok.clone() },
        ] {
            assert!(bad.check().is_err(), "{bad:?}");
        }
    }

    #[test]
    fn an_answer_of_the_wrong_length_is_an_error() {
        let tracks = vec![1.0f32; 8];
        let visible = vec![1.0f32; 4];
        let seen = seen_from(&tracks, &visible, 4, 2, 2.0).unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0].pos, [0.5, 0.5]);
        assert!(seen_from(&tracks[..6], &visible, 4, 2, 2.0).is_err());
        assert!(seen_from(&tracks, &visible[..3], 4, 2, 2.0).is_err());
        assert!(seen_from(&tracks, &visible, 5, 2, 2.0).is_err());
    }

    #[test]
    fn points_et_etat() {
        let info = Info { resolution: 256, grid: 32, width: 768, depth: 12, query_space: 256.0, conv_dtype: "float16".into() };
        let p = Points::new(&info, &[[0.25, 0.5], [1.0, 0.0]]);
        assert_eq!((p.len(), p.slots()), (2, SLOTS));
        // (y, x) in the query space, then the padding inside the frame
        assert_eq!(p.q[..4], [128.0, 64.0, 0.0, 256.0]);
        assert!(p.q[4..].iter().all(|v| *v > 0.0 && *v < 256.0));
        assert_eq!(p.n, 32 * 32 + SLOTS);
        assert_eq!(Points::new(&info, &[[0.5; 2]; 130]).slots(), 2 * SLOTS);
        assert_eq!(p.lru.len(), 12 * p.n * 768);
        assert!(matches!(&p.conv, Conv::F16(v) if v.len() == 12 * p.n * 3 * 768));
    }

    /// The exported model on a synthetic shot (set GEAR_COMP_TRACK_MODEL to a model folder; skipped
    /// otherwise): a textured plane sliding 3 px a frame to the right on the 256 picture.
    #[test]
    fn suit_un_plan_qui_glisse() {
        let Some(dir) = std::env::var_os("GEAR_COMP_TRACK_MODEL") else {
            eprintln!("GEAR_COMP_TRACK_MODEL not set: skipped");
            return;
        };
        let mut m = Model::load(Path::new(&dir)).unwrap();
        let s = m.info.resolution;
        // value noise on a 4-pixel grid of the 256 picture (details at every scale the models see)
        let hash = |i: i32, j: i32| ((i.wrapping_mul(73_856_093) ^ j.wrapping_mul(19_349_663)) as u32 % 1000) as f32 / 1000.0;
        let tex = |x: f32, y: f32| {
            let (gx, gy) = (x / 4.0, y / 4.0);
            let (i, j, fx, fy) = (gx.floor() as i32, gy.floor() as i32, gx - gx.floor(), gy - gy.floor());
            let a = hash(i, j) * (1.0 - fx) + hash(i + 1, j) * fx;
            let b = hash(i, j + 1) * (1.0 - fx) + hash(i + 1, j + 1) * fx;
            0.2 + 0.6 * (a * (1.0 - fy) + b * fy)
        };
        let shift = 3.0 * s as f32 / 256.0;
        let mut p = Points::new(&m.info, &[[0.3, 0.4], [0.6, 0.55]]);
        for f in 0..8 {
            let px: Vec<[f32; 4]> = (0..s * s)
                .map(|i| {
                    let (x, y) = ((i % s) as f32 * 256.0 / s as f32, (i / s) as f32 * 256.0 / s as f32);
                    let v = tex(x - 3.0 * f as f32, y).powf(2.2);
                    [v, v * 0.8, v * 0.6, 1.0]
                })
                .collect();
            let seen = m.step(&mut p, &prepare(&px, s, s, s).unwrap()).unwrap();
            for (k, start) in [[0.3f32, 0.4f32], [0.6, 0.55]].iter().enumerate() {
                let want = [start[0] + f as f32 * shift / s as f32, start[1]];
                // in pixels of the 256 picture, whatever the model
                let d = ((seen[k].pos[0] - want[0]).powi(2) + (seen[k].pos[1] - want[1]).powi(2)).sqrt() * 256.0;
                assert!(seen[k].visible && d < 2.0, "frame {f} point {k}: {:?}, {want:?} expected ({d:.2} px)", seen[k]);
            }
        }
    }
}
