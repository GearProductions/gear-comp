//! One frame of a Matte object computed: the model's answer for the frame's clicks, or for the
//! object followed from the frame before, turned into the stored matte and what its edge
//! refinement needs. Gear Comp's window (the Matte panel's thread) and what runs without a
//! window (agent tools, gear-comp) both go through `compute`, so the same input gives the
//! same `.gcmatte` files either way.
//!
//! The model sits behind `Segmenter`: `ModelSegmenter` is the real one (one model loaded at a
//! time, one memory per object), `DiscSegmenter` a stand-in that needs no model (tests).

use crate::{find_model, image, Model, Prepared, Tracker, LOW};
use anyhow::{bail, Result};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// An object of a Matte node: the node's uid and the object's id.
pub type Oid = (u64, u32);

/// A frame of the node's input (y down): width, height and pixels (linear rgba).
pub type Frame = (usize, usize, Arc<Vec<[f32; 4]>>);

/// What the model is asked on a frame.
#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    /// The frame's clicks, in order (frame pixels at the size it was read, y down; 1 the object,
    /// 0 not it): the frame becomes a key.
    Click(Vec<[f32; 3]>),
    /// The object followed from the frame before (after, with `reverse`).
    Follow { reverse: bool },
}

/// One frame of one object to compute.
pub struct Job {
    pub oid: Oid,
    /// The model's name (`MODELS`).
    pub model: String,
    /// The shot's length (how far back the memory looks).
    pub frames: usize,
    pub frame: i32,
    pub op: Op,
    pub img: Frame,
    /// The object against the sky (adam_engine's MatteObject::sky).
    pub sky: bool,
    /// The object or one of its parts (MatteObject::part).
    pub part: u32,
}

/// The model's answer for a frame.
pub struct Answer {
    /// Mask logits, LOW × LOW over the squashed frame (> 0: the object).
    pub low: Vec<f32>,
    /// The object is on the frame.
    pub present: bool,
    /// Followed frames only (not a key): the quality the model predicts for its mask (0..1),
    /// negative when the object is lost.
    pub confidence: Option<f32>,
}

/// The segmentation model, or what stands for it.
pub trait Segmenter: Send {
    /// The answer for the job's frame, `img` being that frame prepared for the model.
    fn segment(&mut self, job: &Job, img: &Prepared) -> Result<Answer>;
    /// Frame `frame` is no longer a key of object `oid` (its clicks were removed).
    fn drop_key(&mut self, _oid: Oid, _model: &str, _frame: i32) {}
    /// Forgets what it remembers of object `object` of node `node` (all its objects with None).
    fn forget(&mut self, _node: u64, _object: Option<u32>) {}
    /// Lets the model go with what it remembers (it loads again at the next job).
    fn unload(&mut self) {}
    /// Loads model `model` ahead, so the first click answers sooner (errors show at that click).
    fn warm(&mut self, _model: &str) {}
}

/// A frame's matte (`w` × `h`, y down), the object present, the model's confidence (followed
/// frames) and what its edge refinement needs: the colour maps (grid `cw` × `ch`, CELL_VALUES
/// per cell; 0 × 0 for none) and the mixed zone (one per matte pixel; empty for none).
pub struct Computed {
    pub w: usize,
    pub h: usize,
    pub alpha: Vec<f32>,
    pub present: bool,
    pub confidence: Option<f32>,
    pub cw: usize,
    pub ch: usize,
    pub colours: Vec<f32>,
    pub mixed: Vec<f32>,
}

/// The colour maps and the mixed zone of a matte (`alpha`, mw × mh) from the frame's colours
/// at the matte's size (`lin`, rgb).
pub fn edge_maps(lin: &[f32], alpha: &[f32], mw: usize, mh: usize) -> (usize, usize, Vec<f32>, Vec<f32>) {
    let (cw, ch, colours) = image::colour_maps(lin, alpha, mw, mh);
    let mixed = image::mix_map(lin, mw, mh, cw, ch, &colours);
    (cw, ch, colours, mixed)
}

/// The matte of the job's frame.
pub fn compute(seg: &mut dyn Segmenter, mut j: Job) -> Result<Computed> {
    let (w, h) = (j.img.0, j.img.1);
    // the frame's pixels let go as soon as they are not needed (a 4K frame is 130 MB)
    let px = std::mem::take(&mut j.img.2);
    if w == 0 || h == 0 || px.len() != w * h {
        bail!("no image");
    }
    let t0 = Instant::now();
    let img = crate::prepare(&px, w, h);
    // the frame's own colours at the matte's size, for the edges' colour maps
    let lin: Vec<f32> = px.iter().flat_map(|c| [c[0], c[1], c[2]]).collect();
    drop(px);
    let lin = if (img.mw, img.mh) == (w, h) { lin } else { image::resize(&lin, 3, w, h, img.mw, img.mh) };
    let tp = t0.elapsed();
    let a = seg.segment(&j, &img)?;
    let ts = t0.elapsed();
    let matte = crate::matte_from_logits(&a.low, &img);
    // against the sky: split again by colour, then kept as it is (no colour maps: the edge
    // refinement would firm it up again)
    if j.sky {
        let view = image::view();
        let disp: Vec<f32> = lin.as_chunks::<3>().0.iter().flat_map(|c| image::display(view.as_deref(), [c[0], c[1], c[2], 1.0])).collect();
        if let Some(k) = crate::sky::key(&disp, &matte, img.mw, img.mh) {
            return Ok(Computed { w: img.mw, h: img.mh, alpha: k, present: a.present, confidence: a.confidence, cw: 0, ch: 0, colours: Vec::new(), mixed: Vec::new() });
        }
    }
    let (cw, ch, colours, mixed) = edge_maps(&lin, &matte, img.mw, img.mh);
    // GEAR_COMP_MATTE_DEBUG: each step's duration on the console
    if std::env::var_os("GEAR_COMP_MATTE_DEBUG").is_some() {
        eprintln!("matte: frame {} prepare {tp:?} model {:?} refine {:?}", j.frame, ts - tp, t0.elapsed() - ts);
    }
    Ok(Computed { w: img.mw, h: img.mh, alpha: matte, present: a.present, confidence: a.confidence, cw, ch, colours, mixed })
}

/// What the model says when it is not found (`name`, the data folder looked in).
pub type MissingText = Box<dyn Fn(&str, &Path) -> String + Send>;

/// The model: one loaded at a time (the one the last job named), one memory per object and model.
pub struct ModelSegmenter {
    model: Option<Model>,
    trackers: HashMap<(Oid, String), Tracker>,
    data_dir: PathBuf,
    missing: MissingText,
}

impl ModelSegmenter {
    /// The model looked for as `find_model` does, with `data_dir` the user's data folder.
    pub fn new(data_dir: PathBuf) -> ModelSegmenter {
        let missing: MissingText = Box::new(|name, data| format!("Matte model “{name}” not installed (folder models/matte/{name} beside the program or in {})", data.display()));
        ModelSegmenter { model: None, trackers: HashMap::new(), data_dir, missing }
    }

    /// The text of the error when the model is not found (the window's, in the user's language).
    pub fn with_missing_text(mut self, missing: MissingText) -> ModelSegmenter {
        self.missing = missing;
        self
    }

    /// The model `name`, loaded when it is not the one in memory. Never downloads it.
    pub fn load(&mut self, name: &str) -> Result<&mut Model> {
        if self.model.as_ref().is_none_or(|m| !m.dir.ends_with(name)) {
            self.model = None;
            // without the add-on the files would be of no use: it is named first
            if crate::no_runtime().is_some() {
                return Err(crate::no_runtime_error("the Matte model", crate::helper::MATTE));
            }
            let Some(dir) = find_model(name, &self.data_dir) else {
                bail!("{}", (self.missing)(name, &self.data_dir));
            };
            self.model = Some(Model::load(&dir)?);
        }
        Ok(self.model.as_mut().expect("model loaded"))
    }
}

impl Segmenter for ModelSegmenter {
    fn segment(&mut self, j: &Job, img: &Prepared) -> Result<Answer> {
        self.load(&j.model)?;
        let m = self.model.as_mut().expect("model loaded");
        let f = m.encode(img)?;
        let tr = self.trackers.entry((j.oid, j.model.clone())).or_insert_with(|| Tracker::new(j.frames));
        tr.frames = j.frames.max(1);
        tr.pick = match j.part {
            0 => None,
            p => Some(3 - p.min(2) as usize),
        };
        let (o, followed) = match &j.op {
            Op::Click(points) => (tr.click(m, j.frame, img, &f, points)?, false),
            Op::Follow { reverse } => (tr.follow(m, j.frame, &f, *reverse)?, !tr.has_key(j.frame)),
        };
        // the object lost counts below any confidence
        let confidence = followed.then_some(if o.present { o.iou.clamp(0.0, 1.0) } else { -1.0 });
        Ok(Answer { low: o.low, present: o.present, confidence })
    }

    fn drop_key(&mut self, oid: Oid, model: &str, frame: i32) {
        if let Some(tr) = self.trackers.get_mut(&(oid, model.to_string())) {
            tr.drop_key(frame);
        }
    }

    fn forget(&mut self, node: u64, object: Option<u32>) {
        self.trackers.retain(|k, _| k.0 .0 != node || object.is_some_and(|o| k.0 .1 != o));
    }

    fn unload(&mut self) {
        self.trackers.clear();
        self.model = None;
    }

    fn warm(&mut self, model: &str) {
        if let Ok(m) = self.load(model) {
            let _ = m.warm();
        }
    }
}

/// A stand-in for the model that needs none (tests): the object is a disc around the mean of a
/// key frame's positive clicks, its radius a share of the frame's short side; a followed frame
/// takes the disc of the nearest key frame before it (after it, following backwards).
pub struct DiscSegmenter {
    /// Radius, as a share of the frame's short side.
    pub radius: f32,
    /// Each object's key frames: the disc's centre (share of the frame's width and height).
    keys: HashMap<Oid, BTreeMap<i32, Option<[f32; 2]>>>,
}

impl Default for DiscSegmenter {
    fn default() -> Self {
        DiscSegmenter { radius: 0.15, keys: HashMap::new() }
    }
}

/// The stand-in's logits: a disc of `radius` (share of the short side) around `centre`.
fn disc(radius: f32, centre: Option<[f32; 2]>, img: &Prepared) -> Vec<f32> {
    let Some([cu, cv]) = centre else { return vec![-20.0; LOW * LOW] };
    let (w, h) = (img.w as f32, img.h as f32);
    let r = radius * w.min(h);
    // signed distance to the edge in frame pixels, steep: a hard edge once brought up
    (0..LOW * LOW)
        .map(|i| {
            let (u, v) = (((i % LOW) as f32 + 0.5) / LOW as f32, ((i / LOW) as f32 + 0.5) / LOW as f32);
            let d = (((u - cu) * w).powi(2) + ((v - cv) * h).powi(2)).sqrt();
            ((r - d) / (0.05 * r).max(1e-3)).clamp(-20.0, 20.0)
        })
        .collect()
}

impl Segmenter for DiscSegmenter {
    fn segment(&mut self, j: &Job, img: &Prepared) -> Result<Answer> {
        let radius = self.radius;
        let keys = self.keys.entry(j.oid).or_default();
        let (centre, followed) = match &j.op {
            Op::Click(points) => {
                let pos: Vec<&[f32; 3]> = points.iter().filter(|p| p[2] > 0.5).collect();
                let centre = (!pos.is_empty()).then(|| {
                    let n = pos.len() as f32;
                    [pos.iter().map(|p| p[0]).sum::<f32>() / n / img.w as f32, pos.iter().map(|p| p[1]).sum::<f32>() / n / img.h as f32]
                });
                keys.insert(j.frame, centre);
                (centre, false)
            }
            Op::Follow { reverse } => {
                let key = match keys.get(&j.frame) {
                    Some(c) => return Ok(Answer { low: disc(radius, *c, img), present: c.is_some(), confidence: None }),
                    None if *reverse => keys.range(j.frame..).next().or_else(|| keys.iter().next_back()),
                    None => keys.range(..j.frame).next_back().or_else(|| keys.iter().next()),
                };
                (key.and_then(|(_, c)| *c), true)
            }
        };
        let confidence = followed.then_some(if centre.is_some() { 1.0 } else { -1.0 });
        Ok(Answer { low: disc(radius, centre, img), present: centre.is_some(), confidence })
    }

    fn drop_key(&mut self, oid: Oid, _model: &str, frame: i32) {
        if let Some(k) = self.keys.get_mut(&oid) {
            k.remove(&frame);
        }
    }

    fn forget(&mut self, node: u64, object: Option<u32>) {
        self.keys.retain(|k, _| k.0 != node || object.is_some_and(|o| k.1 != o));
    }

    fn unload(&mut self) {
        self.keys.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(w: usize, h: usize) -> Frame {
        (w, h, Arc::new((0..w * h).map(|i| [(i % w) as f32 / w as f32, 0.2, 0.3, 1.0]).collect()))
    }

    fn job(oid: Oid, frame_no: i32, op: Op, img: Frame) -> Job {
        Job { oid, model: "small".into(), frames: 5, frame: frame_no, op, img, sky: false, part: 0 }
    }

    /// The stand-in's matte is the disc around the click, on the key frame and on the frames
    /// followed from it; the same job gives the same matte (byte for byte).
    #[test]
    fn the_stand_in_follows_its_disc() {
        let mut s = DiscSegmenter::default();
        let (w, h) = (160, 90);
        let c = compute(&mut s, job((1, 0), 3, Op::Click(vec![[40.0, 45.0, 1.0], [300.0, 300.0, 0.0]]), frame(w, h))).unwrap();
        assert_eq!((c.w, c.h, c.confidence, c.present), (w, h, None, true));
        assert!(c.alpha[45 * w + 40] > 0.9 && c.alpha[45 * w + 120] < 0.1);
        assert!(c.cw > 0 && c.mixed.len() == w * h);
        let f = compute(&mut s, job((1, 0), 4, Op::Follow { reverse: false }, frame(w, h))).unwrap();
        assert_eq!(f.confidence, Some(1.0));
        assert_eq!(f.alpha, c.alpha);
        let again = compute(&mut DiscSegmenter::default(), job((1, 0), 3, Op::Click(vec![[40.0, 45.0, 1.0], [300.0, 300.0, 0.0]]), frame(w, h))).unwrap();
        assert_eq!((again.alpha, again.colours, again.mixed), (c.alpha, c.colours, c.mixed));
        // another object knows nothing of it
        let lost = compute(&mut s, job((1, 1), 4, Op::Follow { reverse: false }, frame(w, h))).unwrap();
        assert_eq!((lost.present, lost.confidence), (false, Some(-1.0)));
        s.forget(1, None);
        assert!(!compute(&mut s, job((1, 0), 4, Op::Follow { reverse: false }, frame(w, h))).unwrap().present);
    }

    #[test]
    fn an_empty_frame_is_refused() {
        let mut s = DiscSegmenter::default();
        let e = compute(&mut s, job((1, 0), 0, Op::Follow { reverse: false }, (0, 0, Arc::new(Vec::new())))).err().unwrap();
        assert_eq!(e.to_string(), "no image");
    }

    /// Without the add-on the error names it; with it but without the model's files, the folders
    /// looked in. Nothing is fetched and no program is started.
    #[test]
    fn a_missing_model_says_where_it_was_looked_for() {
        let dir = std::env::temp_dir().join(format!("gc_no_model_{}", std::process::id()));
        let mut s = ModelSegmenter::new(dir.clone());
        if crate::no_runtime().is_some() {
            let e = s.load("base_plus").err().unwrap().to_string();
            assert!(e.contains("gear.ai-models"), "{e}");
            crate::helper::set_helper(crate::helper::MATTE, Some(crate::helper::Program { path: "none".into(), args: Vec::new(), app: String::new() }));
        }
        let e = s.load("base_plus").err().unwrap().to_string();
        assert!(e.contains("not installed") && e.contains(&dir.display().to_string()), "{e}");
        assert!(!dir.exists());
        let mut t = ModelSegmenter::new(dir).with_missing_text(Box::new(|name, _| format!("no {name}")));
        assert_eq!(t.load("small").err().unwrap().to_string(), "no small");
    }
}
