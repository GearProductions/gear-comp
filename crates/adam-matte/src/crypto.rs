//! The Auto Cryptomatte's model: SAM 3.1 (Meta, SAM License) fine-tuned on Gear Render shots by
//! the Crypto IA project, which finds every sky, tree, house or person of a frame from a list of
//! prompts; the masks found are put together as the objects (and parts) of a Cryptomatte.
//!
//! The model is a folder (`models/aicrypto/<version>`), its files exported by
//! github.com/wkentaro/sam3-onnx and run by ONNX Runtime on the graphics card (DirectML):
//! - image_encoder.onnx: the frame's features (once per frame);
//! - decoder.onnx: the masks a prompt names, from the features and the prompt's text features;
//! - text.bin: the text features of each prompt, computed once (tools/aicrypto/text_features.py),
//!   so no text encoder ships.
//!
//! The objects follow the rules of the Crypto IA project's photo_vers_crypto.py: one instance
//! per detection (`/tree_1`, `/tree_2`…, but one `/sky`), the same thing seen by two prompts kept
//! once (the surer), the smaller object in front, the parts of an object under it
//! (`/tree_1/leaves`) and always a `rest` leaf, so `/tree_1/*` picks the whole tree; then the
//! fallback prompts (vegetation, water…) only where no object is; last, the shape prompts
//! ("foreground object", "thing"…), whose finds are named `/object_1`, `/object_2`…: what the
//! named prompts miss (fruit on a table, any still life) is still cut along its shapes.

use crate::image::{resize, upsample};
use anyhow::{bail, Result};
use std::path::{Path, PathBuf};

/// Side of the square picture the model looks at.
pub const SIDE: usize = 1008;
/// Side of the masks it answers.
pub const MASK: usize = 288;
/// Long side of the grid the objects are put together on (the masks are 288 pixels: finer
/// would only cost memory; the Cryptomatte is then written at the plate's size).
pub const WORK_LONG: usize = 1024;
/// Two detections of one prompt overlapping more than this are one (mask IoU; the model's own
/// answers hold such doubles, which photo_vers_crypto.py's processor removed).
const NMS_IOU: f32 = 0.7;
/// Two objects of different prompts overlapping more than this are one: the surer is kept.
const SAME_IOU: f32 = 0.5;
/// Prompts per decoder call: more fill the graphics card's memory (4 take 0.18 s on a 4090,
/// 5 take 7 s).
const BATCH: usize = 4;

/// What a model folder holds.
pub const FILES: [&str; 3] = ["image_encoder.onnx", "decoder.onnx", "text.bin"];
/// The HD edges' models, optional (crate::hd): the click decoder (the encoder then also gives
/// the click features) and the matting model.
pub const HD_FILES: [&str; 2] = ["point_decoder.onnx", "matting.onnx"];

/// Folders where the models are looked for: beside the program, then the user's data folder.
pub fn model_roots(data_dir: &Path) -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Some(d) = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)) {
        v.push(d.join("models").join("aicrypto"));
    }
    v.push(data_dir.join("models").join("aicrypto"));
    v
}

/// Whether `dir` holds a whole model.
pub fn is_model(dir: &Path) -> bool {
    FILES.iter().all(|f| dir.join(f).is_file())
}

/// The models found (folder name, folder), newest name last; a model can also be any folder
/// given by its path.
pub fn models(data_dir: &Path) -> Vec<(String, PathBuf)> {
    let mut v: Vec<(String, PathBuf)> = Vec::new();
    for root in model_roots(data_dir) {
        let Ok(rd) = std::fs::read_dir(&root) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().into_owned();
            if is_model(&p) && !v.iter().any(|(n, _)| *n == name) {
                v.push((name, p));
            }
        }
    }
    v.sort();
    v
}

/// The model named `name` (a folder name under the roots, or a folder path); empty: the newest.
pub fn find_model(name: &str, data_dir: &Path) -> Option<PathBuf> {
    let p = Path::new(name);
    if !name.is_empty() && p.is_absolute() {
        return is_model(p).then(|| p.to_path_buf());
    }
    let all = models(data_dir);
    if name.is_empty() {
        return all.last().map(|(_, d)| d.clone());
    }
    all.into_iter().find(|(n, _)| n == name).map(|(_, d)| d)
}

/// A prompt's text features: the attention mask (32 tokens) and the features [32, 256].
pub(crate) struct Prompt {
    pub(crate) name: String,
    pub(crate) mask: Vec<bool>,
    pub(crate) features: Vec<f32>,
}

fn read_text(path: &Path) -> Result<Vec<Prompt>> {
    let b = std::fs::read(path)?;
    if b.len() < 12 || &b[..8] != b"GCTXT1\0\0" {
        bail!("{}: not a text features file", path.display());
    }
    let u32_at = |i: usize| -> Result<u32> { b.get(i..i + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]])).ok_or_else(|| anyhow::anyhow!("text.bin: cut short")) };
    let n = u32_at(8)? as usize;
    let mut at = 12;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let len = u32_at(at)? as usize;
        at += 4;
        let end = at + len + 32 + 32 * 256 * 4;
        if end > b.len() {
            bail!("text.bin: cut short");
        }
        let name = String::from_utf8_lossy(&b[at..at + len]).into_owned();
        at += len;
        let mask = b[at..at + 32].iter().map(|&v| v != 0).collect();
        at += 32;
        let features = b[at..end].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        at = end;
        out.push(Prompt { name, mask, features });
    }
    Ok(out)
}

/// One thing a prompt found: the model's score and its mask (MASK², probability).
pub struct Detection {
    pub score: f32,
    pub mask: Vec<f32>,
}

/// The model in this process, with ONNX Runtime.
#[cfg(all(windows, feature = "onnx"))]
pub(crate) mod local {
    use super::*;
    use ort::execution_providers::DirectMLExecutionProvider;
    use ort::session::builder::GraphOptimizationLevel;
    use ort::session::Session;
    use ort::value::Tensor;

    pub struct Net {
        enc: Session,
        dec: Session,
        /// The HD edges' click decoder and matting model, when the model has them.
        hd: Option<(Session, Session)>,
    }

    /// A frame's features, kept as the decoder takes them (one copy for all the prompts).
    pub struct Feats {
        fpn: [Tensor<f32>; 3],
        pos: Tensor<f32>,
    }

    /// On the graphics card (`gpu`), else (asked, or DirectML missing or refusing the model) on
    /// the processor.
    fn session(dir: &Path, f: &str, gpu_ok: bool) -> Result<Session> {
        let cpu = || -> Result<Session> { Ok(Session::builder()?.with_optimization_level(GraphOptimizationLevel::Level3)?.commit_from_file(dir.join(f))?) };
        // GEAR_COMP_AICRYPTO_CPU: on the processor whatever the card has (tests, timings)
        if !gpu_ok || std::env::var_os("GEAR_COMP_AICRYPTO_CPU").is_some() {
            return cpu();
        }
        let gpu = || -> Result<Session> {
            Ok(Session::builder()?
                .with_optimization_level(GraphOptimizationLevel::Level3)?
                .with_execution_providers([DirectMLExecutionProvider::default().build().error_on_failure()])?
                .commit_from_file(dir.join(f))?)
        };
        gpu().or_else(|e| {
            eprintln!("Auto Cryptomatte: {f} on the processor (graphics card: {e})");
            cpu()
        })
    }

    /// An output by name, as f32 with its shape; an export with other names or types is an error,
    /// not a crash.
    fn output<'a>(o: &'a ort::session::SessionOutputs, name: &str) -> Result<(Vec<usize>, &'a [f32])> {
        let v = o.get(name).ok_or_else(|| anyhow::anyhow!("the model has no output « {name} » (another export?)"))?;
        let (shape, data) = v.try_extract_tensor::<f32>()?;
        Ok((shape.iter().map(|&d| d.max(0) as usize).collect(), data))
    }

    impl Net {
        pub fn load(dir: &Path, gpu: bool) -> Result<Net> {
            let enc = session(dir, "image_encoder.onnx", gpu)?;
            let clic = enc.outputs.iter().any(|o| o.name == "image_embeddings");
            let hd = if clic && HD_FILES.iter().all(|f| dir.join(f).is_file()) { Some((session(dir, HD_FILES[0], gpu)?, session(dir, HD_FILES[1], gpu)?)) } else { None };
            Ok(Net { enc, dec: session(dir, "decoder.onnx", gpu)?, hd })
        }

        pub fn has_hd(&self) -> bool {
            self.hd.is_some()
        }

        /// The click features of a SIDE² picture (planar RGB bytes): image embeddings [256, 72²],
        /// high res features 1 [32, 288²] and 2 [64, 144²].
        pub fn encode_clic(&mut self, img: Vec<u8>) -> Result<[Vec<f32>; 3]> {
            let o = self.enc.run(ort::inputs!["image" => Tensor::from_array(([3usize, SIDE, SIDE], img))?])?;
            let t = |name: &str| -> Result<Vec<f32>> { Ok(output(&o, name)?.1.to_vec()) };
            Ok([t("image_embeddings")?, t("high_res_features1")?, t("high_res_features2")?])
        }

        /// The click decoder: the best of its masks (logits, MASK²) for some points (SIDE
        /// coordinates, label 1 inside, 0 outside) and a mask hint (logits, MASK²).
        pub fn decode_clic(&mut self, f: &[Vec<f32>; 3], points: &[[f32; 2]], labels: &[f32], hint: Vec<f32>) -> Result<Vec<f32>> {
            let Some((dec, _)) = self.hd.as_mut() else { bail!("the model has no HD edges") };
            let n = points.len();
            let o = dec.run(ort::inputs![
                "image_embeddings" => Tensor::from_array(([1usize, 256, 72, 72], f[0].clone()))?,
                "high_res_features1" => Tensor::from_array(([1usize, 32, MASK, MASK], f[1].clone()))?,
                "high_res_features2" => Tensor::from_array(([1usize, 64, MASK / 2, MASK / 2], f[2].clone()))?,
                "point_coords" => Tensor::from_array(([1usize, n, 2], points.iter().flatten().copied().collect::<Vec<f32>>()))?,
                "point_labels" => Tensor::from_array(([1usize, n], labels.to_vec()))?,
                "mask_input" => Tensor::from_array(([1usize, 1, MASK, MASK], hint))?,
                "has_mask_input" => Tensor::from_array(([1usize], vec![1f32]))?,
            ])?;
            let (_, iou) = output(&o, "iou_predictions")?;
            let (shape, masks) = output(&o, "low_res_masks")?;
            let k = iou.len();
            if k == 0 || masks.len() != k * MASK * MASK {
                bail!("the click decoder answers in another shape (masks {shape:?}, {k} scores)");
            }
            let best = (0..k).max_by(|&a, &b| iou[a].total_cmp(&iou[b])).unwrap_or(0);
            Ok(masks[best * MASK * MASK..(best + 1) * MASK * MASK].iter().map(|v| if v.is_finite() { *v } else { -10.0 }).collect())
        }

        /// The matting model on one square of crate::hd::MATTE_TILE²: `x` planar [4, side²] (RGB
        /// as (v - 0.5) / 0.5, then the trimap 0 / 0.5 / 1); the alpha, side².
        pub fn matte(&mut self, x: Vec<f32>) -> Result<Vec<f32>> {
            let Some((_, mat)) = self.hd.as_mut() else { bail!("the model has no HD edges") };
            let side = crate::hd::MATTE_TILE;
            let o = mat.run(ort::inputs!["pixel_values" => Tensor::from_array(([1usize, 4, side, side], x))?])?;
            let (_, a) = output(&o, "alphas")?;
            if a.len() != side * side {
                bail!("the matting model answers in another shape");
            }
            Ok(a.iter().map(|v| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }).collect())
        }

        /// `img`: the SIDE² picture, planar RGB bytes.
        pub fn encode(&mut self, img: Vec<u8>) -> Result<Feats> {
            let o = self.enc.run(ort::inputs!["image" => Tensor::from_array(([3usize, SIDE, SIDE], img))?])?;
            let t = |name: &str| -> Result<Tensor<f32>> {
                let (shape, data) = output(&o, name)?;
                Ok(Tensor::from_array((shape, data.to_vec()))?)
            };
            Ok(Feats { fpn: [t("backbone_fpn_0")?, t("backbone_fpn_1")?, t("backbone_fpn_2")?], pos: t("vision_pos_enc_2")? })
        }

        /// What a batch of prompts finds (scores at least `threshold`): (prompt's index in the
        /// batch, score, mask MASK²).
        pub fn decode(&mut self, f: &Feats, ps: &[&Prompt], threshold: f32) -> Result<Vec<(usize, f32, Vec<f32>)>> {
            let n = ps.len();
            let mask: Vec<bool> = ps.iter().flat_map(|p| p.mask.iter().copied()).collect();
            // [32, N, 256]: token-major, the prompts side by side
            let mut feats = vec![0f32; 32 * n * 256];
            for (k, p) in ps.iter().enumerate() {
                for t in 0..32 {
                    feats[(t * n + k) * 256..(t * n + k + 1) * 256].copy_from_slice(&p.features[t * 256..(t + 1) * 256]);
                }
            }
            let o = self.dec.run(ort::inputs![
                "backbone_fpn_0" => &f.fpn[0],
                "backbone_fpn_1" => &f.fpn[1],
                "backbone_fpn_2" => &f.fpn[2],
                "vision_pos_enc_2" => &f.pos,
                "language_mask" => Tensor::from_array(([n, 32usize], mask))?,
                "language_features" => Tensor::from_array(([32usize, n, 256], feats))?,
                "score_threshold" => Tensor::from_array((Vec::<usize>::new(), vec![threshold]))?,
            ])?;
            let (_, scores) = output(&o, "scores")?;
            let (mshape, masks) = output(&o, "masks")?;
            let index = o.get("prompt_index").ok_or_else(|| anyhow::anyhow!("the model has no output « prompt_index » (another export?)"))?.try_extract_tensor::<i64>()?.1;
            let k = scores.len();
            if index.len() != k || masks.len() != k * MASK * MASK || mshape.iter().rev().take(2).any(|&d| d != MASK) {
                bail!("the model's decoder answers in another shape (masks {mshape:?}, {k} scores)");
            }
            Ok((0..k)
                .filter(|&i| (0..n as i64).contains(&index[i]) && scores[i].is_finite())
                // a NaN in a mask is nothing there, not everything
                .map(|i| (index[i] as usize, scores[i], masks[i * MASK * MASK..(i + 1) * MASK * MASK].iter().map(|v| if v.is_finite() { *v } else { 0.0 }).collect()))
                .collect())
        }
    }
}

/// The model in a helper program (`crate::helper`): the same functions, each one call. A
/// frame's features stay in the helper (they are what the decoder takes, on the graphics card's
/// side); so do the click features last made, which every click of a square uses again.
pub(crate) mod remote {
    use super::*;
    use crate::helper::{bits, Conn, Kept, Program};
    use serde_json::json;

    pub struct Net {
        pub(crate) conn: Conn,
        hd: bool,
        /// The click features the helper holds, and what tells them from others.
        clic: Option<(Kept, [usize; 5])>,
    }

    /// Tells one set of click features from another without reading all of it: where it is,
    /// its sizes and one value in 4096.
    fn mark(f: &[Vec<f32>; 3]) -> [usize; 5] {
        let sample = f.iter().flat_map(|v| v.iter().step_by(4096)).fold(0u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x100_0000_01b3));
        [f[0].as_ptr() as usize, f[0].len(), f[1].len(), f[2].len(), sample as usize]
    }

    impl Net {
        pub fn load(program: Program, dir: &Path, gpu: bool) -> Result<Net> {
            let mut conn = Conn::new(program, "the masks add-on", "crypto.release");
            let a = conn.load("crypto.load", json!({ "dir": dir, "gpu": gpu }))?;
            Ok(Net { conn, hd: a["has_hd"].as_bool().unwrap_or(false), clic: None })
        }

        pub fn has_hd(&self) -> bool {
            self.hd
        }

        pub fn encode(&mut self, img: Vec<u8>) -> Result<Kept> {
            self.conn.ready()?;
            let image = self.conn.put_u8(&[3, SIDE, SIDE], &img)?;
            let a = self.conn.call("crypto.encode", json!({ "image": image }))?;
            self.conn.kept(&a, "feats")
        }

        pub fn decode(&mut self, f: &Kept, ps: &[&Prompt], threshold: f32) -> Result<Vec<(usize, f32, Vec<f32>)>> {
            let feats = self.conn.handle(f)?;
            self.conn.ready()?;
            let n = ps.len();
            let mask: Vec<u8> = ps.iter().flat_map(|p| p.mask.iter().map(|&m| m as u8)).collect();
            let features: Vec<f32> = ps.iter().flat_map(|p| p.features.iter().copied()).collect();
            let params = json!({
                "feats": feats,
                "mask": self.conn.put_u8(&[n, 32], &mask)?,
                "features": self.conn.put_f32(&[n, 32, 256], &features)?,
                "threshold": bits(threshold),
            });
            let a = self.conn.call("crypto.decode", params)?;
            let (index, scores, masks) = (self.conn.take_u32(&a, "index")?, self.conn.take_f32(&a, "scores")?, self.conn.take_f32(&a, "masks")?);
            if scores.len() != index.len() || masks.len() != index.len() * MASK * MASK {
                bail!("the masks add-on's program answers in another shape ({} finds, {} mask values)", index.len(), masks.len());
            }
            Ok(index.iter().zip(scores).zip(masks.chunks_exact(MASK * MASK)).map(|((&i, s), m)| (i as usize, s, m.to_vec())).collect())
        }

        pub fn encode_clic(&mut self, img: Vec<u8>) -> Result<[Vec<f32>; 3]> {
            self.conn.ready()?;
            self.clic = None;
            let image = self.conn.put_u8(&[3, SIDE, SIDE], &img)?;
            let a = self.conn.call("crypto.encode_clic", json!({ "image": image }))?;
            let f = [self.conn.take_f32(&a, "f0")?, self.conn.take_f32(&a, "f1")?, self.conn.take_f32(&a, "f2")?];
            self.clic = Some((self.conn.kept(&a, "clic")?, mark(&f)));
            Ok(f)
        }

        pub fn decode_clic(&mut self, f: &[Vec<f32>; 3], points: &[[f32; 2]], labels: &[f32], hint: Vec<f32>) -> Result<Vec<f32>> {
            self.conn.ready()?;
            // the features the helper made last and still holds are named, not sent again
            let held = self.clic.as_ref().filter(|(_, m)| *m == mark(f)).and_then(|(k, _)| self.conn.handle(k).ok());
            let n = points.len();
            let flat: Vec<f32> = points.iter().flatten().copied().collect();
            let mut params = json!({
                "points": self.conn.put_f32(&[1, n, 2], &flat)?,
                "labels": self.conn.put_f32(&[1, n], labels)?,
                "hint": self.conn.put_f32(&[1, 1, MASK, MASK], &hint)?,
            });
            match held {
                Some(h) => params["clic"] = json!(h),
                None => {
                    params["f0"] = self.conn.put_f32(&[1, 256, 72, 72], &f[0])?;
                    params["f1"] = self.conn.put_f32(&[1, 32, MASK, MASK], &f[1])?;
                    params["f2"] = self.conn.put_f32(&[1, 64, MASK / 2, MASK / 2], &f[2])?;
                }
            }
            let a = self.conn.call("crypto.decode_clic", params)?;
            self.conn.take_f32(&a, "mask")
        }

        pub fn matte(&mut self, x: Vec<f32>) -> Result<Vec<f32>> {
            self.conn.ready()?;
            let side = crate::hd::MATTE_TILE;
            let params = json!({ "x": self.conn.put_f32(&[1, 4, side, side], &x)? });
            let a = self.conn.call("crypto.matte", params)?;
            self.conn.take_f32(&a, "alpha")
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

    /// A frame's features: the decoder's tensors here, or what the helper keeps.
    pub enum Feats {
        #[cfg(all(windows, feature = "onnx"))]
        Local(local::Feats),
        Remote(crate::helper::Kept),
    }

    macro_rules! each {
        ($self:ident, $n:ident => $e:expr) => {
            match $self {
                #[cfg(all(windows, feature = "onnx"))]
                Net::Local($n) => $e,
                Net::Remote($n) => $e,
            }
        };
    }

    impl Net {
        pub fn load(dir: &Path, gpu: bool) -> Result<Net> {
            if let Some(program) = crate::helper::helper(crate::helper::CRYPTO) {
                return Ok(Net::Remote(remote::Net::load(program, dir, gpu)?));
            }
            #[cfg(all(windows, feature = "onnx"))]
            { Ok(Net::Local(local::Net::load(dir, gpu)?)) }
            #[cfg(not(all(windows, feature = "onnx")))]
            { Err(crate::no_runtime_error("the Auto Cryptomatte model", crate::helper::CRYPTO)) }
        }
        pub fn encode(&mut self, img: Vec<u8>) -> Result<Feats> {
            Ok(match self {
                #[cfg(all(windows, feature = "onnx"))]
                Net::Local(n) => Feats::Local(n.encode(img)?),
                Net::Remote(n) => Feats::Remote(n.encode(img)?),
            })
        }
        pub fn decode(&mut self, f: &Feats, ps: &[&Prompt], threshold: f32) -> Result<Vec<(usize, f32, Vec<f32>)>> {
            match (self, f) {
                #[cfg(all(windows, feature = "onnx"))]
                (Net::Local(n), Feats::Local(f)) => n.decode(f, ps, threshold),
                (Net::Remote(n), Feats::Remote(f)) => n.decode(f, ps, threshold),
                #[cfg(all(windows, feature = "onnx"))]
                _ => bail!("these features were made by another model"),
            }
        }
        pub fn has_hd(&self) -> bool {
            each!(self, n => n.has_hd())
        }
        pub fn encode_clic(&mut self, img: Vec<u8>) -> Result<[Vec<f32>; 3]> {
            each!(self, n => n.encode_clic(img))
        }
        pub fn decode_clic(&mut self, f: &[Vec<f32>; 3], points: &[[f32; 2]], labels: &[f32], hint: Vec<f32>) -> Result<Vec<f32>> {
            each!(self, n => n.decode_clic(f, points, labels, hint))
        }
        pub fn matte(&mut self, x: Vec<f32>) -> Result<Vec<f32>> {
            each!(self, n => n.matte(x))
        }
    }
}

pub use net::Feats;

/// The loaded model.
pub struct Model {
    net: net::Net,
    prompts: Vec<Prompt>,
    pub dir: PathBuf,
}

/// Mask IoU of two masks (above 0.5).
fn iou(a: &[f32], b: &[f32]) -> f32 {
    let (mut i, mut u) = (0usize, 0usize);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (x > 0.5, y > 0.5);
        i += (x && y) as usize;
        u += (x || y) as usize;
    }
    if u == 0 {
        0.0
    } else {
        i as f32 / u as f32
    }
}

/// The graphics card memory the model takes on the card while it analyses a frame, with a
/// margin: 9.4 GB measured on a 4090 (DirectML) on one photo, but 11.2 and 13.0 GB on a RAW
/// photo with other prompt sets (the session log of a lost card, 19/11/2026). The window also
/// lends more of its tile pool while the model runs if the card fills all the same.
pub const GPU_BYTES: u64 = 14 << 30;

/// What the HD edges add while they run (the click decoder, the matting model and its squares):
/// 13.6 GB at the peak on an 8K photo with them, on a 4090 (DirectML, 20/11/2026), so 14 GB
/// left them no margin.
pub const HD_GPU_BYTES: u64 = 1 << 30;

/// The graphics card memory to make room for before a frame's analysis: `GPU_BYTES`, plus
/// `HD_GPU_BYTES` when its HD edges run.
pub fn gpu_bytes(hd: bool) -> u64 {
    GPU_BYTES + if hd { HD_GPU_BYTES } else { 0 }
}

impl Model {
    pub fn load(dir: &Path) -> Result<Model> {
        Self::load_on(dir, true)
    }

    /// `load`, on the graphics card (`gpu`, when it takes it) or on the processor. On the card the
    /// model holds up to `GPU_BYTES` while it runs.
    pub fn load_on(dir: &Path, gpu: bool) -> Result<Model> {
        let prompts = read_text(&dir.join("text.bin"))?;
        Ok(Model { net: net::Net::load(dir, gpu)?, prompts, dir: dir.to_path_buf() })
    }

    /// Whether the model has the HD edges (crate::hd): its click decoder and matting model.
    pub fn has_hd(&self) -> bool {
        self.net.has_hd()
    }

    /// A frame or a square of it (rgb 0..1 interleaved, w × h) as the model's picture.
    fn picture(disp: &[f32], w: usize, h: usize) -> Vec<u8> {
        let small = resize(disp, 3, w, h, SIDE, SIDE);
        let mut img = vec![0u8; 3 * SIDE * SIDE];
        for i in 0..SIDE * SIDE {
            for c in 0..3 {
                img[c * SIDE * SIDE + i] = (small[i * 3 + c].clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
        img
    }

    /// The click features of a square of the frame (rgb 0..1 interleaved, side²).
    pub fn encode_clic(&mut self, square: &[f32], side: usize) -> Result<[Vec<f32>; 3]> {
        self.net.encode_clic(Self::picture(square, side, side))
    }

    /// The click decoder (net::Net::decode_clic).
    pub fn decode_clic(&mut self, f: &[Vec<f32>; 3], points: &[[f32; 2]], labels: &[f32], hint: Vec<f32>) -> Result<Vec<f32>> {
        self.net.decode_clic(f, points, labels, hint)
    }

    /// The matting model (net::Net::matte).
    pub fn matte(&mut self, x: Vec<f32>) -> Result<Vec<f32>> {
        self.net.matte(x)
    }

    /// The prompts the model has text features for.
    pub fn prompts(&self) -> impl Iterator<Item = &str> {
        self.prompts.iter().map(|p| p.name.as_str())
    }

    /// The frame's features; `disp`: the frame in display colours (rgb 0..1 interleaved, row by
    /// row, y down).
    pub fn encode(&mut self, disp: &[f32], w: usize, h: usize) -> Result<Feats> {
        self.net.encode(Self::picture(disp, w, h))
    }

    /// What each prompt finds, surest first: scores at least `threshold`, one detection per
    /// thing. A prompt the model has no text features for is an error (another model's list).
    pub fn detect(&mut self, f: &Feats, prompts: &[String], threshold: f32, progress: &mut dyn FnMut(usize, usize)) -> Result<Vec<(String, Vec<Detection>)>> {
        let missing: Vec<&str> = prompts.iter().filter(|q| !self.prompts.iter().any(|p| p.name == **q)).map(String::as_str).collect();
        if !missing.is_empty() {
            bail!("the model has no text features for: {} (text.bin)", missing.join(", "));
        }
        let mut found: Vec<(String, Vec<(f32, Vec<f32>)>)> = prompts.iter().map(|p| (p.clone(), Vec::new())).collect();
        for (c, chunk) in prompts.chunks(BATCH).enumerate() {
            let ps: Vec<&Prompt> = chunk.iter().map(|q| self.prompts.iter().find(|p| p.name == *q).expect("checked")).collect();
            for (k, score, mask) in self.net.decode(f, &ps, threshold)? {
                if score >= threshold {
                    found[c * BATCH + k].1.push((score, mask));
                }
            }
            progress(c * BATCH + chunk.len(), prompts.len());
        }
        Ok(found
            .into_iter()
            .map(|(p, mut all)| {
                all.sort_by(|a, b| b.0.total_cmp(&a.0));
                let mut kept: Vec<Detection> = Vec::new();
                for (score, mask) in all {
                    if kept.iter().all(|k| iou(&k.mask, &mask) <= NMS_IOU) {
                        kept.push(Detection { score, mask });
                    }
                }
                (p, kept)
            })
            .collect())
    }
}

/// What the Auto Cryptomatte looks for, and how it names what it finds.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// The objects, one instance per detection (but `UNIQUE`'s, merged).
    pub objects: Vec<String>,
    /// The parts looked for inside an object of a class ("tree" → "leaves", "trunk").
    pub parts: Vec<(String, Vec<String>)>,
    /// Looked for after the objects, only where none is (vegetation, water…).
    pub fallback: Vec<String>,
    /// Looked for last, only where nothing is: prompts naming no class ("thing"), each find an
    /// `/object_N`, so every shape is cut, named or not.
    pub shapes: Vec<String>,
    /// Lowest score kept.
    pub threshold: f32,
    /// Names in English (`/tree_1/leaves`) rather than French (`/arbre_1/feuilles`).
    pub english: bool,
}

impl Default for Settings {
    fn default() -> Self {
        let words = |s: &str| s.split_whitespace().map(String::from).collect::<Vec<_>>();
        Settings {
            objects: words("sky ground tree bush plant car house building person boat bench fence rock sign pole animal road mountain"),
            parts: vec![("tree".into(), words("leaves trunk")), ("bush".into(), words("leaves stems trunk")), ("house".into(), words("windows roof walls")), ("building".into(), words("windows walls"))],
            fallback: words("vegetation water wall"),
            shapes: SHAPES.iter().map(|s| s.to_string()).collect(),
            threshold: 0.5,
            english: true,
        }
    }
}

impl Settings {
    /// Every prompt the analysis runs.
    pub fn prompts(&self) -> Vec<String> {
        let mut v: Vec<String> = self.objects.iter().chain(&self.fallback).chain(&self.shapes).cloned().collect();
        for (o, ps) in &self.parts {
            v.extend(ps.iter().map(|p| format!("{o} {p}")));
        }
        v
    }

    fn name(&self, word: &str) -> String {
        if self.english {
            return word.to_string();
        }
        FRENCH.iter().find(|(e, _)| *e == word).map_or_else(|| word.to_string(), |(_, f)| f.to_string())
    }
}

/// The default shape prompts: they name no class, so they find shapes the classes miss (measured
/// on a still life of fruit: "foreground object" 7 shapes at 0.86, "surface" the table at 0.93).
const SHAPES: [&str; 3] = ["foreground object", "thing", "surface"];

/// Classes with one instance per frame: their detections are merged.
const UNIQUE: [&str; 5] = ["sky", "ground", "water", "vegetation", "road"];

/// The French names (photo_vers_crypto.py's), without accents as in its files.
const FRENCH: [(&str, &str); 30] = [
    ("sky", "ciel"), ("ground", "sol"), ("tree", "arbre"), ("bush", "buisson"), ("plant", "plante"), ("car", "voiture"),
    ("house", "maison"), ("building", "batiment"), ("person", "personne"), ("leaves", "feuilles"), ("trunk", "tronc"),
    ("stems", "tiges"), ("windows", "fenetres"), ("roof", "toit"), ("walls", "murs"), ("rest", "reste"),
    ("water", "eau"), ("fence", "cloture"), ("boat", "bateau"), ("bench", "banc"), ("road", "route"), ("rock", "rocher"),
    ("wall", "mur"), ("vegetation", "vegetation"), ("sign", "panneau"), ("pole", "poteau"), ("animal", "animal"),
    ("mountain", "montagne"), ("cloud", "nuage"), ("object", "objet"),
];

/// The objects of a frame: (name, coverage on the work grid), put together.
pub struct Analysis {
    /// The work grid (long side WORK_LONG at most, the frame's proportions).
    pub w: usize,
    pub h: usize,
    pub mattes: Vec<(String, Vec<f32>)>,
}

/// The work grid for a frame of w × h.
pub fn work_size(w: usize, h: usize) -> (usize, usize) {
    let s = (WORK_LONG as f32 / w.max(h) as f32).min(1.0);
    (((w as f32 * s).round() as usize).max(1), ((h as f32 * s).round() as usize).max(1))
}

/// Runs every prompt of `settings` on the frame (`disp`: display colours, rgb 0..1 interleaved,
/// row by row, y down) and puts the objects together. `progress(done, total)` after each prompt.
pub fn analyse(model: &mut Model, disp: &[f32], w: usize, h: usize, settings: &Settings, progress: &mut dyn FnMut(usize, usize)) -> Result<Analysis> {
    let feats = model.encode(disp, w, h)?;
    let found = model.detect(&feats, &settings.prompts(), settings.threshold, progress)?;
    Ok(assemble(&found, w, h, settings))
}

/// A probability as a coverage: firm at 0.5 with a short transition (photo_vers_crypto.py's).
fn soft(p: f32) -> f32 {
    ((p - 0.4) / 0.2).clamp(0.0, 1.0)
}

/// The objects from what each prompt found (photo_vers_crypto.py's rules, see the module). As
/// there, each detection becomes a coverage first and merged ones (a sky, a part) are the sum of
/// their coverages, clipped once.
pub fn assemble(found: &[(String, Vec<Detection>)], w: usize, h: usize, settings: &Settings) -> Analysis {
    let (ww, wh) = work_size(w, h);
    let n = ww * wh;
    // photo_vers_crypto.py drops what covers less than 16 pixels of its picture (long side 2048
    // at most): the same share of the frame here
    let s = (2048.0 / w.max(h).max(1) as f32).min(1.0);
    let python_px = ((w as f32 * s).round() * (h as f32 * s).round()).max(1.0);
    let min_px = 16.0 * n as f32 / python_px;
    let dets = |p: &str| found.iter().find(|(q, _)| q == p).map(|(_, d)| d.as_slice()).unwrap_or(&[]);
    let sum = |m: &[f32]| m.iter().sum::<f32>();
    // detections as coverages on the MASK grid: their size and overlaps (sorting, duplicates)
    let cover = |m: &[f32]| -> Vec<f32> { m.iter().map(|&p| soft(p)).collect() };
    // the sum of some detections' coverages on the work grid, clipped
    let merged = |ds: &[&Detection]| -> Vec<f32> {
        let mut m = vec![0f32; n];
        for d in ds {
            for (a, p) in m.iter_mut().zip(upsample(&d.mask, MASK, MASK, ww, wh)) {
                *a += soft(p);
            }
        }
        m.iter_mut().for_each(|v| *v = v.min(1.0));
        m
    };

    // instances of some classes: (name, class, its detections, coverage on the MASK grid)
    let instances = |classes: &[String]| -> Vec<(String, String, Vec<&Detection>)> {
        let mut inst: Vec<(String, String, f32, Vec<&Detection>, Vec<f32>)> = Vec::new();
        for o in classes {
            let mut ds: Vec<(&Detection, Vec<f32>)> = dets(o).iter().map(|d| (d, cover(&d.mask))).collect();
            if ds.is_empty() {
                continue;
            }
            ds.sort_by(|a, b| sum(&b.1).total_cmp(&sum(&a.1)));
            if UNIQUE.contains(&o.as_str()) {
                let mut c = vec![0f32; MASK * MASK];
                for (_, m) in &ds {
                    for (a, b) in c.iter_mut().zip(m) {
                        *a = (*a + b).min(1.0);
                    }
                }
                let score = ds.iter().map(|(d, _)| d.score).fold(0.0, f32::max);
                inst.push((format!("/{}", settings.name(o)), o.clone(), score, ds.into_iter().map(|(d, _)| d).collect(), c));
            } else {
                for (k, (d, c)) in ds.into_iter().enumerate() {
                    inst.push((format!("/{}_{}", settings.name(o), k + 1), o.clone(), d.score, vec![d], c));
                }
            }
        }
        // one thing seen by two prompts (a tree also seen as a plant): the surer kept
        inst.sort_by(|a, b| b.2.total_cmp(&a.2));
        let mut kept: Vec<(String, String, Vec<&Detection>, Vec<f32>)> = Vec::new();
        for (name, class, _, ds, c) in inst {
            if kept.iter().all(|k| iou(&k.3, &c) <= SAME_IOU) {
                kept.push((name, class, ds, c));
            }
        }
        // the smaller object in front
        kept.sort_by(|a, b| sum(&a.3).total_cmp(&sum(&b.3)));
        kept.into_iter().map(|(n, c, ds, _)| (n, c, ds)).collect()
    };

    let mut taken = vec![0f32; n];
    let mut mattes: Vec<(String, Vec<f32>)> = Vec::new();
    let rest = settings.name("rest");
    let mut shape = 0;
    for (g, group) in [&settings.objects, &settings.fallback, &settings.shapes].into_iter().enumerate() {
        for (name, class, ds) in instances(group) {
            let mut m = merged(&ds);
            for (v, t) in m.iter_mut().zip(&taken) {
                *v = v.min(1.0 - t).max(0.0);
            }
            if sum(&m) < min_px {
                continue;
            }
            for (t, v) in taken.iter_mut().zip(&m) {
                *t = (*t + v).min(1.0);
            }
            // a shape prompt's find: numbered across all of them, as no class names it
            let name = if g == 2 {
                shape += 1;
                format!("/{}_{shape}", settings.name("object"))
            } else {
                name
            };
            let parts = settings.parts.iter().find(|(o, _)| *o == class).map(|(_, ps)| ps.as_slice()).unwrap_or(&[]);
            if parts.is_empty() {
                mattes.push((name, m));
                continue;
            }
            let mut left = m.clone();
            let mut any = false;
            for p in parts {
                let ds: Vec<&Detection> = dets(&format!("{class} {p}")).iter().collect();
                if ds.is_empty() {
                    continue;
                }
                let pm: Vec<f32> = merged(&ds).iter().zip(&m).zip(&left).map(|((a, o), l)| (a * o).min(*l)).collect();
                if sum(&pm) < min_px {
                    continue;
                }
                for (l, v) in left.iter_mut().zip(&pm) {
                    *l = (*l - v).max(0.0);
                }
                mattes.push((format!("{name}/{}", settings.name(p)), pm));
                any = true;
            }
            // a rest unless the parts cover the object (then /tree_1/* is still the whole tree)
            if sum(&left) >= min_px || !any {
                mattes.push((format!("{name}/{rest}"), left));
            }
        }
    }
    Analysis { w: ww, h: wh, mattes }
}

/// Name of what no object covers (so the coverages add up to 1, as a render's).
pub const BACKGROUND: &str = "background";

/// Ranks a Cryptomatte pixel holds (three parts of two).
pub const RANKS: usize = 6;

impl Analysis {
    /// The Cryptomatte at w × h (the plate's size): the manifest (name → ID, the background
    /// last) and 2 × RANKS planes (w × h, top row first): per rank, strongest first, its ID (the
    /// bits as a float, 0 where nothing) and its coverage.
    pub fn ranks(&self, w: usize, h: usize, id: impl Fn(&str) -> u32) -> (Vec<(String, u32)>, Vec<Vec<f32>>) {
        use rayon::prelude::*;
        let mut manifest: Vec<(String, u32)> = self.mattes.iter().map(|(n, _)| (n.clone(), id(n))).collect();
        manifest.push((BACKGROUND.to_string(), id(BACKGROUND)));
        let mut planes: Vec<Vec<f32>> = (0..2 * RANKS).map(|_| vec![0f32; w * h]).collect();
        if w == 0 || h == 0 || self.w == 0 || self.h == 0 {
            return (manifest, planes);
        }
        let ids: Vec<u32> = manifest.iter().map(|(_, i)| *i).collect();
        // bilinear from the work grid, pixel centres aligned (as `upsample`), one row at a time
        let axis = |o: usize, src: usize| -> Vec<(usize, usize, f32)> {
            (0..o)
                .map(|i| {
                    let x = ((i as f32 + 0.5) * src as f32 / o as f32 - 0.5).clamp(0.0, (src - 1) as f32);
                    let x0 = x.floor() as usize;
                    (x0, (x0 + 1).min(src - 1), x - x0 as f32)
                })
                .collect()
        };
        let (ax, ay) = (axis(w, self.w), axis(h, self.h));
        // each row of every plane, so the rows are filled in parallel straight into the planes
        let mut rows: Vec<Vec<&mut [f32]>> = (0..h).map(|_| Vec::with_capacity(2 * RANKS)).collect();
        for p in planes.iter_mut() {
            for (y, r) in p.chunks_mut(w).enumerate() {
                rows[y].push(r);
            }
        }
        rows.into_par_iter().enumerate().for_each(|(y, mut row)| {
            let (y0, y1, fy) = ay[y];
            let mut covs = vec![0f32; ids.len()];
            let bg = ids.len() - 1;
            for x in 0..w {
                let (x0, x1, fx) = ax[x];
                let mut total = 0.0;
                for (k, (_, m)) in self.mattes.iter().enumerate() {
                    let at = |xx: usize, yy: usize| m[yy * self.w + xx];
                    let c = (at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx) * (1.0 - fy) + (at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx) * fy;
                    covs[k] = c;
                    total += c;
                }
                covs[bg] = (1.0 - total).max(0.0);
                let norm = if total > 1.0 { 1.0 / total } else { 1.0 };
                let mut best = [(0u32, 0f32); RANKS];
                for (k, &c) in covs.iter().enumerate() {
                    let c = if k == bg { c } else { c * norm };
                    if c <= 0.0 || c <= best[RANKS - 1].1 {
                        continue;
                    }
                    let mut j = RANKS - 1;
                    while j > 0 && best[j - 1].1 < c {
                        best[j] = best[j - 1];
                        j -= 1;
                    }
                    best[j] = (ids[k], c);
                }
                for (r, (i, c)) in best.into_iter().enumerate() {
                    row[2 * r][x] = if c > 0.0 { f32::from_bits(i) } else { 0.0 };
                    row[2 * r + 1][x] = c;
                }
            }
        });
        (manifest, planes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mask: 1 inside the rectangle [x0, x1) × [y0, y1) of the MASK grid.
    fn rect(x0: usize, y0: usize, x1: usize, y1: usize) -> Vec<f32> {
        (0..MASK * MASK).map(|i| if (x0..x1).contains(&(i % MASK)) && (y0..y1).contains(&(i / MASK)) { 1.0 } else { 0.0 }).collect()
    }

    #[test]
    fn objects_parts_and_rest() {
        let d = |score, mask| Detection { score, mask };
        let found = vec![
            ("sky".to_string(), vec![d(0.9, rect(0, 0, 288, 60)), d(0.8, rect(0, 60, 100, 100))]),
            ("tree".to_string(), vec![d(0.9, rect(100, 100, 200, 288))]),
            // the same tree seen as a plant, less surely: one object
            ("plant".to_string(), vec![d(0.6, rect(100, 100, 200, 280))]),
            ("tree leaves".to_string(), vec![d(0.8, rect(100, 100, 200, 200))]),
            ("house".to_string(), vec![d(0.9, rect(220, 150, 280, 250))]),
        ];
        let a = assemble(&found, 576, 576, &Settings::default());
        let names: Vec<&str> = a.mattes.iter().map(|(n, _)| n.as_str()).collect();
        // smaller objects first; one sky; the tree's leaves and the rest; a house without parts
        // found has a rest only
        assert_eq!(names, ["/house_1/rest", "/tree_1/leaves", "/tree_1/rest", "/sky"]);
        let share = |n: &str| a.mattes.iter().find(|(m, _)| m == n).map(|(_, m)| m.iter().sum::<f32>() / m.len() as f32).unwrap();
        assert!((share("/tree_1/leaves") - 100.0 * 100.0 / (288.0 * 288.0)).abs() < 0.01);
        assert!((share("/sky") - (288.0 * 60.0 + 100.0 * 40.0) / (288.0 * 288.0)).abs() < 0.01);
        // the Cryptomatte: coverages add up to 1 with the background
        let (manifest, ranks) = a.ranks(64, 64, |n| n.len() as u32 + 1);
        assert_eq!(manifest.last().unwrap().0, BACKGROUND);
        for i in 0..64 * 64 {
            let total: f32 = (0..RANKS).map(|r| ranks[2 * r + 1][i]).sum();
            assert!((total - 1.0).abs() < 1e-3, "{total}");
        }
    }

    #[test]
    fn shapes_where_no_class_is() {
        let d = |score, mask| Detection { score, mask };
        let found = vec![
            ("car".to_string(), vec![d(0.9, rect(0, 0, 100, 100))]),
            // the car again, seen as a thing: kept once, as the car
            ("thing".to_string(), vec![d(0.7, rect(0, 0, 100, 100)), d(0.7, rect(150, 150, 200, 200))]),
            ("foreground object".to_string(), vec![d(0.8, rect(220, 0, 280, 60))]),
            ("surface".to_string(), vec![d(0.9, rect(0, 220, 288, 288))]),
        ];
        let a = assemble(&found, 576, 576, &Settings::default());
        let names: Vec<&str> = a.mattes.iter().map(|(n, _)| n.as_str()).collect();
        // named shapes first; the others numbered across the shape prompts, the smaller in front
        assert_eq!(names, ["/car_1", "/object_1", "/object_2", "/object_3"]);
        let fr = Settings { english: false, ..Settings::default() };
        assert_eq!(assemble(&found, 576, 576, &fr).mattes[1].0, "/objet_1");
    }
}
