//! The Matte node's model: SAM 2.1 (Meta, Apache 2.0), which finds an object from clicks and
//! follows it through a shot with a memory of the frames already seen.
//!
//! The model is five ONNX files (exported by `tools/matte/export_onnx.py`) run by ONNX
//! Runtime on the graphics card (DirectML), when the crate is built with it (the feature
//! `onnx`, Windows), or by a helper program in its own process when the application registered
//! one (`helper`: an add-on gives it): `no_runtime` says when neither is there, and the models
//! then refuse to load. The `net` modules (here, in `crypto` and in `birefnet`) are the only
//! code that runs a model: files in, arrays of numbers in and out. Each has three ways to run,
//! chosen when the model loads: `local` (ONNX Runtime here), `remote` (the helper) or none.
//!
//! The five files:
//! - encoder: the frame's features (once per frame);
//! - decoder: the mask from the clicks and the features (each click: a few milliseconds);
//! - mem_attn: the features of a frame conditioned on the memory (key frames, the last six
//!   frames, and the "object pointers" of the last sixteen);
//! - mem_enc: a frame and its mask turned into memory;
//! - ptr_pos: the temporal encoding of the object pointers.
//!
//! `Tracker` keeps that memory for one Matte node and follows the model's own rules (key
//! frames, which past frames), so the result matches the original model, but for one choice:
//! of its candidate masks it keeps the largest (the whole object), not the one it is surest of.

pub mod birefnet;
pub mod crypto;
pub mod hd;
pub mod helper;
pub mod image;
pub mod sky;
pub mod subjects;
pub mod track;
pub mod unmix;
#[cfg(feature = "serve")]
pub mod serve;

pub use image::{matte_from_logits, matte_size, prepare, prepare_display, Prepared, LOW, SIDE};

use anyhow::{bail, Result};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Why this build cannot run the models.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoRuntime {
    /// Built without ONNX Runtime (the feature `onnx` off) and no helper program registered for
    /// the model: the models are an add-on that is not installed.
    NotInstalled,
    /// ONNX Runtime is used on Windows only for now.
    OtherSystem,
}

/// None when the model `slot` (`helper::MATTE`, `CRYPTO`, `EDGES`, `GUIDE`) can run here: this
/// build has ONNX Runtime (Windows), or the application registered a helper program for it;
/// else why not. What does not need a model (the mattes' edge maps, the Cryptomatte files, the
/// display transform) works either way.
pub fn no_runtime_of(slot: &str) -> Option<NoRuntime> {
    if cfg!(all(windows, feature = "onnx")) || helper::helper(slot).is_some() {
        None
    } else if cfg!(feature = "onnx") {
        Some(NoRuntime::OtherSystem)
    } else {
        Some(NoRuntime::NotInstalled)
    }
}

/// [`no_runtime_of`] the Matte node's model.
pub fn no_runtime() -> Option<NoRuntime> {
    no_runtime_of(helper::MATTE)
}

/// What a model answers when asked to load where it cannot run (`what`: "the Matte model").
pub(crate) fn no_runtime_error(what: &str, slot: &str) -> anyhow::Error {
    match no_runtime_of(slot) {
        Some(NoRuntime::OtherSystem) => anyhow::anyhow!("{what} runs on Windows only for now"),
        _ => anyhow::anyhow!("{what} needs the add-on Masks and tracking (gear.ai-models, on Windows), which is not installed"),
    }
}

/// Spatial memories (key frames aside): the model's `num_maskmem`.
const NUM_MASKMEM: usize = 7;
/// Object pointers looked at, at most.
const MAX_PTRS: usize = 16;
const HW: usize = 64 * 64;

/// The model's names (folder under `models/matte`) and what the interface calls them.
pub const MODELS: [(&str, &str); 2] = [("base_plus", "Fine"), ("small", "Fast")];

/// Folders where a model is looked for: beside the program, then the user's data folder.
/// Only a name of `MODELS` has folders: any other text (unknown name, network or local path,
/// `..`) has none, so a scene can never make the Matte node read a model elsewhere. Does not
/// know the scene's paths or trusted machines. Used by `find_model` (matte_ui's warm and load).
pub fn model_dirs(name: &str, data_dir: &Path) -> Vec<PathBuf> {
    // exact match on the list, not a character filter: nothing else is ever joined to a path
    if !MODELS.iter().any(|(n, _)| *n == name) {
        return Vec::new();
    }
    let mut v = Vec::new();
    if let Some(d) = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)) {
        v.push(d.join("models").join("matte").join(name));
    }
    v.push(data_dir.join("models").join("matte").join(name));
    v
}

/// The first folder holding the whole model `name`; None, without touching the disk, for a name
/// not in `MODELS`.
pub fn find_model(name: &str, data_dir: &Path) -> Option<PathBuf> {
    model_dirs(name, data_dir).into_iter().find(|d| FILES.iter().all(|f| d.join(f).is_file()))
}

/// What a model folder holds.
pub const FILES: [&str; 6] = ["encoder.onnx", "decoder.onnx", "mem_attn.onnx", "mem_enc.onnx", "ptr_pos.onnx", "consts.bin"];

#[cfg(test)]
mod tests {
    use super::*;

    const DATA: &str = "/data";

    #[test]
    fn a_shipped_name_is_looked_for_beside_the_program_then_in_the_data_folder() {
        for (name, _) in MODELS {
            let dirs = model_dirs(name, Path::new(DATA));
            assert_eq!(dirs.last(), Some(&Path::new(DATA).join("models").join("matte").join(name)));
            if dirs.len() == 2 {
                assert!(dirs[0].ends_with(Path::new("models").join("matte").join(name)));
            }
        }
    }

    #[test]
    fn a_refused_name_has_no_folder_and_no_model() {
        let refused = [
            "",
            "large",
            "Small",
            "BASE_PLUS",
            " small",
            "small ",
            "small\0",
            r"\\host\share\m",
            "//host/share/m",
            "C:/models/m",
            r"C:\models\m",
            "/tmp/m",
            "..",
            "small/../..",
            "../../x",
            "small/",
            "small/x",
        ];
        for name in refused {
            assert!(model_dirs(name, Path::new(DATA)).is_empty(), "{name:?}");
            assert_eq!(find_model(name, Path::new(DATA)), None, "{name:?}");
        }
    }
}

/// One frame's features, or their number in the helper.
#[cfg_attr(not(all(windows, feature = "onnx")), allow(dead_code))]
pub struct Feats {
    s0: Vec<f32>,
    s1: Vec<f32>,
    feat: Vec<f32>,
    pos: Vec<f32>,
    kept: Option<helper::Kept>,
}

/// The model's answer for one frame.
#[derive(Clone)]
pub struct Out {
    /// Mask logits, LOW × LOW over the squashed frame (> 0: the object).
    pub low: Vec<f32>,
    /// Object present (score > 0).
    pub present: bool,
    /// The model's own confidence: the quality it predicts for this mask (0..1) and its
    /// object score (logit, > 0 present).
    pub iou: f32,
    pub score: f32,
    ptr: Vec<f32>,
    /// Its memory, as tokens [4096][64].
    mm: std::sync::Arc<Memory>,
}

/// The tracker and its caller can hold the same answer. Only the last drop
/// releases the helper's copy. After a restart the first reader restores it.
struct Memory {
    data: Vec<f32>,
    kept: std::sync::Mutex<Option<helper::Kept>>,
}

impl Memory {
    fn new(data: Vec<f32>, kept: Option<helper::Kept>) -> Self {
        Self { data, kept: std::sync::Mutex::new(kept) }
    }
}

enum Pixels<'a> {
    First(&'a [f32]),
    #[cfg(any(feature = "serve", all(windows, feature = "onnx")))]
    Here(Vec<f32>),
    There(helper::Kept),
}

#[cfg(any(feature = "serve", all(windows, feature = "onnx")))]
fn first(f: &Feats, no_mem: &[f32]) -> Vec<f32> {
    let mut pix = f.feat.clone();
    for (plane, offset) in pix.chunks_exact_mut(HW).zip(no_mem) {
        for v in plane {
            *v += offset;
        }
    }
    pix
}

const MEM_SIZE: usize = HW * 64;

fn positions(pos: &[f32], tpos: &[f32]) -> Vec<f32> {
    let p = tokens(pos, 64);
    let mut out = Vec::with_capacity(NUM_MASKMEM * MEM_SIZE);
    for t in tpos.chunks_exact(64) {
        for c in p.chunks_exact(64) {
            out.extend(c.iter().zip(t).map(|(a, b)| a + b));
        }
    }
    out
}

#[cfg(any(feature = "serve", all(windows, feature = "onnx")))]
fn join<'a>(memories: impl ExactSizeIterator<Item = (&'a [f32], usize)>, positions: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let n = memories.len() * MEM_SIZE;
    let (mut mem, mut pos) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for (tokens, tp) in memories {
        mem.extend_from_slice(tokens);
        pos.extend_from_slice(&positions[tp * MEM_SIZE..(tp + 1) * MEM_SIZE]);
    }
    (mem, pos)
}

type Decoded = (Vec<f32>, Vec<f32>, Vec<f32>, f32);

#[cfg(any(feature = "serve", all(windows, feature = "onnx")))]
trait InProcess: Send + Sync {
    fn encode(&mut self, img: &[f32]) -> Result<Feats>;
    fn attend(&mut self, f: &Feats, mem: Vec<f32>, mem_pos: Vec<f32>, ptr: Vec<f32>, ptr_pos: Vec<f32>) -> Result<Vec<f32>>;
    fn decode(&mut self, pix: Vec<f32>, f: &Feats, coords: Vec<f32>, labels: Vec<f32>, mask_in: Option<&[f32]>) -> Result<Decoded>;
    fn remember(&mut self, f: &Feats, low: &[f32], from_pts: bool, obj: f32) -> Result<(Vec<f32>, Vec<f32>)>;
    fn ptr_pos(&mut self, t: Vec<f32>) -> Result<Vec<f32>>;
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
        attn: Session,
        menc: Session,
        ppos: Session,
    }

    fn session(dir: &Path, f: &str) -> Result<Session> {
        Ok(Session::builder()?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_execution_providers([DirectMLExecutionProvider::default().build()])?
            .commit_from_file(dir.join(f))?)
    }

    fn t(shape: &[usize], data: Vec<f32>) -> Result<Tensor<f32>> {
        Ok(Tensor::from_array((shape.to_vec(), data))?)
    }

    fn get(o: &ort::session::SessionOutputs, name: &str) -> Result<Vec<f32>> {
        Ok(o[name].try_extract_tensor::<f32>()?.1.to_vec())
    }

    impl Net {
        pub fn load(dir: &Path) -> Result<Net> {
            Ok(Net { enc: session(dir, "encoder.onnx")?, dec: session(dir, "decoder.onnx")?, attn: session(dir, "mem_attn.onnx")?, menc: session(dir, "mem_enc.onnx")?, ppos: session(dir, "ptr_pos.onnx")? })
        }
    }

    impl InProcess for Net {
        fn encode(&mut self, img: &[f32]) -> Result<Feats> {
            let o = self.enc.run(ort::inputs!["image" => t(&[1, 3, SIDE, SIDE], img.to_vec())?])?;
            Ok(Feats { s0: get(&o, "s0")?, s1: get(&o, "s1")?, feat: get(&o, "feat")?, pos: get(&o, "pos")?, kept: None })
        }

        fn attend(&mut self, f: &Feats, mem: Vec<f32>, mem_pos: Vec<f32>, ptr: Vec<f32>, ptr_pos: Vec<f32>) -> Result<Vec<f32>> {
            let (ns, np) = (mem.len() / 64, ptr.len() / 64);
            let o = self.attn.run(ort::inputs![
                "feat" => t(&[1, 256, 64, 64], f.feat.clone())?,
                "pos" => t(&[1, 256, 64, 64], f.pos.clone())?,
                "mem" => t(&[ns, 1, 64], mem)?,
                "mem_pos" => t(&[ns, 1, 64], mem_pos)?,
                "ptr" => t(&[np, 1, 64], ptr)?,
                "ptr_pos" => t(&[np, 1, 64], ptr_pos)?,
            ])?;
            get(&o, "pix")
        }

        /// (masks 4 × LOW², iou 4, pointers 4 × 256, object score)
        fn decode(&mut self, pix: Vec<f32>, f: &Feats, coords: Vec<f32>, labels: Vec<f32>, mask_in: Option<&[f32]>) -> Result<Decoded> {
            let n = labels.len();
            let has = mask_in.is_some();
            let m = mask_in.map(|m| m.iter().map(|v| v.clamp(-32.0, 32.0)).collect()).unwrap_or_else(|| vec![0.0; LOW * LOW]);
            let o = self.dec.run(ort::inputs![
                "pix" => t(&[1, 256, 64, 64], pix)?,
                "s0" => t(&[1, 32, 256, 256], f.s0.clone())?,
                "s1" => t(&[1, 64, 128, 128], f.s1.clone())?,
                "coords" => t(&[1, n, 2], coords)?,
                "labels" => t(&[1, n], labels)?,
                "mask_in" => t(&[1, 1, LOW, LOW], m)?,
                "has_mask" => t(&[1], vec![if has { 1.0 } else { 0.0 }])?,
            ])?;
            Ok((get(&o, "masks")?, get(&o, "iou")?, get(&o, "ptr")?, get(&o, "obj")?[0]))
        }

        /// (memory 64 × 64², its position encoding)
        fn remember(&mut self, f: &Feats, low: &[f32], from_pts: bool, obj: f32) -> Result<(Vec<f32>, Vec<f32>)> {
            let o = self.menc.run(ort::inputs![
                "feat" => t(&[1, 256, 64, 64], f.feat.clone())?,
                "mask" => t(&[1, 1, LOW, LOW], low.to_vec())?,
                "from_pts" => t(&[1], vec![if from_pts { 1.0 } else { 0.0 }])?,
                "obj" => t(&[1, 1], vec![obj])?,
            ])?;
            Ok((get(&o, "maskmem")?, get(&o, "maskmem_pos")?))
        }

        fn ptr_pos(&mut self, t_norm: Vec<f32>) -> Result<Vec<f32>> {
            let n = t_norm.len();
            let o = self.ppos.run(ort::inputs!["t" => t(&[n], t_norm)?])?;
            get(&o, "pos")
        }
    }
}

/// The model in a helper program (`helper`): the same functions, each one call.
pub(crate) mod remote {
    use super::*;
    use helper::{bits, from_bits, Conn, Kept, Program};
    use serde_json::json;

    pub struct Net {
        pub(crate) conn: Conn,
    }

    impl Net {
        pub fn load(program: Program, dir: &Path) -> Result<Net> {
            let mut conn = Conn::new(program, "the masks add-on", "matte.release");
            conn.load("matte.load", json!({ "dir": dir }))?;
            Ok(Net { conn })
        }

        fn kept(&self, f: &Feats) -> Result<u64> {
            let Some(k) = f.kept.as_ref() else { bail!("these features were not made by the masks add-on's program") };
            self.conn.handle(k)
        }

        pub fn encode(&mut self, img: &[f32]) -> Result<Feats> {
            self.conn.ready()?;
            let image = self.conn.put_f32(&[1, 3, SIDE, SIDE], img)?;
            let a = self.conn.call("matte.encode", json!({ "image": image }))?;
            Ok(Feats { s0: Vec::new(), s1: Vec::new(), feat: Vec::new(), pos: Vec::new(), kept: Some(self.conn.kept(&a, "feats")?) })
        }

        fn memory(&mut self, memory: &Memory) -> Result<u64> {
            let mut kept = memory.kept.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(h) = kept.as_ref().and_then(|k| self.conn.handle(k).ok()) {
                return Ok(h);
            }
            self.conn.ready()?;
            let data = self.conn.put_f32(&[memory.data.len()], &memory.data)?;
            let a = self.conn.call("matte.restore", json!({ "data": data }))?;
            let k = self.conn.kept(&a, "memory")?;
            let h = self.conn.handle(&k)?;
            *kept = Some(k);
            Ok(h)
        }

        pub fn attend(&mut self, f: &Feats, memories: &[(&Memory, usize)], positions: &Memory, ptr: Vec<f32>, ptr_pos: Vec<f32>) -> Result<Kept> {
            let positions = self.memory(positions)?;
            let mut handles = Vec::with_capacity(memories.len());
            for &(m, tp) in memories {
                handles.push((self.memory(m)?, tp));
            }
            self.conn.ready()?;
            let params = json!({
                "feats": self.kept(f)?, "positions": positions, "memories": handles,
                "ptr": self.conn.put_f32(&[ptr.len() / 64, 1, 64], &ptr)?,
                "ptr_pos": self.conn.put_f32(&[ptr.len() / 64, 1, 64], &ptr_pos)?,
            });
            let a = self.conn.call("matte.attend", params)?;
            self.conn.kept(&a, "pix")
        }

        pub fn decode(&mut self, pix: Pixels<'_>, f: &Feats, coords: Vec<f32>, labels: Vec<f32>, mask_in: Option<&[f32]>) -> Result<Decoded> {
            self.conn.ready()?;
            let n = labels.len();
            let mut params = json!({
                "feats": self.kept(f)?,
                "coords": self.conn.put_f32(&[1, n, 2], &coords)?,
                "labels": self.conn.put_f32(&[1, n], &labels)?,
            });
            match &pix {
                Pixels::First(no_mem) => params["no_mem"] = self.conn.put_f32(&[256], no_mem)?,
                Pixels::There(k) => params["pix"] = json!(self.conn.handle(k)?),
                #[cfg(any(feature = "serve", all(windows, feature = "onnx")))]
                Pixels::Here(_) => bail!("these pixels were made by another model"),
            }
            if let Some(m) = mask_in {
                params["mask_in"] = self.conn.put_f32(&[1, 1, LOW, LOW], m)?;
            }
            let a = self.conn.call("matte.decode", params)?;
            Ok((self.conn.take_f32(&a, "masks")?, self.conn.take_f32(&a, "iou")?, self.conn.take_f32(&a, "ptr")?, from_bits(&a["obj"], "obj")?))
        }

        pub fn remember(&mut self, f: &Feats, low: &[f32], from_pts: bool, obj: f32, tpos: Option<&[f32]>) -> Result<(Memory, Option<Memory>)> {
            self.conn.ready()?;
            let feats = self.kept(f)?;
            let mask = self.conn.put_f32(&[1, 1, LOW, LOW], low)?;
            let mut params = json!({ "feats": feats, "mask": mask, "from_pts": from_pts, "obj": bits(obj) });
            if let Some(t) = tpos {
                params["tpos"] = self.conn.put_f32(&[NUM_MASKMEM, 64], t)?;
            }
            let a = self.conn.call("matte.remember", params)?;
            let kept = self.conn.kept(&a, "memory")?;
            let data = self.conn.take_f32(&a, "tokens")?;
            anyhow::ensure!(data.len() == MEM_SIZE, "unexpected memory size");
            let pos = if let Some(t) = tpos {
                let k = self.conn.kept(&a, "positions")?;
                let pos = self.conn.take_f32(&a, "maskmem_pos")?;
                anyhow::ensure!(pos.len() == MEM_SIZE, "unexpected position size");
                Some(Memory::new(positions(&pos, t), Some(k)))
            } else {
                None
            };
            Ok((Memory::new(data, Some(kept)), pos))
        }

        pub fn ptr_pos(&mut self, t_norm: Vec<f32>) -> Result<Vec<f32>> {
            self.conn.ready()?;
            let params = json!({ "t": self.conn.put_f32(&[t_norm.len()], &t_norm)? });
            let a = self.conn.call("matte.ptr_pos", params)?;
            self.conn.take_f32(&a, "pos")
        }
    }
}

/// A registered helper takes precedence over the built-in model.
mod net {
    use super::*;

    pub enum Net {
        #[cfg(any(feature = "serve", all(windows, feature = "onnx")))]
        Here(Box<dyn InProcess>),
        Remote(remote::Net),
    }

    macro_rules! each {
        ($self:ident, $n:ident => $e:expr) => {
            match $self {
                #[cfg(any(feature = "serve", all(windows, feature = "onnx")))]
                Net::Here($n) => $e,
                Net::Remote($n) => $e,
            }
        };
    }

    impl Net {
        pub fn load(dir: &Path) -> Result<Net> {
            if let Some(program) = helper::helper(helper::MATTE) {
                return Ok(Net::Remote(remote::Net::load(program, dir)?));
            }
            #[cfg(all(windows, feature = "onnx"))]
            { Ok(Net::Here(Box::new(local::Net::load(dir)?))) }
            #[cfg(not(all(windows, feature = "onnx")))]
            { Err(no_runtime_error("the Matte model", helper::MATTE)) }
        }
        pub fn encode(&mut self, img: &[f32]) -> Result<Feats> {
            each!(self, n => n.encode(img))
        }
        pub fn attend(&mut self, f: &Feats, memories: &[(&Memory, usize)], pos: &Memory, ptr: Vec<f32>, ptr_pos: Vec<f32>) -> Result<Pixels<'static>> {
            match self {
                Net::Remote(n) => Ok(Pixels::There(n.attend(f, memories, pos, ptr, ptr_pos)?)),
                #[cfg(any(feature = "serve", all(windows, feature = "onnx")))]
                Net::Here(n) => {
                    let (mem, mem_pos) = join(memories.iter().map(|(m, tp)| (m.data.as_slice(), *tp)), &pos.data);
                    Ok(Pixels::Here(n.attend(f, mem, mem_pos, ptr, ptr_pos)?))
                }
            }
        }

        pub fn decode(&mut self, pix: Pixels<'_>, f: &Feats, coords: Vec<f32>, labels: Vec<f32>, mask_in: Option<&[f32]>) -> Result<Decoded> {
            match self {
                Net::Remote(n) => n.decode(pix, f, coords, labels, mask_in),
                #[cfg(any(feature = "serve", all(windows, feature = "onnx")))]
                Net::Here(n) => {
                    let pix = match pix {
                        Pixels::First(no_mem) => first(f, no_mem),
                        Pixels::Here(pix) => pix,
                        Pixels::There(_) => bail!("these pixels were made by another model"),
                    };
                    n.decode(pix, f, coords, labels, mask_in)
                }
            }
        }

        pub fn remember(&mut self, f: &Feats, low: &[f32], from_pts: bool, obj: f32, tpos: Option<&[f32]>) -> Result<(Memory, Option<Memory>)> {
            match self {
                Net::Remote(n) => n.remember(f, low, from_pts, obj, tpos),
                #[cfg(any(feature = "serve", all(windows, feature = "onnx")))]
                Net::Here(n) => {
                    let (mm, pos) = n.remember(f, low, from_pts, obj)?;
                    Ok((Memory::new(tokens(&mm, 64), None), tpos.map(|t| Memory::new(positions(&pos, t), None))))
                }
            }
        }
        pub fn ptr_pos(&mut self, t_norm: Vec<f32>) -> Result<Vec<f32>> {
            each!(self, n => n.ptr_pos(t_norm))
        }
    }
}

/// The loaded model.
pub struct Model {
    net: net::Net,
    /// Temporal encoding of the spatial memories [7][64], and the "no memory" embedding [256].
    tpos: Vec<f32>,
    no_mem: Vec<f32>,
    /// Position encoding of the memories (the same for every frame) as tokens, plus each of
    /// the seven temporal encodings; known after the first memory.
    mm_pos: Option<Memory>,
    pub dir: PathBuf,
}

impl Model {
    pub fn load(dir: &Path) -> Result<Model> {
        let c = std::fs::read(dir.join("consts.bin"))?;
        if c.len() != (7 * 64 + 256) * 4 {
            bail!("consts.bin: unexpected size");
        }
        let f: Vec<f32> = c.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        Ok(Model { net: net::Net::load(dir)?, tpos: f[..7 * 64].to_vec(), no_mem: f[7 * 64..].to_vec(), mm_pos: None, dir: dir.to_path_buf() })
    }

    pub fn encode(&mut self, img: &Prepared) -> Result<Feats> {
        self.net.encode(&img.model_in)
    }

    /// One pass of every part on a blank frame: the graphics card prepares its programs on
    /// the first pass (seconds), so the first real click then answers at once.
    pub fn warm(&mut self) -> Result<()> {
        let img = prepare_display(vec![0.5; 3 * 64 * 64], 64, 64);
        let f = self.encode(&img)?;
        let mut tr = Tracker::new(2);
        tr.click(self, 0, &img, &f, &[[32.0, 32.0, 1.0]])?;
        tr.follow(self, 1, &f, false)?;
        Ok(())
    }
}

/// Memory of one Matte node: its key frames (clicked) and the frames followed.
#[derive(Default)]
pub struct Tracker {
    cond: BTreeMap<i32, Out>,
    non_cond: BTreeMap<i32, Out>,
    /// Frames the model has answered in this session, and whether it was following backwards.
    seen: BTreeMap<i32, bool>,
    /// Shot length (the object pointers looked at: min(length, 16)).
    pub frames: usize,
    /// The candidate the artist chose for a first click, by size (1 the smallest of the
    /// three, 3 the largest), instead of the largest.
    pub pick: Option<usize>,
}

/// [C, 64, 64] → tokens [4096][C] (row by row).
fn tokens(x: &[f32], c: usize) -> Vec<f32> {
    let mut o = vec![0f32; x.len()];
    for k in 0..c {
        for i in 0..HW {
            o[i * c + k] = x[k * HW + i];
        }
    }
    o
}

impl Tracker {
    pub fn new(frames: usize) -> Tracker {
        Tracker { frames: frames.max(1), ..Default::default() }
    }

    pub fn is_empty(&self) -> bool {
        self.cond.is_empty() && self.non_cond.is_empty()
    }

    pub fn has_key(&self, frame: i32) -> bool {
        self.cond.contains_key(&frame)
    }

    /// Forgets frame `frame` as a key (its clicks were removed).
    pub fn drop_key(&mut self, frame: i32) {
        self.cond.remove(&frame);
    }

    /// Fuse the frame's features with the memories in the model's order.
    fn conditioned(&self, m: &mut Model, i: i32, f: &Feats, reverse: bool) -> Result<Pixels<'static>> {
        let tc = std::time::Instant::now();
        let Some(mm_pos) = m.mm_pos.as_ref() else { bail!("memory position encoding not known yet") };
        let mut memories = Vec::with_capacity(self.cond.len() + NUM_MASKMEM);
        for o in self.cond.values() {
            memories.push((o.mm.as_ref(), NUM_MASKMEM - 1));
        }
        for t_rel in (1..NUM_MASKMEM as i32).rev() {
            let prev = if reverse { i + t_rel } else { i - t_rel };
            if let Some(o) = self.non_cond.get(&prev) {
                memories.push((o.mm.as_ref(), t_rel as usize - 1));
            }
        }
        let max_ptrs = self.frames.min(MAX_PTRS);
        let (mut pos, mut ptrs): (Vec<f32>, Vec<&[f32]>) = (Vec::new(), Vec::new());
        for (&t, o) in &self.cond {
            if if reverse { t >= i } else { t <= i } {
                pos.push(((i - t) * if reverse { -1 } else { 1 }) as f32);
                ptrs.push(&o.ptr);
            }
        }
        for td in 1..max_ptrs as i32 {
            let t = if reverse { i + td } else { i - td };
            if t < 0 || t >= self.frames as i32 {
                break;
            }
            if let Some(o) = self.non_cond.get(&t) {
                pos.push(td as f32);
                ptrs.push(&o.ptr);
            }
        }
        let (mut ptr, mut ptr_pos) = (Vec::new(), Vec::new());
        if !ptrs.is_empty() {
            let d = (max_ptrs.max(2) - 1) as f32;
            let pp = m.net.ptr_pos(pos.iter().map(|p| p / d).collect())?;
            for (k, p) in ptrs.iter().enumerate() {
                // a 256 pointer is four 64 tokens, each with the pointer's position
                ptr.extend_from_slice(p);
                for _ in 0..4 {
                    ptr_pos.extend_from_slice(&pp[k * 64..(k + 1) * 64]);
                }
            }
        }
        let prep = tc.elapsed();
        let r = m.net.attend(f, &memories, mm_pos, ptr, ptr_pos);
        if std::env::var_os("GEAR_COMP_MATTE_DEBUG").is_some() {
            eprintln!("matte memory: gather {prep:?} attention {:?}", tc.elapsed() - prep);
        }
        r
    }

    /// One step of the model on frame `i`: `points` in model pixels (1024², y down) with their
    /// labels; `prev`: the frame's mask so far (refining).
    fn step(&self, m: &mut Model, i: i32, f: &Feats, points: &[[f32; 3]], prev: Option<&[f32]>, reverse: bool, init: bool) -> Result<Out> {
        let t0 = std::time::Instant::now();
        let pix = if init || self.is_empty() { Pixels::First(&m.no_mem) } else { self.conditioned(m, i, f, reverse)? };
        let t1 = t0.elapsed();
        let (coords, labels) = if points.is_empty() {
            (vec![0.0, 0.0], vec![-1.0])
        } else {
            (points.iter().flat_map(|p| [p[0], p[1]]).collect(), points.iter().map(|p| p[2]).collect())
        };
        let (masks, iou, ptrs, obj) = m.net.decode(pix, f, coords, labels, prev)?;
        let t2 = t0.elapsed();
        let n = LOW * LOW;
        // of the three candidates (a part, a larger part, the whole), the largest: an artist
        // clicks a person, not their jacket (the model would keep the one it is surest of, often
        // a part: on DAVIS 2017 one click went from 0.69 to 0.77, people over plates from 0.37 to
        // 0.96); a part is kept with clicks that remove the rest
        let area = |k: usize| masks[k * n..(k + 1) * n].iter().filter(|&&v| v > 0.0).count();
        let best = || (1..4).max_by_key(|&k| area(k)).unwrap_or(1);
        // a part the artist chose: a car's mirror rather than the car (on a production's renders, eleven
        // parts clicked once went from 0.02 to 0.50 picking the closest of the three)
        let by_size = || {
            let mut k = [1, 2, 3];
            k.sort_by_key(|&k| area(k));
            k
        };
        // one click or none on a mask not drawn yet: the best of the three candidates (and its
        // pointer); more clicks, or a click correcting the mask the frame has (followed or
        // clicked): of the four masks, the one that obeys the most clicks (the object under a
        // positive one, not under a negative one), the single mask when it obeys as many and is
        // stable, else the one the model is surest of (the largest undid a click that removes a
        // part: on DAVIS 2017 five clicks went from 0.78 to 0.80 keeping the single mask, then
        // to 0.81 obeying the clicks, an object that went back to 0.27 at its fifth click 0.78)
        let (k, tok) = if points.len() <= 1 && prev.is_none() {
            let b = self.pick.map_or_else(best, |r| by_size()[r.clamp(1, 3) - 1]);
            (b, b)
        } else {
            let m0 = &masks[..n];
            let inter = m0.iter().filter(|&&v| v > 0.05).count();
            let union = m0.iter().filter(|&&v| v > -0.05).count();
            let stable = union == 0 || inter as f32 / union as f32 >= 0.98;
            let obeys = |k: usize| {
                points
                    .iter()
                    .filter(|p| {
                        let (x, y) = ((p[0] as usize * LOW / SIDE).min(LOW - 1), (p[1] as usize * LOW / SIDE).min(LOW - 1));
                        (masks[k * n + y * LOW + x] > 0.0) == (p[2] > 0.5)
                    })
                    .count()
            };
            let most = (0..4).map(obeys).max().unwrap_or(0);
            let k = if stable && obeys(0) == most { 0 } else { (0..4).filter(|&k| obeys(k) == most).max_by(|&a, &b| iou[a].total_cmp(&iou[b])).unwrap_or(0) };
            (k, 0)
        };
        let low = masks[k * n..(k + 1) * n].to_vec();
        let tpos = m.mm_pos.is_none().then_some(m.tpos.as_slice());
        let (mm, pos) = m.net.remember(f, &low, !points.is_empty(), obj, tpos)?;
        if std::env::var_os("GEAR_COMP_MATTE_DEBUG").is_some() {
            eprintln!("matte step {i}: memory {t1:?} decode {:?} remember {:?}", t2 - t1, t0.elapsed() - t2);
        }
        if pos.is_some() {
            m.mm_pos = pos;
        }
        Ok(Out { low, present: obj > 0.0, iou: iou[k], score: obj, ptr: ptrs[tok * 256..(tok + 1) * 256].to_vec(), mm: std::sync::Arc::new(mm) })
    }

    /// Clicks on frame `i` (all of that frame's clicks, in order, frame pixels y down; label 1
    /// the object, 0 not it): the frame becomes a key. Each click refines the mask of the ones
    /// before, as when they are given one by one.
    pub fn click(&mut self, m: &mut Model, i: i32, img: &Prepared, f: &Feats, points: &[[f32; 3]]) -> Result<Out> {
        self.cond.remove(&i);
        // a frame the model has not answered yet is seen without memory (as a first key)
        let init = !self.seen.contains_key(&i);
        let reverse = self.seen.get(&i).copied().unwrap_or(false);
        let scaled: Vec<[f32; 3]> = points.iter().map(|p| [p[0] * SIDE as f32 / img.w as f32, p[1] * SIDE as f32 / img.h as f32, p[2]]).collect();
        let mut prev = self.non_cond.get(&i).map(|o| o.low.clone());
        let mut out = None;
        for k in 1..=scaled.len() {
            let o = self.step(m, i, f, &scaled[..k], prev.as_deref(), reverse, init)?;
            prev = Some(o.low.clone());
            out = Some(o);
        }
        let Some(o) = out else { bail!("no click") };
        self.non_cond.remove(&i);
        self.cond.insert(i, o.clone());
        self.seen.insert(i, reverse);
        Ok(o)
    }

    /// Follows the object on frame `i` (from `i − 1`, or `i + 1` when `reverse`). A key frame
    /// keeps its own mask.
    pub fn follow(&mut self, m: &mut Model, i: i32, f: &Feats, reverse: bool) -> Result<Out> {
        if let Some(o) = self.cond.get(&i) {
            return Ok(o.clone());
        }
        let o = self.step(m, i, f, &[], None, reverse, false)?;
        self.non_cond.insert(i, o.clone());
        self.seen.insert(i, reverse);
        // what the next frames no longer look at: further than the pointers reach
        let reach = MAX_PTRS as i32;
        self.non_cond.retain(|&t, _| (t - i).abs() <= reach);
        Ok(o)
    }
}
