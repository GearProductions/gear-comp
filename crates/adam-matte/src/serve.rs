//! The helper program's side of `helper` (feature `serve`): the calls a `remote` net makes,
//! answered by the models in this process. Only the helper program (`gear-comp-masks`) builds
//! this; the application never does.
//!
//! [`Server`] answers with ONNX Runtime (feature `onnx`), or, as a stand-in, with small
//! arithmetic that has the models' shapes and values a test can predict ([`standin`]): the tests
//! of the transport then need no model file and no graphics card.

use crate::helper::{bits, from_bits, Arrays};
use crate::{Feats, LOW, MEM_SIZE, NUM_MASKMEM, SIDE};
use gear_addon::helper::Call;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;

type Answer = Result<Value, String>;

#[cfg(not(all(windows, feature = "onnx")))]
const NO_RUNTIME: &str = "this helper program was built without ONNX Runtime";

/// What the models are replaced by in a stand-in: the same shapes, values computed from the
/// inputs so that a test knows what must come back.
pub mod standin {
    use crate::{LOW, SIDE};

    const HW: usize = 64 * 64;

    thread_local! {
        static ARITHMETIC: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }

    /// Time spent inside the substitute model, separate from the trip to it.
    pub fn timed<T>(f: impl FnOnce() -> T) -> T {
        let start = std::time::Instant::now();
        let out = f();
        ARITHMETIC.set(start.elapsed().as_nanos() as u64);
        out
    }

    pub fn elapsed_ns() -> u64 {
        ARITHMETIC.replace(0)
    }

    fn mean(v: &[f32]) -> f32 {
        if v.is_empty() {
            return 0.0;
        }
        (v.iter().map(|x| *x as f64).sum::<f64>() / v.len() as f64) as f32
    }

    /// (s0 [32, 256²], s1 [64, 128²], feat [256, 64²], pos [256, 64²]) of a picture [3, SIDE²].
    pub fn matte_encode(img: &[f32]) -> [Vec<f32>; 4] {
        let n = img.len().max(1);
        let at = |j: usize, step: usize| img.get((j * step) % n).copied().unwrap_or(0.0);
        [
            (0..32 * 256 * 256).map(|j| at(j, 1) * 0.5).collect(),
            (0..64 * 128 * 128).map(|j| at(j, 3) + 1.0).collect(),
            (0..256 * HW).map(|j| at(j, 7) - 1.0).collect(),
            (0..256 * HW).map(|j| (j % 64) as f32 / 64.0).collect(),
        ]
    }

    /// pix [256, 64²]: the features plus their position plus a number made of the memory.
    pub fn matte_attend(feat: &[f32], pos: &[f32], mem: &[f32], mem_pos: &[f32], ptr: &[f32], ptr_pos: &[f32]) -> Vec<f32> {
        let a = mean(mem) + 2.0 * mean(mem_pos) + 3.0 * mean(ptr) + 4.0 * mean(ptr_pos);
        feat.iter().zip(pos).map(|(f, p)| f + p + a).collect()
    }

    /// (masks 4 × LOW², iou 4, pointers 4 × 256, object score): four discs of growing size
    /// around the first positive click (else the centre of the mask given, else the picture's).
    pub fn matte_decode(pix: &[f32], s0: &[f32], s1: &[f32], coords: &[f32], labels: &[f32], mask_in: Option<&[f32]>) -> (Vec<f32>, Vec<f32>, Vec<f32>, f32) {
        let click = labels.iter().position(|l| *l > 0.5).map(|k| (coords[2 * k] * LOW as f32 / SIDE as f32, coords[2 * k + 1] * LOW as f32 / SIDE as f32));
        let centre = click.or_else(|| {
            let m = mask_in?;
            let (mut sx, mut sy, mut n) = (0f64, 0f64, 0f64);
            for (i, _) in m.iter().enumerate().filter(|(_, v)| **v > 0.0) {
                sx += (i % LOW) as f64;
                sy += (i / LOW) as f64;
                n += 1.0;
            }
            (n > 0.0).then(|| ((sx / n) as f32, (sy / n) as f32))
        });
        let (cx, cy) = centre.unwrap_or((LOW as f32 / 2.0, LOW as f32 / 2.0));
        let mut masks = vec![-4f32; 4 * LOW * LOW];
        for k in 0..4 {
            let r2 = (8.0 * (k + 1) as f32).powi(2);
            for (i, v) in masks[k * LOW * LOW..(k + 1) * LOW * LOW].iter_mut().enumerate() {
                let (dx, dy) = ((i % LOW) as f32 - cx, (i / LOW) as f32 - cy);
                if dx * dx + dy * dy <= r2 {
                    *v = 4.0;
                }
            }
        }
        let m = mean(pix);
        let iou = vec![m, mean(s0), mean(s1), labels.len() as f32];
        let ptr = (0..4 * 256).map(|j| (j / 256) as f32 + (j % 256) as f32 / 256.0 + m).collect();
        (masks, iou, ptr, 1.0 + labels.len() as f32)
    }

    /// (memory [64, 64²], its position encoding [64, 64²]).
    pub fn matte_remember(feat: &[f32], low: &[f32], from_pts: bool, obj: f32) -> (Vec<f32>, Vec<f32>) {
        let cover = low.iter().filter(|v| **v > 0.0).count() as f32 / low.len().max(1) as f32;
        let base = cover + obj * 0.01 + if from_pts { 1.0 } else { 0.0 } + mean(feat);
        ((0..64 * HW).map(|j| base + (j % 64) as f32 * 0.001).collect(), (0..64 * HW).map(|j| (j % HW) as f32 / HW as f32).collect())
    }

    /// pos [n, 64].
    pub fn matte_ptr_pos(t: &[f32]) -> Vec<f32> {
        t.iter().flat_map(|t| (0..64).map(move |k| t + k as f32 / 64.0)).collect()
    }

    use crate::crypto::{MASK, SIDE as CSIDE};

    /// What the stand-in keeps of a picture [3, 1008²] in bytes: each channel at MASK².
    pub fn crypto_encode(img: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; 3 * MASK * MASK];
        for c in 0..3 {
            for y in 0..MASK {
                for x in 0..MASK {
                    out[c * MASK * MASK + y * MASK + x] = img.get(c * CSIDE * CSIDE + (y * CSIDE / MASK) * CSIDE + x * CSIDE / MASK).copied().unwrap_or(0);
                }
            }
        }
        out
    }

    /// What `n` prompts find: prompt `k` has its score in the first of its text features and a
    /// colour channel in the second, and finds where that channel is over one half, when its
    /// score reaches the threshold and its first token is not masked out.
    pub fn crypto_decode(feats: &[u8], mask: &[u8], features: &[f32], threshold: f32) -> Vec<(usize, f32, Vec<f32>)> {
        let n = mask.len() / 32;
        (0..n)
            .filter_map(|k| {
                let (score, channel) = (features[k * 32 * 256], features[k * 32 * 256 + 1].max(0.0) as usize % 3);
                let m: Vec<f32> = feats[channel * MASK * MASK..(channel + 1) * MASK * MASK].iter().map(|v| if *v > 127 { 1.0 } else { 0.0 }).collect();
                (score >= threshold && mask[k * 32] != 0 && m.iter().any(|v| *v > 0.0)).then_some((k, score, m))
            })
            .collect()
    }

    /// Click features: image embeddings [256, 72²], high res features [32, 288²] and [64, 144²].
    pub fn crypto_encode_clic(img: &[u8]) -> [Vec<f32>; 3] {
        let m = img.iter().map(|v| *v as f64).sum::<f64>() as f32 / img.len().max(1) as f32 / 255.0;
        let ramp = |n: usize, s: f32| (0..n).map(|j| (j % 251) as f32 * s + m).collect::<Vec<f32>>();
        [ramp(256 * 72 * 72, 0.01), ramp(32 * MASK * MASK, 0.02), ramp(64 * (MASK / 2) * (MASK / 2), 0.03)]
    }

    /// A mask (logits, MASK²): the hint, raised by a number made of the features and the
    /// number of points, and by 10 under each point labelled inside.
    pub fn crypto_decode_clic(f: &[Vec<f32>; 3], points: &[f32], labels: &[f32], hint: &[f32]) -> Vec<f32> {
        let a = mean(&f[0]) + mean(&f[1]) + mean(&f[2]) + labels.len() as f32;
        let mut out: Vec<f32> = hint.iter().map(|h| h + a).collect();
        for (k, l) in labels.iter().enumerate().filter(|(_, l)| **l > 0.5) {
            let (x, y) = (((points[2 * k] * MASK as f32 / CSIDE as f32) as usize).min(MASK - 1), ((points[2 * k + 1] * MASK as f32 / CSIDE as f32) as usize).min(MASK - 1));
            out[y * MASK + x] += 10.0 * l;
        }
        out
    }

    /// The alpha of a square [4, side²]: its trimap, clamped.
    pub fn crypto_matte(x: &[f32]) -> Vec<f32> {
        let n = x.len() / 4;
        x[3 * n..].iter().map(|v| v.clamp(0.0, 1.0)).collect()
    }

    /// The alpha of a picture [3, 2048²]: its first channel, halved and raised by one half.
    pub fn edges_run(x: &[f32]) -> Vec<f32> {
        let n = x.len() / 3;
        x[..n].iter().map(|v| (v * 0.5 + 0.5).clamp(0.0, 1.0)).collect()
    }
}

struct StandIn;

impl crate::InProcess for StandIn {
    fn encode(&mut self, img: &[f32]) -> anyhow::Result<Feats> {
        let [s0, s1, feat, pos] = standin::timed(|| standin::matte_encode(img));
        Ok(Feats { s0, s1, feat, pos, kept: None })
    }

    fn attend(&mut self, f: &Feats, mem: Vec<f32>, mem_pos: Vec<f32>, ptr: Vec<f32>, ptr_pos: Vec<f32>) -> anyhow::Result<Vec<f32>> {
        Ok(standin::timed(|| standin::matte_attend(&f.feat, &f.pos, &mem, &mem_pos, &ptr, &ptr_pos)))
    }

    fn decode(&mut self, pix: Vec<f32>, f: &Feats, coords: Vec<f32>, labels: Vec<f32>, mask_in: Option<&[f32]>) -> anyhow::Result<crate::Decoded> {
        Ok(standin::timed(|| standin::matte_decode(&pix, &f.s0, &f.s1, &coords, &labels, mask_in)))
    }

    fn remember(&mut self, f: &Feats, low: &[f32], from_pts: bool, obj: f32) -> anyhow::Result<(Vec<f32>, Vec<f32>)> {
        Ok(standin::timed(|| standin::matte_remember(&f.feat, low, from_pts, obj)))
    }

    fn ptr_pos(&mut self, t: Vec<f32>) -> anyhow::Result<Vec<f32>> {
        Ok(standin::timed(|| standin::matte_ptr_pos(&t)))
    }
}

enum Crypto {
    #[cfg(all(windows, feature = "onnx"))]
    Real(crate::crypto::local::Net),
    StandIn { hd: bool },
}

enum CryptoFeats {
    #[cfg(all(windows, feature = "onnx"))]
    Real(crate::crypto::local::Feats),
    StandIn(Vec<u8>),
}

enum Edges {
    #[cfg(all(windows, feature = "onnx"))]
    Real(crate::birefnet::local::Net),
    StandIn,
}

/// The Matte, Auto Cryptomatte and edge models of one helper process.
pub struct Server {
    arrays: Arrays,
    stand_in: bool,
    matte: Option<Box<dyn crate::InProcess>>,
    pixels: HashMap<u64, Vec<f32>>,
    memories: HashMap<u64, Vec<f32>>,
    feats: HashMap<u64, Feats>,
    crypto: Option<Crypto>,
    crypto_feats: HashMap<u64, CryptoFeats>,
    clic: HashMap<u64, [Vec<f32>; 3]>,
    edges: Option<Edges>,
    next: u64,
}

impl Arrays {
    pub fn request(&mut self, call: &Call) -> Result<(), String> {
        self.begin(call.session_dir(), false).map_err(text)
    }

    pub fn input(&mut self, call: &Call, key: &str) -> Result<Vec<f32>, String> {
        self.take(call.params, key, "f32").map_err(text)
    }

    fn bytes(&mut self, call: &Call, key: &str) -> Result<Vec<u8>, String> {
        self.take(call.params, key, "u8").map_err(text)
    }

    pub fn output(&mut self, data: &[f32]) -> Answer {
        self.put("f32", &[data.len()], bytemuck::cast_slice(data)).map_err(text)
    }
}

fn text(e: anyhow::Error) -> String {
    format!("{e:#}")
}

fn number(call: &Call, key: &str) -> Result<u64, String> {
    call.params.get(key).and_then(Value::as_u64).ok_or_else(|| format!("{}: no « {key} »", call.method))
}

fn path(call: &Call, key: &str) -> Result<PathBuf, String> {
    call.params.get(key).and_then(Value::as_str).map(PathBuf::from).ok_or_else(|| format!("{}: no « {key} »", call.method))
}

/// The handles of a `release` call.
pub fn released(call: &Call) -> Vec<u64> {
    call.params.get("handles").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).collect()).unwrap_or_default()
}

const GONE: &str = "what was kept for this frame is gone (released, or made by another process)";

impl Server {
    /// `stand_in`: answer with [`standin`] instead of the models.
    pub fn new(stand_in: bool) -> Server {
        Server {
            arrays: Arrays::default(),
            stand_in,
            matte: None,
            pixels: HashMap::new(),
            memories: HashMap::new(),
            feats: HashMap::new(),
            crypto: None,
            crypto_feats: HashMap::new(),
            clic: HashMap::new(),
            edges: None,
            next: 0,
        }
    }

    /// What is kept right now, including memories and fused features: for the tests of `release`.
    pub fn kept(&self) -> usize {
        self.feats.len() + self.pixels.len() + self.memories.len() + self.crypto_feats.len() + self.clic.len()
    }

    /// Answers a call of the Matte, Auto Cryptomatte or edge model; None for any other method.
    pub fn call(&mut self, call: &Call) -> Option<Answer> {
        let (group, _) = call.method.split_once('.')?;
        Some(match group {
            "matte" => self.matte(call),
            "crypto" => self.crypto(call),
            "edges" => self.edges(call),
            _ => return None,
        })
    }

    fn matte(&mut self, call: &Call) -> Answer {
        let arrays = &mut self.arrays;
        arrays.request(call)?;
        if call.method == "matte.load" {
            let dir = path(call, "dir")?;
            self.feats.clear();
            self.pixels.clear();
            self.memories.clear();
            self.matte = None;
            self.matte = Some(if self.stand_in {
                let _ = dir;
                Box::new(StandIn)
            } else {
                #[cfg(all(windows, feature = "onnx"))]
                {
                    Box::new(crate::local::Net::load(&dir).map_err(text)?)
                }
                #[cfg(not(all(windows, feature = "onnx")))]
                return Err(NO_RUNTIME.into());
            });
            return Ok(json!({}));
        }
        if call.method == "matte.release" {
            for h in released(call) {
                self.feats.remove(&h);
                self.pixels.remove(&h);
                self.memories.remove(&h);
            }
            return Ok(json!({}));
        }
        let Some(model) = self.matte.as_mut() else { return Err("the Matte model is not loaded".into()) };
        let next = &mut self.next;
        match call.method {
            "matte.encode" => {
                let img = arrays.input(call, "image")?;
                if img.len() != 3 * SIDE * SIDE {
                    return Err(format!("matte.encode: a picture of {} values, {} expected", img.len(), 3 * SIDE * SIDE));
                }
                let f = model.encode(&img).map_err(text)?;
                *next += 1;
                self.feats.insert(*next, f);
                Ok(json!({ "feats": *next }))
            }
            // Only the function-by-function tests read these arrays back.
            "matte.inspect" => {
                let h = number(call, "handle")?;
                let data = self.feats.get(&h).map(|f| &f.feat).or_else(|| self.pixels.get(&h)).ok_or(GONE)?;
                Ok(json!({ "data": arrays.output(data)? }))
            }
            "matte.restore" => {
                let data = arrays.input(call, "data")?;
                if data.len() != MEM_SIZE && data.len() != NUM_MASKMEM * MEM_SIZE {
                    return Err("matte.restore: unexpected memory size".into());
                }
                *next += 1;
                self.memories.insert(*next, data);
                Ok(json!({ "memory": *next }))
            }
            "matte.attend" => {
                let f = self.feats.get(&number(call, "feats")?).ok_or(GONE)?;
                let positions = self.memories.get(&number(call, "positions")?).filter(|p| p.len() == NUM_MASKMEM * MEM_SIZE).ok_or(GONE)?;
                let handles: Vec<(u64, usize)> = serde_json::from_value(call.params["memories"].clone()).map_err(|e| e.to_string())?;
                let mut memories = Vec::with_capacity(handles.len());
                for (h, tp) in handles {
                    let m = self.memories.get(&h).filter(|m| m.len() == MEM_SIZE && tp < NUM_MASKMEM).ok_or(GONE)?;
                    memories.push((m.as_slice(), tp));
                }
                let (mem, mem_pos) = crate::join(memories.into_iter(), positions);
                let (ptr, ptr_pos) = (arrays.input(call, "ptr")?, arrays.input(call, "ptr_pos")?);
                let pix = model.attend(f, mem, mem_pos, ptr, ptr_pos).map_err(text)?;
                *next += 1;
                self.pixels.insert(*next, pix);
                Ok(json!({ "pix": *next }))
            }
            "matte.decode" => {
                let f = self.feats.get(&number(call, "feats")?).ok_or(GONE)?;
                let pix = if let Some(h) = call.params["pix"].as_u64() {
                    self.pixels.remove(&h).ok_or(GONE)?
                } else {
                    let no_mem = arrays.input(call, "no_mem")?;
                    if no_mem.len() != 256 {
                        return Err("matte.decode: unexpected embedding size".into());
                    }
                    crate::first(f, &no_mem)
                };
                let (coords, labels) = (arrays.input(call, "coords")?, arrays.input(call, "labels")?);
                let mask_in = call.params.get("mask_in").map(|_| arrays.input(call, "mask_in")).transpose()?;
                if coords.len() != 2 * labels.len() || mask_in.as_ref().is_some_and(|m| m.len() != LOW * LOW) {
                    return Err("matte.decode: clicks or mask of another shape".into());
                }
                let (masks, iou, ptr, obj) = model.decode(pix, f, coords, labels, mask_in.as_deref()).map_err(text)?;
                Ok(json!({ "masks": arrays.output(&masks)?, "iou": arrays.output(&iou)?, "ptr": arrays.output(&ptr)?, "obj": bits(obj) }))
            }
            "matte.remember" => {
                let f = self.feats.get(&number(call, "feats")?).ok_or(GONE)?;
                let low = arrays.input(call, "mask")?;
                let tpos = call.params.get("tpos").map(|_| arrays.input(call, "tpos")).transpose()?;
                if low.len() != LOW * LOW || tpos.as_ref().is_some_and(|t| t.len() != NUM_MASKMEM * 64) {
                    return Err("matte.remember: unexpected mask or temporal encoding size".into());
                }
                let from_pts = call.params.get("from_pts").and_then(Value::as_bool).unwrap_or(false);
                let obj = from_bits(&call.params["obj"], "obj").map_err(text)?;
                let (mm, pos) = model.remember(f, &low, from_pts, obj).map_err(text)?;
                if mm.len() != MEM_SIZE || pos.len() != MEM_SIZE {
                    return Err("matte.remember: unexpected memory size".into());
                }
                let tokens = crate::tokens(&mm, 64);
                *next += 1;
                let handle = *next;
                let mut answer = json!({ "memory": handle, "tokens": arrays.output(&tokens)? });
                if let Some(t) = tpos {
                    answer["maskmem_pos"] = arrays.output(&pos)?;
                    *next += 1;
                    answer["positions"] = json!(*next);
                    self.memories.insert(*next, crate::positions(&pos, &t));
                }
                self.memories.insert(handle, tokens);
                Ok(answer)
            }
            "matte.ptr_pos" => {
                let t = arrays.input(call, "t")?;
                let pos = model.ptr_pos(t).map_err(text)?;
                Ok(json!({ "pos": arrays.output(&pos)? }))
            }
            other => Err(format!("unknown method {other}")),
        }
    }

    fn crypto(&mut self, call: &Call) -> Answer {
        let arrays = &mut self.arrays;
        arrays.request(call)?;
        use crate::crypto::{MASK, SIDE as CSIDE};
        if call.method == "crypto.load" {
            let dir = path(call, "dir")?;
            let gpu = call.params.get("gpu").and_then(Value::as_bool).unwrap_or(true);
            self.crypto_feats.clear();
            self.clic.clear();
            self.crypto = None;
            let model = if self.stand_in {
                let _ = gpu;
                // the stand-in has the HD edges when the folder has their two files, as the model
                Crypto::StandIn { hd: crate::crypto::HD_FILES.iter().all(|f| dir.join(f).is_file()) }
            } else {
                #[cfg(all(windows, feature = "onnx"))]
                {
                    Crypto::Real(crate::crypto::local::Net::load(&dir, gpu).map_err(text)?)
                }
                #[cfg(not(all(windows, feature = "onnx")))]
                return Err(NO_RUNTIME.into());
            };
            let has_hd = match &model {
                #[cfg(all(windows, feature = "onnx"))]
                Crypto::Real(n) => n.has_hd(),
                Crypto::StandIn { hd } => *hd,
            };
            self.crypto = Some(model);
            return Ok(json!({ "has_hd": has_hd }));
        }
        if call.method == "crypto.release" {
            for h in released(call) {
                self.crypto_feats.remove(&h);
                self.clic.remove(&h);
            }
            return Ok(json!({}));
        }
        let Some(model) = self.crypto.as_mut() else { return Err("the Auto Cryptomatte model is not loaded".into()) };
        let next = &mut self.next;
        match call.method {
            "crypto.encode" => {
                let img = arrays.bytes(call, "image")?;
                if img.len() != 3 * CSIDE * CSIDE {
                    return Err(format!("crypto.encode: a picture of {} bytes, {} expected", img.len(), 3 * CSIDE * CSIDE));
                }
                let f = match model {
                    #[cfg(all(windows, feature = "onnx"))]
                    Crypto::Real(n) => CryptoFeats::Real(n.encode(img).map_err(text)?),
                    Crypto::StandIn { .. } => CryptoFeats::StandIn(standin::timed(|| standin::crypto_encode(&img))),
                };
                *next += 1;
                self.crypto_feats.insert(*next, f);
                Ok(json!({ "feats": *next }))
            }
            "crypto.decode" => {
                let f = self.crypto_feats.get(&number(call, "feats")?).ok_or(GONE)?;
                let (mask, features) = (arrays.bytes(call, "mask")?, arrays.input(call, "features")?);
                let n = mask.len() / 32;
                if mask.len() != n * 32 || features.len() != n * 32 * 256 {
                    return Err("crypto.decode: prompts of another shape".into());
                }
                let threshold = from_bits(&call.params["threshold"], "threshold").map_err(text)?;
                let found = match (model, f) {
                    #[cfg(all(windows, feature = "onnx"))]
                    (Crypto::Real(net), CryptoFeats::Real(f)) => {
                        let prompts: Vec<crate::crypto::Prompt> = (0..n)
                            .map(|k| crate::crypto::Prompt { name: String::new(), mask: mask[k * 32..(k + 1) * 32].iter().map(|m| *m != 0).collect(), features: features[k * 32 * 256..(k + 1) * 32 * 256].to_vec() })
                            .collect();
                        net.decode(f, &prompts.iter().collect::<Vec<_>>(), threshold).map_err(text)?
                    }
                    (Crypto::StandIn { .. }, CryptoFeats::StandIn(f)) => standin::timed(|| standin::crypto_decode(f, &mask, &features, threshold)),
                    #[cfg(all(windows, feature = "onnx"))]
                    _ => return Err(GONE.into()),
                };
                let index: Vec<u32> = found.iter().map(|(k, _, _)| *k as u32).collect();
                let scores: Vec<f32> = found.iter().map(|(_, s, _)| *s).collect();
                let mut masks = Vec::with_capacity(found.len() * MASK * MASK);
                for (_, _, m) in &found {
                    if m.len() != MASK * MASK {
                        return Err("crypto.decode: a mask of another size".into());
                    }
                    masks.extend_from_slice(m);
                }
                let index = arrays.put("u32", &[index.len()], bytemuck::cast_slice(&index)).map_err(text)?;
                Ok(json!({ "index": index, "scores": arrays.output(&scores)?, "masks": arrays.output(&masks)? }))
            }
            "crypto.encode_clic" => {
                let img = arrays.bytes(call, "image")?;
                if img.len() != 3 * CSIDE * CSIDE {
                    return Err(format!("crypto.encode_clic: a picture of {} bytes, {} expected", img.len(), 3 * CSIDE * CSIDE));
                }
                let f = match model {
                    #[cfg(all(windows, feature = "onnx"))]
                    Crypto::Real(n) => n.encode_clic(img).map_err(text)?,
                    Crypto::StandIn { .. } => standin::crypto_encode_clic(&img),
                };
                let (f0, f1, f2) = (arrays.output(&f[0])?, arrays.output(&f[1])?, arrays.output(&f[2])?);
                *next += 1;
                let handle = *next;
                // the last ones only: a square's clicks all use them, then the next square's replace them
                self.clic.clear();
                self.clic.insert(handle, f);
                Ok(json!({ "f0": f0, "f1": f1, "f2": f2, "clic": handle }))
            }
            "crypto.decode_clic" => {
                let sent;
                let f = match call.params.get("clic").and_then(Value::as_u64) {
                    Some(h) => self.clic.get(&h).ok_or(GONE)?,
                    None => {
                        sent = [arrays.input(call, "f0")?, arrays.input(call, "f1")?, arrays.input(call, "f2")?];
                        &sent
                    }
                };
                let (points, labels, hint) = (arrays.input(call, "points")?, arrays.input(call, "labels")?, arrays.input(call, "hint")?);
                if points.len() != 2 * labels.len() || hint.len() != MASK * MASK {
                    return Err("crypto.decode_clic: points or hint of another shape".into());
                }
                let mask = match model {
                    #[cfg(all(windows, feature = "onnx"))]
                    Crypto::Real(n) => {
                        let pts: Vec<[f32; 2]> = points.chunks_exact(2).map(|p| [p[0], p[1]]).collect();
                        n.decode_clic(f, &pts, &labels, hint).map_err(text)?
                    }
                    Crypto::StandIn { .. } => standin::crypto_decode_clic(f, &points, &labels, &hint),
                };
                Ok(json!({ "mask": arrays.output(&mask)? }))
            }
            "crypto.matte" => {
                let x = arrays.input(call, "x")?;
                let side = crate::hd::MATTE_TILE;
                if x.len() != 4 * side * side {
                    return Err(format!("crypto.matte: a square of {} values, {} expected", x.len(), 4 * side * side));
                }
                let alpha = match model {
                    #[cfg(all(windows, feature = "onnx"))]
                    Crypto::Real(n) => n.matte(x).map_err(text)?,
                    Crypto::StandIn { .. } => standin::crypto_matte(&x),
                };
                Ok(json!({ "alpha": arrays.output(&alpha)? }))
            }
            other => Err(format!("unknown method {other}")),
        }
    }

    fn edges(&mut self, call: &Call) -> Answer {
        let arrays = &mut self.arrays;
        arrays.request(call)?;
        match call.method {
            "edges.load" => {
                let file = path(call, "file")?;
                self.edges = None;
                self.edges = Some(if self.stand_in {
                    let _ = file;
                    Edges::StandIn
                } else {
                    #[cfg(all(windows, feature = "onnx"))]
                    {
                        Edges::Real(crate::birefnet::local::Net::load(&file).map_err(text)?)
                    }
                    #[cfg(not(all(windows, feature = "onnx")))]
                    return Err(NO_RUNTIME.into());
                });
                Ok(json!({}))
            }
            "edges.release" => Ok(json!({})),
            "edges.run" => {
                let Some(model) = self.edges.as_mut() else { return Err("the edge model is not loaded".into()) };
                let x = arrays.input(call, "x")?;
                let side = crate::birefnet::SIDE;
                if x.len() != 3 * side * side {
                    return Err(format!("edges.run: a picture of {} values, {} expected", x.len(), 3 * side * side));
                }
                let alpha = match model {
                    #[cfg(all(windows, feature = "onnx"))]
                    Edges::Real(n) => n.run(x).map_err(text)?,
                    Edges::StandIn => standin::timed(|| standin::edges_run(&x)),
                };
                Ok(json!({ "alpha": arrays.output(&alpha)? }))
            }
            other => Err(format!("unknown method {other}")),
        }
    }
}

/// The `net` modules themselves, for the tests of the transport: each function of a model
/// through a helper program, whatever this build's features.
pub mod probe {
    use crate::helper::{Kept, Program};
    use anyhow::Result;
    use std::path::Path;
    use std::time::{Duration, Instant};

    pub struct Trip {
        pub method: String,
        pub bytes: usize,
        pub time: Duration,
        start: Instant,
        arithmetic: Duration,
    }

    thread_local! {
        static TRIPS: std::cell::RefCell<Option<Vec<Trip>>> = const { std::cell::RefCell::new(None) };
    }

    /// Record the calls made on this thread, including array I/O on both sides.
    pub fn measure(f: impl FnOnce() -> Result<()>) -> Result<Vec<Trip>> {
        TRIPS.set(Some(Vec::new()));
        let result = f();
        let trips = TRIPS.take().unwrap();
        result?;
        Ok(trips)
    }

    pub(crate) fn begin() {
        TRIPS.with_borrow_mut(|trips| {
            if let Some(trips) = trips {
                trips.push(Trip { start: Instant::now(), method: String::new(), bytes: 0, time: Duration::ZERO, arithmetic: Duration::ZERO });
            }
        });
    }

    pub(crate) fn record(bytes: usize, answer: Option<(&str, &serde_json::Value)>) {
        TRIPS.with_borrow_mut(|trips| {
            if let Some(t) = trips.as_mut().and_then(|v| v.last_mut()) {
                if let Some((method, a)) = answer {
                    t.method = method.to_owned();
                    t.arithmetic = Duration::from_nanos(a["standin_ns"].as_u64().expect("measure with the matching stand-in"));
                }
                t.bytes += bytes;
                t.time = t.start.elapsed() - t.arithmetic;
            }
        });
    }

    fn test_model(net: crate::net::Net) -> crate::Model {
        let tpos = (0..7 * 64).map(|i| i as f32 / 1024.0).collect();
        crate::Model { net, tpos, no_mem: vec![0.2; 256], mm_pos: None, dir: "x".into() }
    }

    pub fn model(program: Program) -> Result<crate::Model> {
        Ok(test_model(crate::net::Net::Remote(crate::remote::Net::load(program, Path::new("x"))?)))
    }

    pub fn model_here() -> crate::Model {
        test_model(crate::net::Net::Here(Box::new(super::StandIn)))
    }

    pub fn connection(model: &mut crate::Model) -> &mut crate::helper::Conn {
        let crate::net::Net::Remote(n) = &mut model.net else { panic!("no helper") };
        &mut n.conn
    }

    pub fn memory(out: &crate::Out) -> (&[f32], &[f32]) {
        (&out.mm.data, &out.ptr)
    }

    pub struct Matte(crate::remote::Net);
    pub struct MatteFeats(crate::Feats);
    pub struct MatteMemory(crate::Memory);

    impl MatteMemory {
        /// An array for which the helper has no copy yet.
        pub fn new(data: Vec<f32>) -> Self {
            Self(crate::Memory::new(data, None))
        }

        pub fn data(&self) -> &[f32] {
            &self.0.data
        }
    }

    #[cfg(all(windows, feature = "onnx"))]
    impl MatteFeats {
        pub fn feat(&self) -> &[f32] {
            &self.0.feat
        }
    }

    impl Matte {
        pub fn load(program: Program, dir: &Path) -> Result<Matte> {
            Ok(Matte(crate::remote::Net::load(program, dir)?))
        }

        pub fn conn(&mut self) -> &mut crate::helper::Conn {
            &mut self.0.conn
        }

        pub fn encode(&mut self, img: &[f32]) -> Result<MatteFeats> {
            Ok(MatteFeats(self.0.encode(img)?))
        }

        pub fn feat(&mut self, f: &MatteFeats) -> Result<Vec<f32>> {
            self.inspect(f.0.kept.as_ref().unwrap())
        }

        pub fn inspect(&mut self, k: &Kept) -> Result<Vec<f32>> {
            let conn = self.conn();
            conn.ready()?;
            let a = conn.call("matte.inspect", serde_json::json!({ "handle": conn.handle(k)? }))?;
            conn.take_f32(&a, "data")
        }

        pub fn attend(&mut self, f: &MatteFeats, mem: &[(&MatteMemory, usize)], pos: &MatteMemory, ptr: Vec<f32>, ptr_pos: Vec<f32>) -> Result<Kept> {
            let memories: Vec<_> = mem.iter().map(|(m, tp)| (&m.0, *tp)).collect();
            self.0.attend(&f.0, &memories, &pos.0, ptr, ptr_pos)
        }

        pub fn decode(&mut self, pix: Kept, f: &MatteFeats, coords: Vec<f32>, labels: Vec<f32>, mask_in: Option<&[f32]>) -> Result<crate::Decoded> {
            self.0.decode(crate::Pixels::There(pix), &f.0, coords, labels, mask_in)
        }

        pub fn first(&mut self, no_mem: &[f32], f: &MatteFeats, coords: Vec<f32>, labels: Vec<f32>) -> Result<crate::Decoded> {
            self.0.decode(crate::Pixels::First(no_mem), &f.0, coords, labels, None)
        }

        pub fn remember(&mut self, f: &MatteFeats, low: &[f32], from_pts: bool, obj: f32) -> Result<(MatteMemory, MatteMemory)> {
            // Adding negative zero preserves the sign of a zero in the raw position.
            let (m, pos) = self.0.remember(&f.0, low, from_pts, obj, Some(&[-0.0; 7 * 64]))?;
            Ok((MatteMemory(m), MatteMemory(pos.unwrap())))
        }

        pub fn ptr_pos(&mut self, t: Vec<f32>) -> Result<Vec<f32>> {
            self.0.ptr_pos(t)
        }
    }

    #[cfg(all(windows, feature = "onnx"))]
    use crate::InProcess;

    /// The Matte model's `net` in this process (ONNX Runtime): what a helper program's answers
    /// are compared with on the same inputs, when the models are there (`tests/real.rs` of the
    /// helper program, which only runs where a variable names the models' folder).
    #[cfg(all(windows, feature = "onnx"))]
    pub struct MatteHere(crate::local::Net);

    #[cfg(all(windows, feature = "onnx"))]
    impl MatteHere {
        pub fn load(dir: &Path) -> Result<MatteHere> {
            Ok(MatteHere(crate::local::Net::load(dir)?))
        }
        pub fn encode(&mut self, img: &[f32]) -> Result<MatteFeats> {
            Ok(MatteFeats(self.0.encode(img)?))
        }
        pub fn attend(&mut self, f: &MatteFeats, mem: Vec<f32>, mem_pos: Vec<f32>, ptr: Vec<f32>, ptr_pos: Vec<f32>) -> Result<Vec<f32>> {
            self.0.attend(&f.0, mem, mem_pos, ptr, ptr_pos)
        }
        pub fn decode(&mut self, pix: Vec<f32>, f: &MatteFeats, coords: Vec<f32>, labels: Vec<f32>, mask_in: Option<&[f32]>) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, f32)> {
            self.0.decode(pix, &f.0, coords, labels, mask_in)
        }
        pub fn remember(&mut self, f: &MatteFeats, low: &[f32], from_pts: bool, obj: f32) -> Result<(Vec<f32>, Vec<f32>)> {
            self.0.remember(&f.0, low, from_pts, obj)
        }
        pub fn ptr_pos(&mut self, t: Vec<f32>) -> Result<Vec<f32>> {
            self.0.ptr_pos(t)
        }
    }

    pub struct Crypto(crate::crypto::remote::Net);
    pub struct CryptoFeats(Kept);

    impl Crypto {
        pub fn load(program: Program, dir: &Path, gpu: bool) -> Result<Crypto> {
            Ok(Crypto(crate::crypto::remote::Net::load(program, dir, gpu)?))
        }
        /// The connection to the helper program, for a test's own calls and timeouts.
        pub fn conn(&mut self) -> &mut crate::helper::Conn {
            &mut self.0.conn
        }
        pub fn has_hd(&self) -> bool {
            self.0.has_hd()
        }
        pub fn encode(&mut self, img: Vec<u8>) -> Result<CryptoFeats> {
            Ok(CryptoFeats(self.0.encode(img)?))
        }
        /// `prompts`: each one's attention mask (32) and text features (32 × 256).
        pub fn decode(&mut self, f: &CryptoFeats, prompts: &[(Vec<bool>, Vec<f32>)], threshold: f32) -> Result<Vec<(usize, f32, Vec<f32>)>> {
            let ps: Vec<crate::crypto::Prompt> = prompts.iter().map(|(m, f)| crate::crypto::Prompt { name: String::new(), mask: m.clone(), features: f.clone() }).collect();
            self.0.decode(&f.0, &ps.iter().collect::<Vec<_>>(), threshold)
        }
        pub fn encode_clic(&mut self, img: Vec<u8>) -> Result<[Vec<f32>; 3]> {
            self.0.encode_clic(img)
        }
        pub fn decode_clic(&mut self, f: &[Vec<f32>; 3], points: &[[f32; 2]], labels: &[f32], hint: Vec<f32>) -> Result<Vec<f32>> {
            self.0.decode_clic(f, points, labels, hint)
        }
        pub fn matte(&mut self, x: Vec<f32>) -> Result<Vec<f32>> {
            self.0.matte(x)
        }
    }

    pub struct Edges(crate::birefnet::remote::Net);

    impl Edges {
        pub fn load(program: Program, file: &Path) -> Result<Edges> {
            Ok(Edges(crate::birefnet::remote::Net::load(program, file)?))
        }
        /// The connection to the helper program, for a test's own calls and timeouts.
        pub fn conn(&mut self) -> &mut crate::helper::Conn {
            &mut self.0.conn
        }
        pub fn run(&mut self, x: Vec<f32>) -> Result<Vec<f32>> {
            self.0.run(x)
        }
    }
}
