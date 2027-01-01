//! Edges of the Auto Cryptomatte's high-quality subjects drawn on this computer: BiRefNet_HR-matting
//! (P. Zheng et al., "Bilateral Reference for High-Resolution Dichotomous Image Segmentation",
//! CAAI Artificial Intelligence Research 2024; code and weights under the MIT licence), a matting
//! model taking a picture at 2048² and giving its foreground's alpha.
//!
//! It takes the whole foreground, not one object: each subject is cut out around its own matte
//! from the analysis (its box with a margin, at the model's 2048², for its pixels), then its alpha
//! is kept within the subject's surroundings; the analysis' objects share the rest
//! (crate::subjects). On a white shoulder against a white wall, its edge rises in under 20 px where
//! the AI mask server's spreads over 100; on hair in the wind it keeps the strands as well.
//!
//! Exported to ONNX (`birefnet_hr_matting_2048.onnx`, input `image` [1, 3, 2048, 2048] RGB
//! normalised as ImageNet, output `alpha` [1, 1, 2048, 2048]) with its deformable convolutions
//! written as standard operations (onnxruntime has no DeformConv); same output as the original to
//! 5e-5. Looked for in `models/birefnet` beside the program, then in the data folder.
//!
//! Run on the processor, on all its cores: on the graphics card (DirectML) it took 48 s a subject
//! against 31 s on the processor, with the card nearly full (24/11/2026, 4090). It looks at the
//! frame as the viewer shows it (`crate::image::display_frame`).

use anyhow::Result;
use rayon::prelude::*;
use std::path::{Path, PathBuf};

/// The model's file.
pub const FILE: &str = "birefnet_hr_matting_2048.onnx";
/// Its picture's side.
pub const SIDE: usize = 2048;
/// Margin around a subject's box, a share of its size (its strands reach out of its matte).
const MARGIN: f32 = 0.12;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// The model's file, beside the program or in the data folder.
pub fn find(data_dir: &Path) -> Option<PathBuf> {
    let mut roots = Vec::new();
    if let Some(d) = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)) {
        roots.push(d.join("models").join("birefnet"));
    }
    roots.push(data_dir.join("models").join("birefnet"));
    roots.into_iter().map(|r| r.join(FILE)).find(|f| f.is_file())
}

/// A subject's box (x0, y0, x1, y1) around its matte (above one half), with `MARGIN`, within the
/// picture; None for an empty matte.
pub fn crop_of(mask: &[f32], w: usize, h: usize) -> Option<(usize, usize, usize, usize)> {
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
    for (i, &v) in mask.iter().enumerate() {
        if v > 0.5 {
            let (x, y) = (i % w, i / w);
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x + 1);
            y1 = y1.max(y + 1);
        }
    }
    if x0 == usize::MAX {
        return None;
    }
    let (mx, my) = (((x1 - x0) as f32 * MARGIN) as usize, ((y1 - y0) as f32 * MARGIN) as usize);
    Some((x0.saturating_sub(mx), y0.saturating_sub(my), (x1 + mx).min(w), (y1 + my).min(h)))
}

/// A subject's surroundings (0..1, w × h): its matte (above one half) grown by 1/70 of the
/// picture's long side, then softened over 1/8 of that (the strands reach that far; the model's
/// alpha of the other foreground objects beyond is not the subject's).
pub fn around(mask: &[f32], w: usize, h: usize) -> Vec<f32> {
    let r = (w.max(h) as f32 / 70.0).max(2.0);
    let set: Vec<bool> = mask.iter().map(|&v| v > 0.5).collect();
    let d2 = crate::hd::distance2(&set, w, h);
    let soft = (r / 8.0).max(1.0);
    d2.par_iter().map(|&d| ((r + soft - d.sqrt()) / soft).clamp(0.0, 1.0)).collect()
}

/// The model's picture of a box of the frame (`disp`: display colours, rgb 0..1 interleaved,
/// w × h): resized to SIDE², planar, normalised.
fn picture(disp: &[f32], w: usize, (x0, y0, x1, y1): (usize, usize, usize, usize)) -> Vec<f32> {
    let (cw, ch) = (x1 - x0, y1 - y0);
    let mut crop = Vec::with_capacity(cw * ch * 3);
    for y in y0..y1 {
        crop.extend_from_slice(&disp[(y * w + x0) * 3..(y * w + x1) * 3]);
    }
    let small = crate::image::resize(&crop, 3, cw, ch, SIDE, SIDE);
    let mut x = vec![0f32; 3 * SIDE * SIDE];
    for i in 0..SIDE * SIDE {
        for c in 0..3 {
            x[c * SIDE * SIDE + i] = (small[i * 3 + c].clamp(0.0, 1.0) - MEAN[c]) / STD[c];
        }
    }
    x
}

/// The model's alpha (SIDE²) put back over its box in a w × h matte, 0 elsewhere.
fn place(alpha: &[f32], w: usize, h: usize, (x0, y0, x1, y1): (usize, usize, usize, usize)) -> Vec<f32> {
    let (cw, ch) = (x1 - x0, y1 - y0);
    let back = crate::image::resize(alpha, 1, SIDE, SIDE, cw, ch);
    let mut out = vec![0f32; w * h];
    out.par_chunks_mut(w).enumerate().skip(y0).take(ch).for_each(|(y, row)| {
        row[x0..x1].copy_from_slice(&back[(y - y0) * cw..(y - y0 + 1) * cw]);
    });
    out
}

/// The model, loaded once for a run of subjects and frames.
pub struct Edges {
    net: net::Net,
    pub file: PathBuf,
}

impl Edges {
    /// On the processor (see the module's notes).
    pub fn load(file: &Path) -> Result<Edges> {
        Ok(Edges { net: net::Net::load(file)?, file: file.to_path_buf() })
    }

    /// A subject's new matte (w × h, 0..1): the model's alpha of its box (`crop_of` its matte
    /// from the analysis), kept within its surroundings (`around`). `disp`: the frame in display
    /// colours at the plate's size. None for an empty matte.
    pub fn subject(&mut self, disp: &[f32], w: usize, h: usize, analysis: &[f32]) -> Result<Option<Vec<f32>>> {
        let Some(b) = crop_of(analysis, w, h) else { return Ok(None) };
        let alpha = self.net.run(picture(disp, w, b))?;
        let mut m = place(&alpha, w, h, b);
        let keep = around(analysis, w, h);
        m.par_iter_mut().zip(keep.par_iter()).for_each(|(v, k)| *v = (*v * k).clamp(0.0, 1.0));
        Ok(Some(m))
    }
}

/// The model in this process, with ONNX Runtime.
#[cfg(all(windows, feature = "onnx"))]
pub(crate) mod local {
    use super::*;
    use ort::session::builder::GraphOptimizationLevel;
    use ort::session::Session;
    use ort::value::Tensor;

    pub struct Net {
        s: Session,
    }

    impl Net {
        pub fn load(file: &Path) -> Result<Net> {
            // ONNX Runtime takes all the processor's cores by itself (the same 32 s as when told
            // to use all 64 threads)
            let s = Session::builder()?.with_optimization_level(GraphOptimizationLevel::Level3)?.commit_from_file(file)?;
            Ok(Net { s })
        }

        /// The alpha (SIDE²) of a picture (planar, normalised, 3 × SIDE²).
        pub fn run(&mut self, x: Vec<f32>) -> Result<Vec<f32>> {
            let o = self.s.run(ort::inputs!["image" => Tensor::from_array(([1usize, 3, SIDE, SIDE], x))?])?;
            let v = o.get("alpha").ok_or_else(|| anyhow::anyhow!("the edge model has no output « alpha » (another export?)"))?;
            let (_, data) = v.try_extract_tensor::<f32>()?;
            anyhow::ensure!(data.len() == SIDE * SIDE, "the edge model gave {} values, not {}²", data.len(), SIDE);
            Ok(data.to_vec())
        }
    }
}

/// The model in a helper program (`crate::helper`).
pub(crate) mod remote {
    use super::*;
    use crate::helper::{Conn, Program, SLOW_CALL_TIMEOUT};
    use serde_json::json;

    pub struct Net {
        pub(crate) conn: Conn,
    }

    impl Net {
        pub fn load(program: Program, file: &Path) -> Result<Net> {
            let mut conn = Conn::new(program, "the masks add-on", "edges.release");
            // on the processor: a subject takes half a minute on a fast machine
            conn.call_timeout = SLOW_CALL_TIMEOUT;
            conn.load("edges.load", json!({ "file": file }))?;
            Ok(Net { conn })
        }

        pub fn run(&mut self, x: Vec<f32>) -> Result<Vec<f32>> {
            self.conn.ready()?;
            let params = json!({ "x": self.conn.put_f32(&[1, 3, SIDE, SIDE], &x)? });
            let a = self.conn.call("edges.run", params)?;
            let alpha = self.conn.take_f32(&a, "alpha")?;
            anyhow::ensure!(alpha.len() == SIDE * SIDE, "the edge model gave {} values, not {}²", alpha.len(), SIDE);
            Ok(alpha)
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
        pub fn load(file: &Path) -> Result<Net> {
            if let Some(program) = crate::helper::helper(crate::helper::EDGES) {
                return Ok(Net::Remote(remote::Net::load(program, file)?));
            }
            #[cfg(all(windows, feature = "onnx"))]
            { Ok(Net::Local(local::Net::load(file)?)) }
            #[cfg(not(all(windows, feature = "onnx")))]
            { Err(crate::no_runtime_error("the subjects' edge model", crate::helper::EDGES)) }
        }
        pub fn run(&mut self, x: Vec<f32>) -> Result<Vec<f32>> {
            match self {
                #[cfg(all(windows, feature = "onnx"))]
                Net::Local(n) => n.run(x),
                Net::Remote(n) => n.run(x),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_and_surroundings_follow_the_matte() {
        let (w, h) = (100, 50);
        let mut m = vec![0f32; w * h];
        for y in 10..20 {
            for x in 40..60 {
                m[y * w + x] = 1.0;
            }
        }
        // 20 × 10 with 12 % margins (2 and 1 pixels)
        assert_eq!(crop_of(&m, w, h), Some((38, 9, 62, 21)));
        assert_eq!(crop_of(&vec![0.0; w * h], w, h), None);
        let a = around(&m, w, h);
        // inside and just outside the matte: kept; far away: not
        assert_eq!(a[15 * w + 50], 1.0);
        assert_eq!(a[15 * w + 61], 1.0);
        assert_eq!(a[15 * w + 90], 0.0);
        assert_eq!(a[45 * w + 50], 0.0);
    }

    #[test]
    fn placed_back_where_it_was_cut() {
        let (w, h) = (64, 32);
        let alpha = vec![0.5f32; SIDE * SIDE];
        let m = place(&alpha, w, h, (10, 4, 30, 20));
        assert!((m[10 * w + 20] - 0.5).abs() < 1e-4);
        assert_eq!(m[2 * w + 20], 0.0);
        assert_eq!(m[10 * w + 40], 0.0);
    }
}
