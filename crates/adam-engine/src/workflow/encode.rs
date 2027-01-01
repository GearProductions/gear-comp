//! Frames on their way to and from an add-on: the colour encoding its task asks for (exact, on the
//! CPU), and EXR half files.

use crate::image_io::InputSpace;
use rayon::prelude::*;
use std::path::Path;

/// What a task takes or gives instead of scene-linear ACEScg: log, or a display's values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    Acescct,
    Srgb,
    Rec709,
}

/// An image: interleaved rgba f32, rows from the top.
#[derive(Clone, Debug, PartialEq)]
pub struct Img {
    pub w: u32,
    pub h: u32,
    pub rgba: Vec<f32>,
}

impl Img {
    pub fn new(w: u32, h: u32, rgba: Vec<f32>) -> Img {
        debug_assert_eq!(rgba.len(), w as usize * h as usize * 4);
        Img { w, h, rgba }
    }

    pub fn solid(w: u32, h: u32, c: [f32; 4]) -> Img {
        Img { w, h, rgba: c.iter().copied().cycle().take(w as usize * h as usize * 4).collect() }
    }
}

/// Transfer function of a display encoding and its inverse: sRGB (IEC 61966-2-1) or the
/// Rec.709 display (BT.1886, gamma 2.4), the same curves `image_io` decodes with.
fn oetf(enc: Encoding, v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    match enc {
        Encoding::Srgb => {
            if v <= 0.003_130_8 {
                v * 12.92
            } else {
                1.055 * v.powf(1.0 / 2.4) - 0.055
            }
        }
        Encoding::Rec709 => v.powf(1.0 / 2.4),
        _ => v,
    }
}

fn display_space(enc: Encoding) -> InputSpace {
    match enc {
        Encoding::Rec709 => InputSpace::Rec709Video,
        _ => InputSpace::Srgb,
    }
}

/// Colours divided by alpha where it is between 0 and 1, so that a non-linear curve applies to
/// the colour itself; `premult` multiplies back.
pub(super) fn unpremult(rgba: &mut [f32]) {
    rgba.par_chunks_exact_mut(4).for_each(|p| {
        let a = p[3];
        if a > 0.0 && a < 1.0 {
            p[0] /= a;
            p[1] /= a;
            p[2] /= a;
        }
    });
}

pub(super) fn premult(rgba: &mut [f32]) {
    rgba.par_chunks_exact_mut(4).for_each(|p| {
        let a = p[3];
        if a > 0.0 && a < 1.0 {
            p[0] *= a;
            p[1] *= a;
            p[2] *= a;
        }
    });
}

fn ocio_config(cfg: Option<&str>) -> Result<&str, String> {
    cfg.ok_or_else(|| "no OCIO config: the ACEScct encoding is unavailable".to_string())
}

/// Scene-linear ACEScg (premultiplied) → an encoding, in place. Display encodings clamp to 0..1
/// (what an 8 / 12-bit file holds).
pub fn encode(img: &mut Img, enc: Encoding, cfg: Option<&str>) -> Result<(), String> {
    match enc {
        Encoding::Acescct => {
            let cfg = ocio_config(cfg)?;
            unpremult(&mut img.rgba);
            adam_ocio::transform_colorspace(cfg, &adam_ocio::ops::scene_linear(cfg), "ACEScct", &mut img.rgba)
                .map_err(|e| format!("OCIO ACEScct: {e}"))?;
            premult(&mut img.rgba);
            Ok(())
        }
        Encoding::Srgb | Encoding::Rec709 => {
            // ACEScg → linear Rec.709 (the inverse of the matrix the decoder uses), then the curve
            let m = crate::dfilm::color::to_f32(&crate::dfilm::color::inv(&display_space(enc).to_acescg()));
            unpremult(&mut img.rgba);
            img.rgba.par_chunks_exact_mut(4).for_each(|p| {
                let c = crate::dfilm::color::apply_f32(&m, [p[0], p[1], p[2]]);
                p[0] = oetf(enc, c[0]);
                p[1] = oetf(enc, c[1]);
                p[2] = oetf(enc, c[2]);
                p[3] = p[3].clamp(0.0, 1.0);
            });
            Ok(())
        }
    }
}

/// An encoding → scene-linear ACEScg (premultiplied), in place: the inverse of `encode`.
pub fn decode(img: &mut Img, enc: Encoding, cfg: Option<&str>) -> Result<(), String> {
    match enc {
        Encoding::Acescct => {
            let cfg = ocio_config(cfg)?;
            unpremult(&mut img.rgba);
            adam_ocio::transform_colorspace(cfg, "ACEScct", &adam_ocio::ops::scene_linear(cfg), &mut img.rgba)
                .map_err(|e| format!("OCIO ACEScct: {e}"))?;
            premult(&mut img.rgba);
            Ok(())
        }
        Encoding::Srgb | Encoding::Rec709 => {
            let space = display_space(enc);
            let m = crate::dfilm::color::to_f32(&space.to_acescg());
            img.rgba.par_chunks_exact_mut(4).for_each(|p| {
                let lin = [space.decode_value(p[0]), space.decode_value(p[1]), space.decode_value(p[2])];
                let c = crate::dfilm::color::apply_f32(&m, lin);
                p[0] = c[0];
                p[1] = c[1];
                p[2] = c[2];
            });
            premult(&mut img.rgba);
            Ok(())
        }
    }
}

/// A colour space of the OCIO config to another, premultiplied both ways; None: scene-linear, what
/// Gear Comp works in.
pub(super) fn through_ocio(img: &mut Img, cfg: Option<&str>, src: Option<&str>, dst: Option<&str>) -> Result<(), String> {
    let cfg = cfg.ok_or_else(|| format!("no OCIO config: the colour space “{}” is unavailable", src.or(dst).unwrap_or_default()))?;
    let linear = adam_ocio::ops::scene_linear(cfg);
    unpremult(&mut img.rgba);
    adam_ocio::transform_colorspace(cfg, src.unwrap_or(&linear), dst.unwrap_or(&linear), &mut img.rgba).map_err(|e| format!("OCIO: {e}"))?;
    premult(&mut img.rgba);
    Ok(())
}

/// Does the frame hold colour above display white (a value a display encoding clips)? Alpha is
/// not looked at; a little headroom is left for rounding.
pub fn above_white(img: &Img) -> bool {
    img.rgba.par_chunks_exact(4).any(|p| p[0] > 1.002 || p[1] > 1.002 || p[2] > 1.002)
}

/// Writes a frame as an EXR half.
pub fn write_exr(path: &Path, img: &Img) -> Result<(), String> {
    adam_exr::write_rgba(path, img.w as usize, img.h as usize, &img.rgba, true).map_err(|e| e.to_string())
}

/// Reads an EXR frame (its R G B, and A when present; 1 otherwise).
pub fn read_exr(path: &Path) -> Result<Img, String> {
    let info = adam_exr::info(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let part = adam_exr::find_beauty_part(&info).ok_or_else(|| format!("{}: no R G B channels", path.display()))?;
    let has_a = info.parts[part].channels.iter().any(|c| c.name == "A");
    let names: &[&str] = if has_a { &["R", "G", "B", "A"] } else { &["R", "G", "B"] };
    let (planes, _) = adam_exr::read_part_channels(path, part, names).map_err(|e| format!("{}: {e}", path.display()))?;
    let (w, h) = (planes[0].width(), planes[0].height());
    let n = w * h;
    if planes.iter().any(|p| p.data.len() != n) {
        return Err(format!("{}: channels of different sizes", path.display()));
    }
    let mut rgba = vec![1f32; n * 4];
    rgba.par_chunks_exact_mut(4).enumerate().for_each(|(i, p)| {
        p[0] = planes[0].data[i];
        p[1] = planes[1].data[i];
        p[2] = planes[2].data[i];
        if has_a {
            p[3] = planes[3].data[i];
        }
    });
    Ok(Img { w: w as u32, h: h as u32, rgba })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &[f32], b: &[f32], tol: f32) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
    }

    #[test]
    fn display_encodings_round_trip() {
        let src = Img::new(2, 1, vec![0.18, 0.05, 0.6, 1.0, 0.2, 0.1, 0.05, 0.5]);
        for enc in [Encoding::Srgb, Encoding::Rec709] {
            let mut e = src.clone();
            encode(&mut e, enc, None).unwrap();
            assert!(e.rgba.iter().all(|v| (0.0..=1.0).contains(v)), "{enc:?}: {:?}", e.rgba);
            decode(&mut e, enc, None).unwrap();
            assert!(close(&e.rgba, &src.rgba, 2e-4), "{enc:?}: {:?}", e.rgba);
        }
        // 18 % grey in ACEScg is about 0.18 linear Rec.709 → 0.46 in sRGB
        let mut g = Img::solid(1, 1, [0.18, 0.18, 0.18, 1.0]);
        encode(&mut g, Encoding::Srgb, None).unwrap();
        assert!((g.rgba[0] - 0.4613).abs() < 0.01, "{:?}", g.rgba);
        assert!(encode(&mut src.clone(), Encoding::Acescct, None).unwrap_err().contains("OCIO"));
    }

    #[test]
    fn a_frame_keeps_its_values_in_a_file() {
        let d = std::env::temp_dir().join(format!("adam_wf_encode_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let img = Img::new(3, 2, (0..24).map(|i| (i % 7) as f32 / 7.0).collect());
        write_exr(&d.join("a.exr"), &img).unwrap();
        let back = read_exr(&d.join("a.exr")).unwrap();
        assert_eq!((back.w, back.h), (3, 2));
        assert!(close(&back.rgba, &img.rgba, 1e-3));
        let _ = std::fs::remove_dir_all(&d);
    }
}
