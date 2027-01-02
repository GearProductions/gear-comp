//! Camera RAW (CR2, CR3, NEF, ARW, RAF, DNG…):
//! - reading: the replaceable decoding library gear_raw.dll (rawler, LGPL-2.1, loaded at
//!   runtime by gear-raw-loader: decoding, black / white, camera white balance, colour
//!   matrix); crop from the camera database beside the program (`data/cameras.xml`) when it
//!   is there, otherwise rawler's;
//! - preparation: (raw − black) / (white − black), per pattern position;
//! - the Bayer pattern is stored as half-resolution "quads" (R, G1, G2, B), rotated according to
//!   EXIF: the display pyramid stays correct (only photosites of the same colour are
//!   averaged);
//! - development: white balance, highlights, standard camera matrix (DNG, D65) to ACEScg.
//!   The full-resolution picture is the Gear demosaicing's (`raw_gear`), made once when a Read
//!   opens its file. From the quads themselves (the Raw node, a Read told to be fast, the
//!   picture shown while the Gear demosaicing computes or after it failed) one quad is one
//!   pixel: half resolution, enlarged to the full size. There is no other demosaicing here.

use crate::dfilm::color::{self, M3};
use anyhow::{bail, Result};
use gear_raw_loader::{RawDecoded, RawLayout, RawPixels};
use std::path::Path;

pub const RAW_EXTENSIONS: [&str; 17] =
    ["cr2", "cr3", "crw", "nef", "nrw", "arw", "srf", "sr2", "raf", "orf", "rw2", "pef", "dng", "iiq", "3fr", "fff", "erf"];

pub fn is_raw_path(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| RAW_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
}

/// What needs to be known about a RAW to develop it.
#[derive(Clone, Debug)]
pub struct RawMeta {
    pub make: String,
    pub model: String,
    /// Full-resolution size (after crop and orientation; even).
    pub width: u32,
    pub height: u32,
    /// Position (x, y) of R, G1, G2, B in the 2×2 quad.
    pub pos: [[u32; 2]; 4],
    /// Camera white balance (green = 1).
    pub wb: [f32; 3],
    /// XYZ → camera matrix (DNG, D65 illuminant).
    pub xyz_to_cam: M3,
    pub iso: u32,
    pub shutter: String,
    pub fnumber: f32,
    pub orientation: u16,
    /// Bits per photosite in the file (0: unknown).
    pub bits: u32,
    /// Already camera RGB at full resolution (a linear DNG, or an X-Trans sensor demosaiced when
    /// read): the source holds one "quad" (R, G, G, B) per pixel instead of one per 2 × 2.
    pub linear: bool,
}

impl RawMeta {
    /// Size of the source's quad image: half resolution for a Bayer mosaic, full for linear RGB.
    pub fn quad_size(&self) -> (u32, u32) {
        if self.linear {
            (self.width, self.height)
        } else {
            (self.width / 2, self.height / 2)
        }
    }

    /// Colour (0 R, 1 G, 2 B) of full-resolution photosite (x, y).
    pub fn color_at(&self, x: u32, y: u32) -> usize {
        let k = self.chan_at(x, y);
        [0, 1, 1, 2][k]
    }

    /// Quad channel (0 R, 1 G1, 2 G2, 3 B) of photosite (x, y).
    pub fn chan_at(&self, x: u32, y: u32) -> usize {
        let (dx, dy) = (x & 1, y & 1);
        self.pos.iter().position(|p| p[0] == dx && p[1] == dy).unwrap_or(1)
    }

    /// "Daylight" white balance (D65): the one that makes D65 white neutral.
    pub fn wb_daylight(&self) -> [f32; 3] {
        let d65 = [0.3127 / 0.3290, 1.0, (1.0 - 0.3127 - 0.3290) / 0.3290];
        let cam = color::apply(&self.xyz_to_cam, d65);
        let g = cam[1].max(1e-9);
        [(g / cam[0].max(1e-9)) as f32, 1.0, (g / cam[2].max(1e-9)) as f32]
    }

    /// Camera (white-balanced) → XYZ D65, the "standard matrix" way: primaries from the
    /// inverse DNG matrix, camera white (1, 1, 1) = D65.
    pub fn cam_to_xyz(&self) -> M3 {
        let imat = color::inv(&self.xyz_to_cam);
        let d65 = [0.3127 / 0.3290, 1.0, (1.0 - 0.3127 - 0.3290) / 0.3290];
        // columns reduced to their chromaticities, then scaled so that (1,1,1) → D65
        let mut prim = [[0.0f64; 3]; 3];
        for k in 0..3 {
            let n = imat[0][k] + imat[1][k] + imat[2][k];
            for r in 0..3 {
                prim[r][k] = imat[r][k] / n;
            }
        }
        let s = color::apply(&color::inv(&prim), d65);
        let mut m = prim;
        for r in 0..3 {
            for k in 0..3 {
                m[r][k] *= s[k];
            }
        }
        m
    }

    /// Camera → ACEScg (Bradford adaptation D65 → ACES white, like Gear Comp's images).
    pub fn cam_to_acescg(&self) -> M3 {
        let ap1 = color::rgb_to_xyz([(0.713, 0.293), (0.165, 0.830), (0.128, 0.044)], (0.32168, 0.33767));
        let aces_white = [0.32168 / 0.33767, 1.0, (1.0 - 0.32168 - 0.33767) / 0.33767];
        let d65 = [0.3127 / 0.3290, 1.0, (1.0 - 0.3127 - 0.3290) / 0.3290];
        color::mul(&color::inv(&ap1), &color::mul(&color::adaptation(d65, aces_white), &self.cam_to_xyz()))
    }
}

/// Crop from the camera database (`cameras.xml`: one `<Camera make model>` per camera with a
/// `<Crop x y width height>`): (x, y, width, height), width / height ≤ 0 counted from the right
/// / bottom edge. The file named by `GEAR_COMP_CAMERAS_XML`, else `data/cameras.xml` beside the
/// program; without either, None.
fn listed_crop(make: &str, model: &str) -> Option<(i64, i64, i64, i64)> {
    use std::sync::OnceLock;
    static XML: OnceLock<Option<String>> = OnceLock::new();
    let xml = XML
        .get_or_init(|| {
            let mut paths: Vec<std::path::PathBuf> = crate::install::find("data/cameras.xml").into_iter().collect();
            if let Ok(p) = std::env::var("GEAR_COMP_CAMERAS_XML") {
                paths.insert(0, p.into());
            }
            paths.iter().find_map(|p| std::fs::read_to_string(p).ok())
        })
        .as_ref()?;
    let attr = |tag: &str, name: &str| -> Option<String> {
        let k = tag.find(&format!(" {name}=\""))? + name.len() + 3;
        Some(tag[k..k + tag[k..].find('"')?].to_string())
    };
    let mut rest = xml.as_str();
    while let Some(i) = rest.find("<Camera ") {
        rest = &rest[i..];
        let tag_end = rest.find('>')?;
        let tag = &rest[..tag_end];
        let end = rest.find("</Camera>").unwrap_or(rest.len());
        let body = &rest[..end];
        rest = &rest[tag_end..];
        if attr(tag, "make").as_deref() != Some(make) || attr(tag, "model").as_deref() != Some(model) || attr(tag, "mode").is_some_and(|m| !m.is_empty()) {
            continue;
        }
        let c = body.find("<Crop ")?;
        let ctag = &body[c..c + body[c..].find('>')?];
        let num = |n: &str| attr(ctag, n).and_then(|v| v.parse::<i64>().ok());
        return Some((num("x")?, num("y")?, num("width")?, num("height")?));
    }
    None
}

/// The crop of a decoded RAW: the camera database's if the camera is listed, otherwise rawler's
/// (recommended crop, otherwise active area). (x, y, width, height), inside the image.
fn crop_of(raw: &RawDecoded) -> (i64, i64, i64, i64) {
    let (fw, fh) = (raw.raw_width as i64, raw.raw_height as i64);
    let (cx, cy, cw, ch) = match listed_crop(&raw.make, &raw.model) {
        Some((x, y, w, h)) => (x, y, if w <= 0 { fw - x + w } else { w }, if h <= 0 { fh - y + h } else { h }),
        None => match raw.crop_area.or(raw.active_area) {
            Some(r) => (r.x as i64, r.y as i64, r.w as i64, r.h as i64),
            None => (0, 0, fw, fh),
        },
    };
    let (cx, cy) = (cx.clamp(0, (fw - 1).max(0)), cy.clamp(0, (fh - 1).max(0)));
    (cx, cy, cw.min(fw - cx).max(1), ch.min(fh - cy).max(1))
}

/// The settings every RAW gives (EXIF, colour matrix, white balance), `quads` its image.
fn meta_of(raw: &RawDecoded, width: u32, height: u32, pos: [[u32; 2]; 4], linear: bool) -> RawMeta {
    let m = &raw.xyz_to_cam;
    let xyz_to_cam = if raw.has_color_matrix {
        [[m[0][0] as f64, m[0][1] as f64, m[0][2] as f64], [m[1][0] as f64, m[1][1] as f64, m[1][2] as f64], [m[2][0] as f64, m[2][1] as f64, m[2][2] as f64]]
    } else {
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    };
    let mut meta = RawMeta {
        make: raw.make.clone(),
        model: raw.model.clone(),
        width,
        height,
        pos,
        wb: [raw.wb_coeffs[0], raw.wb_coeffs[1], raw.wb_coeffs[2]],
        xyz_to_cam,
        iso: raw.iso,
        shutter: raw.exposure.map(|(n, d)| if n >= d { format!("{} s", n as f32 / d.max(1) as f32) } else { format!("1/{} s", (d as f32 / n.max(1) as f32).round()) }).unwrap_or_default(),
        fnumber: raw.fnumber.map(|(n, d)| n as f32 / d.max(1) as f32).unwrap_or(0.0),
        orientation: raw.orientation,
        bits: raw.bits_per_sample,
        linear,
    };
    let mut wb = meta.wb;
    if !wb.iter().all(|v| v.is_finite() && *v > 0.0) {
        wb = meta.wb_daylight();
    }
    let g = wb[1];
    meta.wb = [wb[0] / g, 1.0, wb[2] / g];
    meta
}

/// A RAW that is not a 2 × 2 Bayer mosaic, read as full-resolution camera RGB (black 0, white 1):
/// a linear DNG (three values per pixel, already demosaiced), or an X-Trans sensor (6 × 6 pattern)
/// demosaiced by the decoding library (Markesteijn, one pass) over rawler's crop. The image is then
/// cut to `crop_of` (the camera database's crop when the camera is listed). Each pixel becomes a quad
/// (R, G, G, B).
fn read_raw_linear(path: &Path, raw: RawDecoded) -> Result<(RawMeta, Vec<[f32; 4]>)> {
    let RawPixels::F32(d) = &raw.pixels else {
        bail!("{}: linear RAW without float samples", path.display());
    };
    let (bx, by, bw, bh) = (raw.buffer_x as i64, raw.buffer_y as i64, raw.width as i64, raw.height as i64);
    if bw <= 0 || bh <= 0 {
        bail!("{}: empty image", path.display());
    }
    let (cx, cy, cw, ch) = crop_of(&raw);
    // the crop, inside the decoded buffer
    let x0 = cx.clamp(bx, bx + bw - 1);
    let y0 = cy.clamp(by, by + bh - 1);
    let w = (cx + cw).min(bx + bw) - x0;
    let h = (cy + ch).min(by + bh) - y0;
    if w <= 0 || h <= 0 {
        bail!("{}: empty crop", path.display());
    }
    let mut quads = Vec::with_capacity((w * h) as usize);
    for y in y0..y0 + h {
        for x in x0..x0 + w {
            let i = (((y - by) * bw + (x - bx)) * 3) as usize;
            quads.push([d[i], d[i + 1], d[i + 1], d[i + 2]]);
        }
    }
    let pos = [[0, 0], [1, 0], [0, 1], [1, 1]];
    let mut meta = meta_of(&raw, w as u32, h as u32, pos, true);
    let (quads, nw, nh, _) = orient(quads, w as usize, h as usize, pos, meta.orientation);
    meta.width = nw as u32;
    meta.height = nh as u32;
    Ok((meta, quads))
}

/// Reads a RAW through the decoding library (gear_raw.dll): metadata + normalized quads
/// (R, G1, G2, B) (black 0, white 1), oriented. A Bayer mosaic gives half-resolution quads; a
/// linear DNG or an X-Trans sensor full-resolution RGB (`RawMeta::linear`).
pub fn read_raw(path: &Path) -> Result<(RawMeta, Vec<[f32; 4]>)> {
    quads_of(path, gear_raw_loader::decode(path)?)
}

/// What `read_raw` makes of a decoded file.
fn quads_of(path: &Path, raw: RawDecoded) -> Result<(RawMeta, Vec<[f32; 4]>)> {
    if raw.layout == RawLayout::LinearRgb {
        return read_raw_linear(path, raw);
    }
    if raw.cpp != 1 || raw.cfa_width != 2 || raw.cfa_height != 2 {
        bail!("{}: sensor not supported", path.display());
    }
    let data: Vec<u16> = match &raw.pixels {
        RawPixels::U16(v) => v.clone(),
        RawPixels::F32(v) => v.iter().map(|x| x.clamp(0.0, 65535.0) as u16).collect(),
    };
    let (fw, fh) = (raw.raw_width as i64, raw.raw_height as i64);
    let (cx, cy, cw, ch) = crop_of(&raw);
    // a quad is 2 × 2 photosites: a sensor or a crop origin with less room than that is damaged
    if fw - cx < 2 || fh - cy < 2 {
        bail!("{}: sensor of {fw} x {fh} photosites is too small", path.display());
    }
    let cw = (cw.min(fw - cx) & !1).max(2);
    let ch = (ch.min(fh - cy) & !1).max(2);
    let white = raw.white_level.first().copied().unwrap_or(65535.0);
    let bl = &raw.black;
    let black = |x: i64, y: i64| -> f32 {
        if bl.values.is_empty() {
            return 0.0;
        }
        let (bw, bh) = (bl.width.max(1) as i64, bl.height.max(1) as i64);
        bl.values[((y % bh) * bw + (x % bw)) as usize]
    };
    // colour positions in the quad (crop frame)
    let mut pos = [[0u32; 2]; 4];
    let mut gk = 1;
    for dy in 0..2u32 {
        for dx in 0..2u32 {
            let c = raw.cfa_color_at(cx as u32 + dx, cy as u32 + dy);
            let k = match c {
                0 => 0,
                2 => 3,
                _ => {
                    gk += 1;
                    gk - 1
                }
            };
            pos[k.min(3)] = [dx, dy];
        }
    }
    let (qw, qh) = ((cw / 2) as usize, (ch / 2) as usize);
    let mut quads = vec![[0f32; 4]; qw * qh];
    {
        use rayon::prelude::*;
        let pos = pos;
        quads.par_chunks_mut(qw).enumerate().for_each(|(qy, row)| {
            for (qx, q) in row.iter_mut().enumerate() {
                for k in 0..4 {
                    let x = cx + 2 * qx as i64 + pos[k][0] as i64;
                    let y = cy + 2 * qy as i64 + pos[k][1] as i64;
                    let b = black(x, y);
                    q[k] = (data[(y * fw + x) as usize] as f32 - b) / (white - b);
                }
            }
        });
    }
    // EXIF metadata (orientation, shooting settings), colour matrix, white balance
    let mut meta = meta_of(&raw, 0, 0, pos, false);
    let (quads, qw, qh, pos) = orient(quads, qw, qh, pos, meta.orientation);
    meta.width = 2 * qw as u32;
    meta.height = 2 * qh as u32;
    meta.pos = pos;
    Ok((meta, quads))
}

/// The mosaic of a sensor whose pattern is 6 × 6 (X-Trans), as decoded: for an application that
/// demosaics it itself (`read_raw` hands such a file demosaiced by the decoding library).
pub struct Mosaic {
    pub width: u32,
    pub height: u32,
    /// One value per photosite, black 0, white 1, not white balanced, oriented.
    pub values: Vec<f32>,
    /// The colour (0 red, 1 green, 2 blue) of photosite (x, y): `pattern[(y % 6) * 6 + x % 6]`.
    pub pattern: [u8; 36],
}

/// What a RAW file gives an application that demosaics a 6 × 6 mosaic itself.
pub enum RawRead {
    /// What `read_raw` gives: the quads of a 2 × 2 mosaic, or full-resolution RGB (a linear DNG;
    /// a 6 × 6 mosaic demosaiced by a decoding library too old to hand it as decoded).
    Quads(RawMeta, Vec<[f32; 4]>),
    /// A 6 × 6 mosaic as decoded, over the frame `read_raw` gives for that file. `RawMeta::linear`
    /// is set: once demosaiced by the caller the source is full-resolution camera RGB.
    Mosaic(RawMeta, Mosaic),
}

/// `read_raw`, but a 6 × 6 mosaic (X-Trans) comes as decoded, for the caller to demosaic. The
/// file is decoded once either way.
pub fn read_raw_or_mosaic(path: &Path) -> Result<RawRead> {
    let raw = gear_raw_loader::global()?.decode_mosaic(path)?;
    if raw.layout == RawLayout::Cfa && raw.cpp == 1 && raw.cfa_width == 6 && raw.cfa_height == 6 {
        let (meta, mosaic) = mosaic_of(path, raw)?;
        return Ok(RawRead::Mosaic(meta, mosaic));
    }
    let (meta, quads) = quads_of(path, raw)?;
    Ok(RawRead::Quads(meta, quads))
}

/// The 6 × 6 mosaic of a decoded file and its settings, over the same frame as `read_raw` gives
/// for that file (the library's crop, then `crop_of`), oriented.
fn mosaic_of(path: &Path, raw: RawDecoded) -> Result<(RawMeta, Mosaic)> {
    let (fw, fh) = (raw.raw_width as i64, raw.raw_height as i64);
    // the crop below needs 12 × 12 photosites (two 6 × 6 tiles): a smaller sensor is damaged
    if fw < 12 || fh < 12 {
        bail!("{}: sensor of {fw} x {fh} photosites is too small", path.display());
    }
    // the frame `read_raw_linear` keeps: the library's own crop (where it demosaics), cut to ours
    let (bx, by, bw, bh) = match raw.crop_area.or(raw.active_area) {
        Some(r) => {
            let (x, y) = ((r.x as i64).clamp(0, fw - 1), (r.y as i64).clamp(0, fh - 1));
            (x, y, (r.w as i64).min(fw - x).max(1), (r.h as i64).min(fh - y).max(1))
        }
        None => (0, 0, fw, fh),
    };
    let (cx, cy, cw, ch) = crop_of(&raw);
    let x0 = cx.clamp(bx, bx + bw - 1);
    let y0 = cy.clamp(by, by + bh - 1);
    let w = (cx + cw).min(bx + bw) - x0;
    let h = (cy + ch).min(by + bh) - y0;
    if w < 12 || h < 12 {
        bail!("{}: empty crop", path.display());
    }
    let white = raw.white_level.first().copied().unwrap_or(65535.0);
    let bl = &raw.black;
    let black = |x: i64, y: i64| -> f32 {
        if bl.values.is_empty() {
            return 0.0;
        }
        let (bw, bh) = (bl.width.max(1) as i64, bl.height.max(1) as i64);
        bl.values[((y % bh) * bw + (x % bw)) as usize]
    };
    let (w, h) = (w as usize, h as usize);
    let mut values = vec![0f32; w * h];
    {
        use rayon::prelude::*;
        values.par_chunks_mut(w).enumerate().for_each(|(j, row)| {
            let y = y0 + j as i64;
            for (i, v) in row.iter_mut().enumerate() {
                let x = x0 + i as i64;
                let s = match &raw.pixels {
                    RawPixels::U16(d) => d[(y * fw + x) as usize] as f32,
                    RawPixels::F32(d) => d[(y * fw + x) as usize],
                };
                let b = black(x, y);
                *v = (s - b) / (white - b);
            }
        });
    }
    let mut pattern = [1u8; 36];
    for (k, p) in pattern.iter_mut().enumerate() {
        *p = raw.cfa_color_at(x0 as u32 + (k % 6) as u32, y0 as u32 + (k / 6) as u32).min(2);
    }
    let mut meta = meta_of(&raw, w as u32, h as u32, [[0, 0], [1, 0], [0, 1], [1, 1]], true);
    // oriented as EXIF says (1 as it is, 3 half turn, 6 quarter turn clockwise, 8 the other way),
    // the pattern turned with the photosites
    let (nw, nh) = if matches!(meta.orientation, 6 | 8) { (h, w) } else { (w, h) };
    let from = |x: usize, y: usize| -> (usize, usize) {
        match meta.orientation {
            3 => (w - 1 - x, h - 1 - y),
            6 => (y, h - 1 - x),
            8 => (w - 1 - y, x),
            _ => (x, y),
        }
    };
    if matches!(meta.orientation, 3 | 6 | 8) {
        let mut turned = vec![0f32; nw * nh];
        {
            use rayon::prelude::*;
            turned.par_chunks_mut(nw).enumerate().for_each(|(y, row)| {
                for (x, v) in row.iter_mut().enumerate() {
                    let (sx, sy) = from(x, y);
                    *v = values[sy * w + sx];
                }
            });
        }
        let mut p = [1u8; 36];
        for (k, c) in p.iter_mut().enumerate() {
            let (sx, sy) = from(k % 6, k / 6);
            *c = pattern[(sy % 6) * 6 + sx % 6];
        }
        (values, pattern) = (turned, p);
    }
    meta.width = nw as u32;
    meta.height = nh as u32;
    Ok((meta, Mosaic { width: nw as u32, height: nh as u32, values, pattern }))
}

/// Orients the quads according to EXIF (1 normal, 3 half turn, 6 quarter turn clockwise, 8 quarter
/// turn counter-clockwise); the colour positions in the quad rotate with them.
fn orient(q: Vec<[f32; 4]>, qw: usize, qh: usize, pos: [[u32; 2]; 4], o: u16) -> (Vec<[f32; 4]>, usize, usize, [[u32; 2]; 4]) {
    let (nw, nh) = match o {
        6 | 8 => (qh, qw),
        3 => (qw, qh),
        _ => return (q, qw, qh, pos),
    };
    let mut out = vec![[0f32; 4]; nw * nh];
    for y in 0..qh {
        for x in 0..qw {
            let (nx, ny) = match o {
                6 => (qh - 1 - y, x),
                8 => (y, qw - 1 - x),
                _ => (qw - 1 - x, qh - 1 - y),
            };
            out[ny * nw + nx] = q[y * qw + x];
        }
    }
    let p = pos.map(|[dx, dy]| match o {
        6 => [1 - dy, dx],
        8 => [dy, 1 - dx],
        _ => [1 - dx, 1 - dy],
    });
    (out, nw, nh, p)
}

// ------------------------------------------------------------------ node --

use crate::raw_gear::GearOptions;
use crate::Source;
use crate::{level_size, Engine, Job, Kernel, NodeKind, TileCoord, TileKey, TileRef, RGBA};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Raw node settings (development).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct RawParams {
    /// "camera" (camera balance), "daylight" (D65), "custom".
    pub wb_mode: String,
    /// R, G, B coefficients of the "custom" mode.
    pub wb: [f32; 3],
    /// Exposure (EV).
    pub exposure: f32,
    /// "clip" (neutral white) or "none" (raw data, no clipping).
    pub highlights: String,
    /// A Read's choice: "gear" (the Gear demosaicing, done once when the file opens, see
    /// `raw_gear`) or "fast" (half resolution enlarged, at once). Anything else reads as "gear"
    /// (scenes saved when there was another demosaicing: [`RawParams::gear`]). A Raw node has
    /// the quads only and develops them the fast way whatever this says.
    pub demosaic: String,
    /// "gear": the lens' lateral chromatic aberration taken out.
    #[serde(skip_serializing_if = "is_true")]
    pub lateral_ca: bool,
    /// "gear": the purple fringes next to burnt highlights taken out.
    #[serde(skip_serializing_if = "is_true")]
    pub purple_fringe: bool,
    /// "gear": Deep Denoise, the learnt demosaicing and noise reduction on the graphics card. Off
    /// unless the user turns it on.
    #[serde(skip_serializing_if = "is_false")]
    pub deep_denoise: bool,
}

fn is_true(v: &bool) -> bool {
    *v
}

fn is_false(v: &bool) -> bool {
    !*v
}

/// `RawParams::demosaic` of the Gear demosaicing.
pub const GEAR: &str = "gear";
/// `RawParams::demosaic` of the fast way: one quad, one pixel.
pub const FAST: &str = "fast";

impl Default for RawParams {
    fn default() -> Self {
        RawParams {
            wb_mode: "camera".into(),
            wb: [2.0, 1.0, 1.5],
            exposure: 0.0,
            highlights: "clip".into(),
            demosaic: GEAR.into(),
            lateral_ca: true,
            purple_fringe: true,
            deep_denoise: false,
        }
    }
}

impl RawParams {
    /// What a Read that develops its RAW starts with: the Gear demosaicing, the lens corrected,
    /// no Deep Denoise.
    pub fn for_read() -> RawParams {
        RawParams::default()
    }

    /// Whether a Read with these settings asks for the Gear demosaicing: always, unless it asks
    /// for the fast way.
    pub fn gear(&self) -> bool {
        self.demosaic != FAST
    }

    pub fn coeffs(&self, meta: &RawMeta) -> [f32; 3] {
        match self.wb_mode.as_str() {
            "daylight" => meta.wb_daylight(),
            "custom" => self.wb,
            _ => meta.wb,
        }
    }
}

impl Engine {
    /// RAW metadata of the source upstream of a node that still has to be developed (None: not
    /// a RAW, or a Read that develops it itself). What a Raw node below it develops.
    pub fn raw_meta_of(&self, node: usize) -> Option<Arc<RawMeta>> {
        self.graph.undeveloped_raw(node, &self.sources).cloned()
    }

    /// RAW metadata of a Read's file (None: not a Read of a RAW), developed or not.
    pub fn read_raw_meta(&self, read: usize) -> Option<Arc<RawMeta>> {
        match self.graph.get(read).map(|n| &n.kind) {
            Some(NodeKind::Read { source, .. }) => self.sources.get(*source)?.raw.clone(),
            _ => None,
        }
    }

    /// After Read `id` was made or its file changed: a camera RAW it reads is developed by the
    /// Read itself (default settings), unless it already read a RAW left undeveloped (`was_raw`:
    /// a scene made before, where a Raw node below develops it). Any other file: unchanged.
    pub fn settle_raw_read(&mut self, id: usize, was_raw: bool) {
        let is_raw = self.read_raw_meta(id).is_some();
        if let Some(NodeKind::Read { raw, .. }) = self.graph.get_mut(id).map(|n| &mut n.kind) {
            if is_raw && raw.is_none() && !was_raw {
                *raw = Some(Box::new(RawParams::for_read()));
            }
        }
        if let Err(e) = self.reattach_raw_read(id) {
            adam_core::session_log::line("raw", &format!("{e:#}"));
        }
        self.graph.rehash(&self.sources);
    }

    /// RAWs opened by Reads demosaiced on threads of their own (`on`: the window, which must stay
    /// live), the Reads showing the engine's own photosites meanwhile; otherwise as they are asked
    /// for (batch renders, tests: the picture asked for, at once).
    pub fn set_raw_async(&mut self, on: bool) {
        self.raw_async = on;
    }

    /// Read `id` of a RAW file points to its file's source as its RAW settings ask: demosaiced
    /// by the Gear demosaicing with the Read's options, or the engine's own photosites (a Read
    /// that does not develop, or develops the fast way). Opened if needed; a source
    /// no other Read uses is replaced, not kept next to the new one (a full-resolution picture
    /// weighs hundreds of megabytes). With `set_raw_async`, the demosaicing runs on a thread of its
    /// own (`settle_raw_reads` installs it) and the Read keeps what it showed (that file's
    /// picture), else the engine's photosites. Any other Read: unchanged. Returns whether the Read
    /// now points to another source.
    pub fn reattach_raw_read(&mut self, id: usize) -> anyhow::Result<bool> {
        let Some(NodeKind::Read { source, path, raw, .. }) = self.graph.get(id).map(|n| n.kind.clone()) else { return Ok(false) };
        if path.is_empty() || !is_raw_path(std::path::Path::new(&path)) {
            return Ok(false);
        }
        let want = GearOptions::of(raw.as_deref());
        if self.sources.get(source).is_some_and(|s| !s.is_missing() && s.raw.is_some() && GearOptions::asked(s.file_stamp()) == want) {
            return Ok(false);
        }
        let resolved = self.resolve_path(&path);
        let key = crate::paths::key(&resolved);
        let point = |e: &mut Engine, i: usize| {
            if let Some(NodeKind::Read { source, .. }) = e.graph.get_mut(id).map(|n| &mut n.kind) {
                *source = i;
            }
            i != source
        };
        // being demosaiced: the Read keeps that file's picture meanwhile
        let keeps = |e: &Engine| e.sources.get(source).is_some_and(|s| !s.is_missing() && s.raw.is_some() && crate::paths::key(&s.name) == key);
        if want.is_some_and(|w| self.raw_async && self.raw_jobs.iter().any(|j| j.is(&key, w))) {
            if keeps(self) {
                return Ok(false);
            }
            let i = self.raw_source_for(&resolved, None)?;
            return Ok(point(self, i));
        }
        if let Some(i) = self.raw_source_open(&resolved, want) {
            return Ok(point(self, i));
        }
        if let Some(w) = want.filter(|_| self.raw_async) {
            // on a thread of its own (unless it failed before: the engine's photosites then)
            if !self.raw_failed.contains(&(key.clone(), w)) {
                self.raw_jobs.push(crate::raw_gear::RawJob::start(resolved.clone(), w));
            }
            if keeps(self) {
                return Ok(false);
            }
            let i = self.raw_source_for(&resolved, None)?;
            return Ok(point(self, i));
        }
        let fresh = crate::raw_gear::open_as(std::path::Path::new(&resolved), want)?;
        let i = self.raw_slot(source, id, &key, fresh);
        Ok(point(self, i))
    }

    /// Where a new source of the RAW `key` goes, for Read `id` that pointed to `source`: in place of
    /// `source` when it is that file's and no other Read uses it, else after the others. Returns
    /// its index.
    fn raw_slot(&mut self, source: usize, id: usize, key: &str, fresh: Source) -> usize {
        let shared = self
            .graph
            .ids()
            .any(|o| o != id && matches!(self.graph.get(o).map(|n| &n.kind), Some(NodeKind::Read { source: s, .. }) if *s == source));
        let same_file = self.sources.get(source).is_some_and(|s| s.raw.is_some() && crate::paths::key(&s.name) == key);
        if !shared && same_file {
            self.sources.replace(source, fresh);
            source
        } else {
            self.sources.push(fresh);
            self.sources.len() - 1
        }
    }

    /// What Read `id`'s RAW source is: None when it does not read one demosaiced by the Gear
    /// demosaicing, else whether the learnt network made it (Deep Denoise asked and run).
    pub fn read_raw_learnt(&self, read: usize) -> Option<bool> {
        match self.graph.get(read).map(|n| &n.kind) {
            Some(NodeKind::Read { source, .. }) => self.sources.get(*source).filter(|s| crate::raw_gear::rebuilt_highlights(s)).map(|s| crate::raw_gear::is_learnt(s)),
            _ => None,
        }
    }

    /// The demosaicing under way for Read `id` (its settings' picture not there yet): how far it
    /// is (0..1) and its step (English).
    pub fn raw_job_of(&self, read: usize) -> Option<(f32, &'static str)> {
        let Some(NodeKind::Read { path, raw, .. }) = self.graph.get(read).map(|n| &n.kind) else { return None };
        let want = GearOptions::of(raw.as_deref())?;
        let key = crate::paths::key(&self.resolve_path(path));
        self.raw_jobs.iter().find(|j| j.is(&key, want)).map(|j| (j.progress.fraction(), j.progress.step()))
    }

    /// The demosaicings under way: (file name, how far 0..1, step).
    pub fn raw_jobs(&self) -> Vec<(String, f32, &'static str)> {
        self.raw_jobs
            .iter()
            .map(|j| {
                let name = std::path::Path::new(&j.path).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                (name, j.progress.fraction(), j.progress.step())
            })
            .collect()
    }

    /// The source of the RAW `path` (resolved) already open as `want` asks, its file unchanged.
    pub(crate) fn raw_source_open(&self, path: &str, want: Option<GearOptions>) -> Option<usize> {
        let key = crate::paths::key(path);
        self.sources.iter().position(|s| {
            !s.is_missing()
                && s.raw.is_some()
                && crate::paths::key(&s.name) == key
                && GearOptions::asked(s.file_stamp()) == want
                && s.file_unchanged()
        })
    }

    /// The source of the RAW `path` (resolved) as `want` asks, opened if needed.
    pub(crate) fn raw_source_for(&mut self, path: &str, want: Option<GearOptions>) -> anyhow::Result<usize> {
        if let Some(i) = self.raw_source_open(path, want) {
            return Ok(i);
        }
        self.sources.push(crate::raw_gear::open_as(std::path::Path::new(path), want)?);
        Ok(self.sources.len() - 1)
    }

    /// The source to give a Read of the RAW `path` (resolved) asking for `want` right now: the one
    /// asked for when it is open or `set_raw_async` is off; otherwise the engine's photosites while
    /// the demosaicing starts on a thread of its own.
    pub(crate) fn raw_source_now(&mut self, path: &str, want: Option<GearOptions>) -> anyhow::Result<usize> {
        let Some(w) = want.filter(|_| self.raw_async) else { return self.raw_source_for(path, want) };
        if let Some(i) = self.raw_source_open(path, want) {
            return Ok(i);
        }
        let key = crate::paths::key(path);
        if !self.raw_jobs.iter().any(|j| j.is(&key, w)) && !self.raw_failed.contains(&(key, w)) {
            self.raw_jobs.push(crate::raw_gear::RawJob::start(path.to_string(), w));
        }
        self.raw_source_for(path, None)
    }

    /// The demosaicings done on their own threads put in place: each picture given to the Reads
    /// that still ask for it (in place of a source of that file none other uses). Returns the
    /// messages of those that failed.
    fn poll_raw_jobs(&mut self) -> (Vec<String>, bool) {
        let mut messages = Vec::new();
        let mut changed = false;
        let mut k = 0;
        while k < self.raw_jobs.len() {
            if !self.raw_jobs[k].is_finished() {
                k += 1;
                continue;
            }
            let job = self.raw_jobs.remove(k);
            let (path, want, cancelled) = (job.path.clone(), job.want, job.progress.is_cancelled());
            let key = crate::paths::key(&path);
            let fresh = match job.finish() {
                Ok(s) => s,
                Err(e) => {
                    if !cancelled {
                        adam_core::session_log::line("raw", &format!("{path}: {e:#}"));
                        messages.push(format!("{path}: {e:#}"));
                        self.raw_failed.insert((key, want));
                    }
                    continue;
                }
            };
            // the Reads that ask for it now
            let reads: Vec<usize> = self
                .graph
                .ids()
                .filter(|&id| match self.graph.get(id).map(|n| &n.kind) {
                    Some(NodeKind::Read { path: p, raw, .. }) => GearOptions::of(raw.as_deref()) == Some(want) && crate::paths::key(&self.resolve_path(p)) == key,
                    _ => false,
                })
                .collect();
            if reads.is_empty() {
                continue;
            }
            let olds: Vec<usize> = reads
                .iter()
                .filter_map(|&id| match self.graph.get(id).map(|n| &n.kind) {
                    Some(NodeKind::Read { source, .. }) => Some(*source),
                    _ => None,
                })
                .collect();
            // a source of that file only these Reads use: replaced; else a new one
            let free = olds.iter().copied().find(|&s| {
                self.sources.get(s).is_some_and(|x| x.raw.is_some() && crate::paths::key(&x.name) == key)
                    && !self.graph.ids().any(|o| !reads.contains(&o) && matches!(self.graph.get(o).map(|n| &n.kind), Some(NodeKind::Read { source, .. }) if *source == s))
            });
            let i = match free {
                Some(s) => {
                    self.sources.replace(s, fresh);
                    s
                }
                None => {
                    self.sources.push(fresh);
                    self.sources.len() - 1
                }
            };
            for id in reads {
                if let Some(NodeKind::Read { source, .. }) = self.graph.get_mut(id).map(|n| &mut n.kind) {
                    *source = i;
                }
            }
            changed = true;
        }
        (messages, changed)
    }

    /// Every Read of a RAW file pointed to the source its RAW settings ask for (after they changed:
    /// Deep Denoise turned on, the demosaicing chosen, an undo), the demosaicings finished on their
    /// own threads put in place, those no Read asks for any more called off. Called at each frame
    /// by the window. Returns the messages of the Reads whose file could not be opened that way.
    pub fn settle_raw_reads(&mut self) -> Vec<String> {
        let (mut failed, mut changed) = self.poll_raw_jobs();
        let reads: Vec<usize> = self
            .graph
            .ids()
            .filter(|&id| match self.graph.get(id).map(|n| &n.kind) {
                Some(NodeKind::Read { source, raw, path, .. }) => {
                    is_raw_path(std::path::Path::new(path))
                        && self.sources.get(*source).is_some_and(|s| {
                            !s.is_missing() && s.raw.is_some() && GearOptions::asked(s.file_stamp()) != GearOptions::of(raw.as_deref())
                        })
                }
                _ => false,
            })
            .collect();
        for &id in &reads {
            match self.reattach_raw_read(id) {
                Ok(c) => changed |= c,
                Err(e) => failed.push(format!("{e:#}")),
            }
        }
        // a newer request supersedes: what no Read asks for any more is called off
        if !self.raw_jobs.is_empty() {
            let wanted: HashSet<(String, GearOptions)> = self
                .graph
                .ids()
                .filter_map(|id| match self.graph.get(id).map(|n| &n.kind) {
                    Some(NodeKind::Read { path, raw, .. }) => GearOptions::of(raw.as_deref()).map(|w| (crate::paths::key(&self.resolve_path(path)), w)),
                    _ => None,
                })
                .collect();
            self.raw_jobs.retain(|j| {
                let keep = wanted.contains(&(crate::paths::key(&j.path), j.want));
                if !keep {
                    j.progress.cancel();
                }
                keep
            });
        }
        if changed {
            self.graph.rehash(&self.sources);
        }
        failed
    }

    /// Whether demosaicings run on their own threads (the window repaints to install them).
    pub fn raw_jobs_pending(&self) -> bool {
        !self.raw_jobs.is_empty()
    }

    /// The Raw node: develops the RAW upstream of it, or lets the image through (not a RAW, or
    /// already developed by its Read).
    pub(crate) fn raw_eval(&mut self, rp: &RawParams, inp: usize, level: u32, missing: &[(usize, TileCoord)], key_of: &dyn Fn(TileCoord) -> TileKey, out: &mut [TileRef]) {
        let Some(meta) = self.raw_meta_of(inp) else {
            // not a RAW: the image passes through
            let tiles: Vec<TileCoord> = missing.iter().map(|(_, t)| *t).collect();
            let refs = self.eval(inp, RGBA, level, &tiles);
            for ((i, _), r) in missing.iter().zip(refs) {
                out[*i] = r;
            }
            return;
        };
        self.raw_develop(rp, &meta, inp, level, missing, key_of, out);
    }

    /// The development of a RAW: `inp` gives its photosites (the quads, or the picture the Gear
    /// demosaicing made: one quad per pixel then), `meta` says how to read them. The one
    /// implementation, for the Raw node and for a Read that develops itself. A mosaic's quad is
    /// one pixel of half the resolution: at full resolution the quads are enlarged (the Raw
    /// node, a fast Read, a Read whose Gear picture is not there).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn raw_develop(
        &mut self,
        rp: &RawParams,
        meta: &RawMeta,
        inp: usize,
        level: u32,
        missing: &[(usize, TileCoord)],
        key_of: &dyn Fn(TileCoord) -> TileKey,
        out: &mut [TileRef],
    ) {
        let (w, h) = (meta.width, meta.height);
        let (qw, qh) = meta.quad_size();
        let (lw, lh) = level_size(w, h, level);
        let wb = rp.coeffs(meta);
        let m = color::to_f32(&meta.cam_to_acescg());
        let gain = 2f32.powf(rp.exposure);
        let mut p = [0.0f32; 16];
        p[0] = wb[0];
        p[1] = wb[1];
        p[2] = wb[2];
        p[3] = if rp.highlights == "none" { 0.0 } else { 1.0 };
        for r in 0..3 {
            for c in 0..3 {
                p[6 + r * 3 + c] = m[r][c] * gain;
            }
        }
        // one quad = one pixel of the level above; linear RGB (one quad per pixel already): at
        // the same level
        let ql = if meta.linear { level } else { level.saturating_sub(1) };
        let up = level == 0 && !meta.linear; // a mosaic at full resolution: enlarged quads
        let (qlw, qlh) = level_size(qw, qh, ql);
        let qt_of = |t: &TileCoord| if up { TileCoord { tx: t.tx / 2, ty: t.ty / 2 } } else { *t };
        let mut need: Vec<TileCoord> = missing.iter().map(|(_, t)| qt_of(t)).collect();
        need.sort_by_key(|t| (t.ty, t.tx));
        need.dedup();
        let refs = self.eval(inp, RGBA, ql, &need);
        let map: HashMap<TileCoord, TileRef> = need.iter().copied().zip(refs).collect();
        let mut jobs = Vec::with_capacity(missing.len());
        for (i, t) in missing {
            let Some(src) = map.get(&qt_of(t)).copied() else { continue };
            let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
            let mut j = Job::new(r[0], level, *t, lw, lh, p);
            j.p[5] = if up { 5.0 } else { 0.0 };
            j.a[0] = src[0];
            j.b[0] = src[1];
            j.pad0 = qlw;
            j.pad1 = qlh;
            jobs.push(j);
            out[*i] = r;
        }
        self.dispatch(Kernel::Raw, &jobs);
    }
}

#[cfg(test)]
mod linear_tests {
    use super::*;
    use gear_raw_loader::BlackLevels;

    fn decoded(layout: RawLayout, size: (u32, u32), pixels: RawPixels) -> RawDecoded {
        RawDecoded {
            layout,
            cpp: if layout == RawLayout::Cfa { 1 } else { 3 },
            width: size.0,
            height: size.1,
            buffer_x: 0,
            buffer_y: 0,
            raw_width: size.0,
            raw_height: size.1,
            raw_cpp: 1,
            bits_per_sample: 14,
            cfa_width: 2,
            cfa_height: 2,
            cfa: vec![0, 1, 1, 2],
            white_level: vec![16383.0],
            black: BlackLevels::default(),
            crop_area: None,
            active_area: None,
            fuji_rotation_width: None,
            wb_coeffs: [2.0, 1.0, 1.5, 0.0],
            has_color_matrix: false,
            color_matrix_illuminant: 0,
            xyz_to_cam: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            make: String::new(),
            model: String::new(),
            clean_make: String::new(),
            clean_model: String::new(),
            orientation: 1,
            iso: 100,
            exposure: None,
            fnumber: None,
            pixels,
        }
    }

    #[test]
    fn a_sensor_without_room_for_a_quad_is_an_error_not_a_panic() {
        let p = Path::new("x.raw");
        for (w, h) in [(0, 0), (1, 1), (1, 8), (8, 1)] {
            let mut raw = decoded(RawLayout::Cfa, (w, h), RawPixels::U16(vec![0; (w * h) as usize]));
            raw.raw_width = w;
            raw.raw_height = h;
            assert!(quads_of(p, raw).is_err(), "{w} x {h}");
        }
        // a crop starting on the last photosite column
        let mut raw = decoded(RawLayout::Cfa, (8, 8), RawPixels::U16(vec![0; 64]));
        raw.crop_area = Some(gear_raw_loader::RawRect { x: 7, y: 0, w: 1, h: 8 });
        assert!(quads_of(p, raw).is_err());
        // a whole one still reads
        assert!(quads_of(p, decoded(RawLayout::Cfa, (8, 8), RawPixels::U16(vec![100; 64]))).is_ok());
        // a 6 × 6 mosaic (the other path) that small: an error too
        for (w, h) in [(0, 0), (6, 6), (0, 24), (24, 11)] {
            let mut raw = decoded(RawLayout::Cfa, (w, h), RawPixels::U16(vec![0; (w * h) as usize]));
            (raw.cfa_width, raw.cfa_height, raw.cfa) = (6, 6, vec![1; 36]);
            assert!(mosaic_of(p, raw).is_err(), "{w} x {h}");
        }
    }

    #[test]
    fn a_linear_image_with_no_buffer_is_an_error_not_a_panic() {
        let raw = decoded(RawLayout::LinearRgb, (0, 0), RawPixels::F32(vec![]));
        assert!(quads_of(Path::new("x.dng"), raw).is_err());
        let raw = decoded(RawLayout::LinearRgb, (2, 2), RawPixels::F32(vec![0.5; 12]));
        assert!(quads_of(Path::new("x.dng"), raw).is_ok());
    }

    fn meta(linear: bool) -> RawMeta {
        RawMeta { make: String::new(), model: String::new(), width: 4, height: 2, pos: [[0, 0], [1, 0], [0, 1], [1, 1]], wb: [2.0, 1.0, 1.5], xyz_to_cam: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], iso: 0, shutter: String::new(), fnumber: 0.0, orientation: 1, bits: 14, linear }
    }

    /// A Read saved before it developed RAWs reads back undeveloped (its Raw node below does it);
    /// one that develops keeps its settings; a Read of any other file writes nothing new.
    #[test]
    fn reads_keep_their_development_in_scenes() {
        use crate::NodeKind;
        let k: NodeKind = ron::from_str(r#"Read(source: 0, path: "X:/a.cr3")"#).unwrap();
        assert!(matches!(k, NodeKind::Read { raw: None, .. }));
        let mut dev = NodeKind::read(0, "X:/a.cr3");
        if let NodeKind::Read { raw, .. } = &mut dev {
            *raw = Some(Box::new(RawParams { exposure: 1.5, wb_mode: "daylight".into(), ..Default::default() }));
        }
        let text = ron::to_string(&dev).unwrap();
        assert_eq!(ron::from_str::<NodeKind>(&text).unwrap(), dev);
        assert!(!ron::to_string(&NodeKind::read(0, "X:/a.exr")).unwrap().contains("raw"));
    }

    /// A linear source holds one quad per pixel; a Bayer one, one per 2 × 2.
    #[test]
    fn quad_size_follows_the_kind() {
        assert_eq!(meta(true).quad_size(), (4, 2));
        assert_eq!(meta(false).quad_size(), (2, 1));
    }

    /// A Read's settings ask for the Gear demosaicing unless they ask for the fast way: a scene
    /// saved when there was another demosaicing (its name in `demosaic`) opens, and its Read
    /// gets the Gear demosaicing; a setting never written is the Gear demosaicing too.
    #[test]
    fn a_demosaicing_that_is_gone_reads_as_the_gear_one() {
        use crate::raw_gear::GearOptions;
        use crate::NodeKind;
        let read = |demosaic: &str| -> RawParams {
            let k: NodeKind = ron::from_str(&format!(r#"Read(source: 0, path: "X:/a.cr3", raw: Some((demosaic: "{demosaic}", exposure: 0.5)))"#)).unwrap();
            let NodeKind::Read { raw: Some(rp), .. } = k else { panic!("a Read that develops") };
            *rp
        };
        for old in ["rcd", "gear", "anything"] {
            let rp = read(old);
            assert!(rp.gear() && rp.exposure == 0.5, "{old}");
            assert_eq!(GearOptions::of(Some(&rp)), Some(GearOptions::default()), "{old}");
        }
        assert!(!read("fast").gear() && GearOptions::of(Some(&read("fast"))).is_none());
        let unset: RawParams = ron::from_str("(exposure: 1.0)").unwrap();
        assert!(unset.gear() && RawParams::default().gear() && RawParams::for_read() == RawParams::default());
        // a Raw node saved with it opens too (it develops the quads the fast way whatever it says)
        let k: NodeKind = ron::from_str(r#"Raw((demosaic: "rcd", highlights: "none"))"#).unwrap();
        assert!(matches!(k, NodeKind::Raw(rp) if rp.highlights == "none"));
    }
}
