//! A learnt joint demosaicing and noise reduction of the 6 × 6 mosaic (X-Trans) and of the 2 × 2
//! one (Bayer): one network for each.
//!
//! The network was trained by the studio on its own pictures (made noisy by a measured model of
//! the sensor), never on another program's output. Its shape, written from the published methods:
//! - the mosaic packed 3 × 3 photosites to a pixel (X-Trans; 2 × 2 on the Bayer mosaic), with
//!   which colour each packed photosite is
//!   (M. Gharbi, G. Chaurasia, S. Paris, F. Durand, "Deep joint demosaicking and denoising", ACM
//!   TOG 35 (6), 2016: packing so that the pattern does not move under the network);
//! - a map of the noise of each photosite as an input (K. Zhang, W. Zuo, L. Zhang, "FFDNet", IEEE
//!   TIP 27 (9), 2018), from the sensor's model `a v + b` at the file's ISO: one number, the
//!   strength, scales it all;
//! - a three-level U-Net of NAFNet blocks (L. Chen, X. Chu, X. Zhang, J. Sun, "Simple baselines
//!   for image restoration", ECCV 2022) without their global channel attention, so that a tile
//!   does not depend on the tile: tiles join exactly where the field of view stays in the margin;
//! - upsampling by nearest then a convolution (A. Odena, V. Dumoulin, C. Olah, "Deconvolution and
//!   checkerboard artifacts", Distill 2016), then a small full-resolution refinement;
//! - values in the square-root domain (F. J. Anscombe, 1948), where the noise is about the same
//!   from the shadows to the highlights;
//! - a share of the true grain kept (a "grain" input; 0.2 by default: a fine, regular grain is
//!   left, up to the edges).
//!
//! Burnt photosites: the training pictures had hardly any, so where the sensor is cut the network
//! does not know (it leaves the colours that still read under the white: the sun turns magenta
//! once the exposure is lowered). There the picture is taken from `gear-demosaic`'s own path
//! (`rebuild_highlights`, then `xtrans`), with a short passage ([`protect_highlights`]).
//!
//! The network sees the mosaic as the sensor lies (its pattern at the place it was trained on):
//! a mosaic turned, mirrored or cropped otherwise is brought back to it first, and the picture
//! turned back after ([`Frame`]).

mod cpu;
mod gpu;
mod recal;

pub use recal::recalibrate;

pub use gpu::Gpu;

/// The network trained for the X-T5 (night 4 C of the study), its weights in half floats.
pub static XTRANS_XT5: &[u8] = include_bytes!("../assets/xtrans_xt5.gxn");

/// The network of every 2 × 2 (Bayer) sensor (night Bayer 4 A of the study: medium format backs
/// and bodies, full frame Canon and Nikon, the GFX 50S II, and X-T5 pictures turned into its
/// colours, a quarter of real noisy / clean pairs; noise drawn wide, for any body, ISO 50 to
/// 25 600; the camera's own balance drawn per sample, red 1 to 4.5 and blue 1 to 3.2). Its input
/// is balanced by ONE balance, the training's, whatever the camera; the noise is measured in
/// each file. Set against two networks trained for one sensor family each (51 MP 44 × 33 mm,
/// 24 MP full frame), it was as close to the base ISO picture of the same scene on their own
/// bodies and closer on the others.
pub static BAYER: &[u8] = include_bytes!("../assets/bayer.gxn");

/// A network read from a `.gxn` file: its shape, the pattern it was trained on, the sensor's
/// noise model, and its weights (in f32).
pub struct Net {
    pub widths: [usize; 3],
    pub mid: usize,
    pub enc: [usize; 2],
    pub refine: usize,
    pub refine_depth: usize,
    pub pack: usize,
    /// The 6 × 6 pattern (0 red, 1 green, 2 blue) the network was trained on, at its (0, 0) (the
    /// 2 × 2 one repeated, for a Bayer network).
    pub pattern: [u8; 36],
    /// The camera's noise: full well × ISO (electrons), read noise (electrons) from ISO 500; under
    /// it, the full well at ISO 125 and the read noise there.
    pub noise: [f32; 5],
    pub default_grain: f32,
    names: Vec<String>,
    shapes: Vec<Vec<usize>>,
    offsets: Vec<usize>,
    pub(crate) weights: Vec<f32>,
}

impl Net {
    /// The network of `bytes` (a `.gxn` file); None when it is not one this crate runs.
    pub fn read(bytes: &[u8]) -> Option<Net> {
        if bytes.len() < 8 || &bytes[..4] != b"GXN1" {
            return None;
        }
        let n = u32::from_le_bytes(bytes[4..8].try_into().ok()?) as usize;
        let head = std::str::from_utf8(bytes.get(8..8 + n)?).ok()?;
        let mut net = Net {
            widths: [0; 3],
            mid: 0,
            enc: [0; 2],
            refine: 0,
            refine_depth: 0,
            pack: 0,
            pattern: [0; 36],
            noise: [0.0; 5],
            default_grain: 0.0,
            names: Vec::new(),
            shapes: Vec::new(),
            offsets: Vec::new(),
            weights: Vec::new(),
        };
        let (mut grain, mut refine_raw) = (false, true);
        let mut total = 0;
        for line in head.lines() {
            let mut it = line.split_whitespace();
            let key = it.next()?;
            let nums = |it: std::str::SplitWhitespace| it.map(|v| v.parse::<f64>()).collect::<Result<Vec<_>, _>>().ok();
            match key {
                "widths" => net.widths = nums(it)?.iter().map(|&v| v as usize).collect::<Vec<_>>().try_into().ok()?,
                "mid" => net.mid = nums(it)?[0] as usize,
                "enc" => net.enc = nums(it)?.iter().map(|&v| v as usize).collect::<Vec<_>>().try_into().ok()?,
                "refine" => net.refine = nums(it)?[0] as usize,
                "refine_depth" => net.refine_depth = nums(it)?[0] as usize,
                "grain" => grain = nums(it)?[0] != 0.0,
                "refine_raw" => refine_raw = nums(it)?[0] != 0.0,
                "pack" => net.pack = nums(it)?[0] as usize,
                "pattern" => {
                    let p = it.next()?.as_bytes();
                    if p.len() != 36 {
                        return None;
                    }
                    for (o, c) in net.pattern.iter_mut().zip(p) {
                        *o = c.checked_sub(b'0').filter(|&v| v < 3)?;
                    }
                }
                "noise" => net.noise = nums(it)?.iter().map(|&v| v as f32).collect::<Vec<_>>().try_into().ok()?,
                "default_grain" => net.default_grain = nums(it)?[0] as f32,
                "tensor" => {
                    let name = it.next()?.to_string();
                    let shape: Vec<usize> = nums(it)?.iter().map(|&v| v as usize).collect();
                    let len: usize = shape.iter().product();
                    net.names.push(name);
                    net.shapes.push(shape);
                    net.offsets.push(total);
                    total += len;
                }
                _ => {}
            }
        }
        // the shape this crate runs: the one of the study's nights 3 and 4 (pack 3, X-Trans) and of
        // the Bayer night (pack 2)
        if !grain || refine_raw || !matches!(net.pack, 2 | 3) || net.refine_depth < 1 || net.widths.contains(&0) {
            return None;
        }
        let data = bytes.get(8 + n..8 + n + 2 * total)?;
        net.weights = data.chunks_exact(2).map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32()).collect();
        // every tensor the forward pass asks for must be there, with its size
        let probe = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cpu::check(&net)));
        probe.ok()?;
        Some(net)
    }

    /// The embedded X-T5 network.
    pub fn xtrans_xt5() -> Option<Net> {
        Net::read(XTRANS_XT5)
    }

    /// The embedded network of the 2 × 2 sensors.
    pub fn bayer() -> Option<Net> {
        Net::read(BAYER)
    }

    /// Whether the network was trained on the 2 × 2 mosaic (its pattern repeats every 2).
    pub fn is_bayer(&self) -> bool {
        (0..36).all(|i| self.pattern[i] == self.pattern[(i / 6 % 2) * 6 + i % 2])
    }

    /// The offset of tensor `name` in [`Net::weights`] and its length; panics when it is missing
    /// (checked once when the file is read).
    pub(crate) fn tensor(&self, name: &str) -> (usize, usize) {
        let i = self.names.iter().position(|n| n == name).unwrap_or_else(|| panic!("tensor {name} missing"));
        (self.offsets[i], self.shapes[i].iter().product())
    }

    pub(crate) fn w(&self, name: &str) -> &[f32] {
        let (o, n) = self.tensor(name);
        &self.weights[o..o + n]
    }

    /// The noise model `a v + b` (variance, `v` in the sensor's units: black 0, white 1) at `iso`.
    pub fn noise_at(&self, iso: f32) -> (f32, f32) {
        let [k, read, low_below, white_125, read_low] = self.noise;
        let iso = iso.max(1.0);
        let (white, read) = if iso >= low_below { (k / iso, read) } else { (white_125 * 125.0 / iso, read_low) };
        (1.0 / white, (read / white).powi(2))
    }
}

/// What the network is told besides the mosaic.
#[derive(Clone, Copy, Debug)]
pub struct Inputs {
    /// The white balance (green 1) of the mosaic's three colours.
    pub wb: [f32; 3],
    /// The noise model `a v + b` of the photosites (see [`Net::noise_at`]).
    pub a: f32,
    pub b: f32,
    /// Times the noise map: 1 = the noise the sensor has.
    pub strength: f32,
    /// The share of the true grain kept (0 = all removed).
    pub grain: f32,
}

/// How a mosaic lies against the pattern the network knows: one of the 8 turns or mirrors, then
/// a shift (0..6) of the origin. Found by [`Frame::find`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frame {
    /// Swap x and y first (a transpose), then mirror x, then mirror y.
    pub transpose: bool,
    pub flip_x: bool,
    pub flip_y: bool,
    /// Where the network's (0, 0) falls, in the turned mosaic, modulo 6.
    pub dx: usize,
    pub dy: usize,
}

impl Frame {
    /// The frame that brings `pattern` (of a `w × h` mosaic) onto `trained`; None when no turn or
    /// shift does (another 6 × 6 pattern).
    pub fn find(pattern: &[u8; 36], w: usize, h: usize, trained: &[u8; 36]) -> Option<Frame> {
        Frame::find_turned(pattern, w, h, trained, 1)
    }

    /// The turn that undoes a picture's EXIF `orientation` (the mosaic turned upright for the
    /// screen), back to how the sensor lay: (transpose, mirror x, mirror y).
    pub fn sensor_turn(orientation: u16) -> (bool, bool, bool) {
        match orientation {
            2 => (false, true, false),
            3 => (false, true, true),
            4 => (false, false, true),
            5 => (true, false, false),
            6 => (true, false, true),
            7 => (true, true, true),
            8 => (true, true, false),
            _ => (false, false, false),
        }
    }

    /// As [`Frame::find`], the turn back to the sensor's tried first (the X-Trans pattern matches
    /// itself under several turns; the network was trained on pictures as the sensor lay, and
    /// does not give quite the same picture turned).
    pub fn find_turned(pattern: &[u8; 36], w: usize, h: usize, trained: &[u8; 36], orientation: u16) -> Option<Frame> {
        let first = Frame::sensor_turn(orientation);
        let mut turns = vec![first];
        for transpose in [false, true] {
            for flip_x in [false, true] {
                for flip_y in [false, true] {
                    if (transpose, flip_x, flip_y) != first {
                        turns.push((transpose, flip_x, flip_y));
                    }
                }
            }
        }
        for (transpose, flip_x, flip_y) in turns {
            {
                {
                    let f = Frame { transpose, flip_x, flip_y, dx: 0, dy: 0 };
                    let (tw, th) = f.size(w, h);
                    // the colour of the turned mosaic at (x, y)
                    let col = |x: usize, y: usize| {
                        let (sx, sy) = f.source(x, y, w, h);
                        pattern[(sy % 6) * 6 + sx % 6]
                    };
                    if tw < 12 || th < 12 {
                        return None;
                    }
                    for dy in 0..6 {
                        for dx in 0..6 {
                            if (0..6).all(|y| (0..6).all(|x| col(x + dx, y + dy) == trained[y * 6 + x])) {
                                return Some(Frame { dx, dy, ..f });
                            }
                        }
                    }
                }
            }
        }
        None
    }

    /// The size of the turned mosaic.
    pub fn size(&self, w: usize, h: usize) -> (usize, usize) {
        if self.transpose {
            (h, w)
        } else {
            (w, h)
        }
    }

    /// The photosite of the mosaic (as given, `w × h`) at (x, y) of the turned one.
    #[inline]
    pub fn source(&self, x: usize, y: usize, w: usize, h: usize) -> (usize, usize) {
        let (tw, th) = self.size(w, h);
        let x = if self.flip_x { tw - 1 - x } else { x };
        let y = if self.flip_y { th - 1 - y } else { y };
        if self.transpose {
            (y, x)
        } else {
            (x, y)
        }
    }
}

/// The side of the tiles the network runs on, margins included, and the margin thrown away on
/// each side (the network's field of view stays inside it). Multiples of 24 (the packing by 2 or
/// 3, then two halvings) and of 6 (the pattern).
pub const TILE: usize = 1152;
pub const MARGIN: usize = 96;
/// Smaller tiles, tried in turn when the card refuses the buffers of the bigger ones (the Bayer
/// network's packing by 2 holds 2.25 times more of them than the X-Trans one's by 3).
pub const SIDES: [usize; 3] = [TILE, 768, 576];

/// The network on a whole mosaic (`values`: black 0, white 1, not balanced, `w × h`, its colours
/// `pattern[(y % 6) * 6 + x % 6]`): camera RGB, not balanced, `w × h`. `tile` runs one tile:
/// the mosaic tile (`TILE × TILE`, its (0, 0) on the network's pattern) to its picture, in the
/// square-root domain, balanced (3 planes). None when the pattern is not one the network knows,
/// or when `tile` fails.
/// How many tiles [`run`] runs on a `w × h` mosaic (None: a pattern the network does not know):
/// for a progress bar, one step a tile.
pub fn tile_count(net: &Net, w: usize, h: usize, pattern: &[u8; 36], orientation: u16) -> Option<usize> {
    tile_count_with(net, w, h, pattern, orientation, TILE)
}

/// [`tile_count`] on tiles of `side`.
pub fn tile_count_with(net: &Net, w: usize, h: usize, pattern: &[u8; 36], orientation: u16, side: usize) -> Option<usize> {
    let f = Frame::find_turned(pattern, w, h, &net.pattern, orientation)?;
    let (tw, th) = f.size(w, h);
    let inner = side - 2 * MARGIN;
    Some((th + 6 - f.dy).div_ceil(inner) * (tw + 6 - f.dx).div_ceil(inner))
}

/// `orientation`: the EXIF orientation the mosaic was turned upright by (1: as the sensor lay).
pub fn run(net: &Net, values: &[f32], w: usize, h: usize, pattern: &[u8; 36], orientation: u16, inputs: Inputs, tile: impl FnMut(&[f32]) -> Option<Vec<f32>>) -> Option<Vec<[f32; 3]>> {
    run_tiled(net, values, w, h, pattern, orientation, inputs, TILE, MARGIN, tile)
}

/// [`run`] on tiles of `side` (one of [`SIDES`]: the side the GPU pass was made for).
#[allow(clippy::too_many_arguments)]
pub fn run_with(net: &Net, values: &[f32], w: usize, h: usize, pattern: &[u8; 36], orientation: u16, inputs: Inputs, side: usize, tile: impl FnMut(&[f32]) -> Option<Vec<f32>>) -> Option<Vec<[f32; 3]>> {
    run_tiled(net, values, w, h, pattern, orientation, inputs, side, MARGIN, tile)
}

/// [`run`] on tiles of `side` (margins of `margin` included).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_tiled(net: &Net, values: &[f32], w: usize, h: usize, pattern: &[u8; 36], orientation: u16, inputs: Inputs, side: usize, margin: usize, mut tile: impl FnMut(&[f32]) -> Option<Vec<f32>>) -> Option<Vec<[f32; 3]>> {
    let (tile_side, m) = (side, margin);
    assert_eq!(values.len(), w * h, "mosaic size");
    let f = Frame::find_turned(pattern, w, h, &net.pattern, orientation)?;
    let (tw, th) = f.size(w, h);
    let inner = tile_side - 2 * m;
    // the turned mosaic's coordinate of the padded one's index i: i - MARGIN + o, with o = d - 6 so
    // that the network's (0, 0) falls on the pattern it knows and the first tile starts before
    // the picture; mirrored by whole 6 × 6 cells outside, so the pattern goes on
    let at = |i: isize, d: usize, size: usize| -> usize {
        let j = i - m as isize + d as isize - 6;
        let size = size as isize;
        let k = if j < 0 {
            j.rem_euclid(6) + 6 * (-j - 1).div_euclid(6)
        } else if j >= size {
            let base = (size - 6) - (size - 6).rem_euclid(6);
            base + j.rem_euclid(6) - 6 * (j - size).div_euclid(6)
        } else {
            j
        };
        k.clamp(0, size - 1) as usize
    };
    let wb = inputs.wb;
    let mut out = vec![[0f32; 3]; w * h];
    let (ny, nx) = ((th + 6 - f.dy).div_ceil(inner), (tw + 6 - f.dx).div_ceil(inner));
    let mut buf = vec![0f32; tile_side * tile_side];
    for ty in 0..ny {
        for tx in 0..nx {
            let (y0, x0) = ((ty * inner) as isize, (tx * inner) as isize);
            buf.par_chunks_mut(tile_side).enumerate().for_each(|(yy, row)| {
                let sy = at(y0 + yy as isize, f.dy, th);
                for (xx, v) in row.iter_mut().enumerate() {
                    let sx = at(x0 + xx as isize, f.dx, tw);
                    let (ox, oy) = f.source(sx, sy, w, h);
                    *v = values[oy * w + ox];
                }
            });
            let pic = tile(&buf)?;
            let plane = tile_side * tile_side;
            // the inner part back into the picture: padded index i holds turned coordinate
            // i - m + d - 6 (inside the picture there, no mirror)
            for yy in m..m + inner {
                let j = y0 + yy as isize - m as isize + f.dy as isize - 6;
                if j < 0 || j >= th as isize {
                    continue;
                }
                for xx in m..m + inner {
                    let i = x0 + xx as isize - m as isize + f.dx as isize - 6;
                    if i < 0 || i >= tw as isize {
                        continue;
                    }
                    let (ox, oy) = f.source(i as usize, j as usize, w, h);
                    let p = yy * tile_side + xx;
                    let px = &mut out[oy * w + ox];
                    for c in 0..3 {
                        let s = pic[c * plane + p].max(0.0);
                        px[c] = s * s / wb[c];
                    }
                }
            }
        }
    }
    Some(out)
}

use rayon::prelude::*;

/// The network on the CPU, one tile (slow: for the tests and as the judge of the GPU path).
pub fn tile_cpu(net: &Net, mosaic: &[f32], side: usize, inputs: Inputs) -> Vec<f32> {
    cpu::forward(net, mosaic, side, inputs)
}

/// The burnt photosites taken from `gear-demosaic`'s own path. `net`: the network's picture
/// (camera RGB, not balanced) of the mosaic `values` (`w × h`, black 0, white 1, not balanced,
/// `pattern`), changed in place:
/// - on the burnt photosites (at least [`NEAR`] of their colour's ceiling) and [`GROW`]
///   photosites around, with a passage of about 3 photosites: `rebuild_highlights` then `xtrans`
///   (the network has nothing to read there);
/// - elsewhere the network, plus what the rebuilding changes there (demosaiced rebuilt minus
///   demosaiced as read), so that the two meet without a step.
///
/// Nothing changes in a picture with no burnt photosite. Only the 96-photosite blocks near burnt
/// ones are demosaiced the classical way. Returns how many pixels were taken, wholly or partly.
pub fn protect_highlights(net: &mut [[f32; 3]], values: &[f32], w: usize, h: usize, pattern: gear_demosaic::XTrans, wb: [f32; 3]) -> usize {
    protect_with(net, values, w, h, pattern, wb, |cfa, cw, ch| gear_demosaic::xtrans(cfa, cw, ch, pattern, None))
}

/// [`protect_highlights`] on the 2 × 2 mosaic: its classical path is `rebuild_highlights` then
/// `gear_demosaic::bayer` (`Method::Residual`), as when the network is not asked for.
pub fn protect_highlights_bayer(net: &mut [[f32; 3]], values: &[f32], w: usize, h: usize, pattern: gear_demosaic::Bayer, wb: [f32; 3]) -> usize {
    protect_with(net, values, w, h, pattern, wb, |cfa, cw, ch| gear_demosaic::bayer(cfa, cw, ch, pattern, gear_demosaic::Method::Residual))
}

/// [`protect_highlights`], `demosaic` the classical demosaicing of a balanced window (`cw × ch`,
/// its (0, 0) on a multiple of 6: the pattern's own, 6 × 6 or 2 × 2).
fn protect_with<P: gear_demosaic::Pattern>(net: &mut [[f32; 3]], values: &[f32], w: usize, h: usize, pattern: P, wb: [f32; 3], demosaic: impl Fn(&[f32], usize, usize) -> Vec<[f32; 3]> + Sync) -> usize {
    assert_eq!(values.len(), w * h, "mosaic size");
    let ceiling = gear_demosaic::ceilings(values, w, h, pattern);
    let burnt_at = |x: usize, y: usize| values[y * w + x] >= NEAR * ceiling[pattern.color(x, y)];
    // the weight: 1 within GROW of a burnt photosite, then down over the passage
    const B: usize = 96;
    let (bw, bh) = (w.div_ceil(B), h.div_ceil(B));
    let busy: Vec<bool> = (0..bw * bh)
        .into_par_iter()
        .map(|i| {
            let (bx, by) = (i % bw, i / bw);
            let (x0, y0) = ((bx * B).saturating_sub(REACH), (by * B).saturating_sub(REACH));
            let (x1, y1) = ((bx * B + B + REACH).min(w), (by * B + B + REACH).min(h));
            (y0..y1).any(|y| (x0..x1).any(|x| burnt_at(x, y)))
        })
        .collect();
    let blocks: Vec<usize> = (0..bw * bh).filter(|&i| busy[i]).collect();
    if blocks.is_empty() {
        return 0;
    }
    let ceiling_b = [ceiling[0] * wb[0], ceiling[1] * wb[1], ceiling[2] * wb[2]];
    // each busy block, demosaiced in a window aligned on the pattern (with a margin for the
    // demosaicing and the rebuilding to read around)
    let done: Vec<(usize, Vec<[f32; 3]>, usize)> = blocks
        .par_iter()
        .map(|&i| {
            let (bx, by) = (i % bw, i / bw);
            let x0 = (bx * B).saturating_sub(PAD) / 6 * 6;
            let y0 = (by * B).saturating_sub(PAD) / 6 * 6;
            let x1 = (bx * B + B + PAD).min(w);
            let y1 = (by * B + B + PAD).min(h);
            let (cw, ch) = (x1 - x0, y1 - y0);
            // x0, y0 multiples of 6: the window's pattern is the mosaic's
            let mut cfa: Vec<f32> = (0..cw * ch).map(|k| values[(y0 + k / cw) * w + x0 + k % cw] * wb[pattern.color(k % cw, k / cw)]).collect();
            let plain = demosaic(&cfa, cw, ch);
            gear_demosaic::rebuild_highlights(&mut cfa, cw, ch, pattern, ceiling_b);
            let rebuilt = demosaic(&cfa, cw, ch);
            // the weight over the window (PAD >= REACH: the block's pixels see all they need)
            let grown = dilate(&(0..cw * ch).map(|k| burnt_at(x0 + k % cw, y0 + k / cw)).collect::<Vec<_>>(), cw, ch, GROW);
            let wgt = gauss(&grown, cw, ch);
            let (ox0, oy0, ox1, oy1) = (bx * B, by * B, (bx * B + B).min(w), (by * B + B).min(h));
            let mut px = Vec::with_capacity((ox1 - ox0) * (oy1 - oy0));
            let mut taken = 0;
            for y in oy0..oy1 {
                for x in ox0..ox1 {
                    let k = (y - y0) * cw + (x - x0);
                    let wgt = (wgt[k] * 1.5).min(1.0);
                    let n = net[y * w + x];
                    let mut o = [0f32; 3];
                    for c in 0..3 {
                        let (r, p) = (rebuilt[k][c] / wb[c], plain[k][c] / wb[c]);
                        o[c] = (1.0 - wgt) * (n[c] + (r - p)) + wgt * r;
                    }
                    if wgt > 0.01 {
                        taken += 1;
                    }
                    px.push(o);
                }
            }
            (i, px, taken)
        })
        .collect();
    let mut taken = 0;
    for (i, px, t) in done {
        let (bx, by) = (i % bw, i / bw);
        let (ox0, oy0, ox1) = (bx * B, by * B, (bx * B + B).min(w));
        let rw = ox1 - ox0;
        for (k, p) in px.into_iter().enumerate() {
            net[(oy0 + k / rw) * w + ox0 + k % rw] = p;
        }
        taken += t;
    }
    taken
}

/// This close under its colour's ceiling, a photosite counts as burnt (as `rebuild_highlights`).
pub const NEAR: f32 = 0.985;
/// Photosites around a burnt one still taken wholly from the classical path (the demosaicing
/// reads that far).
pub const GROW: usize = 2;
/// How far a burnt photosite still weighs, in photosites: GROW, then the passage.
const REACH: usize = GROW + SPREAD;
/// The reach of the passage's Gaussian (sigma 1.5).
const SPREAD: usize = 6;
/// The margin read around a block by the classical path (at least REACH).
const PAD: usize = 24;

/// `m` grown by `r` photosites (a square), as 0 or 1.
fn dilate(m: &[bool], w: usize, h: usize, r: usize) -> Vec<f32> {
    let mut row = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            row[y * w + x] = (x.saturating_sub(r)..(x + r + 1).min(w)).any(|i| m[y * w + i]);
        }
    }
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            out[y * w + x] = if (y.saturating_sub(r)..(y + r + 1).min(h)).any(|j| row[j * w + x]) { 1.0 } else { 0.0 };
        }
    }
    out
}

/// A Gaussian blur (sigma 1.5, reach SPREAD), the borders repeated.
fn gauss(m: &[f32], w: usize, h: usize) -> Vec<f32> {
    const S: f32 = 1.5;
    let r = SPREAD as isize;
    let k: Vec<f32> = (-r..=r).map(|d| (-((d * d) as f32) / (2.0 * S * S)).exp()).collect();
    let sum: f32 = k.iter().sum();
    let k: Vec<f32> = k.iter().map(|v| v / sum).collect();
    let mut t = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            t[y * w + x] = (-r..=r).map(|d| k[(d + r) as usize] * m[y * w + (x as isize + d).clamp(0, w as isize - 1) as usize]).sum();
        }
    }
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            out[y * w + x] = (-r..=r).map(|d| k[(d + r) as usize] * t[(y as isize + d).clamp(0, h as isize - 1) as usize * w + x]).sum();
        }
    }
    out
}

/// Red and blue realigned on green (the lens' lateral chromatic aberration, as `gear-demosaic`
/// measures it): each takes what it shows at (x, y) + its displacement, by a Catmull-Rom cubic.
pub fn realign(rgb: &mut [[f32; 3]], w: usize, h: usize, lens: &gear_demosaic::Lateral) {
    for c in [0usize, 2] {
        let plane: Vec<f32> = rgb.iter().map(|p| p[c]).collect();
        let at = |x: isize, y: isize| plane[(y.clamp(0, h as isize - 1) as usize) * w + x.clamp(0, w as isize - 1) as usize];
        let cubic = |t: f32| {
            let t2 = t * t;
            let t3 = t2 * t;
            [(-t3 + 2.0 * t2 - t) / 2.0, (3.0 * t3 - 5.0 * t2 + 2.0) / 2.0, (-3.0 * t3 + 4.0 * t2 + t) / 2.0, (t3 - t2) / 2.0]
        };
        rgb.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for (x, px) in row.iter_mut().enumerate() {
                let [dx, dy] = lens.shift(c, x as f32, y as f32);
                if dx == 0.0 && dy == 0.0 {
                    continue;
                }
                let (fx, fy) = (x as f32 + dx, y as f32 + dy);
                let (ix, iy) = (fx.floor() as isize, fy.floor() as isize);
                let (kx, ky) = (cubic(fx - ix as f32), cubic(fy - iy as f32));
                let mut v = 0f32;
                for j in 0..4 {
                    let mut r = 0f32;
                    for i in 0..4 {
                        r += kx[i] * at(ix - 1 + i as isize, iy - 1 + j as isize);
                    }
                    v += ky[j] * r;
                }
                px[c] = v;
            }
        });
    }
}

#[cfg(test)]
mod tests;
