//! adam-core: fundamental types of Gear Comp's image model.
//!
//! Phase 0: deliberately minimal. Tiles, the pyramid and the hash
//! come in later steps.

pub mod alloc_probe;
pub mod panics;
pub mod platform;
pub mod scene;
pub mod session_log;

use std::fmt;

/// Sample type of a channel, as stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SampleType {
    Half,
    Float,
    UInt,
}

impl SampleType {
    pub fn bytes(self) -> usize {
        match self {
            SampleType::Half => 2,
            SampleType::Float | SampleType::UInt => 4,
        }
    }
}

/// Closed-open integer rectangle: [x0, x1) × [y0, y1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Box2i {
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
}

impl Box2i {
    pub fn new(x0: i32, y0: i32, x1: i32, y1: i32) -> Self {
        Self { x0, y0, x1, y1 }
    }
    pub fn from_pos_size(x: i32, y: i32, w: usize, h: usize) -> Self {
        Self { x0: x, y0: y, x1: x + w as i32, y1: y + h as i32 }
    }
    pub fn width(&self) -> usize {
        (self.x1 - self.x0).max(0) as usize
    }
    pub fn height(&self) -> usize {
        (self.y1 - self.y0).max(0) as usize
    }
    pub fn area(&self) -> usize {
        self.width() * self.height()
    }
    pub fn is_empty(&self) -> bool {
        self.x1 <= self.x0 || self.y1 <= self.y0
    }
}

impl fmt::Display for Box2i {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}x{} @({},{})", self.width(), self.height(), self.x0, self.y0)
    }
}

/// Description of a named channel: `layer.channel` (e.g. `diffuse_direct.R`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ChannelDesc {
    pub name: String,
    pub sample_type: SampleType,
}

/// A pixel plane of a single channel, in float32, covering `window`.
/// Row by row, origin at top left (EXR convention).
#[derive(Clone, Debug)]
pub struct PlaneF32 {
    pub window: Box2i,
    pub data: Vec<f32>,
}

impl PlaneF32 {
    pub fn zeros(window: Box2i) -> Self {
        Self { window, data: vec![0.0; window.area()] }
    }
    pub fn width(&self) -> usize {
        self.window.width()
    }
    pub fn height(&self) -> usize {
        self.window.height()
    }
    pub fn row(&self, y: usize) -> &[f32] {
        let w = self.width();
        &self.data[y * w..(y + 1) * w]
    }
    pub fn row_mut(&mut self, y: usize) -> &mut [f32] {
        let w = self.width();
        &mut self.data[y * w..(y + 1) * w]
    }
}

// ----------------------------------------------------------------- tiles --

/// Engine tile size (pixels), the same at every level.
pub const TILE: u32 = 256;

/// Tile coordinate in the grid of a pyramid level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TileCoord {
    pub tx: u32,
    pub ty: u32,
}

/// Image dimensions at pyramid level `level` (rounded up).
pub fn level_size(w: u32, h: u32, level: u32) -> (u32, u32) {
    let d = 1u32 << level;
    (w.div_ceil(d).max(1), h.div_ceil(d).max(1))
}

/// Number of tiles in x and y for a `w`×`h` image.
pub fn tile_grid(w: u32, h: u32) -> (u32, u32) {
    (w.div_ceil(TILE), h.div_ceil(TILE))
}

/// Number of pyramid levels until the image fits in one tile.
pub fn level_count(w: u32, h: u32) -> u32 {
    let mut l = 0;
    while level_size(w, h, l).0 > TILE || level_size(w, h, l).1 > TILE {
        l += 1;
    }
    l + 1
}

/// Tiles covering the rectangle `[x0,x1)×[y0,y1)` in pixels of a level,
/// clipped to the grid of the `w`×`h` image at that level.
pub fn tiles_covering(w: u32, h: u32, x0: f32, y0: f32, x1: f32, y1: f32) -> Vec<TileCoord> {
    let (gx, gy) = tile_grid(w, h);
    let tx0 = (x0.floor().max(0.0) as u32 / TILE).min(gx.saturating_sub(1));
    let ty0 = (y0.floor().max(0.0) as u32 / TILE).min(gy.saturating_sub(1));
    let tx1 = ((x1.ceil().max(0.0) as u32).div_ceil(TILE)).clamp(tx0 + 1, gx);
    let ty1 = ((y1.ceil().max(0.0) as u32).div_ceil(TILE)).clamp(ty0 + 1, gy);
    if x1 <= 0.0 || y1 <= 0.0 || x0 >= w as f32 || y0 >= h as f32 {
        return Vec::new();
    }
    let mut v = Vec::with_capacity(((tx1 - tx0) * (ty1 - ty0)) as usize);
    for ty in ty0..ty1 {
        for tx in tx0..tx1 {
            v.push(TileCoord { tx, ty });
        }
    }
    v
}
