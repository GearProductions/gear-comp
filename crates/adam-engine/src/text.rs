//! Text: glyph outlines read with skrifa, filled by an exact area computation (no
//! supersampling). Shared by Digital Film's edge markings (`dfilm::effects::text_alpha`) and the
//! Text node (slates, burn-ins).
//!
//! Text node:
//! - message on several lines, with tokens replaced at each frame: `{frame}`, `{frame:04}` (zero
//!   padded to 4 digits), `{fps}`, `{scene}` (scene file name without its extension), `{node}`,
//!   `{date}` (YYYY-MM-DD, local), `{tc}` (timecode: from the upstream clip's start timecode when
//!   it has one, otherwise from the frame number and the frame rate, like the timeline);
//! - font: a font file installed on the machine (`platform::font_dirs`), or the interface font
//!   (Segoe UI, then close fonts on Linux and macOS);
//! - size in pixels at full resolution, position of an anchor (x, y from the top left), lines
//!   justified left / centre / right on it, the block hung by its top, centre or bottom;
//!   tracking (pixels added after each character) and leading (line spacing × the font's);
//! - colour and opacity, optional background box (padding, colour, opacity) for burn-ins;
//! - output: the text premultiplied over the input (Merge "over", limited by the mask), or
//!   alone in the project format when nothing is connected.
//!
//! The text is rasterised on the CPU at each resolution level (cached by its content), sent as
//! tiles, and laid over the input by the Merge kernel.

use crate::dfilm_eval::hstr;
use crate::*;

// ------------------------------------------------------------- outlines --

/// Pen collecting the outlines of glyphs as line segments (curves flattened), y down.
pub(crate) struct GlyphPen {
    pub ox: f32,
    pub oy: f32,
    cur: (f32, f32),
    start: (f32, f32),
    pub segs: Vec<[f32; 4]>,
}

impl GlyphPen {
    /// Pen whose glyph origin (baseline, left) is at (ox, oy).
    pub fn new(ox: f32, oy: f32) -> Self {
        GlyphPen { ox, oy, cur: (0.0, 0.0), start: (0.0, 0.0), segs: Vec::new() }
    }
    fn p(&self, x: f32, y: f32) -> (f32, f32) {
        (self.ox + x, self.oy - y)
    }
    fn seg(&mut self, b: (f32, f32)) {
        self.segs.push([self.cur.0, self.cur.1, b.0, b.1]);
        self.cur = b;
    }
}

impl skrifa::outline::OutlinePen for GlyphPen {
    fn move_to(&mut self, x: f32, y: f32) {
        self.cur = self.p(x, y);
        self.start = self.cur;
    }
    fn line_to(&mut self, x: f32, y: f32) {
        let b = self.p(x, y);
        self.seg(b);
    }
    fn quad_to(&mut self, cx: f32, cy: f32, x: f32, y: f32) {
        let (a, c, b) = (self.cur, self.p(cx, cy), self.p(x, y));
        for i in 1..=16 {
            let t = i as f32 / 16.0;
            let u = 1.0 - t;
            self.seg((u * u * a.0 + 2.0 * u * t * c.0 + t * t * b.0, u * u * a.1 + 2.0 * u * t * c.1 + t * t * b.1));
        }
    }
    fn curve_to(&mut self, c0x: f32, c0y: f32, c1x: f32, c1y: f32, x: f32, y: f32) {
        let (a, c0, c1, b) = (self.cur, self.p(c0x, c0y), self.p(c1x, c1y), self.p(x, y));
        for i in 1..=24 {
            let t = i as f32 / 24.0;
            let u = 1.0 - t;
            let (k0, k1, k2, k3) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
            self.seg((k0 * a.0 + k1 * c0.0 + k2 * c1.0 + k3 * b.0, k0 * a.1 + k1 * c0.1 + k2 * c1.1 + k3 * b.1));
        }
    }
    fn close(&mut self) {
        if self.cur != self.start {
            let s = self.start;
            self.seg(s);
        }
    }
}

/// A font at one size, ready to draw (outlines hinted like FreeType when possible).
pub(crate) struct Face<'a> {
    pub font: skrifa::FontRef<'a>,
    outlines: skrifa::outline::OutlineGlyphCollection<'a>,
    hint: Option<skrifa::outline::HintingInstance>,
    size: skrifa::instance::Size,
}

impl<'a> Face<'a> {
    pub fn new(data: &'a [u8], size: f32) -> Option<Self> {
        use skrifa::instance::{LocationRef, Size};
        use skrifa::outline::{HintingInstance, HintingOptions};
        use skrifa::MetadataProvider;
        // index 0: a plain font, or the first face of a collection (.ttc)
        let font = skrifa::FontRef::from_index(data, 0).ok()?;
        let outlines = font.outline_glyphs();
        let size = Size::new(size);
        let hint = HintingInstance::new(&outlines, size, LocationRef::default(), HintingOptions::default()).ok();
        Some(Face { font, outlines, hint, size })
    }

    /// Ascent, descent (negative) and line gap, in pixels.
    pub fn metrics(&self) -> (f32, f32, f32) {
        use skrifa::MetadataProvider;
        let m = self.font.metrics(self.size, skrifa::instance::LocationRef::default());
        (m.ascent, m.descent, m.leading)
    }

    /// Draws `txt` on one line from the pen's origin: each character's advance (rounded to whole
    /// pixels with `round`, as PIL does) plus `tracking`. Characters the font lacks are skipped.
    pub fn draw_run(&self, txt: &str, pen: &mut GlyphPen, tracking: f32, round: bool) {
        use skrifa::instance::LocationRef;
        use skrifa::outline::DrawSettings;
        use skrifa::MetadataProvider;
        let gm = self.font.glyph_metrics(self.size, LocationRef::default());
        let charmap = self.font.charmap();
        for c in txt.chars() {
            let Some(gid) = charmap.map(c) else { continue };
            let Some(glyph) = self.outlines.get(gid) else { continue };
            let m = match &self.hint {
                Some(h) => glyph.draw(h, &mut *pen).ok(),
                None => glyph.draw(DrawSettings::unhinted(self.size, LocationRef::default()), &mut *pen).ok(),
            };
            let adv = m.and_then(|m| m.advance_width).or_else(|| gm.advance_width(gid)).unwrap_or(0.0);
            pen.ox += (if round { adv.round() } else { adv }) + tracking;
        }
    }
}

/// Coverage (0..1) of the closed outlines `segs` over a `tw × th` image whose pixel (x, y) is
/// the square [x, x+1] × [y, y+1]: signed area accumulated per cell, then summed along the rows
/// (non-zero winding). `quantize`: rounded to 8 bits like PIL. The segments must stay within
/// 0 ≤ x ≤ tw (see `clip_x`); above and below the image they are clipped here.
pub(crate) fn coverage(segs: &[[f32; 4]], tw: usize, th: usize, quantize: bool) -> Vec<f32> {
    let w = tw + 2;
    let mut acc = vec![0f32; w * th + 2];
    for s in segs {
        let (mut p0, mut p1, mut dir) = ((s[0], s[1]), (s[2], s[3]), 1.0f32);
        if p0.1 == p1.1 {
            continue;
        }
        if p0.1 > p1.1 {
            std::mem::swap(&mut p0, &mut p1);
            dir = -1.0;
        }
        let dxdy = (p1.0 - p0.0) / (p1.1 - p0.1);
        let mut x = p0.0;
        let y0 = p0.1.max(0.0) as usize;
        if p0.1 < 0.0 {
            x -= p0.1 * dxdy;
        }
        for y in y0..th.min(p1.1.ceil() as usize) {
            let ls = y * w;
            let dy = ((y + 1) as f32).min(p1.1) - (y as f32).max(p0.1);
            let xn = x + dxdy * dy;
            let d = dy * dir;
            let (x0, x1) = if x < xn { (x, xn) } else { (xn, x) };
            let (x0f, x1c) = (x0.floor(), x1.ceil());
            let (x0i, x1i) = (x0f.max(0.0) as usize, x1c.max(0.0) as usize);
            if x1i <= x0i + 1 {
                let xmf = 0.5 * (x + xn) - x0f;
                acc[ls + x0i] += d - d * xmf;
                acc[ls + x0i + 1] += d * xmf;
            } else {
                let sinv = 1.0 / (x1 - x0);
                let x0r = x0 - x0f;
                let a0 = 0.5 * sinv * (1.0 - x0r) * (1.0 - x0r);
                let x1r = x1 - x1c + 1.0;
                let am = 0.5 * sinv * x1r * x1r;
                acc[ls + x0i] += d * a0;
                if x1i == x0i + 2 {
                    acc[ls + x0i + 1] += d * (1.0 - a0 - am);
                } else {
                    let a1 = sinv * (1.5 - x0r);
                    acc[ls + x0i + 1] += d * (a1 - a0);
                    for xi in x0i + 2..x1i - 1 {
                        acc[ls + xi] += d * sinv;
                    }
                    let a2 = a1 + (x1i - x0i - 3) as f32 * sinv;
                    acc[ls + x1i - 1] += d * (1.0 - a2 - am);
                }
                acc[ls + x1i] += d * am;
            }
            x = xn;
        }
    }
    let mut out = vec![0f32; tw * th];
    for y in 0..th {
        let mut sum = 0f32;
        for x in 0..tw {
            sum += acc[y * w + x];
            let v = sum.abs().min(1.0);
            out[y * tw + x] = if quantize { (v * 255.0).round() / 255.0 } else { v };
        }
    }
    out
}

/// Segments brought within 0 ≤ x ≤ `tw` without changing the coverage inside: each segment is
/// cut where it crosses x = 0 or x = tw, and the parts outside are laid on that line (what lies
/// left of the image only counts through its winding, what lies right of it not at all).
pub(crate) fn clip_x(segs: &[[f32; 4]], tw: f32) -> Vec<[f32; 4]> {
    let mut out = Vec::with_capacity(segs.len());
    for s in segs {
        let (a, b) = ((s[0], s[1]), (s[2], s[3]));
        // cut points (parameter t) at the two edges
        let mut ts = vec![0.0f32, 1.0];
        for edge in [0.0, tw] {
            if (a.0 - edge) * (b.0 - edge) < 0.0 {
                ts.push((edge - a.0) / (b.0 - a.0));
            }
        }
        ts.sort_by(f32::total_cmp);
        let at = |t: f32| (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
        for k in 0..ts.len() - 1 {
            let (p, q) = (at(ts[k]), at(ts[k + 1]));
            let mid = 0.5 * (p.0 + q.0);
            let x = |v: f32| {
                if mid < 0.0 {
                    0.0
                } else if mid > tw {
                    tw
                } else {
                    v.clamp(0.0, tw)
                }
            };
            out.push([x(p.0), p.1, x(q.0), q.1]);
        }
    }
    out
}

// ---------------------------------------------------------------- fonts --

/// Default font of the Text node: the interface's (Segoe UI), then close fonts elsewhere.
pub const DEFAULT_FONTS: &[&str] = &[
    "segoeui.ttf",
    "Inter-Regular.ttf",
    "NotoSans-Regular.ttf",
    "Ubuntu-R.ttf",
    "Cantarell-Regular.otf",
    "DejaVuSans.ttf",
    "Arial.ttf",
    "arial.ttf",
    "LiberationSans-Regular.ttf",
];

/// Font files installed on the machine (file names, sorted without case), from the system's and
/// the user's font folders. Read once.
pub fn installed_fonts() -> &'static [String] {
    static LIST: OnceLock<Vec<String>> = OnceLock::new();
    LIST.get_or_init(|| {
        let mut v: Vec<String> = Vec::new();
        let mut stack: Vec<(PathBuf, u32)> = adam_core::platform::font_dirs().into_iter().map(|d| (d, 0)).collect();
        while let Some((d, depth)) = stack.pop() {
            for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
                let p = e.path();
                if p.is_dir() {
                    if depth < 4 {
                        stack.push((p, depth + 1));
                    }
                } else if p.extension().and_then(|x| x.to_str()).is_some_and(|x| ["ttf", "otf", "ttc"].contains(&x.to_ascii_lowercase().as_str())) {
                    if let Some(n) = p.file_name() {
                        v.push(n.to_string_lossy().to_string());
                    }
                }
            }
        }
        v.sort_by_key(|n| n.to_lowercase());
        v.dedup_by(|a, b| a.eq_ignore_ascii_case(b));
        v
    })
}

/// Bytes of a font file by name (empty: the default font); a font that is not installed falls
/// back to the default one. Read once per name.
pub fn font_data(name: &str) -> Option<Arc<Vec<u8>>> {
    static FONTS: Mutex<Option<HashMap<String, Option<Arc<Vec<u8>>>>>> = Mutex::new(None);
    let mut g = FONTS.lock().unwrap_or_else(|e| e.into_inner());
    let map = g.get_or_insert_with(HashMap::new);
    if let Some(f) = map.get(name) {
        return f.clone();
    }
    let read = |names: &[&str]| adam_core::platform::find_font(names).and_then(|p| std::fs::read(p).ok()).map(Arc::new);
    let f = if name.is_empty() { None } else { read(&[name]) }.or_else(|| read(DEFAULT_FONTS));
    map.insert(name.to_string(), f.clone());
    f
}

// --------------------------------------------------------------- tokens --

/// What the tokens of a message stand for at one frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TokenContext {
    pub frame: i32,
    /// Frames per second (0: 25).
    pub fps: f32,
    pub scene: String,
    pub node: String,
    pub date: String,
    /// Start timecode of the upstream clip, in frames, and the timeline frame it is shown at.
    pub tc_start: Option<(i64, i32)>,
}

impl TokenContext {
    fn fps(&self) -> f32 {
        if self.fps > 0.0 {
            self.fps
        } else {
            25.0
        }
    }
}

/// `{frame}`… replaced in `msg`; an unknown token stays as written.
pub fn expand(msg: &str, ctx: &TokenContext) -> String {
    let mut out = String::with_capacity(msg.len() + 16);
    let mut rest = msg;
    while let Some(i) = rest.find('{') {
        out.push_str(&rest[..i]);
        let after = &rest[i + 1..];
        let Some(j) = after.find('}') else {
            out.push_str(&rest[i..]);
            return out;
        };
        let token = &after[..j];
        // another '{' before the '}': this one is a lone brace, text (a token may follow)
        if token.contains('{') {
            out.push('{');
            rest = after;
            continue;
        }
        match token_value(token, ctx) {
            Some(v) => out.push_str(&v),
            None => {
                out.push('{');
                out.push_str(token);
                out.push('}');
            }
        }
        rest = &after[j + 1..];
    }
    out.push_str(rest);
    out
}

fn token_value(token: &str, ctx: &TokenContext) -> Option<String> {
    Some(match token {
        "frame" => ctx.frame.to_string(),
        "fps" => {
            let f = ctx.fps();
            if (f - f.round()).abs() < 1e-3 {
                format!("{f:.0}")
            } else {
                format!("{f:.3}").trim_end_matches('0').to_string()
            }
        }
        "scene" => ctx.scene.clone(),
        "node" => ctx.node.clone(),
        "date" => ctx.date.clone(),
        "tc" => {
            let frames = match ctx.tc_start {
                // in 64 bits: a clip's first frame can be far from the current one
                Some((start, first)) => start.saturating_add(ctx.frame as i64 - first as i64),
                None => ctx.frame as i64,
            };
            timecode(frames, ctx.fps())
        }
        _ => {
            // {frame:04}: zero padded to that many digits
            let width: usize = token.strip_prefix("frame:")?.parse().ok()?;
            let f = ctx.frame;
            if f < 0 {
                format!("-{:0w$}", -(f as i64), w = width.saturating_sub(1).min(32))
            } else {
                format!("{f:0w$}", w = width.min(32))
            }
        }
    })
}

/// HH:MM:SS:FF of a frame count, counted in whole frames at the integer rate closest to `fps`
/// (like the timeline).
pub fn timecode(frames: i64, fps: f32) -> String {
    let base = fps.round().max(1.0) as i64;
    let f = frames.max(0);
    let (ff, s) = (f % base, f / base);
    format!("{:02}:{:02}:{:02}:{:02}", s / 3600, (s / 60) % 60, s % 60, ff)
}

/// Frame count of a timecode "HH:MM:SS:FF" (";" or "." before the frames for drop-frame
/// counts, read as plain counts).
pub fn parse_timecode(tc: &str, fps: f32) -> Option<i64> {
    let base = fps.round().max(1.0) as i64;
    let parts: Vec<i64> = tc.trim().split([':', ';', '.']).map(|p| p.parse().ok()).collect::<Option<_>>()?;
    let [h, m, s, f] = parts[..] else { return None };
    if !(h >= 0 && (0..60).contains(&m) && (0..60).contains(&s) && f >= 0) {
        return None;
    }
    // absurd hours (or frames) no frame count holds: no timecode (the count wrapped around)
    h.checked_mul(3600)?.checked_add(m * 60 + s)?.checked_mul(base)?.checked_add(f)
}

// ------------------------------------------------------------ the node --

/// Justification of the lines on the anchor, and how the block hangs from it.
pub const TEXT_JUSTIFY: [&str; 3] = ["left", "centre", "right"];
pub const TEXT_ANCHORS: [&str; 3] = ["top", "centre", "bottom"];
/// Tokens of the message, with what they give (panel help).
pub const TEXT_TOKENS: [(&str, &str); 7] = [
    ("{frame}", "frame number"),
    ("{frame:04}", "frame number on 4 digits (0012)"),
    ("{fps}", "frame rate"),
    ("{scene}", "scene file name"),
    ("{node}", "name of this node"),
    ("{date}", "today's date (YYYY-MM-DD)"),
    ("{tc}", "timecode (the clip's own when it has one)"),
];

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct TextParams {
    /// Text, on several lines, with tokens (`{frame}`…).
    pub message: String,
    /// Font file name (`arial.ttf`); empty: the interface font.
    pub font: String,
    /// Font size in pixels at full resolution.
    pub size: f32,
    /// Anchor point, in pixels from the top left.
    pub position: [f32; 2],
    /// 0 left, 1 centre, 2 right (`TEXT_JUSTIFY`).
    pub justify: u32,
    /// 0 top, 1 centre, 2 bottom (`TEXT_ANCHORS`).
    pub anchor: u32,
    /// Colour (scene-linear) and opacity.
    pub color: [f32; 3],
    pub opacity: f32,
    /// Pixels added after each character (full resolution), and line spacing (× the font's).
    pub tracking: f32,
    pub leading: f32,
    /// Box behind the text: padding in pixels (full resolution), colour, opacity.
    pub background: bool,
    pub bg_padding: f32,
    pub bg_color: [f32; 3],
    pub bg_opacity: f32,
    pub mask_invert: bool,
}

impl Default for TextParams {
    fn default() -> Self {
        TextParams {
            message: "Text".into(),
            font: String::new(),
            size: 48.0,
            position: [100.0, 100.0],
            justify: 0,
            anchor: 0,
            color: [1.0; 3],
            opacity: 1.0,
            tracking: 0.0,
            leading: 1.0,
            background: false,
            bg_padding: 10.0,
            bg_color: [0.0; 3],
            bg_opacity: 0.6,
            mask_invert: false,
        }
    }
}

impl TextParams {
    /// Tokens whose value changes with the frame, with the frame rate, with the node's name.
    pub fn uses_frame(&self) -> bool {
        self.message.contains("{frame") || self.message.contains("{tc}")
    }
    pub fn uses_fps(&self) -> bool {
        self.message.contains("{fps}") || self.message.contains("{tc}")
    }
    pub fn uses_node(&self) -> bool {
        self.message.contains("{node}")
    }
}

/// The text of a node drawn at one resolution level: premultiplied rgba over a rectangle of
/// level pixels whose top-left pixel is (x0, y0).
#[derive(Clone, Debug)]
pub struct TextRaster {
    pub x0: i64,
    pub y0: i64,
    pub w: usize,
    pub h: usize,
    pub rgba: Vec<[f32; 4]>,
}

impl TextRaster {
    /// Pixel (x, y) of the level image (transparent outside the rectangle).
    pub fn at(&self, x: i64, y: i64) -> [f32; 4] {
        let (u, v) = (x - self.x0, y - self.y0);
        if u < 0 || v < 0 || u >= self.w as i64 || v >= self.h as i64 {
            return [0.0; 4];
        }
        self.rgba[v as usize * self.w + u as usize]
    }

    /// Does the rectangle reach into tile `t`?
    pub fn touches(&self, t: TileCoord) -> bool {
        let (x0, y0) = ((t.tx * TILE) as i64, (t.ty * TILE) as i64);
        let (x1, y1) = (x0 + TILE as i64, y0 + TILE as i64);
        self.x0 < x1 && self.x0 + self.w as i64 > x0 && self.y0 < y1 && self.y0 + self.h as i64 > y0
    }

    /// Tile `t` in the pool format (half rgba).
    pub fn tile_words(&self, t: TileCoord) -> Vec<u32> {
        let ts = TILE as usize;
        let mut words = vec![0u32; SLOT_U32 as usize];
        let h = |v: f32| half::f16::from_f32(v).to_bits() as u32;
        for py in 0..ts {
            for px in 0..ts {
                let c = self.at((t.tx as usize * ts + px) as i64, (t.ty as usize * ts + py) as i64);
                if c == [0.0; 4] {
                    continue;
                }
                let i = (py * ts + px) * 2;
                words[i] = h(c[0]) | h(c[1]) << 16;
                words[i + 1] = h(c[2]) | h(c[3]) << 16;
            }
        }
        words
    }
}

/// Exact coverage of the pixel square [x, x+1] × [y, y+1] by the rectangle `r` (x0, y0, x1, y1).
fn rect_cover(r: [f32; 4], x: f32, y: f32) -> f32 {
    let cx = (r[2].min(x + 1.0) - r[0].max(x)).clamp(0.0, 1.0);
    let cy = (r[3].min(y + 1.0) - r[1].max(y)).clamp(0.0, 1.0);
    cx * cy
}

/// Draws `text` (tokens already replaced) with the settings of `tp` at scale `scale` (1 / 2^level)
/// in an image of `lw × lh` level pixels. None: nothing visible.
pub fn rasterize(tp: &TextParams, text: &str, scale: f32, lw: u32, lh: u32) -> Option<TextRaster> {
    let data = font_data(&tp.font)?;
    let size = tp.size * scale;
    if !(size > 0.05) || !(scale > 0.0) {
        return None;
    }
    let face = Face::new(&data, size)?;
    let (ascent, descent, gap) = face.metrics();
    let line_h = (ascent - descent + gap) * tp.leading;
    let tracking = tp.tracking * scale;
    let lines: Vec<&str> = text.split('\n').map(|l| l.trim_end_matches('\r')).collect();
    let block_h = ascent - descent + (lines.len().saturating_sub(1)) as f32 * line_h;
    let [px, py] = [tp.position[0] * scale, tp.position[1] * scale];
    let top = py - block_h * [0.0, 0.5, 1.0][tp.anchor.min(2) as usize];
    let mut segs: Vec<[f32; 4]> = Vec::new();
    let mut extent: Option<[f32; 2]> = None;
    for (i, line) in lines.iter().enumerate() {
        let mut pen = GlyphPen::new(0.0, 0.0);
        face.draw_run(line, &mut pen, tracking, false);
        // width: the advances, without the tracking after the last character
        let width = if line.is_empty() { 0.0 } else { (pen.ox - tracking).max(0.0) };
        let x = px - width * [0.0, 0.5, 1.0][tp.justify.min(2) as usize];
        let base = top + ascent + i as f32 * line_h;
        segs.extend(pen.segs.iter().map(|s| [s[0] + x, s[1] + base, s[2] + x, s[3] + base]));
        if width > 0.0 {
            extent = Some(extent.map_or([x, x + width], |e| [e[0].min(x), e[1].max(x + width)]));
        }
    }
    let pad = tp.bg_padding.max(0.0) * scale;
    let bg = extent.filter(|_| tp.background && tp.bg_opacity > 0.0).map(|e| [e[0] - pad, top - pad, e[1] + pad, top + block_h + pad]);
    if segs.is_empty() && bg.is_none() {
        return None;
    }
    // extent of what is drawn, within the image
    let mut b = bg.unwrap_or([f32::MAX, f32::MAX, f32::MIN, f32::MIN]);
    for s in &segs {
        b = [b[0].min(s[0]).min(s[2]), b[1].min(s[1]).min(s[3]), b[2].max(s[0]).max(s[2]), b[3].max(s[1]).max(s[3])];
    }
    let x0 = (b[0].floor() as i64 - 1).max(0);
    let y0 = (b[1].floor() as i64 - 1).max(0);
    let x1 = (b[2].ceil() as i64 + 1).min(lw as i64);
    let y1 = (b[3].ceil() as i64 + 1).min(lh as i64);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let (w, h) = ((x1 - x0) as usize, (y1 - y0) as usize);
    let local: Vec<[f32; 4]> = segs.iter().map(|s| [s[0] - x0 as f32, s[1] - y0 as f32, s[2] - x0 as f32, s[3] - y0 as f32]).collect();
    let cov = coverage(&clip_x(&local, w as f32), w, h, false);
    let op = tp.opacity.clamp(0.0, 1.0);
    let bo = tp.bg_opacity.clamp(0.0, 1.0);
    let mut rgba = vec![[0f32; 4]; w * h];
    for y in 0..h {
        for x in 0..w {
            let t = cov[y * w + x] * op;
            let k = match bg {
                Some(r) => rect_cover(r, (x0 + x as i64) as f32, (y0 + y as i64) as f32) * bo * (1.0 - t),
                None => 0.0,
            };
            rgba[y * w + x] =
                [tp.color[0] * t + tp.bg_color[0] * k, tp.color[1] * t + tp.bg_color[1] * k, tp.color[2] * t + tp.bg_color[2] * k, t + k];
        }
    }
    Some(TextRaster { x0, y0, w, h, rgba })
}

/// Text rasters and clip timecodes kept by the engine.
#[derive(Default)]
pub(crate) struct TextCache {
    rasters: HashMap<u64, Arc<Option<TextRaster>>>,
    /// Start timecode of each clip file as written in it, read once (counted in frames at the
    /// scene's rate of each look: the rate can change after).
    clip_tc: HashMap<String, Option<String>>,
}

impl Engine {
    /// Token values for Text node `n` at the current frame.
    pub fn text_context(&mut self, n: usize) -> TokenContext {
        let scene = Path::new(&self.scene_name).file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let node = self.graph.get(n).map(|x| x.name.clone()).unwrap_or_default();
        let uses_tc = matches!(self.graph.get(n).map(|x| &x.kind), Some(NodeKind::Text(tp)) if tp.message.contains("{tc}"));
        let tc_start = if uses_tc { self.clip_timecode(n) } else { None };
        TokenContext { frame: self.graph.frame, fps: self.graph.fps, scene, node, date: adam_core::session_log::local_now().date(), tc_start }
    }

    /// Message of Text node `n` with its tokens replaced (None: not a Text node).
    pub fn text_message(&mut self, n: usize) -> Option<String> {
        let msg = match self.graph.get(n).map(|x| &x.kind) {
            Some(NodeKind::Text(tp)) => tp.message.clone(),
            _ => return None,
        };
        let ctx = self.text_context(n);
        Some(expand(&msg, &ctx))
    }

    /// Start timecode of the clip read upstream of `n` (through its main inputs) and the first
    /// frame of its range: (timecode in frames, frame). None for image sequences and stills.
    fn clip_timecode(&mut self, n: usize) -> Option<(i64, i32)> {
        let input = self.graph.passthrough(n)?;
        let mut cur = input;
        let mut path = None;
        for _ in 0..64 {
            let node = self.graph.get(cur)?;
            if let NodeKind::Read { path: p, .. } = &node.kind {
                path = Some(p.clone());
                break;
            }
            cur = node.inputs.get(node.kind.passthrough_input()).copied().flatten()?;
        }
        // the file the Read opens (relative to the scene's folder, variables, path table): the
        // path as written was not found from elsewhere, and {tc} counted from 00:00:00:00
        let path = self.resolve_path(&path.filter(|p| is_video_path(p))?);
        if !self.text_cache.clip_tc.contains_key(&path) {
            // (a format plugin's clip says its own)
            let tc = match crate::plugin_clip(Path::new(&path)) {
                Some(c) => c.ok().and_then(|c| c.timecode.clone()),
                None => adam_video::probe(Path::new(&path)).ok().and_then(|i| i.timecode),
            };
            self.text_cache.clip_tc.insert(path.clone(), tc);
        }
        let fps = if self.graph.fps > 0.0 { self.graph.fps } else { 25.0 };
        let start = self.text_cache.clip_tc.get(&path)?.as_deref().and_then(|t| parse_timecode(t, fps))?;
        let first = self.frame_range_of(input).map_or(1, |r| r.0);
        Some((start, first))
    }

    /// Before each frame: the tokens the graph cannot see (scene name, date, clip timecode) are
    /// part of the Text nodes' fingerprints, through their hash salt.
    pub(crate) fn text_salts(&mut self) {
        let ids: Vec<usize> = self.graph.ids().filter(|&i| matches!(self.graph.get(i).map(|n| &n.kind), Some(NodeKind::Text(_)))).collect();
        for id in ids {
            let Some(NodeKind::Text(tp)) = self.graph.get(id).map(|n| &n.kind) else { continue };
            let (scene, date, tc) = (tp.message.contains("{scene}"), tp.message.contains("{date}"), tp.message.contains("{tc}"));
            if !(scene || date || tc) {
                continue;
            }
            let ctx = self.text_context(id);
            let key = format!(
                "{}|{}|{:?}",
                if scene { ctx.scene.as_str() } else { "" },
                if date { ctx.date.as_str() } else { "" },
                if tc { ctx.tc_start } else { None }
            );
            let s = self.graph.salt.get(&id).copied().unwrap_or(0) ^ hstr(&key);
            self.graph.salt.insert(id, s);
        }
    }

    /// The node's text at `level`, rasterised once per content and level.
    fn text_raster(&mut self, tp: &TextParams, text: &str, level: u32, w: u32, h: u32) -> (u64, Arc<Option<TextRaster>>) {
        let key = hash_words(&[hstr(text), hstr(&format!("{tp:?}")), w as u64, h as u64, level as u64, 0x7E47]);
        if let Some(r) = self.text_cache.rasters.get(&key) {
            return (key, r.clone());
        }
        if self.text_cache.rasters.len() > 256 {
            self.text_cache.rasters.clear();
        }
        let (lw, lh) = level_size(w, h, level);
        let r = Arc::new(rasterize(tp, text, 1.0 / (1u32 << level) as f32, lw, lh));
        self.text_cache.rasters.insert(key, r.clone());
        (key, r)
    }

    /// Text node: the rasterised text sent as tiles, then laid over the input (Merge "over"
    /// limited by the mask); without an input, the text alone.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn text_eval(
        &mut self,
        tp: &TextParams,
        node: &Node,
        n: usize,
        level: u32,
        missing: &[(usize, TileCoord)],
        key_of: &dyn Fn(TileCoord) -> TileKey,
        out: &mut [TileRef],
    ) {
        let tiles: Vec<TileCoord> = missing.iter().map(|(_, t)| *t).collect();
        let input = node.inputs.first().copied().flatten();
        let mask = node.inputs.get(1).copied().flatten();
        let (w, h) = self.graph.size(n, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let text = self.text_message(n).unwrap_or_default();
        let (rkey, raster) = self.text_raster(tp, &text, level, w, h);
        let ins = match input {
            Some(i) => self.eval(i, RGBA, level, &tiles),
            None => vec![NO_TILE; tiles.len()],
        };
        let masks = match mask {
            Some(m) => self.eval_mask(&node.mask_ch, m, level, &tiles),
            None => vec![NO_TILE; tiles.len()],
        };
        // text tiles (cached under the text's own key: the input changing does not redraw them)
        let mut trefs = vec![NO_TILE; tiles.len()];
        let mut built: Vec<(u32, Vec<u32>)> = Vec::new();
        if let Some(r) = raster.as_ref() {
            for (k, t) in tiles.iter().enumerate() {
                if !r.touches(*t) {
                    continue;
                }
                let key = TileKey { hash: rkey, level, tx: t.tx, ty: t.ty, part: 0 };
                if let Some(tr) = self.lookup(key, false) {
                    trefs[k] = tr;
                    continue;
                }
                if let Some(tr) = self.alloc_ref(key, false) {
                    built.push((tr[0], r.tile_words(*t)));
                    trefs[k] = tr;
                }
            }
        }
        // under the text where nothing is connected: transparent black
        let need_zero = input.is_none() && mask.is_some() && trefs.iter().any(|r| r[0] != NONE);
        let zero = if need_zero {
            let key = TileKey { hash: 0x7E47_0000_0000_0000, level: 0, tx: 0, ty: 0, part: 0 };
            match self.lookup(key, false) {
                Some(z) => z[0],
                None => match self.alloc_ref(key, false) {
                    Some(z) => {
                        built.push((z[0], vec![0u32; SLOT_U32 as usize]));
                        z[0]
                    }
                    None => NONE,
                },
            }
        } else {
            NONE
        };
        let items: Vec<(u32, &[u32])> = built.iter().map(|(s, w)| (*s, &w[..])).collect();
        self.upload_batch(&items);
        let mut p = [0.0f32; 16];
        // over, full mix, mask inverted or not
        p[0] = 0.0;
        p[1] = 1.0;
        p[2] = tp.mask_invert as u32 as f32;
        let mut jobs = Vec::new();
        for (k, (i, t)) in missing.iter().enumerate() {
            let tr = trefs[k];
            if tr[0] == NONE {
                // no text here: the input as it is
                out[*i] = ins[k];
                continue;
            }
            if input.is_none() && mask.is_none() {
                out[*i] = tr;
                continue;
            }
            let b = if input.is_some() { ins[k][0] } else { zero };
            if b == NONE {
                out[*i] = if input.is_some() { tr } else { ins[k] };
                continue;
            }
            let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
            let mut j = Job::new(r[0], level, *t, lw, lh, p);
            j.a[4] = tr[0];
            j.b[4] = b;
            j.a[0] = masks[k][0];
            jobs.push(j);
            out[*i] = r;
        }
        self.dispatch(Kernel::Merge, &jobs);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> TokenContext {
        TokenContext { frame: 12, fps: 24.0, scene: "sh010_comp_v003".into(), node: "Text1".into(), date: "2026-10-22".into(), tc_start: None }
    }

    #[test]
    fn tokens() {
        let c = ctx();
        assert_eq!(expand("{scene} f{frame} ({frame:04}) @{fps}", &c), "sh010_comp_v003 f12 (0012) @24");
        assert_eq!(expand("{node} {date}\n{tc}", &c), "Text1 2026-10-22\n00:00:00:12");
        // unknown tokens and lone braces stay as written
        assert_eq!(expand("{nope} {frame:x} { {frame", &c), "{nope} {frame:x} { {frame");
        assert_eq!(expand("{frame:06}", &TokenContext { frame: -3, ..ctx() }), "-00003");
        assert_eq!(expand("{fps}", &TokenContext { fps: 23.976, ..ctx() }), "23.976");
        assert_eq!(expand("{fps}", &TokenContext { fps: 0.0, ..ctx() }), "25");
        // the clip's own timecode: 01:00:00:00 at frame 1
        let start = parse_timecode("01:00:00:00", 24.0).unwrap();
        assert_eq!(start, 3600 * 24);
        let c = TokenContext { frame: 49, tc_start: Some((start, 1)), ..ctx() };
        assert_eq!(expand("{tc}", &c), "01:00:02:00");
        assert_eq!(parse_timecode("00:00:01;05", 30.0), Some(35));
        assert_eq!(parse_timecode("garbage", 25.0), None);
        assert_eq!(timecode(25 * 3661 + 3, 25.0), "01:01:01:03");
    }

    /// A timecode whose hours (or frames) no 64-bit frame count holds is no timecode, and a clip
    /// whose first frame is far from the current one counts the distance without wrapping around.
    #[test]
    fn timecode_past_the_count() {
        // i64::MAX / 3600 hours and one more: the seconds no longer fit
        assert_eq!(parse_timecode("2562047788015216:00:00:00", 24.0), None);
        assert_eq!(parse_timecode("9223372036854775807:59:59:23", 24.0), None);
        // the seconds fit, not the frames at 24 a second
        assert_eq!(parse_timecode("2562047788015215:00:00:00", 24.0), None);
        assert_eq!(parse_timecode("00:00:01:9223372036854775807", 24.0), None);
        // long but countable: as before
        assert_eq!(parse_timecode("1000000:00:00:05", 24.0), Some(1_000_000 * 3600 * 24 + 5));
        assert_eq!(parse_timecode("99:59:59:23", 24.0), Some((99 * 3600 + 59 * 60 + 59) * 24 + 23));
        // frame − first past 32 bits: 2^32 − 1 frames after the start, not one before it
        let c = TokenContext { frame: i32::MAX, tc_start: Some((0, i32::MIN)), ..ctx() };
        assert_eq!(expand("{tc}", &c), timecode(u32::MAX as i64, 24.0));
        let c = TokenContext { frame: 10, tc_start: Some((i64::MAX, 1)), ..ctx() };
        assert_eq!(expand("{tc}", &c), timecode(i64::MAX, 24.0));
    }

    #[test]
    fn fingerprint_follows_tokens() {
        let sources = vec![std::sync::Arc::new(Source::synthetic(64, 64))];
        let mut g = Graph::default();
        let t = g.add("Text1", NodeKind::Text(Box::new(TextParams { message: "fixed".into(), ..Default::default() })), vec![None, None], [0.0, 0.0]);
        let hash_at = |g: &mut Graph, f: i32| {
            g.frame = f;
            g.rehash(&sources);
            g.get(t).unwrap().hash
        };
        assert_eq!(hash_at(&mut g, 1), hash_at(&mut g, 2));
        if let NodeKind::Text(tp) = &mut g.get_mut(t).unwrap().kind {
            tp.message = "frame {frame:04}".into();
        }
        assert_ne!(hash_at(&mut g, 1), hash_at(&mut g, 2));
        // {node}: renaming the node changes its image
        if let NodeKind::Text(tp) = &mut g.get_mut(t).unwrap().kind {
            tp.message = "{node}".into();
        }
        let a = hash_at(&mut g, 1);
        g.get_mut(t).unwrap().name = "Slate".into();
        assert_ne!(a, hash_at(&mut g, 1));
        assert_eq!(hash_at(&mut g, 1), hash_at(&mut g, 2));
    }

    /// A known string covers the place it is drawn at, and nothing far from it.
    #[test]
    fn glyph_coverage() {
        if font_data("").is_none() {
            eprintln!("no font installed: skipped");
            return;
        }
        let tp = TextParams { message: String::new(), size: 40.0, position: [50.0, 30.0], ..Default::default() };
        let r = rasterize(&tp, "HELLO", 1.0, 400, 200).expect("text drawn");
        let sum = |x0: i64, y0: i64, x1: i64, y1: i64| (y0..y1).flat_map(|y| (x0..x1).map(move |x| (x, y))).map(|(x, y)| r.at(x, y)[3]).sum::<f32>();
        // the capitals stand between the anchor's top and about 0.75 × size below it
        let inside = sum(50, 30, 200, 80);
        assert!(inside > 300.0, "too little ink: {inside}");
        assert_eq!(sum(0, 0, 400, 25), 0.0, "ink above the text");
        assert_eq!(sum(0, 90, 400, 200), 0.0, "ink below the text");
        assert_eq!(sum(0, 0, 48, 200), 0.0, "ink left of the anchor");
        // premultiplied white: colour = alpha, values in 0..1
        assert!(r.rgba.iter().all(|c| (c[0] - c[3]).abs() < 1e-6 && (0.0..=1.0).contains(&c[3])));
        // right-justified: the text ends at the anchor
        let rr = rasterize(&TextParams { justify: 2, position: [300.0, 30.0], ..tp.clone() }, "HELLO", 1.0, 400, 200).unwrap();
        assert!(rr.x0 + rr.w as i64 <= 302 && rr.x0 < 300 - 60, "{} {}", rr.x0, rr.w);
        // half resolution: about a quarter of the ink
        let half = rasterize(&tp, "HELLO", 0.5, 200, 100).unwrap();
        let ink_half: f32 = half.rgba.iter().map(|c| c[3]).sum();
        let ink: f32 = r.rgba.iter().map(|c| c[3]).sum();
        assert!((ink_half / ink - 0.25).abs() < 0.05, "{ink_half} / {ink}");
        // background box: opaque under the text, padding included
        let boxed = rasterize(&TextParams { background: true, bg_opacity: 1.0, bg_padding: 10.0, ..tp.clone() }, "HELLO", 1.0, 400, 200).unwrap();
        assert!((boxed.at(45, 25)[3] - 1.0).abs() < 1e-6 && boxed.at(38, 25)[3] == 0.0);
        // two lines: the second one lower
        let two = rasterize(&tp, "A\nA", 1.0, 400, 200).unwrap();
        assert!(two.h as f32 > 1.8 * r.h as f32, "{} {}", two.h, r.h);
        // nothing to draw
        assert!(rasterize(&tp, "   ", 1.0, 400, 200).is_none());
    }

    /// Outlines cut at the image edges keep the coverage inside.
    #[test]
    fn clipped_coverage() {
        // a square from x = -3 to 2, y 1 to 4, in a 4 × 6 image
        let sq = [[-3.0, 1.0, 2.0, 1.0], [2.0, 1.0, 2.0, 4.0], [2.0, 4.0, -3.0, 4.0], [-3.0, 4.0, -3.0, 1.0f32]];
        let c = coverage(&clip_x(&sq, 4.0), 4, 6, false);
        for y in 0..6 {
            for x in 0..4 {
                let want = if (1..4).contains(&y) && x < 2 { 1.0 } else { 0.0 };
                assert!((c[y * 4 + x] - want).abs() < 1e-5, "({x}, {y}) {}", c[y * 4 + x]);
            }
        }
        // a slanted edge crossing the right side
        let tri = [[0.0, 0.0, 8.0, 4.0], [8.0, 4.0, 0.0, 4.0], [0.0, 4.0, 0.0, 0.0f32]];
        let full = coverage(&tri, 8, 4, false);
        let cut = coverage(&clip_x(&tri, 4.0), 4, 4, false);
        for y in 0..4 {
            for x in 0..4 {
                assert!((full[y * 8 + x] - cut[y * 4 + x]).abs() < 1e-5);
            }
        }
    }

    /// A lone brace before a token is text, the token after it is replaced ('{' then '{frame}'
    /// was read as one unknown token, '{ b {frame', and the frame never shown).
    #[test]
    fn a_lone_brace_before_a_token() {
        let c = ctx();
        assert_eq!(expand("a { b {frame}", &c), "a { b 12");
        assert_eq!(expand("{{frame}}", &c), "{12}");
        assert_eq!(expand("{ {frame:04} {nope} }", &c), "{ 0012 {nope} }");
    }

    #[test]
    fn scene_round_trip() {
        let mut g = Graph::default();
        let tp = TextParams {
            message: "{scene}\nframe {frame:04}".into(),
            font: "arial.ttf".into(),
            background: true,
            justify: 1,
            anchor: 2,
            ..Default::default()
        };
        g.add("Text1", NodeKind::Text(Box::new(tp.clone())), vec![None, None], [0.0, 0.0]);
        let back = Graph::from_ron_str(&g.to_ron_string()).unwrap();
        let n = back.ids().next().unwrap();
        assert_eq!(back.get(n).unwrap().kind, NodeKind::Text(Box::new(tp)));
        assert_eq!(back.get(n).unwrap().kind.input_names(), &["", "mask"]);
    }
}
