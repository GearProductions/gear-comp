//! Kernel node: user-written WGSL run on the graphics card for every pixel, designed so that an
//! agent can write, check and test a kernel and get precise answers back.
//!
//! The user writes `fn kernel(p: vec2<i32>) -> vec4<f32>` and annotations in comments
//! (`// @input A, B`, `// @param amount: f32 = 0.5 [0, 1]`). Gear Comp wraps it in a module made of:
//!
//! 1. its own header (`HEADER`): the tile pool bindings, the job layout and accessors, all named
//!    `adam_*` / `Adam*` so they never collide with the user's names;
//! 2. the shared colour operations (`color_ops.wgsl`, its internal helpers renamed `adam_*`);
//! 3. a prelude generated from the annotations: `struct AdamParams` (`P.<name>`), the input
//!    readers `A(p)`… `D(p)` and `sample_A(q)`…;
//! 4. the user's code, unchanged (its line numbers are those of every diagnostic);
//! 5. the entry point `adam_main`, which fills `G` and `P`, calls `kernel`, and mixes the result
//!    with A by mix × mask, as the other nodes do.
//!
//! `check` validates that module with naga (no GPU, about a millisecond); `Engine::kernel_eval`
//! compiles it with the driver inside an error scope (a driver error is a node error, never a
//! panic), caches the pipeline by the module's hash and dispatches it with the engine's own bind
//! group and layout: a kernel reads and writes pool slots exactly like a built-in one.
//!
//! GPU data layout of a Kernel job (`Job`):
//! - `a[9]`, `b[9]`: 3×3 tile neighbourhoods of inputs A and B (reach at least ±256 px at the level);
//! - `pad0`: slot of the mask tile (NONE: no mask), `pad1`: flags (bit 0: invert the mask);
//! - `pad2`: word offset in `aux` of the node's shared block: `[0]` full-resolution width,
//!   `[1]` height, `[2]` frame, `[3]` mix (f32 bits), then the parameter floats from the 17th on;
//! - `pad3`: word offset in `aux` of the tile's C and D neighbourhoods (9 + 9 slots), or NONE;
//! - `p[16]`: the first 16 parameter floats, in declaration order (vec2 = 2 floats…).

use crate::*;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use std::collections::BTreeMap;

/// Reference shown in the panel and returned by node_details (help): the kernel's whole API.
pub const HELP: &str = "Kernel node: WGSL code run on the graphics card for every pixel.

Required: fn kernel(p: vec2<i32>) -> vec4<f32>. It is called once per output pixel: p is the pixel at the current resolution level, origin bottom left (x to the right, y up); it returns that pixel's rgba (scene-linear ACEScg, premultiplied). Everything else is plain WGSL: functions, loops, vectors, math built-ins.

Annotations, in comments:
// @input A, B — the image inputs, in order (A, B, C, D); a mask input is always added after them. Without @input the node has one input, A; // @input none: no image input (a generator).
// @param name: type = default [min, max] — a setting with its knob, read as P.name. Types: f32, int (i32), bool, vec2, vec3, vec4, color (a vec4 rgba with a colour picker). Default and range are optional: // @param tint: color = (1, 0.5, 0.2, 1), // @param size: int = 4 [1, 16].
// @probe name = C at (x, y) — one pixel of an input (A to D, declared by @input), read as P.name (a vec4<f32> rgba): the same value for every pixel, every tile and every proxy level. (x, y) is in full-resolution pixels, origin bottom left, y up, as G.x G.y; the pixel read is the one containing that point (column floor(x), row floor(y): A(p) at full resolution), the nearest edge pixel outside the image. The position may be the name of a vec2 setting instead, to key it or drive it by an expression: // @param spot: vec2 = (1480, 314), then // @probe glare = C at spot. Gear Comp computes that pixel at full resolution before the node's tiles. At most 8 probes.
// @reach EXPR — how far around its pixel the kernel reads its inputs, in pixels of the current level (both directions; or // @reach x: … and // @reach y: …): an expression of the one-number parameters (P.radius), G.scale, G.level, G.width, G.height, G.size.x, G.size.y, e.g. // @reach ceil(P.radius / G.scale) + 1. The engine then computes upstream only the pixels read, not the whole tiles around: a chain of kernels holds far fewer tiles. Never less than what the code reads (more is safe). Without it: up to the whole tiles around.

Reading the inputs:
A(p) B(p) C(p) D(p): rgba of the input at integer pixel p, in the output's pixel grid. Outside the image: the nearest edge pixel. Reach: at least ±256 pixels (at the current level) around the pixel being computed (the 3×3 tiles of 256 pixels around its own); reads further away are clamped to those tiles. An input not connected reads 0. So a read at a fixed position, such as C(vec2<i32>(1480, 490)), gives a different pixel from tile to tile and at each level (the check warns about it): to read one point for the whole image (a threshold, a reference colour), declare it with @probe.
sample_A(q) … sample_D(q): bilinear read at a position in pixels (vec2<f32>), the centre of pixel p being vec2<f32>(p) + 0.5.

Globals, in G: G.x G.y the pixel centre in full-resolution pixels (origin bottom left, as in the Expression node), G.u G.v the same from 0 to 1, G.width G.height the full-resolution size, G.size the image size at the current level (vec2<i32>), G.level (0 = full resolution, 1 = half…), G.scale full-resolution pixels per level pixel (2^level), G.frame the current frame (f32; a kernel that reads G.frame is recomputed on every frame).

Proxy levels: the viewer often computes at a reduced level. Divide distances in pixels by G.scale (a 10-pixel radius: 10.0 / G.scale) so that the result looks the same at every level.

Helpers: luma(rgb) (ACEScg luminance), random(p, seed) (0 to 1, a hash of an integer position and a u32 seed), PI, TAU, LUMA_ACESCG, and Gear Comp's colour operations: op_exposure(rgb, stops), op_saturation(rgb, amount, LUMA_ACESCG), op_contrast(v, amount, pivot), op_gamma(rgb, gamma), op_white_balance(rgb, kelvin, tint), op_kelvin_rgb(kelvin), op_rgb_to_hls(rgb), op_hls_to_rgb(h, l, s), op_vibrance(rgb, LUMA_ACESCG, amount).

Mix and mask: Gear Comp mixes the result with A by the node's mix × mask; the kernel never sees the mask.
Errors leave the image unchanged (A passes through) and are shown with their line and column. Names starting with adam_ (and AdamJob, AdamParams, AdamGlobals) are reserved, and WGSL's built-in functions and types (min, pack2x16float, vec4f…) cannot be redeclared at module scope; entry points and resource bindings are Gear Comp's. Memory: at most 16 KB of workgroup variables, and 16 KB per pixel of private and function variables together. Keep loops bounded: a kernel running for seconds stalls the graphics card.

Example, a 3×3 box blur mixed by a setting:
// @input A
// @param amount: f32 = 1 [0, 1]
fn kernel(p: vec2<i32>) -> vec4<f32> {
    var acc = vec4<f32>(0.0);
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            acc += A(p + vec2<i32>(dx, dy));
        }
    }
    return mix(A(p), acc / 9.0, P.amount);
}";

/// Most parameters a kernel may declare, and floats they may take in all.
pub const MAX_PARAMS: usize = 64;
pub const MAX_PARAM_FLOATS: usize = 256;
/// Most `@probe` points a kernel may declare (each one is a full-resolution tile computed, at
/// worst, before the node's tiles).
pub const MAX_PROBES: usize = 8;
/// Words of the shared aux block before the parameters beyond the 16th (width, height, frame, mix).
const SHARED_HDR: usize = 4;
/// Tiles per dispatch, with a submission between dispatches: one slow kernel batch then stays
/// well under the ~2 s after which Windows resets the graphics card (TDR). 64 tiles are 4 M
/// pixels. Measured on an RTX 5090 (adam-render tests/kernel.rs `kernel_chunk_timing`): a 4K
/// frame of a 7×7 kernel takes the same time in chunks of 16, 64 or one dispatch (about what an
/// Invert node takes, the engine's own costs dominating); chunks of 256 were slower.
pub const KERNEL_CHUNK: usize = 64;
/// Compiled pipelines kept (by module hash); the oldest are dropped beyond.
const PIPELINE_CACHE: usize = 64;

/// Input names by number of declared inputs (the mask always last).
pub(crate) static KERNEL_INPUTS: [&[&str]; 5] =
    [&["mask"], &["A", "mask"], &["A", "B", "mask"], &["A", "B", "C", "mask"], &["A", "B", "C", "D", "mask"]];
const INPUT_LETTERS: [&str; 4] = ["A", "B", "C", "D"];

/// One diagnostic, in the user's source: line and column 1-based (0: not tied to a line),
/// the message, and the line with a caret under the place (empty without a line).
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Diag {
    pub line: usize,
    pub col: usize,
    pub message: String,
    pub snippet: String,
}

impl Diag {
    fn global(message: impl Into<String>) -> Diag {
        Diag { line: 0, col: 0, message: message.into(), snippet: String::new() }
    }

    /// At (line, col) of `src` (1-based, col in characters), `len` characters underlined.
    fn at(src: &str, line: usize, col: usize, len: usize, message: impl Into<String>, label: &str) -> Diag {
        let text = src.lines().nth(line.saturating_sub(1)).unwrap_or("");
        let n = text.chars().count();
        let len = len.max(1).min(n.saturating_sub(col.saturating_sub(1)).max(1));
        let lead: String = text.chars().take(col.saturating_sub(1)).map(|c| if c == '\t' { '\t' } else { ' ' }).collect();
        let mut caret = format!("{lead}{}", "^".repeat(len));
        if !label.is_empty() {
            caret.push(' ');
            caret.push_str(label);
        }
        Diag { line, col, message: message.into(), snippet: format!("{text}\n{caret}") }
    }

    /// One line, rustc style: `3:17: message`.
    pub fn short(&self) -> String {
        if self.line == 0 {
            self.message.clone()
        } else {
            format!("line {}:{}: {}", self.line, self.col, self.message)
        }
    }

    /// Several lines, rustc style (`--check-kernel`): message, place, snippet.
    pub fn render(&self, file: &str) -> String {
        self.render_as("error", file)
    }

    /// `render` for a warning (`Meta::warnings`).
    pub fn render_warning(&self, file: &str) -> String {
        self.render_as("warning", file)
    }

    fn render_as(&self, kind: &str, file: &str) -> String {
        let mut s = format!("{kind}: {}\n", self.message);
        if self.line > 0 {
            let w = self.line.to_string().len();
            let pad = " ".repeat(w);
            s += &format!("{pad}--> {file}:{}:{}\n{pad} |\n", self.line, self.col);
            let mut lines = self.snippet.lines();
            if let Some(code) = lines.next() {
                s += &format!("{} | {code}\n", self.line);
            }
            for l in lines {
                s += &format!("{pad} | {l}\n");
            }
        }
        s
    }
}

/// Type of a `@param`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamType {
    F32,
    Int,
    Bool,
    Vec2,
    Vec3,
    Vec4,
    Color,
}

impl ParamType {
    pub fn name(self) -> &'static str {
        match self {
            ParamType::F32 => "f32",
            ParamType::Int => "int",
            ParamType::Bool => "bool",
            ParamType::Vec2 => "vec2",
            ParamType::Vec3 => "vec3",
            ParamType::Vec4 => "vec4",
            ParamType::Color => "color",
        }
    }
    /// Floats the parameter takes (in `values` and on the GPU).
    pub fn components(self) -> usize {
        match self {
            ParamType::F32 | ParamType::Int | ParamType::Bool => 1,
            ParamType::Vec2 => 2,
            ParamType::Vec3 => 3,
            ParamType::Vec4 | ParamType::Color => 4,
        }
    }
    fn wgsl(self) -> &'static str {
        match self {
            ParamType::F32 => "f32",
            ParamType::Int => "i32",
            ParamType::Bool => "bool",
            ParamType::Vec2 => "vec2<f32>",
            ParamType::Vec3 => "vec3<f32>",
            ParamType::Vec4 | ParamType::Color => "vec4<f32>",
        }
    }
    fn parse(s: &str) -> Option<ParamType> {
        Some(match s {
            "f32" => ParamType::F32,
            "int" | "i32" => ParamType::Int,
            "bool" => ParamType::Bool,
            "vec2" | "vec2f" | "vec2<f32>" => ParamType::Vec2,
            "vec3" | "vec3f" | "vec3<f32>" => ParamType::Vec3,
            "vec4" | "vec4f" | "vec4<f32>" => ParamType::Vec4,
            "color" | "colour" => ParamType::Color,
            _ => return None,
        })
    }
}

/// A declared parameter.
#[derive(Clone, Debug, PartialEq)]
pub struct ParamDecl {
    pub name: String,
    pub ty: ParamType,
    pub default: Vec<f32>,
    pub min: f32,
    pub max: f32,
}

/// Where a probe reads: a fixed point, or the value of a `vec2` parameter (keyable).
#[derive(Clone, Debug, PartialEq)]
pub enum ProbeAt {
    Point([f32; 2]),
    Param(String),
}

/// A declared probe (`// @probe name = C at (x, y)`): one pixel of an input, computed at full
/// resolution before the tiles and the same for all of them, read as `P.name`.
#[derive(Clone, Debug, PartialEq)]
pub struct ProbeDecl {
    pub name: String,
    /// The input read (0 to 3: A to D).
    pub input: usize,
    pub at: ProbeAt,
}

impl ProbeDecl {
    /// The point in full-resolution pixels (origin bottom left, y up), from the parameters'
    /// floats (`KernelParams::floats`) for a position given by a parameter.
    pub fn point(&self, meta: &Meta, floats: &[f32]) -> [f32; 2] {
        match &self.at {
            ProbeAt::Point(p) => *p,
            ProbeAt::Param(name) => {
                let mut i = 0;
                for p in &meta.params {
                    if &p.name == name {
                        return [floats.get(i).copied().unwrap_or(0.0), floats.get(i + 1).copied().unwrap_or(0.0)];
                    }
                    i += p.ty.components();
                }
                [0.0, 0.0]
            }
        }
    }

    /// The pixel read in an image of `w` × `h` full-resolution pixels: the one containing the
    /// point (column floor(x), row floor(y) from the bottom, as `A(p)` at level 0), the nearest
    /// edge pixel outside the image. Returned as (column, row from the top), the pool's order.
    pub fn pixel(point: [f32; 2], w: u32, h: u32) -> (u32, u32) {
        let clampi = |v: f32, n: u32| -> u32 {
            let f = if v.is_finite() { v.floor() } else { 0.0 };
            f.clamp(0.0, n.saturating_sub(1) as f32) as u32
        };
        let x = clampi(point[0], w);
        let y = clampi(point[1], h);
        (x, h.saturating_sub(1) - y)
    }
}

/// What the annotations and the code declare.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Meta {
    /// Image inputs (0 to 4: A, B, C, D), the mask input not counted.
    pub inputs: usize,
    pub params: Vec<ParamDecl>,
    /// `@probe` points, read as `P.<name>` after the parameters.
    pub probes: Vec<ProbeDecl>,
    /// From `check`: what runs but probably not as meant (a read at a fixed position…).
    pub warnings: Vec<Diag>,
    /// The code may read G.frame: the node changes with the frame. From the annotations alone
    /// (`parse_annotations`): any use of `G` other than another named field; from `check`: the
    /// module compiled without G's frame field (exact).
    pub uses_frame: bool,
    /// From `check`: the inputs are only read at the pixel being computed (`reads_own_pixel`),
    /// their tiles' neighbours are not needed. False from the annotations alone.
    pub own_pixel: bool,
    /// `// @reach`: how far around its pixel the kernel reads its inputs, in pixels of the level
    /// (`reach_px`). None: up to the whole tile around (±256 pixels, the reach without it).
    pub reach: Option<Reach>,
}

/// What a variable of a `@reach` expression reads (`Reach::vars`, by slot).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ReachVar {
    /// The parameter's first number, its place among the floats (`KernelParams::floats`).
    Param(usize),
    Scale,
    Level,
    Width,
    Height,
    SizeX,
    SizeY,
}

/// A kernel's declared reach (`// @reach`): one expression for x, one for y, of the parameters
/// and the level, in the language of knob expressions (`expr::compile_knob`).
#[derive(Clone, Debug, PartialEq)]
pub struct Reach {
    pub x: crate::expr::Program,
    pub y: crate::expr::Program,
    pub vars: Vec<ReachVar>,
}

/// How far around a pixel a kernel reads its inputs at `level` (x, y), in pixels of that level:
/// 0 for one that reads only its own pixel, its `@reach` evaluated, else TILE (the 3 × 3 tiles
/// around its own, as without the annotation). Rounded up, within 0..=TILE (reads beyond the
/// tiles around are clamped to them anyway).
pub fn reach_px(meta: &Meta, floats: &[f32], level: u32, width: u32, height: u32) -> (u32, u32) {
    if meta.own_pixel {
        return (0, 0);
    }
    let Some(r) = &meta.reach else { return (TILE, TILE) };
    let (lw, lh) = level_size(width, height, level);
    let refs: Vec<f32> = r
        .vars
        .iter()
        .map(|v| match *v {
            ReachVar::Param(k) => floats.get(k).copied().unwrap_or(0.0),
            ReachVar::Scale => (1u64 << level.min(40)) as f32,
            ReachVar::Level => level as f32,
            ReachVar::Width => width as f32,
            ReachVar::Height => height as f32,
            ReachVar::SizeX => lw as f32,
            ReachVar::SizeY => lh as f32,
        })
        .collect();
    let env = crate::expr::KnobEnv { frame: 0.0, fps: 24.0, curve: 0.0 };
    let one = |p: &crate::expr::Program| {
        let v = crate::expr::run_knob(p, &refs, &env);
        if v.is_finite() {
            v.max(0.0).ceil().min(TILE as f32) as u32
        } else {
            TILE
        }
    };
    (one(&r.x), one(&r.y))
}

/// The `@reach` expressions compiled against the declared parameters (`parse_annotations`).
fn compile_reach(x: &str, y: &str, params: &[ParamDecl]) -> Result<Reach, String> {
    let mut vars: Vec<ReachVar> = Vec::new();
    let mut resolve = |name: &str| -> Result<u32, String> {
        let v = match name {
            "scale" | "G.scale" => ReachVar::Scale,
            "level" | "G.level" => ReachVar::Level,
            "width" | "G.width" => ReachVar::Width,
            "height" | "G.height" => ReachVar::Height,
            "G.size.x" => ReachVar::SizeX,
            "G.size.y" => ReachVar::SizeY,
            _ => {
                let pname = name.strip_prefix("P.").unwrap_or(name);
                let mut at = 0;
                let mut found = None;
                for p in params {
                    if p.name == pname {
                        found = Some((at, p.ty));
                        break;
                    }
                    at += p.ty.components();
                }
                match found {
                    Some((k, ParamType::F32 | ParamType::Int | ParamType::Bool)) => ReachVar::Param(k),
                    Some(_) => return Err(format!("`{name}`: a reach reads only parameters of one number (f32, int, bool)")),
                    None => {
                        return Err(format!(
                            "`{name}`: a reach reads the parameters (P.name), G.scale, G.level, G.width, G.height, G.size.x, G.size.y"
                        ))
                    }
                }
            }
        };
        Ok(match vars.iter().position(|w| *w == v) {
            Some(i) => i as u32,
            None => {
                vars.push(v);
                vars.len() as u32 - 1
            }
        })
    };
    let px = crate::expr::compile_knob(x, &mut resolve).map_err(|e| e.msg)?;
    let py = crate::expr::compile_knob(y, &mut resolve).map_err(|e| e.msg)?;
    Ok(Reach { x: px, y: py, vars })
}

impl Meta {
    pub fn input_names(&self) -> Vec<&'static str> {
        INPUT_LETTERS[..self.inputs].to_vec()
    }
    /// JSON description of the parameters (tools).
    pub fn params_json(&self) -> serde_json::Value {
        serde_json::Value::Array(
            self.params
                .iter()
                .map(|p| {
                    let d = if p.default.len() == 1 { serde_json::json!(p.default[0]) } else { serde_json::json!(p.default) };
                    serde_json::json!({"name": p.name, "type": p.ty.name(), "default": d, "min": p.min, "max": p.max, "path": format!("/kind/Kernel/values/{}", p.name)})
                })
                .collect(),
        )
    }
    /// JSON description of the probes (tools).
    pub fn probes_json(&self) -> serde_json::Value {
        serde_json::Value::Array(
            self.probes
                .iter()
                .map(|p| {
                    let at = match &p.at {
                        ProbeAt::Point(v) => serde_json::json!(v),
                        ProbeAt::Param(n) => serde_json::json!(n),
                    };
                    serde_json::json!({"name": p.name, "input": INPUT_LETTERS[p.input.min(3)], "at": at, "read_as": format!("P.{}", p.name)})
                })
                .collect(),
        )
    }
}

// ------------------------------------------------------------------ annotations --

const WGSL_WORDS: [&str; 63] = [
    "alias",
    "break",
    "case",
    "const",
    "const_assert",
    "continue",
    "continuing",
    "default",
    "diagnostic",
    "discard",
    "else",
    "enable",
    "false",
    "fn",
    "for",
    "if",
    "let",
    "loop",
    "override",
    "requires",
    "return",
    "struct",
    "switch",
    "true",
    "var",
    "while",
    "bool",
    "f16",
    "f32",
    "i32",
    "u32",
    "vec2",
    "vec3",
    "vec4",
    "mat2x2",
    "mat3x3",
    "mat4x4",
    "array",
    "atomic",
    "ptr",
    "sampler",
    "texture_2d",
    "private",
    "storage",
    "uniform",
    "workgroup",
    "function",
    "read",
    "write",
    "read_write",
    "self",
    "super",
    "do",
    "mod",
    "null",
    "this",
    "typedef",
    "type",
    "unsafe",
    "static",
    "async",
    "await",
    "where",
];

fn is_ident_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_'
}

fn is_ident(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// A reserved name for the user (engine internals).
fn reserved(name: &str) -> bool {
    name.starts_with("adam_") || matches!(name, "AdamJob" | "AdamParams" | "AdamGlobals")
}

/// Cursor over one annotation's text: character positions for the diagnostics.
struct Ann<'a> {
    src: &'a str,
    line: usize,
    chars: Vec<char>,
    /// Column (1-based) of chars[0] in the line.
    base: usize,
    i: usize,
}

impl Ann<'_> {
    fn skip_ws(&mut self) {
        while self.i < self.chars.len() && self.chars[self.i].is_whitespace() {
            self.i += 1;
        }
    }
    fn col(&self) -> usize {
        self.base + self.i
    }
    fn ident(&mut self) -> Option<(String, usize)> {
        self.skip_ws();
        let st = self.i;
        if self.i < self.chars.len() && is_ident_start(self.chars[self.i]) {
            while self.i < self.chars.len() && is_ident(self.chars[self.i]) {
                self.i += 1;
            }
            Some((self.chars[st..self.i].iter().collect(), self.base + st))
        } else {
            None
        }
    }
    fn eat(&mut self, c: char) -> bool {
        self.skip_ws();
        if self.chars.get(self.i) == Some(&c) {
            self.i += 1;
            true
        } else {
            false
        }
    }
    fn rest(&self) -> String {
        self.chars[self.i.min(self.chars.len())..].iter().collect::<String>()
    }
    fn err(&self, col: usize, len: usize, msg: impl Into<String>) -> Diag {
        Diag::at(self.src, self.line, col, len, msg, "")
    }
}

/// Numbers of a default: `0.5`, `(1, 0.5, 0.2)`, `vec3(1, 0.5, 0.2)`, `true`.
fn parse_numbers(text: &str) -> Option<Vec<f32>> {
    let t = text.trim();
    let inner = match t.find('(') {
        Some(o) if t.ends_with(')') => {
            let head = t[..o].trim();
            if !head.is_empty() && !head.starts_with("vec") {
                return None;
            }
            &t[o + 1..t.len() - 1]
        }
        _ => t,
    };
    inner
        .split(',')
        .map(|s| match s.trim() {
            "true" => Some(1.0),
            "false" => Some(0.0),
            v => v.trim_end_matches('f').parse::<f32>().ok().filter(|x| x.is_finite()),
        })
        .collect()
}

/// Reads the annotations of `src`: what they declare (as far as it can be read) and their mistakes.
pub fn parse_annotations(src: &str) -> (Meta, Vec<Diag>) {
    let mut meta = Meta { inputs: 1, uses_frame: may_read_frame(src), ..Default::default() };
    let mut diags = Vec::new();
    // `@reach` texts (x, y), each with its line and column, compiled once all parameters are read
    let mut reach: [Option<(String, usize, usize)>; 2] = [None, None];
    let mut input_line: Option<usize> = None;
    // names of P (parameters and probes): the line of their declaration
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    // the names taken by probes (a parameter of the same name is told so, even when the probe is refused later)
    let mut probe_names: std::collections::BTreeSet<String> = Default::default();
    let mut floats = 0usize;
    // probes, checked once every @input and @param is read: (probe, line, input column, position
    // column and length when it names a parameter)
    let mut probes: Vec<(ProbeDecl, usize, usize, usize, usize)> = Vec::new();
    for (ln0, text) in src.lines().enumerate() {
        let line = ln0 + 1;
        let Some(cpos) = text.find("//") else { continue };
        let after = &text[cpos + 2..];
        let lead = after.len() - after.trim_start().len();
        let body = after.trim_start();
        if !body.starts_with('@') {
            continue;
        }
        let base = text[..cpos + 2 + lead].chars().count() + 1;
        let mut a = Ann { src, line, chars: body.chars().collect(), base, i: 1 };
        let Some((word, wcol)) = a.ident() else {
            diags.push(a.err(base, 1, "an annotation is `// @input …`, `// @param …`, `// @probe …` or `// @reach …`"));
            continue;
        };
        match word.as_str() {
            "input" | "inputs" => {
                if let Some(first) = input_line {
                    diags.push(a.err(base, word.len() + 1, format!("@input given twice (first on line {first})")));
                    continue;
                }
                input_line = Some(line);
                let list = a.rest();
                let names: Vec<(String, usize)> = {
                    let mut v = Vec::new();
                    let mut b = Ann { src, line, chars: list.chars().collect(), base: a.col(), i: 0 };
                    loop {
                        b.skip_ws();
                        if b.i >= b.chars.len() {
                            break;
                        }
                        match b.ident() {
                            Some(x) => v.push(x),
                            None => {
                                let c = b.col();
                                diags.push(b.err(c, 1, "inputs are written `// @input A, B` (letters A to D, separated by commas)"));
                                v.clear();
                                break;
                            }
                        }
                        b.eat(',');
                    }
                    v
                };
                if names.is_empty() {
                    if !diags.iter().any(|d| d.line == line) {
                        diags.push(a.err(base, word.len() + 1, "@input needs its inputs: `// @input A`, `// @input A, B`… or `// @input none`"));
                    }
                    continue;
                }
                if names.len() == 1 && names[0].0.eq_ignore_ascii_case("none") {
                    meta.inputs = 0;
                    continue;
                }
                let mut ok = true;
                for (k, (n, c)) in names.iter().enumerate() {
                    if !INPUT_LETTERS.contains(&n.as_str()) {
                        diags.push(a.err(*c, n.chars().count(), format!("unknown input `{n}`: the inputs are A, B, C and D (or `none`)")));
                        ok = false;
                        break;
                    }
                    if k >= INPUT_LETTERS.len() || INPUT_LETTERS[k] != n {
                        let want = INPUT_LETTERS[..names.len().min(4)].join(", ");
                        diags.push(a.err(*c, n.chars().count(), format!("inputs are declared in order from A: write `// @input {want}`")));
                        ok = false;
                        break;
                    }
                }
                if ok {
                    meta.inputs = names.len();
                }
            }
            "param" => {
                let Some((name, ncol)) = a.ident() else {
                    let c = a.col();
                    diags.push(a.err(
                        c,
                        1,
                        "a parameter is written `// @param name: type = default [min, max]`, e.g. `// @param amount: f32 = 0.5 [0, 1]`",
                    ));
                    continue;
                };
                let nlen = name.chars().count();
                if reserved(&name) {
                    diags.push(a.err(ncol, nlen, format!("`{name}`: names starting with adam_ are reserved")));
                    continue;
                }
                if WGSL_WORDS.contains(&name.as_str()) {
                    diags.push(a.err(ncol, nlen, format!("`{name}` is a WGSL keyword or type: choose another parameter name")));
                    continue;
                }
                if let Some(first) = seen.get(&name) {
                    let msg = if probe_names.contains(&name) {
                        format!("`{name}` declared twice (first on line {first}, a probe): parameters and probes share the names of P")
                    } else {
                        format!("parameter `{name}` declared twice (first on line {first})")
                    };
                    diags.push(a.err(ncol, nlen, msg));
                    continue;
                }
                if !a.eat(':') {
                    let c = a.col();
                    diags.push(a.err(c, 1, format!("`:` and a type expected after `{name}`: `// @param {name}: f32 = 0`")));
                    continue;
                }
                a.skip_ws();
                let tcol = a.col();
                // the type, `vec3<f32>` included
                let st = a.i;
                while a.i < a.chars.len() && (is_ident(a.chars[a.i]) || a.chars[a.i] == '<' || a.chars[a.i] == '>') {
                    a.i += 1;
                }
                let tname: String = a.chars[st..a.i].iter().collect();
                let Some(ty) = ParamType::parse(&tname) else {
                    let shown = if tname.is_empty() { "(none)".to_string() } else { format!("`{tname}`") };
                    diags.push(a.err(
                        tcol,
                        tname.chars().count(),
                        format!("unknown parameter type {shown}: use f32, int, bool, vec2, vec3, vec4 or color"),
                    ));
                    continue;
                };
                let n = ty.components();
                let mut default: Vec<f32> = match ty {
                    ParamType::Color => vec![1.0; 4],
                    _ => vec![0.0; n],
                };
                let mut range: Option<(f32, f32)> = None;
                let rest = a.rest();
                let rest_t = rest.trim();
                let rcol = a.col() + (rest.len() - rest.trim_start().len());
                // `= default`, then `[min, max]`, then nothing (or a // comment)
                let (dtext, after_default) = match rest_t.strip_prefix('=') {
                    Some(r) => match r.find('[') {
                        Some(b) => (Some(r[..b].trim().to_string()), r[b..].to_string()),
                        None => match r.find("//") {
                            Some(c) => (Some(r[..c].trim().to_string()), r[c..].to_string()),
                            None => (Some(r.trim().to_string()), String::new()),
                        },
                    },
                    None => (None, rest_t.to_string()),
                };
                let mut bad = false;
                if let Some(d) = dtext {
                    match parse_numbers(&d) {
                        Some(v) if v.len() == n || v.len() == 1 || (ty == ParamType::Color && v.len() == 3) => {
                            default = if v.len() == 1 && n > 1 { vec![v[0]; n] } else { v };
                            if default.len() == 3 && n == 4 {
                                default.push(1.0);
                            }
                            if ty == ParamType::Int {
                                default.iter_mut().for_each(|x| *x = x.round());
                            }
                        }
                        Some(v) => {
                            diags.push(a.err(
                                rcol,
                                rest_t.chars().count().min(40),
                                format!("a {} default needs {n} values (it has {}): `({})`", ty.name(), v.len(), vec!["0"; n].join(", ")),
                            ));
                            bad = true;
                        }
                        None => {
                            diags.push(a.err(
                                rcol,
                                rest_t.chars().count().min(40),
                                format!("unreadable default `{d}`: a number, true / false, or `(1, 0.5, 0.2)` for a vector"),
                            ));
                            bad = true;
                        }
                    }
                }
                if bad {
                    continue;
                }
                let tail = after_default.trim();
                if let Some(r) = tail.strip_prefix('[') {
                    let close = r.find(']');
                    let parsed = close.and_then(|c| parse_numbers(&r[..c])).filter(|v| v.len() == 2 && v[0] < v[1]);
                    match parsed {
                        Some(v) => {
                            range = Some((v[0], v[1]));
                            let after = r[close.unwrap_or(0) + 1..].trim();
                            if !after.is_empty() && !after.starts_with("//") {
                                diags.push(a.err(rcol, rest_t.chars().count(), format!("unexpected text after the range: `{after}`")));
                                continue;
                            }
                        }
                        None => {
                            diags.push(a.err(rcol, rest_t.chars().count(), "a range is written `[min, max]` with min below max, e.g. `[0, 1]`"));
                            continue;
                        }
                    }
                } else if !tail.is_empty() && !tail.starts_with("//") {
                    diags.push(a.err(
                        rcol,
                        rest_t.chars().count(),
                        format!("expected `= default` and/or `[min, max]` after the type, found `{tail}`"),
                    ));
                    continue;
                }
                let (lo, hi) = range.unwrap_or_else(|| {
                    let dmin = default.iter().copied().fold(f32::INFINITY, f32::min);
                    let dmax = default.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    match ty {
                        ParamType::Bool | ParamType::Color => (0.0, 1.0),
                        ParamType::Int => (if dmin < 0.0 { dmin * 2.0 } else { 0.0 }, if dmax > 10.0 { dmax * 2.0 } else { 10.0 }),
                        _ => (if dmin < 0.0 { dmin * 2.0 } else { 0.0 }, if dmax > 1.0 { dmax * 2.0 } else { 1.0 }),
                    }
                });
                if meta.params.len() >= MAX_PARAMS || floats + n > MAX_PARAM_FLOATS {
                    diags.push(a.err(ncol, nlen, format!("too many parameters (at most {MAX_PARAMS}, {MAX_PARAM_FLOATS} numbers in all)")));
                    continue;
                }
                floats += n;
                seen.insert(name.clone(), line);
                meta.params.push(ParamDecl { name, ty, default, min: lo, max: hi });
            }
            "probe" => {
                const FORM: &str = "a probe is written `// @probe name = C at (x, y)` (x, y in full-resolution pixels from the bottom left) or `// @probe name = C at spot` (a vec2 parameter named spot)";
                let Some((name, ncol)) = a.ident() else {
                    let c = a.col();
                    diags.push(a.err(c, 1, FORM));
                    continue;
                };
                let nlen = name.chars().count();
                if reserved(&name) {
                    diags.push(a.err(ncol, nlen, format!("`{name}`: names starting with adam_ are reserved")));
                    continue;
                }
                if WGSL_WORDS.contains(&name.as_str()) {
                    diags.push(a.err(ncol, nlen, format!("`{name}` is a WGSL keyword or type: choose another probe name")));
                    continue;
                }
                if let Some(first) = seen.get(&name) {
                    diags.push(a.err(ncol, nlen, format!("`{name}` declared twice (first on line {first}): parameters and probes share the names of P")));
                    continue;
                }
                if !a.eat('=') {
                    let c = a.col();
                    diags.push(a.err(c, 1, format!("`=` expected after `{name}`: {FORM}")));
                    continue;
                }
                let Some((letter, icol)) = a.ident() else {
                    let c = a.col();
                    diags.push(a.err(c, 1, format!("the input read (A, B, C or D) expected: {FORM}")));
                    continue;
                };
                let Some(input) = INPUT_LETTERS.iter().position(|l| *l == letter) else {
                    diags.push(a.err(icol, letter.chars().count(), format!("unknown input `{letter}`: a probe reads input A, B, C or D")));
                    continue;
                };
                match a.ident() {
                    Some((w, _)) if w == "at" => {}
                    _ => {
                        let c = a.col();
                        diags.push(a.err(c, 1, format!("`at` and a position expected after the input: {FORM}")));
                        continue;
                    }
                }
                a.skip_ws();
                let pcol = a.col();
                let rest = a.rest();
                let pos = match rest.find("//") {
                    Some(c) => rest[..c].trim_end(),
                    None => rest.trim_end(),
                };
                let plen = pos.chars().count();
                let at = if pos.starts_with('(') || pos.strip_prefix("vec2").is_some_and(|r| r.trim_start().starts_with(['(', '<'])) {
                    match parse_numbers(pos) {
                        Some(v) if v.len() == 2 => ProbeAt::Point([v[0], v[1]]),
                        _ => {
                            diags.push(a.err(pcol, plen, format!("unreadable position `{pos}`: two numbers `(x, y)` in full-resolution pixels, or a vec2 parameter's name")));
                            continue;
                        }
                    }
                } else if !pos.is_empty() && pos.chars().next().is_some_and(is_ident_start) && pos.chars().all(is_ident) {
                    ProbeAt::Param(pos.to_string())
                } else {
                    diags.push(a.err(pcol, plen.max(1), format!("a position expected after `at`: {FORM}")));
                    continue;
                };
                if probes.len() >= MAX_PROBES {
                    diags.push(a.err(ncol, nlen, format!("too many probes (at most {MAX_PROBES})")));
                    continue;
                }
                seen.insert(name.clone(), line);
                probe_names.insert(name.clone());
                probes.push((ProbeDecl { name, input, at }, line, icol, pcol, plen));
            }
            "reach" => {
                // `// @reach EXPR` (both directions), `// @reach x: EXPR`, `// @reach y: EXPR`
                let save = a.i;
                let axes: &[usize] = match a.ident() {
                    Some((d, _)) if (d == "x" || d == "y") && a.eat(':') => {
                        if d == "x" {
                            &[0]
                        } else {
                            &[1]
                        }
                    }
                    _ => {
                        a.i = save;
                        &[0, 1]
                    }
                };
                a.skip_ws();
                let col = a.col();
                let rest = a.rest();
                let text = rest.split("//").next().unwrap_or("").trim().to_string();
                if text.is_empty() {
                    diags.push(a.err(
                        base,
                        word.len() + 1,
                        "@reach needs an expression in pixels of the level, e.g. `// @reach P.radius / G.scale + 1`",
                    ));
                    continue;
                }
                for &k in axes {
                    if let Some((_, first, _)) = &reach[k] {
                        diags.push(a.err(base, word.len() + 1, format!("@reach given twice for {} (first on line {first})", ["x", "y"][k])));
                        break;
                    } else {
                        reach[k] = Some((text.clone(), line, col));
                    }
                }
            }
            other => {
                diags.push(a.err(
                    wcol - 1,
                    other.chars().count() + 1,
                    format!("unknown annotation @{other}: the annotations are @input, @param, @probe and @reach"),
                ));
            }
        }
    }
    match &reach {
        [None, None] => {}
        [Some((x, ln, c)), Some((y, _, _))] => match compile_reach(x, y, &meta.params) {
            Ok(r) => meta.reach = Some(r),
            Err(m) => diags.push(Diag::at(src, *ln, *c, x.chars().count(), format!("@reach: {m}"), "")),
        },
        [Some((_, ln, c)), None] | [None, Some((_, ln, c))] => {
            diags.push(Diag::at(src, *ln, *c, 1, "@reach: give both directions (`// @reach EXPR`, or `// @reach x: …` and `// @reach y: …`)", ""));
        }
    }
    // the probes' inputs and parameters, once every declaration is read
    for (pr, line, icol, pcol, plen) in probes {
        let at = |col: usize, len: usize, msg: String| Diag::at(src, line, col, len, msg, "");
        if pr.input >= meta.inputs {
            let l = INPUT_LETTERS[pr.input];
            let want = INPUT_LETTERS[..=pr.input].join(", ");
            diags.push(at(icol, 1, format!("the probe reads input {l}, which is not declared: add `// @input {want}`")));
            continue;
        }
        if let ProbeAt::Param(pn) = &pr.at {
            match meta.params.iter().find(|p| &p.name == pn) {
                Some(p) if p.ty == ParamType::Vec2 => {}
                Some(p) => {
                    diags.push(at(pcol, plen, format!("`{pn}` is a {} parameter: a probe's position is a vec2 (`// @param {pn}: vec2 = (960, 540)`)", p.ty.name())));
                    continue;
                }
                None => {
                    diags.push(at(pcol, plen, format!("no parameter `{pn}`: declare its position with `// @param {pn}: vec2 = (960, 540)`, or write `at (x, y)`")));
                    continue;
                }
            }
        }
        meta.probes.push(pr);
    }
    (meta, diags)
}

/// Identifiers and attributes the user may not write: Gear Comp's internal names, entry points and
/// resource bindings (comments skipped).
fn scan_reserved(src: &str) -> Vec<Diag> {
    let mut out = Vec::new();
    for (ln0, text) in strip_comments(src).lines().enumerate() {
        let chars: Vec<char> = text.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            if is_ident_start(c) && (i == 0 || !is_ident(chars[i - 1])) {
                let st = i;
                while i < chars.len() && is_ident(chars[i]) {
                    i += 1;
                }
                let w: String = chars[st..i].iter().collect();
                let at_attr = st > 0 && chars[..st].iter().rev().find(|c| !c.is_whitespace()) == Some(&'@');
                if reserved(&w) {
                    out.push(Diag::at(
                        src,
                        ln0 + 1,
                        st + 1,
                        w.chars().count(),
                        format!("`{w}`: names starting with adam_ are Gear Comp's (reserved)"),
                        "reserved",
                    ));
                } else if at_attr && matches!(w.as_str(), "compute" | "vertex" | "fragment" | "workgroup_size") {
                    out.push(Diag::at(
                        src,
                        ln0 + 1,
                        st + 1,
                        w.chars().count(),
                        "entry points are Gear Comp's: write `fn kernel(p: vec2<i32>) -> vec4<f32>` and Gear Comp calls it for every pixel",
                        "",
                    ));
                } else if at_attr && matches!(w.as_str(), "group" | "binding") {
                    out.push(Diag::at(
                        src,
                        ln0 + 1,
                        st + 1,
                        w.chars().count(),
                        "resource bindings are Gear Comp's: read the images with A(p), B(p)… and settings with P.name",
                        "",
                    ));
                }
                continue;
            }
            i += 1;
        }
    }
    out
}

/// G's fields other than the frame: reading them does not make a kernel change with the frame.
const G_FIELDS: [&str; 9] = ["x", "y", "u", "v", "width", "height", "level", "scale", "size"];

/// The code may read the frame: `G` used other than as `G.<field>` with a field that is not
/// `frame` (`G.frame`, `G .frame`, `let g = G;`, `(G).frame`, `&G`…), comments skipped. A
/// conservative reading of the text, for code that does not compile; `check` decides exactly.
fn may_read_frame(src: &str) -> bool {
    let chars: Vec<char> = strip_comments(src).chars().collect();
    let next = |mut i: usize| {
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        i
    };
    let mut i = 0;
    while i < chars.len() {
        if is_ident_start(chars[i]) && (i == 0 || !is_ident(chars[i - 1])) {
            let st = i;
            while i < chars.len() && is_ident(chars[i]) {
                i += 1;
            }
            // `G` itself, not a field named G (`x.G`)
            let member = chars[..st].iter().rev().find(|c| !c.is_whitespace()) == Some(&'.');
            if i - st == 1 && chars[st] == 'G' && !member {
                let d = next(i);
                if chars.get(d) != Some(&'.') {
                    return true;
                }
                let f0 = next(d + 1);
                let mut f1 = f0;
                while f1 < chars.len() && is_ident(chars[f1]) {
                    f1 += 1;
                }
                let field: String = chars[f0..f1].iter().collect();
                if !G_FIELDS.contains(&field.as_str()) {
                    return true;
                }
            }
            continue;
        }
        i += 1;
    }
    false
}

/// WGSL's built-in functions (WGSL specification, "Built-in Functions", and naga's), its
/// predeclared types and type aliases: a module-scope declaration of one of these names would
/// replace it for the whole module, Gear Comp's header included (`fn pack2x16float` would change how
/// every pixel is stored).
const WGSL_BUILTINS: &[&str] = &[
    // constructors and predeclared types
    "array", "bool", "f16", "f32", "i32", "u32", "vec2", "vec3", "vec4", "mat2x2", "mat2x3", "mat2x4", "mat3x2", "mat3x3", "mat3x4", "mat4x2",
    "mat4x3", "mat4x4", "atomic", "ptr", "sampler", "sampler_comparison", "texture_1d", "texture_2d", "texture_2d_array", "texture_3d",
    "texture_cube", "texture_cube_array", "texture_multisampled_2d", "texture_depth_multisampled_2d", "texture_external",
    "texture_storage_1d", "texture_storage_2d", "texture_storage_2d_array", "texture_storage_3d", "texture_depth_2d",
    "texture_depth_2d_array", "texture_depth_cube", "texture_depth_cube_array", "vec2i", "vec3i", "vec4i", "vec2u", "vec3u", "vec4u",
    "vec2f", "vec3f", "vec4f", "vec2h", "vec3h", "vec4h", "mat2x2f", "mat2x3f", "mat2x4f", "mat3x2f", "mat3x3f", "mat3x4f", "mat4x2f",
    "mat4x3f", "mat4x4f", "mat2x2h", "mat2x3h", "mat2x4h", "mat3x2h", "mat3x3h", "mat3x4h", "mat4x2h", "mat4x3h", "mat4x4h",
    // bit reinterpretation, logical, array
    "bitcast", "all", "any", "select", "arrayLength",
    // numeric
    "abs", "acos", "acosh", "asin", "asinh", "atan", "atanh", "atan2", "ceil", "clamp", "cos", "cosh", "countLeadingZeros", "countOneBits",
    "countTrailingZeros", "cross", "degrees", "determinant", "distance", "dot", "dot4U8Packed", "dot4I8Packed", "exp", "exp2", "extractBits",
    "faceForward", "firstLeadingBit", "firstTrailingBit", "floor", "fma", "fract", "frexp", "insertBits", "inverseSqrt", "ldexp", "length",
    "log", "log2", "max", "min", "mix", "modf", "normalize", "pow", "quantizeToF16", "radians", "reflect", "refract", "reverseBits", "round",
    "saturate", "sign", "sin", "sinh", "smoothstep", "sqrt", "step", "tan", "tanh", "transpose", "trunc",
    // derivatives
    "dpdx", "dpdxCoarse", "dpdxFine", "dpdy", "dpdyCoarse", "dpdyFine", "fwidth", "fwidthCoarse", "fwidthFine",
    // textures
    "textureDimensions", "textureGather", "textureGatherCompare", "textureLoad", "textureNumLayers", "textureNumLevels", "textureNumSamples",
    "textureSample", "textureSampleBias", "textureSampleCompare", "textureSampleCompareLevel", "textureSampleGrad", "textureSampleLevel",
    "textureSampleBaseClampToEdge", "textureStore",
    // atomics
    "atomicLoad", "atomicStore", "atomicAdd", "atomicSub", "atomicMax", "atomicMin", "atomicAnd", "atomicOr", "atomicXor", "atomicExchange",
    "atomicCompareExchangeWeak",
    // packing
    "pack4x8snorm", "pack4x8unorm", "pack4xI8", "pack4xU8", "pack4xI8Clamp", "pack4xU8Clamp", "pack2x16snorm", "pack2x16unorm",
    "pack2x16float", "unpack4x8snorm", "unpack4x8unorm", "unpack4xI8", "unpack4xU8", "unpack2x16snorm", "unpack2x16unorm", "unpack2x16float",
    // synchronisation
    "storageBarrier", "textureBarrier", "workgroupBarrier", "workgroupUniformLoad",
    // subgroups and quads
    "subgroupAdd", "subgroupExclusiveAdd", "subgroupInclusiveAdd", "subgroupAll", "subgroupAnd", "subgroupAny", "subgroupBallot",
    "subgroupBroadcast", "subgroupBroadcastFirst", "subgroupElect", "subgroupMax", "subgroupMin", "subgroupMul", "subgroupExclusiveMul",
    "subgroupInclusiveMul", "subgroupOr", "subgroupShuffle", "subgroupShuffleDown", "subgroupShuffleUp", "subgroupShuffleXor", "subgroupXor",
    "quadBroadcast", "quadSwapDiagonal", "quadSwapX", "quadSwapY",
];

/// The names a user's module-scope declaration may not take: WGSL's built-ins, and every name the
/// engine's code (header, colour operations, entry point) calls without declaring it itself, read
/// from that code (so a built-in the header starts to use is covered without editing a list; its
/// types are WGSL's predeclared ones, all in the list).
fn engine_names() -> &'static std::collections::HashSet<String> {
    static S: std::sync::OnceLock<std::collections::HashSet<String>> = std::sync::OnceLock::new();
    S.get_or_init(|| {
        let meta = Meta {
            inputs: 4,
            params: vec![ParamDecl { name: "x".into(), ty: ParamType::Vec4, default: vec![0.0; 4], min: 0.0, max: 1.0 }],
            probes: vec![ProbeDecl { name: "y".into(), input: 0, at: ProbeAt::Point([0.0, 0.0]) }],
            ..Default::default()
        };
        let header = HEADER.replace("__POOL_ACCESS__", &accessors(MAX_POOL_BUFFERS));
        let text = format!("{header}
{}
{}
{}", color_ops(), prelude(&meta), entry(&meta));
        let declared: std::collections::HashSet<String> = module_decls(&text).into_iter().map(|(n, _, _)| n).collect();
        let chars: Vec<char> = strip_comments(&text).chars().collect();
        let mut out: std::collections::HashSet<String> = WGSL_BUILTINS.iter().map(|s| s.to_string()).collect();
        let mut i = 0;
        while i < chars.len() {
            if is_ident_start(chars[i]) && (i == 0 || !is_ident(chars[i - 1])) {
                let st = i;
                while i < chars.len() && is_ident(chars[i]) {
                    i += 1;
                }
                let w: String = chars[st..i].iter().collect();
                // not a field (`x.min`), not an attribute (`@group(0)`), not the user's own `kernel`
                let before = chars[..st].iter().rev().find(|c| !c.is_whitespace());
                let after = chars[i..].iter().find(|c| !c.is_whitespace());
                if !matches!(before, Some('.') | Some('@'))
                    && after == Some(&'(')
                    && !declared.contains(&w)
                    && !WGSL_WORDS[..26].contains(&w.as_str())
                    && w != "kernel"
                {
                    out.insert(w);
                }
                continue;
            }
            i += 1;
        }
        out
    })
}

/// The module-scope declarations of WGSL text (comments skipped): name, line and column (1-based).
fn module_decls(src: &str) -> Vec<(String, usize, usize)> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    // the keyword just read, waiting for its name (`var` may have `<private>` first)
    let mut want = false;
    let mut angle = 0i32;
    for (ln0, text) in strip_comments(src).lines().enumerate() {
        let chars: Vec<char> = text.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            if want && angle > 0 {
                match c {
                    '<' => angle += 1,
                    '>' => angle -= 1,
                    _ => {}
                }
                i += 1;
                continue;
            }
            if is_ident_start(c) && (i == 0 || !is_ident(chars[i - 1])) {
                let st = i;
                while i < chars.len() && is_ident(chars[i]) {
                    i += 1;
                }
                let w: String = chars[st..i].iter().collect();
                if want {
                    out.push((w, ln0 + 1, st + 1));
                    want = false;
                } else if depth == 0 && matches!(w.as_str(), "fn" | "const" | "var" | "override" | "struct" | "alias") {
                    want = true;
                }
                continue;
            }
            match c {
                '{' => depth += 1,
                '}' => depth -= 1,
                '<' if want => angle = 1,
                _ if !c.is_whitespace() && want => want = false,
                _ => {}
            }
            i += 1;
        }
    }
    out
}

/// A user's module-scope declaration that would replace a WGSL built-in or a name Gear Comp's code uses.
fn scan_builtin_names(src: &str) -> Vec<Diag> {
    let names = engine_names();
    module_decls(src)
        .into_iter()
        .filter(|(n, _, _)| names.contains(n))
        .map(|(n, line, col)| {
            Diag::at(
                src,
                line,
                col,
                n.chars().count(),
                format!("`{n}` is a WGSL built-in that Gear Comp's code uses: a declaration of it would replace it everywhere; choose another name"),
                "built-in",
            )
        })
        .collect()
}

/// A line break for WGSL: where a `//` comment ends (the specification's list, which naga
/// follows). Ending comments only at `\n` let `// x\radam_pool0[0] = 0u;` reach naga as code past
/// the reserved-name check.
fn line_break(c: char) -> bool {
    matches!(c, '\n' | '\r' | '\u{0B}' | '\u{0C}' | '\u{85}' | '\u{2028}' | '\u{2029}')
}

/// The text with its comments replaced by spaces (same lines and columns).
fn strip_comments(src: &str) -> String {
    let b: Vec<char> = src.chars().collect();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    let mut depth = 0usize;
    while i < b.len() {
        if depth == 0 && b[i] == '/' && b.get(i + 1) == Some(&'/') {
            while i < b.len() && !line_break(b[i]) {
                out.push(' ');
                i += 1;
            }
            continue;
        }
        if b[i] == '/' && b.get(i + 1) == Some(&'*') {
            depth += 1;
            out.push_str("  ");
            i += 2;
            continue;
        }
        if depth > 0 && b[i] == '*' && b.get(i + 1) == Some(&'/') {
            depth -= 1;
            out.push_str("  ");
            i += 2;
            continue;
        }
        out.push(if depth > 0 && !line_break(b[i]) { ' ' } else { b[i] });
        i += 1;
    }
    out
}

// ---------------------------------------------------------------- the module --

/// Gear Comp's part of the module: bindings, job, pool accessors, input readers, mask, globals, helpers.
const HEADER: &str = r#"// ---- Gear Comp Kernel node: engine header (names adam_* and Adam* are reserved) ----
const ADAM_TILE: u32 = 256u;
const ADAM_NONE: u32 = 0xffffffffu;
const ADAM_SLOT_PIXELS: u32 = ADAM_TILE * ADAM_TILE;
const ADAM_SLOTS_PER: u32 = __SLOTS_PER__u;

struct AdamJob {
    out: u32,
    level: u32,
    tx: u32,
    ty: u32,
    w: u32,
    h: u32,
    pad0: u32,
    pad1: u32,
    a: array<u32, 9>,
    b: array<u32, 9>,
    pad2: u32,
    pad3: u32,
    p: array<f32, 16>,
};

@group(0) @binding(0) var<storage, read_write> adam_pool0: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> adam_pool1: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> adam_pool2: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> adam_pool3: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> adam_pool4: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> adam_pool5: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> adam_pool6: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> adam_pool7: array<vec2<u32>>;
@group(0) @binding(8) var<storage, read> adam_jobs: array<AdamJob>;
@group(0) @binding(9) var<storage, read> adam_aux: array<u32>;

__POOL_ACCESS__

fn adam_load(slot: u32, x: u32, y: u32) -> vec4<f32> {
    let pixel = adam_rd(slot, y * ADAM_TILE + x);
    let rg = unpack2x16float(pixel.x);
    let ba = unpack2x16float(pixel.y);
    return vec4<f32>(rg.x, rg.y, ba.x, ba.y);
}

// The largest half: a value past it is stored as it, not as an infinity (a NaN stays one).
fn adam_store(slot: u32, x: u32, y: u32, v: vec4<f32>) {
    let m = vec4<f32>(65504.0);
    let s = select(v, clamp(v, -m, m), abs(v) > m);
    adam_wr(slot, y * ADAM_TILE + x, vec2<u32>(pack2x16float(s.rg), pack2x16float(s.ba)));
}

// The job of this invocation, and the 3×3 tile neighbourhoods of inputs A, B, C, D.
var<private> adam_j: AdamJob;
var<private> adam_nb: array<array<u32, 9>, 4>;

// Input k at pixel p (origin bottom left): clamped to the image, then to the 3×3 tiles held.
fn adam_read(k: u32, p: vec2<i32>) -> vec4<f32> {
    let w = i32(adam_j.w);
    let h = i32(adam_j.h);
    let tx = i32(adam_j.tx);
    let ty = i32(adam_j.ty);
    let t = i32(ADAM_TILE);
    let x = clamp(clamp(p.x, 0, w - 1), (tx - 1) * t, (tx + 2) * t - 1);
    let y = clamp(clamp(h - 1 - p.y, 0, h - 1), (ty - 1) * t, (ty + 2) * t - 1);
    let ttx = x / t;
    let tty = y / t;
    let slot = adam_nb[k][(tty - ty + 1) * 3 + (ttx - tx + 1)];
    if (slot == ADAM_NONE) {
        return vec4<f32>(0.0);
    }
    return adam_load(slot, u32(x - ttx * t), u32(y - tty * t));
}

// Bilinear read of input k at position q in pixels (the centre of pixel p is p + 0.5).
fn adam_sample(k: u32, q: vec2<f32>) -> vec4<f32> {
    let f = q - vec2<f32>(0.5);
    let i = vec2<i32>(floor(f));
    let t = f - floor(f);
    // Clamp each axis once, including at the frame and neighbourhood
    // limits. The vertical pair runs backwards in storage.
    let tile = i32(ADAM_TILE);
    let extent = vec2<i32>(i32(adam_j.w), i32(adam_j.h));
    let centre = vec2<i32>(i32(adam_j.tx), i32(adam_j.ty));
    let low = max(vec2<i32>(0), (centre - vec2<i32>(1)) * tile);
    let high = min(extent, (centre + vec2<i32>(2)) * tile) - vec2<i32>(1);
    let p = vec2<u32>(clamp(vec2<i32>(i.x, extent.y - 1 - i.y), low, high));
    let r = vec2<u32>(clamp(vec2<i32>(i.x + 1, extent.y - 1 - (i.y + 1)), low, high));
    let u = p / vec2<u32>(ADAM_TILE);
    let v = r / vec2<u32>(ADAM_TILE);
    let base = centre - vec2<i32>(1);
    let at = vec2<i32>(u) - base;
    let bt = vec2<i32>(v) - base;
    let begin = p - u * ADAM_TILE;
    let end = r - v * ADAM_TILE;
    let a_slot = adam_nb[k][at.y * 3 + at.x];
    let b_slot = adam_nb[k][at.y * 3 + bt.x];
    let c_slot = adam_nb[k][bt.y * 3 + at.x];
    let d_slot = adam_nb[k][bt.y * 3 + bt.x];
    var a = vec4<f32>(0.);
    var b = vec4<f32>(0.);
    var c = vec4<f32>(0.);
    var d = vec4<f32>(0.);
    if (a_slot != ADAM_NONE) { a = adam_load(a_slot, begin.x, begin.y); }
    if (b_slot != ADAM_NONE) { b = adam_load(b_slot, end.x, begin.y); }
    if (c_slot != ADAM_NONE) { c = adam_load(c_slot, begin.x, end.y); }
    if (d_slot != ADAM_NONE) { d = adam_load(d_slot, end.x, end.y); }
    return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}

// A probe's pixel: its words in aux at `o` are the full-resolution tile's slot (NONE: input not
// connected) and the pixel in it; the same for every tile of the frame.
fn adam_probe(o: u32) -> vec4<f32> {
    let slot = adam_aux[o];
    if (slot == ADAM_NONE) {
        return vec4<f32>(0.0);
    }
    return adam_load(slot, min(adam_aux[o + 1u], ADAM_TILE - 1u), min(adam_aux[o + 2u], ADAM_TILE - 1u));
}

fn adam_mask(slot: u32, x: u32, y: u32, invert: bool) -> f32 {
    if (slot == ADAM_NONE) {
        return 1.0;
    }
    let m = clamp(adam_load(slot, x, y).a, 0.0, 1.0);
    return select(m, 1.0 - m, invert);
}

// The colour operations' smoothstep (kernels.wgsl's sstep).
fn adam_sstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn adam_pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

struct AdamGlobals {
    x: f32,
    y: f32,
    u: f32,
    v: f32,
    width: f32,
    height: f32,
    frame: f32,
    level: i32,
    scale: f32,
    size: vec2<i32>,
};
var<private> G: AdamGlobals;

const PI: f32 = 3.14159265358979;
const TAU: f32 = 6.28318530717959;
const LUMA_ACESCG: vec3<f32> = vec3<f32>(0.272229, 0.674082, 0.0536895);

// ACEScg luminance.
fn luma(c: vec3<f32>) -> f32 {
    return dot(c, LUMA_ACESCG);
}

// 0 to 1, a hash of an integer position and a seed.
fn random(p: vec2<i32>, seed: u32) -> f32 {
    let h = adam_pcg(u32(p.x) ^ adam_pcg(u32(p.y) ^ adam_pcg(seed)));
    return f32(h >> 8u) / 16777216.0;
}
"#;

/// Renames identifiers (whole words) in WGSL text.
fn rename_idents(src: &str, map: &[(&str, &str)]) -> String {
    let mut out = String::with_capacity(src.len() + 64);
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if is_ident_start(chars[i]) && (i == 0 || !is_ident(chars[i - 1])) {
            let st = i;
            while i < chars.len() && is_ident(chars[i]) {
                i += 1;
            }
            let w: String = chars[st..i].iter().collect();
            match map.iter().find(|(f, _)| *f == w) {
                Some((_, t)) => out.push_str(t),
                None => out.push_str(&w),
            }
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// The shared colour operations, their internal helpers under reserved names.
fn color_ops() -> &'static str {
    static S: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    S.get_or_init(|| {
        rename_idents(
            include_str!("color_ops.wgsl"),
            &[
                ("bell", "adam_bell"),
                ("hue_weight", "adam_hue_weight"),
                ("log_zone", "adam_log_zone"),
                ("cb_att", "adam_cb_att"),
                ("sstep", "adam_sstep"),
            ],
        )
    })
}

/// Float `i` of the parameters, as read on the GPU.
fn param_float(i: usize) -> String {
    if i < 16 {
        format!("adam_j.p[{i}]")
    } else {
        format!("bitcast<f32>(adam_aux[adam_o + {}u])", SHARED_HDR + i - 16)
    }
}

/// Word offset, in the node's shared aux block, of probe `k`'s three words (slot, x, y in the
/// tile): after the header and the parameter floats beyond the 16th.
pub(crate) fn probe_word(meta: &Meta, k: usize) -> usize {
    let floats: usize = meta.params.iter().map(|p| p.ty.components()).sum();
    SHARED_HDR + floats.saturating_sub(16) + 3 * k
}

/// Generated declarations: the parameters' struct (the probes after the parameters) and the
/// input readers.
fn prelude(meta: &Meta) -> String {
    let mut s = String::from("\n// ---- generated from the annotations ----\nstruct AdamParams {\n");
    if meta.params.is_empty() && meta.probes.is_empty() {
        s += "    adam_none: f32,\n";
    }
    for p in &meta.params {
        s += &format!("    {}: {},\n", p.name, p.ty.wgsl());
    }
    for p in &meta.probes {
        s += &format!("    {}: vec4<f32>,\n", p.name);
    }
    s += "};\nvar<private> P: AdamParams;\n";
    for (k, l) in INPUT_LETTERS.iter().enumerate().take(meta.inputs) {
        s += &format!("fn {l}(p: vec2<i32>) -> vec4<f32> {{\n    return adam_read({k}u, p);\n}}\nfn sample_{l}(q: vec2<f32>) -> vec4<f32> {{\n    return adam_sample({k}u, q);\n}}\n");
    }
    s += "// ---- the kernel's code ----\n";
    s
}

/// Generated entry point: globals and parameters, the call, the mix with A by mix × mask.
fn entry(meta: &Meta) -> String {
    let mut s = String::from(
        "// ---- generated entry point ----
@compute @workgroup_size(16, 16, 1)
fn adam_main(@builtin(global_invocation_id) adam_gid: vec3<u32>) {
    adam_j = adam_jobs[adam_gid.z];
    let adam_x = adam_j.tx * ADAM_TILE + adam_gid.x;
    let adam_y = adam_j.ty * ADAM_TILE + adam_gid.y;
    if (adam_x >= adam_j.w || adam_y >= adam_j.h) {
        adam_store(adam_j.out, adam_gid.x, adam_gid.y, vec4<f32>(0.0));
        return;
    }
    adam_nb[0] = adam_j.a;
    adam_nb[1] = adam_j.b;
",
    );
    if meta.inputs >= 3 {
        s += "    for (var k = 0u; k < 9u; k++) {
        adam_nb[2][k] = select(adam_aux[adam_j.pad3 + k], ADAM_NONE, adam_j.pad3 == ADAM_NONE);
        adam_nb[3][k] = select(adam_aux[adam_j.pad3 + 9u + k], ADAM_NONE, adam_j.pad3 == ADAM_NONE);
    }
";
    }
    s += "    let adam_o = adam_j.pad2;
    let adam_w = bitcast<f32>(adam_aux[adam_o]);
    let adam_h = bitcast<f32>(adam_aux[adam_o + 1u]);
    let adam_sc = f32(1u << adam_j.level);
    let adam_p = vec2<i32>(i32(adam_x), i32(adam_j.h) - 1 - i32(adam_y));
    let adam_fx = (f32(adam_x) + 0.5) * adam_sc;
    let adam_fy = adam_h - (f32(adam_y) + 0.5) * adam_sc;
    G = AdamGlobals(adam_fx, adam_fy, adam_fx / adam_w, adam_fy / adam_h, adam_w, adam_h, bitcast<f32>(adam_aux[adam_o + 2u]), i32(adam_j.level), adam_sc, vec2<i32>(i32(adam_j.w), i32(adam_j.h)));
";
    let mut fields = Vec::new();
    let mut i = 0;
    for p in &meta.params {
        let f: Vec<String> = (0..p.ty.components()).map(|k| param_float(i + k)).collect();
        i += f.len();
        fields.push(match p.ty {
            ParamType::F32 => f[0].clone(),
            ParamType::Int => format!("i32(round({}))", f[0]),
            ParamType::Bool => format!("({} > 0.5)", f[0]),
            ParamType::Vec2 => format!("vec2<f32>({})", f.join(", ")),
            ParamType::Vec3 => format!("vec3<f32>({})", f.join(", ")),
            ParamType::Vec4 | ParamType::Color => format!("vec4<f32>({})", f.join(", ")),
        });
    }
    for k in 0..meta.probes.len() {
        fields.push(format!("adam_probe(adam_o + {}u)", probe_word(meta, k)));
    }
    if fields.is_empty() {
        fields.push("0.0".into());
    }
    s += &format!("    P = AdamParams({});\n", fields.join(", "));
    s += "    let adam_out = kernel(adam_p);
    let adam_src = adam_read(0u, adam_p);
    let adam_m = clamp(bitcast<f32>(adam_aux[adam_o + 3u]), 0.0, 1.0) * adam_mask(adam_j.pad0, adam_gid.x, adam_gid.y, (adam_j.pad1 & 1u) != 0u);
    adam_store(adam_j.out, adam_gid.x, adam_gid.y, select(mix(adam_src, adam_out, vec4<f32>(adam_m)), adam_out, adam_m >= 1.0));
}
";
    s
}

/// The whole module around the user's code: its text and where the user's code starts (bytes).
pub struct Wrapped {
    pub text: String,
    pub user_start: usize,
    pub user_len: usize,
}

/// Each pixel is two adjacent words (RG and BA in half). Keep both in
/// the same storage access. Only name the buffers the pool can ever use.
/// Lending returns buffers later, so the count here is the original one.
fn accessors(pools: usize) -> String {
    use std::fmt::Write as _;
    assert!((1..=MAX_POOL_BUFFERS).contains(&pools));
    let mut read = String::from("fn adam_rd(slot: u32, i: u32) -> vec2<u32> {\n");
    let mut write = String::from("fn adam_wr(slot: u32, i: u32, v: vec2<u32>) {\n");
    if pools == 1 {
        read.push_str("    return adam_pool0[slot * ADAM_SLOT_PIXELS + i];\n}\n");
        write.push_str("    adam_pool0[slot * ADAM_SLOT_PIXELS + i] = v;\n}\n");
    } else {
        for s in [&mut read, &mut write] {
            s.push_str("    let b = slot / ADAM_SLOTS_PER;\n    let o = (slot - b * ADAM_SLOTS_PER) * ADAM_SLOT_PIXELS + i;\n    switch b {\n");
        }
        for i in 0..pools {
            let arm = if i + 1 == pools { "default".to_owned() } else { format!("case {i}u") };
            writeln!(read, "        {arm}: {{ return adam_pool{i}[o]; }}").unwrap();
            writeln!(write, "        {arm}: {{ adam_pool{i}[o] = v; }}").unwrap();
        }
        read.push_str("    }\n}\n");
        write.push_str("    }\n}\n");
    }
    read + &write
}

/// Wraps `source` (declared `meta`) into the module the GPU compiles; `slots_per`: pool slots per
/// buffer of the engine (any value for a check). Without `with_entry`, no entry point (the
/// signature check reads the user's functions first).
pub fn wrap(source: &str, meta: &Meta, slots_per: u32, with_entry: bool) -> Wrapped {
    wrap_for_pool(source, meta, slots_per, with_entry, MAX_POOL_BUFFERS)
}

fn wrap_for_pool(source: &str, meta: &Meta, slots_per: u32, with_entry: bool, pools: usize) -> Wrapped {
    let mut text = HEADER.replace("__SLOTS_PER__", &slots_per.max(1).to_string()).replace("__POOL_ACCESS__", &accessors(pools));
    text.push('\n');
    text.push_str(color_ops());
    text.push_str(&prelude(meta));
    let user_start = text.len();
    text.push_str(source);
    text.push('\n');
    if with_entry {
        text.push_str(&entry(meta));
    }
    Wrapped { text, user_start, user_len: source.len() }
}

/// (line, column in characters), 1-based, of byte `off` in `src`.
fn line_col(src: &str, off: usize) -> (usize, usize) {
    let off = off.min(src.len());
    let before = &src[..off];
    let line = before.matches('\n').count() + 1;
    let start = before.rfind('\n').map(|p| p + 1).unwrap_or(0);
    (line, src[start..off].chars().count() + 1)
}

impl Wrapped {
    /// A diagnostic at a span of the module: in the user's code if it falls there, otherwise not
    /// tied to a line.
    fn diag(&self, source: &str, span: naga::Span, message: &str, label: &str) -> Option<Diag> {
        let r = span.to_range()?;
        if r.start < self.user_start || r.start > self.user_start + self.user_len {
            return None;
        }
        let a = r.start - self.user_start;
        let b = (r.end.max(r.start) - self.user_start).min(source.len());
        let (line, col) = line_col(source, a);
        let len = source.get(a..b).map(|s| s.lines().next().unwrap_or("").chars().count()).unwrap_or(1);
        Some(Diag::at(source, line, col, len, message, label))
    }
}

/// Removes naga's internal handles (`[12]`) and type paths from a message.
fn tidy(msg: &str) -> String {
    let mut out = String::with_capacity(msg.len());
    let c: Vec<char> = msg.chars().collect();
    let mut i = 0;
    while i < c.len() {
        if c[i] == ' ' && c.get(i + 1) == Some(&'[') {
            let mut j = i + 2;
            while j < c.len() && c[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 2 && c.get(j) == Some(&']') {
                i = j + 1;
                continue;
            }
        }
        out.push(c[i]);
        i += 1;
    }
    let out = out.replace("naga::ir::", "").replace("naga::", "");
    wgsl_types(&out).replace("(of type ", "(")
}

/// naga's debug type texts (`Vector { size: Bi, scalar: Scalar { kind: Sint, width: 4 } }`) as WGSL (`vec2<i32>`).
fn wgsl_types(msg: &str) -> String {
    let scalar = |kind: &str, width: &str| -> String {
        match (kind, width) {
            ("Float", "2") => "f16".into(),
            ("Float", _) => "f32".into(),
            ("Sint", _) => "i32".into(),
            ("Uint", _) => "u32".into(),
            ("Bool", _) => "bool".into(),
            ("AbstractInt", _) => "abstract int".into(),
            ("AbstractFloat", _) => "abstract float".into(),
            (k, _) => k.to_string(),
        }
    };
    let mut s = msg.to_string();
    for (size, n) in [("Bi", "2"), ("Tri", "3"), ("Quad", "4")] {
        for kind in ["Float", "Sint", "Uint", "Bool", "AbstractInt", "AbstractFloat"] {
            for width in ["1", "2", "4", "8"] {
                let from = format!("Vector {{ size: {size}, scalar: Scalar {{ kind: {kind}, width: {width} }} }}");
                s = s.replace(&from, &format!("vec{n}<{}>", scalar(kind, width)));
            }
        }
    }
    for kind in ["Float", "Sint", "Uint", "Bool", "AbstractInt", "AbstractFloat"] {
        for width in ["1", "2", "4", "8"] {
            let t = scalar(kind, width);
            s = s.replace(&format!("Scalar(Scalar {{ kind: {kind}, width: {width} }})"), &t);
            s = s.replace(&format!("Scalar {{ kind: {kind}, width: {width} }}"), &t);
        }
    }
    s
}

/// A label that only names naga's internal object (`Expression`, `Function`…) says nothing.
fn label_text(l: &str) -> String {
    let t = tidy(l);
    let first = t.split_whitespace().next().unwrap_or("");
    if matches!(first, "Expression" | "Function" | "Statement" | "Type" | "Constant" | "GlobalVariable" | "LocalVariable" | "Override" | "EntryPoint")
        && t.split_whitespace().count() <= 2
    {
        String::new()
    } else {
        t
    }
}

/// A hint added to messages about Gear Comp's names.
fn hint(message: &str, meta: &Meta) -> String {
    let mut m = message.to_string();
    for (k, l) in INPUT_LETTERS.iter().enumerate() {
        if k >= meta.inputs && (m.contains(&format!("`{l}`")) || m.contains(&format!("`sample_{l}`"))) && m.contains("no definition in scope") {
            let want = INPUT_LETTERS[..=k].join(", ");
            m += &format!(" (input {l} is not declared: add `// @input {want}`)");
        }
    }
    if m.contains("AdamParams") {
        m = m.replace("AdamParams", "P (the parameters)");
        m += " (declare a parameter with `// @param name: f32 = 0`)";
    }
    if m.contains("invalid left-hand side of assignment") {
        m += " (a `let` cannot change: declare it with `var`)";
    }
    if m.contains("redefinition of") {
        let adam = ["`A`", "`B`", "`C`", "`D`", "`P`", "`G`", "`luma`", "`random`", "`PI`", "`TAU`", "`LUMA_ACESCG`"];
        if adam.iter().any(|n| m.contains(n)) || m.contains("`sample_") || m.contains("`op_") {
            m += " (that name is Gear Comp's: choose another one)";
        }
    }
    m
}

fn parse_diags(e: &naga::front::wgsl::ParseError, w: &Wrapped, source: &str, meta: &Meta) -> Vec<Diag> {
    let msg = hint(&tidy(e.message()), meta);
    let mut out: Vec<Diag> =
        e.labels().filter_map(|(span, label)| w.diag(source, span, &msg, &label_text(label))).take(1).map(|d| refine(d, source, meta)).collect();
    if out.is_empty() {
        let notes: Vec<String> = e.notes().map(tidy).collect();
        out.push(Diag::global(if notes.is_empty() { msg } else { format!("{msg} ({})", notes.join("; ")) }));
    }
    out
}

fn validation_diags(e: &naga::WithSpan<naga::valid::ValidationError>, w: &Wrapped, source: &str, meta: &Meta) -> Vec<Diag> {
    use std::error::Error;
    // the deepest cause is the precise one ("Function 'kernel' is invalid" → … → the reason)
    let mut chain = vec![e.as_inner().to_string()];
    let mut cur: &dyn Error = e.as_inner();
    while let Some(next) = cur.source() {
        chain.push(next.to_string());
        cur = next;
    }
    let deepest = tidy(chain.last().map(String::as_str).unwrap_or(""));
    let func =
        chain.first().and_then(|t| t.split('\'').nth(1)).filter(|f| !f.starts_with("adam_")).map(|f| format!(" (in fn {f})")).unwrap_or_default();
    let msg = hint(&format!("{deepest}{func}"), meta);
    // the last span is usually the innermost expression
    let mut spans: Vec<&(naga::Span, String)> = e.spans().collect();
    spans.reverse();
    let d = spans.iter().find_map(|(s, l)| w.diag(source, *s, &msg, &label_text(l)));
    vec![d.map(|d| refine(d, source, meta)).unwrap_or_else(|| Diag::global(msg))]
}

/// Readable WGSL name of a naga type (signature messages).
fn type_name(m: &naga::Module, ty: naga::Handle<naga::Type>) -> String {
    use naga::{ScalarKind, TypeInner};
    let sc = |s: naga::Scalar| match (s.kind, s.width) {
        (ScalarKind::Float, 4) => "f32",
        (ScalarKind::Float, 2) => "f16",
        (ScalarKind::Sint, _) => "i32",
        (ScalarKind::Uint, _) => "u32",
        (ScalarKind::Bool, _) => "bool",
        _ => "?",
    };
    match &m.types[ty].inner {
        TypeInner::Scalar(s) => sc(*s).to_string(),
        TypeInner::Vector { size, scalar } => format!("vec{}<{}>", *size as u8, sc(*scalar)),
        _ => m.types[ty].name.clone().unwrap_or_else(|| "?".into()),
    }
}

/// The kernel function's signature, checked before the entry point is added.
fn check_signature(m: &naga::Module, w: &Wrapped, source: &str) -> Option<Diag> {
    use naga::{ScalarKind, TypeInner, VectorSize};
    const WANT: &str = "fn kernel(p: vec2<i32>) -> vec4<f32>";
    let Some((h, f)) = m.functions.iter().find(|(_, f)| f.name.as_deref() == Some("kernel")) else {
        let near =
            m.functions.iter().filter_map(|(_, f)| f.name.clone()).find(|n| n.eq_ignore_ascii_case("kernel") || n.to_lowercase().starts_with("kern"));
        let extra = near.map(|n| format!(" (found `fn {n}`: the name is `kernel`, in lower case)")).unwrap_or_default();
        return Some(Diag::global(format!("no `{WANT}`: Gear Comp calls it once for every pixel{extra}")));
    };
    let arg_ok = f.arguments.len() == 1
        && matches!(m.types[f.arguments[0].ty].inner, TypeInner::Vector { size: VectorSize::Bi, scalar } if scalar.kind == ScalarKind::Sint);
    let ret_ok = f.result.as_ref().is_some_and(|r| matches!(m.types[r.ty].inner, TypeInner::Vector { size: VectorSize::Quad, scalar } if scalar.kind == ScalarKind::Float && scalar.width == 4));
    if arg_ok && ret_ok {
        return None;
    }
    let args: Vec<String> = f.arguments.iter().map(|a| format!("{}: {}", a.name.clone().unwrap_or_default(), type_name(m, a.ty))).collect();
    let ret = f.result.as_ref().map(|r| format!(" -> {}", type_name(m, r.ty))).unwrap_or_default();
    let found = format!("fn kernel({}){ret}", args.join(", "));
    let msg = format!("the kernel's signature must be `{WANT}` (found `{found}`)");
    let span = m.functions.get_span(h);
    Some(w.diag(source, span, &msg, "").unwrap_or_else(|| Diag::global(msg)))
}

/// Workgroup memory a kernel may declare: WebGPU's guaranteed minimum. Neither naga nor wgpu
/// checks it, and a driver given more can lose the device (measured: 1 MB did on an RTX 5090).
pub const MAX_WORKGROUP_BYTES: u32 = 16384;

fn check_workgroup(m: &naga::Module, w: &Wrapped, source: &str) -> Option<Diag> {
    let mut lay = naga::proc::Layouter::default();
    lay.update(m.to_ctx()).ok()?;
    let mut total = 0u32;
    let mut first = None;
    for (h, g) in m.global_variables.iter() {
        if g.space == naga::AddressSpace::WorkGroup {
            total = total.saturating_add(lay[g.ty].size);
            first.get_or_insert(h);
        }
    }
    if total <= MAX_WORKGROUP_BYTES {
        return None;
    }
    let msg = format!("{total} bytes of workgroup memory: a kernel may use at most {MAX_WORKGROUP_BYTES} (more can stall the graphics card)");
    let span = first.map(|h| m.global_variables.get_span(h)).unwrap_or_default();
    Some(w.diag(source, span, &msg, "").unwrap_or_else(|| Diag::global(msg)))
}

/// Memory one invocation (one pixel) may hold in private and function variables, the engine's
/// included. A driver spills such variables to video memory for every thread in flight: a
/// kernel declaring megabytes per pixel can exhaust it and lose the device.
pub const MAX_INVOCATION_BYTES: u32 = 16384;

/// Private globals, every function's local variables (along the deepest chain of calls) and
/// any value type: at most `MAX_INVOCATION_BYTES`. Diagnostics at the user's declaration.
fn check_memory(m: &naga::Module, w: &Wrapped, source: &str) -> Option<Diag> {
    use naga::{AddressSpace, ArraySize, Statement, TypeInner};
    let mut lay = naga::proc::Layouter::default();
    lay.update(m.to_ctx()).ok()?;
    let cap = MAX_INVOCATION_BYTES;
    let at = |span: naga::Span, msg: &str| w.diag(source, span, msg, "").unwrap_or_else(|| Diag::global(msg));
    let user = |span: naga::Span| w.diag(source, span, "", "").is_some();
    // one variable too large (a sized type: runtime-sized arrays are the engine's storage)
    let sized = |ty: naga::Handle<naga::Type>| !matches!(m.types[ty].inner, TypeInner::Array { size: ArraySize::Dynamic, .. });
    let too_big = |name: &Option<String>, ty: naga::Handle<naga::Type>| -> Option<String> {
        let size = lay[ty].size;
        (sized(ty) && size > cap).then(|| {
            format!(
                "`{}` takes {size} bytes for every pixel: a kernel may use at most {cap} in its variables (more can lose the graphics card); use a smaller array",
                name.clone().unwrap_or_default()
            )
        })
    };
    for (h, g) in m.global_variables.iter() {
        let span = m.global_variables.get_span(h);
        if g.space == AddressSpace::Private && user(span) {
            if let Some(msg) = too_big(&g.name, g.ty) {
                return Some(at(span, &msg));
            }
        }
    }
    let funcs: Vec<&naga::Function> = m.functions.iter().map(|(_, f)| f).chain(m.entry_points.iter().map(|e| &e.function)).collect();
    for f in &funcs {
        for (h, v) in f.local_variables.iter() {
            let span = f.local_variables.get_span(h);
            if user(span) {
                if let Some(msg) = too_big(&v.name, v.ty) {
                    return Some(at(span, &msg));
                }
            }
        }
    }
    // any other value of a type that large (a `let` of an array, an argument…)
    for (h, t) in m.types.iter() {
        if sized(h) && lay[h].size > cap && !matches!(t.inner, TypeInner::Struct { .. } if t.name.as_deref().is_some_and(|n| n.starts_with("Adam"))) {
            let msg = format!("a value of {} bytes for every pixel: a kernel may use at most {cap} in its variables (more can lose the graphics card)", lay[h].size);
            return Some(at(m.types.get_span(h), &msg));
        }
    }
    // the total: private globals plus the locals of the deepest chain of calls
    let private: u32 = m.global_variables.iter().filter(|(_, g)| g.space == AddressSpace::Private).map(|(_, g)| lay[g.ty].size).fold(0, u32::saturating_add);
    fn calls(b: &naga::Block, out: &mut Vec<naga::Handle<naga::Function>>) {
        for st in b.iter() {
            match st {
                Statement::Call { function, .. } => out.push(*function),
                Statement::Block(b) => calls(b, out),
                Statement::If { accept, reject, .. } => {
                    calls(accept, out);
                    calls(reject, out);
                }
                Statement::Switch { cases, .. } => cases.iter().for_each(|c| calls(&c.body, out)),
                Statement::Loop { body, continuing, .. } => {
                    calls(body, out);
                    calls(continuing, out);
                }
                _ => {}
            }
        }
    }
    let locals = |f: &naga::Function| f.local_variables.iter().map(|(_, v)| lay[v.ty].size).fold(0u32, u32::saturating_add);
    // deepest chain from each function (WGSL has no recursion; a cycle would count once)
    let mut chain: HashMap<naga::Handle<naga::Function>, u32> = HashMap::new();
    fn depth(
        h: naga::Handle<naga::Function>,
        m: &naga::Module,
        locals: &dyn Fn(&naga::Function) -> u32,
        chain: &mut HashMap<naga::Handle<naga::Function>, u32>,
        seen: &mut Vec<naga::Handle<naga::Function>>,
    ) -> u32 {
        if let Some(&d) = chain.get(&h) {
            return d;
        }
        if seen.contains(&h) {
            return 0;
        }
        seen.push(h);
        let mut callees = Vec::new();
        calls(&m.functions[h].body, &mut callees);
        let deepest = callees.into_iter().map(|c| depth(c, m, locals, chain, seen)).max().unwrap_or(0);
        seen.pop();
        let d = locals(&m.functions[h]).saturating_add(deepest);
        chain.insert(h, d);
        d
    }
    let mut worst = 0u32;
    for (h, _) in m.functions.iter() {
        worst = worst.max(depth(h, m, &locals, &mut chain, &mut Vec::new()));
    }
    for e in &m.entry_points {
        let mut callees = Vec::new();
        calls(&e.function.body, &mut callees);
        let deepest = callees.into_iter().map(|c| depth(c, m, &locals, &mut chain, &mut Vec::new())).max().unwrap_or(0);
        worst = worst.max(locals(&e.function).saturating_add(deepest));
    }
    let total = private.saturating_add(worst);
    if total <= cap {
        return None;
    }
    // shown at the user's largest variable
    let mut biggest: Option<(u32, naga::Span, String)> = None;
    let mut consider = |size: u32, span: naga::Span, name: &Option<String>| {
        if user(span) && biggest.as_ref().is_none_or(|b| size > b.0) {
            biggest = Some((size, span, name.clone().unwrap_or_default()));
        }
    };
    for (h, g) in m.global_variables.iter() {
        if g.space == AddressSpace::Private {
            consider(lay[g.ty].size, m.global_variables.get_span(h), &g.name);
        }
    }
    for f in &funcs {
        for (h, v) in f.local_variables.iter() {
            consider(lay[v.ty].size, f.local_variables.get_span(h), &v.name);
        }
    }
    let msg = |extra: String| {
        format!("{total} bytes of variables for every pixel{extra}: a kernel may use at most {cap} in its private and function variables together (more can lose the graphics card)")
    };
    Some(match biggest {
        Some((size, span, name)) => at(span, &msg(format!(" (`{name}`: {size})"))),
        None => Diag::global(msg(String::new())),
    })
}

/// The module without G's frame field compiles: the code cannot read the frame (a struct's
/// field is reached only by its name, and Gear Comp's names are reserved for the user).
fn frame_free(source: &str, meta: &Meta) -> bool {
    let w = wrap(source, meta, 1, false);
    let text = w.text.replacen("    frame: f32,\n    level: i32,", "    adam_frame: f32,\n    level: i32,", 1);
    debug_assert!(text != w.text, "G's frame field not found in the header");
    text != w.text && naga::front::wgsl::parse_str(&text).is_ok()
}

/// What the validator allows: wgpu's defaults, with half-float packing (the pool's format).
fn caps() -> Capabilities {
    Capabilities::default() | Capabilities::SHADER_FLOAT16_IN_FLOAT32
}

/// Field mistakes on Gear Comp's structs: the fields that exist.
fn refine(mut d: Diag, source: &str, meta: &Meta) -> Diag {
    if d.line == 0 || !d.message.contains("invalid field accessor") {
        return d;
    }
    let text = source.lines().nth(d.line - 1).unwrap_or("");
    let before: String = text.chars().take(d.col.saturating_sub(1)).collect();
    let field: String = text.chars().skip(d.col.saturating_sub(1)).take_while(|c| is_ident(*c)).collect();
    if before.trim_end().ends_with("P.") {
        let have: Vec<String> = meta.params.iter().map(|p| p.name.clone()).chain(meta.probes.iter().map(|p| p.name.clone())).collect();
        let list = if have.is_empty() { "none declared".to_string() } else { have.join(", ") };
        d.message = format!(
            "no parameter `{field}` (parameters and probes: {list}): declare it with `// @param {field}: f32 = 0`, or `// @probe {field} = A at (x, y)`"
        );
    } else if before.trim_end().ends_with("G.") {
        d.message = format!("G has no `{field}`: G.x G.y G.u G.v G.width G.height G.size G.level G.scale G.frame");
    }
    d
}

/// Checks a kernel without the GPU: annotations, reserved names, WGSL syntax and types (naga),
/// the kernel's signature. The messages point into `source` (lines from 1). A kernel that passes
/// may still carry warnings (`Meta::warnings`: it runs, probably not as meant).
pub fn check(source: &str) -> Result<Meta, Vec<Diag>> {
    let (meta, diags) = parse_annotations(source);
    if !diags.is_empty() {
        return Err(diags);
    }
    let mut diags = scan_reserved(source);
    diags.extend(scan_builtin_names(source));
    if !diags.is_empty() {
        return Err(diags);
    }
    // the user's code alone (with Gear Comp's declarations): syntax, then the signature
    let w = wrap(source, &meta, 1, false);
    let m = naga::front::wgsl::parse_str(&w.text).map_err(|e| parse_diags(&e, &w, source, &meta))?;
    if let Some(d) = check_signature(&m, &w, source) {
        return Err(vec![d]);
    }
    if let Some(d) = check_workgroup(&m, &w, source).or_else(|| check_memory(&m, &w, source)) {
        return Err(vec![d]);
    }
    let own_pixel = reads_own_pixel(&m);
    let warnings = fixed_reads(&m, &w, source, meta.inputs);
    // then the whole module, validated
    let w = wrap(source, &meta, 1, true);
    let m = naga::front::wgsl::parse_str(&w.text).map_err(|e| parse_diags(&e, &w, source, &meta))?;
    Validator::new(ValidationFlags::all(), caps()).validate(&m).map_err(|e| validation_diags(&e, &w, source, &meta))?;
    let mut meta = meta;
    meta.uses_frame = !frame_free(source, &meta);
    meta.own_pixel = own_pixel;
    meta.warnings = warnings;
    Ok(meta)
}

/// Every read of an input is at the pixel being computed: `A(p)`, `B(p)`… called by `kernel`
/// itself with its own argument, and no `sample_` read (the IR tells, not the text: `let q = p;
/// A(q)` is the same expression, `A(p + d)` or a helper's `A(q)` is not). Such a node needs its
/// inputs over its own tiles only, not over one tile around: a chain of them (the ~13 steps of a
/// RAW development) no longer widens the region computed upstream by a tile per step, which at
/// full resolution made a 14 × 9 tile view need the whole image at every step.
fn reads_own_pixel(m: &naga::Module) -> bool {
    use naga::{Block, Expression, Function, Handle, Statement};
    // the input functions of the prelude: true for the bilinear `sample_` ones
    let mut inputs: HashMap<Handle<Function>, bool> = HashMap::new();
    for (h, f) in m.functions.iter() {
        match f.name.as_deref() {
            Some("A" | "B" | "C" | "D") => {
                inputs.insert(h, false);
            }
            Some("sample_A" | "sample_B" | "sample_C" | "sample_D") => {
                inputs.insert(h, true);
            }
            _ => {}
        }
    }
    fn walk(b: &Block, f: &Function, inputs: &HashMap<Handle<Function>, bool>, own: bool) -> bool {
        b.iter().all(|s| match s {
            Statement::Block(b) => walk(b, f, inputs, own),
            Statement::If { accept, reject, .. } => walk(accept, f, inputs, own) && walk(reject, f, inputs, own),
            Statement::Switch { cases, .. } => cases.iter().all(|c| walk(&c.body, f, inputs, own)),
            Statement::Loop { body, continuing, .. } => walk(body, f, inputs, own) && walk(continuing, f, inputs, own),
            Statement::Call { function, arguments, .. } => match inputs.get(function) {
                None => true,
                Some(true) => false,
                Some(false) => own && arguments.len() == 1 && matches!(f.expressions[arguments[0]], Expression::FunctionArgument(0)),
            },
            _ => true,
        })
    }
    // every function, the prelude's too (none of them reads an input): a helper reading one is
    // not `kernel`, so it counts as a read elsewhere
    m.functions.iter().all(|(_, f)| walk(&f.body, f, &inputs, f.name.as_deref() == Some("kernel")))
}

/// The warning of an input read at a position that does not depend on the pixel (`{}`: the
/// input's letter). Fixed text: the panel translates it.
pub const FIXED_READ_WARNING: &str = "this read's position does not depend on p, the same point for every pixel: a Kernel is computed in tiles of 256 pixels and an input read only reaches about ±256 pixels around each tile (further reads are clamped to the tile's neighbours), so a far point reads a different pixel from tile to tile, and another one at a proxy level; to read one point for the whole image, declare it with `// @probe name = {} at (x, y)` and use P.name";

/// Reads of an input (`A(…)`…`D(…)`, `sample_A(…)`…) whose position does not depend on the pixel
/// computed: a far fixed point is clamped differently in each tile. A data-flow reading of the
/// IR, conservative (it only warns when sure): a position depends on p when it is built from
/// the kernel's argument, from G.x G.y G.u G.v, or from anything it cannot follow (another
/// function's result or argument, a private variable, a pointer passed to a call); literals,
/// constants, P and G's other fields do not, nor do local variables only ever given such values
/// (`var q = vec2<i32>(10, 10); A(q)`, a loop counter).
fn fixed_reads(m: &naga::Module, w: &Wrapped, source: &str, inputs: usize) -> Vec<Diag> {
    use naga::{Block, Expression, Function, Handle, LocalVariable, Statement};
    let reader = |h: Handle<naga::Function>| -> Option<usize> {
        let name = m.functions[h].name.as_deref()?;
        let l = name.strip_prefix("sample_").unwrap_or(name);
        // only the declared inputs' readers: a function of the user's named `D` is not one
        INPUT_LETTERS.iter().position(|x| *x == l).filter(|&i| i < inputs)
    };
    let global = |name: &str| m.global_variables.iter().find(|(_, g)| g.name.as_deref() == Some(name)).map(|(h, _)| h);
    let (g_var, p_var) = (global("G"), global("P"));
    // the local variable a pointer expression points into
    fn root(f: &Function, mut e: Handle<Expression>) -> Option<Handle<LocalVariable>> {
        loop {
            match f.expressions[e] {
                Expression::LocalVariable(v) => return Some(v),
                Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => e = base,
                _ => return None,
            }
        }
    }
    struct Ctx<'a> {
        f: &'a Function,
        g: Option<Handle<naga::GlobalVariable>>,
        p: Option<Handle<naga::GlobalVariable>>,
        locals: &'a std::collections::HashSet<Handle<LocalVariable>>,
        // each expression's answer once found: a value reused (a let used twice, a chain of
        // them) is walked once, not once per use
        memo: std::cell::RefCell<Vec<Option<bool>>>,
    }
    fn depends(c: &Ctx, e: Handle<Expression>, depth: u32) -> bool {
        if let Some(v) = c.memo.borrow().get(e.index()).copied().flatten() {
            return v;
        }
        let v = depends_walk(c, e, depth);
        if let Some(slot) = c.memo.borrow_mut().get_mut(e.index()) {
            *slot = Some(v);
        }
        v
    }
    fn depends_walk(c: &Ctx, e: Handle<Expression>, depth: u32) -> bool {
        if depth > 256 {
            return true;
        }
        let d = |x: Handle<Expression>| depends(c, x, depth + 1);
        match &c.f.expressions[e] {
            Expression::Literal(_) | Expression::Constant(_) | Expression::Override(_) | Expression::ZeroValue(_) => false,
            Expression::Compose { components, .. } => components.iter().any(|x| d(*x)),
            Expression::Access { base, index } => d(*base) || d(*index),
            // G's per-pixel fields: x, y, u, v (its first four)
            Expression::AccessIndex { base, index } => match c.f.expressions[*base] {
                Expression::GlobalVariable(g) if Some(g) == c.g => *index <= 3,
                _ => d(*base),
            },
            Expression::Splat { value, .. } => d(*value),
            Expression::Swizzle { vector, .. } => d(*vector),
            Expression::GlobalVariable(g) => Some(*g) != c.p,
            Expression::LocalVariable(v) => c.locals.contains(v),
            Expression::Load { pointer } => d(*pointer),
            Expression::Unary { expr, .. } | Expression::As { expr, .. } => d(*expr),
            Expression::Binary { left, right, .. } => d(*left) || d(*right),
            Expression::Select { condition, accept, reject } => d(*condition) || d(*accept) || d(*reject),
            Expression::Relational { argument, .. } => d(*argument),
            Expression::Math { arg, arg1, arg2, arg3, .. } => d(*arg) || [arg1, arg2, arg3].iter().any(|a| a.is_some_and(d)),
            // the kernel's p, another function's arguments, call results…: not followed
            _ => true,
        }
    }
    fn stores(b: &Block, out: &mut Vec<(Handle<Expression>, Option<Handle<Expression>>)>) {
        for s in b.iter() {
            match s {
                Statement::Block(b) => stores(b, out),
                Statement::If { accept, reject, .. } => {
                    stores(accept, out);
                    stores(reject, out);
                }
                Statement::Switch { cases, .. } => cases.iter().for_each(|c| stores(&c.body, out)),
                Statement::Loop { body, continuing, .. } => {
                    stores(body, out);
                    stores(continuing, out);
                }
                Statement::Store { pointer, value } => out.push((*pointer, Some(*value))),
                // a pointer given to a function: what it writes there is not followed
                Statement::Call { arguments, .. } => out.extend(arguments.iter().map(|a| (*a, None))),
                Statement::Atomic { pointer, .. } => out.push((*pointer, None)),
                _ => {}
            }
        }
    }
    fn reads(b: &Block, out: &mut Vec<(Handle<naga::Function>, Handle<Expression>, naga::Span)>) {
        for (s, span) in b.span_iter() {
            match s {
                Statement::Block(b) => reads(b, out),
                Statement::If { accept, reject, .. } => {
                    reads(accept, out);
                    reads(reject, out);
                }
                Statement::Switch { cases, .. } => cases.iter().for_each(|c| reads(&c.body, out)),
                Statement::Loop { body, continuing, .. } => {
                    reads(body, out);
                    reads(continuing, out);
                }
                Statement::Call { function, arguments, .. } if arguments.len() == 1 => out.push((*function, arguments[0], *span)),
                _ => {}
            }
        }
    }
    let mut out = Vec::new();
    for (_, f) in m.functions.iter() {
        let mut calls = Vec::new();
        reads(&f.body, &mut calls);
        calls.retain(|(h, _, _)| reader(*h).is_some());
        if calls.is_empty() {
            continue;
        }
        // the local variables that may hold a value depending on p (to a fixed point)
        let mut st = Vec::new();
        stores(&f.body, &mut st);
        let mut locals = std::collections::HashSet::new();
        loop {
            let before = locals.len();
            let c = Ctx { f, g: g_var, p: p_var, locals: &locals, memo: std::cell::RefCell::new(vec![None; f.expressions.len()]) };
            let mut add = Vec::new();
            for (ptr, value) in &st {
                if let Some(v) = root(f, *ptr) {
                    if !locals.contains(&v) && value.is_none_or(|x| depends(&c, x, 0)) {
                        add.push(v);
                    }
                }
            }
            for (v, lv) in f.local_variables.iter() {
                if !locals.contains(&v) && lv.init.is_some_and(|x| depends(&c, x, 0)) {
                    add.push(v);
                }
            }
            locals.extend(add);
            if locals.len() == before {
                break;
            }
        }
        let c = Ctx { f, g: g_var, p: p_var, locals: &locals, memo: std::cell::RefCell::new(vec![None; f.expressions.len()]) };
        for (h, arg, span) in calls {
            if depends(&c, arg, 0) {
                continue;
            }
            let letter = INPUT_LETTERS[reader(h).unwrap_or(0)];
            let msg = FIXED_READ_WARNING.replacen("{}", letter, 1);
            // at the position given, else at the call
            let at = w.diag(source, f.expressions.get_span(arg), &msg, "fixed position").or_else(|| w.diag(source, span, &msg, "fixed position"));
            if let Some(d) = at {
                if !out.iter().any(|o: &Diag| o.line == d.line && o.col == d.col) {
                    out.push(d);
                }
            }
        }
    }
    out.sort_by_key(|d| (d.line, d.col));
    out
}

/// `check` with the last results kept (the panel and the evaluation ask on every frame).
pub fn check_cached(source: &str) -> Result<Meta, Vec<Diag>> {
    static CACHE: std::sync::Mutex<Option<HashMap<u64, Result<Meta, Vec<Diag>>>>> = std::sync::Mutex::new(None);
    let key = hash_str(source);
    if let Some(r) = CACHE.lock().ok().and_then(|c| c.as_ref().and_then(|m| m.get(&key).cloned())) {
        return r;
    }
    let r = check(source);
    if let Ok(mut c) = CACHE.lock() {
        let m = c.get_or_insert_with(HashMap::new);
        if m.len() >= 64 {
            m.clear();
        }
        m.insert(key, r.clone());
    }
    r
}

fn hash_str(s: &str) -> u64 {
    u64::from_le_bytes(blake3::hash(s.as_bytes()).as_bytes()[..8].try_into().unwrap())
}

// ------------------------------------------------------------------ the node --

/// Values of the parameters: a list of numbers per name; a single number is accepted for a
/// one-number parameter (`set_params` on `/kind/Kernel/values/amount` with `0.5`).
pub(crate) fn values_de<'de, D: serde::Deserializer<'de>>(d: D) -> Result<BTreeMap<String, Vec<f32>>, D::Error> {
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum OneOrMany {
        One(f32),
        Many(Vec<f32>),
    }
    let m: BTreeMap<String, OneOrMany> = serde::Deserialize::deserialize(d)?;
    Ok(m.into_iter()
        .map(|(k, v)| {
            (
                k,
                match v {
                    OneOrMany::One(x) => vec![x],
                    OneOrMany::Many(v) => v,
                },
            )
        })
        .collect())
}

/// Kernel node settings.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct KernelParams {
    /// The WGSL code (always kept in the scene, also when linked to a file).
    pub source: String,
    /// One entry per `@param`: its numbers (animatable, `/kind/Kernel/values/<name>/<i>`).
    /// Left out of a scene: empty, so the code's own defaults. Not the values of `Default`, which
    /// belong to its example: a `saturation` declared at 0.02 was read as the example's 1.
    #[serde(default = "BTreeMap::new", deserialize_with = "values_de")]
    pub values: BTreeMap<String, Vec<f32>>,
    /// Image inputs declared by the code (0 to 4), kept in step with it by `sync`.
    pub inputs: u8,
    pub mix: f32,
    pub mask_invert: bool,
    /// Format without input A (0: the format of the image it is merged with, else the project's).
    pub width: u32,
    pub height: u32,
    /// Linked file: re-read when it changes (`reload_linked`); empty: none.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub file: String,
}

/// For the node's hash: the full-resolution pixel each probe reads (its value is that pixel of
/// an input, whose hash the node's already holds; the position may come from a keyed setting).
/// Out of line: `Graph::hash_of` recurses down the graph, and its frame stays small.
#[inline(never)]
pub(crate) fn feed_probes_hash(g: &Graph, id: usize, kp: &KernelParams, sources: &[Arc<Source>], h: &mut blake3::Hasher) {
    let Ok(meta) = check_cached(&kp.source) else { return };
    if meta.probes.is_empty() {
        return;
    }
    let floats = kp.floats(&meta);
    let (w, ht) = g.size(id, sources);
    for p in &meta.probes {
        let (x, y) = ProbeDecl::pixel(p.point(&meta, &floats), w, ht);
        h.update(b"probe");
        h.update(&[p.input as u8]);
        h.update(&x.to_le_bytes());
        h.update(&y.to_le_bytes());
    }
}

/// Code of a new Kernel node.
pub const DEFAULT_SOURCE: &str = "// Kernel: WGSL run on the graphics card for every pixel (reference below).
// @input A
// @param saturation: f32 = 1 [0, 2]
fn kernel(p: vec2<i32>) -> vec4<f32> {
    let c = A(p);
    let y = luma(c.rgb);
    return vec4<f32>(mix(vec3<f32>(y), c.rgb, P.saturation), c.a);
}
";

impl Default for KernelParams {
    fn default() -> Self {
        let mut k = KernelParams {
            source: DEFAULT_SOURCE.into(),
            values: BTreeMap::new(),
            inputs: 1,
            mix: 1.0,
            mask_invert: false,
            width: 0,
            height: 0,
            file: String::new(),
        };
        k.sync();
        k
    }
}

impl KernelParams {
    /// A node running `source`, its parameters at their defaults.
    pub fn with_source(source: &str) -> Self {
        let mut k = KernelParams { source: source.into(), values: BTreeMap::new(), ..Default::default() };
        k.sync();
        k
    }

    /// The node changes with the frame (its code reads G.frame, as `check` finds; code that does
    /// not compile: any use of G that may reach its frame).
    pub fn animated(&self) -> bool {
        check_cached(&self.source).map(|m| m.uses_frame).unwrap_or_else(|_| may_read_frame(&self.source))
    }

    /// Brings `inputs` and `values` in step with the code: values of parameters that still exist
    /// are kept (resized to their type), new ones take their default, those of removed
    /// parameters go (only when the annotations read without mistakes).
    pub fn sync(&mut self) {
        let (meta, diags) = parse_annotations(&self.source);
        let input_ok = !diags.iter().any(|d| d.snippet.contains("@input"));
        if input_ok {
            self.inputs = meta.inputs as u8;
        }
        for p in &meta.params {
            let v = self.values.entry(p.name.clone()).or_insert_with(|| p.default.clone());
            if v.len() != p.default.len() {
                let mut nv = p.default.clone();
                for (k, x) in v.iter().enumerate().take(nv.len()) {
                    nv[k] = *x;
                }
                *v = nv;
            }
        }
        if diags.is_empty() {
            self.values.retain(|k, _| meta.params.iter().any(|p| &p.name == k));
        }
    }

    /// The parameters' floats in declaration order (defaults where a value is missing).
    pub fn floats(&self, meta: &Meta) -> Vec<f32> {
        let mut out = Vec::new();
        for p in &meta.params {
            let v = self.values.get(&p.name);
            for k in 0..p.ty.components() {
                out.push(v.and_then(|v| v.get(k)).copied().filter(|x| x.is_finite()).unwrap_or(p.default[k]));
            }
        }
        out
    }
}

/// After a change of a Kernel node's code: its values and inputs in step with it. The image inputs
/// keep their wires (A stays A…) and the mask stays connected, as the last input.
pub fn sync_node(n: &mut Node) {
    let NodeKind::Kernel(kp) = &mut n.kind else { return };
    kp.sync();
    let want = kp.inputs as usize;
    if n.inputs.len() == want + 1 {
        return;
    }
    let mask = if n.inputs.is_empty() { None } else { n.inputs.pop().flatten() };
    n.inputs.resize(want, None);
    n.inputs.push(mask);
}

/// Built-in examples (panel menu); each one passes `check`.
pub const TEMPLATES: [(&str, &str); 7] = [
    ("Saturation", DEFAULT_SOURCE),
    (
        "Box blur",
        "// Box blur: the average of a square of pixels around each one.
// @input A
// @param radius: int = 2 [0, 8]
fn kernel(p: vec2<i32>) -> vec4<f32> {
    // the radius is in full-resolution pixels: the same look at every proxy level
    let r = i32(round(f32(P.radius) / G.scale));
    var acc = vec4<f32>(0.0);
    for (var dy = -r; dy <= r; dy++) {
        for (var dx = -r; dx <= r; dx++) {
            acc += A(p + vec2<i32>(dx, dy));
        }
    }
    let n = f32((2 * r + 1) * (2 * r + 1));
    return acc / n;
}
",
    ),
    (
        "Unsharp mask",
        "// Unsharp mask: the image pushed away from its local average.
// @input A
// @param amount: f32 = 0.5 [0, 3]
// @param radius: f32 = 2 [0.5, 10]
fn kernel(p: vec2<i32>) -> vec4<f32> {
    let c = A(p);
    let q = vec2<f32>(p) + 0.5;
    let s = P.radius / G.scale;
    var blur = vec4<f32>(0.0);
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            blur += sample_A(q + vec2<f32>(f32(dx), f32(dy)) * s * 0.5);
        }
    }
    blur /= 25.0;
    return vec4<f32>(c.rgb + (c.rgb - blur.rgb) * P.amount, c.a);
}
",
    ),
    (
        "Chromatic split",
        "// Chromatic split: red and blue moved apart, away from the centre of the image.
// @input A
// @param amount: f32 = 4 [0, 30]
fn kernel(p: vec2<i32>) -> vec4<f32> {
    let q = vec2<f32>(p) + 0.5;
    let centre = vec2<f32>(G.size) * 0.5;
    let dir = (q - centre) / max(length(centre), 1.0);
    let off = dir * P.amount / G.scale;
    let c = A(p);
    let r = sample_A(q + off).r;
    let b = sample_A(q - off).b;
    return vec4<f32>(r, c.g, b, c.a);
}
",
    ),
    (
        "Two-input difference",
        "// Difference of two images, amplified: where A and B differ.
// @input A, B
// @param gain: f32 = 1 [0, 20]
fn kernel(p: vec2<i32>) -> vec4<f32> {
    let d = abs(A(p) - B(p)) * P.gain;
    return vec4<f32>(d.rgb, max(A(p).a, B(p).a));
}
",
    ),
    (
        "Gradient from parameters",
        "// Gradient between two colours, at an angle (no image input).
// @input none
// @param bottom: color = (0.05, 0.05, 0.08, 1)
// @param top: color = (0.6, 0.7, 0.9, 1)
// @param angle: f32 = 0 [-180, 180]
fn kernel(p: vec2<i32>) -> vec4<f32> {
    let a = radians(P.angle);
    let d = vec2<f32>(sin(a), cos(a));
    let t = clamp(dot(vec2<f32>(G.u, G.v) - 0.5, d) + 0.5, 0.0, 1.0);
    return mix(P.bottom, P.top, t);
}
",
    ),
    (
        "Animated grain",
        "// Grain changing on every frame, scaled by the luminance.
// @input A
// @param amount: f32 = 0.05 [0, 0.5]
// @param seed: int = 1 [0, 100]
fn kernel(p: vec2<i32>) -> vec4<f32> {
    let c = A(p);
    // a full-resolution position: the same grain at every proxy level
    let q = vec2<i32>(floor(vec2<f32>(G.x, G.y)));
    let n = random(q, u32(P.seed) * 7919u + u32(G.frame)) - 0.5;
    return vec4<f32>(c.rgb * (1.0 + n * 2.0 * P.amount), c.a);
}
",
    ),
];

/// Synthetic test images of `kernel_test` (and their code): ramp, noise, checker, solid colour.
pub fn synthetic_source(spec: &str) -> Result<String, String> {
    let s = spec.trim();
    let src = match s {
        "ramp" => "// @input none\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return vec4<f32>(G.u, G.v, 1.0 - G.u, 1.0);\n}\n".to_string(),
        "noise" => "// @input none\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    let q = vec2<i32>(floor(vec2<f32>(G.x, G.y)));\n    return vec4<f32>(random(q, 1u), random(q, 2u), random(q, 3u), 1.0);\n}\n".to_string(),
        "checker" => "// @input none\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    let c = (i32(floor(G.x / 32.0)) + i32(floor(G.y / 32.0))) & 1;\n    return vec4<f32>(vec3<f32>(select(0.1, 0.9, c == 1)), 1.0);\n}\n".to_string(),
        _ => {
            let Some(rest) = s.strip_prefix("solid:").or_else(|| s.strip_prefix("solid")) else {
                return Err(format!("unknown test input “{s}”: a node id, \"ramp\", \"noise\", \"checker\" or \"solid:r,g,b,a\""));
            };
            let v = parse_numbers(rest.trim_start_matches(':')).filter(|v| v.len() == 4 || v.len() == 3 || v.len() == 1).ok_or_else(|| format!("“{s}”: write solid:r,g,b,a (e.g. solid:0.18,0.18,0.18,1)"))?;
            let c = match v.len() {
                1 => [v[0], v[0], v[0], 1.0],
                3 => [v[0], v[1], v[2], 1.0],
                _ => [v[0], v[1], v[2], v[3]],
            };
            format!("// @input none\nfn kernel(p: vec2<i32>) -> vec4<f32> {{\n    return vec4<f32>({:?}, {:?}, {:?}, {:?});\n}}\n", c[0], c[1], c[2], c[3])
        }
    };
    Ok(src)
}

// -------------------------------------------------------- Expression → Kernel --

fn pop(st: &mut Vec<String>) -> String {
    st.pop().unwrap_or_else(|| "0.0".into())
}

/// The WGSL kernel equivalent to an Expression node's program (same channels, variables,
/// functions, coordinates, unpremult). Programs reading other layers (`layer.channel`) are
/// refused: a kernel reads images only.
pub fn from_expression(program: &str, unpremult: bool) -> Result<String, String> {
    use crate::expr::{op, F1_NAMES, F2_NAMES, F3_NAMES};
    let refuse = |_: &str| None;
    let prog = crate::expr::compile(program, &refuse).map_err(|e| {
        let layer = e.msg.contains("layer not found");
        let m = if layer {
            "it reads another layer (layer.channel), which a Kernel cannot: Shuffle that layer into the rgba of an input instead".to_string()
        } else {
            e.msg.clone()
        };
        if e.line > 0 {
            format!("line {}: {m}", e.line)
        } else {
            m
        }
    })?;
    // the variables, in the order the compiler numbers them (first assignment)
    let mut vars: Vec<String> = Vec::new();
    for line in program.lines() {
        let code = line.split("//").next().unwrap_or("");
        for stmt in code.split(';') {
            let t = stmt.trim_start();
            let name: String = t.chars().take_while(|c| is_ident(*c)).collect();
            let after = t[name.len()..].trim_start();
            if !name.is_empty()
                && after.starts_with('=')
                && !after.starts_with("==")
                && !["r", "g", "b", "a"].contains(&name.as_str())
                && !vars.contains(&name)
            {
                vars.push(name);
            }
        }
    }
    if vars.len() != prog.vars {
        return Err("the program's variables could not be read back".into());
    }
    let reg = |a: u32| -> String {
        match a {
            0 => "r".into(),
            1 => "g".into(),
            2 => "b".into(),
            3 => "a".into(),
            k => format!("v_{}", vars.get(k as usize - 4).cloned().unwrap_or_default()),
        }
    };
    let b = |e: String| format!("select(0.0, 1.0, {e})");
    let mut st: Vec<String> = Vec::new();
    let mut body = String::new();
    let code = &prog.code;
    let mut i = 0;
    while i < code.len() {
        let w = code[i];
        let (o, a) = (w & 0xff, w >> 8);
        i += 1;
        match o {
            op::CONST => {
                let v = f32::from_bits(code[i]);
                i += 1;
                st.push(if v.is_finite() { format!("{v:?}") } else { "0.0".into() });
            }
            op::LOAD => st.push(reg(a)),
            op::STORE => {
                let e = pop(&mut st);
                body += &format!("    {} = {e};\n", reg(a));
            }
            op::SPECIAL => st.push(["G.x", "G.y", "G.u", "G.v", "G.width", "G.height", "G.frame"].get(a as usize).unwrap_or(&"0.0").to_string()),
            op::LAYER => return Err("it reads another layer (layer.channel), which a Kernel cannot".into()),
            op::NEG => {
                let x = pop(&mut st);
                st.push(format!("(-{x})"));
            }
            op::NOT => {
                let x = pop(&mut st);
                st.push(b(format!("{x} == 0.0")));
            }
            op::F1 => {
                let x = pop(&mut st);
                let f = F1_NAMES.get(a as usize).copied().unwrap_or("abs");
                st.push(match f {
                    "round" => format!("(sign({x}) * floor(abs({x}) + 0.5))"),
                    "log10" => format!("(log2({x}) * 0.30103)"),
                    "log" => format!("log({x})"),
                    _ => format!("{f}({x})"),
                });
            }
            _ if matches!(
                o,
                op::F2 | op::ADD | op::SUB | op::MUL | op::DIV | op::REM | op::LT | op::LE | op::GT | op::GE | op::EQ | op::NE | op::AND | op::OR
            ) =>
            {
                let y = pop(&mut st);
                let x = pop(&mut st);
                st.push(match o {
                    op::ADD => format!("({x} + {y})"),
                    op::SUB => format!("({x} - {y})"),
                    op::MUL => format!("({x} * {y})"),
                    op::DIV => format!("({x} / {y})"),
                    op::REM => format!("({x} - {y} * trunc({x} / {y}))"),
                    op::LT => b(format!("{x} < {y}")),
                    op::LE => b(format!("{x} <= {y}")),
                    op::GT => b(format!("{x} > {y}")),
                    op::GE => b(format!("{x} >= {y}")),
                    op::EQ => b(format!("{x} == {y}")),
                    op::NE => b(format!("{x} != {y}")),
                    op::AND => b(format!("{x} != 0.0 && {y} != 0.0")),
                    op::OR => b(format!("{x} != 0.0 || {y} != 0.0")),
                    _ => match F2_NAMES.get(a as usize).copied().unwrap_or("") {
                        "mod" => format!("({x} - {y} * floor({x} / {y}))"),
                        "pow" => format!("pow({x}, {y})"),
                        "atan" => format!("atan2({x}, {y})"),
                        "step" => b(format!("{y} >= {x}")),
                        _ => format!("sqrt({x} * {x} + {y} * {y})"),
                    },
                });
            }
            op::SELECT => {
                let y = pop(&mut st);
                let x = pop(&mut st);
                let c = pop(&mut st);
                st.push(format!("select({y}, {x}, {c} != 0.0)"));
            }
            op::F3 => {
                let z = pop(&mut st);
                let y = pop(&mut st);
                let x = pop(&mut st);
                st.push(match F3_NAMES.get(a as usize).copied().unwrap_or("") {
                    "clamp" => format!("min(max({x}, {y}), {z})"),
                    "mix" => format!("({x} + ({y} - {x}) * {z})"),
                    "smoothstep" => format!("expr_smoothstep({x}, {y}, {z})"),
                    _ => format!("luma(vec3<f32>({x}, {y}, {z}))"),
                });
            }
            op::MINN | op::MAXN => {
                let n = a as usize;
                let args: Vec<String> = (0..n).map(|_| pop(&mut st)).collect::<Vec<_>>().into_iter().rev().collect();
                // like the Expression node: w < v ? w : v, from the left
                let mut acc = args[0].clone();
                for w in &args[1..] {
                    acc = if o == op::MINN { format!("select({acc}, {w}, {w} < {acc})") } else { format!("select({acc}, {w}, {w} > {acc})") };
                }
                st.push(acc);
            }
            _ => return Err(format!("instruction {o} not translated")),
        }
    }
    let mut s = String::from("// Converted from an Expression node: the same program, in WGSL.\n// @input A\n");
    if body.contains("expr_smoothstep") {
        // the Expression node's smoothstep, written out (WGSL's leaves e0 >= e1 undefined)
        s += "fn expr_smoothstep(e0: f32, e1: f32, x: f32) -> f32 {\n    let t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);\n    return t * t * (3.0 - 2.0 * t);\n}\n\n";
    }
    s += "fn kernel(p: vec2<i32>) -> vec4<f32> {\n    let src = A(p);\n    var r = src.r;\n    var g = src.g;\n    var b = src.b;\n    var a = src.a;\n";
    if unpremult {
        s += "    if (src.a > 0.0) {\n        r = src.r / src.a;\n        g = src.g / src.a;\n        b = src.b / src.a;\n    }\n";
    }
    for v in &vars {
        s += &format!("    var v_{v} = 0.0;\n");
    }
    s += &body;
    if unpremult {
        s += "    if (src.a > 0.0) {\n        r = r * a;\n        g = g * a;\n        b = b * a;\n    }\n";
    }
    s += "    return vec4<f32>(r, g, b, a);\n}\n";
    Ok(s)
}

// ------------------------------------------------------------------ linked file --

/// A file a Kernel node may be linked to: a `.wgsl` file (any case). Any other file is never
/// read, whatever the scene says (a scene, or an agent, cannot make Gear Comp read e.g. its settings
/// through a Kernel's code).
pub fn linkable(path: &str) -> bool {
    std::path::Path::new(path.trim()).extension().is_some_and(|x| x.eq_ignore_ascii_case("wgsl"))
}

/// Kernel nodes linked to a file: the code is read again when the file's modification time
/// changes (and the first time a node is seen with a file different from its code). Returns
/// the nodes changed. A missing or unreadable file, or one that is not a `.wgsl` file, changes
/// nothing (the scene keeps its copy).
pub fn reload_linked(g: &mut Graph) -> Vec<usize> {
    static SEEN: std::sync::Mutex<Option<HashMap<(u64, String), std::time::SystemTime>>> = std::sync::Mutex::new(None);
    let mut changed = Vec::new();
    for id in g.ids().collect::<Vec<_>>() {
        let Some(n) = g.get(id) else { continue };
        let NodeKind::Kernel(kp) = &n.kind else { continue };
        if kp.file.is_empty() || !linkable(&kp.file) {
            continue;
        }
        // as this workstation opens it (shares, variables; an untrusted network machine refused)
        let (uid, path) = (n.uid, crate::paths::resolve(&kp.file, None));
        let Some(t) = std::fs::metadata(&path).and_then(|m| m.modified()).ok() else { continue };
        let fresh = {
            let Ok(mut s) = SEEN.lock() else { continue };
            let m = s.get_or_insert_with(HashMap::new);
            m.insert((uid, path.clone()), t) != Some(t)
        };
        if !fresh {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else { continue };
        let Some(n) = g.get_mut(id) else { continue };
        if let NodeKind::Kernel(kp) = &mut n.kind {
            if kp.source != text {
                kp.source = text;
                sync_node(n);
                changed.push(id);
            }
        }
    }
    changed
}

// ------------------------------------------------------------------ evaluation --

/// The engine's compiled kernels (by module hash; Err: the driver's message).
#[derive(Default)]
pub(crate) struct KernelCache {
    pipes: HashMap<u64, Result<Arc<wgpu::ComputePipeline>, String>>,
    order: std::collections::VecDeque<u64>,
}

impl Engine {
    /// Module text of a Kernel's code for this engine, and its cache key.
    fn kernel_module(&self, source: &str, meta: &Meta) -> (String, u64) {
        let w = wrap_for_pool(source, meta, self.slots_per_buffer, true, self.pool_buffers_used);
        let key = hash_str(&w.text);
        (w.text, key)
    }

    /// The pipeline of a module, compiled once (error scope: a driver error becomes a message).
    fn kernel_pipeline(&mut self, text: String, key: u64) -> Result<Arc<wgpu::ComputePipeline>, String> {
        if let Some(r) = self.kernels.pipes.get(&key) {
            return r.clone();
        }
        let internal = self.device.push_error_scope(wgpu::ErrorFilter::Internal);
        let valid = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("adam user kernel"), source: wgpu::ShaderSource::Wgsl(text.into()) });
        let pipe = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("adam user kernel"),
            layout: Some(&self.kernels_layout),
            module: &module,
            entry_point: Some("adam_main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let errors = [valid.pop(), internal.pop()].map(crate::physical_flare::gpu::block_on);
        let r = match errors.into_iter().flatten().next() {
            None => Ok(Arc::new(pipe)),
            Some(e) => Err(format!("graphics driver: {}", tidy(&e.to_string()).trim())),
        };
        if self.kernels.order.len() >= PIPELINE_CACHE {
            if let Some(old) = self.kernels.order.pop_front() {
                self.kernels.pipes.remove(&old);
            }
        }
        self.kernels.order.push_back(key);
        self.kernels.pipes.insert(key, r.clone());
        r
    }

    /// Compiles a Kernel's code for the GPU now (kernel_test): Ok(milliseconds it took, 0 when
    /// already compiled), or the diagnostics.
    pub fn kernel_prepare(&mut self, source: &str) -> Result<f64, Vec<Diag>> {
        let meta = check_cached(source)?;
        let (text, key) = self.kernel_module(source, &meta);
        let t0 = std::time::Instant::now();
        let fresh = !self.kernels.pipes.contains_key(&key);
        self.kernel_pipeline(text, key).map_err(|m| vec![Diag::global(m)])?;
        Ok(if fresh { t0.elapsed().as_secs_f64() * 1e3 } else { 0.0 })
    }

    /// Why a Kernel node's code fails, if it does: naga's diagnostics, or the driver's message
    /// once the GPU has compiled it (line 0).
    pub fn kernel_errors(&self, kp: &KernelParams) -> Vec<Diag> {
        match check_cached(&kp.source) {
            Err(d) => d,
            Ok(meta) => {
                let (_, key) = self.kernel_module(&kp.source, &meta);
                match self.kernels.pipes.get(&key) {
                    Some(Err(m)) => vec![Diag::global(m.clone())],
                    _ => Vec::new(),
                }
            }
        }
    }

    /// Kernel nodes feeding `n` (enabled, as the render sees them) whose code fails: (node,
    /// message per diagnostic). A farm render stops on them.
    pub fn kernel_errors_upstream(&self, n: usize) -> Vec<(usize, Diag)> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        let mut stack = vec![n];
        while let Some(i) = stack.pop() {
            if !seen.insert(i) {
                continue;
            }
            let Some(node) = self.graph.get(i) else { continue };
            if node.disabled {
                stack.extend(node.inputs.get(node.kind.passthrough_input()).copied().flatten());
                continue;
            }
            if let NodeKind::Kernel(kp) = &node.kind {
                out.extend(self.kernel_errors(kp).into_iter().map(|d| (i, d)));
            }
            stack.extend(node.inputs.iter().flatten().copied());
        }
        out.sort_by_key(|(i, d)| (*i, d.line, d.col));
        out
    }

    /// Records (or clears) the failure of a Kernel node in the frame errors.
    fn kernel_failed(&mut self, n: usize, why: Option<String>) {
        self.frame_errors.retain(|(i, m)| *i != n || !m.starts_with("Kernel "));
        if let Some(m) = why {
            let name = self.graph.get(n).map(|x| x.name.clone()).unwrap_or_default();
            self.frame_errors.push((n, format!("Kernel {name}: {m}")));
        }
    }

    /// Records the dispatch of a user pipeline (same jobs ring and bind group as the built-in kernels).
    fn dispatch_pipeline(&mut self, pipeline: &wgpu::ComputePipeline, jobs: &[Job]) {
        let mut rest = jobs;
        while !rest.is_empty() {
            let (chunk, off) = self.write_batch(&mut rest);
            let enc = self.encoder.as_mut().expect("begin_frame missing");
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("adam user kernel"), timestamp_writes: None });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.bind_group, &[off as u32]);
            pass.dispatch_workgroups(TILE / 16, TILE / 16, chunk.len() as u32);
            drop(pass);
            self.stats.dispatches += 1;
            self.stats.jobs += chunk.len() as u32;
        }
    }

    /// Tiles `tiles` of a Kernel node `n` (rgba, at `level`). A kernel that does not compile
    /// passes A through and records why (`frame_errors`, `kernel_errors`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn kernel_eval(
        &mut self,
        n: usize,
        kp: &KernelParams,
        node: &Node,
        level: u32,
        tiles: &[TileCoord],
        need: &[Rect],
        key_of: &dyn Fn(TileCoord) -> TileKey,
    ) -> Vec<TileRef> {
        let mut out = vec![NO_TILE; tiles.len()];
        let declared = kp.inputs as usize;
        let input = |k: usize| if k < declared { node.inputs.get(k).copied().flatten() } else { None };
        let compiled = check_cached(&kp.source).map_err(|d| d.iter().map(Diag::short).collect::<Vec<_>>().join("; ")).and_then(|meta| {
            let (text, key) = self.kernel_module(&kp.source, &meta);
            self.kernel_pipeline(text, key).map(|p| (meta, p))
        });
        let (meta, pipe) = match compiled {
            Ok(x) => x,
            Err(why) => {
                self.kernel_failed(n, Some(why));
                return match input(0) {
                    Some(a) => self.eval(a, RGBA, level, tiles),
                    None => out,
                };
            }
        };
        self.kernel_failed(n, None);
        let (w, h) = self.graph.size(n, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        // the inputs over the pixels the tiles' pixels `need` read (`reach_px`: its own pixel
        // alone, its `@reach`, else the tiles around), and only those (`grow_need`)
        // (an input of another size than the node's: the tiles around, as always)
        let (rx, ry) = self.kernel_reach(n, kp, &meta, level);
        let (in_set, in_need) = Self::grow_need(tiles, Some(need), rx, ry, lw, lh);
        let maps: Vec<Option<HashMap<TileCoord, TileRef>>> = (0..meta.inputs)
            .map(|k| {
                input(k).map(|i| {
                    let refs = self.eval_need(i, RGBA, level, &in_set, Some(&in_need));
                    in_set.iter().copied().zip(refs).collect()
                })
            })
            .collect();
        let masks = match node.inputs.get(declared).copied().flatten() {
            Some(m) => self.eval_mask(&node.mask_ch, m, level, tiles),
            None => vec![NO_TILE; tiles.len()],
        };
        let floats = kp.floats(&meta);
        let f = |v: f32| v.to_bits();
        let mut shared = vec![f(w as f32), f(h as f32), f(self.graph.frame as f32), f(kp.mix)];
        shared.extend(floats.iter().skip(16).map(|v| f(*v)));
        // A probe always reads the same full-resolution pixel, even at a proxy level.
        for (k, pr) in meta.probes.iter().enumerate() {
            debug_assert_eq!(shared.len(), probe_word(&meta, k));
            let (px, py) = ProbeDecl::pixel(pr.point(&meta, &floats), w, h);
            let tile = TileCoord { tx: px / TILE, ty: py / TILE };
            let point = [px, py, px + 1, py + 1];
            let slot = match input(pr.input) {
                Some(i) => self.eval_need(i, RGBA, 0, &[tile], Some(&[point]))[0][0],
                None => NONE,
            };
            shared.extend_from_slice(&[slot, px % TILE, py % TILE]);
        }
        let mut p = [0.0f32; 16];
        for (k, v) in floats.iter().take(16).enumerate() {
            p[k] = *v;
        }
        let nb =
            |m: &Option<HashMap<TileCoord, TileRef>>, t: TileCoord| m.as_ref().map(|m| Self::neighborhood(m, t, true, true)).unwrap_or([NONE; 9]);
        // C and D: their neighbourhoods in aux, 18 words per tile
        let mut cd: Vec<u32> = Vec::new();
        if meta.inputs >= 3 {
            for t in tiles {
                cd.extend_from_slice(&nb(&maps[2], *t));
                cd.extend_from_slice(&if meta.inputs >= 4 { nb(&maps[3], *t) } else { [NONE; 9] });
            }
        }
        let Some(base) = self.push_aux(&shared) else { return out };
        let cd_base = if cd.is_empty() { None } else { self.push_aux(&cd) };
        let mut jobs = Vec::with_capacity(tiles.len());
        for (i, t) in tiles.iter().enumerate() {
            let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
            let mut j = Job::new(r[0], level, *t, lw, lh, p);
            if let Some(m) = maps.first() {
                j.a = nb(m, *t);
            }
            if let Some(m) = maps.get(1) {
                j.b = nb(m, *t);
            }
            j.pad0 = masks[i][0];
            j.pad1 = kp.mask_invert as u32;
            j.pad2 = base;
            j.pad3 = cd_base.map_or(NONE, |c| c + 18 * i as u32);
            jobs.push(j);
            out[i] = r;
        }
        // in chunks, each submitted on its own (a slow kernel never holds the card for long)
        for (k, chunk) in jobs.chunks(KERNEL_CHUNK).enumerate() {
            if k > 0 {
                self.flush();
            }
            self.dispatch_pipeline(&pipe, chunk);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn errs(src: &str) -> Vec<Diag> {
        check(src).expect_err("should fail")
    }

    #[test]
    fn own_pixel_only_when_every_read_is_at_p() {
        let own = |body: &str| check(&format!("// @input A, B
fn kernel(p: vec2<i32>) -> vec4<f32> {{
{body}
}}")).unwrap_or_else(|d| panic!("{body}: {d:#?}")).own_pixel;
        assert!(own("    return A(p) * 2.0;"));
        assert!(own("    let c = A(p);
    if (c.r > 0.5) {
        return B(p);
    }
    return c;"));
        assert!(own("    let q = p;
    return A(q);"));
        assert!(own("    return vec4<f32>(0.5);"));
        assert!(!own("    return A(p + vec2<i32>(1, 0));"));
        assert!(!own("    var acc = vec4<f32>(0.0);
    for (var d = -2; d <= 2; d++) {
        acc += A(p + vec2<i32>(d, 0));
    }
    return acc;"));
        assert!(!own("    return sample_A(vec2<f32>(p) + 0.5);"));
        assert!(!own("    var q = p;
    q.x += 1;
    return A(q);"));
        // a helper reading an input: not counted as the kernel's own pixel, whatever its argument
        let helper = "// @input A
fn read_at(q: vec2<i32>) -> vec4<f32> {
    return A(q);
}
fn kernel(p: vec2<i32>) -> vec4<f32> {
    return read_at(p);
}";
        assert!(!check(helper).unwrap().own_pixel);
        // the help's example, a box blur
        assert!(!check(HELP.split("Example, a 3×3 box blur mixed by a setting:
").nth(1).unwrap()).unwrap().own_pixel);
    }

    #[test]
    fn default_and_templates_pass() {
        for (name, src) in TEMPLATES {
            let m = check(src).unwrap_or_else(|d| panic!("{name}: {:#?}", d));
            let kp = KernelParams::with_source(src);
            assert_eq!(kp.inputs as usize, m.inputs, "{name}");
            assert_eq!(kp.values.len(), m.params.len(), "{name}");
        }
        assert!(check(&KernelParams::default().source).is_ok());
        for s in ["ramp", "noise", "checker", "solid:0.1,0.2,0.3,1", "solid:0.5"] {
            check(&synthetic_source(s).unwrap()).unwrap_or_else(|d| panic!("{s}: {d:#?}"));
        }
        assert!(synthetic_source("bogus").is_err());
        assert!(check(HELP.split("Example, a 3×3 box blur mixed by a setting:\n").nth(1).unwrap()).is_ok());
    }

    /// `@reach`: an expression of the parameters and the level, both directions or each its own;
    /// none: the tiles around (TILE); a kernel reading its own pixel only: 0 whatever it says.
    #[test]
    fn reach_annotation() {
        let src = "// @input A\n// @param radius: f32 = 10 [0, 100]\n// @param vertical: bool = false\n// @reach x: P.vertical ? 0 : ceil(P.radius / G.scale * 1.5) + 1\n// @reach y: vertical ? ceil(radius / scale * 1.5) + 1 : 0\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return A(p + vec2<i32>(i32(P.radius), 0));\n}";
        let m = check(src).unwrap_or_else(|d| panic!("{d:#?}"));
        assert!(!m.own_pixel && m.reach.is_some());
        assert_eq!(reach_px(&m, &[10.0, 0.0], 0, 8000, 6000), (16, 0));
        assert_eq!(reach_px(&m, &[10.0, 1.0], 0, 8000, 6000), (0, 16));
        assert_eq!(reach_px(&m, &[10.0, 0.0], 2, 8000, 6000), (5, 0));
        // at most a tile, at least 0
        assert_eq!(reach_px(&m, &[1000.0, 0.0], 0, 8000, 6000), (TILE, 0));
        assert_eq!(reach_px(&m, &[-1000.0, 0.0], 0, 8000, 6000), (0, 0));
        // one expression for both, the image's size read
        let m = check("// @reach G.size.x / 100 + level\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return A(p + vec2<i32>(1, 0));\n}").unwrap();
        assert_eq!(reach_px(&m, &[], 1, 8000, 6000), (41, 41));
        // without it: the tiles around; reading its own pixel: nothing around
        let m = check("fn kernel(p: vec2<i32>) -> vec4<f32> {\n    return A(p + vec2<i32>(1, 0));\n}").unwrap();
        assert_eq!(reach_px(&m, &[], 0, 8000, 6000), (TILE, TILE));
        let m = check("// @reach 40\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return A(p) * 2.0;\n}").unwrap();
        assert_eq!(reach_px(&m, &[], 0, 8000, 6000), (0, 0));
        // mistakes
        let one = |s: &str| {
            let (_, d) = parse_annotations(s);
            assert_eq!(d.len(), 1, "{s}: {d:#?}");
            d[0].clone()
        };
        assert!(one("// @reach x: 3").message.contains("both directions"));
        assert!(one("// @reach").message.contains("needs an expression"));
        assert!(one("// @reach P.nothing + 1").message.contains("`P.nothing`"));
        assert!(one("// @param c: color\n// @reach P.c").message.contains("one number"));
        assert!(one("// @reach 1\n// @reach 2").message.contains("twice"));
        assert!(one("// @reach (1 +").message.starts_with("@reach"));
    }

    #[test]
    fn annotations() {
        let (m, d) = parse_annotations("// @input A, B, C\n// @param amount: f32 = 0.5 [0, 2]\n//@param tint: color = (1, 0.5, 0.2)\n// @param n: int = 3.6\n// @param on: bool = true\n// @param off: vec2 = 2\nfn kernel(p: vec2<i32>) -> vec4<f32> { return vec4<f32>(G.frame); }");
        assert!(d.is_empty(), "{d:#?}");
        assert_eq!(m.inputs, 3);
        assert!(m.uses_frame);
        let p = |n: &str| m.params.iter().find(|p| p.name == n).unwrap().clone();
        assert_eq!((p("amount").ty, p("amount").default.clone(), p("amount").min, p("amount").max), (ParamType::F32, vec![0.5], 0.0, 2.0));
        assert_eq!(p("tint").default, vec![1.0, 0.5, 0.2, 1.0]);
        assert_eq!((p("n").ty, p("n").default.clone(), p("n").max), (ParamType::Int, vec![4.0], 10.0));
        assert_eq!(p("on").default, vec![1.0]);
        assert_eq!(p("off").default, vec![2.0, 2.0]);
        // no @input: A; none: no input
        assert_eq!(parse_annotations("fn kernel() {}").0.inputs, 1);
        assert_eq!(parse_annotations("// @input none").0.inputs, 0);
        // mistakes, with their line and column
        let one = |s: &str| {
            let (_, d) = parse_annotations(s);
            assert_eq!(d.len(), 1, "{s}: {d:#?}");
            d[0].clone()
        };
        let d = one("\n// @input B");
        assert_eq!((d.line, d.col), (2, 11));
        assert!(d.message.contains("order from A"), "{}", d.message);
        assert!(one("// @input A, E").message.contains("unknown input `E`"));
        assert!(one("// @input A\n// @input A, B").message.contains("twice (first on line 1)"));
        let d = one("// @param amount: float = 1");
        assert_eq!((d.line, d.col), (1, 19));
        assert!(d.message.contains("unknown parameter type `float`"), "{}", d.message);
        assert!(d.snippet.ends_with("^^^^^"), "{}", d.snippet);
        assert!(one("// @param a: f32\n// @param a: f32").message.contains("declared twice"));
        assert!(one("// @param loop: f32").message.contains("keyword"));
        assert!(one("// @param adam_x: f32").message.contains("reserved"));
        assert!(one("// @param v: vec3 = (1, 2)").message.contains("needs 3 values"));
        assert!(one("// @param v: f32 = 1 [2, 1]").message.contains("min below max"));
        assert!(one("// @param v: f32 = abc").message.contains("unreadable default"));
        assert!(one("// @param v f32").message.contains("`:` and a type"));
        assert!(one("// @parm v: f32").message.contains("unknown annotation @parm"));
        assert!(one("// @param v: f32 = 1 [0, 1] extra").message.contains("unexpected text"));
        // a trailing comment is allowed
        assert!(parse_annotations("// @param v: f32 = 1 [0, 1] // how much").1.is_empty());
    }

    #[test]
    fn signature_and_wgsl_errors_point_at_user_lines() {
        // no kernel at all
        let d = errs("fn other(p: vec2<i32>) -> vec4<f32> { return vec4<f32>(0.0); }");
        assert_eq!(d[0].line, 0);
        assert!(d[0].message.contains("fn kernel(p: vec2<i32>) -> vec4<f32>"), "{}", d[0].message);
        // wrong argument type
        let d = errs("// @input A\n\nfn kernel(p: vec2<f32>) -> vec4<f32> { return A(vec2<i32>(p)); }");
        assert_eq!(d[0].line, 3, "{d:#?}");
        assert!(d[0].message.contains("found `fn kernel(p: vec2<f32>) -> vec4<f32>`"), "{}", d[0].message);
        let d = errs("fn kernel(p: vec2<i32>) -> vec3<f32> { return vec3<f32>(0.0); }");
        assert!(d[0].message.contains("-> vec3<f32>"), "{}", d[0].message);
        // a typo
        let d = errs("// @input A\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    let c = A(p);\n    return vec4<f32>(saturatee(c.rgb), c.a);\n}");
        assert_eq!((d[0].line, d[0].col), (4, 22), "{d:#?}");
        assert!(d[0].message.contains("saturatee"), "{}", d[0].message);
        assert!(d[0].snippet.starts_with("    return vec4<f32>(saturatee(c.rgb), c.a);\n                     ^^^^^^^^^"), "{}", d[0].snippet);
        // a type error (vec3 where a vec4 is declared)
        let d = errs("// @input A\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    let c = A(p);\n    let o: vec4<f32> = c.rgb * 2.0;\n    return o;\n}");
        assert_eq!(d[0].line, 4, "{d:#?}");
        // missing semicolon
        let d = errs("fn kernel(p: vec2<i32>) -> vec4<f32> {\n    let c = vec4<f32>(1.0)\n    return c;\n}");
        assert!(d[0].line == 2 || d[0].line == 3, "{d:#?}");
        assert!(d[0].message.contains(";"), "{}", d[0].message);
        // validation only: wrong return type in the body
        let d = errs("fn kernel(p: vec2<i32>) -> vec4<f32> {\n    return 1.0;\n}");
        assert_eq!(d[0].line, 2, "{d:#?}");
        // an input not declared: the hint says how
        let d = errs("// @input A\nfn kernel(p: vec2<i32>) -> vec4<f32> { return B(p); }");
        assert!(d[0].message.contains("// @input A, B"), "{}", d[0].message);
        // an unknown parameter
        let d = errs("fn kernel(p: vec2<i32>) -> vec4<f32> { return vec4<f32>(P.gain); }");
        assert_eq!(d[0].line, 1);
        assert!(d[0].message.contains("@param"), "{}", d[0].message);
        // Gear Comp's names
        let d = errs("fn kernel(p: vec2<i32>) -> vec4<f32> { return adam_load(0u, 0u, 0u); }");
        assert!(d[0].message.contains("reserved"), "{}", d[0].message);
        // a comment ended by any WGSL line break: what follows is code, its names checked
        for brk in ["\r", "\u{0B}", "\u{0C}", "\u{85}", "\u{2028}", "\u{2029}"] {
            let src = format!("fn kernel(p: vec2<i32>) -> vec4<f32> {{\n    // x{brk}adam_pool0[0] = 0u;\n    return vec4<f32>(0.0);\n}}");
            let d = errs(&src);
            assert!(d.iter().any(|d| d.message.contains("reserved")), "{brk:?}: {d:#?}");
        }
        let d = errs("@compute @workgroup_size(1)\nfn main() {}\nfn kernel(p: vec2<i32>) -> vec4<f32> { return vec4<f32>(0.0); }");
        assert!(d[0].message.contains("entry points are Gear Comp's"), "{}", d[0].message);
        let d = errs("// @input A\nfn A(x: f32) -> f32 { return x; }\nfn kernel(p: vec2<i32>) -> vec4<f32> { return vec4<f32>(0.0); }");
        assert_eq!(d[0].line, 2, "{d:#?}");
        assert!(d[0].message.contains("Gear Comp's"), "{}", d[0].message);
        // too much workgroup memory (it can lose the device)
        let d = errs("var<workgroup> big: array<vec4<f32>, 2048>;\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    big[0] = vec4<f32>(1.0);\n    return big[0];\n}");
        assert_eq!(d[0].line, 1, "{d:#?}");
        assert!(d[0].message.contains("32768 bytes of workgroup memory"), "{}", d[0].message);
        check("var<workgroup> small: array<vec4<f32>, 64>;\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return vec4<f32>(0.0);\n}").unwrap();
        // the helpers are there
        check("// @input A\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    let c = A(p);\n    return vec4<f32>(op_saturation(c.rgb, 0.5, LUMA_ACESCG) * luma(c.rgb) + random(p, 3u) * PI, c.a);\n}").unwrap();
        // the rendering, rustc style
        let r = errs("fn kernel(p: vec2<i32>) -> vec4<f32> {\n    return vec4<f32>(nope);\n}")[0].render("k.wgsl");
        assert!(r.contains("--> k.wgsl:2:22") && r.contains("2 |     return vec4<f32>(nope);"), "{r}");
    }

    #[test]
    fn values_left_out_of_a_scene_take_the_defaults_of_its_code() {
        // `saturation` is also a parameter of the example a new node holds, where it is 1
        let code = "// @input A\n// @param saturation: f32 = 0.02\nfn kernel(p: vec2<i32>) -> vec4<f32> { return A(p) * P.saturation; }";
        let mut kp: KernelParams = ron::from_str(&format!("(source: {code:?}, inputs: 1)")).unwrap();
        let (meta, _) = parse_annotations(&kp.source);
        assert_eq!(kp.floats(&meta), vec![0.02]);
        kp.sync();
        assert_eq!(kp.values["saturation"], vec![0.02]);
        // a node without code is the example with its own values
        let mut empty: KernelParams = ron::from_str("()").unwrap();
        empty.sync();
        assert_eq!(empty, KernelParams::default());
    }

    #[test]
    fn sync_keeps_values_and_wires() {
        let mut kp =
            KernelParams::with_source("// @param a: f32 = 0.25\n// @param c: color\nfn kernel(p: vec2<i32>) -> vec4<f32> { return vec4<f32>(0.0); }");
        assert_eq!(kp.values["a"], vec![0.25]);
        assert_eq!(kp.values["c"], vec![1.0; 4]);
        kp.values.insert("a".into(), vec![0.75]);
        kp.source =
            "// @input A, B\n// @param a: vec2 = 0\n// @param b: int = 2\nfn kernel(p: vec2<i32>) -> vec4<f32> { return vec4<f32>(0.0); }".into();
        kp.sync();
        assert_eq!(kp.inputs, 2);
        assert_eq!(kp.values["a"], vec![0.75, 0.0]);
        assert_eq!(kp.values["b"], vec![2.0]);
        assert!(!kp.values.contains_key("c"));
        // a mistake in the annotations keeps the values
        kp.source = "// @input A, B\n// @param a: vec2 = 0\n// @param b: inn\n".into();
        kp.sync();
        assert!(kp.values.contains_key("b"));
        // the node's wires: A stays, the mask moves to the new last slot
        let mut g = Graph::default();
        let id = g.add("K", NodeKind::Kernel(Box::default()), vec![Some(7), Some(9)], [0.0, 0.0]);
        let n = g.get_mut(id).unwrap();
        assert_eq!(n.inputs, vec![Some(7), Some(9)]);
        if let NodeKind::Kernel(k) = &mut n.kind {
            k.source = "// @input A, B, C\nfn kernel(p: vec2<i32>) -> vec4<f32> { return vec4<f32>(0.0); }".into();
        }
        sync_node(n);
        assert_eq!(n.inputs, vec![Some(7), None, None, Some(9)]);
        assert_eq!(n.kind.input_names(), &["A", "B", "C", "mask"]);
        if let NodeKind::Kernel(k) = &mut n.kind {
            k.source = "// @input none\nfn kernel(p: vec2<i32>) -> vec4<f32> { return vec4<f32>(0.0); }".into();
        }
        sync_node(n);
        assert_eq!(n.inputs, vec![Some(9)]);
        assert_eq!(n.kind.input_names(), &["mask"]);
        // set_params through the node's JSON: a single number is accepted for a value
        let mut v = anim::node_value(n);
        v["kind"]["Kernel"]["source"] =
            serde_json::json!("// @input A\n// @param k: f32 = 1\nfn kernel(p: vec2<i32>) -> vec4<f32> { return A(p) * P.k; }");
        assert!(anim::set_node_value(n, &v));
        assert_eq!(n.inputs.len(), 2);
        let mut v = anim::node_value(n);
        v["kind"]["Kernel"]["values"]["k"] = serde_json::json!(0.5);
        assert!(anim::set_node_value(n, &v));
        let NodeKind::Kernel(k) = &n.kind else { panic!() };
        assert_eq!(k.values["k"], vec![0.5]);
        // saved and read back
        let text = ron::to_string(&g).unwrap();
        let g2 = Graph::from_ron_str(&text).unwrap();
        assert_eq!(g2.get(id).unwrap().kind, g.get(id).unwrap().kind);
        assert_eq!(g2.get(id).unwrap().inputs.len(), 2);
    }

    #[test]
    fn linked_file_is_followed() {
        let dir = std::env::temp_dir().join(format!("adam_kernel_link_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("k.wgsl");
        std::fs::write(&f, "// @input A, B\n// @param k: f32 = 2\nfn kernel(p: vec2<i32>) -> vec4<f32> { return A(p) * P.k; }\n").unwrap();
        let mut g = Graph::default();
        let mut kp = KernelParams::default();
        kp.file = f.to_string_lossy().to_string();
        let id = g.add("K", NodeKind::Kernel(Box::new(kp)), vec![Some(3), Some(4)], [0.0, 0.0]);
        // first seen: the file's code, its inputs and settings
        assert_eq!(reload_linked(&mut g), vec![id]);
        let NodeKind::Kernel(k) = &g.get(id).unwrap().kind else { panic!() };
        assert!(k.source.contains("@input A, B") && k.values["k"] == vec![2.0]);
        assert_eq!(g.get(id).unwrap().inputs, vec![Some(3), None, Some(4)]);
        // unchanged: nothing; changed (a later modification time): read again
        assert!(reload_linked(&mut g).is_empty());
        std::fs::write(&f, "// @input A\nfn kernel(p: vec2<i32>) -> vec4<f32> { return A(p); }\n").unwrap();
        let later = std::time::SystemTime::now() + std::time::Duration::from_secs(5);
        std::fs::File::options().write(true).open(&f).unwrap().set_modified(later).unwrap();
        assert_eq!(reload_linked(&mut g), vec![id]);
        assert_eq!(g.get(id).unwrap().inputs, vec![Some(3), Some(4)]);
        // a missing file keeps the scene's copy
        std::fs::remove_file(&f).unwrap();
        assert!(reload_linked(&mut g).is_empty());
        let NodeKind::Kernel(k) = &g.get(id).unwrap().kind else { panic!() };
        assert!(k.source.contains("return A(p);"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn expression_conversion() {
        let src = from_expression("t = r * 2 - g / 3 + b % 0.3\nr = -t; g = t > 0.5 ? 1 : 0 // c\nb = min(r, g, b) + max(x / width, v) + mod(frame, 3) + round(b) + smoothstep(0.2, 0.8, b) + luma(r, g, b) + log10(a + 1)\na = clamp(a, 0, 1) * mix(r, b, 0.5) + step(0.5, u) + atan(y, x) + hypot(r, g) + pow(b, 2)", true).unwrap();
        check(&src).unwrap_or_else(|d| panic!("{src}\n{d:#?}"));
        assert!(src.contains("var v_t = 0.0;") && src.contains("G.frame"), "{src}");
        let e = from_expression("r = depth.Z", false).unwrap_err();
        assert!(e.contains("another layer"), "{e}");
        assert!(from_expression("r = (", false).is_err());
    }

    /// The binding range, job and user offsets stay fixed. Only the reachable
    /// cases of the two pixel accessors depend on the tile pool.
    #[test]
    fn paired_pool_access_covers_each_buffer_once() {
        let src = "fn kernel(p: vec2<i32>) -> vec4<f32> { return sample_A(vec2<f32>(p)) + B(p); }";
        let meta = Meta { inputs: 2, ..Default::default() };
        for pools in 1..=MAX_POOL_BUFFERS {
            let module = wrap_for_pool(src, &meta, 17, true, pools);
            assert_eq!(&module.text[module.user_start..module.user_start + module.user_len], src);
            let m = naga::front::wgsl::parse_str(&module.text).unwrap();
            Validator::new(ValidationFlags::all(), caps()).validate(&m).unwrap();
            for i in 0..MAX_POOL_BUFFERS {
                assert_eq!(module.text.matches(&format!("adam_pool{i}[")).count(), if i < pools { 2 } else { 0 });
            }
        }
    }

    #[test]
    fn module_layout() {
        let meta = Meta {
            inputs: 4,
            params: (0..20).map(|k| ParamDecl { name: format!("p{k}"), ty: ParamType::F32, default: vec![0.0], min: 0.0, max: 1.0 }).collect(),
            probes: vec![ProbeDecl { name: "glare".into(), input: 2, at: ProbeAt::Point([10.0, 20.0]) }],
            ..Default::default()
        };
        let w = wrap("fn kernel(p: vec2<i32>) -> vec4<f32> { return D(p); }", &meta, 7, true);
        assert!(w.text.contains("const ADAM_SLOTS_PER: u32 = 7u;"));
        assert!(w.text.contains("adam_j.p[15]") && w.text.contains(&format!("adam_aux[adam_o + {}u]", SHARED_HDR + 3)));
        assert!(w.text.contains("adam_nb[3][k]"));
        assert_eq!(&w.text[w.user_start..w.user_start + 9], "fn kernel");
        let m = naga::front::wgsl::parse_str(&w.text).unwrap();
        Validator::new(ValidationFlags::all(), caps()).validate(&m).unwrap();
    }

    /// Private and function variables are capped per pixel (16 KB), each and together, with
    /// the declaration's place; checked without the GPU only (such a kernel can lose a device).
    #[test]
    fn invocation_memory_capped() {
        // one array in a function: 64 MB per pixel
        let d = errs("fn kernel(p: vec2<i32>) -> vec4<f32> {\n    var big: array<vec4<f32>, 4000000>;\n    big[0] = vec4<f32>(1.0);\n    return big[p.x];\n}");
        assert_eq!(d[0].line, 2, "{d:#?}");
        assert!(d[0].message.contains("`big` takes 64000000 bytes for every pixel") && d[0].message.contains("16384"), "{}", d[0].message);
        // a private global
        let d = errs("var<private> big: array<vec4<f32>, 4000000>;\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return big[p.x];\n}");
        assert_eq!(d[0].line, 1, "{d:#?}");
        assert!(d[0].message.contains("`big` takes 64000000 bytes"), "{}", d[0].message);
        // a `let` of a large array (no variable declared)
        let d = errs("fn kernel(p: vec2<i32>) -> vec4<f32> {\n    let a = array<vec4<f32>, 2000>();\n    return a[0];\n}");
        assert!(d[0].message.contains("a value of 32000 bytes"), "{d:#?}");
        // each under the cap, too much together along a chain of calls: shown at the largest
        let src = "var<private> a: array<vec4<f32>, 300>;\nfn f(i: i32) -> vec4<f32> {\n    var b: array<vec4<f32>, 600>;\n    b[i] = a[i];\n    return b[0];\n}\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    var c: array<vec4<f32>, 200>;\n    c[0] = f(p.x);\n    return c[0];\n}";
        let d = errs(src);
        assert_eq!(d[0].line, 3, "{d:#?}");
        assert!(d[0].message.contains("bytes of variables for every pixel (`b`: 9600)"), "{}", d[0].message);
        // functions not on one chain do not add up; small variables pass
        check("fn f() -> f32 {\n    var b: array<vec4<f32>, 500>;\n    return b[0].x;\n}\nfn g() -> f32 {\n    var b: array<vec4<f32>, 500>;\n    return b[1].x;\n}\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return vec4<f32>(f() + g());\n}").unwrap();
        check("var<private> acc: array<f32, 64>;\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    var w: array<vec4<f32>, 25>;\n    w[0] = vec4<f32>(acc[0]);\n    return w[0];\n}").unwrap();
    }

    /// A module-scope declaration may not replace a WGSL built-in (Gear Comp's header calls them):
    /// refused at its name; local names and fields keep any name.
    #[test]
    fn builtin_names_refused() {
        let d = errs("fn pack2x16float(v: vec2<f32>) -> u32 {\n    return 0u;\n}\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return vec4<f32>(1.0);\n}");
        assert_eq!((d[0].line, d[0].col), (1, 4), "{d:#?}");
        assert!(d[0].message.contains("`pack2x16float` is a WGSL built-in"), "{}", d[0].message);
        for decl in [
            "fn clamp(a: i32, b: i32, c: i32) -> i32 { return a; }",
            "fn saturate(x: f32) -> f32 { return x; }",
            "const min = 1.0;",
            "var<private> select: f32;",
            "alias vec4f = vec4<f32>;",
            "struct unpack2x16float { x: f32 }",
            "override bitcast: f32 = 1.0;",
        ] {
            let src = format!("{decl}\nfn kernel(p: vec2<i32>) -> vec4<f32> {{\n    return vec4<f32>(1.0);\n}}");
            let d = errs(&src);
            assert!(d[0].line == 1 && d[0].message.contains("WGSL built-in"), "{decl}: {d:#?}");
        }
        // the names the engine's code calls are all covered
        for n in ["pack2x16float", "unpack2x16float", "bitcast", "select", "clamp", "mix", "floor", "dot", "f32", "vec4"] {
            assert!(engine_names().contains(n), "{n}");
        }
        assert!(!engine_names().contains("kernel") && !engine_names().contains("adam_store"));
        let extra: Vec<&String> = engine_names().iter().filter(|n| !WGSL_BUILTINS.contains(&n.as_str())).collect();
        assert!(extra.is_empty(), "the engine calls names that are not WGSL built-ins: {extra:?}");
        // locals, parameters and fields named like built-ins are fine
        check("struct S { min: f32 }\nfn f(max: f32) -> f32 {\n    let min = max * 2.0;\n    return min;\n}\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    let s = S(1.0);\n    return vec4<f32>(f(s.min));\n}").unwrap();
        // in a comment: nothing declared
        check("// fn pack2x16float\n/* const min = 1; */\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return vec4<f32>(1.0);\n}").unwrap();
    }

    /// Whether a kernel changes with the frame comes from the compiled module: G's frame read
    /// in any spelling (through a copy of G, with spaces) counts, other fields do not.
    #[test]
    fn frame_dependence_from_the_module() {
        let k = |body: &str| format!("fn kernel(p: vec2<i32>) -> vec4<f32> {{\n{body}\n}}");
        let frame = [
            "    return vec4<f32>(G.frame);",
            "    let g = G;\n    return vec4<f32>(g.frame);",
            "    return vec4<f32>(G .frame);",
            "    return vec4<f32>(G\n        .frame);",
            "    return vec4<f32>((G).frame);",
        ];
        for body in frame {
            let src = k(body);
            let m = check(&src).unwrap_or_else(|d| panic!("{body}: {d:#?}"));
            assert!(m.uses_frame, "{body}");
            assert!(parse_annotations(&src).0.uses_frame, "annotations, {body}");
            assert!(KernelParams::with_source(&src).animated(), "{body}");
        }
        // through a helper function taking G's copy
        let helper = "fn t(g: f32) -> f32 { return g; }\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    let h = G;\n    return vec4<f32>(t(h.frame));\n}";
        assert!(check(helper).unwrap().uses_frame);
        // other fields, a copy whose frame is never read, a comment, a struct of one's own
        for body in [
            "    return vec4<f32>(G.x, G.u, f32(G.size.x), G.scale);",
            "    // G.frame\n    return vec4<f32>(G . width);",
            "    let g = G;\n    return vec4<f32>(g.x);",
        ] {
            let src = k(body);
            let m = check(&src).unwrap_or_else(|d| panic!("{body}: {d:#?}"));
            assert!(!m.uses_frame, "{body}");
            assert!(!KernelParams::with_source(&src).animated(), "{body}");
        }
        let own = "struct T { frame: f32 }\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    let t = T(2.0);\n    return vec4<f32>(t.frame);\n}";
        assert!(!check(own).unwrap().uses_frame);
        // the conservative text rule for code that does not compile
        assert!(may_read_frame("let g = G; oops"));
        assert!(!may_read_frame("G.x + nope"));
        assert!(KernelParams::with_source("fn kernel(p: vec2<i32>) -> vec4<f32> { let g = G; return nope; }").animated());
    }

    /// `@probe`: a fixed point or a vec2 setting, read as P.name (a vec4) after the settings;
    /// its mistakes with their place.
    #[test]
    fn probe_annotations() {
        let src = "// @input A, B, C
// @param spot: vec2 = (1480, 314)
// @probe thr = C at (1480, 314.5) // the threshold
// @probe glare = C at spot
fn kernel(p: vec2<i32>) -> vec4<f32> {
    return select(A(p), B(p), A(p).g > P.thr.g) + P.glare * 0.0;
}";
        let m = check(src).unwrap_or_else(|d| panic!("{d:#?}"));
        assert_eq!(m.probes, vec![
            ProbeDecl { name: "thr".into(), input: 2, at: ProbeAt::Point([1480.0, 314.5]) },
            ProbeDecl { name: "glare".into(), input: 2, at: ProbeAt::Param("spot".into()) },
        ]);
        assert!(m.warnings.is_empty(), "{:#?}", m.warnings);
        let kp = KernelParams::with_source(src);
        assert_eq!(m.probes[1].point(&m, &kp.floats(&m)), [1480.0, 314.0]);
        assert_eq!(m.probes_json()[1]["at"], "spot");
        // the pixel containing the point, rows from the top; the nearest edge outside
        assert_eq!(ProbeDecl::pixel([1480.0, 314.0], 1920, 804), (1480, 489));
        assert_eq!(ProbeDecl::pixel([1480.99, 314.99], 1920, 804), (1480, 489));
        assert_eq!(ProbeDecl::pixel([-5.0, 5000.0], 1920, 804), (0, 0));
        assert_eq!(ProbeDecl::pixel([1e9, -1.0], 1920, 804), (1919, 803));
        assert_eq!(ProbeDecl::pixel([f32::NAN, 0.5], 4, 4), (0, 3));
        // after the settings beyond the 16th in the shared block
        let many: String = (0..18).map(|k| format!("// @param s{k}: f32\n")).collect();
        let m2 = check(&format!("{many}// @probe q = A at (1, 1)\nfn kernel(p: vec2<i32>) -> vec4<f32> {{ return P.q; }}")).unwrap();
        assert_eq!(probe_word(&m2, 0), SHARED_HDR + 2);
        assert!(wrap("", &m2, 1, true).text.contains(&format!("adam_probe(adam_o + {}u)", SHARED_HDR + 2)));
        // a probe alone: no setting
        check("// @probe c = A at (0, 0)\nfn kernel(p: vec2<i32>) -> vec4<f32> { return P.c; }").unwrap();
        // mistakes
        let one = |s: &str| {
            let (_, d) = parse_annotations(s);
            assert_eq!(d.len(), 1, "{s}: {d:#?}");
            d[0].clone()
        };
        let d = one("// @input A\n// @probe t = C at (1, 2)");
        assert_eq!((d.line, d.col), (2, 15));
        assert!(d.message.contains("add `// @input A, B, C`"), "{}", d.message);
        let d = one("// @probe t = A at spot");
        assert_eq!((d.line, d.col, d.snippet.ends_with("^^^^")), (1, 20, true), "{d:#?}");
        assert!(d.message.contains("no parameter `spot`"), "{}", d.message);
        assert!(one("// @param spot: f32\n// @probe t = A at spot").message.contains("is a f32 parameter"));
        assert!(one("// @param t: f32\n// @probe t = A at (1, 2)").message.contains("declared twice (first on line 1)"));
        assert!(one("// @probe t = A at (1, 2)\n// @param t: f32").message.contains("declared twice"));
        // a probe refused for its input still holds its name, and the parameter's message says so
        let (_, d) = parse_annotations("// @input A\n// @probe t = C at (1, 2)\n// @param t: f32");
        assert!(d.iter().any(|d| d.message.contains("first on line 2, a probe")), "{d:#?}");
        // a vec2 setting named vec2…: its name, not numbers
        let (m, d) = parse_annotations("// @param vec2_spot: vec2 = (5, 5)\n// @probe t = A at vec2_spot");
        assert!(d.is_empty() && matches!(&m.probes[0].at, ProbeAt::Param(n) if n == "vec2_spot"), "{d:#?}");
        assert!(matches!(parse_annotations("// @probe t = A at vec2(3, 4)").0.probes[0].at, ProbeAt::Point(_)));
        assert!(one("// @probe t = E at (1, 2)").message.contains("unknown input `E`"));
        assert!(one("// @probe t = A (1, 2)").message.contains("`at`"));
        assert!(one("// @probe t = A at (1, 2, 3)").message.contains("unreadable position"));
        assert!(one("// @probe t A at (1, 2)").message.contains("`=` expected"));
        assert!(one("// @probe adam_t = A at (1, 2)").message.contains("reserved"));
        let nine: String = (0..9).map(|k| format!("// @probe q{k} = A at (0, 0)\n")).collect();
        assert!(one(&nine).message.contains("too many probes (at most 8)"));
        assert!(one("// @probe").message.contains("a probe is written"));
        // `where`, a reserved word of WGSL, refused at its annotation (naga gives no line)
        assert!(one("// @param where: vec2").message.contains("keyword"));
    }

    /// `check` warns about an input read at a position that does not depend on p (it reaches
    /// another pixel in each tile), at the position, without refusing the kernel.
    #[test]
    fn fixed_position_reads_warn() {
        let k = |body: &str| format!("// @input A, B, C\n// @param spot: vec2 = (5, 5)\nfn kernel(p: vec2<i32>) -> vec4<f32> {{\n{body}\n}}");
        let warned = |body: &str| check(&k(body)).unwrap_or_else(|d| panic!("{body}: {d:#?}")).warnings;
        let w = warned("    let t = C(vec2i(1480, 490)).g;\n    return A(p) * t;");
        assert_eq!(w.len(), 1, "{w:#?}");
        assert_eq!((w[0].line, w[0].col), (4, 15), "{w:#?}");
        assert!(w[0].message.contains("does not depend on p") && w[0].message.contains("`// @probe name = C at (x, y)`"), "{}", w[0].message);
        assert!(w[0].snippet.ends_with("              ^^^^^^^^^^^^^^^^ fixed position"), "{}", w[0].snippet);
        assert!(w[0].render_warning("k.wgsl").starts_with("warning: this read's position"));
        for body in [
            "    let q = vec2<i32>(3, 4);\n    return C(q);",
            "    var q = vec2<i32>(3, 4);\n    q.x = q.x + 1;\n    return B(q);",
            "    var acc = vec4<f32>(0.0);\n    for (var i = 0; i < 4; i++) {\n        acc += A(vec2<i32>(i, 0));\n    }\n    return acc;",
            "    return C(vec2<i32>(P.spot));",
            "    return C(G.size / 2);",
            "    return sample_C(vec2<f32>(10.5, 3.5));",
        ] {
            assert_eq!(warned(body).len(), 1, "{body}");
        }
        for body in [
            "    return C(p + vec2i(1, 0));",
            "    return A(p);",
            "    let q = vec2<i32>(i32(G.x), 0);\n    return C(q);",
            "    var q = vec2<i32>(0, 0);\n    if (p.x > 3) {\n        q = p;\n    }\n    return B(q);",
            "    var acc = vec4<f32>(0.0);\n    for (var i = p.x; i < p.x + 4; i++) {\n        acc += A(vec2<i32>(i, 0));\n    }\n    return acc;",
            "    return sample_A(vec2<f32>(p) + 0.5);",
        ] {
            assert!(warned(body).is_empty(), "{body}: {:#?}", warned(body));
        }
        // a helper's argument is not followed (it may be p): no warning
        assert!(check("// @input A\nfn at(q: vec2<i32>) -> vec4<f32> {\n    return A(q);\n}\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return at(vec2<i32>(1, 1));\n}").unwrap().warnings.is_empty());
        // a function of the user's named like an undeclared input is not a read
        assert!(check("// @input A\nfn D(x: f32) -> f32 {\n    return x * 2.0;\n}\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return A(p) * D(0.5);\n}").unwrap().warnings.is_empty());
        // a chain of reused lets is checked at once (it was walked 2^n times)
        let chain: String = (1..40).map(|k| format!("    let a{k} = a{} + a{};\n", k - 1, k - 1)).collect();
        let started = std::time::Instant::now();
        let w = warned(&format!("    let a0 = P.spot.x;\n{chain}    return A(vec2<i32>(i32(a39), 0));"));
        assert_eq!(w.len(), 1, "{w:#?}");
        assert!(started.elapsed().as_secs() < 5, "{:?}", started.elapsed());
        // the examples do not warn
        for (name, src) in TEMPLATES {
            assert!(check(src).unwrap().warnings.is_empty(), "{name}");
        }
    }

    /// Only .wgsl files are linked: a scene (or an agent) naming another file never has it read.
    #[test]
    fn only_wgsl_files_are_linked() {
        assert!(linkable("D:/k/blur.wgsl") && linkable("D:/k/BLUR.WGSL ") && !linkable("C:/x/assistant.json") && !linkable("k.wgsl.txt") && !linkable(""));
        let dir = std::env::temp_dir().join(format!("adam_kernel_link_ext_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let secret = dir.join("assistant.json");
        std::fs::write(&secret, "{\"api_key\": \"sk-secret\"}").unwrap();
        let mut g = Graph::default();
        let mut kp = KernelParams::default();
        kp.file = secret.to_string_lossy().to_string();
        let id = g.add("K", NodeKind::Kernel(Box::new(kp)), vec![None, None], [0.0, 0.0]);
        assert!(reload_linked(&mut g).is_empty());
        let NodeKind::Kernel(k) = &g.get(id).unwrap().kind else { panic!() };
        assert!(!k.source.contains("sk-secret"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
