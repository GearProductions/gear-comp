//! Gear Comp's expression language (Expression node): a small program run for every pixel.
//!
//! Gear Comp's own specification, built on public standards: C expression syntax,
//! GLSL function names and definitions (Khronos). It is authoritative (node help: `HELP`).
//!
//! - Program: `name = expression` lines (separated by a newline or `;`),
//!   `//` comments. Channels `r g b a` start with the pixel's values and can be
//!   rewritten; any other assigned name becomes a program variable.
//! - Read-only: `x y` (pixel centre, full-resolution pixels, origin at bottom left),
//!   `u v` (the same from 0 to 1), `width height frame`, `pi e`, and layer channels
//!   `layer.channel` (`depth.Z`, `P.x`, `P.r`…).
//! - True = 1, false = 0; any non-zero value counts as true.
//!
//! The program is compiled into a sequence of words (`Program::code`) that the `k_expr` kernel and the
//! CPU reference `run` execute the same way, in f32.

use crate::*;

/// Help shown in the panel (the reference specification, in English; translated).
pub const HELP: &str = "Gear Comp expression language (C syntax, GLSL functions)

A small program run for every pixel: lines “name = expression” (new line or ; between them), comments after //.
r g b a: the pixel's channels; they can be rewritten. Any other assigned name is a variable of the program.
Read only: x y (pixel centre, full resolution pixels, origin bottom left), u v (the same from 0 to 1), width height frame, pi e.
Other layers: layer.channel, e.g. depth.Z, P.x (r g b a / x y z w / red green blue alpha also select the 1st…4th channel).
Operators: + - * / % (remainder, sign of the left value), < <= > >= == !=, && || !, condition ? a : b. True = 1, false = 0.
Functions: abs sign floor ceil fract round trunc sqrt inversesqrt exp exp2 log log2 log10 sin cos tan asin acos atan sinh cosh tanh radians degrees, mod(x,y) pow(x,y) atan(y,x) step(edge,x) hypot(x,y), min(…) max(…) (2 or more values), clamp(x,lo,hi) mix(a,b,t) smoothstep(e0,e1,x), luma(r,g,b) (ACEScg).
An error leaves the image unchanged; its line is shown in the panel.";

/// Instructions (low 8 bits); argument in the high 24 bits.
pub mod op {
    pub const CONST: u32 = 0; // next word: the value (f32)
    pub const LOAD: u32 = 1; // register (0..3 r g b a, then variables)
    pub const STORE: u32 = 2;
    pub const LAYER: u32 = 3; // layer k × 4 + channel
    pub const SPECIAL: u32 = 4; // 0 x, 1 y, 2 u, 3 v, 4 width, 5 height, 6 frame
    pub const NEG: u32 = 5;
    pub const NOT: u32 = 6;
    pub const ADD: u32 = 7;
    pub const SUB: u32 = 8;
    pub const MUL: u32 = 9;
    pub const DIV: u32 = 10;
    pub const REM: u32 = 11;
    pub const LT: u32 = 12;
    pub const LE: u32 = 13;
    pub const GT: u32 = 14;
    pub const GE: u32 = 15;
    pub const EQ: u32 = 16;
    pub const NE: u32 = 17;
    pub const AND: u32 = 18;
    pub const OR: u32 = 19;
    pub const SELECT: u32 = 20; // cond, a, b → cond ? a : b
    pub const F1: u32 = 21;
    pub const F2: u32 = 22;
    pub const F3: u32 = 23;
    pub const MINN: u32 = 24; // argument: number of values
    pub const MAXN: u32 = 25;
}

/// One-argument functions (number = position).
pub const F1_NAMES: [&str; 25] = [
    "abs", "sign", "floor", "ceil", "fract", "round", "trunc", "sqrt", "exp", "exp2", "log", "log2", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "radians", "degrees", "inversesqrt", "log10",
];
pub const F2_NAMES: [&str; 5] = ["mod", "pow", "atan", "step", "hypot"];
pub const F3_NAMES: [&str; 4] = ["clamp", "mix", "smoothstep", "luma"];

/// Registers: r g b a then the program variables.
pub const MAX_VARS: usize = 32;
pub const MAX_STACK: usize = 32;
/// Layers read in addition to the image (rgba).
pub const MAX_LAYERS: usize = 4;

#[derive(Clone, Debug, PartialEq)]
pub struct ExprError {
    /// Line (1..), 0 if global.
    pub line: usize,
    pub msg: String,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Program {
    pub code: Vec<u32>,
    /// Layers read (in the order of the LAYER instruction numbers).
    pub layers: Vec<String>,
    pub uses_frame: bool,
    /// Rewritten r g b a channels.
    pub writes: [bool; 4],
    pub vars: usize,
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f32),
    Name(String),
    Sym(&'static str),
    End,
}

/// `knob`: a knob expression, where a name may carry indices (`white[0]`, `params[3].x`).
fn lex_line(s: &str, line: usize, knob: bool) -> Result<Vec<Tok>, ExprError> {
    let err = |m: String| ExprError { line, msg: m };
    let c: Vec<char> = s.chars().collect();
    let mut i = 0;
    let mut out = Vec::new();
    const SYMS: [&str; 22] = ["&&", "||", "<=", ">=", "==", "!=", "+", "-", "*", "/", "%", "<", ">", "!", "?", ":", "(", ")", ",", "=", ";", "."];
    while i < c.len() {
        let ch = c[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        if ch == '/' && c.get(i + 1) == Some(&'/') {
            break;
        }
        if ch.is_ascii_digit() || (ch == '.' && c.get(i + 1).is_some_and(|d| d.is_ascii_digit())) {
            let st = i;
            while i < c.len() && (c[i].is_ascii_digit() || c[i] == '.') {
                i += 1;
            }
            if i < c.len() && (c[i] == 'e' || c[i] == 'E') && c.get(i + 1).is_some_and(|d| d.is_ascii_digit() || *d == '-' || *d == '+') {
                i += 2;
                while i < c.len() && c[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let t: String = c[st..i].iter().collect();
            out.push(Tok::Num(t.parse::<f32>().map_err(|_| err(format!("unreadable number “{t}”")))?));
            continue;
        }
        if ch.is_alphabetic() || ch == '_' {
            // name, possibly "layer.channel" (the layer may contain dots)
            let st = i;
            loop {
                while i < c.len()
                    && (c[i].is_alphanumeric() || c[i] == '_' || (c[i] == '.' && c.get(i + 1).is_some_and(|d| d.is_alphanumeric() || *d == '_')))
                {
                    i += 1;
                }
                // knob expressions: an index after a name, then possibly more of the path
                if knob && c.get(i) == Some(&'[') {
                    let mut j = i + 1;
                    while j < c.len() && c[j].is_ascii_digit() {
                        j += 1;
                    }
                    if j > i + 1 && c.get(j) == Some(&']') {
                        i = j + 1;
                        continue;
                    }
                }
                break;
            }
            out.push(Tok::Name(c[st..i].iter().collect()));
            continue;
        }
        let rest: String = c[i..c.len().min(i + 2)].iter().collect();
        match SYMS.iter().find(|s| rest.starts_with(**s)) {
            Some(s) => {
                out.push(Tok::Sym(s));
                i += s.len();
            }
            None => return Err(err(format!("unexpected character “{ch}”"))),
        }
    }
    Ok(out)
}

/// Resolution of a layer's channels: `layers(name)` returns its channels (None: layer missing).
pub type LayerLookup<'a> = &'a dyn Fn(&str) -> Option<Vec<String>>;

struct Parser<'a> {
    toks: Vec<Tok>,
    pos: usize,
    line: usize,
    code: Vec<u32>,
    vars: &'a mut Vec<String>,
    layers: &'a mut Vec<String>,
    lookup: LayerLookup<'a>,
    uses_frame: &'a mut bool,
    depth: i32,
    max_depth: i32,
    /// Brackets, calls, `? :` and signs open around what is being read (see `nested`).
    nest: u32,
    /// Knob expression: other names are settings, numbered by this resolver (`compile_knob`).
    knob: Option<KnobResolver<'a>>,
}

/// Resolution of the settings a knob expression reads: the name as written (`Transform1.translate.x`)
/// → its slot in the values given to `run_knob`, or why it cannot be read.
pub type KnobResolver<'a> = &'a mut dyn FnMut(&str) -> Result<u32, String>;

/// Names a knob expression reads besides settings (SPECIAL instruction numbers in this order).
pub const KNOB_NAMES: [&str; 4] = ["frame", "fps", "time", "curve"];

/// How deep an expression may nest (brackets, calls, `? :`, signs).
const MAX_NEST: u32 = 200;

const RESERVED: [&str; 9] = ["x", "y", "u", "v", "width", "height", "frame", "pi", "e"];

impl<'a> Parser<'a> {
    fn err(&self, m: impl Into<String>) -> ExprError {
        ExprError { line: self.line, msg: m.into() }
    }
    fn peek(&self) -> &Tok {
        self.toks.get(self.pos).unwrap_or(&Tok::End)
    }
    fn eat(&mut self, s: &str) -> bool {
        if matches!(self.peek(), Tok::Sym(x) if *x == s) {
            self.pos += 1;
            true
        } else {
            false
        }
    }
    fn expect(&mut self, s: &str) -> Result<(), ExprError> {
        if self.eat(s) {
            Ok(())
        } else {
            Err(self.err(format!("“{s}” expected")))
        }
    }
    fn emit(&mut self, o: u32, arg: u32, push: i32) {
        self.code.push(o | (arg << 8));
        self.depth += push;
        self.max_depth = self.max_depth.max(self.depth);
    }
    fn konst(&mut self, v: f32) {
        self.emit(op::CONST, 0, 1);
        self.code.push(v.to_bits());
    }

    /// `f` one level further in, MAX_NEST at most: "((((…" or "----…" a few thousand deep
    /// went down until the stack ran out, and the program stopped.
    fn nested(&mut self, f: fn(&mut Self) -> Result<(), ExprError>) -> Result<(), ExprError> {
        if self.nest >= MAX_NEST {
            return Err(self.err(format!("nested more than {MAX_NEST} deep")));
        }
        self.nest += 1;
        let r = f(self);
        self.nest -= 1;
        r
    }
    fn expr(&mut self) -> Result<(), ExprError> {
        self.nested(Self::expr_here)
    }
    fn expr_here(&mut self) -> Result<(), ExprError> {
        self.or()?;
        if self.eat("?") {
            self.expr()?;
            self.expect(":")?;
            self.expr()?;
            self.emit(op::SELECT, 0, -2);
        }
        Ok(())
    }
    fn binary(&mut self, ops: &[(&str, u32)], next: fn(&mut Self) -> Result<(), ExprError>) -> Result<(), ExprError> {
        next(self)?;
        'outer: loop {
            for (s, o) in ops {
                if self.eat(s) {
                    next(self)?;
                    self.emit(*o, 0, -1);
                    continue 'outer;
                }
            }
            return Ok(());
        }
    }
    fn or(&mut self) -> Result<(), ExprError> {
        self.binary(&[("||", op::OR)], Self::and)
    }
    fn and(&mut self) -> Result<(), ExprError> {
        self.binary(&[("&&", op::AND)], Self::eq)
    }
    fn eq(&mut self) -> Result<(), ExprError> {
        self.binary(&[("==", op::EQ), ("!=", op::NE)], Self::rel)
    }
    fn rel(&mut self) -> Result<(), ExprError> {
        self.binary(&[("<=", op::LE), (">=", op::GE), ("<", op::LT), (">", op::GT)], Self::add)
    }
    fn add(&mut self) -> Result<(), ExprError> {
        self.binary(&[("+", op::ADD), ("-", op::SUB)], Self::mul)
    }
    fn mul(&mut self) -> Result<(), ExprError> {
        self.binary(&[("*", op::MUL), ("/", op::DIV), ("%", op::REM)], Self::unary)
    }
    fn unary(&mut self) -> Result<(), ExprError> {
        if self.eat("-") {
            self.nested(Self::unary)?;
            self.emit(op::NEG, 0, 0);
        } else if self.eat("+") {
            self.nested(Self::unary)?;
        } else if self.eat("!") {
            self.nested(Self::unary)?;
            self.emit(op::NOT, 0, 0);
        } else {
            self.primary()?;
        }
        Ok(())
    }
    fn primary(&mut self) -> Result<(), ExprError> {
        match self.peek().clone() {
            Tok::Num(v) => {
                self.pos += 1;
                self.konst(v);
                Ok(())
            }
            Tok::Sym("(") => {
                self.pos += 1;
                self.expr()?;
                self.expect(")")
            }
            Tok::Name(n) => {
                self.pos += 1;
                if self.eat("(") {
                    return self.call(&n);
                }
                self.name(&n)
            }
            Tok::End => Err(self.err("incomplete expression")),
            Tok::Sym(s) => Err(self.err(format!("“{s}” unexpected"))),
        }
    }
    fn call(&mut self, f: &str) -> Result<(), ExprError> {
        let mut n = 0;
        if !self.eat(")") {
            loop {
                self.expr()?;
                n += 1;
                if self.eat(")") {
                    break;
                }
                self.expect(",")?;
            }
        }
        if f == "min" || f == "max" {
            if n < 2 {
                return Err(self.err(format!("{f}: at least 2 values")));
            }
            self.emit(if f == "min" { op::MINN } else { op::MAXN }, n as u32, 1 - n as i32);
            return Ok(());
        }
        let (table, o): (&[&str], u32) = match n {
            1 => (&F1_NAMES, op::F1),
            2 => (&F2_NAMES, op::F2),
            3 => (&F3_NAMES, op::F3),
            _ => (&[], 0),
        };
        match table.iter().position(|x| *x == f) {
            Some(i) => {
                self.emit(o, i as u32, 1 - n as i32);
                Ok(())
            }
            None => {
                let known = F1_NAMES.contains(&f) || F2_NAMES.contains(&f) || F3_NAMES.contains(&f);
                Err(self.err(if known { format!("{f}: wrong number of values ({n})") } else { format!("unknown function “{f}”") }))
            }
        }
    }
    fn name(&mut self, n: &str) -> Result<(), ExprError> {
        if self.knob.is_some() {
            return self.knob_name(n);
        }
        if let Some(i) = ["r", "g", "b", "a"].iter().position(|c| *c == n) {
            self.emit(op::LOAD, i as u32, 1);
            return Ok(());
        }
        if let Some(i) = ["x", "y", "u", "v", "width", "height", "frame"].iter().position(|c| *c == n) {
            if n == "frame" {
                *self.uses_frame = true;
            }
            self.emit(op::SPECIAL, i as u32, 1);
            return Ok(());
        }
        match n {
            "pi" => {
                self.konst(std::f32::consts::PI);
                return Ok(());
            }
            "e" => {
                self.konst(std::f32::consts::E);
                return Ok(());
            }
            _ => {}
        }
        if let Some(i) = self.vars.iter().position(|v| v == n) {
            self.emit(op::LOAD, 4 + i as u32, 1);
            return Ok(());
        }
        if let Some((layer, ch)) = n.rsplit_once('.') {
            let Some(chans) = (self.lookup)(layer) else { return Err(self.err(format!("layer not found “{layer}”"))) };
            let idx = chans.iter().position(|c| c == ch).or_else(|| chans.iter().position(|c| c.eq_ignore_ascii_case(ch))).or_else(|| match ch {
                "r" | "x" | "red" | "u" => Some(0),
                "g" | "y" | "green" | "v" => Some(1),
                "b" | "z" | "blue" => Some(2),
                "a" | "w" | "alpha" => Some(3),
                _ => None,
            });
            let Some(c) = idx.filter(|c| *c < 4) else { return Err(self.err(format!("channel “{ch}” not found in “{layer}”"))) };
            let k = match self.layers.iter().position(|l| l == layer) {
                Some(k) => k,
                None => {
                    if self.layers.len() >= MAX_LAYERS {
                        return Err(self.err(format!("at most {MAX_LAYERS} layers read")));
                    }
                    self.layers.push(layer.to_string());
                    self.layers.len() - 1
                }
            };
            self.emit(op::LAYER, (k * 4 + c) as u32, 1);
            return Ok(());
        }
        Err(self.err(format!("unknown name “{n}”")))
    }

    /// A name in a knob expression: pi, e, frame fps time curve, otherwise a setting (LAYER
    /// instruction = its slot).
    fn knob_name(&mut self, n: &str) -> Result<(), ExprError> {
        match n {
            "pi" => self.konst(std::f32::consts::PI),
            "e" => self.konst(std::f32::consts::E),
            _ => match KNOB_NAMES.iter().position(|c| *c == n) {
                Some(i) => {
                    *self.uses_frame |= n == "frame" || n == "time";
                    self.emit(op::SPECIAL, i as u32, 1);
                }
                None => {
                    let resolve = self.knob.as_mut().expect("knob expression");
                    let slot = resolve(n).map_err(|m| ExprError { line: self.line, msg: m })?;
                    self.emit(op::LAYER, slot, 1);
                }
            },
        }
        Ok(())
    }
}

/// Compiles a program. `lookup`: channels of an input layer (None: missing).
pub fn compile(src: &str, lookup: LayerLookup) -> Result<Program, ExprError> {
    let mut vars: Vec<String> = Vec::new();
    let mut layers: Vec<String> = Vec::new();
    let mut uses_frame = false;
    let mut code = Vec::new();
    let mut writes = [false; 4];
    for (ln, text) in src.lines().enumerate() {
        let toks = lex_line(text, ln + 1, false)?;
        // the line's instructions, separated by ";"
        for stmt in toks.split(|t| *t == Tok::Sym(";")) {
            if stmt.is_empty() {
                continue;
            }
            let target = match (&stmt[0], stmt.get(1)) {
                (Tok::Name(n), Some(Tok::Sym("="))) => n.clone(),
                _ => return Err(ExprError { line: ln + 1, msg: "a line reads “name = expression”".into() }),
            };
            if RESERVED.contains(&target.as_str()) {
                return Err(ExprError { line: ln + 1, msg: format!("“{target}” cannot be changed") });
            }
            if target.contains('.') {
                return Err(ExprError { line: ln + 1, msg: format!("“{target}”: only r g b a and variables can be written") });
            }
            let mut p = Parser { toks: stmt[2..].to_vec(), pos: 0, line: ln + 1, code: Vec::new(), vars: &mut vars, layers: &mut layers, lookup, uses_frame: &mut uses_frame, depth: 0, max_depth: 0, nest: 0, knob: None };
            p.expr()?;
            if p.pos < p.toks.len() {
                return Err(p.err("end of line expected"));
            }
            if p.max_depth as usize > MAX_STACK {
                return Err(p.err("expression nested too deeply"));
            }
            let body = std::mem::take(&mut p.code);
            code.extend(body);
            let reg = match ["r", "g", "b", "a"].iter().position(|c| *c == target) {
                Some(i) => {
                    writes[i] = true;
                    i
                }
                None => match vars.iter().position(|v| *v == target) {
                    Some(i) => 4 + i,
                    None => {
                        if vars.len() >= MAX_VARS {
                            return Err(ExprError { line: ln + 1, msg: format!("at most {MAX_VARS} variables") });
                        }
                        vars.push(target.clone());
                        4 + vars.len() - 1
                    }
                },
            };
            code.push(op::STORE | ((reg as u32) << 8));
        }
    }
    Ok(Program { code, layers, uses_frame, writes, vars: vars.len() })
}

/// Compiles a knob expression: one expression (no assignment), same syntax and functions as the
/// pixel language; it reads `frame fps time curve pi e` and settings, numbered by `resolve`
/// (see `knob_expr`). The result is left in the first variable register (`run_knob`).
pub fn compile_knob(src: &str, resolve: KnobResolver) -> Result<Program, ExprError> {
    let mut toks = Vec::new();
    for (ln, text) in src.lines().enumerate() {
        toks.extend(lex_line(text, ln + 1, true)?);
    }
    if toks.is_empty() {
        return Err(ExprError { line: 0, msg: "empty expression".into() });
    }
    let (mut vars, mut layers, mut uses_frame) = (Vec::new(), Vec::new(), false);
    let none = |_: &str| None;
    let mut p = Parser { toks, pos: 0, line: 1, code: Vec::new(), vars: &mut vars, layers: &mut layers, lookup: &none, uses_frame: &mut uses_frame, depth: 0, max_depth: 0, nest: 0, knob: Some(resolve) };
    p.expr()?;
    if p.pos < p.toks.len() {
        return Err(p.err("end of expression expected (a single expression, without “name =”)"));
    }
    if p.max_depth as usize > MAX_STACK {
        return Err(p.err("expression nested too deeply"));
    }
    let mut code = std::mem::take(&mut p.code);
    code.push(op::STORE | (4 << 8));
    Ok(Program { code, layers: Vec::new(), uses_frame, writes: [false; 4], vars: 1 })
}

/// What a knob expression reads besides settings.
#[derive(Clone, Copy, Debug)]
pub struct KnobEnv {
    pub frame: f32,
    /// Frames per second (> 0); time = frame / fps.
    pub fps: f32,
    /// The knob's own keyed (or static) value.
    pub curve: f32,
}

/// Runs a knob expression (`compile_knob`): `refs` are the settings' values by slot.
pub fn run_knob(p: &Program, refs: &[f32], env: &KnobEnv) -> f32 {
    let mut reg = [0f32; 4 + MAX_VARS];
    let special = |a: u32| match a {
        0 => env.frame,
        1 => env.fps,
        2 => env.frame / env.fps,
        _ => env.curve,
    };
    exec(&p.code, &mut reg, |a| refs.get(a as usize).copied().unwrap_or(0.0), special);
    reg[4]
}

/// Fixed values of a pixel: x y (full resolution, bottom left), size, frame.
#[derive(Clone, Copy, Debug)]
pub struct Env {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub frame: f32,
}

fn b(v: bool) -> f32 {
    if v { 1.0 } else { 0.0 }
}

/// round: half away from zero (like C), written the same way in the kernel.
pub fn f1(i: u32, x: f32) -> f32 {
    match i {
        0 => x.abs(),
        1 => {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                x * 0.0
            }
        }
        2 => x.floor(),
        3 => x.ceil(),
        4 => x - x.floor(),
        5 => x.signum() * (x.abs() + 0.5).floor(),
        6 => x.trunc(),
        7 => x.sqrt(),
        8 => x.exp(),
        9 => x.exp2(),
        10 => x.ln(),
        11 => x.log2(),
        12 => x.sin(),
        13 => x.cos(),
        14 => x.tan(),
        15 => x.asin(),
        16 => x.acos(),
        17 => x.atan(),
        18 => x.sinh(),
        19 => x.cosh(),
        20 => x.tanh(),
        21 => x * (std::f32::consts::PI / 180.0),
        22 => x * (180.0 / std::f32::consts::PI),
        23 => 1.0 / x.sqrt(),
        24 => x.log2() * std::f32::consts::LOG10_2,
        _ => f32::NAN,
    }
}

pub fn f2(i: u32, x: f32, y: f32) -> f32 {
    match i {
        0 => x - y * (x / y).floor(),
        1 => x.powf(y),
        2 => x.atan2(y),
        3 => b(y >= x),
        4 => (x * x + y * y).sqrt(),
        _ => f32::NAN,
    }
}

pub fn f3(i: u32, x: f32, y: f32, z: f32) -> f32 {
    match i {
        0 => x.max(y).min(z),
        1 => x + (y - x) * z,
        2 => {
            let t = ((z - x) / (y - x)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        }
        // ACEScg luminance (AP1 primaries)
        3 => 0.272229 * x + 0.674082 * y + 0.0536895 * z,
        _ => f32::NAN,
    }
}

/// Runs the program on one pixel (kernel reference). `layers`: channels of the layers read.
pub fn run(p: &Program, rgba: [f32; 4], layers: &[[f32; 4]], env: &Env) -> [f32; 4] {
    let mut reg = [0f32; 4 + MAX_VARS];
    reg[..4].copy_from_slice(&rgba);
    let special = |a: u32| match a {
        0 => env.x,
        1 => env.y,
        2 => env.x / env.width,
        3 => env.y / env.height,
        4 => env.width,
        5 => env.height,
        _ => env.frame,
    };
    exec(&p.code, &mut reg, |a| layers.get((a / 4) as usize).map_or(0.0, |l| l[(a % 4) as usize]), special);
    [reg[0], reg[1], reg[2], reg[3]]
}

/// The interpreter: `layer(arg)` gives a LAYER instruction's value, `special(arg)` a SPECIAL one's.
fn exec(code: &[u32], reg: &mut [f32; 4 + MAX_VARS], layer: impl Fn(u32) -> f32, special: impl Fn(u32) -> f32) {
    let mut st = [0f32; MAX_STACK + 2];
    let mut sp = 0usize;
    let mut i = 0;
    while i < code.len() {
        let w = code[i];
        let (o, a) = (w & 0xff, w >> 8);
        i += 1;
        macro_rules! bin {
            ($e:expr) => {{
                let y = st[sp - 1];
                let x = st[sp - 2];
                sp -= 1;
                st[sp - 1] = $e(x, y);
            }};
        }
        match o {
            op::CONST => {
                st[sp] = f32::from_bits(code[i]);
                i += 1;
                sp += 1;
            }
            op::LOAD => {
                st[sp] = reg[a as usize];
                sp += 1;
            }
            op::STORE => {
                sp -= 1;
                reg[a as usize] = st[sp];
            }
            op::LAYER => {
                st[sp] = layer(a);
                sp += 1;
            }
            op::SPECIAL => {
                st[sp] = special(a);
                sp += 1;
            }
            op::NEG => st[sp - 1] = -st[sp - 1],
            op::NOT => st[sp - 1] = b(st[sp - 1] == 0.0),
            op::ADD => bin!(|x: f32, y: f32| x + y),
            op::SUB => bin!(|x: f32, y: f32| x - y),
            op::MUL => bin!(|x: f32, y: f32| x * y),
            op::DIV => bin!(|x: f32, y: f32| x / y),
            op::REM => bin!(|x: f32, y: f32| x - y * (x / y).trunc()),
            op::LT => bin!(|x: f32, y: f32| b(x < y)),
            op::LE => bin!(|x: f32, y: f32| b(x <= y)),
            op::GT => bin!(|x: f32, y: f32| b(x > y)),
            op::GE => bin!(|x: f32, y: f32| b(x >= y)),
            op::EQ => bin!(|x: f32, y: f32| b(x == y)),
            op::NE => bin!(|x: f32, y: f32| b(x != y)),
            op::AND => bin!(|x: f32, y: f32| b(x != 0.0 && y != 0.0)),
            op::OR => bin!(|x: f32, y: f32| b(x != 0.0 || y != 0.0)),
            op::SELECT => {
                let (c, x, y) = (st[sp - 3], st[sp - 2], st[sp - 1]);
                sp -= 2;
                st[sp - 1] = if c != 0.0 { x } else { y };
            }
            op::F1 => st[sp - 1] = f1(a, st[sp - 1]),
            op::F2 => bin!(|x: f32, y: f32| f2(a, x, y)),
            op::F3 => {
                let (x, y, z) = (st[sp - 3], st[sp - 2], st[sp - 1]);
                sp -= 2;
                st[sp - 1] = f3(a, x, y, z);
            }
            op::MINN | op::MAXN => {
                let n = a as usize;
                let mut v = st[sp - n];
                for k in 1..n {
                    let w = st[sp - n + k];
                    // like GLSL min / max: x < y ? x : y (a NaN follows this rule)
                    v = if o == op::MINN { if w < v { w } else { v } } else if w > v { w } else { v };
                }
                sp -= n - 1;
                st[sp - 1] = v;
            }
            _ => {}
        }
    }
}

/// Expression node parameters.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ExpressionParams {
    pub program: String,
    /// The program sees colours divided by alpha; the result is multiplied back by
    /// the resulting alpha.
    pub unpremult: bool,
    pub mix: f32,
    pub mask_invert: bool,
}

impl Default for ExpressionParams {
    fn default() -> Self {
        ExpressionParams { program: "r = r
g = g
b = b
a = a
".into(), unpremult: false, mix: 1.0, mask_invert: false }
    }
}

impl ExpressionParams {
    /// The result changes from one frame to the next (reads `frame`, comments included).
    pub fn animated(&self) -> bool {
        self.program.contains("frame")
    }
}

/// Header of the `k_expr` kernel's aux block: 0..4 float layers, 4 layer count, 5 unpremult,
/// 6 mix, 7 invert mask, 8 frame, 9 width, 10 height, 11 level scale, 12 code length.
pub const EXPR_HDR: usize = 16;

impl Engine {
    /// Compiles the program from the layers of input `inp`.
    pub fn expr_compile(&self, p: &ExpressionParams, inp: usize) -> Result<Program, ExprError> {
        let layers = self.graph.layers(inp, &self.sources);
        let look = |n: &str| layers.iter().find(|l| l.name == n).map(|l| l.channels.clone());
        compile(&p.program, &look)
    }

    /// Node `n` (its own format when it has no input: it then writes onto transparent black).
    pub(crate) fn expr_eval(&mut self, n: usize, p: &ExpressionParams, inputs: &[Option<usize>], mask_ch: &MaskChannel, level: u32, tiles: &[TileCoord], key_of: &dyn Fn(TileCoord) -> TileKey) -> Vec<TileRef> {
        let mut out = vec![NO_TILE; tiles.len()];
        let inp = inputs.first().copied().flatten();
        let (w, h) = self.graph.size(inp.unwrap_or(n), &self.sources);
        let (lw, lh) = level_size(w, h, level);
        // invalid program: the image passes through unchanged (the error is shown in the panel)
        let prog = match inp {
            Some(i) => self.expr_compile(p, i),
            None => compile(&p.program, &|_: &str| None),
        }
        .unwrap_or_default();
        let img = match inp {
            Some(i) => self.eval(i, RGBA, level, tiles),
            None => vec![NO_TILE; tiles.len()],
        };
        let mut lay: Vec<(Vec<TileRef>, bool)> = Vec::new();
        for name in &prog.layers {
            match inp {
                Some(i) => {
                    let fl = self.layer_is_float(i, name);
                    lay.push((self.eval(i, name, level, tiles), fl));
                }
                None => lay.push((vec![NO_TILE; tiles.len()], false)),
            }
        }
        let masks = match inputs.get(1).copied().flatten() {
            Some(mk) => self.eval_mask(mask_ch, mk, level, tiles),
            None => vec![NO_TILE; tiles.len()],
        };
        let f = |v: f32| v.to_bits();
        let mut blk = vec![0u32; EXPR_HDR];
        for (k, (_, fl)) in lay.iter().enumerate() {
            blk[k] = *fl as u32;
        }
        blk[4] = lay.len() as u32;
        blk[5] = p.unpremult as u32;
        blk[6] = f(p.mix.clamp(0.0, 1.0));
        blk[7] = p.mask_invert as u32;
        blk[8] = f(self.graph.frame as f32);
        blk[9] = f(w as f32);
        blk[10] = f(h as f32);
        blk[11] = f((1u32 << level) as f32);
        blk[12] = prog.code.len() as u32;
        blk.extend(&prog.code);
        let Some(off) = self.push_aux(&blk) else { return out };
        let mut jobs = Vec::with_capacity(tiles.len());
        for (i, t) in tiles.iter().enumerate() {
            let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
            let mut j = Job::new(r[0], level, *t, lw, lh, [0.0; 16]);
            j.a[8] = img[i][0];
            for (k, (refs, _)) in lay.iter().enumerate() {
                j.a[k * 2] = refs[i][0];
                j.a[k * 2 + 1] = refs[i][1];
            }
            j.b[4] = masks[i][0];
            j.pad2 = off;
            jobs.push(j);
            out[i] = r;
        }
        self.dispatch(Kernel::Expression, &jobs);
        out
    }
}

/// CPU reference for one pixel of the node (unpremult, mix and mask included), for checks.
pub fn expr_pixel(p: &ExpressionParams, prog: &Program, src: [f32; 4], layers: &[[f32; 4]], env: &Env, mask: f32) -> [f32; 4] {
    let un = p.unpremult && src[3] > 0.0;
    let mut x = src;
    if un {
        for c in 0..3 {
            x[c] /= src[3];
        }
    }
    let mut v = run(prog, x, layers, env);
    if un {
        for c in 0..3 {
            v[c] *= v[3];
        }
    }
    let m = p.mix.clamp(0.0, 1.0) * if p.mask_invert { 1.0 - mask } else { mask };
    let mut o = [0f32; 4];
    for c in 0..4 {
        o[c] = src[c] + (v[c] - src[c]) * m;
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    fn none(_: &str) -> Option<Vec<String>> {
        None
    }

    fn ev(src: &str, rgba: [f32; 4]) -> [f32; 4] {
        let p = compile(src, &none).unwrap_or_else(|e| panic!("{src}: line {} {}", e.line, e.msg));
        run(&p, rgba, &[], &Env { x: 10.5, y: 2.5, width: 100.0, height: 50.0, frame: 7.0 })
    }

    #[test]
    fn bases() {
        assert_eq!(ev("r = 1 + 2 * 3", [0.0; 4])[0], 7.0);
        assert_eq!(ev("r = -2 * -3; g = 2 - 3 - 4", [0.0; 4])[..2], [6.0, -5.0]);
        assert_eq!(ev("r = r > g ? 10 : 20", [1.0, 2.0, 0.0, 0.0])[0], 20.0);
        assert_eq!(ev("r = 1 < 2 && 3 > 4 || !0", [0.0; 4])[0], 1.0);
        assert_eq!(ev("r = 7 % 3; g = -7 % 3; b = mod(-7, 3)", [0.0; 4])[..3], [1.0, -1.0, 2.0]);
        assert_eq!(ev("// nothing\nr = r", [0.5, 0.0, 0.0, 0.0])[0], 0.5);
        assert_eq!(ev("r = x; g = y; b = u; a = frame", [0.0; 4]), [10.5, 2.5, 0.105, 7.0]);
    }

    #[test]
    fn nesting_past_reason_is_an_error_not_a_crash() {
        // a hundred thousand brackets, or minus signs: an error (they ran the stack out)
        for src in [format!("r = {}1{}", "(".repeat(100_000), ")".repeat(100_000)), format!("r = {}1", "-".repeat(100_000)), format!("r = {}1", "!".repeat(100_000))] {
            let e = compile(&src, &none).err().expect("refused");
            assert!(e.msg.contains("nested"), "{}", e.msg);
        }
        let knob = format!("{}1{}", "(".repeat(100_000), ")".repeat(100_000));
        assert!(compile_knob(&knob, &mut |_: &str| Err("no settings".to_string())).is_err());
        // the deepest nesting allowed also compiles on a 1 MB stack, as the interface thread has
        let deep = format!("r = {}1{}", "(".repeat(MAX_NEST as usize - 2), ")".repeat(MAX_NEST as usize - 2));
        let t = std::thread::Builder::new().stack_size(1 << 20).spawn(move || compile(&deep, &none).is_ok()).unwrap();
        assert!(t.join().unwrap());
        // 50 deep still reads
        assert_eq!(ev(&format!("r = {}2{}", "(".repeat(50), ")".repeat(50)), [0.0; 4])[0], 2.0);
        assert_eq!(ev(&format!("r = {}2", "-".repeat(50)), [0.0; 4])[0], 2.0);
    }

    #[test]
    fn variables_et_fonctions() {
        let v = ev("o = r + g + b\nr = (a >= 0.25 && r > 0 && r >= g && r >= b && r >= o) ? 1 : 0\ng = max(a - (r + g + b), 0)", [0.5, 0.1, 0.1, 1.0]);
        // o = 0.7 > r: r = 0, then g = max(1 − (0 + 0.1 + 0.1), 0) (r already rewritten)
        assert_eq!(v[0], 0.0);
        assert!((v[1] - 0.8).abs() < 1e-6);
        assert_eq!(ev("r = clamp(2, 0, 1); g = mix(0, 10, 0.25); b = smoothstep(0, 1, 0.5)", [0.0; 4])[..3], [1.0, 2.5, 0.5]);
        assert_eq!(ev("r = min(3, 1, 2); g = max(3, 1, 2); b = round(-2.5); a = fract(-0.25)", [0.0; 4]), [1.0, 3.0, -3.0, 0.75]);
        assert_eq!(ev("r = atan(1, 1) * 4; g = pow(2, 10)", [0.0; 4])[..2], [std::f32::consts::PI, 1024.0]);
    }

    #[test]
    fn erreurs() {
        let e = |s: &str| compile(s, &none).unwrap_err();
        assert_eq!(e("r = 1\ng = foo(1)").line, 2);
        assert!(e("r = 1 +").msg.contains("incomplete"));
        assert!(e("x = 1").msg.contains("cannot be changed"));
        assert!(e("r = depth.Z").msg.contains("layer not found"));
        assert!(e("r = clamp(1, 2)").msg.contains("wrong number"));
        assert!(e("r == 1").msg.contains("name = expression"));
    }

    /// Knob expressions: one expression, settings by name (with indices) numbered by the resolver,
    /// frame / fps / time / curve, the pixel language's functions.
    #[test]
    fn expressions_de_reglage() {
        let mut names: Vec<String> = Vec::new();
        let mut res = |n: &str| -> Result<u32, String> {
            if n == "Missing.x" {
                return Err("no node “Missing”".to_string());
            }
            Ok(names.iter().position(|x| x == n).unwrap_or_else(|| {
                names.push(n.to_string());
                names.len() - 1
            }) as u32)
        };
        let p = compile_knob("Transform1.translate.x * 2 + Grade1.white[0] + Transform1.translate.x", &mut res).unwrap();
        let env = KnobEnv { frame: 12.0, fps: 24.0, curve: 3.0 };
        assert_eq!(run_knob(&p, &[1.5, 10.0], &env), 14.5);
        assert!(!p.uses_frame);
        let p = compile_knob("frame / 24 + time * 0 + fps + curve", &mut res).unwrap();
        assert!(p.uses_frame);
        assert_eq!(run_knob(&p, &[], &env), 0.5 + 24.0 + 3.0);
        let p = compile_knob("clamp(sin(pi / 2) * 4, 0, 2) + max(1, 5, 3) + (frame > 10 ? 100 : 0) + params[3].x", &mut res).unwrap();
        assert_eq!(run_knob(&p, &[0.0, 0.0, 7.0], &env), 2.0 + 5.0 + 100.0 + 7.0);
        assert!(compile_knob("Missing.x + 1", &mut res).unwrap_err().msg.contains("Missing"));
        assert_eq!(names, ["Transform1.translate.x", "Grade1.white[0]", "params[3].x"]);
        let e = |s: &str| compile_knob(s, &mut |_: &str| Ok(0)).unwrap_err().msg;
        assert!(e("").contains("empty"));
        assert!(e("a = 1").contains("single expression"));
        assert!(e("1 +").contains("incomplete"));
        // the pixel language does not take indices
        assert!(compile("r = a[0]", &none).is_err());
    }

    #[test]
    fn calques() {
        let look = |l: &str| match l {
            "depth" => Some(vec!["Z".to_string()]),
            "P" => Some(vec!["x".into(), "y".into(), "z".into()]),
            "ViewLayer.Vector" => Some(vec!["X".into(), "Y".into(), "Z".into(), "W".into()]),
            _ => None,
        };
        let p = compile("r = depth.Z + P.y; g = P.b; b = ViewLayer.Vector.W", &look).unwrap();
        assert_eq!(p.layers, vec!["depth", "P", "ViewLayer.Vector"]);
        let v = run(&p, [0.0; 4], &[[5.0, 0.0, 0.0, 0.0], [1.0, 2.0, 3.0, 0.0], [0.0, 0.0, 0.0, 9.0]], &Env { x: 0.0, y: 0.0, width: 1.0, height: 1.0, frame: 1.0 });
        assert_eq!(v[..3], [7.0, 3.0, 9.0]);
    }
}
