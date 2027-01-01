//! A code editor for the panels: a multi-line text field with line numbers, simple syntax
//! colours (keywords, types, numbers, comments, strings) for WGSL and Python, the lines in
//! error tinted, and a way to put the cursor on a line (a click on a diagnostic).
//!
//! Colouring is a `LayoutJob` built by a layouter on every change: no extra crate. Lines never
//! wrap (so that the numbers stay level with them); a long line scrolls sideways.

use eframe::egui;
use egui::text::{CCursor, CCursorRange, LayoutJob, TextFormat};
use egui::Color32;

/// Language of the code (colours, comment marker).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lang {
    Wgsl,
    Python,
}

const WGSL_KEYWORDS: &[&str] = &[
    "fn",
    "let",
    "var",
    "const",
    "override",
    "return",
    "if",
    "else",
    "for",
    "while",
    "loop",
    "break",
    "continue",
    "continuing",
    "switch",
    "case",
    "default",
    "struct",
    "discard",
    "true",
    "false",
    "alias",
    "enable",
    "requires",
    "diagnostic",
    "const_assert",
];
const WGSL_TYPES: &[&str] = &[
    "f32",
    "i32",
    "u32",
    "bool",
    "f16",
    "vec2",
    "vec3",
    "vec4",
    "vec2f",
    "vec3f",
    "vec4f",
    "vec2i",
    "vec3i",
    "vec4i",
    "vec2u",
    "vec3u",
    "vec4u",
    "mat2x2",
    "mat3x3",
    "mat4x4",
    "mat2x2f",
    "mat3x3f",
    "mat4x4f",
    "array",
    "atomic",
    "ptr",
    "private",
    "function",
    "workgroup",
];
const PY_KEYWORDS: &[&str] = &[
    "def", "class", "return", "if", "elif", "else", "for", "while", "break", "continue", "pass", "import", "from", "as", "with", "try", "except",
    "finally", "raise", "lambda", "yield", "in", "is", "not", "and", "or", "global", "nonlocal", "assert", "del", "async", "await", "True", "False",
    "None",
];
const PY_TYPES: &[&str] = &["int", "float", "str", "bool", "list", "dict", "tuple", "set", "bytes", "object", "len", "range", "print", "self"];

/// Colours (dark theme), and their lighter versions for a light one.
struct Palette {
    text: Color32,
    keyword: Color32,
    ty: Color32,
    number: Color32,
    comment: Color32,
    annotation: Color32,
    string: Color32,
    error_bg: Color32,
}

fn palette(dark: bool) -> Palette {
    if dark {
        Palette {
            text: Color32::from_gray(215),
            keyword: Color32::from_rgb(198, 120, 221),
            ty: Color32::from_rgb(86, 182, 194),
            number: Color32::from_rgb(209, 154, 102),
            comment: Color32::from_rgb(110, 125, 110),
            annotation: Color32::from_rgb(152, 195, 121),
            string: Color32::from_rgb(152, 195, 121),
            error_bg: Color32::from_rgba_unmultiplied(200, 60, 50, 70),
        }
    } else {
        Palette {
            text: Color32::from_gray(30),
            keyword: Color32::from_rgb(140, 40, 160),
            ty: Color32::from_rgb(20, 110, 130),
            number: Color32::from_rgb(160, 80, 0),
            comment: Color32::from_rgb(100, 115, 100),
            annotation: Color32::from_rgb(40, 120, 40),
            string: Color32::from_rgb(40, 120, 40),
            error_bg: Color32::from_rgba_unmultiplied(230, 80, 70, 60),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Text,
    Keyword,
    Type,
    Number,
    Comment,
    Annotation,
    String,
}

/// The pieces of `src` and their kind (byte ranges, in order, covering all of it).
fn tokens(src: &str, lang: Lang) -> Vec<(std::ops::Range<usize>, Kind)> {
    let b = src.as_bytes();
    let mut out: Vec<(std::ops::Range<usize>, Kind)> = Vec::new();
    let mut push = |r: std::ops::Range<usize>, k: Kind| {
        if r.is_empty() {
            return;
        }
        match out.last_mut() {
            Some((last, lk)) if *lk == k && last.end == r.start => last.end = r.end,
            _ => out.push((r, k)),
        }
    };
    let (kw, ty) = match lang {
        Lang::Wgsl => (WGSL_KEYWORDS, WGSL_TYPES),
        Lang::Python => (PY_KEYWORDS, PY_TYPES),
    };
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        let line_comment = match lang {
            Lang::Wgsl => c == b'/' && b.get(i + 1) == Some(&b'/'),
            Lang::Python => c == b'#',
        };
        if line_comment {
            let end = src[i..].find('\n').map_or(b.len(), |e| i + e);
            // Gear Comp's annotations (// @input, // @param) stand out from plain comments
            let annotation = lang == Lang::Wgsl && src[i + 2..end].trim_start().starts_with('@');
            push(i..end, if annotation { Kind::Annotation } else { Kind::Comment });
            i = end;
            continue;
        }
        if lang == Lang::Wgsl && c == b'/' && b.get(i + 1) == Some(&b'*') {
            let end = src[i + 2..].find("*/").map_or(b.len(), |e| i + 2 + e + 2);
            push(i..end, Kind::Comment);
            i = end;
            continue;
        }
        if lang == Lang::Python && (c == b'"' || c == b'\'') {
            let q = c;
            let triple = b.get(i + 1) == Some(&q) && b.get(i + 2) == Some(&q);
            let mut j = i + if triple { 3 } else { 1 };
            while j < b.len() {
                if b[j] == b'\\' {
                    j += 2;
                    continue;
                }
                if triple {
                    if b[j] == q && b.get(j + 1) == Some(&q) && b.get(j + 2) == Some(&q) {
                        j += 3;
                        break;
                    }
                } else if b[j] == q || b[j] == b'\n' {
                    j += 1;
                    break;
                }
                j += 1;
            }
            let j = j.min(b.len());
            push(i..j, Kind::String);
            i = j;
            continue;
        }
        if c.is_ascii_digit() || (c == b'.' && b.get(i + 1).is_some_and(|d| d.is_ascii_digit())) {
            let mut j = i + 1;
            while j < b.len()
                && (b[j].is_ascii_alphanumeric()
                    || b[j] == b'.'
                    || b[j] == b'_'
                    || ((b[j] == b'-' || b[j] == b'+') && matches!(b[j - 1], b'e' | b'E')))
            {
                j += 1;
            }
            push(i..j, Kind::Number);
            i = j;
            continue;
        }
        if c.is_ascii_alphabetic() || c == b'_' {
            let mut j = i + 1;
            while j < b.len() && (b[j].is_ascii_alphanumeric() || b[j] == b'_') {
                j += 1;
            }
            let w = &src[i..j];
            let k = if kw.contains(&w) {
                Kind::Keyword
            } else if ty.contains(&w) {
                Kind::Type
            } else {
                Kind::Text
            };
            push(i..j, k);
            i = j;
            continue;
        }
        // one character (UTF-8 safe)
        let n = src[i..].chars().next().map_or(1, char::len_utf8);
        push(i..i + n, Kind::Text);
        i += n;
    }
    out
}

/// The coloured layout of `src`, lines in `error_lines` (1-based) tinted.
fn layout(src: &str, lang: Lang, error_lines: &[usize], font: egui::FontId, dark: bool) -> LayoutJob {
    let pal = palette(dark);
    let mut job = LayoutJob::default();
    // byte start of each line, to know where the error lines are
    let mut starts = vec![0usize];
    starts.extend(src.match_indices('\n').map(|(i, _)| i + 1));
    let line_of = |pos: usize| starts.partition_point(|&s| s <= pos);
    for (r, k) in tokens(src, lang) {
        let color = match k {
            Kind::Text => pal.text,
            Kind::Keyword => pal.keyword,
            Kind::Type => pal.ty,
            Kind::Number => pal.number,
            Kind::Comment => pal.comment,
            Kind::Annotation => pal.annotation,
            Kind::String => pal.string,
        };
        // split at line ends so that only the error lines get the background
        let mut a = r.start;
        while a < r.end {
            let line = line_of(a);
            let line_end = starts.get(line).copied().unwrap_or(src.len()).min(r.end);
            let b = line_end.max(a + 1).min(r.end);
            let bg = if error_lines.contains(&line) { pal.error_bg } else { Color32::TRANSPARENT };
            job.append(&src[a..b], 0.0, TextFormat { font_id: font.clone(), color, background: bg, ..Default::default() });
            a = b;
        }
    }
    job.wrap.max_width = f32::INFINITY;
    job
}

/// Character index of the start of line `line` (1-based).
fn line_start_char(src: &str, line: usize) -> usize {
    let mut chars = 0;
    for (k, l) in src.split_inclusive('\n').enumerate() {
        if k + 1 >= line {
            return chars;
        }
        chars += l.chars().count();
    }
    chars
}

/// Spaces of one indentation level (Tab, Shift+Tab, block indent).
pub const INDENT: usize = 4;

/// An editing command of the code editor (its key, its context-menu entry).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// Tab: spaces to the next indentation stop, or the selected lines indented.
    Tab,
    /// Shift+Tab: the line or the selected lines dedented by one level.
    Dedent,
    /// Ctrl+Shift+]: the line or the selected lines indented by one level.
    IndentBlock,
    /// Ctrl+Shift+[: as Dedent.
    DedentBlock,
    /// Enter: a new line with the indentation of the current one (one level more after a `:` or
    /// an opening bracket, one less after return / pass / break / continue / raise in Python).
    Newline,
    /// Ctrl+/: the line or the selected lines commented, or uncommented when all already are.
    Comment,
}

/// The text after an edit and its selection (character indices, start ≤ end).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Edited {
    pub text: String,
    pub sel: (usize, usize),
}

/// A change of the text: at character `at`, `del` characters replaced by `ins`.
struct Change {
    at: usize,
    del: usize,
    ins: String,
}

/// Applies `changes` (in order, not overlapping) to `chars` and moves the selection with them.
/// An insertion right at an end of the selection pushes it only for a bare cursor, so that
/// whole selected lines keep their new indentation inside the selection.
fn apply(chars: &[char], changes: &[Change], sel: (usize, usize)) -> Edited {
    let cursor = sel.0 == sel.1;
    let map = |p: usize| -> usize {
        let mut out = p as isize;
        for c in changes {
            let end = c.at + c.del;
            let ins = c.ins.chars().count() as isize;
            if p > end || (p == end && (c.del > 0 || cursor)) {
                out += ins - c.del as isize;
            } else if p > c.at {
                out -= (p - c.at) as isize;
            }
        }
        out.max(0) as usize
    };
    let mut text = String::with_capacity(chars.len() + 16);
    let mut at = 0;
    for c in changes {
        text.extend(&chars[at..c.at]);
        text.push_str(&c.ins);
        at = c.at + c.del;
    }
    text.extend(&chars[at..]);
    Edited { text, sel: (map(sel.0), map(sel.1)) }
}

/// Character index where each line starts.
fn line_starts(chars: &[char]) -> Vec<usize> {
    let mut v = vec![0];
    v.extend(chars.iter().enumerate().filter(|(_, c)| **c == '\n').map(|(i, _)| i + 1));
    v
}

/// The lines (indices) the selection touches: a selection ending at the very start of a line
/// leaves that line out.
fn touched(starts: &[usize], (a, b): (usize, usize)) -> std::ops::RangeInclusive<usize> {
    let line = |p: usize| starts.partition_point(|&s| s <= p) - 1;
    let first = line(a);
    let mut last = line(b);
    if b > a && last > first && starts[last] == b {
        last -= 1;
    }
    first..=last
}

/// The characters of line `k` (without its line end).
fn line_chars<'a>(chars: &'a [char], starts: &[usize], k: usize) -> &'a [char] {
    let end = starts.get(k + 1).map_or(chars.len(), |&e| e - 1);
    &chars[starts[k]..end]
}

fn leading_ws(line: &[char]) -> usize {
    line.iter().take_while(|c| **c == ' ' || **c == '\t').count()
}

fn is_blank(line: &[char]) -> bool {
    line.iter().all(|c| c.is_whitespace())
}

/// The selected lines (or the cursor's) indented by one level; blank lines of a selection stay empty.
pub fn indent_lines(text: &str, sel: (usize, usize)) -> Edited {
    let chars: Vec<char> = text.chars().collect();
    let starts = line_starts(&chars);
    let lines = touched(&starts, sel);
    let several = lines.start() != lines.end();
    let changes: Vec<Change> =
        lines.filter(|&k| !several || !is_blank(line_chars(&chars, &starts, k))).map(|k| Change { at: starts[k], del: 0, ins: " ".repeat(INDENT) }).collect();
    apply(&chars, &changes, sel)
}

/// The selected lines (or the cursor's) dedented by one level: up to four spaces, or one tab.
pub fn dedent_lines(text: &str, sel: (usize, usize)) -> Edited {
    let chars: Vec<char> = text.chars().collect();
    let starts = line_starts(&chars);
    let changes: Vec<Change> = touched(&starts, sel)
        .filter_map(|k| {
            let line = line_chars(&chars, &starts, k);
            let del = if line.first() == Some(&'\t') { 1 } else { line.iter().take(INDENT).take_while(|c| **c == ' ').count() };
            (del > 0).then(|| Change { at: starts[k], del, ins: String::new() })
        })
        .collect();
    apply(&chars, &changes, sel)
}

/// Tab: with a selection the lines are indented; without, spaces up to the next indentation stop.
pub fn tab(text: &str, sel: (usize, usize)) -> Edited {
    if sel.0 != sel.1 {
        return indent_lines(text, sel);
    }
    let chars: Vec<char> = text.chars().collect();
    let starts = line_starts(&chars);
    let k = starts.partition_point(|&s| s <= sel.0) - 1;
    let col = sel.0 - starts[k];
    apply(&chars, &[Change { at: sel.0, del: 0, ins: " ".repeat(INDENT - col % INDENT) }], sel)
}

/// Enter: the selection replaced by a line end and the indentation the new line needs.
pub fn newline(text: &str, sel: (usize, usize), lang: Lang) -> Edited {
    let chars: Vec<char> = text.chars().collect();
    let starts = line_starts(&chars);
    let k = starts.partition_point(|&s| s <= sel.0) - 1;
    let before: String = chars[starts[k]..sel.0].iter().collect();
    let ws = leading_ws(&chars[starts[k]..sel.0]);
    let mut indent: String = chars[starts[k]..starts[k] + ws].iter().collect();
    // the code before the cursor, its comment left out
    let code = match tokens(&before, lang).iter().find(|(_, kind)| matches!(kind, Kind::Comment | Kind::Annotation)) {
        Some((r, _)) => &before[..r.start],
        None => &before[..],
    };
    let code = code.trim();
    if code.ends_with([':', '(', '[', '{']) {
        indent.push_str(&" ".repeat(INDENT));
    } else if lang == Lang::Python && ws >= INDENT && ["return", "pass", "break", "continue", "raise"].iter().any(|w| code == *w || code.starts_with(&format!("{w} ")) || code.starts_with(&format!("{w}("))) {
        let cut = if indent.ends_with('\t') { 1 } else { INDENT };
        indent.truncate(indent.len() - cut.min(indent.len()));
    }
    let ins = format!("\n{indent}");
    let n = ins.chars().count();
    let e = apply(&chars, &[Change { at: sel.0, del: sel.1 - sel.0, ins }], (sel.0, sel.0));
    Edited { sel: (sel.0 + n, sel.0 + n), ..e }
}

/// The comment marker of the language.
fn comment_marker(lang: Lang) -> &'static str {
    match lang {
        Lang::Wgsl => "//",
        Lang::Python => "#",
    }
}

/// Ctrl+/: the lines touched commented at their common indentation, or uncommented when every
/// non-blank one already is (the marker and one space after it removed).
pub fn toggle_comment(text: &str, sel: (usize, usize), lang: Lang) -> Edited {
    let chars: Vec<char> = text.chars().collect();
    let starts = line_starts(&chars);
    let marker: Vec<char> = comment_marker(lang).chars().collect();
    let lines: Vec<usize> = touched(&starts, sel).collect();
    let code: Vec<usize> = lines.iter().copied().filter(|&k| !is_blank(line_chars(&chars, &starts, k))).collect();
    let commented = |k: usize| {
        let l = line_chars(&chars, &starts, k);
        l[leading_ws(l)..].starts_with(&marker)
    };
    let changes: Vec<Change> = if code.is_empty() {
        // only blank lines: a comment started at the cursor's line
        let k = lines[0];
        vec![Change { at: starts[k] + line_chars(&chars, &starts, k).len(), del: 0, ins: format!("{} ", comment_marker(lang)) }]
    } else if code.iter().all(|&k| commented(k)) {
        code.iter()
            .map(|&k| {
                let l = line_chars(&chars, &starts, k);
                let ws = leading_ws(l);
                let space = usize::from(l.get(ws + marker.len()) == Some(&' '));
                Change { at: starts[k] + ws, del: marker.len() + space, ins: String::new() }
            })
            .collect()
    } else {
        let col = code.iter().map(|&k| leading_ws(line_chars(&chars, &starts, k))).min().unwrap_or(0);
        code.iter().map(|&k| Change { at: starts[k] + col, del: 0, ins: format!("{} ", comment_marker(lang)) }).collect()
    };
    apply(&chars, &changes, sel)
}

/// Runs an editing command on the text.
pub fn run_op(text: &str, sel: (usize, usize), op: Op, lang: Lang) -> Edited {
    match op {
        Op::Tab => tab(text, sel),
        Op::Dedent | Op::DedentBlock => dedent_lines(text, sel),
        Op::IndentBlock => indent_lines(text, sel),
        Op::Newline => newline(text, sel, lang),
        Op::Comment => toggle_comment(text, sel, lang),
    }
}

/// The text-editing command of a key press (Tab, Shift+Tab, Enter), if it is one.
fn op_of_key(key: egui::Key, m: egui::Modifiers) -> Option<Op> {
    if m.alt || m.command {
        return None;
    }
    match key {
        egui::Key::Tab if m.shift => Some(Op::Dedent),
        egui::Key::Tab => Some(Op::Tab),
        egui::Key::Enter => Some(Op::Newline),
        _ => None,
    }
}

/// The editor's own keys, taken out of the input before its text field sees them (only while it
/// has the focus): the text keys Tab, Shift+Tab and Enter, and the Script editor actions of the
/// keyboard shortcuts (indent, dedent, comment the lines; Ctrl+Shift+] / Ctrl+Shift+[ / Ctrl+/
/// by default).
fn handle_code_keys(ui: &egui::Ui, id: egui::Id) -> Vec<Op> {
    use crate::shortcuts::{consume, Act};
    if !ui.memory(|m| m.has_focus(id)) {
        return Vec::new();
    }
    ui.input_mut(|i| {
        let mut ops: Vec<Op> = [(Act::IndentLines, Op::IndentBlock), (Act::DedentLines, Op::DedentBlock), (Act::CommentLines, Op::Comment)]
            .into_iter()
            .filter(|(a, _)| consume(i, *a))
            .map(|(_, op)| op)
            .collect();
        i.events.retain(|e| match e {
            egui::Event::Key { key, pressed, modifiers, .. } => match op_of_key(*key, *modifiers) {
                Some(op) => {
                    if *pressed {
                        ops.push(op);
                    }
                    false
                }
                None => true,
            },
            _ => true,
        });
        ops
    })
}

/// The selection of the text field `id` (characters, start ≤ end; the end of the text when none).
pub fn selection(ctx: &egui::Context, id: egui::Id, text: &str) -> (usize, usize) {
    match egui::TextEdit::load_state(ctx, id).and_then(|s| s.cursor.char_range()) {
        Some(r) => {
            let (a, b) = (r.primary.index.0, r.secondary.index.0);
            (a.min(b), a.max(b))
        }
        None => {
            let n = text.chars().count();
            (n, n)
        }
    }
}

/// Runs an editing command on the text field `id` (its keys, or a menu entry): the text and its
/// selection changed. Undone with Ctrl+Z like typing.
pub fn edit(ctx: &egui::Context, id: egui::Id, text: &mut String, op: Op, lang: Lang) {
    let sel = selection(ctx, id, text);
    let e = run_op(text, sel, op, lang);
    *text = e.text;
    let mut state = egui::text_edit::TextEditState::load(ctx, id).unwrap_or_default();
    let range = if e.sel.0 == e.sel.1 { CCursorRange::one(CCursor::new(e.sel.0)) } else { CCursorRange::two(CCursor::new(e.sel.0), CCursor::new(e.sel.1)) };
    state.cursor.set_char_range(Some(range));
    state.store(ctx, id);
}

/// The editor: `id` names its state (cursor, focus); `error_lines` are tinted; `goto_line`
/// puts the cursor at the start of that line and gives the field the focus. Returns the text
/// field's response (`changed()` when the code was edited).
pub fn show(
    ui: &mut egui::Ui,
    id: egui::Id,
    text: &mut String,
    lang: Lang,
    error_lines: &[usize],
    goto_line: Option<usize>,
    min_rows: usize,
) -> egui::Response {
    let ops = handle_code_keys(ui, id);
    for &op in &ops {
        edit(ui.ctx(), id, text, op, lang);
    }
    let font = egui::TextStyle::Monospace.resolve(ui.style());
    let dark = ui.visuals().dark_mode;
    let lines = text.lines().count().max(1) + usize::from(text.ends_with('\n'));
    let rows = lines.max(min_rows);
    if let Some(line) = goto_line {
        let mut state = egui::text_edit::TextEditState::load(ui.ctx(), id).unwrap_or_default();
        state.cursor.set_char_range(Some(CCursorRange::one(CCursor::new(line_start_char(text, line)))));
        state.store(ui.ctx(), id);
        ui.memory_mut(|m| m.request_focus(id));
    }
    let mut layouter = |ui: &egui::Ui, buf: &dyn egui::TextBuffer, _wrap: f32| {
        let job = layout(buf.as_str(), lang, error_lines, font.clone(), dark);
        ui.fonts_mut(|f| f.layout_job(job))
    };
    let mut out = None;
    egui::Frame::new().fill(ui.visuals().extreme_bg_color).corner_radius(3.0).show(ui, |ui| {
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            // line numbers, level with the lines (the field's margin above the first one)
            let numbers: String = (1..=rows).map(|k| format!("{k:>3}")).collect::<Vec<_>>().join("\n");
            let gutter = egui::Label::new(egui::RichText::new(numbers).font(font.clone()).color(ui.visuals().weak_text_color())).selectable(false);
            ui.vertical(|ui| {
                ui.add_space(ui.spacing().button_padding.y.max(2.0));
                ui.add(gutter);
            });
            egui::ScrollArea::horizontal().id_salt(id.with("scroll")).auto_shrink([false, true]).show(ui, |ui| {
                let te = egui::TextEdit::multiline(text)
                    .id(id)
                    .code_editor()
                    .desired_rows(rows)
                    .desired_width(f32::INFINITY)
                    .lock_focus(true)
                    .frame(egui::Frame::NONE)
                    .layouter(&mut layouter);
                out = Some(ui.add(te));
            });
        });
    });
    let mut r = out.unwrap_or_else(|| ui.label(""));
    if !ops.is_empty() {
        r.mark_changed();
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Text with `|` marking the cursor or `[` `]` a selection, as (text, selection).
    fn at(marked: &str) -> (String, (usize, usize)) {
        let mut text = String::new();
        let (mut a, mut b) = (None, None);
        for c in marked.chars() {
            match c {
                '|' => (a, b) = (Some(text.chars().count()), Some(text.chars().count())),
                '[' => a = Some(text.chars().count()),
                ']' => b = Some(text.chars().count()),
                _ => text.push(c),
            }
        }
        (text, (a.unwrap(), b.unwrap()))
    }

    fn marked(e: &Edited) -> String {
        let mut out = String::new();
        for (i, c) in e.text.chars().chain(std::iter::once('\0')).enumerate() {
            if e.sel.0 == e.sel.1 && i == e.sel.0 {
                out.push('|');
            } else if i == e.sel.0 {
                out.push('[');
            } else if i == e.sel.1 {
                out.push(']');
            }
            if c != '\0' {
                out.push(c);
            }
        }
        out
    }

    fn op(m: &str, op: Op) -> String {
        let (t, sel) = at(m);
        marked(&run_op(&t, sel, op, Lang::Python))
    }

    #[test]
    fn tab_and_dedent() {
        // Tab without a selection: spaces up to the next stop
        assert_eq!(op("ab|c", Op::Tab), "ab  |c");
        assert_eq!(op("|x", Op::Tab), "    |x");
        // Tab with a selection: every line touched indented, the selection kept on them
        assert_eq!(op("[a\nb]\nc", Op::Tab), "[    a\n    b]\nc");
        // a selection ending at the start of a line leaves that line alone; blank lines stay empty
        assert_eq!(op("[a\n\nb\n]c", Op::Tab), "[    a\n\n    b\n]c");
        assert_eq!(op("x[y\nz]", Op::IndentBlock), "    x[y\n    z]");
        // Ctrl+Shift+] without a selection: the cursor's line
        assert_eq!(op("a\nb|c", Op::IndentBlock), "a\n    b|c");
        // Shift+Tab: one level off each line (fewer spaces, or a tab), the cursor following
        assert_eq!(op("      a|b", Op::Dedent), "  a|b");
        assert_eq!(op("  a|b", Op::Dedent), "a|b");
        assert_eq!(op("\t\ta|", Op::DedentBlock), "\ta|");
        assert_eq!(op("[    a\n  b\nc]", Op::Dedent), "[a\nb\nc]");
        // the cursor inside the removed indentation goes to the line start
        assert_eq!(op("  |  a", Op::Dedent), "|a");
        assert_eq!(op("é|", Op::Dedent), "é|");
    }

    #[test]
    fn newline_keeps_the_indentation() {
        assert_eq!(op("    x = 1|", Op::Newline), "    x = 1\n    |");
        assert_eq!(op("def f(x):|", Op::Newline), "def f(x):\n    |");
        assert_eq!(op("    if a:  # why|", Op::Newline), "    if a:  # why\n        |");
        assert_eq!(op("x = f(|", Op::Newline), "x = f(\n    |");
        assert_eq!(op("    return x|", Op::Newline), "    return x\n|");
        assert_eq!(op("        pass|", Op::Newline), "        pass\n    |");
        assert_eq!(op("    returned = 1|", Op::Newline), "    returned = 1\n    |");
        // the selection is replaced; the indentation is the one before the cursor
        assert_eq!(op("  a[bc]d", Op::Newline), "  a\n  |d");
        assert_eq!(op("  |  a", Op::Newline), "  \n  |  a");
        // WGSL: a brace opens a level, a comment does not
        let (t, sel) = at("fn f() {|");
        assert_eq!(marked(&newline(&t, sel, Lang::Wgsl)), "fn f() {\n    |");
        let (t, sel) = at("  let a = 1; // x {|");
        assert_eq!(marked(&newline(&t, sel, Lang::Wgsl)), "  let a = 1; // x {\n  |");
    }

    #[test]
    fn comment_toggle() {
        // commented at the lines' common indentation, blank lines left alone
        assert_eq!(op("[  a\n\n    b]", Op::Comment), "[  # a\n\n  #   b]");
        // all commented: uncommented (the marker and one space)
        assert_eq!(op("[  # a\n\n  #   b]", Op::Comment), "[  a\n\n    b]");
        assert_eq!(op("#x|", Op::Comment), "x|");
        // a mix: everything commented
        assert_eq!(op("[# a\nb]", Op::Comment), "[# # a\n# b]");
        assert_eq!(op("ab|", Op::Comment), "# ab|");
        let (t, sel) = at("  x|");
        assert_eq!(marked(&toggle_comment(&t, sel, Lang::Wgsl)), "  // x|");
        assert_eq!(op("|", Op::Comment), "# |");
    }

    #[test]
    fn editor_keys() {
        use egui::{Key, Modifiers as M};
        assert_eq!(op_of_key(Key::Tab, M::NONE), Some(Op::Tab));
        assert_eq!(op_of_key(Key::Tab, M::SHIFT), Some(Op::Dedent));
        assert_eq!(op_of_key(Key::Enter, M::NONE), Some(Op::Newline));
        assert_eq!(op_of_key(Key::Enter, M::SHIFT), Some(Op::Newline));
        // Ctrl+Enter runs the script, Alt combinations and other keys are left alone
        assert_eq!(op_of_key(Key::Enter, M::COMMAND), None);
        assert_eq!(op_of_key(Key::Tab, M::ALT), None);
        assert_eq!(op_of_key(Key::Slash, M::NONE), None);
    }

    #[test]
    fn wgsl_tokens() {
        let src = "// @input A\nfn kernel(p: vec2<i32>) -> vec4<f32> { // note\n    return vec4<f32>(1.5e-3); /* c */\n}";
        let t = tokens(src, Lang::Wgsl);
        let kind = |s: &str| t.iter().find(|(r, _)| &src[r.clone()] == s).map(|x| x.1);
        assert_eq!(kind("// @input A"), Some(Kind::Annotation));
        assert_eq!(kind("fn"), Some(Kind::Keyword));
        assert_eq!(kind("vec2"), Some(Kind::Type));
        assert_eq!(kind("1.5e-3"), Some(Kind::Number));
        assert_eq!(kind("// note"), Some(Kind::Comment));
        assert_eq!(kind("/* c */"), Some(Kind::Comment));
        // every byte covered once, in order
        let mut at = 0;
        for (r, _) in &t {
            assert_eq!(r.start, at);
            at = r.end;
        }
        assert_eq!(at, src.len());
    }

    #[test]
    fn python_tokens_and_lines() {
        let src = "def f(x):  # é\n    return \"a # b\" + '''c\nd''' + 3\n";
        let t = tokens(src, Lang::Python);
        let kind = |s: &str| t.iter().find(|(r, _)| &src[r.clone()] == s).map(|x| x.1);
        assert_eq!(kind("def"), Some(Kind::Keyword));
        assert_eq!(kind("# é"), Some(Kind::Comment));
        assert_eq!(kind("\"a # b\""), Some(Kind::String));
        assert_eq!(kind("'''c\nd'''"), Some(Kind::String));
        assert_eq!(kind("3"), Some(Kind::Number));
        assert_eq!(line_start_char("ab\né\ncd", 3), 5);
        assert_eq!(line_start_char("ab", 1), 0);
        // the layout keeps the text whole, error lines included
        let job = layout(src, Lang::Python, &[2], egui::FontId::monospace(12.0), true);
        assert_eq!(job.text, src);
        assert!(job.sections.iter().any(|s| s.format.background != Color32::TRANSPARENT));
    }
}
