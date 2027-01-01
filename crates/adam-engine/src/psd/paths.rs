//! Paths in a PSD / PSB, as the file format specification describes them: the saved paths (image
//! resources 2000–2997, the path's name as the resource's name), the Work Path (1025), the
//! clipping path's name (2999) and a layer's vector mask (the `vmsk` / `vsms` tagged blocks).
//!
//! A path is a list of 26-byte records: a fill rule record (6), the initial fill rule (8), then for
//! each subpath a length record (0 closed, 3 open) followed by its Bézier knots (1 / 2 closed, 4 / 5
//! open; linked or not), each knot three points (the control point entering it, the anchor, the
//! control point leaving it), each point vertical then horizontal, signed fixed point 8.24 as a
//! share of the document's height and width. The length record also carries the subpath's
//! operation in the shapes' combination (bytes 4–5): 1 combine, 2 subtract, 3 intersect, 0
//! exclude (files of before the operations: 0 everywhere, read as combine).
//!
//! Here the points are in document pixels (x right, y down).

use anyhow::Result;

/// A Bézier knot: its anchor and its two control points, in document pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Knot {
    /// The control point entering the knot.
    pub before: [f64; 2],
    pub anchor: [f64; 2],
    /// The control point leaving it.
    pub after: [f64; 2],
    /// Its control points move together (a smooth point).
    pub linked: bool,
}

/// The subpath's operation in the combination of the path's shapes.
pub const OP_EXCLUDE: i16 = 0;
pub const OP_COMBINE: i16 = 1;
pub const OP_SUBTRACT: i16 = 2;
pub const OP_INTERSECT: i16 = 3;

#[derive(Clone, Debug, PartialEq)]
pub struct SubPath {
    pub closed: bool,
    /// `OP_COMBINE`, `OP_SUBTRACT`… (the length record's bytes 4–5).
    pub op: i16,
    pub knots: Vec<Knot>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PathData {
    pub subpaths: Vec<SubPath>,
    /// The initial fill rule record: the fill starts with every pixel.
    pub fill_all: bool,
}

/// A layer's vector mask (`vmsk` / `vsms`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VectorMask {
    pub path: PathData,
    pub invert: bool,
    /// Not linked to the layer (moves on its own).
    pub unlinked: bool,
    pub disabled: bool,
}

/// The document's paths (image resources).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DocPaths {
    /// The Work Path (1025).
    pub work: Option<PathData>,
    /// The saved paths in their order (2000…), each with its name.
    pub saved: Vec<(String, PathData)>,
    /// The clipping path (2999): the saved path's name and its flatness in device pixels (0: the
    /// printer's).
    pub clipping: Option<(String, f32)>,
}

impl DocPaths {
    pub fn is_empty(&self) -> bool {
        self.work.is_none() && self.saved.is_empty() && self.clipping.is_none()
    }
}

pub const RES_WORK_PATH: u16 = 1025;
pub const RES_FIRST_PATH: u16 = 2000;
pub const RES_LAST_PATH: u16 = 2997;
pub const RES_CLIPPING: u16 = 2999;

const ONE: f64 = (1u32 << 24) as f64;

fn fixed(b: &[u8]) -> f64 {
    i32::from_be_bytes([b[0], b[1], b[2], b[3]]) as f64 / ONE
}

fn put_fixed(out: &mut Vec<u8>, v: f64) {
    let v = (v * ONE).round().clamp(i32::MIN as f64, i32::MAX as f64) as i32;
    out.extend(v.to_be_bytes());
}

/// A path's records (`d`, a multiple of 26 bytes; a cut record at the end is left out) in a
/// document of `w` × `h` pixels.
pub fn parse(d: &[u8], w: u32, h: u32) -> PathData {
    let (w, h) = (w as f64, h as f64);
    let mut out = PathData::default();
    // knots still due in the subpath being read
    let mut due = 0usize;
    for r in d.as_chunks::<26>().0 {
        let sel = u16::from_be_bytes([r[0], r[1]]);
        match sel {
            0 | 3 => {
                due = u16::from_be_bytes([r[2], r[3]]) as usize;
                let op = i16::from_be_bytes([r[4], r[5]]);
                // (no room made for the count: a damaged file can announce 65535 knots every 26 bytes)
                out.subpaths.push(SubPath { closed: sel == 0, op, knots: Vec::new() });
            }
            1 | 2 | 4 | 5 => {
                let Some(sp) = out.subpaths.last_mut().filter(|_| due > 0) else { continue };
                let pt = |k: usize| {
                    let at = 2 + k * 8;
                    [fixed(&r[at + 4..at + 8]) * w, fixed(&r[at..at + 4]) * h]
                };
                sp.knots.push(Knot { before: pt(0), anchor: pt(1), after: pt(2), linked: sel == 1 || sel == 4 });
                due -= 1;
            }
            8 => out.fill_all = u16::from_be_bytes([r[2], r[3]]) == 1,
            _ => {}
        }
    }
    out.subpaths.retain(|s| !s.knots.is_empty());
    out
}

/// The records of `p` in a document of `w` × `h` pixels.
pub fn encode(p: &PathData, w: u32, h: u32) -> Vec<u8> {
    let (w, h) = (w.max(1) as f64, h.max(1) as f64);
    let mut out = Vec::with_capacity(26 * (2 + p.subpaths.iter().map(|s| 1 + s.knots.len()).sum::<usize>()));
    let record = |out: &mut Vec<u8>, sel: u16, body: &[u8]| {
        out.extend(sel.to_be_bytes());
        out.extend(body);
        out.extend(std::iter::repeat_n(0u8, 24 - body.len()));
    };
    record(&mut out, 6, &[]);
    record(&mut out, 8, &(p.fill_all as u16).to_be_bytes());
    for sp in p.subpaths.iter().filter(|s| !s.knots.is_empty()) {
        let mut len = (sp.knots.len().min(u16::MAX as usize) as u16).to_be_bytes().to_vec();
        len.extend(sp.op.to_be_bytes());
        len.extend(1u16.to_be_bytes());
        record(&mut out, if sp.closed { 0 } else { 3 }, &len);
        for k in sp.knots.iter().take(u16::MAX as usize) {
            let sel = match (sp.closed, k.linked) {
                (true, true) => 1,
                (true, false) => 2,
                (false, true) => 4,
                (false, false) => 5,
            };
            let mut b = Vec::with_capacity(24);
            for q in [k.before, k.anchor, k.after] {
                put_fixed(&mut b, q[1] / h);
                put_fixed(&mut b, q[0] / w);
            }
            record(&mut out, sel, &b);
        }
    }
    out
}

/// A `vmsk` / `vsms` block's data.
pub fn parse_vector_mask(d: &[u8], w: u32, h: u32) -> Option<VectorMask> {
    if d.len() < 8 {
        return None;
    }
    let flags = u32::from_be_bytes([d[4], d[5], d[6], d[7]]);
    Some(VectorMask { path: parse(&d[8..], w, h), invert: flags & 1 != 0, unlinked: flags & 2 != 0, disabled: flags & 4 != 0 })
}

pub fn encode_vector_mask(m: &VectorMask, w: u32, h: u32) -> Vec<u8> {
    let mut out = 3u32.to_be_bytes().to_vec();
    out.extend((m.invert as u32 | (m.unlinked as u32) << 1 | (m.disabled as u32) << 2).to_be_bytes());
    out.extend(encode(&m.path, w, h));
    out
}

/// A resource's name (a Pascal string in the system's 8-bit encoding: Windows-1252, read as
/// Latin-1).
pub(crate) fn name_of(b: &[u8]) -> String {
    b.iter().map(|&c| c as char).collect()
}

/// A name as a resource's Pascal string bytes (without its length): Latin-1, `?` for the others,
/// 255 at most.
pub(crate) fn name_bytes(s: &str) -> Vec<u8> {
    s.chars().map(|c| if (c as u32) < 256 { c as u8 } else { b'?' }).take(255).collect()
}

/// The clipping path resource: its path's name, its flatness (fixed 16.16), its fill rule.
pub fn parse_clipping(d: &[u8]) -> Option<(String, f32)> {
    let n = *d.first()? as usize;
    let name = name_of(d.get(1..1 + n)?);
    let flat = d.get(1 + n..5 + n).map(|v| i32::from_be_bytes(v.try_into().unwrap()) as f32 / 65536.0).unwrap_or(0.0);
    (!name.is_empty()).then_some((name, flat.max(0.0)))
}

pub fn encode_clipping(name: &str, flatness: f32) -> Vec<u8> {
    let b = name_bytes(name);
    let mut out = vec![b.len() as u8];
    out.extend(&b);
    out.extend((((flatness.max(0.0) as f64) * 65536.0).round() as i32).to_be_bytes());
    // fill rule: 0, the same (ignored by the reader the format was made for)
    out.extend(0u16.to_be_bytes());
    out
}

/// The paths of a whole file (or of its start: the image resources come before the layers).
pub fn paths(b: &[u8]) -> Result<DocPaths> {
    let h = super::header(b)?;
    let mut out = DocPaths::default();
    let mut saved: Vec<(u16, String, PathData)> = Vec::new();
    super::each_resource(b, |id, name, data| match id {
        RES_WORK_PATH => out.work = Some(parse(data, h.width, h.height)),
        RES_FIRST_PATH..=RES_LAST_PATH => saved.push((id, name_of(name), parse(data, h.width, h.height))),
        RES_CLIPPING => out.clipping = parse_clipping(data),
        _ => {}
    })?;
    saved.sort_by_key(|s| s.0);
    out.saved = saved.into_iter().map(|(_, n, p)| (n, p)).collect();
    if out.clipping.as_ref().is_some_and(|c| !out.saved.iter().any(|s| s.0 == c.0)) {
        out.clipping = None;
    }
    Ok(out)
}

/// `paths` of a file read from its start only.
pub fn paths_of_file(path: &std::path::Path) -> Result<DocPaths> {
    super::from_start(path, paths)
}

/// The image resources of `p` (appended to `res`), for a document of `w` × `h`.
pub(crate) fn resources(res: &mut Vec<u8>, p: &DocPaths, w: u32, h: u32) {
    for (k, (name, data)) in p.saved.iter().enumerate().take((RES_LAST_PATH - RES_FIRST_PATH + 1) as usize) {
        super::write::resource_named(res, RES_FIRST_PATH + k as u16, &name_bytes(name), &encode(data, w, h));
    }
    if let Some(work) = &p.work {
        super::write::resource_named(res, RES_WORK_PATH, &[], &encode(work, w, h));
    }
    if let Some((name, flat)) = p.clipping.as_ref().filter(|c| p.saved.iter().any(|s| s.0 == c.0)) {
        super::write::resource_named(res, RES_CLIPPING, &[], &encode_clipping(name, *flat));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn knot(x: f64, y: f64, dx: f64, dy: f64, linked: bool) -> Knot {
        Knot { before: [x - dx, y - dy], anchor: [x, y], after: [x + dx, y + dy], linked }
    }

    fn sample() -> PathData {
        PathData {
            subpaths: vec![
                SubPath {
                    closed: true,
                    op: OP_COMBINE,
                    knots: vec![knot(10.0, 20.0, 5.0, 0.0, true), knot(300.0, 40.5, 0.0, 0.0, true), knot(150.25, 180.0, -12.0, 7.0, false)],
                },
                SubPath {
                    closed: true,
                    op: OP_SUBTRACT,
                    knots: vec![knot(50.0, 60.0, 0.0, 0.0, true), knot(70.0, 60.0, 0.0, 0.0, true), knot(60.0, 80.0, 0.0, 0.0, true)],
                },
                SubPath { closed: false, op: OP_EXCLUDE, knots: vec![knot(-20.0, 5.0, 3.0, 3.0, true), knot(420.0, 210.0, 0.0, 0.0, false)] },
            ],
            fill_all: false,
        }
    }

    fn near(a: &PathData, b: &PathData) {
        assert_eq!(a.subpaths.len(), b.subpaths.len());
        assert_eq!(a.fill_all, b.fill_all);
        for (s, t) in a.subpaths.iter().zip(&b.subpaths) {
            assert_eq!((s.closed, s.op, s.knots.len()), (t.closed, t.op, t.knots.len()));
            for (k, l) in s.knots.iter().zip(&t.knots) {
                assert_eq!(k.linked, l.linked);
                for (p, q) in [(k.before, l.before), (k.anchor, l.anchor), (k.after, l.after)] {
                    assert!((p[0] - q[0]).abs() < 1e-4 && (p[1] - q[1]).abs() < 1e-4, "{p:?} {q:?}");
                }
            }
        }
    }

    #[test]
    fn a_path_comes_back_from_its_records() {
        let p = sample();
        let d = encode(&p, 400, 200);
        assert_eq!(d.len(), 26 * (2 + 4 + 4 + 3));
        // the fill rule record first, the initial fill rule after it
        assert_eq!((&d[..2], &d[26..28]), (&[0u8, 6][..], &[0u8, 8][..]));
        // the first subpath's length record: closed, 3 knots, combine
        assert_eq!(&d[52..58], &[0, 0, 0, 3, 0, 1]);
        // its first knot: vertical then horizontal, a share of the size in 8.24
        let anchor_y = i32::from_be_bytes(d[78 + 2 + 8..78 + 2 + 12].try_into().unwrap());
        assert_eq!(anchor_y, (20.0 / 200.0 * ONE).round() as i32);
        near(&parse(&d, 400, 200), &p);
        // another size: the same shares
        let q = parse(&d, 800, 400);
        let a = q.subpaths[0].knots[0].anchor;
        assert!((a[0] - 20.0).abs() < 1e-4 && (a[1] - 40.0).abs() < 1e-4, "{a:?}");
    }

    /// The records the reference wrote (a file of its own: an open path of two knots, a vector
    /// mask's closed subpath of corner points), read as it shows them.
    #[test]
    fn the_references_records_are_read() {
        let hex = |s: &str| (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect::<Vec<u8>>();
        let mut d = Vec::new();
        d.extend(hex("0006000000000000000000000000000000000000000000000000"));
        d.extend(hex("0008000000000000000000000000000000000000000000000000"));
        d.extend(hex("0003000200000001000000000000000000000000000000000000"));
        // knots: (before, anchor, after), each y then x
        let k = |sel: u16, pts: [[f64; 2]; 3], w: f64, h: f64| {
            let mut r = sel.to_be_bytes().to_vec();
            for p in pts {
                r.extend(((p[1] / h * ONE).round() as i32).to_be_bytes());
                r.extend(((p[0] / w * ONE).round() as i32).to_be_bytes());
            }
            r
        };
        d.extend(k(4, [[-579.43, 544.36], [214.0, 421.0], [962.78, 304.58]], 2635.0, 1290.0));
        d.extend(k(4, [[1608.31, 424.01], [2122.0, 570.0], [2635.69, 715.99]], 2635.0, 1290.0));
        let p = parse(&d, 2635, 1290);
        assert_eq!(p.subpaths.len(), 1);
        let s = &p.subpaths[0];
        assert!(!s.closed && s.op == OP_EXCLUDE && s.knots.len() == 2 && s.knots.iter().all(|k| k.linked));
        assert!((s.knots[1].anchor[0] - 2122.0).abs() < 1e-3 && (s.knots[1].anchor[1] - 570.0).abs() < 1e-3);
        // a vector mask block: version 3, no flags, its path
        let mut v = 3u32.to_be_bytes().to_vec();
        v.extend(0u32.to_be_bytes());
        v.extend(&d);
        let m = parse_vector_mask(&v, 2635, 1290).unwrap();
        assert!(!m.invert && !m.disabled && m.path == p);
        assert_eq!(encode_vector_mask(&m, 2635, 1290)[..8], v[..8]);
    }

    #[test]
    fn records_cut_short_or_out_of_order_are_left_out() {
        let d = encode(&sample(), 400, 200);
        // cut in the middle of a record: the whole records read
        let p = parse(&d[..d.len() - 10], 400, 200);
        assert_eq!(p.subpaths[2].knots.len(), 1);
        // a knot before any length record: left out
        let mut e = d[78..104].to_vec();
        e.extend(&d);
        near(&parse(&e, 400, 200), &sample());
        assert_eq!(parse(&[], 10, 10), PathData::default());
    }

    /// The count of a length record is not trusted: the memory follows the knots there are.
    #[test]
    fn a_damaged_count_asks_for_no_memory() {
        let one = |x: f64| SubPath { closed: true, op: OP_COMBINE, knots: vec![knot(x, 1.0, 0.0, 0.0, true)] };
        let mut d = encode(&PathData { subpaths: (0..50).map(|i| one(i as f64)).collect(), fill_all: false }, 400, 200);
        // after the two fill rule records, a length record and its knot in turn
        for r in d.as_chunks_mut::<26>().0[2..].iter_mut().step_by(2) {
            assert_eq!(r[..4], [0, 0, 0, 1]);
            r[2..4].copy_from_slice(&[255, 255]);
        }
        let p = parse(&d, 400, 200);
        assert_eq!(p.subpaths.len(), 50);
        assert!(p.subpaths.iter().all(|s| s.knots.len() == 1 && s.knots.capacity() < 64));
    }

    #[test]
    fn the_clipping_path_and_the_flags() {
        let c = encode_clipping("Path 1", 2.5);
        assert_eq!(c[0], 6);
        assert_eq!(parse_clipping(&c), Some(("Path 1".into(), 2.5)));
        assert_eq!(parse_clipping(&[0]), None);
        // a name of before the flatness: read alone
        assert_eq!(parse_clipping(b"\x03abc"), Some(("abc".into(), 0.0)));
        let m = VectorMask { path: sample(), invert: true, unlinked: false, disabled: true };
        let d = encode_vector_mask(&m, 400, 200);
        assert_eq!(&d[..8], &[0, 0, 0, 3, 0, 0, 0, 5]);
        let back = parse_vector_mask(&d, 400, 200).unwrap();
        assert!(back.invert && back.disabled && !back.unlinked);
        near(&back.path, &m.path);
        assert_eq!(name_bytes("Tracé 1"), b"Trac\xe9 1");
        assert_eq!(name_of(b"Trac\xe9 1"), "Tracé 1");
    }
}
