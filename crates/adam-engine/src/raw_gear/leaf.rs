//! The orientation of Leaf backs' files (Aptus, Valeo…). They store the sensor as it lies in the
//! back and say how to turn it in their own metadata (packets "PKTS": "ImgProf_rotation_angle",
//! in degrees), not in EXIF: read without it, a picture taken upright shows on its side.
//! Each packet: "PKTS", a version (u32, big-endian), its name (40 bytes, NUL-padded), the size
//! of its value (u32, big-endian), then its value (text).

use std::io::Read;
use std::path::Path;

use crate::raw::RawMeta;

/// How far into the file the packets are looked for (they sit near its start).
const HEAD: u64 = 256 * 1024;
const NAME: usize = 40;

/// The value of the packet `name` in `bytes`, if there is one.
fn packet<'a>(bytes: &'a [u8], name: &str) -> Option<&'a [u8]> {
    let mut i = 0;
    while let Some(k) = bytes[i..].windows(4).position(|w| w == b"PKTS") {
        let at = i + k;
        let n = at + 8;
        let s = n + NAME;
        if s + 4 > bytes.len() {
            return None;
        }
        let size = u32::from_be_bytes(bytes[s..s + 4].try_into().ok()?) as usize;
        let v = s + 4;
        let end = name.len().min(NAME);
        if bytes[n..n + end] == name.as_bytes()[..end] && bytes.get(n + end).is_none_or(|&b| b == 0) {
            return bytes.get(v..v + size);
        }
        i = at + 4;
    }
    None
}

/// The EXIF orientation (1, 3, 6, 8) a Leaf file's packets ask for: its rotation angle, a quarter
/// turn clockwise for 90 (seen on an Aptus 22's files: the picture then stands as it was shot).
fn orientation_of(bytes: &[u8]) -> Option<u16> {
    let v = packet(bytes, "ImgProf_rotation_angle")?;
    let text: String = v.iter().take_while(|&&b| b != 0).map(|&b| b as char).collect();
    match text.trim().parse::<i32>().ok()?.rem_euclid(360) {
        0 => Some(1),
        90 => Some(6),
        180 => Some(3),
        270 => Some(8),
        _ => None,
    }
}

/// The orientation of the Leaf file at `path`, read from its packets.
fn orientation_at(path: &Path) -> Option<u16> {
    let mut head = Vec::new();
    std::fs::File::open(path).ok()?.take(HEAD).read_to_end(&mut head).ok()?;
    orientation_of(&head)
}

/// The quads (`meta`'s size) turned as EXIF `o` says (6 a quarter turn clockwise, 8 the other
/// way, 3 a half turn), the colours' places in the quad with them, as the engine turns the files
/// whose EXIF says it.
fn turned(mut meta: RawMeta, quads: Vec<[f32; 4]>, o: u16) -> (RawMeta, Vec<[f32; 4]>) {
    let (qw, qh) = (meta.width as usize / 2, meta.height as usize / 2);
    let (nw, nh) = match o {
        6 | 8 => (qh, qw),
        3 => (qw, qh),
        _ => return (meta, quads),
    };
    let mut out = vec![[0f32; 4]; nw * nh];
    for y in 0..qh {
        for x in 0..qw {
            let (nx, ny) = match o {
                6 => (qh - 1 - y, x),
                8 => (y, qw - 1 - x),
                _ => (qw - 1 - x, qh - 1 - y),
            };
            out[ny * nw + nx] = quads[y * qw + x];
        }
    }
    meta.pos = meta.pos.map(|[dx, dy]| match o {
        6 => [1 - dy, dx],
        8 => [dy, 1 - dx],
        _ => [1 - dx, 1 - dy],
    });
    meta.width = nw as u32 * 2;
    meta.height = nh as u32 * 2;
    meta.orientation = o;
    (meta, out)
}

/// A Leaf file's quads stood up as its own metadata says, when EXIF said nothing (orientation 1);
/// any other file as it was.
pub fn upright(meta: RawMeta, quads: Vec<[f32; 4]>, path: &Path) -> (RawMeta, Vec<[f32; 4]>) {
    if meta.linear || meta.orientation != 1 || !meta.make.trim().starts_with("Leaf") {
        return (meta, quads);
    }
    match orientation_at(path) {
        Some(o) if o != 1 => turned(meta, quads, o),
        _ => (meta, quads),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pkt(name: &str, value: &[u8]) -> Vec<u8> {
        let mut v = b"PKTS".to_vec();
        v.extend_from_slice(&1u32.to_be_bytes());
        let mut n = [0u8; NAME];
        n[..name.len()].copy_from_slice(name.as_bytes());
        v.extend_from_slice(&n);
        v.extend_from_slice(&(value.len() as u32).to_be_bytes());
        v.extend_from_slice(value);
        v
    }

    /// The angle is read from its own packet, not from one whose name begins the same.
    #[test]
    fn the_rotation_packet() {
        let mut bytes = vec![0u8; 100];
        bytes.extend(pkt("ImgProf_rotation_angle_other", b"180\0"));
        bytes.extend(pkt("CaptProf_raw_data_rotation", b"0\0"));
        bytes.extend(pkt("ImgProf_rotation_angle", b"90\0"));
        bytes.extend(pkt("JPEG_preview_info", b"x"));
        assert_eq!(orientation_of(&bytes), Some(6));
        assert_eq!(orientation_of(&pkt("ImgProf_rotation_angle", b"270\0")), Some(8));
        assert_eq!(orientation_of(&pkt("ImgProf_rotation_angle", b"0\0")), Some(1));
        assert_eq!(orientation_of(&pkt("CaptProf_raw_data_rotation", b"90\0")), None);
        assert_eq!(orientation_of(b"PKTS"), None);
    }

    /// A real Leaf file (`GEAR_COMP_TEST_RAW_LEAF`): read by the engine as the sensor lies, stood up
    /// here as its metadata says (an Aptus 22 taken upright: 5336 × 4000 once turned). A file
    /// without the packet (a Credo, whose files are another format) stays as it was.
    #[test]
    #[ignore = "needs a Leaf file"]
    fn a_real_leaf_file() {
        let Some(path) = std::env::var_os("GEAR_COMP_TEST_RAW_LEAF").map(std::path::PathBuf::from) else { return };
        let (meta, quads) = crate::raw::read_raw(&path).unwrap();
        let before = (meta.width, meta.height, meta.orientation);
        let (meta, quads) = upright(meta, quads, &path);
        eprintln!("{}: {before:?} -> {} x {}, orientation {}", path.display(), meta.width, meta.height, meta.orientation);
        assert_eq!(quads.len(), (meta.width / 2 * (meta.height / 2)) as usize);
        match meta.orientation {
            6 | 8 => assert_eq!((meta.width, meta.height), (before.1, before.0)),
            _ => assert_eq!((meta.width, meta.height), (before.0, before.1)),
        }
    }

    /// A quarter turn clockwise: a 2 × 1 row of quads stands as 1 × 2, its left one on top; the
    /// red, green and blue places turn with it (red top-left goes top-right).
    #[test]
    fn a_quarter_turn() {
        let meta = RawMeta {
            make: "Leaf".into(),
            model: "Leaf Aptus 22".into(),
            width: 4,
            height: 2,
            pos: [[0, 0], [1, 0], [0, 1], [1, 1]],
            wb: [1.0; 3],
            xyz_to_cam: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            iso: 100,
            shutter: String::new(),
            fnumber: 2.8,
            orientation: 1,
            bits: 16,
            linear: false,
        };
        let (m, q) = turned(meta, vec![[1.0; 4], [2.0; 4]], 6);
        assert_eq!((m.width, m.height, m.orientation), (2, 4, 6));
        assert_eq!(q, vec![[1.0; 4], [2.0; 4]]);
        assert_eq!(m.pos, [[1, 0], [1, 1], [0, 0], [0, 1]]);
    }
}
