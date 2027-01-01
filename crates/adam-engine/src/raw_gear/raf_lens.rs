//! The lens curve a Fujifilm camera writes in its RAF file.
//!
//! The file holds, in a private directory of its TIFF block, the numbers the camera itself
//! corrects the lens with. The one read here is the lateral chromatic aberration (tag 0xF00F of
//! the directory 0xF000, "ChromaticAberrationParams" in ExifTool's tag lists, which name it
//! without telling its layout). The layout is DEDUCED from the numbers of real files of two
//! cameras (ours), and what it gives was checked against a measure on their pictures
//! (`gear_demosaic::measure_lateral`):
//!
//!   header, n distances, n values for red, n values for blue, trailer        (3 n + 2 numbers)
//!
//! - header × n is the half diagonal of the picture, in photosites (within 0.2 % on both
//!   cameras, n = 9), and the trailer repeats the header;
//! - the distances to the centre grow from 0.35 to 1.06 (the square roots of 1/8 … 9/8): 1 is
//!   the corner of the picture;
//! - a value is how much more than green the colour is magnified at that distance: its
//!   displacement there is the value × the distance. Read so, the curve has the shape the
//!   pictures show up to their corners (within 0.1 photosite once a slow gap is taken away:
//!   see `gear_demosaic`'s lateral module, which adjusts the curve to each picture).
//!
//! Numbers that do not look like this are refused: the picture is then measured alone.

use gear_demosaic::Lateral;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// The private directory of the camera in the TIFF block, and the lens' lateral chromatic
/// aberration in it.
const PRIVATE: u16 = 0xF000;
const ABERRATION: u16 = 0xF00F;

/// The curve the camera wrote for the lens that made the RAF file `path`, for its mosaic of
/// `w × h` photosites; `None` when the file is not one, holds no such numbers, or holds numbers
/// laid out another way.
pub fn lateral(path: &Path, w: usize, h: usize) -> Option<Lateral> {
    if !path.extension().is_some_and(|e| e.eq_ignore_ascii_case("raf")) {
        return None;
    }
    let mut file = std::io::BufReader::new(std::fs::File::open(path).ok()?);
    curve(&numbers(&mut file)?, w, h)
}

fn bytes<R: Read + Seek>(f: &mut R, at: u64, n: usize) -> Option<Vec<u8>> {
    f.seek(SeekFrom::Start(at)).ok()?;
    let mut b = vec![0u8; n];
    f.read_exact(&mut b).ok()?;
    Some(b)
}

/// A TIFF block inside the file: where it starts, and its byte order.
struct Tiff<'a, R> {
    f: &'a mut R,
    base: u64,
    little: bool,
}

impl<R: Read + Seek> Tiff<'_, R> {
    fn u16(&self, b: &[u8]) -> u16 {
        if self.little {
            u16::from_le_bytes([b[0], b[1]])
        } else {
            u16::from_be_bytes([b[0], b[1]])
        }
    }

    fn u32(&self, b: &[u8]) -> u32 {
        if self.little {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        }
    }

    /// The entry `tag` of the directory at `dir`: its type, its count, its value or offset.
    fn entry(&mut self, dir: u32, tag: u16) -> Option<(u16, u32, u32)> {
        let count = bytes(self.f, self.base + dir as u64, 2)?;
        let table = bytes(self.f, self.base + dir as u64 + 2, 12 * self.u16(&count) as usize)?;
        let e = table.as_chunks::<12>().0.iter().find(|e| self.u16(&e[..]) == tag)?;
        Some((self.u16(&e[2..]), self.u32(&e[4..]), self.u32(&e[8..])))
    }
}

/// The numbers of the aberration tag, as written.
fn numbers<R: Read + Seek>(f: &mut R) -> Option<Vec<f64>> {
    let head = bytes(f, 0, 0x70)?;
    if !head.starts_with(b"FUJIFILMCCD-RAW") {
        return None;
    }
    // the file's header points to two blocks that may be a TIFF one: the raw data's, its header's
    [0x64usize, 0x5C].into_iter().find_map(|at| {
        let base = u32::from_be_bytes([head[at], head[at + 1], head[at + 2], head[at + 3]]) as u64;
        let magic = bytes(f, base, 8)?;
        let little = match &magic[..4] {
            b"II*\0" => true,
            b"MM\0*" => false,
            _ => return None,
        };
        let mut tiff = Tiff { f: &mut *f, base, little };
        let first = tiff.u32(&magic[4..]);
        // the private directory (one offset), then signed rationals in it
        let (kind, count, private) = tiff.entry(first, PRIVATE)?;
        if !(kind == 13 || kind == 4) || count != 1 {
            return None;
        }
        let (kind, count, at) = tiff.entry(private, ABERRATION)?;
        if kind != 10 || !(8..=302).contains(&count) {
            return None;
        }
        let raw = bytes(tiff.f, base + at as u64, 8 * count as usize)?;
        let signed = |b: &[u8]| tiff.u32(b) as i32 as f64;
        Some(raw.as_chunks::<8>().0.iter().map(|b| signed(&b[..4]) / signed(&b[4..])).collect())
    })
}

/// The curve the numbers tell for a mosaic of `w × h` photosites, when they are laid out as
/// believed (see the top of this file).
fn curve(numbers: &[f64], w: usize, h: usize) -> Option<Lateral> {
    if numbers.len() < 8 || !(numbers.len() - 2).is_multiple_of(3) || numbers.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let n = (numbers.len() - 2) / 3;
    let (header, trailer) = (numbers[0], numbers[numbers.len() - 1]);
    let (far, red, blue) = (&numbers[1..1 + n], &numbers[1 + n..1 + 2 * n], &numbers[1 + 2 * n..1 + 3 * n]);
    let centre = [w as f32 / 2.0, h as f32 / 2.0];
    let radius = centre[0].hypot(centre[1]) as f64;
    // the header is the half diagonal over n, repeated at the end; the distances grow, up to
    // about the corner; a colour is magnified by less than 1 % more than green (that would be
    // dozens of photosites)
    let sized = (header * n as f64 / radius - 1.0).abs() <= 0.02 && (trailer - header).abs() <= 1e-6 * header;
    let grow = far[0] > 0.0 && far.windows(2).all(|k| k[1] > k[0]) && (0.9..=1.5).contains(&far[n - 1]);
    let small = red.iter().chain(blue).all(|v| v.abs() < 0.01);
    if !(sized && grow && small) {
        return None;
    }
    // straight lines between the distances told; the first and the last values held beyond
    let at = |values: &[f64], r: f32| {
        let r = r as f64;
        let i = far.partition_point(|&k| k < r);
        let v = match i {
            0 => values[0],
            i if i == n => values[n - 1],
            i => values[i - 1] + (values[i] - values[i - 1]) * (r - far[i - 1]) / (far[i] - far[i - 1]),
        };
        (v * r * radius) as f32
    };
    Some(Lateral::new(centre, radius as f32, |r| at(red, r), |r| at(blue, r)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// The numbers of a real file (a 26 megapixel camera, 6240 × 4160): header, 9 distances, red,
    /// blue, trailer.
    fn real() -> Vec<f64> {
        let far = [0.353521, 0.5, 0.612676, 0.707042, 0.790845, 0.866197, 0.935211, 1.0, 1.060563];
        let red = [-0.00125122, -0.00125122, -0.00128174, -0.00128174, -0.0012207, -0.0012207, -0.00115967, -0.00115967, -0.00115967];
        let blue = [0.0015564, 0.0015564, 0.0015564, 0.0015564, 0.00152588, 0.00149536, 0.00149536, 0.00152588, 0.00152588];
        let header = 3749.0 / 9.0;
        [&[header][..], &far, &red, &blue, &[header]].concat()
    }

    #[test]
    fn the_numbers_tell_a_curve() {
        let lens = curve(&real(), 6240, 4160).expect("a curve");
        let radius = 3120f32.hypot(2080.0);
        assert_eq!((lens.centre, lens.radius), ([3120.0, 2080.0], radius));
        // value × distance, in photosites: red inwards, blue outwards, nothing at the centre
        assert!((lens.along(0, 1.0) + 0.00115967 * radius).abs() < 0.01, "{}", lens.along(0, 1.0));
        assert!((lens.along(2, 0.5) - 0.0015564 * 0.5 * radius).abs() < 0.01, "{}", lens.along(2, 0.5));
        assert_eq!((lens.along(0, 0.0), lens.along(2, 0.0)), (0.0, 0.0));
        // nearer than the first distance told: its value held
        assert!((lens.along(2, 0.125) - 0.0015564 * 0.125 * radius).abs() < 0.01);
        // the same picture turned on its side
        assert_eq!(curve(&real(), 4160, 6240).map(|l| l.along(2, 0.5)), Some(lens.along(2, 0.5)));
    }

    #[test]
    fn numbers_laid_out_another_way_are_refused() {
        let ok = real();
        assert!(curve(&ok, 6240, 4160).is_some());
        // another picture size than the one the header tells
        assert!(curve(&ok, 3120, 2080).is_none());
        // not 3 n + 2 numbers
        assert!(curve(&ok[..28], 6240, 4160).is_none() && curve(&[], 6240, 4160).is_none());
        let with = |i: usize, v: f64| {
            let mut n = ok.clone();
            n[i] = v;
            curve(&n, 6240, 4160)
        };
        // a trailer that is not the header, distances that do not grow or stop short, a colour
        // magnified beyond belief, a number that is none
        assert!(with(28, 100.0).is_none() && with(3, 0.4).is_none() && with(9, 0.8).is_none());
        assert!(with(12, 0.05).is_none() && with(20, f64::NAN).is_none());
    }

    /// A file made of the least a RAF holds: its header, a TIFF block with the private directory
    /// and the tag in it.
    fn file(numbers: &[f64], little: bool) -> Vec<u8> {
        let u16b = |v: u16| if little { v.to_le_bytes() } else { v.to_be_bytes() };
        let u32b = |v: u32| if little { v.to_le_bytes() } else { v.to_be_bytes() };
        let mut tiff: Vec<u8> = if little { b"II*\0".to_vec() } else { b"MM\0*".to_vec() };
        tiff.extend(u32b(8));
        // the first directory, at 8: one entry, the private directory at 26
        tiff.extend(u16b(1));
        tiff.extend([&u16b(PRIVATE)[..], &u16b(13), &u32b(1), &u32b(26)].concat());
        tiff.extend(u32b(0));
        assert_eq!(tiff.len(), 26);
        // the private directory: another tag, then the aberration's, its numbers at 56
        tiff.extend(u16b(2));
        tiff.extend([&u16b(0xF00B)[..], &u16b(10), &u32b(1), &u32b(56)].concat());
        tiff.extend([&u16b(ABERRATION)[..], &u16b(10), &u32b(numbers.len() as u32), &u32b(56)].concat());
        tiff.extend(u32b(0));
        assert_eq!(tiff.len(), 56);
        for v in numbers {
            tiff.extend(u32b((v * 32768.0).round() as i32 as u32));
            tiff.extend(u32b(32768));
        }
        let mut f = vec![0u8; 0x100];
        f[..16].copy_from_slice(b"FUJIFILMCCD-RAW ");
        f[0x64..0x68].copy_from_slice(&0x100u32.to_be_bytes());
        f.extend(tiff);
        f
    }

    #[test]
    fn the_numbers_are_read_in_the_file() {
        let want = real();
        for little in [true, false] {
            let got = numbers(&mut Cursor::new(file(&want, little))).expect("the numbers");
            assert_eq!(got.len(), want.len());
            assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1.0 / 32768.0), "{got:?}");
            assert!(curve(&got, 6240, 4160).is_some());
        }
        // the block pointed to by the other place of the header
        let mut other = file(&want, true);
        other[0x64..0x68].copy_from_slice(&0u32.to_be_bytes());
        other[0x5C..0x60].copy_from_slice(&0x100u32.to_be_bytes());
        assert!(numbers(&mut Cursor::new(other)).is_some());
        // not such a file, a file cut short, a file without the tag
        assert!(numbers(&mut Cursor::new(vec![0u8; 4096])).is_none());
        let whole = file(&want, true);
        assert!(numbers(&mut Cursor::new(whole[..whole.len() - 40].to_vec())).is_none());
        assert!(numbers(&mut Cursor::new(whole[..0x60].to_vec())).is_none());
        let mut none = whole.clone();
        none[0x100 + 40..0x100 + 42].copy_from_slice(&0xF011u16.to_le_bytes());
        assert!(numbers(&mut Cursor::new(none)).is_none());
        // and no file at all, or another kind of file
        assert!(lateral(Path::new("no-such-file.raf"), 6240, 4160).is_none());
        assert!(lateral(Path::new("picture.dng"), 6240, 4160).is_none());
    }
}
