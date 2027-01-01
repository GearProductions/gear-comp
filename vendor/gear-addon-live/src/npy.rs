//! Pictures of floats in `.npy` files: the format of NumPy, a line of text that gives the size,
//! then the numbers as they are in memory. Nothing is lost and almost nothing is computed, which
//! suits files that live as long as a job. For results that are kept, OpenEXR is smaller and
//! opens everywhere.
//!
//! Here a file is one picture: height, width and channels, the top row first, little-endian, of
//! 32-bit floats ([`write`]) or 16-bit ones ([`write_half`]): half the size, for an engine that
//! works in 16 bits. Both are read as 32-bit floats.

use std::io::{Error, ErrorKind, Read, Result, Write};
use std::path::Path;

/// A picture: rows from the top, `channels` numbers per pixel.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub values: Vec<f32>,
}

const MAGIC: &[u8; 8] = b"\x93NUMPY\x01\x00";
/// No side is longer: a wrong header does not ask for all the memory.
const SIDE_MAX: usize = 1 << 17;

/// Writes 32-bit floats.
pub fn write(path: &Path, p: &Picture) -> Result<()> {
    write_as(path, p, "<f4", bytemuck::cast_slice(&p.values))
}

/// Writes 16-bit floats, each the nearest to its 32-bit value (ties to even); beyond 65504 it is
/// an infinity.
pub fn write_half(path: &Path, p: &Picture) -> Result<()> {
    let halves: Vec<u16> = p.values.iter().map(|v| to_half(*v)).collect();
    write_as(path, p, "<f2", bytemuck::cast_slice(&halves))
}

fn write_as(path: &Path, p: &Picture, descr: &str, bytes: &[u8]) -> Result<()> {
    if p.values.len() != p.width * p.height * p.channels {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "the picture has not as many numbers as its size says",
        ));
    }
    let (h, w, c) = (p.height, p.width, p.channels);
    let mut head = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': ({h}, {w}, {c}), }}");
    // the numbers start at a multiple of 64 bytes
    let start = (MAGIC.len() + 2 + head.len() + 1).next_multiple_of(64);
    let length = start - MAGIC.len() - 2;
    head = format!("{head:<0$}\n", length - 1);
    let mut f = std::fs::File::create(path)?;
    f.write_all(MAGIC)?;
    f.write_all(&(length as u16).to_le_bytes())?;
    f.write_all(head.as_bytes())?;
    f.write_all(bytes)
}

pub fn read(path: &Path) -> Result<Picture> {
    let bad = |why: &str| Error::new(ErrorKind::InvalidData, format!("{}: {why}", path.display()));
    let mut f = std::fs::File::open(path)?;
    let mut magic = [0u8; 8];
    let mut length = [0u8; 2];
    if f.read_exact(&mut magic).is_err() || magic != *MAGIC || f.read_exact(&mut length).is_err() {
        return Err(bad("not a .npy file of version 1"));
    }
    let length = u16::from_le_bytes(length) as usize;
    let mut head = vec![0u8; length];
    f.read_exact(&mut head)?;
    let head: String = String::from_utf8_lossy(&head).chars().filter(|c| *c != ' ').collect();
    let size = match () {
        _ if head.contains("'descr':'<f4'") => 4,
        _ if head.contains("'descr':'<f2'") => 2,
        _ => 0,
    };
    if size == 0 || !head.contains("'fortran_order':False") {
        return Err(bad("its numbers are not 32-bit or 16-bit floats row by row"));
    }
    let shape = head.split("'shape':(").nth(1).and_then(|s| s.split(')').next()).unwrap_or("");
    let sides: Vec<usize> = shape.split(',').filter_map(|s| s.parse().ok()).collect();
    let (height, width, channels) = match sides[..] {
        [h, w] => (h, w, 1),
        [h, w, c] => (h, w, c),
        _ => return Err(bad("not one picture (height, width, channels)")),
    };
    if [height, width].iter().any(|s| *s == 0 || *s > SIDE_MAX) || !(1..=64).contains(&channels) {
        return Err(bad("the size of its picture is not one"));
    }
    let count = height * width * channels;
    if f.metadata()?.len() != (MAGIC.len() + 2 + length + count * size) as u64 {
        return Err(bad("the file is cut short, or longer than its picture"));
    }
    let mut values = vec![0f32; count];
    if size == 4 {
        f.read_exact(bytemuck::cast_slice_mut(&mut values))?;
    } else {
        let mut halves = vec![0u16; count];
        f.read_exact(bytemuck::cast_slice_mut(&mut halves))?;
        values.iter_mut().zip(halves).for_each(|(v, h)| *v = from_half(h));
    }
    Ok(Picture {
        width,
        height,
        channels,
        values,
    })
}

/// The 16-bit float nearest to a 32-bit one, ties to even.
pub fn to_half(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let man = x & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 | (man >> 13) as u16 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    let (half, rest, mid) = if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        (m >> shift, m & ((1 << shift) - 1), 1 << (shift - 1))
    } else {
        (((e as u32) << 10) | (man >> 13), man & 0x1fff, 0x1000)
    };
    let up = rest > mid || (rest == mid && half & 1 == 1);
    // a carry goes into the exponent, as it should, up to the infinity
    sign | (half + up as u32) as u16
}

/// The 32-bit float of a 16-bit one, exactly.
pub fn from_half(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match exp {
        0 if man == 0 => sign,
        0 => {
            let (mut e, mut m) = (113u32, man);
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
        0x1f => sign | 0x7f80_0000 | (man << 13),
        _ => sign | ((exp + 112) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_comes_back_to_the_bit_and_a_cut_file_is_refused() {
        let path = std::env::temp_dir().join(format!("gear-npy-{}.npy", std::process::id()));
        for (width, height, channels) in [(5, 3, 4), (1, 1, 1), (1920, 2, 3)] {
            let count = (width * height * channels) as u32;
            let p = Picture {
                width,
                height,
                channels,
                values: (0..count).map(|i| f32::from_bits(0x3f00_0000 + i * 7919)).collect(),
            };
            write(&path, &p).unwrap();
            let size = std::fs::metadata(&path).unwrap().len();
            assert_eq!((size - count as u64 * 4) % 64, 0);
            assert_eq!(read(&path).unwrap(), p);
        }
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() - 4]).unwrap();
        assert!(read(&path).unwrap_err().to_string().contains("cut short"));
        std::fs::write(&path, b"P6 1 1 255").unwrap();
        assert!(read(&path).unwrap_err().to_string().contains("not a .npy"));
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn every_half_comes_back_and_a_float_goes_to_the_nearest() {
        for h in 0..=u16::MAX {
            let f = from_half(h);
            if f.is_nan() {
                assert!(from_half(to_half(f)).is_nan());
            } else {
                assert_eq!(to_half(f), h, "{h:#06x} {f}");
            }
        }
        // between two halves, to the nearer; at the middle, to the even one
        assert_eq!(to_half(1.0 + 1.0 / 2048.0), 0x3c00);
        assert_eq!(to_half(1.0 + 3.0 / 2048.0), 0x3c02);
        assert_eq!(to_half(1.0 + 1.5 / 1024.0), 0x3c02);
        assert_eq!((to_half(65504.0), to_half(65520.0), to_half(1e-8)), (0x7bff, 0x7c00, 0));
        assert_eq!(to_half(-2.0f32.powi(-24)), 0x8001);

        let path = std::env::temp_dir().join(format!("gear-npy-half-{}.npy", std::process::id()));
        let p = Picture {
            width: 3,
            height: 2,
            channels: 2,
            values: vec![0.5, -1.25, 0.0, 1024.0, 3.0e-5, 7.0, 0.1, 2.0, 8.0, -0.0, 6.0e4, 1.0],
        };
        write_half(&path, &p).unwrap();
        let back = read(&path).unwrap();
        assert_eq!((std::fs::metadata(&path).unwrap().len() - 12 * 2) % 64, 0);
        for (a, b) in p.values.iter().zip(&back.values) {
            assert!((a - b).abs() <= a.abs() / 1024.0, "{a} {b}");
        }
        std::fs::remove_file(&path).unwrap();
    }
}
