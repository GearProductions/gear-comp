//! ICC profiles written into exported files: matrix / curve profiles (version 2) for sRGB and Adobe RGB
//! (1998), with their curve or linear (a 32-bit document stores linear values and its profile says so).

use crate::dfilm::color;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    Srgb,
    AdobeRgb,
    LinearSrgb,
    LinearAdobeRgb,
}

impl Profile {
    pub fn name(self) -> &'static str {
        match self {
            Profile::Srgb => "sRGB (Gear)",
            Profile::AdobeRgb => "Adobe RGB (1998) (Gear)",
            Profile::LinearSrgb => "Linear sRGB (Gear)",
            Profile::LinearAdobeRgb => "Linear Adobe RGB (1998) (Gear)",
        }
    }

    fn primaries(self) -> [(f64, f64); 3] {
        match self {
            Profile::AdobeRgb | Profile::LinearAdobeRgb => [(0.64, 0.33), (0.21, 0.71), (0.15, 0.06)],
            _ => [(0.64, 0.33), (0.30, 0.60), (0.15, 0.06)],
        }
    }
}

fn s15(v: f64) -> [u8; 4] {
    ((v * 65536.0).round() as i32).to_be_bytes()
}

fn xyz_tag(xyz: [f64; 3]) -> Vec<u8> {
    let mut t = b"XYZ \0\0\0\0".to_vec();
    for v in xyz {
        t.extend(s15(v));
    }
    t
}

/// The curve: sRGB as a 1024-point table, Adobe RGB as its gamma, linear as the identity.
fn curve_tag(p: Profile) -> Vec<u8> {
    let mut t = b"curv\0\0\0\0".to_vec();
    match p {
        Profile::Srgb => {
            t.extend(1024u32.to_be_bytes());
            for i in 0..1024 {
                let x = i as f64 / 1023.0;
                let y = if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) };
                t.extend(((y * 65535.0).round() as u16).to_be_bytes());
            }
        }
        Profile::AdobeRgb => {
            t.extend(1u32.to_be_bytes());
            // u8Fixed8: 2 + 51 / 256 = 2.19921875
            t.extend(0x0233u16.to_be_bytes());
        }
        _ => {
            // linear: gamma 1.0 written explicitly (u8Fixed8), as the reference's own linear profile
            t.extend(1u32.to_be_bytes());
            t.extend(0x0100u16.to_be_bytes());
        }
    }
    t
}

fn desc_tag(name: &str) -> Vec<u8> {
    let mut t = b"desc\0\0\0\0".to_vec();
    let ascii: Vec<u8> = name.bytes().collect();
    t.extend((ascii.len() as u32 + 1).to_be_bytes());
    t.extend(&ascii);
    t.push(0);
    // unicode: none; scriptcode: none
    t.extend(0u32.to_be_bytes());
    t.extend(0u32.to_be_bytes());
    t.extend(0u16.to_be_bytes());
    t.push(0);
    t.extend([0u8; 67]);
    t
}

/// The profile's bytes.
pub fn profile(p: Profile) -> Vec<u8> {
    // colorants adapted to D50 (Bradford), as a version 2 profile wants them
    let d65 = [0.3127 / 0.3290, 1.0, (1.0 - 0.3127 - 0.3290) / 0.3290];
    let d50 = [0.9642, 1.0, 0.8249];
    let m = color::mul(&color::adaptation(d65, d50), &color::rgb_to_xyz(p.primaries(), (0.3127, 0.3290)));
    let col = |c: usize| [m[0][c], m[1][c], m[2][c]];
    let tags: Vec<([u8; 4], Vec<u8>)> = vec![
        (*b"desc", desc_tag(p.name())),
        (*b"cprt", [b"text\0\0\0\0".as_slice(), b"Gear Photo\0"].concat()),
        (*b"wtpt", xyz_tag(d50)),
        (*b"rXYZ", xyz_tag(col(0))),
        (*b"gXYZ", xyz_tag(col(1))),
        (*b"bXYZ", xyz_tag(col(2))),
        (*b"rTRC", curve_tag(p)),
        (*b"gTRC", curve_tag(p)),
        (*b"bTRC", curve_tag(p)),
    ];
    let mut header = vec![0u8; 128];
    header[8..12].copy_from_slice(&0x0210_0000u32.to_be_bytes());
    header[12..16].copy_from_slice(b"mntr");
    header[16..20].copy_from_slice(b"RGB ");
    header[20..24].copy_from_slice(b"XYZ ");
    header[24..26].copy_from_slice(&2026u16.to_be_bytes());
    header[26..28].copy_from_slice(&1u16.to_be_bytes());
    header[28..30].copy_from_slice(&1u16.to_be_bytes());
    header[36..40].copy_from_slice(b"acsp");
    header[40..44].copy_from_slice(b"MSFT");
    header[68..72].copy_from_slice(&s15(0.9642));
    header[72..76].copy_from_slice(&s15(1.0));
    header[76..80].copy_from_slice(&s15(0.8249));
    let mut table = (tags.len() as u32).to_be_bytes().to_vec();
    let mut data = Vec::new();
    let base = 128 + 4 + 12 * tags.len();
    for (sig, t) in &tags {
        while (base + data.len()) % 4 != 0 {
            data.push(0);
        }
        table.extend(sig);
        table.extend(((base + data.len()) as u32).to_be_bytes());
        table.extend((t.len() as u32).to_be_bytes());
        data.extend(t);
    }
    let mut out = header;
    out.extend(table);
    out.extend(data);
    while out.len() % 4 != 0 {
        out.push(0);
    }
    let n = out.len() as u32;
    out[0..4].copy_from_slice(&n.to_be_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image_io::{space_from_icc, InputSpace};

    #[test]
    fn profiles_are_well_formed_and_recognised() {
        for (p, float, space) in [
            (Profile::Srgb, false, InputSpace::Srgb),
            (Profile::AdobeRgb, false, InputSpace::AdobeRgb),
            (Profile::LinearSrgb, true, InputSpace::LinearRec709),
            (Profile::LinearAdobeRgb, true, InputSpace::LinearAdobeRgb),
        ] {
            let b = profile(p);
            assert_eq!(u32::from_be_bytes(b[0..4].try_into().unwrap()) as usize, b.len());
            assert_eq!(&b[36..40], b"acsp");
            assert_eq!(space_from_icc(Some(&b), float), space, "{p:?}");
            // the red colorant of sRGB adapted to D50: 0.4360, 0.2225, 0.0139
            if p == Profile::Srgb {
                let n = u32::from_be_bytes(b[128..132].try_into().unwrap()) as usize;
                let (mut off, mut size) = (0, 0);
                for i in 0..n {
                    let e = 132 + 12 * i;
                    if &b[e..e + 4] == b"rXYZ" {
                        off = u32::from_be_bytes(b[e + 4..e + 8].try_into().unwrap()) as usize;
                        size = u32::from_be_bytes(b[e + 8..e + 12].try_into().unwrap()) as usize;
                    }
                }
                assert_eq!(size, 20);
                let x = i32::from_be_bytes(b[off + 8..off + 12].try_into().unwrap()) as f64 / 65536.0;
                assert!((x - 0.4360).abs() < 0.002, "{x}");
            }
        }
    }
}
