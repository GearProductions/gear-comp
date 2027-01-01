//! "Texture" encodings outside OCIO for 16-bit PNG / TIFF: sRGB and Adobe RGB (1998),
//! with their ICC profile (v2, matrix + curves) embedded in the file.

/// Value of the Write's "display" field for these encodings.
pub const ADOBE_RGB: &str = "Adobe RGB (1998)";
pub const SRGB_TEXTURE: &str = "sRGB (texture)";

pub fn is_texture_encoding(display: &str) -> bool {
    display == ADOBE_RGB || display == SRGB_TEXTURE
}

type M3 = [[f64; 3]; 3];

fn mul(a: &M3, b: &M3) -> M3 {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}

fn inv(m: &M3) -> M3 {
    let [[a, b, c], [d, e, f], [g, h, i]] = *m;
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    [
        [(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
        [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
        [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det],
    ]
}

fn xyz(x: f64, y: f64) -> [f64; 3] {
    [x / y, 1.0, (1.0 - x - y) / y]
}

fn rgb_to_xyz(prim: [(f64, f64); 3], white: (f64, f64)) -> M3 {
    let cols = prim.map(|(x, y)| xyz(x, y));
    let p: M3 = [[cols[0][0], cols[1][0], cols[2][0]], [cols[0][1], cols[1][1], cols[2][1]], [cols[0][2], cols[1][2], cols[2][2]]];
    let w = xyz(white.0, white.1);
    let pi = inv(&p);
    let s = [0, 1, 2].map(|i| pi[i][0] * w[0] + pi[i][1] * w[1] + pi[i][2] * w[2]);
    [0, 1, 2].map(|i| [p[i][0] * s[0], p[i][1] * s[1], p[i][2] * s[2]])
}

fn bradford(src: [f64; 3], dst: [f64; 3]) -> M3 {
    const B: M3 = [[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]];
    let ap = |m: &M3, v: [f64; 3]| [0, 1, 2].map(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2]);
    let (s, d) = (ap(&B, src), ap(&B, dst));
    let diag = [[d[0] / s[0], 0.0, 0.0], [0.0, d[1] / s[1], 0.0], [0.0, 0.0, d[2] / s[2]]];
    mul(&inv(&B), &mul(&diag, &B))
}

fn primaries(display: &str) -> [(f64, f64); 3] {
    if display == ADOBE_RGB {
        [(0.64, 0.33), (0.21, 0.71), (0.15, 0.06)]
    } else {
        [(0.64, 0.33), (0.30, 0.60), (0.15, 0.06)]
    }
}

/// Linear ACEScg → linear RGB of the encoding (D65 white).
pub fn from_acescg(display: &str) -> [[f32; 3]; 3] {
    let ap1 = rgb_to_xyz([(0.713, 0.293), (0.165, 0.830), (0.128, 0.044)], (0.32168, 0.33767));
    let dst = rgb_to_xyz(primaries(display), (0.3127, 0.3290));
    let m = mul(&inv(&dst), &mul(&bradford(xyz(0.32168, 0.33767), xyz(0.3127, 0.3290)), &ap1));
    m.map(|r| r.map(|v| v as f32))
}

/// Encoding curve (linear → code 0..1).
pub fn encode(display: &str, v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    if display == ADOBE_RGB {
        v.powf(256.0 / 563.0)
    } else if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// Linear ACEScg rgba image (premultiplied) → 0..1 codes of the encoding (in place).
pub fn apply(display: &str, img: &mut [f32]) {
    use rayon::prelude::*;
    let m = from_acescg(display);
    img.par_chunks_mut(4).for_each(|p| {
        let c = [0, 1, 2].map(|i| m[i][0] * p[0] + m[i][1] * p[1] + m[i][2] * p[2]);
        for i in 0..3 {
            p[i] = encode(display, c[i]);
        }
    });
}

fn s15f16(v: f64) -> [u8; 4] {
    ((v * 65536.0).round() as i32).to_be_bytes()
}

fn xyz_tag(v: [f64; 3]) -> Vec<u8> {
    let mut t = b"XYZ \0\0\0\0".to_vec();
    for c in v {
        t.extend(s15f16(c));
    }
    t
}

fn desc_tag(text: &str) -> Vec<u8> {
    let mut t = b"desc\0\0\0\0".to_vec();
    t.extend(((text.len() + 1) as u32).to_be_bytes());
    t.extend(text.as_bytes());
    t.push(0);
    t.extend([0u8; 4]); // unicode language
    t.extend([0u8; 4]); // number of unicode characters
    t.extend([0u8; 2]); // script code
    t.push(0); // script length
    t.extend([0u8; 67]);
    t
}

/// ICC v2 profile of the encoding ("mntr" class, RGB, PCS XYZ D50).
pub fn profile(display: &str) -> Vec<u8> {
    let d50 = [0.9642, 1.0, 0.8249];
    let d65 = xyz(0.3127, 0.3290);
    // columns of the RGB → XYZ matrix adapted to D50 (Bradford), as in the usual ICC display profiles
    let m = mul(&bradford(d65, d50), &rgb_to_xyz(primaries(display), (0.3127, 0.3290)));
    let col = |j: usize| [m[0][j], m[1][j], m[2][j]];
    let curve: Vec<u8> = if display == ADOBE_RGB {
        let mut t = b"curv\0\0\0\0".to_vec();
        t.extend(1u32.to_be_bytes());
        t.extend(0x0233u16.to_be_bytes()); // gamma 563 / 256 as u8Fixed8
        t
    } else {
        let n = 1024u32;
        let mut t = b"curv\0\0\0\0".to_vec();
        t.extend(n.to_be_bytes());
        for i in 0..n {
            let v = i as f64 / (n - 1) as f64;
            let l = if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
            t.extend(((l * 65535.0).round() as u16).to_be_bytes());
        }
        t
    };
    let name = if display == ADOBE_RGB { "Adobe RGB (1998)" } else { "sRGB IEC61966-2.1" };
    let mut cprt = b"text\0\0\0\0".to_vec();
    cprt.extend(b"Gear Comp - Gear Productions\0");
    // (signature, data); the three curves share the same data
    let tags: Vec<(&[u8; 4], Vec<u8>)> = vec![
        (b"desc", desc_tag(name)),
        (b"cprt", cprt),
        (b"wtpt", xyz_tag(d65.map(|v| v))),
        (b"rXYZ", xyz_tag(col(0))),
        (b"gXYZ", xyz_tag(col(1))),
        (b"bXYZ", xyz_tag(col(2))),
        (b"rTRC", curve),
    ];
    let table_len = 4 + 12 * (tags.len() + 2);
    let mut data: Vec<u8> = Vec::new();
    let mut entries: Vec<([u8; 4], u32, u32)> = Vec::new();
    let mut trc = (0u32, 0u32);
    for (sig, body) in &tags {
        while data.len() % 4 != 0 {
            data.push(0);
        }
        let off = (128 + table_len + data.len()) as u32;
        entries.push((**sig, off, body.len() as u32));
        if *sig == b"rTRC" {
            trc = (off, body.len() as u32);
        }
        data.extend(body);
    }
    entries.push((*b"gTRC", trc.0, trc.1));
    entries.push((*b"bTRC", trc.0, trc.1));
    while data.len() % 4 != 0 {
        data.push(0);
    }
    let size = (128 + table_len + data.len()) as u32;
    let mut out = Vec::with_capacity(size as usize);
    out.extend(size.to_be_bytes());
    out.extend([0u8; 4]); // preferred CMM
    out.extend([0x02, 0x10, 0, 0]); // version 2.1
    out.extend(b"mntr");
    out.extend(b"RGB ");
    out.extend(b"XYZ ");
    out.extend([0u8; 12]); // date
    out.extend(b"acsp");
    out.extend(b"MSFT");
    out.extend([0u8; 4]); // flags
    out.extend([0u8; 4]); // manufacturer
    out.extend([0u8; 4]); // model
    out.extend([0u8; 8]); // attributes
    out.extend([0u8; 4]); // intent: perceptual
    for c in d50 {
        out.extend(s15f16(c));
    }
    out.extend([0u8; 4]); // creator
    out.resize(128, 0);
    out.extend((entries.len() as u32).to_be_bytes());
    for (sig, off, len) in &entries {
        out.extend(sig);
        out.extend(off.to_be_bytes());
        out.extend(len.to_be_bytes());
    }
    out.extend(data);
    out
}
