//! The settings of adjustment layers, read from their additional layer information: Levels (levl),
//! Curves (curv), Hue / Saturation (hue2), Brightness / Contrast (brit, with the legacy flag of CgEd)
//! and Exposure (expA). The other adjustment and fill layers are reported by their key.

/// One channel of Levels: input black and white, gamma, output black and white (0..255 scale, gamma × 1).
#[derive(Clone, Debug, PartialEq)]
pub struct LevelsChannel {
    pub input: [f32; 2],
    pub gamma: f32,
    pub output: [f32; 2],
}

impl LevelsChannel {
    pub fn identity(&self) -> bool {
        self.input == [0.0, 255.0] && self.output == [0.0, 255.0] && (self.gamma - 1.0).abs() < 1e-3
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Adjustment {
    /// Composite, red, green, blue.
    Levels([LevelsChannel; 4]),
    /// Composite, red, green, blue: points (input, output) in 0..255; fewer than 2 points = identity.
    Curves([Vec<[f32; 2]>; 4]),
    /// Master: hue in degrees, saturation and lightness −100..100; colorize with its own values.
    HueSat { hue: f32, saturation: f32, lightness: f32, colorize: Option<(f32, f32, f32)>, ranges: [[f32; 7]; 6] },
    /// Brightness −150..150 (legacy −100..100), contrast −50..100 (legacy −100..100).
    BrightnessContrast { brightness: f32, contrast: f32, legacy: bool, early: bool },
    Exposure { exposure: f32, offset: f32, gamma: f32 },
    /// A Solid Color fill layer: its colour, 0..255 in the document's values.
    SolidColor([f32; 3]),
    /// A gradient fill layer: `style` 0 linear, 1 radial, 2 angle, 3 reflected, 4 diamond; angle
    /// (degrees), scale and offset (percent), its colour stops (location 0..1, red, green, blue 0..255,
    /// midpoint 0..1), transparency stops (location, opacity 0..1, midpoint), smoothness 0..1.
    GradientFill(GradientFill),
    Invert,
    /// Posterize: levels (2..255).
    Posterize(u16),
    /// Threshold: level (1..255).
    Threshold(u16),
    /// Channel Mixer: monochrome, then the red, green, blue output rows and the grey one, each
    /// [red, green, blue, constant] in percent (in monochrome the file keeps the grey row first).
    ChannelMixer { mono: bool, rows: [[f32; 4]; 3], gray: [f32; 4] },
    /// Black & White: red, yellow, green, cyan, blue, magenta in percent; the tint (0..255) when used.
    BlackWhite { weights: [f32; 6], tint: Option<[f32; 3]> },
    /// Color Balance: shadows, midtones, highlights (cyan-red, magenta-green, yellow-blue, -100..100),
    /// Preserve Luminosity.
    ColorBalance { zones: [[f32; 3]; 3], preserve: bool },
    /// Photo Filter: the filter's colour in Lab (D50: L 0..100, a and b), density 0..100, Preserve
    /// Luminosity.
    PhotoFilter { lab: [f32; 3], density: f32, preserve: bool },
    /// Vibrance and Saturation, -100..100.
    Vibrance { vibrance: f32, saturation: f32 },
    /// Selective Color: Absolute, then cyan, magenta, yellow, black (percent) for reds, yellows,
    /// greens, cyans, blues, magentas, whites, neutrals, blacks.
    SelectiveColor { absolute: bool, ranges: [[f32; 4]; 9] },
    /// Gradient Map: the colour stops (location 0..1, red, green, blue 0..255, midpoint 0..1),
    /// smoothness 0..1, reversed, dithered.
    GradientMap { stops: Vec<[f32; 5]>, smooth: f32, reverse: bool, dither: bool },
    /// Not read yet: its key ("blnc", "selc"…).
    Other([u8; 4]),
}

fn i16_at(d: &[u8], k: usize) -> Option<i16> {
    d.get(k..k + 2).map(|v| i16::from_be_bytes([v[0], v[1]]))
}

fn u16_at(d: &[u8], k: usize) -> Option<u16> {
    d.get(k..k + 2).map(|v| u16::from_be_bytes([v[0], v[1]]))
}

fn u32_at(d: &[u8], k: usize) -> Option<u32> {
    d.get(k..k + 4).map(|v| u32::from_be_bytes([v[0], v[1], v[2], v[3]]))
}

fn f32_at(d: &[u8], k: usize) -> Option<f32> {
    u32_at(d, k).map(f32::from_bits)
}

/// The settings behind an adjustment key; `cged`: the CgEd descriptor of the same layer (the modern
/// Brightness / Contrast keeps its legacy flag there).
pub fn parse(key: &[u8; 4], d: &[u8], cged: Option<&[u8]>) -> Adjustment {
    match key {
        b"levl" => {
            // version 2, then records of 5 i16: input floor, input ceiling, output floor, output
            // ceiling, gamma × 100 (composite, then red, green, blue…)
            let rec = |n: usize| -> Option<LevelsChannel> {
                let at = 2 + n * 10;
                Some(LevelsChannel {
                    input: [i16_at(d, at)? as f32, i16_at(d, at + 2)? as f32],
                    output: [i16_at(d, at + 4)? as f32, i16_at(d, at + 6)? as f32],
                    gamma: i16_at(d, at + 8)? as f32 / 100.0,
                })
            };
            let id = || LevelsChannel { input: [0.0, 255.0], gamma: 1.0, output: [0.0, 255.0] };
            Adjustment::Levels([rec(0).unwrap_or_else(id), rec(1).unwrap_or_else(id), rec(2).unwrap_or_else(id), rec(3).unwrap_or_else(id)])
        }
        b"curv" => {
            // a byte, version 1, the channels present as a bitmap, then per channel the count and the
            // points as (output, input)
            let mut curves: [Vec<[f32; 2]>; 4] = Default::default();
            let bitmap = u32_at(d, 3).unwrap_or(0);
            let mut at = 7;
            for ch in 0..32 {
                if bitmap & (1 << ch) == 0 {
                    continue;
                }
                let Some(n) = u16_at(d, at) else { break };
                at += 2;
                let mut pts = Vec::with_capacity(n as usize);
                for _ in 0..n {
                    let (Some(out), Some(inp)) = (u16_at(d, at), u16_at(d, at + 2)) else { break };
                    pts.push([inp as f32, out as f32]);
                    at += 4;
                }
                if ch < 4 {
                    curves[ch] = pts;
                }
            }
            Adjustment::Curves(curves)
        }
        b"hue2" => {
            // version 2, colorize flag, a pad byte, the colorize hue / saturation / lightness, then
            // the master hue / saturation / lightness (the six ranges follow)
            let colorize = d.get(2).copied().unwrap_or(0) != 0;
            let ch = i16_at(d, 4).unwrap_or(0) as f32;
            let cs = i16_at(d, 6).unwrap_or(0) as f32;
            let cl = i16_at(d, 8).unwrap_or(0) as f32;
            Adjustment::HueSat {
                hue: i16_at(d, 10).unwrap_or(0) as f32,
                saturation: i16_at(d, 12).unwrap_or(0) as f32,
                lightness: i16_at(d, 14).unwrap_or(0) as f32,
                colorize: colorize.then_some((ch, cs, cl)),
                // six ranges: four limits (degrees), then hue, saturation, lightness
                ranges: std::array::from_fn(|r| std::array::from_fn(|k| i16_at(d, 16 + r * 14 + k * 2).unwrap_or(0) as f32)),
            }
        }
        b"brit" => {
            // brightness, contrast, mean, lab flag; the modern layer keeps its values ("Brgh", "Cntr")
            // and its "useLegacy" flag in the CgEd descriptor, brit then holding zeros
            let legacy = cged.map(legacy_flag).unwrap_or(true);
            let mut brightness = i16_at(d, 0).unwrap_or(0) as f32;
            let mut contrast = i16_at(d, 2).unwrap_or(0) as f32;
            if let Some(c) = cged {
                if let Some(v) = long_of(c, b"Brgh") {
                    brightness = v as f32;
                }
                if let Some(v) = long_of(c, b"Cntr") {
                    contrast = v as f32;
                }
            }
            // the earlier modern form: a descriptor without "brightnessMode" (brightness and contrast on
            // each channel); the newer one has it
            let early = !legacy && cged.is_some_and(|c| !c.windows(14).any(|w| w == b"brightnessMode"));
            Adjustment::BrightnessContrast { brightness, contrast, legacy, early }
        }
        b"expA" => Adjustment::Exposure { exposure: f32_at(d, 2).unwrap_or(0.0), offset: f32_at(d, 6).unwrap_or(0.0), gamma: f32_at(d, 10).unwrap_or(1.0) },
        b"nvrt" => Adjustment::Invert,
        b"post" => Adjustment::Posterize(u16_at(d, 0).unwrap_or(4)),
        b"thrs" => Adjustment::Threshold(u16_at(d, 0).unwrap_or(128)),
        b"mixr" => {
            // version 1, monochrome, then records of five i16: red, green, blue, (black), constant
            let mono = u16_at(d, 2).unwrap_or(0) != 0;
            let rec = |k: usize| -> [f32; 4] {
                let at = 4 + k * 10;
                let v = |o: usize| i16_at(d, at + o).unwrap_or(0) as f32;
                [v(0), v(2), v(4), v(8)]
            };
            if mono {
                Adjustment::ChannelMixer { mono, rows: [[100.0, 0.0, 0.0, 0.0], [0.0, 100.0, 0.0, 0.0], [0.0, 0.0, 100.0, 0.0]], gray: rec(0) }
            } else {
                Adjustment::ChannelMixer { mono, rows: [rec(0), rec(1), rec(2)], gray: [40.0, 40.0, 20.0, 0.0] }
            }
        }
        b"grdm" => {
            // version 3, reverse, dither, method (4 bytes), name (unicode), colour stops (location /4096,
            // midpoint %, mode, four u16, pad), transparency stops, then expansion and interpolation
            let parse = || -> Option<Adjustment> {
                let reverse = *d.get(2)? != 0;
                let dither = *d.get(3)? != 0;
                let mut p = 8;
                let name_len = u32_at(d, p)? as usize;
                p += 4 + name_len * 2;
                let count = u16_at(d, p)? as usize;
                p += 2;
                let mut stops = Vec::with_capacity(count);
                for _ in 0..count {
                    let loc = u32_at(d, p)? as f32 / 4096.0;
                    let mid = u32_at(d, p + 4)? as f32 / 100.0;
                    let c = |k: usize| u16_at(d, p + 10 + k * 2).map(|v| v as f32 / 257.0);
                    stops.push([loc, c(0)?, c(1)?, c(2)?, mid]);
                    p += 20;
                }
                let tcount = u16_at(d, p)? as usize;
                p += 2 + tcount * 10;
                let smooth = u16_at(d, p + 2)? as f32 / 4096.0;
                Some(Adjustment::GradientMap { stops, smooth, reverse, dither })
            };
            parse().unwrap_or(Adjustment::Other(*key))
        }
        b"selc" => {
            // version, method (1: absolute), then ten records of four i16 (the first one unused)
            let v = |k: usize| i16_at(d, 4 + k * 2).unwrap_or(0) as f32;
            let ranges = std::array::from_fn(|r| std::array::from_fn(|c| v((r + 1) * 4 + c)));
            Adjustment::SelectiveColor { absolute: u16_at(d, 2).unwrap_or(0) == 1, ranges }
        }
        b"vibA" => {
            let long_named = |name: &[u8]| -> Option<i32> {
                let mut pat = name.to_vec();
                pat.extend_from_slice(b"long");
                let p = d.windows(pat.len()).position(|w| w == pat.as_slice())?;
                d.get(p + pat.len()..p + pat.len() + 4).map(|v| i32::from_be_bytes([v[0], v[1], v[2], v[3]]))
            };
            Adjustment::Vibrance { vibrance: long_named(b"vibrance").unwrap_or(0) as f32, saturation: long_named(b"Strt").unwrap_or(0) as f32 }
        }
        b"phfl" => {
            // version 2: a colour (space, four u16), density (u32), preserve (u8); only Lab is read
            match (u16_at(d, 0), u16_at(d, 2)) {
                (Some(2), Some(7)) => {
                    let l = u16_at(d, 4).unwrap_or(0) as f32 / 100.0;
                    let a = i16_at(d, 6).unwrap_or(0) as f32 / 100.0;
                    let b = i16_at(d, 8).unwrap_or(0) as f32 / 100.0;
                    let density = u32_at(d, 12).unwrap_or(25) as f32;
                    Adjustment::PhotoFilter { lab: [l, a, b], density, preserve: d.get(16).copied().unwrap_or(1) != 0 }
                }
                _ => Adjustment::Other(*key),
            }
        }
        b"blnc" => {
            // three zones of three i16, then Preserve Luminosity (one byte)
            let v = |k: usize| i16_at(d, k * 2).unwrap_or(0) as f32;
            let zones = [[v(0), v(1), v(2)], [v(3), v(4), v(5)], [v(6), v(7), v(8)]];
            Adjustment::ColorBalance { zones, preserve: d.get(18).copied().unwrap_or(1) != 0 }
        }
        b"blwh" => {
            let keys: [&[u8; 4]; 6] = [b"Rd  ", b"Yllw", b"Grn ", b"Cyn ", b"Bl  ", b"Mgnt"];
            let weights = keys.map(|k| long_of(d, k).unwrap_or(0) as f32);
            let use_tint = {
                let key = b"useTintbool";
                d.windows(key.len()).position(|w| w == key).and_then(|p| d.get(p + key.len())).is_some_and(|v| *v != 0)
            };
            let tint = match (doub_of(d, b"Rd  "), doub_of(d, b"Grn "), doub_of(d, b"Bl  ")) {
                (Some(r), Some(g), Some(b)) if use_tint => Some([r as f32, g as f32, b as f32]),
                _ => None,
            };
            Adjustment::BlackWhite { weights, tint }
        }
        b"GdFl" => match super::descriptor::parse(d).and_then(|v| GradientFill::from_descriptor(&v)) {
            Some(g) => Adjustment::GradientFill(g),
            None => Adjustment::Other(*key),
        },
        b"SoCo" => {
            // version 16, then a descriptor whose "Clr " object holds the doubles "Rd  ", "Grn ", "Bl  "
            match (doub_of(d, b"Rd  "), doub_of(d, b"Grn "), doub_of(d, b"Bl  ")) {
                (Some(r), Some(g), Some(b)) => Adjustment::SolidColor([r as f32, g as f32, b as f32]),
                _ => Adjustment::Other(*key),
            }
        }
        other => Adjustment::Other(*other),
    }
}

/// The additional layer information of an adjustment: its key and data, as `parse` reads them back.
/// Brightness / Contrast is written in its legacy form (no CgEd descriptor).
pub fn encode(a: &Adjustment) -> ([u8; 4], Vec<u8>) {
    let mut d = Vec::new();
    match a {
        Adjustment::Levels(ch) => {
            d.extend(2u16.to_be_bytes());
            let id = LevelsChannel { input: [0.0, 255.0], gamma: 1.0, output: [0.0, 255.0] };
            for k in 0..29 {
                let c = ch.get(k).unwrap_or(&id);
                for v in [c.input[0], c.input[1], c.output[0], c.output[1], c.gamma * 100.0] {
                    d.extend((v.round() as i16).to_be_bytes());
                }
            }
            (*b"levl", d)
        }
        Adjustment::Curves(curves) => {
            // the old block (a byte, version 1, the channels present, their points), then the "Crv "
            // block (version 4) the reference writes too
            d.push(0);
            d.extend(1u16.to_be_bytes());
            let present: Vec<usize> = (0..4).filter(|&k| curves[k].len() >= 2).collect();
            let bitmap: u32 = present.iter().map(|k| 1u32 << k).sum();
            d.extend(bitmap.to_be_bytes());
            let points = |d: &mut Vec<u8>, k: usize| {
                d.extend((curves[k].len() as u16).to_be_bytes());
                for p in &curves[k] {
                    d.extend((p[1].round() as u16).to_be_bytes());
                    d.extend((p[0].round() as u16).to_be_bytes());
                }
            };
            for &k in &present {
                points(&mut d, k);
            }
            d.extend(b"Crv ");
            d.extend(4u16.to_be_bytes());
            d.extend((present.len() as u32).to_be_bytes());
            for &k in &present {
                d.extend((k as u16).to_be_bytes());
                points(&mut d, k);
            }
            // padded to four bytes, as the reference does
            while d.len() % 4 != 0 {
                d.push(0);
            }
            (*b"curv", d)
        }
        Adjustment::HueSat { hue, saturation, lightness, colorize, ranges } => {
            d.extend(2u16.to_be_bytes());
            d.push(colorize.is_some() as u8);
            d.push(0);
            let (ch, cs, cl) = colorize.unwrap_or((0.0, 25.0, 0.0));
            for v in [ch, cs, cl, *hue, *saturation, *lightness] {
                d.extend((v.round() as i16).to_be_bytes());
            }
            // the six ranges: four limits (degrees), hue, saturation, lightness
            for r in ranges {
                for v in r {
                    d.extend((v.round() as i16).to_be_bytes());
                }
            }
            (*b"hue2", d)
        }
        Adjustment::BrightnessContrast { brightness, contrast, legacy, .. } => {
            // the modern form keeps zeros here, its values in the CgEd descriptor (`encode_extra`)
            let (b, c) = if *legacy { (*brightness, *contrast) } else { (0.0, 0.0) };
            for v in [b, c, 127.0] {
                d.extend((v.round() as i16).to_be_bytes());
            }
            d.extend([0, 0]);
            (*b"brit", d)
        }
        Adjustment::Exposure { exposure, offset, gamma } => {
            d.extend(1u16.to_be_bytes());
            for v in [*exposure, *offset, *gamma] {
                d.extend(v.to_bits().to_be_bytes());
            }
            (*b"expA", d)
        }
        Adjustment::Invert => (*b"nvrt", d),
        Adjustment::Posterize(n) => {
            d.extend(n.to_be_bytes());
            d.extend([0, 0]);
            (*b"post", d)
        }
        Adjustment::Threshold(n) => {
            d.extend(n.to_be_bytes());
            d.extend([0, 0]);
            (*b"thrs", d)
        }
        Adjustment::ChannelMixer { mono, rows, gray } => {
            d.extend(1u16.to_be_bytes());
            d.extend((*mono as u16).to_be_bytes());
            let recs: Vec<[f32; 4]> = if *mono { vec![*gray, [0.0; 4], [0.0; 4], [0.0; 4]] } else { vec![rows[0], rows[1], rows[2], [0.0; 4]] };
            for r in recs {
                for v in [r[0], r[1], r[2], 0.0, r[3]] {
                    d.extend((v.round() as i16).to_be_bytes());
                }
            }
            (*b"mixr", d)
        }
        Adjustment::GradientMap { stops, smooth, reverse, dither } => {
            d.extend(3u16.to_be_bytes());
            d.push(*reverse as u8);
            d.push(*dither as u8);
            d.extend(b"Gcls");
            let name: Vec<u16> = "Custom".encode_utf16().chain([0]).collect();
            d.extend((name.len() as u32).to_be_bytes());
            for u in name {
                d.extend(u.to_be_bytes());
            }
            d.extend((stops.len() as u16).to_be_bytes());
            for s in stops {
                d.extend(((s[0].clamp(0.0, 1.0) * 4096.0).round() as u32).to_be_bytes());
                d.extend(((s[4].clamp(0.0, 1.0) * 100.0).round() as u32).to_be_bytes());
                d.extend(0u16.to_be_bytes());
                for c in &s[1..4] {
                    d.extend(((c.clamp(0.0, 255.0) * 257.0).round() as u16).to_be_bytes());
                }
                d.extend([0u8; 4]);
            }
            // two opaque transparency stops
            d.extend(2u16.to_be_bytes());
            for loc in [0u32, 4096] {
                d.extend(loc.to_be_bytes());
                d.extend(50u32.to_be_bytes());
                d.extend(255u16.to_be_bytes());
            }
            // expansion 2, interpolation, length 32, mode, seed, show transparency, vector colour, roughness,
            // colour model, minimum and maximum colours
            d.extend(2u16.to_be_bytes());
            d.extend(((smooth.clamp(0.0, 1.0) * 4096.0).round() as u16).to_be_bytes());
            d.extend(32u16.to_be_bytes());
            d.extend(0u16.to_be_bytes());
            d.extend(0u32.to_be_bytes());
            d.extend(0u16.to_be_bytes());
            d.extend(0u16.to_be_bytes());
            d.extend(2048u32.to_be_bytes());
            d.extend(3u16.to_be_bytes());
            d.extend([0u8; 8]);
            for _ in 0..4 {
                d.extend(0x8000u16.to_be_bytes());
            }
            d.extend([0u8; 4]);
            (*b"grdm", d)
        }
        Adjustment::SelectiveColor { absolute, ranges } => {
            d.extend(1u16.to_be_bytes());
            d.extend((*absolute as u16).to_be_bytes());
            d.extend([0u8; 8]);
            for r in ranges {
                for v in r {
                    d.extend((v.round().clamp(-100.0, 100.0) as i16).to_be_bytes());
                }
            }
            (*b"selc", d)
        }
        Adjustment::Vibrance { vibrance, saturation } => {
            // version 16; a descriptor with "vibrance" and "Strt"
            d.extend(16u32.to_be_bytes());
            d.extend(1u32.to_be_bytes());
            d.extend(0u16.to_be_bytes());
            d.extend(0u32.to_be_bytes());
            d.extend(b"null");
            d.extend(2u32.to_be_bytes());
            d.extend(8u32.to_be_bytes());
            d.extend(b"vibrance");
            d.extend(b"long");
            d.extend((vibrance.round().clamp(-100.0, 100.0) as i32).to_be_bytes());
            d.extend(0u32.to_be_bytes());
            d.extend(b"Strt");
            d.extend(b"long");
            d.extend((saturation.round().clamp(-100.0, 100.0) as i32).to_be_bytes());
            (*b"vibA", d)
        }
        Adjustment::PhotoFilter { lab, density, preserve } => {
            d.extend(2u16.to_be_bytes());
            d.extend(7u16.to_be_bytes());
            d.extend(((lab[0] * 100.0).round().clamp(0.0, 10000.0) as u16).to_be_bytes());
            d.extend(((lab[1] * 100.0).round().clamp(-12800.0, 12700.0) as i16).to_be_bytes());
            d.extend(((lab[2] * 100.0).round().clamp(-12800.0, 12700.0) as i16).to_be_bytes());
            d.extend(0u16.to_be_bytes());
            d.extend((density.round().clamp(1.0, 100.0) as u32).to_be_bytes());
            d.push(*preserve as u8);
            d.extend([0, 0, 0]);
            (*b"phfl", d)
        }
        Adjustment::ColorBalance { zones, preserve } => {
            for z in zones {
                for v in z {
                    d.extend((v.round().clamp(-100.0, 100.0) as i16).to_be_bytes());
                }
            }
            d.push(*preserve as u8);
            d.push(0);
            (*b"blnc", d)
        }
        Adjustment::BlackWhite { weights, tint } => {
            // version 16; a descriptor with the six weights, useTint, tintColor (RGBC), bwPresetKind
            d.extend(16u32.to_be_bytes());
            let name = |d: &mut Vec<u8>| {
                d.extend(1u32.to_be_bytes());
                d.extend(0u16.to_be_bytes());
            };
            let key = |d: &mut Vec<u8>, k: &[u8]| {
                d.extend(if k.len() == 4 { 0u32 } else { k.len() as u32 }.to_be_bytes());
                d.extend(k);
            };
            name(&mut d);
            key(&mut d, b"null");
            d.extend(9u32.to_be_bytes());
            let keys: [&[u8; 4]; 6] = [b"Rd  ", b"Yllw", b"Grn ", b"Cyn ", b"Bl  ", b"Mgnt"];
            for (k, w) in keys.iter().zip(weights) {
                key(&mut d, *k);
                d.extend(b"long");
                d.extend((w.round() as i32).to_be_bytes());
            }
            key(&mut d, b"useTint");
            d.extend(b"bool");
            d.push(tint.is_some() as u8);
            key(&mut d, b"tintColor");
            d.extend(b"Objc");
            name(&mut d);
            key(&mut d, b"RGBC");
            d.extend(3u32.to_be_bytes());
            let t = tint.unwrap_or([225.0, 211.0, 179.0]);
            for (k, v) in [(b"Rd  ", t[0]), (b"Grn ", t[1]), (b"Bl  ", t[2])] {
                key(&mut d, k);
                d.extend(b"doub");
                d.extend((v as f64).to_be_bytes());
            }
            // a custom setting
            key(&mut d, b"bwPresetKind");
            d.extend(b"long");
            d.extend(4i32.to_be_bytes());
            (*b"blwh", d)
        }
        Adjustment::GradientFill(g) => (*b"GdFl", super::descriptor::encode(&g.to_descriptor())),
        Adjustment::SolidColor(c) => {
            // version 16; a descriptor (no name, class "null") with one item: "Clr " an RGBC object
            d.extend(16u32.to_be_bytes());
            let name = |d: &mut Vec<u8>| {
                d.extend(1u32.to_be_bytes());
                d.extend(0u16.to_be_bytes());
            };
            let id = |d: &mut Vec<u8>, k: &[u8; 4]| {
                d.extend(0u32.to_be_bytes());
                d.extend(k);
            };
            name(&mut d);
            id(&mut d, b"null");
            d.extend(1u32.to_be_bytes());
            id(&mut d, b"Clr ");
            d.extend(b"Objc");
            name(&mut d);
            id(&mut d, b"RGBC");
            d.extend(3u32.to_be_bytes());
            for (k, v) in [(b"Rd  ", c[0]), (b"Grn ", c[1]), (b"Bl  ", c[2])] {
                id(&mut d, k);
                d.extend(b"doub");
                d.extend((v as f64).to_be_bytes());
            }
            (*b"SoCo", d)
        }
        Adjustment::Other(k) => (*k, d),
    }
}

/// A second block some adjustments need: the modern Brightness / Contrast's CgEd descriptor (its values
/// and useLegacy false), as the reference writes it.
pub fn encode_extra(a: &Adjustment) -> Option<([u8; 4], Vec<u8>)> {
    let Adjustment::BrightnessContrast { brightness, contrast, legacy: false, early } = a else { return None };
    let mut d = Vec::new();
    d.extend(16u32.to_be_bytes());
    d.extend(1u32.to_be_bytes());
    d.extend(0u16.to_be_bytes());
    let key = |d: &mut Vec<u8>, k: &[u8]| {
        d.extend(if k.len() == 4 { 0u32 } else { k.len() as u32 }.to_be_bytes());
        d.extend(k);
    };
    key(&mut d, b"null");
    if *early || brightness.round() != 0.0 {
        // the earlier form, or with a brightness: the earlier form (seven items, no brightness mode), whose "Brgh" the reference
        // applies (its newer form, in its "Light" mode, leaves "Brgh" out)
        d.extend(7u32.to_be_bytes());
        for (k, v) in [(&b"Vrsn"[..], 1i32), (b"Brgh", brightness.round() as i32), (b"Cntr", contrast.round() as i32), (b"means", 127)] {
            key(&mut d, k);
            d.extend(b"long");
            d.extend(v.to_be_bytes());
        }
        for k in [&b"Lab "[..], b"useLegacy", b"Auto"] {
            key(&mut d, k);
            d.extend(b"bool");
            d.push(0);
        }
        return Some((*b"CgEd", d));
    }
    // the reference's own thirteen items, in its order
    d.extend(13u32.to_be_bytes());
    let long = |d: &mut Vec<u8>, k: &[u8], v: i32| {
        key(d, k);
        d.extend(b"long");
        d.extend(v.to_be_bytes());
    };
    let boolean = |d: &mut Vec<u8>, k: &[u8]| {
        key(d, k);
        d.extend(b"bool");
        d.push(0);
    };
    long(&mut d, b"Vrsn", 1);
    key(&mut d, b"brightnessExposure");
    d.extend(b"doub");
    d.extend(0f64.to_be_bytes());
    long(&mut d, b"Brgh", brightness.round() as i32);
    long(&mut d, b"Cntr", contrast.round() as i32);
    for k in [&b"brightnessWhites"[..], b"brightnessBlacks", b"brightnessHighlights", b"brightnessShadows"] {
        long(&mut d, k, 0);
    }
    long(&mut d, b"means", 127);
    boolean(&mut d, b"Lab ");
    key(&mut d, b"brightnessMode");
    d.extend(b"enum");
    key(&mut d, b"brightnessModeType");
    key(&mut d, b"brightnessModeLight");
    boolean(&mut d, b"useLegacy");
    boolean(&mut d, b"Auto");
    Some((*b"CgEd", d))
}

/// An integer of a descriptor: the 4-byte key, "long", the value.
fn doub_of(c: &[u8], key: &[u8; 4]) -> Option<f64> {
    let mut pat = key.to_vec();
    pat.extend_from_slice(b"doub");
    let p = c.windows(pat.len()).position(|w| w == pat.as_slice())?;
    c.get(p + 8..p + 16).map(|v| f64::from_be_bytes([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]]))
}

fn long_of(c: &[u8], key: &[u8; 4]) -> Option<i32> {
    let mut pat = key.to_vec();
    pat.extend_from_slice(b"long");
    let p = c.windows(pat.len()).position(|w| w == pat.as_slice())?;
    c.get(p + 8..p + 12).map(|v| i32::from_be_bytes([v[0], v[1], v[2], v[3]]))
}

/// The "useLegacy" boolean of a CgEd descriptor (true when absent: an old file).
fn legacy_flag(c: &[u8]) -> bool {
    let key = b"useLegacybool";
    match c.windows(key.len()).position(|w| w == key) {
        Some(p) => c.get(p + key.len()).copied().unwrap_or(1) != 0,
        None => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_and_exposure() {
        let mut d = vec![0, 2];
        for v in [20i16, 220, 10, 245, 130] {
            d.extend(v.to_be_bytes());
        }
        let Adjustment::Levels(l) = parse(b"levl", &d, None) else { panic!() };
        assert_eq!(l[0], LevelsChannel { input: [20.0, 220.0], gamma: 1.3, output: [10.0, 245.0] });
        assert!(l[1].identity());
        let mut e = vec![0, 1];
        for v in [1.0f32, 0.02, 0.9] {
            e.extend(v.to_bits().to_be_bytes());
        }
        assert_eq!(parse(b"expA", &e, None), Adjustment::Exposure { exposure: 1.0, offset: 0.02, gamma: 0.9 });
    }

    #[test]
    fn round_trip() {
        let all = [
            Adjustment::Levels([LevelsChannel { input: [20.0, 220.0], gamma: 1.3, output: [10.0, 245.0] }, LevelsChannel { input: [0.0, 255.0], gamma: 1.0, output: [0.0, 255.0] }, LevelsChannel { input: [5.0, 250.0], gamma: 0.8, output: [0.0, 255.0] }, LevelsChannel { input: [0.0, 255.0], gamma: 1.0, output: [0.0, 255.0] }]),
            Adjustment::Curves([vec![[0.0, 0.0], [64.0, 40.0], [255.0, 255.0]], vec![[0.0, 0.0], [128.0, 160.0], [255.0, 255.0]], Vec::new(), Vec::new()]),
            Adjustment::HueSat { hue: 30.0, saturation: -20.0, lightness: 10.0, colorize: None, ranges: [[315.0, 345.0, 15.0, 45.0, 25.0, -10.0, 30.0], [15.0, 45.0, 75.0, 105.0, 0.0, 0.0, 0.0], [75.0, 105.0, 135.0, 165.0, 0.0, 0.0, 0.0], [135.0, 165.0, 195.0, 225.0, 0.0, 0.0, 0.0], [195.0, 225.0, 255.0, 285.0, 0.0, 40.0, 0.0], [255.0, 285.0, 315.0, 345.0, 0.0, 0.0, 0.0]] },
            Adjustment::SolidColor([200.0, 90.5, 40.0]),
            Adjustment::Invert,
            Adjustment::Posterize(4),
            Adjustment::Threshold(140),
            Adjustment::ChannelMixer { mono: false, rows: [[80.0, 20.0, 0.0, 0.0], [0.0, 100.0, 10.0, 0.0], [-10.0, 30.0, 90.0, 5.0]], gray: [40.0, 40.0, 20.0, 0.0] },
            Adjustment::BlackWhite { weights: [60.0, 30.0, 40.0, 70.0, 10.0, 90.0], tint: None },
            Adjustment::ColorBalance { zones: [[20.0, -10.0, 5.0], [-15.0, 25.0, -30.0], [10.0, 0.0, -20.0]], preserve: true },
            Adjustment::PhotoFilter { lab: [67.19, 33.14, 72.79], density: 60.0, preserve: true },
            Adjustment::Vibrance { vibrance: -40.0, saturation: 30.0 },
            Adjustment::GradientMap { stops: vec![[0.0, 10.0, 10.0, 60.0, 0.5], [0.375, 200.0, 40.0, 90.0, 0.3], [1.0, 255.0, 240.0, 200.0, 0.7]], smooth: 1.0, reverse: false, dither: false },
            Adjustment::SelectiveColor { absolute: true, ranges: [[30.0, -20.0, 10.0, 5.0], [0.0; 4], [0.0; 4], [0.0; 4], [-40.0, 25.0, 0.0, -10.0], [0.0; 4], [0.0; 4], [10.0, 0.0, -15.0, 20.0], [0.0; 4]] },
            Adjustment::BlackWhite { weights: [40.0, 60.0, 40.0, 60.0, 20.0, 80.0], tint: Some([225.0, 211.0, 179.0]) },
            Adjustment::BrightnessContrast { brightness: 40.0, contrast: 20.0, legacy: true, early: false },
            Adjustment::Exposure { exposure: 1.0, offset: 0.02, gamma: 0.9 },
        ];
        for a in all {
            let (key, d) = encode(&a);
            assert_eq!(parse(&key, &d, None), a, "{key:?}");
        }
    }

    #[test]
    fn curves_and_legacy() {
        let mut d = vec![0, 0, 1];
        d.extend(3u32.to_be_bytes());
        d.extend(2u16.to_be_bytes());
        for (out, inp) in [(0u16, 0u16), (210, 192)] {
            d.extend(out.to_be_bytes());
            d.extend(inp.to_be_bytes());
        }
        d.extend(1u16.to_be_bytes());
        d.extend(160u16.to_be_bytes());
        d.extend(128u16.to_be_bytes());
        let Adjustment::Curves(c) = parse(b"curv", &d, None) else { panic!() };
        assert_eq!(c[0], vec![[0.0, 0.0], [192.0, 210.0]]);
        assert_eq!(c[1], vec![[128.0, 160.0]]);
        assert!(c[2].is_empty());
        let brit = [0u8, 40, 0, 20, 0, 0, 0];
        let mut cged = b"....useLegacybool\x00....Brghlong".to_vec();
        cged.extend(45i32.to_be_bytes());
        cged.extend(b"Cntrlong");
        cged.extend((-5i32).to_be_bytes());
        assert_eq!(parse(b"brit", &brit, Some(&cged)), Adjustment::BrightnessContrast { brightness: 45.0, contrast: -5.0, legacy: false, early: true });
        assert_eq!(parse(b"brit", &brit, None), Adjustment::BrightnessContrast { brightness: 40.0, contrast: 20.0, legacy: true, early: false });
        // the modern form written: brit and CgEd read back
        let modern = Adjustment::BrightnessContrast { brightness: -30.0, contrast: 15.0, legacy: false, early: true };
        let (_, bd) = encode(&modern);
        let (_, cd) = encode_extra(&modern).unwrap();
        assert_eq!(parse(b"brit", &bd, Some(&cd)), modern);
    }
}

/// A gradient fill layer's settings (see `Adjustment::GradientFill`).
#[derive(Clone, Debug, PartialEq)]
pub struct GradientFill {
    pub style: u8,
    pub angle: f32,
    pub scale: f32,
    pub offset: [f32; 2],
    pub reverse: bool,
    pub dither: bool,
    pub align: bool,
    pub smooth: f32,
    pub stops: Vec<[f32; 5]>,
    pub trans: Vec<[f32; 3]>,
}

impl Default for GradientFill {
    fn default() -> Self {
        GradientFill {
            style: 0,
            angle: 90.0,
            scale: 100.0,
            offset: [0.0, 0.0],
            reverse: false,
            dither: false,
            align: true,
            smooth: 1.0,
            stops: vec![[0.0, 0.0, 0.0, 0.0, 0.5], [1.0, 255.0, 255.0, 255.0, 0.5]],
            trans: vec![[0.0, 1.0, 0.5], [1.0, 1.0, 0.5]],
        }
    }
}

const GRADIENT_STYLES: [&str; 5] = ["Lnr ", "Rdl ", "Angl", "Rflc", "Dmnd"];

impl GradientFill {
    /// From the layer's descriptor (only solid gradients of RGB stops; the reference leaves out the
    /// settings at their defaults).
    pub fn from_descriptor(v: &super::descriptor::DVal) -> Option<GradientFill> {
        use super::descriptor::DVal;
        let mut g = GradientFill { angle: 0.0, ..Default::default() };
        if let Some(DVal::Enum(_, e)) = v.get("Type") {
            g.style = GRADIENT_STYLES.iter().position(|s| s == e).unwrap_or(0) as u8;
        }
        if let Some(a) = v.get("Angl").and_then(DVal::num) {
            g.angle = a as f32;
        }
        if let Some(a) = v.get("Scl ").and_then(DVal::num) {
            g.scale = a as f32;
        }
        if let Some(o) = v.get("Ofst") {
            g.offset = [o.get("Hrzn").and_then(DVal::num).unwrap_or(0.0) as f32, o.get("Vrtc").and_then(DVal::num).unwrap_or(0.0) as f32];
        }
        let flag = |k: &str, d: bool| match v.get(k) {
            Some(DVal::Bool(b)) => *b,
            _ => d,
        };
        g.reverse = flag("Rvrs", false);
        g.dither = flag("Dthr", false);
        g.align = flag("Algn", true);
        let grad = v.get("Grad")?;
        if let Some(DVal::Enum(_, f)) = grad.get("GrdF") {
            if f != "CstS" {
                return None;
            }
        }
        g.smooth = (grad.get("Intr").and_then(DVal::num).unwrap_or(4096.0) / 4096.0) as f32;
        let loc = |o: &DVal| o.get("Lctn").and_then(DVal::num).unwrap_or(0.0) as f32 / 4096.0;
        let mid = |o: &DVal| o.get("Mdpn").and_then(DVal::num).unwrap_or(50.0) as f32 / 100.0;
        if let Some(DVal::List(l)) = grad.get("Clrs") {
            g.stops = l
                .iter()
                .map(|o| {
                    let c = o.get("Clr ");
                    let ch = |k: &str| c.and_then(|c| c.get(k)).and_then(DVal::num).unwrap_or(0.0) as f32;
                    let rgb = match c {
                        Some(DVal::Obj(class, _)) if class == "RGBC" => [ch("Rd  "), ch("Grn "), ch("Bl  ")],
                        Some(DVal::Obj(class, _)) if class == "Grsc" => [255.0 * (1.0 - ch("Gry ") / 100.0); 3],
                        _ => [0.0; 3],
                    };
                    [loc(o), rgb[0], rgb[1], rgb[2], mid(o)]
                })
                .collect();
        }
        if let Some(DVal::List(l)) = grad.get("Trns") {
            g.trans = l.iter().map(|o| [loc(o), o.get("Opct").and_then(DVal::num).unwrap_or(100.0) as f32 / 100.0, mid(o)]).collect();
        }
        (!g.stops.is_empty()).then_some(g)
    }

    /// Its descriptor, every setting written.
    pub fn to_descriptor(&self) -> super::descriptor::DVal {
        use super::descriptor::DVal;
        let s = |k: &str| k.to_string();
        let rgb = |c: &[f32]| DVal::Obj(s("RGBC"), vec![(s("Rd  "), DVal::Doub(c[0] as f64)), (s("Grn "), DVal::Doub(c[1] as f64)), (s("Bl  "), DVal::Doub(c[2] as f64))]);
        let loc = |v: f32| DVal::Long((v.clamp(0.0, 1.0) * 4096.0).round() as i32);
        let mid = |v: f32| DVal::Long((v.clamp(0.0, 1.0) * 100.0).round() as i32);
        let stops = self
            .stops
            .iter()
            .map(|c| DVal::Obj(s("Clrt"), vec![(s("Clr "), rgb(&c[1..4])), (s("Type"), DVal::Enum(s("Clry"), s("UsrS"))), (s("Lctn"), loc(c[0])), (s("Mdpn"), mid(c[4]))]))
            .collect();
        let trans = self.trans.iter().map(|t| DVal::Obj(s("TrnS"), vec![(s("Opct"), DVal::Unit(s("#Prc"), (t[1] * 100.0) as f64)), (s("Lctn"), loc(t[0])), (s("Mdpn"), mid(t[2]))])).collect();
        let grad = DVal::Obj(
            s("Grdn"),
            vec![
                (s("Nm  "), DVal::Text(s("Custom"))),
                (s("GrdF"), DVal::Enum(s("GrdF"), s("CstS"))),
                (s("Intr"), DVal::Doub((self.smooth.clamp(0.0, 1.0) * 4096.0).round() as f64)),
                (s("Clrs"), DVal::List(stops)),
                (s("Trns"), DVal::List(trans)),
            ],
        );
        DVal::Obj(
            s("null"),
            vec![
                (s("Dthr"), DVal::Bool(self.dither)),
                (s("Rvrs"), DVal::Bool(self.reverse)),
                (s("Angl"), DVal::Unit(s("#Ang"), self.angle as f64)),
                (s("Type"), DVal::Enum(s("GrdT"), s(GRADIENT_STYLES[(self.style as usize).min(4)]))),
                (s("Algn"), DVal::Bool(self.align)),
                (s("Scl "), DVal::Unit(s("#Prc"), self.scale as f64)),
                (s("Ofst"), DVal::Obj(s("Pnt "), vec![(s("Hrzn"), DVal::Unit(s("#Prc"), self.offset[0] as f64)), (s("Vrtc"), DVal::Unit(s("#Prc"), self.offset[1] as f64))])),
                (s("Grad"), grad),
            ],
        )
    }
}
