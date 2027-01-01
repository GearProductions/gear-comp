//! The lens library for the flare ghosts: published prescriptions, scaled
//! to the camera's focal length when traced (gear_pt::optics).
//!
//! Four textbook designs (pbrt-v4-scenes `lenses/`, radius / thickness /
//! index / clear diameter) and real lenses from their patents (flaresim `.lens`
//! files, converted from the photonstophotos.net Optical Bench; MIT, see
//! `lenses/NOTICE.md`). Each real lens has its own glasses (index and
//! Abbe number per element); zooms are at one position (shortest focal
//! length unless named).

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// How a prescription's table is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LensFormat {
    /// pbrt-v4: radius, thickness, index (0: the stop), clear diameter.
    Pbrt,
    /// flaresim `.lens`: radius (`stop`), thickness, index, Abbe number,
    /// clear diameter (the column is named semi_ap, but its values are
    /// diameters: the f-numbers then agree with the lenses'), coating.
    Flaresim,
}

/// Kind of lens, for grouping the list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LensGroup {
    Generic,
    Normal,
    Wide,
    Telephoto,
    Zoom,
    Fisheye,
    Vintage,
}

impl LensGroup {
    pub const ALL: [LensGroup; 7] = [LensGroup::Generic, LensGroup::Normal, LensGroup::Wide, LensGroup::Telephoto, LensGroup::Zoom, LensGroup::Fisheye, LensGroup::Vintage];
    pub fn label(self) -> &'static str {
        match self {
            LensGroup::Generic => "Generic designs",
            LensGroup::Normal => "Normal and fast",
            LensGroup::Wide => "Wide angle",
            LensGroup::Telephoto => "Telephoto",
            LensGroup::Zoom => "Zoom",
            LensGroup::Fisheye => "Fisheye",
            LensGroup::Vintage => "Vintage",
        }
    }
}

pub struct LensEntry {
    /// Saved in the scene (`gear:flare:lens`); never changes.
    pub token: &'static str,
    pub label: &'static str,
    pub group: LensGroup,
    pub format: LensFormat,
    pub prescription: &'static str,
}

const DGAUSS_50: &str = "
# D-GAUSS F/2 22deg HFOV, US patent 2,673,491 Tronnier, Modern Lens Design p.312, scaled to 50 mm
29.475 3.76 1.67 25.2
84.83 0.12 1 25.2
19.275 4.025 1.67 23
40.77 3.275 1.699 23
12.75 5.705 1 18
0 4.5 0 17.1
-14.495 1.18 1.603 17
40.77 6.065 1.658 20
-20.385 0.19 1 20
437.065 3.22 1.717 20
-39.73 0 1 20
";
const WIDE_22: &str = "
# Wide-angle (38-degree) lens, Nakamura, Modern Lens Design p.360, scaled to 22 mm
35.98738 1.21638 1.54 23.716
11.69718 9.9957 1 17.996
13.08714 5.12622 1.772 12.364
-22.63294 1.76924 1.617 9.812
71.05802 0.8184 1 9.152
0 2.27766 0 8.756
-9.58584 2.43254 1.617 8.184
-11.28864 0.11506 1 9.152
-166.7765 3.09606 1.713 10.648
-7.5911 1.32682 1.805 11.44
-16.7662 3.98068 1 12.276
-7.70286 1.21638 1.617 13.42
-11.97328 0 1 17.996
";
const TELE_250: &str = "
# Sigler super achromate telephoto, EFL 254 mm F/5.6, Modern Lens Design p.175, scaled to 250 mm
54.6275 12.52 1.529 47.5
-86.365 3.755 1.599 44.5
271.7625 2.8175 1 41.5
0 67.4125 0 40.5
-32.13 3.755 1.613 31.5
49.5325 12.52 1.603 33.5
-50.945 0 1 37
";
const FISHEYE_10: &str = "
# Muller 16mm/f4 155.9 FOV fisheye, Modern Lens Design p.164, scaled to 10 mm
30.2249 0.8335 1.62 30.34
11.3931 7.4136 1 20.68
75.2019 1.0654 1.639 17.8
8.3349 11.1549 1 13.42
9.5882 2.0054 1.654 9.02
43.8677 5.3895 1 8.14
0 1.4163 0 6.08
29.4541 2.1934 1.517 5.96
-5.2265 0.9714 1.805 5.84
-14.2884 0.0627 1 5.96
-22.3726 0.94 1.673 5.96
-15.0404 0 1 6.52
";

macro_rules! real {
    ($token:literal, $label:literal, $group:ident, $file:literal) => {
        LensEntry { token: $token, label: $label, group: LensGroup::$group, format: LensFormat::Flaresim, prescription: include_str!(concat!("lenses/", $file)) }
    };
}

/// The library, in list order. Append only: the index is the lens.
pub const LENSES: &[LensEntry] = &[
    LensEntry { token: "doubleGauss", label: "Double Gauss 50 mm f/2", group: LensGroup::Generic, format: LensFormat::Pbrt, prescription: DGAUSS_50 },
    LensEntry { token: "wideAngle", label: "Wide angle 22 mm f/4", group: LensGroup::Generic, format: LensFormat::Pbrt, prescription: WIDE_22 },
    LensEntry { token: "telephoto", label: "Telephoto 250 mm f/5.6", group: LensGroup::Generic, format: LensFormat::Pbrt, prescription: TELE_250 },
    LensEntry { token: "fisheye", label: "Fisheye 10 mm f/4", group: LensGroup::Generic, format: LensFormat::Pbrt, prescription: FISHEYE_10 },
    real!("nikkor50f12", "Nikon AI Nikkor 50 mm f/1.2S", Normal, "nikkor_50_f1.2.lens"),
    real!("canonFd50f12L", "Canon FD 50 mm f/1.2L", Normal, "canon_fd_50_f1.2l.lens"),
    real!("summicron50f2", "Leica Summicron-M 50 mm f/2", Normal, "leica_summicron_50_f2.lens"),
    real!("nikkorZ50f12", "Nikon Nikkor Z 50 mm f/1.2 S", Normal, "nikkor_z_50_f1.2.lens"),
    real!("summilux35f14", "Leica Summilux-M 35 mm f/1.4", Normal, "leica_summilux_35_f1.4.lens"),
    real!("nikkor35f14", "Nikon AI Nikkor 35 mm f/1.4S", Normal, "nikkor_35_f1.4.lens"),
    real!("summilux28f14", "Leica Summilux-M 28 mm f/1.4", Wide, "leica_summilux_28_f1.4.lens"),
    real!("canonEf14f28L", "Canon EF 14 mm f/2.8L", Wide, "canon_ef_14_f2.8l.lens"),
    real!("samyang14f28", "Samyang AF 14 mm f/2.8", Wide, "samyang_14_f2.8.lens"),
    real!("superAngulon21f4", "Leica Super-Angulon-R 21 mm f/4", Wide, "leica_super_angulon_21_f4.lens"),
    real!("angenieux35f25", "Angénieux 35 mm f/2.5 R1", Wide, "angenieux_35_f2.5.lens"),
    real!("nikkor85f14", "Nikon AF Nikkor 85 mm f/1.4D", Telephoto, "nikkor_85_f1.4d.lens"),
    real!("nikkor135f28", "Nikon AI Nikkor 135 mm f/2.8S", Telephoto, "nikkor_135_f2.8.lens"),
    real!("angenieux180f23", "Angénieux DEM 180 mm f/2.3 APO", Telephoto, "angenieux_180_f2.3.lens"),
    real!("nikkor200f2", "Nikon AI Nikkor 200 mm f/2 IF-ED", Telephoto, "nikkor_200_f2.lens"),
    real!("apoTelyt280f28", "Leica APO-Telyt-R 280 mm f/2.8", Telephoto, "leica_apo_telyt_280_f2.8.lens"),
    real!("canonEf24_70f28L", "Canon EF 24-70 mm f/2.8L II (at 24 mm)", Zoom, "canon_ef_24-70_f2.8l.lens"),
    real!("nikkor80_200f28", "Nikon AF-S 80-200 mm f/2.8D (at 80 mm)", Zoom, "nikkor_80-200_f2.8.lens"),
    real!("nikkorFisheye16f28", "Nikon AF Fisheye-Nikkor 16 mm f/2.8D", Fisheye, "nikkor_fisheye_16_f2.8.lens"),
    real!("canonFisheye15f28", "Canon EF 15 mm f/2.8 Fisheye", Fisheye, "canon_ef_fisheye_15_f2.8.lens"),
    real!("aeroEktar153f35", "Kodak Aero Ektar 153 mm f/3.5", Vintage, "kodak_aero_ektar_153_f3.5.lens"),
    real!("ektar100f45", "Kodak Ektar 100 mm f/4.5", Vintage, "kodak_ektar_100_f4.5.lens"),
    real!("dagor240f68", "Goerz Dagor 240 mm f/6.8", Vintage, "goerz_dagor_240_f6.8.lens"),
];

/// A lens of the library.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct LensDesign(u16);

#[allow(non_upper_case_globals)]
impl LensDesign {
    /// Double Gauss f/2 normal lens (Tronnier, US 2,673,491), 6 elements.
    pub const DoubleGauss: LensDesign = LensDesign(0);
    /// Wide angle f/4 (Nakamura), 8 elements.
    pub const WideAngle: LensDesign = LensDesign(1);
    /// Telephoto f/5.6 (Sigler super achromat), 4 elements.
    pub const Telephoto: LensDesign = LensDesign(2);
    /// Fisheye f/4 155° (Muller), 7 elements. Its ghosts follow fisheye
    /// optics while the render stays rectilinear.
    pub const Fisheye: LensDesign = LensDesign(3);

    /// Every lens, in list order.
    pub fn all() -> impl Iterator<Item = LensDesign> {
        (0..LENSES.len() as u16).map(LensDesign)
    }
    /// Position in the library (a cache key, not saved).
    pub fn index(self) -> u16 {
        self.0
    }
    pub fn entry(self) -> &'static LensEntry {
        &LENSES[(self.0 as usize).min(LENSES.len() - 1)]
    }
    pub fn label(self) -> &'static str {
        self.entry().label
    }
    pub fn token(self) -> &'static str {
        self.entry().token
    }
    pub fn group(self) -> LensGroup {
        self.entry().group
    }
    pub fn from_token(t: &str) -> Option<Self> {
        Self::all().find(|l| l.token() == t)
    }
}

impl Serialize for LensDesign {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.token())
    }
}

impl<'de> Deserialize<'de> for LensDesign {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let t = String::deserialize(d)?;
        // Tokens, and the variant names the four first lenses were saved under.
        let legacy = ["DoubleGauss", "WideAngle", "Telephoto", "Fisheye"].iter().position(|n| *n == t).map(|i| LensDesign(i as u16));
        Ok(LensDesign::from_token(&t).or(legacy).unwrap_or_default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_unique_and_round_trip() {
        let mut seen = std::collections::HashSet::new();
        for l in LensDesign::all() {
            assert!(seen.insert(l.token()), "duplicate token {}", l.token());
            assert_eq!(LensDesign::from_token(l.token()), Some(l));
            let j = serde_json::to_string(&l).unwrap();
            assert_eq!(serde_json::from_str::<LensDesign>(&j).unwrap(), l);
        }
        assert_eq!(serde_json::from_str::<LensDesign>("\"Telephoto\"").unwrap(), LensDesign::Telephoto);
    }
}
