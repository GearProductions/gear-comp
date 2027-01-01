//! Describe the output encoding of a PNG without changing its samples.

use super::WriteOptions;

/// Is this the config's Rec.709 gamma 2.4 display space? By its interop ID, or, in a config
/// older than OCIO 2.5 (they have none: the one shipped with Gear Comp is a 2.4), by the alias
/// that every ACES config gives this space.
fn is_g24_rec709(interop_id: &str, aliases: &[String]) -> bool {
    if !interop_id.is_empty() {
        return interop_id == "g24_rec709_display";
    }
    aliases.iter().any(|a| a.eq_ignore_ascii_case("rec1886_rec709_display") || a.eq_ignore_ascii_case("g24_rec709_display"))
}

/// The same display may also offer a Raw view. Follow the view's colour
/// space, including shared views.
fn rec709(config: Option<&str>, display: &str, view: &str, out_space: &str) -> Option<bool> {
    let path = adam_ocio::find_config(config)?;
    let cfg = adam_ocio::ops::config(&path).ok()?;
    let src = cfg.role("scene_linear").or_else(|| cfg.colorspace("ACEScg"))?;
    let dst = if display.is_empty() {
        cfg.colorspace(&cfg.resolve_vars(out_space))?
    } else {
        let d = cfg.display(display)?;
        let v = cfg.view(d, view)?;
        let name = if v.colorspace.eq_ignore_ascii_case("<USE_DISPLAY_NAME>") { &d.name } else { &v.colorspace };
        cfg.colorspace(name)?
    };
    Some(!src.is_data && !dst.is_data && is_g24_rec709(&dst.interop_id, &dst.aliases))
}

pub(super) fn header(w: u32, h: u32, icc: Option<&[u8]>, display: &str, view: &str, config: Option<&str>, opts: &WriteOptions) -> png::Info<'static> {
    let mut info = png::Info::with_size(w, h);
    info.color_type = png::ColorType::Rgba;
    info.icc_profile = icc.map(|b| std::borrow::Cow::Owned(b.to_vec()));
    if icc.is_none()
        && opts.keep.is_none()
        && (display.is_empty() != opts.out_space.is_empty())
        && rec709(config, display, view, &opts.out_space) == Some(true)
    {
        info.source_gamma = Some(png::ScaledFloat::from_scaled(41667)); // round(100000 / 2.4)
        info.source_chromaticities = Some(adam_engine::image_io::png_rec709_chromaticities());
    }
    info
}

#[cfg(test)]
mod tests {
    use super::*;
    use adam_engine::image_io::{self, InputSpace};
    use std::time::Instant;

    const CONFIG: &str = "ocio://cg-config-v4.0.0_aces-v2.0_ocio-v2.5";
    const DISPLAY: &str = "Rec.1886 Rec.709 - Display";
    const VIEW: &str = "ACES 2.0 - SDR 100 nits (Rec.709)";

    #[test]
    fn ocio_write_preserves_alpha_bits() {
        let alpha = [0.0, -0.0, 1.0, 0.375, -0.25, f32::from_bits(1), f32::INFINITY, f32::from_bits(0x7fc0_1234)];
        let mut img: Vec<_> = (0..17_003).flat_map(|i| [0.18, 0.23, 1.5, alpha[i % alpha.len()]]).collect();
        assert!(crate::display_transform(DISPLAY, VIEW, Some(CONFIG), &mut img).unwrap().is_none());
        assert_ne!(img[0], 0.18);
        for (i, p) in img.as_chunks::<4>().0.iter().enumerate() {
            assert_eq!(p[3].to_bits(), alpha[i % alpha.len()].to_bits(), "pixel {i}");
        }
    }

    #[test]
    fn only_a_known_unmixed_output_gets_the_tag() {
        fn check(display: &str, view: &str, icc: Option<&[u8]>, opts: &WriteOptions) -> Option<u32> {
            header(1, 1, icc, display, view, Some(CONFIG), opts).source_gamma.map(png::ScaledFloat::into_scaled)
        }
        let opts = WriteOptions::default();
        assert_eq!(check(DISPLAY, VIEW, None, &opts), Some(41667));
        assert_eq!(check(DISPLAY, "Un-tone-mapped", None, &opts), Some(41667));
        assert_eq!(check(DISPLAY, "Raw", None, &opts), None);
        assert_eq!(check("sRGB - Display", VIEW, None, &opts), None);
        assert_eq!(check("", "", None, &opts), None);
        assert_eq!(check(DISPLAY, "Unknown", None, &opts), None);
        assert_eq!(check(DISPLAY, VIEW, Some(&[1, 2]), &opts), None);
        assert_eq!(check(DISPLAY, VIEW, None, &WriteOptions { keep: Some(Default::default()), ..Default::default() }), None);
        let output = WriteOptions { out_space: "g24_rec709_display".into(), ..Default::default() };
        assert_eq!(check("", "", None, &output), Some(41667));
        assert_eq!(check("sRGB - Display", VIEW, None, &output), None);
        assert_eq!(check("", "", None, &WriteOptions { out_space: "ACEScg".into(), ..Default::default() }), None);
    }

    /// The configs before OCIO 2.5 declare no interop ID, the one shipped with Gear Comp included.
    #[test]
    fn a_config_without_interop_ids_gets_the_tag_too() {
        for config in ["ocio://cg-config-v1.0.0_aces-v1.3_ocio-v2.1", "ocio://cg-config-v2.2.0_aces-v1.3_ocio-v2.4"] {
            let check = |display: &str, view: &str, out_space: &str| {
                let opts = WriteOptions { out_space: out_space.into(), ..Default::default() };
                header(1, 1, None, display, view, Some(config), &opts).source_gamma.map(png::ScaledFloat::into_scaled)
            };
            assert_eq!(check(DISPLAY, "ACES 1.0 - SDR Video", ""), Some(41667), "{config}");
            assert_eq!(check("", "", "rec1886_rec709_display"), Some(41667), "{config}");
            assert_eq!(check(DISPLAY, "Raw", ""), None, "{config}");
            assert_eq!(check("sRGB - Display", "ACES 1.0 - SDR Video", ""), None, "{config}");
        }
        let alias = |a: &str| [a.to_string()];
        assert!(is_g24_rec709("", &alias("rec1886_rec709_display")));
        // an interop ID that says something else wins over the alias
        assert!(!is_g24_rec709("srgb_rec709_display", &alias("rec1886_rec709_display")));
    }

    #[test]
    fn gamma_and_primaries_round_trip_without_changing_samples() {
        let input = vec![0.06, 0.02, 0.03, 0.25, 0.1, 0.7, 0.2, 1., 0., 0., 0., 0.];
        let mut reference = input.clone();
        crate::unpremultiply(&mut reference);
        crate::display_transform(DISPLAY, VIEW, Some(CONFIG), &mut reference).unwrap();
        for (format, depth) in [("png8", 255.), ("png16", 65535.)] {
            let path = std::env::temp_dir().join(format!("png_tag_{}_{}.png", std::process::id(), format));
            crate::finish_write(
                path.to_str().unwrap(),
                format,
                DISPLAY,
                VIEW,
                Some(CONFIG),
                0,
                3,
                1,
                input.clone(),
                0.,
                0.,
                Instant::now(),
                &WriteOptions::default(),
            )
            .unwrap();
            assert_eq!(image_io::header_info(&path), Some((3, 1, Some(InputSpace::Rec709Video))));
            let p = image_io::decode_packed(&path).unwrap().unwrap();
            assert_eq!(p.space(), InputSpace::Rec709Video);
            let d = image_io::decode(&path).unwrap();
            assert_eq!(image_io::detect_space(&d), InputSpace::Rec709Video);
            std::fs::remove_file(path).unwrap();
            assert!(d.has_alpha);
            let mut row = [0.; 12];
            p.span(0, 0, &mut row);
            for (i, &v) in reference.iter().enumerate() {
                let code = (v.clamp(0., 1.) * depth).round();
                assert_eq!((row[i] * depth).round(), code);
                assert_eq!((d.rgba[i] * depth).round(), code);
            }
        }
    }
}
