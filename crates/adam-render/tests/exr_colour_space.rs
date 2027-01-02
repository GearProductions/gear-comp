//! The colour space of an EXR as its header tells it: a new Read converts its colour layers to
//! ACEScg, its data stays as it is, and a scene made before the setting keeps its picture to the
//! bit. Engine with a graphics card; skipped without one.

use adam_engine::exr_space::Why;
use adam_engine::{Engine, NodeKind, OcioParams, RGBA};
use exr::meta::attribute::Chromaticities;
use exr::prelude::*;
use std::path::{Path, PathBuf};

const PIXEL: [f32; 4] = [0.8, 0.2, 0.05, 0.5];

/// Linear Rec.709 → ACEScg (the published matrix, Bradford).
fn from_709(v: [f32; 4]) -> [f32; 4] {
    let m = [[0.613_097, 0.339_523, 0.047_379], [0.070_194, 0.916_354, 0.013_452], [0.020_616, 0.109_570, 0.869_815f32]];
    let c = m.map(|r| r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);
    [c[0], c[1], c[2], v[3]]
}

fn folder(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("adam_exr_space_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// An image, a 32-bit light pass and normals, all of `PIXEL`; with Rec.709 chromaticities
/// (`primaries`) and a colour space name.
fn write(path: &Path, primaries: bool, name: Option<&str>) {
    let part = |layer: &str| {
        let ch = SpecificChannels::rgba(|_p: Vec2<usize>| (PIXEL[0], PIXEL[1], PIXEL[2], PIXEL[3]));
        Layer::new((300, 20), LayerAttributes::named(layer), Encoding::FAST_LOSSLESS, ch)
    };
    let mut at = ImageAttributes::new(IntegerBounds::from_dimensions((300, 20)));
    if primaries {
        at.chromaticities =
            Some(Chromaticities { red: Vec2(0.64, 0.33), green: Vec2(0.30, 0.60), blue: Vec2(0.15, 0.06), white: Vec2(0.3127, 0.3290) });
    }
    if let Some(n) = name {
        at.other.insert("colorInteropID".into(), AttributeValue::Text(n.into()));
        at.other.insert("note".into(), AttributeValue::Text("kept".into()));
    }
    Image::from_layers(at, vec![part("beauty"), part("diffuse"), part("N")]).write().to_file(path).unwrap();
}

fn slashes(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "/")
}

/// Pixel (290, 7) of layer `layer` of node `id`, in the second tile.
fn px(e: &mut Engine, id: usize, layer: &str) -> [f32; 4] {
    let sh = e.graph.add("Pick", NodeKind::Shuffle { layer: layer.into() }, vec![Some(id)], [0.0, 100.0]);
    e.graph.rehash(&e.sources);
    let v = e.read_pixels(sh, RGBA, 290, 7, 291, 8).2[0];
    e.graph.remove(sh);
    e.graph.rehash(&e.sources);
    v
}

fn near(a: [f32; 4], b: [f32; 4]) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-3)
}

fn read(e: &mut Engine, path: &Path) -> usize {
    let id = e.graph.add("Read1", NodeKind::read(0, slashes(path)), vec![], [0.0, 0.0]);
    e.resolve_reads();
    id
}

fn choose(e: &mut Engine, id: usize, space: &str) {
    e.graph.get_mut(id).unwrap().kind.set_exr_space(space);
    e.graph.rehash(&e.sources);
}

#[test]
fn a_new_read_converts_the_colours_and_not_the_data() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = folder("new");
    let file = dir.join("render.exr");
    write(&file, true, None);
    let id = read(&mut e, &file);
    let want = from_709(PIXEL);
    let as_is = px(&mut e, id, "N");
    assert!(near(as_is, PIXEL), "{as_is:?}");
    for layer in [RGBA, "diffuse"] {
        let got = px(&mut e, id, layer);
        assert!(near(got, want), "{layer}: {got:?} for {want:?}");
    }
    // the picker tells what the Read gives
    let picked = e.sample_layer(id, RGBA, 290, 7).unwrap();
    assert!(near(picked, want), "{picked:?}");
    // chosen by the user: before the file's tag, back and forth
    choose(&mut e, id, "acescg");
    assert!(near(px(&mut e, id, RGBA), PIXEL));
    choose(&mut e, id, "auto");
    assert!(near(px(&mut e, id, RGBA), want));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_name_not_known_is_told_and_changes_nothing() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = folder("name");
    let file = dir.join("render.exr");
    write(&file, true, Some("srgb_rec709_scene"));
    let id = read(&mut e, &file);
    assert!(near(px(&mut e, id, RGBA), PIXEL));
    let told = e.node_issues(id);
    assert!(told.iter().any(|i| i.text.contains("srgb_rec709_scene")), "{told:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The name of the file's space is not carried over to what a Write makes of its converted pixels:
/// read again, they would be converted twice.
#[test]
fn a_write_does_not_copy_the_name() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = folder("write");
    let file = dir.join("render.exr");
    write(&file, false, Some("lin_rec709_scene"));
    let id = read(&mut e, &file);
    assert!(near(px(&mut e, id, RGBA), from_709(PIXEL)));
    // (what a Write below it would carry)
    let below = e.graph.add("Dot1", NodeKind::Dot, vec![Some(id)], [0.0, 100.0]);
    e.graph.rehash(&e.sources);
    let meta = adam_render::output_meta(&e, below);
    assert!(meta.attributes.iter().any(|(k, _)| k == "note"), "{:?}", meta.attributes);
    assert!(meta.attributes.iter().all(|(k, _)| k != "colorInteropID"), "{:?}", meta.attributes);
    let _ = std::fs::remove_dir_all(&dir);
}

/// An EXR rendered by an earlier Gear Comp: its Write copied the name of the space of the EXR read,
/// whatever the scene did. Its pixels are not converted a second time, and the Read tells why; a
/// space chosen by the user still is.
#[test]
fn a_name_an_earlier_write_copied_does_not_convert() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    // the second name: files written before the program took its name
    for written_by in ["gear-comp/version", "adam/version"] {
        let dir = folder("ours");
        let file = dir.join("precomp.exr");
        let part = |layer: &str| {
            let ch = SpecificChannels::rgba(|_p: Vec2<usize>| (PIXEL[0], PIXEL[1], PIXEL[2], PIXEL[3]));
            Layer::new((300, 20), LayerAttributes::named(layer), Encoding::FAST_LOSSLESS, ch)
        };
        let mut at = ImageAttributes::new(IntegerBounds::from_dimensions((300, 20)));
        for (k, v) in [("colorInteropID", "lin_rec709_scene"), (written_by, "0.9.0")] {
            at.other.insert(k.into(), AttributeValue::Text(v.into()));
        }
        Image::from_layers(at, vec![part("beauty"), part("diffuse")]).write().to_file(&file).unwrap();
        let id = read(&mut e, &file);
        for layer in [RGBA, "diffuse"] {
            let got = px(&mut e, id, layer);
            assert!(near(got, PIXEL), "{layer}: {got:?}");
        }
        let told: Vec<String> = e.node_issues(id).into_iter().map(|i| i.text).collect();
        assert!(told.len() == 1 && told[0].contains("Gear Comp") && told[0].contains("lin_rec709_scene"), "{told:?}");
        choose(&mut e, id, "lin_rec709");
        assert!(near(px(&mut e, id, RGBA), from_709(PIXEL)));
        assert!(e.node_issues(id).is_empty());
        // a scene made before the setting says nothing, as before
        choose(&mut e, id, "");
        assert!(near(px(&mut e, id, RGBA), PIXEL) && e.node_issues(id).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// The exact 32-bit image (maps, data) stays as it is in the file, 32-bit.
#[test]
fn the_exact_float_image_is_not_converted() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = folder("exact");
    let file = dir.join("map.exr");
    write(&file, true, None);
    let id = read(&mut e, &file);
    let layers = e.graph.layers(id, &e.sources);
    assert!(layers.iter().any(|l| l.name == "rgba_f32" && l.float), "{layers:?}");
    assert!(near(px(&mut e, id, "rgba_f32"), PIXEL));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Parts in different spaces: each layer goes by its own part, one that says nothing by the first
/// that does, one that says it is data stays as it is.
#[test]
fn each_part_goes_by_its_own_tag() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = folder("parts");
    let file = dir.join("render.exr");
    let part = |layer: &str, space: Option<&str>| {
        let ch = SpecificChannels::rgba(|_p: Vec2<usize>| (PIXEL[0], PIXEL[1], PIXEL[2], PIXEL[3]));
        let mut at = LayerAttributes::named(layer);
        if let Some(s) = space {
            at.other.insert("colorInteropID".into(), AttributeValue::Text(s.into()));
        }
        Layer::new((300, 20), at, Encoding::FAST_LOSSLESS, ch)
    };
    let parts = vec![
        part("beauty", Some("lin_ap1_scene")),
        part("diffuse", Some("lin_rec709_scene")),
        part("sheen", None),
        part("weights", Some("data")),
        part("grade", Some("srgb_rec709_scene")),
    ];
    Image::from_layers(ImageAttributes::new(IntegerBounds::from_dimensions((300, 20))), parts).write().to_file(&file).unwrap();
    let id = read(&mut e, &file);
    let want = [(RGBA, PIXEL), ("diffuse", from_709(PIXEL)), ("sheen", PIXEL), ("weights", PIXEL), ("grade", PIXEL)];
    for (layer, want) in want {
        let got = px(&mut e, id, layer);
        assert!(near(got, want), "{layer}: {got:?} for {want:?}");
    }
    let Some(NodeKind::Read { source, .. }) = e.graph.get(id).map(|n| n.kind.clone()) else { panic!("not a Read") };
    assert!(e.sources[source].exr_parts_differ());
    // the part not converted is told, the data is not
    let told: Vec<String> = e.node_issues(id).into_iter().map(|i| i.text).collect();
    assert!(told.len() == 1 && told[0].contains("srgb_rec709_scene"), "{told:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Each frame of a sequence goes by its own header.
#[test]
fn a_sequence_is_converted() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = folder("seq");
    for f in 1..=2 {
        write(&dir.join(format!("r.{f:04}.exr")), f == 1, None);
    }
    let id = read(&mut e, &dir.join("r.####.exr"));
    for (f, want) in [(1, from_709(PIXEL)), (2, PIXEL), (1, from_709(PIXEL))] {
        e.set_frame(f);
        let got = px(&mut e, id, RGBA);
        assert!(near(got, want), "frame {f}: {got:?} for {want:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A scene saved before the setting, its file tagged and converted by an OCIOColorSpace node
/// after the Read: the same bits as with the same file without a tag, the Read telling of the tag.
#[test]
fn a_scene_made_before_keeps_its_picture_to_the_bit() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = folder("before");
    let mut seen = Vec::new();
    for (name, tagged) in [("tagged", true), ("plain", false)] {
        let file = dir.join(format!("{name}.exr"));
        write(&file, tagged, None);
        let mut g = adam_engine::Graph::default();
        let rd = g.add("Read1", NodeKind::read_as_is(0, slashes(&file)), vec![], [0.0, 0.0]);
        let to = OcioParams { src: "Linear Rec.709 (sRGB)".into(), ..Default::default() };
        g.add("OCIOColorSpace1", NodeKind::Ocio(Box::new(to)), vec![Some(rd), None], [0.0, 100.0]);
        let scene = dir.join(format!("{name}.adam"));
        g.save(&scene).unwrap();
        // as such a scene is on disk: nothing of the setting
        assert!(!std::fs::read_to_string(&scene).unwrap().contains("exr_space:"));
        adam_render::load_scene(&mut e, &scene).unwrap();
        let by_name = |e: &Engine, n: &str| e.graph.ids().find(|&i| e.graph.get(i).unwrap().name == n).unwrap();
        let (rd, oc) = (by_name(&e, "Read1"), by_name(&e, "OCIOColorSpace1"));
        let bits = |v: Vec<[f32; 4]>| v.into_iter().map(|p| p.map(f32::to_bits)).collect::<Vec<_>>();
        let r = bits(e.read_pixels(rd, RGBA, 0, 0, 300, 20).2);
        let o = bits(e.read_pixels(oc, RGBA, 0, 0, 300, 20).2);
        seen.push((r, o));
        let Some(NodeKind::Read { source, exr_space, .. }) = e.graph.get(rd).map(|n| n.kind.clone()) else { panic!("not a Read") };
        let why = adam_engine::exr_space::taken(&exr_space, e.sources[source].exr_tag()).why;
        assert_eq!(why, if tagged { Why::NotUsed("Linear Rec.709 (sRGB)".into()) } else { Why::NoTag });
        assert!(e.node_issues(rd).is_empty());
    }
    assert!(seen[0] == seen[1]);
    let _ = std::fs::remove_dir_all(&dir);
}
