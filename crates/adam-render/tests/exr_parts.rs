//! A multi-part EXR whose parts are named and keep their channels without a prefix (R G B A in
//! each part, as the exr library writes named layers), on a real graphics card (skipped without
//! one): every part is a layer of the Read, under its part's name.

use adam_engine::NodeKind;
use exr::prelude::*;

#[test]
fn every_named_part_is_a_layer() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = std::env::temp_dir().join(format!("adam_exr_parts_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("parts.exr");
    // part k: (v, v / 2, v / 4, 1) with v = 0.2 (k + 1)
    let part = |name: &str, v: f32| {
        let ch = SpecificChannels::rgba(move |_p: Vec2<usize>| (v, v * 0.5, v * 0.25, 1.0f32));
        Layer::new((8, 4), LayerAttributes::named(name), Encoding::FAST_LOSSLESS, ch)
    };
    let parts = vec![part("beauty", 0.2), part("diffuse", 0.4), part("specular", 0.6)];
    Image::from_layers(ImageAttributes::new(IntegerBounds::from_dimensions((8, 4))), parts).write().to_file(&path).unwrap();
    let p = path.to_string_lossy().replace('\\', "/");
    let rd = e.graph.add("Read1", NodeKind::read(0, p), vec![], [0.0, 0.0]);
    e.resolve_reads();
    let Some(NodeKind::Read { source, .. }) = e.graph.get(rd).map(|n| n.kind.clone()) else { panic!("not a Read") };
    let names: Vec<String> = e.sources[source].layers.iter().map(|l| l.name.clone()).collect();
    // the first part is the image, as before; the others were dropped as a second "rgba"
    assert_eq!(names.iter().filter(|n| ["rgba", "diffuse", "specular"].contains(&n.as_str())).count(), 3, "{names:?}");
    // what a node would have to decode: the layers its own branch reads, no other
    let shuffle = |e: &mut adam_engine::Engine, l: &str| e.graph.add("Shuffle1", NodeKind::Shuffle { layer: l.into() }, vec![Some(rd)], [0.0, 100.0]);
    let (a, b) = (shuffle(&mut e, "diffuse"), shuffle(&mut e, "specular"));
    let left = |e: &adam_engine::Engine, n: usize| -> Vec<String> {
        let u = e.undecoded();
        assert_eq!(u.needs(n), u.of(n).count() > 0);
        u.of(n).map(|(s, l)| e.sources[s].layers[l].name.clone()).collect()
    };
    let both = e.graph.add("Merge1", NodeKind::Merge, vec![Some(a), Some(b), None], [0.0, 200.0]);
    assert_eq!(left(&e, rd), ["rgba"]);
    assert_eq!((left(&e, a), left(&e, b)), (vec!["rgba".to_string(), "diffuse".into()], vec!["rgba".to_string(), "specular".into()]));
    assert_eq!(left(&e, both).len(), 3);
    assert_eq!(e.undecoded().around(a).len(), 3, "the file's layers, for every node");
    let of_a: Vec<(usize, usize)> = e.undecoded().of(a).collect();
    e.sources[of_a[0].0].load_layers(&of_a.iter().map(|x| x.1).collect::<Vec<_>>());
    assert!(left(&e, a).is_empty() && left(&e, rd).is_empty());
    assert_eq!((left(&e, b), left(&e, both)), (vec!["specular".to_string()], vec!["specular".to_string()]));
    e.graph.remove(both);
    e.graph.remove(a);
    e.graph.remove(b);
    for (layer, v) in [("rgba", 0.2f32), ("diffuse", 0.4), ("specular", 0.6)] {
        let sh = e.graph.add("Shuffle1", NodeKind::Shuffle { layer: layer.into() }, vec![Some(rd)], [0.0, 100.0]);
        e.graph.rehash(&e.sources);
        let (_, _, px) = e.read_pixels(sh, "rgba", 2, 1, 3, 2);
        let want = [v, v * 0.5, v * 0.25, 1.0];
        assert!(px[0].iter().zip(want).all(|(a, b)| (a - b).abs() < 2e-3), "{layer}: {:?} for {want:?}", px[0]);
        e.graph.remove(sh);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The passes a branch reads by name (a depth, normals, a mask's channel) are known before its
/// image is computed: read with the others, not one by one while the window waits.
#[test]
fn a_pass_read_by_a_node_is_loaded_with_the_others() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = std::env::temp_dir().join(format!("adam_exr_named_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("passes.exr");
    let passes = ["beauty", "Z", "N", "P", "speed", "matte", "other"];
    let part = |(k, name): (usize, &&str)| {
        let v = k as f32 * 0.1;
        Layer::new((300, 200), LayerAttributes::named(*name), Encoding::FAST_LOSSLESS, SpecificChannels::rgba(move |p: Vec2<usize>| (v, p.x() as f32, p.y() as f32, 1.0f32)))
    };
    let parts: Vec<_> = passes.iter().enumerate().map(part).collect();
    Image::from_layers(ImageAttributes::new(IntegerBounds::from_dimensions((300, 200))), parts).write().to_file(&path).unwrap();
    let rd = e.graph.add("Read1", NodeKind::read(0, path.to_string_lossy().replace('\\', "/")), vec![], [0.0, 0.0]);
    e.resolve_reads();
    let Some(NodeKind::Read { source, .. }) = e.graph.get(rd).map(|n| n.kind.clone()) else { panic!("not a Read") };
    let bokeh = adam_engine::bokeh::BokehParams { depth_layer: "Z".into(), ..Default::default() };
    let light = adam_engine::relight::RelightParams { normal_layer: "N".into(), position_layer: "P".into(), ..Default::default() };
    let blur = adam_engine::vectorblur::VectorBlurParams { layer: "speed".into(), ..Default::default() };
    let b = e.graph.add("Bokeh1", NodeKind::Bokeh(Box::new(bokeh)), vec![Some(rd), None, None], [0.0, 100.0]);
    let r = e.graph.add("Relight1", NodeKind::Relight(Box::new(light)), vec![Some(b)], [0.0, 200.0]);
    let v = e.graph.add("VectorBlur1", NodeKind::VectorBlur(Box::new(blur)), vec![Some(r), None, None], [0.0, 300.0]);
    let g = e.graph.add("Invert1", NodeKind::Invert(Default::default()), vec![Some(v), Some(rd)], [0.0, 400.0]);
    e.graph.get_mut(g).unwrap().mask_ch.layer = "matte".into();
    e.graph.set_viewed(Some(g));
    e.view_scoped = true;
    let name = |e: &adam_engine::Engine, l: usize| e.sources[source].layers[l].name.clone();
    let mut got: Vec<String> = e.preload_layers(source).into_iter().map(|l| name(&e, l)).collect();
    got.sort();
    assert_eq!(got, ["N", "P", "Z", "matte", "rgba", "speed"]);
    // all in one load, several parts at once: each pass its own pixels, the progress only goes up
    let seen = std::sync::Mutex::new(vec![0.0f32]);
    let all: Vec<usize> = (0..e.sources[source].layers.len()).collect();
    e.sources[source].load_layers_with(&all, &|f| seen.lock().unwrap().push(f));
    let seen = seen.into_inner().unwrap();
    assert!(seen.windows(2).all(|w| w[1] >= w[0]) && *seen.last().unwrap() <= 1.0, "{seen:?}");
    assert!(all.iter().all(|&l| e.sources[source].is_loaded(l)));
    for (k, pass) in passes.iter().enumerate() {
        let layer = if k == 0 { "rgba" } else { pass };
        let sh = e.graph.add("Shuffle1", NodeKind::Shuffle { layer: layer.into() }, vec![Some(rd)], [0.0, 100.0]);
        e.graph.rehash(&e.sources);
        let (_, _, px) = e.read_pixels(sh, "rgba", 290, 190, 291, 191);
        let want = [k as f32 * 0.1, 290.0, 190.0, 1.0];
        assert!(px[0].iter().zip(want).all(|(a, b)| (a - b).abs() < 0.2), "{pass}: {:?} for {want:?}", px[0]);
        e.graph.remove(sh);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
