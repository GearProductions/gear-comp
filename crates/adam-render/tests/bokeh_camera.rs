//! A Bokeh whose focus distance comes from a Camera on its camera input (a focus pull read from
//! a file, frames 1 and 2) gives the pixels of the same Bokeh with that distance typed, frame by
//! frame, on a real graphics card (skipped without one).

use adam_core::{tile_grid, TileCoord};
use adam_engine::{BokehParams, CamSample, CameraParams, Engine, NodeKind, NONE, RGBA};

/// A float EXR of w × h made of `f(x, y)`, read by a new Read node.
fn image(e: &mut Engine, dir: &std::path::Path, name: &str, (w, h): (usize, usize), f: impl Fn(usize, usize) -> [f32; 4]) -> usize {
    let path = dir.join(format!("{name}.exr"));
    let px: Vec<f32> = (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).flat_map(|(x, y)| f(x, y)).collect();
    adam_exr::write_rgba(&path, w, h, &px, false).unwrap();
    let (src, keep) = e.read_file_as(&path, false).unwrap();
    e.graph.add(name, NodeKind::read(src, keep), vec![], [0.0, 0.0])
}

/// Every tile of node `n` at full resolution, as the GPU wrote them.
fn pixels(e: &mut Engine, n: usize) -> Vec<Vec<u32>> {
    let (w, h) = e.graph.size(n, &e.sources);
    let (tx, ty) = tile_grid(w, h);
    let coords: Vec<TileCoord> = (0..ty).flat_map(|y| (0..tx).map(move |x| TileCoord { tx: x, ty: y })).collect();
    e.begin_frame();
    let refs = e.eval(n, RGBA, 0, &coords);
    e.end_frame();
    assert!(refs.iter().all(|r| r[0] != NONE), "a tile was not computed");
    e.read_tiles_half(&refs.iter().map(|r| [r[0], NONE]).collect::<Vec<_>>())
}

#[test]
fn a_focus_from_the_camera_blurs_as_the_same_focus_typed() {
    let Ok((mut e, _, gpu)) = adam_render::headless_engine(512) else {
        eprintln!("no graphics card: skipped");
        return;
    };
    eprintln!("on {gpu}");
    let dir = std::env::temp_dir().join(format!("adam_bokeh_camera_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let size = (512, 256);
    let plate = image(&mut e, &dir, "Plate", size, |x, y| {
        let check = if (x / 16 + y / 16) % 2 == 0 { 0.9 } else { 0.1 };
        let spot = if (x % 64 < 3) && (y % 48 < 3) { 6.0 } else { 0.0 };
        [check + spot, 0.5 * check, x as f32 / 512.0, 1.0]
    });
    // depth (scene units, metres below): 1 on the left to 10 on the right, a near box at 2
    let depth = image(&mut e, &dir, "Depth", size, |x, y| {
        let d = if (100..180).contains(&x) && (60..200).contains(&y) { 2.0 } else { 1.0 + 9.0 * x as f32 / 511.0 };
        [d, 0.0, 0.0, 1.0]
    });
    let mut cp = CameraParams { use_file: true, file: "shot.usd".into(), prim: "/cam".into(), ..Default::default() };
    cp.samples.insert(1, CamSample { focal: 85.0, fstop: 1.4, focus_distance: 3.0, ..Default::default() });
    cp.samples.insert(2, CamSample { focal: 85.0, fstop: 1.4, focus_distance: 6.0, ..Default::default() });
    let cam = e.graph.add("Camera1", NodeKind::Camera(Box::new(cp)), vec![], [0.0, 0.0]);
    // the node's own lens, unused while the camera gives one
    let own = BokehParams { depth_layer: "rgba".into(), real_lens: true, world_scale: "m".into(), focal_length: 35.0, fstop: 8.0, focal_plane: 50.0, ..Default::default() };
    let linked = e.graph.add("Bokeh1", NodeKind::Bokeh(Box::new(own.clone())), vec![Some(plate), Some(depth), Some(cam)], [0.0, 60.0]);
    let mut blurs = Vec::new();
    for (f, focus) in [(1, 3.0), (2, 6.0)] {
        e.set_frame(f);
        let typed = BokehParams { focal_length: 85.0, fstop: 1.4, focal_plane: focus, ..own.clone() };
        let t = e.graph.add(&format!("Typed{f}"), NodeKind::Bokeh(Box::new(typed)), vec![Some(plate), Some(depth)], [200.0, 60.0]);
        let (a, b) = (pixels(&mut e, linked), pixels(&mut e, t));
        assert!(a == b, "frame {f}: the camera's focus {focus} does not blur as the same value typed");
        blurs.push(a);
        e.graph.remove(t);
    }
    // the focus pull shows: frame 2 is not frame 1's image
    assert!(blurs[0] != blurs[1]);
    let _ = std::fs::remove_dir_all(&dir);
}
