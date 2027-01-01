//! Alt+A on a render laid out as Gear Render writes it, on a real graphics card (skipped without
//! one): the sss lobe is summed like the others; with the beauty before denoising
//! (`beauty_noisy`), the tree gives the denoised beauty back exactly while nothing is changed,
//! and only what is changed comes on top of it; the alpha is always the beauty's.

use adam_engine::{Engine, NodeKind, SwitchParams};
use exr::prelude::*;

const W: usize = 8;
const H: usize = 4;
const LOBES: [&str; 4] = ["diffuse", "specular", "coat", "sss"];

/// The direct, indirect and albedo of lobe `k` at a pixel (the albedo well above 0).
fn lobe(k: usize, x: usize, y: usize) -> [[f32; 3]; 3] {
    let v = |c: usize, s: f32| 0.013 * (1 + k) as f32 * (1.0 + 0.37 * x as f32 + 0.11 * y as f32 + 0.05 * c as f32) * s;
    [[v(0, 1.0), v(1, 0.8), v(2, 0.6)], [v(0, 0.3), v(1, 0.25), v(2, 0.2)], [0.3 + 0.05 * k as f32, 0.5, 0.7 - 0.02 * x as f32]]
}

fn emission(x: usize, _y: usize) -> [f32; 3] {
    [0.02 * x as f32, 0.0, 0.01]
}

fn lobes(with_sss: bool) -> impl Iterator<Item = (usize, &'static str)> {
    LOBES.into_iter().enumerate().filter(move |(_, l)| with_sss || *l != "sss")
}

/// Lobe `k` as the tree rebuilds it untouched: (direct + indirect) / albedo × albedo.
fn rebuilt(k: usize, x: usize, y: usize) -> [f32; 3] {
    let [d, i, a] = lobe(k, x, y);
    std::array::from_fn(|c| (d[c] + i[c]) / a[c] * a[c])
}

/// The sum of the lobes and the emission: the beauty before denoising.
fn noisy(x: usize, y: usize, with_sss: bool) -> [f32; 3] {
    let mut s = emission(x, y);
    for (k, _) in lobes(with_sss) {
        let [d, i, _] = lobe(k, x, y);
        for c in 0..3 {
            s[c] += d[c] + i[c];
        }
    }
    s
}

/// The denoised beauty: close to the sum, not it, with an alpha of its own.
fn denoised(x: usize, y: usize) -> [f32; 4] {
    let n = noisy(x, y, true);
    [n[0] * 0.97 + 0.004, n[1] * 1.02, n[2] * 0.99 + 0.002, 0.25 + 0.1 * y as f32]
}

/// A layer of the EXR: its name and one value per pixel and channel (R G B, A when 4).
fn layer(name: &str, n: usize, f: impl Fn(usize, usize) -> [f32; 4]) -> Layer<AnyChannels<FlatSamples>> {
    let ch: Vec<AnyChannel<FlatSamples>> = ["R", "G", "B", "A"][..n]
        .iter()
        .enumerate()
        .map(|(c, name)| AnyChannel::new(*name, FlatSamples::F32((0..W * H).map(|p| f(p % W, p / W)[c]).collect())))
        .collect();
    Layer::new((W, H), LayerAttributes::named(name), Encoding::FAST_LOSSLESS, AnyChannels::sort(ch.into()))
}

fn write_render(path: &std::path::Path, with_sss: bool, with_noisy: bool) {
    let rgb = |v: [f32; 3]| [v[0], v[1], v[2], 1.0];
    let mut layers = vec![layer("rgba", 4, denoised)];
    for (k, l) in lobes(with_sss) {
        for (p, part) in ["direct", "indirect", "albedo"].into_iter().enumerate() {
            layers.push(layer(&format!("{l}_{part}"), 3, |x, y| rgb(lobe(k, x, y)[p])));
        }
    }
    layers.push(layer("emission", 3, |x, y| rgb(emission(x, y))));
    if with_noisy {
        layers.push(layer("beauty_noisy", 4, |x, y| rgb(noisy(x, y, with_sss))));
    }
    Image::from_layers(ImageAttributes::new(IntegerBounds::from_dimensions((W, H))), layers).write().to_file(path).unwrap();
}

/// The Read of `path`, its tree built by Alt+A: (the Read, the final node, the lobes).
fn recompose(e: &mut Engine, path: &std::path::Path) -> (usize, usize, Vec<String>) {
    e.graph = Default::default();
    let p = path.to_string_lossy().replace('\\', "/");
    let rd = e.graph.add("Read1", NodeKind::read(0, p), vec![], [0.0, 0.0]);
    e.resolve_reads();
    let layers = e.graph.layers(rd, &e.sources);
    let (fin, lobes, _) = e.graph.build_recompose(rd, &layers).expect("lobes");
    e.graph.rehash(&e.sources);
    (rd, fin, lobes)
}

fn pixels(e: &mut Engine, node: usize) -> Vec<[f32; 4]> {
    e.graph.rehash(&e.sources);
    e.read_pixels(node, "rgba", 0, 0, W as i32, H as i32).2
}

/// Half precision (the images between nodes, several roundings): within 4e-3 of `scale`, the
/// size of the sum.
fn near(a: f32, b: f32, scale: f32) -> bool {
    (a - b).abs() <= 4e-3 * scale.abs().max(0.05)
}

fn node(e: &Engine, name: &str) -> usize {
    e.graph.ids().find(|&i| e.graph.get(i).unwrap().name == name).unwrap_or_else(|| panic!("{name}"))
}

#[test]
fn recompose_sums_sss_and_keeps_the_denoised_beauty() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = std::env::temp_dir().join(format!("adam_recompose_sss_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    // 1. sss, no beauty_noisy: the sum of the four lobes and the emission, the beauty's alpha
    let plain = dir.join("plain.exr");
    write_render(&plain, true, false);
    let (rd, fin, lobes) = recompose(&mut e, &plain);
    assert_eq!(lobes, ["coat", "specular", "sss", "diffuse"]);
    assert!(e.graph.ids().all(|i| e.graph.get(i).unwrap().name != "keep_denoise"));
    let beauty = pixels(&mut e, rd);
    let px = pixels(&mut e, fin);
    for (p, v) in px.iter().enumerate() {
        let (x, y) = (p % W, p / W);
        let want = noisy(x, y, true);
        assert!((0..3).all(|c| near(v[c], want[c], want[c])), "({x}, {y}): {v:?} for {want:?}");
        assert_eq!(v[3], beauty[p][3], "alpha");
    }

    // 2. beauty_noisy too: untouched, the denoised beauty exactly, its alpha included
    let with_noisy = dir.join("noisy.exr");
    write_render(&with_noisy, true, true);
    let (rd, fin, _) = recompose(&mut e, &with_noisy);
    let beauty = pixels(&mut e, rd);
    let px = pixels(&mut e, fin);
    for (p, v) in px.iter().enumerate() {
        assert_eq!(*v, beauty[p], "pixel {p}: the denoised beauty, to the bit");
    }

    // 3. a change (the sss lobe left out of the sum): the denoised beauty minus that lobe only
    let sss_sum = e
        .graph
        .ids()
        .find(|&i| {
            let n = e.graph.get(i).unwrap();
            n.group == 0 && n.kind == NodeKind::Merge && n.name.starts_with("sum") && {
                let mut a = n.inputs[0].unwrap();
                while e.graph.get(a).unwrap().kind == NodeKind::Dot {
                    a = e.graph.get(a).unwrap().inputs[0].unwrap();
                }
                e.graph.get(a).unwrap().kind == NodeKind::LobeRebuild && e.graph.get(a).unwrap().name.starts_with("sss")
            }
        })
        .expect("the sum taking the sss lobe");
    e.graph.get_mut(sss_sum).unwrap().params[1] = 0.0; // mix 0: the sum as it came
    let px = pixels(&mut e, fin);
    let k_sss = LOBES.iter().position(|l| *l == "sss").unwrap();
    for (p, v) in px.iter().enumerate() {
        let (x, y) = (p % W, p / W);
        let (s, n) = (rebuilt(k_sss, x, y), noisy(x, y, true));
        for c in 0..3 {
            let want = beauty[p][c] - s[c];
            assert!(near(v[c], want, n[c]), "({x}, {y}) channel {c}: {} for {want}", v[c]);
        }
        assert_eq!(v[3], beauty[p][3], "alpha");
    }

    // 4. the Switch on 0: the plain sum (the sss lobe still out)
    if let Some(NodeKind::Switch(sp)) = e.graph.get_mut(node(&e, "keep_denoise")).map(|n| &mut n.kind) {
        **sp = SwitchParams { which: 0.0 };
    }
    let px = pixels(&mut e, fin);
    for (p, v) in px.iter().enumerate() {
        let (x, y) = (p % W, p / W);
        let n = noisy(x, y, true);
        let s = rebuilt(k_sss, x, y);
        assert!((0..3).all(|c| near(v[c], n[c] - s[c], n[c])), "({x}, {y}): {v:?}");
    }

    // 5. no sss: the tree of before, the sum of three lobes
    let old = dir.join("old.exr");
    write_render(&old, false, false);
    let (_, fin, lobes) = recompose(&mut e, &old);
    assert_eq!(lobes, ["coat", "specular", "diffuse"]);
    let px = pixels(&mut e, fin);
    for (p, v) in px.iter().enumerate() {
        let (x, y) = (p % W, p / W);
        let want = noisy(x, y, false);
        assert!((0..3).all(|c| near(v[c], want[c], want[c])), "({x}, {y}): {v:?} for {want:?}");
    }

    // 6. on the command line: the sum of the passes by default, the denoised beauty with
    // --keep-denoise (the float EXR it writes, read back)
    let read_back = |path: &std::path::Path| -> Vec<[f32; 4]> {
        let img = read_first_rgba_layer_from_file(path, |res, _| vec![[0f32; 4]; res.width() * res.height()], |px: &mut Vec<[f32; 4]>, p, (r, g, b, a): (f32, f32, f32, f32)| px[p.y() * W + p.x()] = [r, g, b, a]).unwrap();
        img.layer_data.channel_data.pixels
    };
    let args = |out: &std::path::Path, keep: bool| {
        let mut v = vec![with_noisy.to_string_lossy().to_string(), "--recompose".into(), out.to_string_lossy().to_string()];
        if keep {
            v.push("--keep-denoise".into());
        }
        v
    };
    let (sum_exr, kept_exr) = (dir.join("sum.exr"), dir.join("kept.exr"));
    assert_eq!(adam_render::farm::run_legacy(&args(&sum_exr, false)), 0);
    assert_eq!(adam_render::farm::run_legacy(&args(&kept_exr, true)), 0);
    let (sum, kept) = (read_back(&sum_exr), read_back(&kept_exr));
    for p in 0..W * H {
        let (x, y) = (p % W, p / W);
        let n = noisy(x, y, true);
        assert!((0..3).all(|c| near(sum[p][c], n[c], n[c])), "({x}, {y}): {:?} for {n:?}", sum[p]);
        assert_eq!(kept[p], beauty[p], "({x}, {y}): the denoised beauty");
        assert_eq!(sum[p][3], beauty[p][3], "alpha");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
