//! Remove: layers and channels removed or kept, checked pixel by pixel against the source (synthetic
//! image: rgba half + P float). `cargo run --release -p adam-render --example remove_check`
use adam_core::{tile_grid, TileCoord, TILE};
use adam_engine::{NodeKind, RemoveParams, Source, NONE, RGBA};
use half::f16;

fn pixels(e: &mut adam_engine::Engine, n: usize, layer: &str, tiles: &[TileCoord], float: bool) -> Vec<[f32; 4]> {
    e.begin_frame();
    let refs = e.eval(n, layer, 0, tiles);
    e.end_frame();
    let a = e.read_tiles_half(&refs);
    let b = if float { e.read_tiles_half(&refs.iter().map(|r| [r[1], NONE]).collect::<Vec<_>>()) } else { vec![] };
    let mut out = Vec::new();
    for (k, wa) in a.iter().enumerate() {
        let px = (TILE * TILE) as usize;
        if wa.is_empty() {
            // missing tile: black
            out.extend(std::iter::repeat_n([0.0; 4], px));
            continue;
        }
        for i in 0..px.min(wa.len() / 2) {
            if float {
                let wb = &b[k];
                out.push([f32::from_bits(wa[2 * i]), f32::from_bits(wa[2 * i + 1]), f32::from_bits(wb[2 * i]), f32::from_bits(wb[2 * i + 1])]);
            } else {
                let h = |w: u32, hi: bool| f16::from_bits(if hi { (w >> 16) as u16 } else { w as u16 }).to_f32();
                out.push([h(wa[2 * i], false), h(wa[2 * i], true), h(wa[2 * i + 1], false), h(wa[2 * i + 1], true)]);
            }
        }
    }
    out
}

fn main() -> anyhow::Result<()> {
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    e.sources.push(Source::synthetic(512, 512));
    let src = e.sources.len() - 1;
    let rd = e.graph.add("Read", NodeKind::read(src, String::new()), vec![], [0.0, 0.0]);
    let (gx, gy) = tile_grid(512, 512);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    e.graph.rehash(&e.sources);
    let rgba = pixels(&mut e, rd, RGBA, &tiles, false);
    let p = pixels(&mut e, rd, "P", &tiles, true);
    let names = |e: &adam_engine::Engine, n: usize| e.graph.layers(n, &e.sources).iter().map(|l| format!("{}[{}]", l.name, l.channels.join(""))).collect::<Vec<_>>().join(" ");
    println!("input: {}", names(&e, rd));
    let fails = std::cell::Cell::new(0);
    let check = |name: &str, got: &[[f32; 4]], want: &dyn Fn(usize) -> [f32; 4]| {
        let bad = (0..got.len()).filter(|&i| got[i] != want(i)).count();
        println!("{:<46} {} / {} pixels differ", name, bad, got.len());
        if bad > 0 {
            let i = (0..got.len()).find(|&i| got[i] != want(i)).unwrap();
            println!("    e.g. pixel {i}: {:?} instead of {:?}", got[i], want(i));
            fails.set(fails.get() + 1);
        }
    };
    let layers_ok = |label: &str, got: String, want: &str| {
        let ok = got == want;
        println!("{:<46} {}", label, if ok { "ok".to_string() } else { format!("{got}  (expected {want})") });
        if !ok {
            fails.set(fails.get() + 1);
        }
    };
    let add = |e: &mut adam_engine::Engine, keep: bool, ch: [&str; 4]| {
        let rp = RemoveParams { keep, channels: ch.map(String::from) };
        let n = e.graph.add("Remove", NodeKind::Remove(Box::new(rp)), vec![Some(rd)], [0.0, 0.0]);
        e.graph.rehash(&e.sources);
        n
    };

    // remove rgba.A: alpha at 0, rgb untouched, P untouched
    let n = add(&mut e, false, ["rgba.A", "", "", ""]);
    layers_ok("remove rgba.A: layers", names(&e, n), "rgba[RGB] P[xyz]");
    let got = pixels(&mut e, n, RGBA, &tiles, false);
    check("remove rgba.A: rgba", &got, &|i| [rgba[i][0], rgba[i][1], rgba[i][2], 0.0]);
    let got = pixels(&mut e, n, "P", &tiles, true);
    check("remove rgba.A: P unchanged", &got, &|i| p[i]);

    // remove the whole of P
    let n = add(&mut e, false, ["P", "", "", ""]);
    layers_ok("remove P: layers", names(&e, n), "rgba[RGBA]");
    let got = pixels(&mut e, n, RGBA, &tiles, false);
    check("remove P: rgba unchanged", &got, &|i| rgba[i]);

    // keep only rgba
    let n = add(&mut e, true, ["rgba", "", "", ""]);
    layers_ok("keep rgba: layers", names(&e, n), "rgba[RGBA]");

    // keep only P.Y (float, one channel) and rgba.G
    let n = add(&mut e, true, ["P.y", "rgba.G", "", ""]);
    layers_ok("keep P.y + rgba.G: layers", names(&e, n), "rgba[G] P[y]");
    let got = pixels(&mut e, n, "P", &tiles, true);
    check("keep P.y: P (float)", &got, &|i| [0.0, p[i][1], 0.0, 0.0]);
    let got = pixels(&mut e, n, RGBA, &tiles, false);
    check("keep rgba.G: rgba", &got, &|i| [0.0, rgba[i][1], 0.0, 0.0]);

    // remove everything
    let n = add(&mut e, false, ["all", "", "", ""]);
    layers_ok("remove all: layers", names(&e, n), "");
    let got = pixels(&mut e, n, RGBA, &tiles, false);
    check("remove all: rgba black", &got, &|_| [0.0; 4]);

    println!("{}", if fails.get() == 0 { "REMOVE: ALL OK" } else { "REMOVE: FAILURES" });
    Ok(())
}
