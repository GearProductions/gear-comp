//! Digital Film as seen: rendered in display mode, then the viewer's view (default
//! OCIO), decoded to linear screen RGB. Also writes the input (ACEScg) and the exact settings,
//! for comparison with the GearFilm application (dfilm_audit/app_compare.py).
//! `cargo run --release -p adam-render --example dfilm_view_check -- chart.exr folder 0,3,7`
use adam_core::{tile_grid, TileCoord, TILE};
use adam_engine::{dfilm, Engine, NodeKind, RGBA};
use std::path::Path;

fn grab(e: &mut Engine, node: usize, w: u32, h: u32) -> Vec<f32> {
    let (gx, gy) = tile_grid(w, h);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    let mut img = vec![0f32; (w * h * 4) as usize];
    let t = TILE as usize;
    for band in tiles.chunks(16) {
        e.begin_frame();
        let refs = e.eval(node, RGBA, 0, band);
        e.end_frame();
        for (tc, words) in band.iter().zip(e.read_tiles_half(&refs)) {
            let (x0, y0) = (tc.tx as usize * t, tc.ty as usize * t);
            for py in 0..(h as usize - y0).min(t) {
                for px in 0..(w as usize - x0).min(t) {
                    let i = (py * t + px) * 2;
                    let o = ((y0 + py) * w as usize + x0 + px) * 4;
                    for (k, s) in [(0, 0), (1, 16)] {
                        img[o + k] = half::f16::from_bits((words[i] >> s) as u16).to_f32();
                        img[o + 2 + k] = half::f16::from_bits((words[i + 1] >> s) as u16).to_f32();
                    }
                }
            }
        }
    }
    img
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let (inp, out) = (&a[1], Path::new(&a[2]));
    let ids: Vec<usize> = a.get(3).map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or(vec![0]);
    std::fs::create_dir_all(out)?;
    let (mut e, _, _) = adam_render::headless_engine(4000)?;
    let (src, keep) = e.read_file(Path::new(inp))?;
    let rd = e.graph.add("Read", NodeKind::read(src, keep), vec![], [0.0, 0.0]);
    let (w, h) = e.graph.size(rd, &e.sources);
    e.exact = true;
    std::fs::write(out.join("in.f32"), bytemuck::cast_slice(&grab(&mut e, rd, w, h)))?;
    let cfg = adam_ocio::find_config(None).ok_or_else(|| anyhow::anyhow!("no OCIO config"))?;
    let (disp, view) = adam_ocio::default_display_view(&cfg).ok_or_else(|| anyhow::anyhow!("no view"))?;
    println!("view: {disp} / {view}");
    // the input as seen in the viewer (without Digital Film)
    let mut vin = grab(&mut e, rd, w, h);
    adam_ocio::transform_display(&cfg, &disp, &view, false, &mut vin)?;
    let lin: Vec<f32> = vin.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]].map(|c| c.clamp(0.0, 1.0).powf(2.4))).collect();
    std::fs::write(out.join("view_in.f32"), bytemuck::cast_slice(&lin))?;
    let presets = dfilm::params::presets();
    for k in ids {
        let Some(pr) = presets.get(k) else { continue };
        let mut dp = dfilm::DigitalFilmParams::from_preset(&pr.params);
        // DF_STOCK_ONLY=1: the preset's film stock alone (other settings at default)
        if std::env::var("DF_STOCK_ONLY").is_ok() {
            let stock = dp.film.stock.clone();
            dp = dfilm::DigitalFilmParams::default();
            dp.film.stock = stock;
        }
        dp.display_mode = true;
        // spatial and random effects off: we compare the print (tones and colours)
        let mut v = serde_json::to_value(&dp)?;
        for key in ["grain", "vignette", "frame", "light_leak", "texture", "blur", "bloom", "halation"] {
            if let Some(o) = v.get_mut(key).and_then(|x| x.as_object_mut()) {
                o.insert("enabled".into(), serde_json::Value::Bool(false));
            }
        }
        if let Some(f) = v.get_mut("film").and_then(|x| x.as_object_mut()) {
            f.insert("halation".into(), serde_json::Value::Bool(false));
        }
        // DF_NO_CURVE=1: film stock curve off
        if std::env::var("DF_NO_CURVE").is_ok() {
            if let Some(f) = v.get_mut("film").and_then(|x| x.as_object_mut()) {
                f.insert("curve".into(), serde_json::Value::Bool(false));
            }
        }
        let dp: dfilm::DigitalFilmParams = serde_json::from_value(v.clone())?;
        let df = e.graph.add("DigitalFilm", NodeKind::DigitalFilm(Box::new(dp)), vec![Some(rd)], [0.0, 0.0]);
        let mut img = grab(&mut e, df, w, h);
        adam_ocio::transform_display(&cfg, &disp, &view, false, &mut img)?;
        // Rec.1886: code → linear screen
        let lin: Vec<f32> = img.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]].map(|c| c.clamp(0.0, 1.0).powf(2.4))).collect();
        std::fs::write(out.join(format!("adam_{k}.f32")), bytemuck::cast_slice(&lin))?;
        std::fs::write(out.join(format!("params_{k}.json")), serde_json::to_string_pretty(&v)?)?;
        println!("preset {k}: {}", pr.name);
    }
    let sp = dfilm::color::spaces();
    std::fs::write(out.join("meta.json"), serde_json::json!({"w": w, "h": h, "acescg_to_work": sp.acescg_to_work}).to_string())?;
    Ok(())
}
