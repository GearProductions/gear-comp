//! worldToNDC convention: projects P by a few pixels and compares with their position.
use adam_core::TileCoord;
fn main() {
    let path = std::env::args().nth(1).unwrap();
    let info = adam_exr::info(std::path::Path::new(&path)).unwrap();
    let m = info.parts.iter().flat_map(|p| p.matrices.iter()).find(|(k, _)| k == "worldToNDC").map(|(_, m)| *m).unwrap();
    println!("worldToNDC {:?}", m);
    let s = adam_engine::Source::open_exr(std::path::Path::new(&path), None).unwrap();
    let li = s.layer_index("P").unwrap();
    s.load_layers(&[li]);
    let d = s.layer(li);
    let hf = |b: u32| half::f16::from_bits(b as u16).to_f32();
    for (x, y) in [(3360u32, 3280u32), (1000, 6000), (6000, 2000), (4000, 4000)] {
        let w = d.tile(TileCoord { tx: x / 256, ty: y / 256 });
        let i = (((y % 256) * 256 + (x % 256)) * 2) as usize;
        let p = [hf(w[i]) as f64, hf(w[i] >> 16) as f64, hf(w[i + 1]) as f64, 1.0];
        // row × vector (p·M, Imath convention) and M × p
        let rowv = |m: &[f32; 16]| [0, 1, 2, 3].map(|c| (0..4).map(|r| p[r] * m[r * 4 + c] as f64).sum::<f64>());
        let colv = |m: &[f32; 16]| [0, 1, 2, 3].map(|r| (0..4).map(|c| m[r * 4 + c] as f64 * p[c]).sum::<f64>());
        for (name, v) in [("p·M", rowv(&m)), ("M·p", colv(&m))] {
            let (nx, ny) = (v[0] / v[3], v[1] / v[3]);
            println!("pixel ({x},{y}) P {:?} {name} → ndc ({nx:.4}, {ny:.4}) → pixel ({:.1}, {:.1}) or y flipped {:.1}", &p[..3], (nx * 0.5 + 0.5) * 8000.0, (ny * 0.5 + 0.5) * 8000.0, (0.5 - ny * 0.5) * 8000.0);
        }
    }
}
