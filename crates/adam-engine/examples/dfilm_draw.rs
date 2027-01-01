//! The ported OpenCV drawing: shapes read from a JSON file, canvas written as f32 (compared with cv2).
use adam_engine::dfilm::draw::Canvas;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&a[1]).unwrap()).unwrap();
    let (w, h) = (v["w"].as_u64().unwrap() as usize, v["h"].as_u64().unwrap() as usize);
    let mut c = Canvas::new(w, h, 64);
    for s in v["shapes"].as_array().unwrap() {
        let val = s["v"].as_f64().unwrap() as f32;
        if s["kind"] == "circle" {
            c.circle_fill(s["x"].as_i64().unwrap(), s["y"].as_i64().unwrap(), s["r"].as_i64().unwrap(), val);
        } else if s["kind"] == "fill" {
            let pts: Vec<(i64, i64)> = s["pts"].as_array().unwrap().iter().map(|p| (p[0].as_i64().unwrap(), p[1].as_i64().unwrap())).collect();
            c.fill_convex_poly(&pts, s["shift"].as_i64().unwrap_or(0), val);
        } else {
            let pts: Vec<(i64, i64)> = s["pts"].as_array().unwrap().iter().map(|p| (p[0].as_i64().unwrap(), p[1].as_i64().unwrap())).collect();
            c.polyline(&pts, s["t"].as_i64().unwrap(), val);
        }
    }
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            out[y * w + x] = c.get(x as i64, y as i64);
        }
    }
    std::fs::write(&a[2], bytemuck::cast_slice(&out)).unwrap();
}
