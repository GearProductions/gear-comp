//! bits_check: bit depth of the files as shown by the Read (CPU only).
//! bits_check <file>...
fn main() {
    for a in std::env::args().skip(1) {
        let p = std::path::Path::new(&a);
        let ext = p.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
        let s = match ext.as_str() {
            "exr" => adam_engine::Source::open_exr(p, None),
            _ => adam_engine::Source::open_image(p, None),
        };
        match s {
            Ok(s) => println!("{a}: {:?}", s.layers.iter().zip(&s.layer_bits).map(|(l, b)| format!("{} {b}", l.name)).collect::<Vec<_>>()),
            Err(e) => println!("{a}: error {e}"),
        }
    }
}
