//! Reading a PNG / JPEG / TIFF image: detected space and ACEScg values of the first pixels.
use adam_core::TileCoord;
fn main() {
    for p in std::env::args().skip(1) {
        let s = adam_engine::Source::open_image(std::path::Path::new(&p), None).unwrap();
        let d = s.layer(0);
        let w = d.tile(TileCoord { tx: 0, ty: 0 });
        let hf = |b: u32| half::f16::from_bits(b as u16).to_f32();
        print!("{p} {}x{} {:?}:", s.width, s.height, s.image_space);
        for x in 0..4usize {
            let i = x * 2;
            print!(" [{:.5} {:.5} {:.5} {:.3}]", hf(w[i]), hf(w[i] >> 16), hf(w[i + 1]), hf(w[i + 1] >> 16));
        }
        println!();
    }
}
