//! clip_info <file>...: the clip information as the Read panel shows it.
fn main() {
    for p in std::env::args().skip(1) {
        println!("== {p}");
        for (k, v) in adam_engine::clip_details(&p) {
            println!("  {k:<22} {v}");
        }
    }
}
