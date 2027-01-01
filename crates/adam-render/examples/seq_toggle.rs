//! The Read's "Sequence" checkbox: sequence → still image → sequence.
use adam_engine::NodeKind;
use std::path::Path;
fn main() {
    let f = std::env::args().nth(1).unwrap();
    let (mut e, _, _) = adam_render::headless_engine(2000).unwrap();
    let (src, keep) = e.read_file(Path::new(&f)).unwrap();
    let id = e.graph.add("Read", NodeKind::read(src, keep.clone()), vec![], [0.0, 0.0]);
    println!("import: {keep} — range {:?}", e.frame_range());
    let p = e.set_read_sequence(id, false).unwrap();
    println!("unticked: {p} — range {:?}", e.frame_range());
    let p = e.set_read_sequence(id, true).unwrap();
    println!("ticked: {p} — range {:?}", e.frame_range());
    let (_, k) = e.read_file_as(Path::new(&f), false).unwrap();
    println!("opened as a still: {k}");
}
