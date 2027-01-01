fn main() {
    let a: Vec<String> = std::env::args().collect();
    match adam_engine::Graph::load(std::path::Path::new(&a[1])) {
        Ok(g) => println!("OK: {} nodes", g.ids().count()),
        Err(e) => println!("UNREADABLE: {e}"),
    }
}
