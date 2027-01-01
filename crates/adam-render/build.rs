fn main() {
    let target = std::env::var("TARGET").unwrap_or_default();
    if target.contains("windows-msvc") {
        // A node computes its inputs by recursion: Windows' default stack (1 MB) overflowed on a
        // chain of 200 to 300 nodes, ending the program. Reserved address space, not memory:
        // only what a chain really uses is committed. The same in gear-comp's build.rs.
        println!("cargo:rustc-link-arg=/STACK:33554432");
    }
}
