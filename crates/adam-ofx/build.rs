//! The host's C variadic suite functions (src/shim.c), compiled with the system's C compiler
//! (MSVC on Windows, cc / gcc / clang elsewhere).

fn main() {
    println!("cargo:rerun-if-changed=src/shim.c");
    cc::Build::new().file("src/shim.c").warnings(true).compile("adam_ofx_shim");
}
