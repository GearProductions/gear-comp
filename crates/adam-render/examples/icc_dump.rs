//! Writes the generated ICC profiles (checked with LittleCMS).
fn main() {
    std::fs::write("C:/adam-test/dfilm/adam_adobe.icc", adam_render::icc::profile(adam_render::icc::ADOBE_RGB)).unwrap();
    std::fs::write("C:/adam-test/dfilm/adam_srgb.icc", adam_render::icc::profile(adam_render::icc::SRGB_TEXTURE)).unwrap();
}
