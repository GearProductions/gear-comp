//! The scenes of examples/: each one opens without a file of its own, and renders on a machine
//! without a graphics card (the render is skipped where the processor's renderer is missing).
use adam_engine::{Graph, NodeKind};
use adam_render::farm::{run, EXIT_OK};
use std::path::{Path, PathBuf};

fn scenes() -> Vec<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
    let mut v: Vec<PathBuf> =
        std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|x| x == "gcomp")).collect();
    v.sort();
    assert!(!v.is_empty(), "no scene in examples/");
    v
}

fn text(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "/")
}

/// Width, height and 8-bit pixels of a PNG.
fn png(p: &Path) -> (u32, u32, Vec<u8>) {
    let mut r = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(p).unwrap())).read_info().unwrap();
    let mut px = vec![0; r.output_buffer_size().unwrap()];
    let i = r.next_frame(&mut px).unwrap();
    (i.width, i.height, px)
}

#[test]
fn they_read_no_file() {
    for p in scenes() {
        let g = Graph::load(&p).unwrap();
        for n in g.ids().filter_map(|i| g.get(i)) {
            assert!(!matches!(n.kind, NodeKind::Read { .. } | NodeKind::ReadGeo(_)), "{}: {} reads a file", p.display(), n.name);
            if let NodeKind::Kernel(k) = &n.kind {
                let c = adam_engine::kernel::check(&k.source).unwrap_or_else(|e| panic!("{}: {}: {e:?}", p.display(), n.name));
                assert!(c.warnings.is_empty(), "{}: {}: {:?}", p.display(), n.name, c.warnings);
            }
        }
    }
}

#[test]
fn they_render_on_the_processor() {
    if adam_render::headless_engine_on(Some(64), Some("cpu")).is_err() {
        return;
    }
    for p in scenes() {
        let dir = std::env::temp_dir().join(format!("adam_examples_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // (linear: a test has no OCIO config beside it)
        let out = format!("Render.path={}/f.####.png", text(&dir));
        let args = ["--scene", &text(&p), "--gpu", "cpu", "--pool", "512", "--frames", "0,40", "--set", &out, "--set", "Render.display="]
            .map(str::to_string);
        assert_eq!(run(&args), EXIT_OK, "{}", p.display());
        let (a, b) = (png(&dir.join("f.0000.png")), png(&dir.join("f.0040.png")));
        assert_eq!((a.0, a.1), (1920, 1080), "{}", p.display());
        let (lo, hi) = a.2.iter().fold((255, 0), |(l, h), &v| (v.min(l), v.max(h)));
        assert!(hi - lo > 100, "{}: an empty picture ({lo} to {hi})", p.display());
        assert!(a.2 != b.2, "{}: nothing moves", p.display());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
