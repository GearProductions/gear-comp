//! Separate process for the live sequence mirror setting.
use adam_engine::seq::{ensure_local, mirror_enabled, set_mirror};

#[test]
fn disabling_copies_leaves_the_mirror_untouched_until_reenabled() {
    let dir = tempfile::tempdir().unwrap();
    let mirror = dir.path().join("mirror");
    let source = dir.path().join("plate.0001.exr");
    std::fs::write(&source, b"frame").unwrap();
    set_mirror(mirror.to_str().unwrap(), 0);
    assert!(!mirror_enabled());
    assert!(ensure_local(&source).is_none());
    assert!(!mirror.exists());

    set_mirror(mirror.to_str().unwrap(), 1);
    assert!(mirror_enabled());
    // a nearly full drive (GitHub's machines after a build) keeps its free space: no copy there
    if adam_engine::cache_budget(dir.path(), 1 << 30, 0) < 5 {
        assert!(ensure_local(&source).is_none());
        return;
    }
    let (copy, _, _) = ensure_local(&source).unwrap();
    assert_eq!(std::fs::read(copy).unwrap(), b"frame");
}
