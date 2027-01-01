//! A file a Read does not open (a TGA, which Writes make) is named as such, not as an EXR whose
//! header is invalid (engine with a graphics card; skipped without one).

use adam_engine::NodeKind;

#[test]
fn a_tga_given_to_a_read_is_named_as_not_read() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = std::env::temp_dir().join(format!("adam_read_tga_named_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let tga = dir.join("x.tga");
    std::fs::write(&tga, adam_render::encode_tga8(4, 2, &[0.5; 4 * 2 * 4], false).unwrap()).unwrap();
    // opened as a file (Read back output of a TGA Write, a file dropped in)
    let err = e.read_file(&tga).err().expect("a TGA does not open").to_string();
    assert!(err.contains("TGA files are not read"), "{err}");
    // and as a scene's Read: the error resolve_reads gives
    let d = dir.to_string_lossy().replace('\\', "/");
    e.graph.add("Read1", NodeKind::read(0, format!("{d}/x.tga")), vec![], [0.0, 0.0]);
    let errors = e.resolve_reads();
    assert!(errors.len() == 1 && errors[0].contains("TGA files are not read"), "{errors:?}");
    // what stays as it was: a file that is not there, a damaged EXR (by its name, or by its first bytes
    // under another name) gives the reader's own error
    for (name, bytes) in [("gone.tga", None), ("bad.exr", Some(vec![1u8; 64])), ("y.dat", Some([0x76, 0x2f, 0x31, 0x01].iter().copied().chain([0u8; 60]).collect()))] {
        let p = dir.join(name);
        if let Some(b) = bytes {
            std::fs::write(&p, b).unwrap();
        }
        let err = e.read_file(&p).err().unwrap_or_else(|| panic!("{name} opened")).to_string();
        assert!(!err.contains("files are not read"), "{name}: {err}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
