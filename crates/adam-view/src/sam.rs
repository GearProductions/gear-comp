//! Gear Photo documents opened in Gear Comp (`.sam`, one way: Photo → Gear Comp). A zip holding
//! `manifest.json` (format `gear-photo-sam`), `graph.ron` (the engine's graph, the text of a
//! .gcomp scene) and `files/…` (pixels made in Photo: frozen masks…, EXR). The files are taken
//! out next to the document (`<name>_files/`), the Reads pointing at them follow; the scene
//! opens untitled, offered to be saved as `<name>.gcomp` beside it.

use std::io::Read;
use std::path::{Path, PathBuf};

/// A Gear Photo document.
pub fn is_sam(path: &Path) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case("sam"))
}

/// Where its files are taken out: next to it.
pub fn files_dir(path: &Path) -> PathBuf {
    let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    path.with_file_name(format!("{stem}_files"))
}

/// Reads a `.sam`: its graph, its files taken out into `into`, its Reads pointing at them, the
/// document's result in the viewer.
pub fn read(path: &Path, into: &Path) -> Result<adam_engine::Graph, String> {
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut z = zip::ZipArchive::new(file).map_err(|e| e.to_string())?;
    let mut text = String::new();
    z.by_name("manifest.json").map_err(|e| e.to_string())?.read_to_string(&mut text).map_err(|e| e.to_string())?;
    let m: serde_json::Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    if m["format"] != "gear-photo-sam" {
        return Err("not a Gear Photo document".into());
    }
    if m["version"].as_u64().is_some_and(|v| v > 1) {
        return Err(format!("written by a newer Gear Photo (format {})", m["version"]));
    }
    let mut graph = String::new();
    z.by_name(m["graph"].as_str().unwrap_or("graph.ron")).map_err(|e| e.to_string())?.read_to_string(&mut graph).map_err(|e| e.to_string())?;
    for k in 0..z.len() {
        let mut f = z.by_index(k).map_err(|e| e.to_string())?;
        let Some(name) = f.enclosed_name() else { continue };
        let Ok(rest) = name.strip_prefix("files") else { continue };
        if rest.as_os_str().is_empty() || f.is_dir() {
            continue;
        }
        let out = into.join(rest);
        if let Some(d) = out.parent() {
            std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
        }
        // Give copy a large read buffer for a whole layer. Only one entry is open at a time.
        let mut layer = std::io::BufReader::with_capacity(f.size().min(1 << 20) as usize, &mut f);
        std::io::copy(&mut layer, &mut std::fs::File::create(&out).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    }
    let mut g = adam_engine::Graph::from_ron_str(&graph).map_err(|e| e.to_string())?;
    for n in g.nodes.iter_mut().flatten() {
        if let adam_engine::NodeKind::Read { path: p, .. } = &mut n.kind {
            if let Some(rest) = p.strip_prefix("files/") {
                *p = into.join(rest).to_string_lossy().to_string();
            }
        }
    }
    if let Some(v) = m["viewed"].as_u64() {
        g.set_viewed(Some(v as usize));
    }
    Ok(g)
}

#[cfg(test)]
mod tests {
    use super::*;
    use adam_engine::{Graph, NodeKind};
    use std::io::Write;
    use zip::write::SimpleFileOptions;

    #[test]
    fn opening_keeps_the_tail_of_a_large_file_and_the_viewed_read() {
        let dir = std::env::temp_dir().join(format!("adam-sam-layers-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let sam = dir.join("doc.sam");
        let into = files_dir(&sam);
        let pixels: Vec<u8> = (0..(2 << 20) + 113).map(|i| (i % 251) as u8).collect();
        let mut g = Graph::default();
        let id = g.add("image", NodeKind::read(0, "files/pixels.bin"), vec![], [0.0, 0.0]);
        let manifest = serde_json::json!({"format": "gear-photo-sam", "version": 1, "viewed": id});
        let mut z = zip::ZipWriter::new(std::fs::File::create(&sam).unwrap());
        let stored = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
        z.start_file("manifest.json", stored).unwrap();
        z.write_all(manifest.to_string().as_bytes()).unwrap();
        z.start_file("graph.ron", stored).unwrap();
        z.write_all(g.file_text().unwrap().as_bytes()).unwrap();
        z.start_file("files/pixels.bin", stored).unwrap();
        z.write_all(&pixels).unwrap();
        z.start_file("files/mask.bin", stored.compression_method(zip::CompressionMethod::Deflated)).unwrap();
        z.write_all(b"mask").unwrap();
        z.finish().unwrap();

        let opened = read(&sam, &into).unwrap();
        assert_eq!(opened.viewed(), Some(id));
        let NodeKind::Read { path, .. } = &opened.get(id).unwrap().kind else { panic!("expected Read") };
        assert_eq!(Path::new(path), into.join("pixels.bin"));
        assert!(std::fs::read(path).unwrap() == pixels);
        assert_eq!(std::fs::read(into.join("mask.bin")).unwrap(), b"mask");
        std::fs::remove_dir_all(dir).unwrap();
    }
}
