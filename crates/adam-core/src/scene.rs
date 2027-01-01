//! The names of scene, toolset and gizmo files. A new file always ends in the first ending of its list; the
//! others are read, and saved in place: a scene somebody already has keeps its name.

use std::path::{Path, PathBuf};

pub const EXT: &str = "gcomp";
pub const EXTENSIONS: [&str; 3] = [EXT, "gearcomp", "adam"];

pub const TOOLSET_EXTENSIONS: [&str; 2] = ["gcomptoolset", "adamnodes"];
pub const GIZMO_EXTENSIONS: [&str; 2] = ["gcompgizmo", "adamgizmo"];

fn extension(path: &Path) -> Option<&str> {
    path.extension()?.to_str().filter(|ext| EXTENSIONS.iter().any(|e| ext.eq_ignore_ascii_case(e)))
}

pub fn is_scene(path: &Path) -> bool {
    extension(path).is_some()
}

/// Existing scenes with the same stem, preferred extension first.
pub fn siblings(path: &Path) -> impl Iterator<Item = PathBuf> + '_ {
    EXTENSIONS.into_iter().filter_map(move |ext| {
        let p = path.with_extension(ext);
        if p.is_file() {
            return Some(p);
        }
        if cfg!(windows) {
            return None;
        }
        let dir = path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
        std::fs::read_dir(dir)
            .ok()?
            .flatten()
            .map(|e| e.path())
            .find(|f| f.file_stem() == path.file_stem() && f.extension().is_some_and(|x| x.eq_ignore_ascii_case(ext)) && f.is_file())
    })
}

/// An image's older graph has an extra RON suffix after the scene extension.
pub fn scene_name(path: &Path) -> &Path {
    let name = path.file_name().map(Path::new).unwrap_or(path);
    if name.extension().is_some_and(|e| e.eq_ignore_ascii_case("ron")) {
        if let Some(base) = name.file_stem().map(Path::new).filter(|p| is_scene(p)) {
            return base;
        }
    }
    name
}

/// Keep the spelling of a saved scene's extension on its copies.
pub fn copy_extension(path: &Path) -> &str {
    extension(scene_name(path)).unwrap_or(EXT)
}

/// The path of a new file named after scene `path`.
pub fn renewed(path: &Path) -> PathBuf {
    let p = path.with_file_name(scene_name(path));
    if is_scene(&p) {
        p.with_extension(EXT)
    } else {
        with_default_extension(p)
    }
}

/// Where a scene goes when `path` was chosen for it: over that file when it is there, else into a new file. Err: the
/// file already there under the new name, which nobody agreed to replace.
pub fn destination(path: &Path) -> Result<PathBuf, PathBuf> {
    if is_scene(path) && path.is_file() {
        return Ok(path.to_path_buf());
    }
    let new = renewed(path);
    if new != path && new.exists() {
        Err(new)
    } else {
        Ok(new)
    }
}

/// The file that keeps a new scene from being named `path`: that one, or the same name under another ending.
pub fn taken(path: &Path) -> Option<PathBuf> {
    if path.exists() {
        Some(path.to_path_buf())
    } else {
        siblings(path).next()
    }
}

pub fn with_default_extension(mut path: PathBuf) -> PathBuf {
    if path.extension().is_none_or(|e| e.is_empty()) {
        path.set_extension(EXT);
    }
    path
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_and_current_siblings() {
        let dir = std::env::temp_dir().join(format!("gcomp_siblings_{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let base = dir.join("shot.nk");
        std::fs::write(dir.join("shot.AdaM"), "old").unwrap();
        assert_eq!(std::fs::read_to_string(siblings(&base).next().unwrap()).unwrap(), "old");
        std::fs::write(dir.join("shot.gcomp"), "new").unwrap();
        let found: Vec<_> = siblings(&base).map(|p| std::fs::read_to_string(p).unwrap()).collect();
        assert_eq!(found, ["new", "old"]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn scene_endings() {
        for name in ["s.gcomp", "s.GcOmP", "s.gearcomp", "s.adam", "s.ADAM"] {
            let path = Path::new(name);
            assert!(is_scene(path));
            assert_eq!(with_default_extension(path.into()), path);
            assert_eq!(copy_extension(path), path.extension().unwrap());
        }
        let sidecar = Path::new("images/plate.exr.AdaM.ron");
        assert_eq!(copy_extension(sidecar), "AdaM");
        assert_eq!(scene_name(sidecar).with_extension(EXT), Path::new("plate.exr.gcomp"));
        assert!(!is_scene(Path::new("s.adam.lock")));
        assert!(!is_scene(Path::new("s.gcomp.tmp")));
        assert_eq!(with_default_extension("s".into()), Path::new("s.gcomp"));
    }

    #[test]
    fn a_new_file_has_the_short_ending_and_never_a_double() {
        let dir = std::env::temp_dir().join(format!("gcomp_new_{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let at = |n: &str| dir.join(n);
        for (from, to) in
            [("a.adam", "a.gcomp"), ("a.GEARCOMP", "a.gcomp"), ("a.gcomp", "a.gcomp"), ("a", "a.gcomp"), ("a.exr.adam.ron", "a.exr.gcomp")]
        {
            assert_eq!(renewed(&at(from)), at(to), "{from}");
        }
        for old in ["old.adam", "long.gearcomp"] {
            std::fs::write(at(old), "scene").unwrap();
            assert_eq!(destination(&at(old)), Ok(at(old)), "saved in place");
            assert_eq!(taken(&at(old).with_extension(EXT)), Some(at(old)));
        }
        assert_eq!(destination(&at("new.adam")), Ok(at("new.gcomp")));
        std::fs::write(at("new.gcomp"), "scene").unwrap();
        assert_eq!(destination(&at("new.adam")), Err(at("new.gcomp")));
        assert_eq!(destination(&at("new")), Err(at("new.gcomp")));
        assert_eq!(destination(&at("new.gcomp")), Ok(at("new.gcomp")));
        assert_eq!(taken(&at("free.gcomp")), None);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
