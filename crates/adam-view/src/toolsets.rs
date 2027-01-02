//! Toolsets: groups of nodes saved under a name and inserted again in any scene (Node menu >
//! Toolsets, or the Tab search of the graph). A toolset is the text Ctrl+C puts on the clipboard
//! (`Graph::copy_nodes`), in a `.gcomptoolset` file:
//! - the user's in `<config_dir>/toolsets` (saved, renamed and deleted from Gear Comp);
//! - the studio's in the folders of `GEAR_COMP_TOOLSETS` (separated like PATH: `;` on Windows, `:`
//!   elsewhere), read only;
//! - the add-ons' (`adam_engine::addons::data_files`), read only.

use crate::i18n::{fill, t};
use adam_core::scene::{GIZMO_EXTENSIONS, TOOLSET_EXTENSIONS};
use adam_engine::addons::{self, gear_addon::DataFile};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// A toolset found on disk.
#[derive(Clone, Debug, PartialEq)]
pub struct Toolset {
    pub name: String,
    pub path: PathBuf,
    pub origin: Origin,
}

/// Who a toolset comes from. Only the user's are renamed or deleted from Gear Comp.
#[derive(Clone, Debug, PartialEq)]
pub enum Origin {
    User,
    /// A studio folder (`GEAR_COMP_TOOLSETS`).
    Studio,
    /// An add-on, by its name.
    Addon(String),
}

impl Toolset {
    pub fn is_users(&self) -> bool {
        self.origin == Origin::User
    }

    /// Its name in a menu, with who gives it when it is not the user's.
    pub fn label(&self) -> String {
        match &self.origin {
            Origin::User => self.name.clone(),
            Origin::Studio => fill(t("{} (studio)"), &[&self.name]),
            Origin::Addon(addon) => format!("{} ({addon})", self.name),
        }
    }
}

/// The toolset folders, and what they held when last read.
pub struct Library {
    /// New files use the first extension.
    extensions: &'static [&'static str],
    user_dir: PathBuf,
    studio_dirs: Vec<PathBuf>,
    /// The add-ons' slot these files are given for.
    slot: &'static str,
    cache: Vec<Toolset>,
    read_at: Option<Instant>,
}

/// The folders are read again after this long (a toolset added by a colleague shows up).
const REFRESH: Duration = Duration::from_secs(3);

impl Library {
    /// The user's folder in the settings folder, the studio's from `GEAR_COMP_TOOLSETS`.
    pub fn from_env() -> Self {
        let studio =
            std::env::var_os("GEAR_COMP_TOOLSETS").map(|v| std::env::split_paths(&v).filter(|p| !p.as_os_str().is_empty()).collect()).unwrap_or_default();
        Self::new(adam_core::platform::config_dir().join("toolsets"), studio)
    }

    pub fn new(user_dir: PathBuf, studio_dirs: Vec<PathBuf>) -> Self {
        Library { extensions: &TOOLSET_EXTENSIONS, user_dir, studio_dirs, slot: addons::TOOLSETS, cache: Vec::new(), read_at: None }
    }

    /// The gizmos: the user's in the settings folder, the studio's from `GEAR_COMP_GIZMOS`.
    pub fn gizmos_from_env() -> Self {
        let studio =
            std::env::var_os("GEAR_COMP_GIZMOS").map(|v| std::env::split_paths(&v).filter(|p| !p.as_os_str().is_empty()).collect()).unwrap_or_default();
        Self::gizmos(adam_core::platform::config_dir().join("gizmos"), studio)
    }

    pub fn gizmos(user_dir: PathBuf, studio_dirs: Vec<PathBuf>) -> Self {
        Library { extensions: &GIZMO_EXTENSIONS, slot: addons::GIZMOS, ..Self::new(user_dir, studio_dirs) }
    }

    pub fn user_dir(&self) -> &Path {
        &self.user_dir
    }

    /// The toolsets: the user's first, then the studio's, then the add-ons', each by name.
    pub fn list(&mut self) -> &[Toolset] {
        if self.read_at.is_none_or(|t| t.elapsed() > REFRESH) {
            self.refresh();
        }
        &self.cache
    }

    /// Reads the folders again now.
    pub fn refresh(&mut self) {
        let mut v = scan(&self.user_dir, Origin::User, self.extensions);
        for d in &self.studio_dirs {
            v.extend(scan(d, Origin::Studio, self.extensions));
        }
        v.extend(from_addons(addons::data_files(self.slot)));
        self.cache = v;
        self.read_at = Some(Instant::now());
    }

    /// The file of the user's toolset (or gizmo) `name`.
    pub fn user_path(&self, name: &str) -> PathBuf {
        // A replacement keeps the path that existing scenes may refer to.
        scan(&self.user_dir, Origin::User, self.extensions)
            .into_iter()
            .find(|t| t.name.eq_ignore_ascii_case(name))
            .map(|t| t.path)
            .unwrap_or_else(|| self.user_dir.join(format!("{name}.{}", self.extensions[0])))
    }

    /// The toolset (or gizmo) named `name` (any case): the user's first.
    pub fn find(&mut self, name: &str) -> Option<Toolset> {
        self.list().iter().find(|t| t.name.eq_ignore_ascii_case(name)).cloned()
    }

    /// Saves `text` (from `Graph::copy_nodes`) as the user's toolset `name`. An existing one is
    /// replaced only with `replace`. Written beside, then moved into place.
    pub fn save(&mut self, name: &str, text: &str, replace: bool) -> Result<PathBuf, String> {
        let name = valid_name(name).ok_or_else(|| format!("invalid toolset name: “{name}”"))?;
        let path = self.user_path(&name);
        if path.exists() && !replace {
            return Err(format!("a toolset named “{name}” already exists"));
        }
        std::fs::create_dir_all(&self.user_dir).map_err(|e| format!("{}: {e}", self.user_dir.display()))?;
        let tmp = path.with_added_extension("tmp");
        std::fs::write(&tmp, text).map_err(|e| format!("{}: {e}", tmp.display()))?;
        if std::fs::read_to_string(&tmp).ok().as_deref() != Some(text) {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("{}: written badly", tmp.display()));
        }
        std::fs::rename(&tmp, &path).map_err(|e| format!("{}: {e}", path.display()))?;
        self.read_at = None;
        Ok(path)
    }

    /// Renames a toolset of the user's folder.
    pub fn rename(&mut self, old: &str, new: &str) -> Result<(), String> {
        let new = valid_name(new).ok_or_else(|| format!("invalid toolset name: “{new}”"))?;
        let from = self.user_path(old);
        if !from.is_file() {
            return Err(format!("no toolset named “{old}”"));
        }
        // a change of case only is a rename on Windows and macOS, not a clash
        if !old.eq_ignore_ascii_case(&new) && self.user_path(&new).exists() {
            return Err(format!("a toolset named “{new}” already exists"));
        }
        let to = self.user_dir.join(new).with_added_extension(from.extension().unwrap());
        std::fs::rename(&from, &to).map_err(|e| format!("{}: {e}", to.display()))?;
        self.read_at = None;
        Ok(())
    }

    /// Deletes a toolset of the user's folder.
    pub fn delete(&mut self, name: &str) -> Result<(), String> {
        let path = self.user_path(name);
        if !path.is_file() {
            return Err(format!("no toolset named “{name}”"));
        }
        std::fs::remove_file(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        self.read_at = None;
        Ok(())
    }
}

/// Text of a toolset file.
pub fn read(t: &Toolset) -> Result<String, String> {
    std::fs::read_to_string(&t.path).map_err(|e| format!("{}: {e}", t.path.display()))
}

/// The files of a folder with one of the given extensions, by name.
fn scan(dir: &Path, origin: Origin, extensions: &[&str]) -> Vec<Toolset> {
    let mut v: Vec<Toolset> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|x| extensions.iter().any(|e| x.eq_ignore_ascii_case(e))))
        .filter_map(|p| Some(Toolset { name: p.file_stem()?.to_string_lossy().to_string(), path: p, origin: origin.clone() }))
        .collect();
    v.sort_by_key(|t| t.name.to_lowercase());
    v
}

/// The add-ons' files as toolsets.
fn from_addons(files: Vec<DataFile>) -> impl Iterator<Item = Toolset> {
    files
        .into_iter()
        .filter_map(|f| Some(Toolset { name: f.path.file_stem()?.to_string_lossy().to_string(), path: f.path, origin: Origin::Addon(f.addon_name) }))
}

/// A name usable as a file name on every system (trimmed), or None.
pub fn valid_name(name: &str) -> Option<String> {
    let n = name.trim();
    let bad = |c: char| c.is_control() || matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*');
    let reserved = ["CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "LPT1", "LPT2", "LPT3"].iter().any(|r| n.eq_ignore_ascii_case(r));
    (!n.is_empty() && n.len() <= 120 && !n.starts_with('.') && !n.ends_with('.') && !n.chars().any(bad) && !reserved).then(|| n.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use adam_engine::{Graph, NodeKind};

    fn temp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("adam_toolsets_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn names() {
        assert_eq!(valid_name("  Grain + Glow v2 "), Some("Grain + Glow v2".into()));
        for bad in ["", "   ", "a/b", "a\\b", "x:y", "what?", ".hidden", "trailing.", "con", "tab\there"] {
            assert_eq!(valid_name(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn old_files_are_replaced_in_place() {
        let root = temp("legacy");
        for (mut lib, old, ext) in [
            (Library::new(root.join("tools"), vec![]), "Look.ADAMNODES", "gcomptoolset"),
            (Library::gizmos(root.join("gizmos"), vec![]), "Look.adamgizmo", "gcompgizmo"),
        ] {
            std::fs::create_dir_all(lib.user_dir()).unwrap();
            let path = lib.user_dir().join(old);
            std::fs::write(&path, "original").unwrap();
            assert_eq!(read(&lib.find("Look").unwrap()).unwrap(), "original");
            assert!(lib.save("Look", "changed", false).is_err());
            assert_eq!(lib.save("look", "changed", true).unwrap(), path);
            assert_eq!(lib.list().len(), 1);
            assert_eq!(std::fs::read_to_string(&path).unwrap(), "changed");
            assert_eq!(lib.save("New", "new", false).unwrap().extension().unwrap(), ext);
            assert!(lib.rename("New", "Look").is_err());
            lib.rename("Look", "Other").unwrap();
            lib.delete("Other").unwrap();
            assert_eq!(lib.list().len(), 1);
            assert_eq!(lib.list()[0].name, "New");
        }
        let _ = std::fs::remove_dir_all(root);
    }

    /// Save, list, insert in another scene, rename, delete; studio toolsets listed, read only.
    #[test]
    fn save_list_insert_round_trip() {
        let root = temp("rt");
        let (user, studio) = (root.join("config").join("toolsets"), root.join("studio"));
        std::fs::create_dir_all(&studio).unwrap();
        // the selection: a Grade into a Blur, fed by a Read that is not part of it
        let mut g = Graph::default();
        let rd = g.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let gr = g.add("Grade1", NodeKind::ColorGrade(Box::default()), vec![Some(rd), None], [10.0, 100.0]);
        let bl = g.add("Blur1", NodeKind::Blur, vec![Some(gr)], [10.0, 160.0]);
        g.get_mut(bl).unwrap().params[0] = 12.0;
        let text = g.copy_nodes(&[gr, bl]).unwrap();
        std::fs::write(studio.join("Studio Look.adamnodes"), &text).unwrap();
        std::fs::write(studio.join("notes.txt"), "not a toolset").unwrap();

        let mut lib = Library::new(user.clone(), vec![studio.clone(), root.join("missing")]);
        assert_eq!(lib.list().len(), 1);
        let path = lib.save("Soft look", &text, false).unwrap();
        assert!(path.starts_with(&user) && path.extension().unwrap() == TOOLSET_EXTENSIONS[0]);
        assert!(lib.save("Soft look", &text, false).is_err(), "no silent overwrite");
        assert!(lib.save("Soft look", &text, true).is_ok());
        assert!(lib.save("bad/name", &text, false).is_err());
        let names: Vec<(String, bool)> = lib.list().iter().map(|t| (t.name.clone(), !t.is_users())).collect();
        assert_eq!(names, [("Soft look".to_string(), false), ("Studio Look".to_string(), true)]);

        // inserted in another scene at a given place: the same nodes, wired the same way
        let t = lib.list()[0].clone();
        let mut other = Graph::default();
        let src = other.add("Plate", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let created = other.paste_nodes(&read(&t).unwrap(), [500.0, 300.0], Some(src)).unwrap();
        assert_eq!(created.len(), 2);
        let (ng, nb) = (created[0], created[1]);
        assert!(matches!(other.get(ng).unwrap().kind, NodeKind::ColorGrade(_)));
        assert_eq!(other.get(ng).unwrap().inputs[0], Some(src), "head attached to the selected node");
        assert_eq!(other.get(nb).unwrap().inputs[0], Some(ng));
        assert_eq!(other.get(nb).unwrap().params[0], 12.0);
        assert_eq!(other.get(ng).unwrap().pos, [500.0, 300.0]);

        // rename, delete (the studio's cannot be touched)
        lib.rename("Soft look", "Soft look v2").unwrap();
        assert!(lib.list().iter().any(|t| t.name == "Soft look v2") && !lib.list().iter().any(|t| t.name == "Soft look"));
        assert!(lib.rename("Soft look v2", "Studio/Look").is_err());
        assert!(lib.delete("Studio Look").is_err());
        lib.delete("Soft look v2").unwrap();
        assert_eq!(lib.list().len(), 1);
        assert!(studio.join("Studio Look.adamnodes").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// An add-on's file: named after the file, said to be the add-on's, not the user's to change.
    #[test]
    fn a_toolset_of_an_addon() {
        let file = DataFile {
            id: "test.looks/Night".into(),
            addon_id: "test.looks".into(),
            addon_name: "Looks".into(),
            path: PathBuf::from("a/Night.adamnodes"),
        };
        let t = from_addons(vec![file]).next().unwrap();
        assert_eq!((t.label().as_str(), t.name.as_str(), t.is_users()), ("Night (Looks)", "Night", false));
    }

    #[test]
    fn studio_folders_from_the_environment() {
        let sep = if cfg!(windows) { ";" } else { ":" };
        let joined = std::env::join_paths([PathBuf::from("a"), PathBuf::from("b")]).unwrap();
        assert_eq!(joined.to_string_lossy(), format!("a{sep}b"));
        let back: Vec<PathBuf> = std::env::split_paths(&joined).collect();
        assert_eq!(back, [PathBuf::from("a"), PathBuf::from("b")]);
        assert!(Library::from_env().user_dir().ends_with("toolsets"));
    }
}
