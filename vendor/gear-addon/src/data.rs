//! Plain files for an application's named slots.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::{paths, App, Installed, Kind, Scan};

/// One file in a data slot. The application reads it in its own format.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataFile {
    /// `<add-on id>/<file stem>`, unique in the slot.
    pub id: String,
    pub addon_id: String,
    pub addon_name: String,
    pub path: PathBuf,
}

#[derive(Clone, Debug, Default)]
pub struct DataFiles {
    /// Sorted by add-on id, then file stem.
    pub files: Vec<DataFile>,
    /// Folders and files that were skipped, with the reason.
    pub problems: Vec<(PathBuf, String)>,
}

impl Scan {
    /// Lists the plain files directly in each folder for `slot`. Pass extensions without
    /// a dot, for example `&["json"]`. Matching ignores ASCII case. No contents are parsed.
    pub fn data_files(&self, app: &App, slot: &str, extensions: &[&str]) -> DataFiles {
        let mut out = DataFiles::default();
        for addon in self.addons.iter().filter(|a| a.usable()) {
            for entry in &addon.manifest.provides {
                if entry.kind != Kind::Data || entry.slot != slot || !entry.serves(&app.id) {
                    continue;
                }
                if let Err(e) = out.list(addon, &entry.path, extensions) {
                    out.problems.push((paths::join(&addon.dir, &entry.path), e.to_string()));
                }
            }
        }
        // Two extensions or two folders can give the same id. Keep the first path.
        out.files
            .sort_by(|a, b| (&a.addon_id, &a.id, &a.path).cmp(&(&b.addon_id, &b.id, &b.path)));
        out.files.dedup_by(|next, first| {
            if next.id != first.id {
                return false;
            }
            out.problems.push((next.path.clone(), format!("duplicate data id {}", next.id)));
            true
        });
        out.problems.sort();
        out
    }
}

impl DataFiles {
    fn list(&mut self, addon: &Installed, relative: &str, extensions: &[&str]) -> io::Result<()> {
        let dir = folder(&addon.dir, relative)?;
        for entry in fs::read_dir(&dir)? {
            let path = match entry {
                Ok(entry) => entry.path(),
                Err(e) => {
                    self.problems.push((dir.clone(), e.to_string()));
                    continue;
                }
            };
            let Some(ext) = path.extension().and_then(|s| s.to_str()) else {
                continue;
            };
            if !extensions.iter().any(|wanted| ext.eq_ignore_ascii_case(wanted)) {
                continue;
            }
            match readable_stem(&path) {
                Ok(Some(stem)) => self.files.push(DataFile {
                    id: format!("{}/{stem}", addon.id()),
                    addon_id: addon.id().into(),
                    addon_name: addon.manifest.addon.name.clone(),
                    path,
                }),
                Ok(None) => {}
                Err(e) => self.problems.push((path, e.to_string())),
            }
        }
        Ok(())
    }
}

fn readable_stem(path: &Path) -> io::Result<Option<&str>> {
    let meta = plain_metadata(path)?;
    if meta.is_dir() {
        return Ok(None);
    }
    if !meta.is_file() {
        return Err(io::Error::other("not a plain file"));
    }
    fs::File::open(path)?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or_else(|| io::Error::other("invalid Unicode file name"))?;
    Ok(Some(stem))
}

// Check each component before looking inside it, including Windows junctions.
pub(crate) fn folder(root: &Path, relative: &str) -> io::Result<PathBuf> {
    paths::check_relative(relative).map_err(io::Error::other)?;
    let mut path = root.to_path_buf();
    for part in relative.split('/') {
        path.push(part);
        if !plain_metadata(&path)?.is_dir() {
            return Err(io::Error::other("not a folder"));
        }
    }
    Ok(path)
}

fn plain_metadata(path: &Path) -> io::Result<fs::Metadata> {
    let meta = path.symlink_metadata()?;
    #[cfg(windows)]
    let link = {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
        meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
    };
    #[cfg(not(windows))]
    let link = meta.is_symlink();
    if link {
        return Err(io::Error::other("links are not allowed in data folders"));
    }
    Ok(meta)
}
