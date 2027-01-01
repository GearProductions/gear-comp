//! Packages: an add-on's folder as one `.gearaddon` file, a gzip tar with `addon.toml` at its
//! root. Packing gives the same bytes for the same folder; reading refuses everything that
//! could write outside the add-on's folder or fill the disk.

use std::collections::{BTreeSet, HashSet};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, Write};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::error::{Error, Result};
use crate::manifest::{Kind, Manifest, MANIFEST_FILE, MANIFEST_MAX_BYTES};
use crate::paths::check_relative;
use crate::platform::Platform;

/// The extension of a package file.
pub const PACKAGE_EXTENSION: &str = "gearaddon";
/// Written in an installed add-on's folder at install time; never accepted from a package.
pub(crate) const ORIGIN_FILE: &str = ".origin.toml";

/// How much a package may hold.
#[derive(Clone, Debug)]
pub struct Limits {
    /// Files and folders.
    pub max_entries: usize,
    /// The sum of the files' sizes once unpacked.
    pub max_bytes: u64,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            max_entries: 20_000,
            max_bytes: 8 << 30,
        }
    }
}

/// The most that may follow the archive inside the compressed stream (padding).
const TAIL_MAX: u64 = 1 << 20;

/// A package that was just written.
#[derive(Debug)]
pub struct Packed {
    pub file: PathBuf,
    pub sha256: String,
    pub size: u64,
    pub manifest: Manifest,
    /// The platform in the file's name: set when the folder holds the files of one platform only.
    pub platform: Option<Platform>,
}

/// What reading a package through found.
#[derive(Debug)]
pub struct Verified {
    pub manifest: Manifest,
    pub sha256: String,
    pub size: u64,
    /// Files in the package.
    pub files: usize,
    /// The sum of their sizes once unpacked.
    pub bytes: u64,
    /// The platforms whose files are all in the package.
    pub platforms: BTreeSet<Platform>,
}

/// The sha256 of some bytes, as 64 hexadecimal digits.
pub fn sha256(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// The sha256 (lowercase hexadecimal) and the size of a file.
pub fn sha256_file(path: &Path) -> Result<(String, u64)> {
    let mut file = File::open(path).map_err(|e| Error::io("reading", path, e))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 16];
    let mut size = 0u64;
    loop {
        let n = file.read(&mut buffer).map_err(|e| Error::io("reading", path, e))?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
        size += n as u64;
    }
    Ok((hex::encode(hasher.finalize()), size))
}

/// The file name of a package: `<id>-<version>[-<platform>].gearaddon`.
pub fn package_name(manifest: &Manifest, platform: Option<Platform>) -> String {
    match platform {
        Some(p) => format!("{}-{}-{}.{PACKAGE_EXTENSION}", manifest.addon.id, manifest.addon.version, p.key()),
        None => format!("{}-{}.{PACKAGE_EXTENSION}", manifest.addon.id, manifest.addon.version),
    }
}

fn refuse<T>(why: impl Into<String>) -> Result<T> {
    Err(Error::Package(why.into()))
}

/// Files that never go in a package, wherever they are in the folder.
fn left_out(name: &str) -> bool {
    matches!(name, ".git" | ".DS_Store" | "Thumbs.db")
}

fn collect(dir: &Path, prefix: &str, out: &mut Vec<(String, PathBuf, u64)>) -> Result<()> {
    let entries = std::fs::read_dir(dir).map_err(|e| Error::io("listing", dir, e))?;
    for entry in entries {
        let entry = entry.map_err(|e| Error::io("listing", dir, e))?;
        let path = entry.path();
        let Some(name) = entry.file_name().to_str().map(str::to_string) else {
            return refuse(format!("{} has a name that is not valid Unicode", path.display()));
        };
        if left_out(&name) || (prefix.is_empty() && name == ORIGIN_FILE) {
            continue;
        }
        let relative = if prefix.is_empty() { name } else { format!("{prefix}/{name}") };
        let meta = std::fs::symlink_metadata(&path).map_err(|e| Error::io("reading", &path, e))?;
        let kind = meta.file_type();
        if kind.is_symlink() {
            return refuse(format!("\"{relative}\" is a link; a package holds plain files only"));
        } else if kind.is_dir() {
            collect(&path, &relative, out)?;
        } else if kind.is_file() {
            check_relative(&relative).map_err(|e| Error::Package(format!("a file cannot be packed: {e}")))?;
            out.push((relative, path, meta.len()));
        } else {
            return refuse(format!("\"{relative}\" is neither a file nor a folder"));
        }
    }
    Ok(())
}

/// Every folder a list of files implies.
fn folders_of<'a>(files: impl Iterator<Item = &'a str>) -> BTreeSet<String> {
    let mut folders = BTreeSet::new();
    for file in files {
        let mut end = 0;
        while let Some(i) = file[end..].find('/') {
            end += i;
            folders.insert(file[..end].to_string());
            end += 1;
        }
    }
    folders
}

// A file in a subfolder counts: a preset can be a folder of its own. An empty folder does not.
fn check_data_folders<'a>(manifest: &Manifest, files: impl Iterator<Item = &'a str>) -> Result<()> {
    let mut empty: BTreeSet<_> = manifest
        .provides
        .iter()
        .filter(|p| p.kind == Kind::Data)
        .map(|p| p.path.as_str())
        .collect();
    for file in files {
        if empty.is_empty() {
            return Ok(());
        }
        for (end, _) in file.match_indices('/') {
            empty.remove(&file[..end]);
        }
    }
    if let Some(path) = empty.first() {
        return Err(Error::Manifest(format!("data folder \"{path}\" is not there or is empty")));
    }
    Ok(())
}

/// Packs an add-on's folder. `out` is the file to write, or a folder to write it in under its
/// usual name; without it the package is written beside the folder. The same folder always
/// gives the same bytes: entries are sorted, and times, owners and permissions are not kept.
pub fn pack(dir: &Path, out: Option<&Path>) -> Result<Packed> {
    let manifest = Manifest::read(dir)?;

    let mut files = Vec::new();
    collect(dir, "", &mut files)?;
    // the manifest first, so a reader finds it without unpacking the rest
    files.sort_by(|a, b| (a.0 != MANIFEST_FILE).cmp(&(b.0 != MANIFEST_FILE)).then_with(|| a.0.cmp(&b.0)));
    let mut seen = HashSet::new();
    for (name, ..) in &files {
        if !seen.insert(name.to_lowercase()) {
            return refuse(format!(
                "\"{name}\" differs from another file only by upper and lower case; the package would not unpack on every system"
            ));
        }
        if name != MANIFEST_FILE && name.rsplit('/').next().is_some_and(|last| last.eq_ignore_ascii_case(MANIFEST_FILE)) {
            return refuse(format!("\"{name}\": a package holds one {MANIFEST_FILE}, at its root"));
        }
    }

    let names: BTreeSet<&str> = files.iter().map(|f| f.0.as_str()).collect();
    check_data_folders(&manifest, names.iter().copied())?;
    let folders = folders_of(names.iter().copied());
    let complete = manifest.check_contents(&|path| names.contains(path) || folders.contains(path))?;
    let platform = if complete.len() == 1 { complete.iter().next().copied() } else { None };

    let name = package_name(&manifest, platform);
    let target = match out {
        Some(p) if p.is_dir() => p.join(&name),
        Some(p) => p.to_path_buf(),
        None => match dir.canonicalize().ok().and_then(|d| d.parent().map(Path::to_path_buf)) {
            Some(parent) => parent.join(&name),
            None => return refuse("the folder has no parent to write the package in; name the output file"),
        },
    };
    if let (Ok(inside), Some(Ok(parent))) = (
        dir.canonicalize(),
        target.parent().map(|p| {
            if p.as_os_str().is_empty() {
                Path::new(".").canonicalize()
            } else {
                p.canonicalize()
            }
        }),
    ) {
        if parent.starts_with(&inside) {
            return refuse("the package cannot be written inside the folder it packs");
        }
    }

    let part = PathBuf::from(format!("{}.part", target.display()));
    let written = (|| -> Result<()> {
        let file = File::create(&part).map_err(|e| Error::io("writing", &part, e))?;
        let gz = flate2::GzBuilder::new()
            .mtime(0)
            .operating_system(255)
            .write(BufWriter::new(file), flate2::Compression::new(6));
        let mut tar = tar::Builder::new(gz);
        for (relative, path, size) in &files {
            let mut header = tar::Header::new_gnu();
            header.set_entry_type(tar::EntryType::Regular);
            header.set_size(*size);
            header.set_mode(0o644);
            header.set_mtime(0);
            header.set_uid(0);
            header.set_gid(0);
            let source = File::open(path).map_err(|e| Error::io("reading", path, e))?;
            tar.append_data(&mut header, relative, source.take(*size))
                .map_err(|e| Error::io("writing", &part, e))?;
        }
        let gz = tar.into_inner().map_err(|e| Error::io("writing", &part, e))?;
        let mut buffered = gz.finish().map_err(|e| Error::io("writing", &part, e))?;
        buffered.flush().map_err(|e| Error::io("writing", &part, e))?;
        Ok(())
    })();
    // read it back: a file that changed while it was packed is caught here, not at install
    let checked = written.and_then(|()| {
        verify(
            &part,
            &Limits {
                max_entries: usize::MAX,
                max_bytes: u64::MAX,
            },
        )
    });
    let verified = match checked {
        Ok(v) => v,
        Err(e) => {
            let _ = std::fs::remove_file(&part);
            return Err(e);
        }
    };
    if let Err(e) = std::fs::rename(&part, &target) {
        let _ = std::fs::remove_file(&part);
        return Err(Error::io("writing", &target, e));
    }
    Ok(Packed {
        file: target,
        sha256: verified.sha256,
        size: verified.size,
        manifest,
        platform,
    })
}

struct Walked {
    manifest: Manifest,
    files: usize,
    bytes: u64,
    platforms: BTreeSet<Platform>,
}

/// Reads a package from end to end with every check, and writes its files under `dest` when
/// there is one.
fn walk(package: &Path, limits: &Limits, dest: Option<&Path>) -> Result<Walked> {
    let unreadable = |e: std::io::Error| Error::Package(format!("{} cannot be read as a package: {e}", package.display()));
    let mut file = File::open(package).map_err(|e| Error::io("reading", package, e))?;
    let mut archive = tar::Archive::new(flate2::read::GzDecoder::new(BufReader::new(&mut file)));

    let mut manifest_text: Option<Vec<u8>> = None;
    let mut files: BTreeSet<String> = BTreeSet::new();
    let mut folders: BTreeSet<String> = BTreeSet::new();
    // lowercase names: two entries that would be one file on Windows or macOS are refused
    let mut file_keys: HashSet<String> = HashSet::new();
    let mut folder_keys: HashSet<String> = HashSet::new();
    let mut entries = 0usize;
    let mut bytes = 0u64;

    for entry in archive.entries().map_err(unreadable)? {
        let mut entry = entry.map_err(unreadable)?;
        let kind = entry.header().entry_type();
        if kind == tar::EntryType::XGlobalHeader {
            continue;
        }
        entries += 1;
        if entries > limits.max_entries {
            return Err(Error::TooLarge {
                what: "the number of files in the package",
                limit: limits.max_entries as u64,
            });
        }
        let raw = entry.path_bytes().into_owned();
        let Ok(mut name) = std::str::from_utf8(&raw) else {
            return refuse(format!("a name that is not valid UTF-8: {}", String::from_utf8_lossy(&raw)));
        };
        let is_folder = kind == tar::EntryType::Directory;
        if !is_folder && !matches!(kind, tar::EntryType::Regular | tar::EntryType::Continuous) {
            return refuse(format!(
                "\"{name}\" is not a plain file (links, devices and other special entries are not allowed)"
            ));
        }
        while let Some(rest) = name.strip_prefix("./") {
            name = rest;
        }
        if is_folder {
            name = name.strip_suffix('/').unwrap_or(name);
            if name.is_empty() || name == "." {
                continue;
            }
        }
        check_relative(name).map_err(Error::Package)?;
        let key = name.to_lowercase();

        // every folder above this entry, noted; none of them may be a file
        let mut end = 0;
        while let Some(i) = name[end..].find('/') {
            end += i;
            if file_keys.contains(&key[..end]) {
                return refuse(format!("\"{}\" is both a file and a folder", &name[..end]));
            }
            folders.insert(name[..end].to_string());
            folder_keys.insert(key[..end].to_string());
            end += 1;
        }

        if is_folder {
            if file_keys.contains(&key) {
                return refuse(format!("\"{name}\" is both a file and a folder"));
            }
            folders.insert(name.to_string());
            folder_keys.insert(key);
            if let Some(dest) = dest {
                let path = crate::paths::join(dest, name);
                std::fs::create_dir_all(&path).map_err(|e| Error::io("creating", &path, e))?;
            }
            continue;
        }

        if folder_keys.contains(&key) {
            return refuse(format!("\"{name}\" is both a file and a folder"));
        }
        if !file_keys.insert(key) {
            return refuse(format!("\"{name}\" is in the package twice"));
        }
        let last = name.rsplit('/').next().unwrap_or(name);
        let is_manifest = name == MANIFEST_FILE;
        if !is_manifest && last.eq_ignore_ascii_case(MANIFEST_FILE) {
            return refuse(format!("\"{name}\": a package holds one {MANIFEST_FILE}, at its root"));
        }
        if name.eq_ignore_ascii_case(ORIGIN_FILE) {
            return refuse(format!("{ORIGIN_FILE} is written at install time and cannot come from a package"));
        }

        let declared = entry.size();
        let room = limits.max_bytes.saturating_sub(bytes);
        if declared > room {
            return Err(Error::TooLarge {
                what: "the size of the package once unpacked",
                limit: limits.max_bytes,
            });
        }
        let copied = if is_manifest {
            if declared > MANIFEST_MAX_BYTES {
                return Err(Error::TooLarge {
                    what: MANIFEST_FILE,
                    limit: MANIFEST_MAX_BYTES,
                });
            }
            let mut text = Vec::new();
            (&mut entry).take(MANIFEST_MAX_BYTES).read_to_end(&mut text).map_err(unreadable)?;
            if let Some(dest) = dest {
                let path = dest.join(MANIFEST_FILE);
                std::fs::write(&path, &text).map_err(|e| Error::io("writing", &path, e))?;
            }
            let n = text.len() as u64;
            manifest_text = Some(text);
            n
        } else if let Some(dest) = dest {
            let path = crate::paths::join(dest, name);
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).map_err(|e| Error::io("creating", parent, e))?;
            }
            let mut out = File::create_new(&path).map_err(|e| Error::io("writing", &path, e))?;
            std::io::copy(&mut (&mut entry).take(room), &mut out).map_err(|e| Error::io("writing", &path, e))?
        } else {
            std::io::copy(&mut (&mut entry).take(room), &mut std::io::sink()).map_err(unreadable)?
        };
        bytes += copied;
        files.insert(name.to_string());
    }

    // The archive ends before the compressed stream does: its checksum (CRC-32 and size, in the
    // gzip trailer) is only checked once the stream is read to its end. Without that, a package
    // damaged in transit or altered on purpose unpacks without a word into files that differ from
    // what was packed.
    // What follows the archive is padding (two empty blocks from this crate, a tape record at
    // most from other tools): more is refused, so that reading a package always ends.
    let mut stream = archive.into_inner();
    let tail = std::io::copy(&mut (&mut stream).take(TAIL_MAX + 1), &mut std::io::sink()).map_err(|e| {
        Error::Package(format!(
            "{} is damaged: its contents do not match the checksum written when it was packed ({e})",
            package.display()
        ))
    })?;
    if tail > TAIL_MAX {
        return refuse(format!("more than {} KiB of data after the end of its archive", TAIL_MAX >> 10));
    }

    let Some(text) = manifest_text else {
        return refuse(format!("no {MANIFEST_FILE} at the root of the package"));
    };
    let text = String::from_utf8(text).map_err(|_| Error::Manifest("not valid UTF-8".into()))?;
    let manifest = Manifest::parse(&text)?;
    check_data_folders(&manifest, files.iter().map(String::as_str))?;
    let platforms = manifest.check_contents(&|path| files.contains(path) || folders.contains(path))?;
    // A schema can precede the manifest. Rewind only packages that name schemas, and
    // read only as far as the last one. A folder of the same name does not count.
    let mut schemas: BTreeSet<_> = manifest
        .provides
        .iter()
        .flat_map(|p| &p.commands)
        .filter_map(|c| c.schema.as_deref())
        .collect();
    if !schemas.is_empty() {
        drop(stream);
        file.rewind().map_err(unreadable)?;
        let mut archive = tar::Archive::new(flate2::read::GzDecoder::new(BufReader::new(file)));
        for entry in archive.entries().map_err(unreadable)? {
            let entry = entry.map_err(unreadable)?;
            let raw = entry.path_bytes().into_owned();
            let name = std::str::from_utf8(&raw).unwrap_or_default().trim_start_matches("./");
            if files.contains(name) && schemas.remove(name) {
                serde_json::from_reader::<_, serde_json::Value>(BufReader::new(entry))
                    .map_err(|e| Error::Manifest(format!("command schema \"{name}\" is not JSON: {e}")))?;
                if schemas.is_empty() {
                    break;
                }
            }
        }
        if let Some(name) = schemas.first() {
            return refuse(format!("command schema \"{name}\" is not a file"));
        }
    }
    Ok(Walked {
        manifest,
        files: files.len(),
        bytes,
        platforms,
    })
}

/// Reads a package from end to end without writing anything: every rule of [`unpack`] applies,
/// and the manifest must agree with the files that are there.
pub fn verify(package: &Path, limits: &Limits) -> Result<Verified> {
    let (sha256, size) = sha256_file(package)?;
    let walked = walk(package, limits, None)?;
    Ok(Verified {
        manifest: walked.manifest,
        sha256,
        size,
        files: walked.files,
        bytes: walked.bytes,
        platforms: walked.platforms,
    })
}

/// Unpacks a package into `dest`, a folder that does not exist yet or is empty. Refused: paths
/// that are absolute or hold `..`, links of any kind, devices, names that are not valid on
/// every system, two entries of the same name, a second `addon.toml`, more entries or bytes
/// than the limits, and a manifest that does not match the files. When it fails, what was
/// already written stays in `dest`: the caller made that folder and removes it.
pub fn unpack(package: &Path, dest: &Path, limits: &Limits) -> Result<Manifest> {
    std::fs::create_dir_all(dest).map_err(|e| Error::io("creating", dest, e))?;
    let empty = std::fs::read_dir(dest).map_err(|e| Error::io("listing", dest, e))?.next().is_none();
    if !empty {
        return refuse(format!("{} is not empty", dest.display()));
    }
    Ok(walk(package, limits, Some(dest))?.manifest)
}
