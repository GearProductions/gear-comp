//! Where add-ons are found and installed, and what an application gets from them.
//!
//! Three places are scanned, in this order: the development folders of `GEAR_ADDONS`, an
//! `addons` folder beside the program, and the per-user folder shared by all Gear applications,
//! where installs go. An add-on is a folder holding `addon.toml`, one or two levels under one of
//! these places (an installed one is `<id>/<version>/`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::manifest::{CommandSpec, Fetch, JobsSpec, Kind, Manifest, NodeSpec, PanelSpec, MANIFEST_FILE};
use crate::package::{sha256_file, unpack, Limits, ORIGIN_FILE};
use crate::paths::{check_id, check_name, join};
use crate::platform::{self, Platform};
use crate::version::Version;

/// The application that asks. The crate knows no application: each one says who it is.
#[derive(Clone, Debug)]
pub struct App {
    /// The id add-ons name in `apps` and `[requires]`, for example `gear-comp`.
    pub id: String,
    pub version: Version,
    /// The folder of the program's executable; its `addons` folder holds what ships with it.
    pub program_dir: PathBuf,
}

impl App {
    pub fn new(id: &str, version: &str, program_dir: impl Into<PathBuf>) -> Result<App> {
        check_name(id, "an application id").map_err(Error::Invalid)?;
        let version = Version::parse(version).map_err(Error::Invalid)?;
        Ok(App {
            id: id.to_string(),
            version,
            program_dir: program_dir.into(),
        })
    }

    /// The running program as the application: its folder is the executable's.
    pub fn running(id: &str, version: &str) -> Result<App> {
        let exe = std::env::current_exe().map_err(|e| Error::io("finding", Path::new("the running program"), e))?;
        App::new(id, version, exe.parent().map(Path::to_path_buf).unwrap_or_default())
    }
}

/// The places add-ons are looked for. [`Roots::of`] gives the usual ones; a test or a tool
/// fills the fields itself.
#[derive(Clone, Debug, Default)]
pub struct Roots {
    /// Development folders, first. A folder that holds `addon.toml` itself is one add-on.
    pub dev: Vec<PathBuf>,
    /// What ships with the program.
    pub bundled: Option<PathBuf>,
    /// Where installs go, shared by all Gear applications.
    pub user: Option<PathBuf>,
}

impl Roots {
    pub fn of(app: &App) -> Roots {
        Roots {
            dev: platform::dev_roots(),
            bundled: Some(app.program_dir.join("addons")),
            user: platform::user_root(),
        }
    }
}

/// Where an add-on on disk came from. This is what an application shows as its level of trust.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Origin {
    /// A development folder of `GEAR_ADDONS`.
    Dev,
    /// Shipped beside the program.
    Bundled,
    /// Installed from a package file the user chose. `file` is its name, without its folder.
    File { file: String, sha256: String },
    /// Installed from an index, which pinned the package's sha256. `official` is the index's
    /// statement that the add-on is the index owner's own.
    Index {
        index: String,
        url: String,
        sha256: String,
        official: bool,
    },
    /// In the per-user folder with no record of how it got there (copied by hand).
    Unknown,
}

impl Origin {
    /// True when the add-on was installed from an index that marks it as official.
    pub fn official(&self) -> bool {
        matches!(self, Origin::Index { official: true, .. })
    }

    /// True when an index pinned the hash of what was installed.
    pub fn listed(&self) -> bool {
        matches!(self, Origin::Index { .. })
    }
}

#[derive(Serialize, Deserialize, Default)]
struct OriginRecord {
    from: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    file: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    index: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    url: String,
    #[serde(default)]
    sha256: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    official: bool,
}

fn origin_text(origin: &Origin) -> Option<String> {
    let record = match origin {
        Origin::File { file, sha256 } => OriginRecord {
            from: "file".into(),
            file: file.clone(),
            sha256: sha256.clone(),
            ..Default::default()
        },
        Origin::Index {
            index,
            url,
            sha256,
            official,
        } => OriginRecord {
            from: "index".into(),
            index: index.clone(),
            url: url.clone(),
            sha256: sha256.clone(),
            official: *official,
            ..Default::default()
        },
        _ => return None,
    };
    toml::to_string(&record).ok()
}

fn read_origin(dir: &Path) -> Origin {
    let Ok(text) = std::fs::read_to_string(dir.join(ORIGIN_FILE)) else {
        return Origin::Unknown;
    };
    match toml::from_str::<OriginRecord>(&text) {
        Ok(r) if r.from == "file" => Origin::File {
            file: r.file,
            sha256: r.sha256,
        },
        Ok(r) if r.from == "index" => Origin::Index {
            index: r.index,
            url: r.url,
            sha256: r.sha256,
            official: r.official,
        },
        _ => Origin::Unknown,
    }
}

/// Something about an add-on that the application asking should know.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Problem {
    /// The add-on needs a later version of this application. Nothing of it is given.
    NeedsNewerApp { needs: Version },
    /// An entry for this application names files per platform, and none for this one.
    NoFileForPlatform { kind: Kind },
    /// An entry for this application names a path that is not there.
    Missing { kind: Kind, path: String },
    /// In the per-user folder, but not in the folder an install would use (`<id>/<version>`).
    Misplaced { expected: String },
}

impl Problem {
    /// True when the problem keeps the whole add-on from being used.
    pub fn blocks(&self) -> bool {
        matches!(self, Problem::NeedsNewerApp { .. })
    }
}

impl std::fmt::Display for Problem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Problem::NeedsNewerApp { needs } => write!(f, "needs version {needs} or later of this application"),
            Problem::NoFileForPlatform { kind } => write!(f, "its {kind} entry has no file for this system"),
            Problem::Missing { kind, path } => write!(f, "its {kind} entry names \"{path}\", which is not there"),
            Problem::Misplaced { expected } => write!(f, "it is not in the folder an install uses ({expected})"),
        }
    }
}

/// One thing an add-on gives the application, resolved for this system.
#[derive(Clone, Debug, PartialEq)]
pub struct Provided {
    pub kind: Kind,
    pub slot: String,
    /// The library, the program or the folder; it exists. For an entry that names no path
    /// (models fetched at first use), the add-on's own folder.
    pub path: PathBuf,
    /// Files to fetch before use.
    pub fetch: Vec<Fetch>,
    /// What a `program` brings.
    pub nodes: Vec<NodeSpec>,
    pub panels: Vec<PanelSpec>,
    pub commands: Vec<CommandSpec>,
    pub jobs: Option<JobsSpec>,
}

/// An add-on found on disk.
#[derive(Clone, Debug)]
pub struct Installed {
    pub manifest: Manifest,
    pub dir: PathBuf,
    pub origin: Origin,
    /// False when the user switched the add-on off.
    pub enabled: bool,
    /// What was found wrong for the application that scanned.
    pub problems: Vec<Problem>,
}

fn provided_path(dir: &Path, relative: &str, kind: &Kind) -> Option<PathBuf> {
    if *kind == Kind::Data {
        crate::data::folder(dir, relative).ok()
    } else {
        let path = join(dir, relative);
        path.exists().then_some(path)
    }
}

impl Installed {
    pub fn id(&self) -> &str {
        &self.manifest.addon.id
    }

    pub fn version(&self) -> &Version {
        &self.manifest.addon.version
    }

    /// True when the add-on names no source code.
    pub fn binary_only(&self) -> bool {
        self.manifest.binary_only()
    }

    /// True when the add-on is switched on and nothing keeps this application from using it.
    pub fn usable(&self) -> bool {
        self.enabled && !self.problems.iter().any(Problem::blocks)
    }

    /// What the add-on gives this application of one kind, on this system: the entries meant
    /// for the application whose path exists. Empty when the add-on is not usable.
    /// A standalone tool can pass `None` to see entries for all applications.
    pub fn provided<'a>(&self, app: impl Into<Option<&'a App>>, kind: &Kind) -> Vec<Provided> {
        if !self.usable() {
            return Vec::new();
        }
        let platform = Platform::current();
        let mut out = Vec::new();
        let app = app.into();
        for p in self
            .manifest
            .provides
            .iter()
            .filter(|p| &p.kind == kind && app.is_none_or(|a| p.serves(&a.id)))
        {
            let path = match p.path_for(platform) {
                Some(relative) => provided_path(&self.dir, relative, kind),
                None if p.files.is_empty() && self.dir.exists() => Some(self.dir.clone()),
                None => continue,
            };
            if let Some(path) = path {
                out.push(Provided {
                    kind: p.kind.clone(),
                    slot: p.slot.clone(),
                    path,
                    fetch: p.fetch.clone(),
                    nodes: p.nodes.clone(),
                    panels: p.panels.clone(),
                    commands: p.commands.clone(),
                    jobs: p.jobs.clone(),
                });
            }
        }
        out
    }

    /// The kinds the add-on has an entry of for this application.
    pub fn kinds(&self, app: &App) -> Vec<Kind> {
        let set: BTreeSet<Kind> = self
            .manifest
            .provides
            .iter()
            .filter(|p| p.serves(&app.id))
            .map(|p| p.kind.clone())
            .collect();
        set.into_iter().collect()
    }
}

/// What a scan found.
#[derive(Clone, Debug, Default)]
pub struct Scan {
    /// One add-on per id, sorted by id: the one in use.
    pub addons: Vec<Installed>,
    /// Other copies of the same ids (older versions, or the same version in a later place).
    pub shadowed: Vec<Installed>,
    /// Folders that hold an `addon.toml` that could not be read, with the reason.
    pub skipped: Vec<(PathBuf, String)>,
}

impl Scan {
    pub fn get(&self, id: &str) -> Option<&Installed> {
        self.addons.iter().find(|a| a.id() == id)
    }

    /// Everything of one kind that the add-ons in use give the application.
    pub fn provided(&self, app: &App, kind: &Kind) -> Vec<(&Installed, Provided)> {
        self.addons
            .iter()
            .flat_map(|a| a.provided(app, kind).into_iter().map(move |p| (a, p)))
            .collect()
    }
}

#[derive(Serialize, Deserialize, Default)]
struct State {
    #[serde(default)]
    disabled: Vec<String>,
}

const STATE_FILE: &str = "state.toml";
const FETCHED_DIR: &str = ".fetched";

#[derive(Clone, Copy, PartialEq)]
enum Place {
    Dev,
    Bundled,
    User,
}

/// A name no other install or removal uses, for a temporary folder.
fn unique() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    format!("{}-{}-{nanos:x}", std::process::id(), COUNTER.fetch_add(1, Ordering::Relaxed))
}

fn in_use(error: &std::io::Error) -> bool {
    // Windows: access denied (5) or sharing violation (32) on a folder with an open file
    error.kind() == std::io::ErrorKind::PermissionDenied || matches!(error.raw_os_error(), Some(5 | 32) if cfg!(windows))
}

/// Moves a folder out of the way, then deletes it. The move is what must succeed: once it has,
/// the name is free, and what is left of the folder is removed now or by a later [`Store::prune`].
fn remove_folder(dir: &Path, user: &Path, prefix: &str) -> Result<()> {
    let aside = user.join(format!("{prefix}{}", unique()));
    std::fs::rename(dir, &aside).map_err(|e| {
        if in_use(&e) {
            Error::InUse { path: dir.to_path_buf() }
        } else {
            Error::io("removing", dir, e)
        }
    })?;
    let _ = std::fs::remove_dir_all(&aside);
    Ok(())
}

fn sorted_folders(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut out: Vec<PathBuf> = entries
        .filter_map(|e| e.ok())
        .filter(|e| !e.file_name().to_string_lossy().starts_with('.'))
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    out.sort();
    out
}

/// The add-ons of one application: the places they are in, and what can be done with them.
#[derive(Clone, Debug)]
pub struct Store {
    pub app: App,
    pub roots: Roots,
}

impl Store {
    /// The usual places for this application.
    pub fn open(app: App) -> Store {
        let roots = Roots::of(&app);
        Store { app, roots }
    }

    pub fn with_roots(app: App, roots: Roots) -> Store {
        Store { app, roots }
    }

    fn user(&self) -> Result<&Path> {
        self.roots.user.as_deref().ok_or(Error::NoUserFolder)
    }

    /// The ids the user switched off.
    pub fn disabled(&self) -> BTreeSet<String> {
        self.read_state().map(|s| s.disabled.into_iter().collect()).unwrap_or_default()
    }

    fn read_state(&self) -> Result<State> {
        let Some(user) = &self.roots.user else { return Ok(State::default()) };
        let path = user.join(STATE_FILE);
        match std::fs::read_to_string(&path) {
            Ok(text) => toml::from_str(&text).map_err(|e| Error::Invalid(format!("{}: {}", path.display(), e.message()))),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(State::default()),
            Err(e) => Err(Error::io("reading", &path, e)),
        }
    }

    fn write_state(&self, state: &State) -> Result<()> {
        let user = self.user()?;
        std::fs::create_dir_all(user).map_err(|e| Error::io("creating", user, e))?;
        let path = user.join(STATE_FILE);
        let text = toml::to_string(state).map_err(|e| Error::Invalid(e.to_string()))?;
        let part = user.join(format!(".{STATE_FILE}.{}", unique()));
        std::fs::write(&part, text).map_err(|e| Error::io("writing", &part, e))?;
        std::fs::rename(&part, &path).map_err(|e| {
            let _ = std::fs::remove_file(&part);
            Error::io("writing", &path, e)
        })
    }

    /// Switches an add-on on or off, for every Gear application. It takes effect the next time
    /// each application scans.
    pub fn set_enabled(&self, id: &str, enabled: bool) -> Result<()> {
        check_id(id).map_err(Error::Invalid)?;
        // a state file that cannot be read is replaced: it only ever holds this list
        let mut state = self.read_state().unwrap_or_default();
        state.disabled.retain(|d| d != id);
        if !enabled {
            state.disabled.push(id.to_string());
            state.disabled.sort();
        }
        self.write_state(&state)
    }

    fn load(&self, dir: &Path, place: Place, root: &Path, disabled: &BTreeSet<String>) -> Result<Installed> {
        let manifest = Manifest::read(dir)?;
        let origin = match place {
            Place::Dev => Origin::Dev,
            Place::Bundled => Origin::Bundled,
            Place::User => read_origin(dir),
        };
        let mut problems = Vec::new();
        if let Some(needs) = manifest.requires.get(&self.app.id) {
            if *needs > self.app.version {
                problems.push(Problem::NeedsNewerApp { needs: needs.clone() });
            }
        }
        let platform = Platform::current();
        for p in manifest.provides.iter().filter(|p| p.serves(&self.app.id)) {
            match p.path_for(platform) {
                Some(relative) if provided_path(dir, relative, &p.kind).is_none() => problems.push(Problem::Missing {
                    kind: p.kind.clone(),
                    path: relative.to_string(),
                }),
                None if !p.files.is_empty() => problems.push(Problem::NoFileForPlatform { kind: p.kind.clone() }),
                _ => {}
            }
        }
        if place == Place::User {
            let expected = root.join(&manifest.addon.id).join(manifest.addon.version.to_string());
            if dir != expected {
                problems.push(Problem::Misplaced {
                    expected: format!("{}/{}", manifest.addon.id, manifest.addon.version),
                });
            }
        }
        let enabled = !disabled.contains(&manifest.addon.id);
        Ok(Installed {
            manifest,
            dir: dir.to_path_buf(),
            origin,
            enabled,
            problems,
        })
    }

    fn scan_root(
        &self,
        root: &Path,
        place: Place,
        rank: usize,
        disabled: &BTreeSet<String>,
        found: &mut Vec<(usize, Installed)>,
        skipped: &mut Vec<(PathBuf, String)>,
    ) {
        let mut take = |dir: &Path| match self.load(dir, place, root, disabled) {
            Ok(addon) => found.push((rank, addon)),
            Err(e) => skipped.push((dir.to_path_buf(), e.to_string())),
        };
        if place == Place::Dev && root.join(MANIFEST_FILE).is_file() {
            take(root);
            return;
        }
        for first in sorted_folders(root) {
            if first.join(MANIFEST_FILE).is_file() {
                take(&first);
                continue;
            }
            for second in sorted_folders(&first) {
                if second.join(MANIFEST_FILE).is_file() {
                    take(&second);
                }
            }
        }
    }

    /// Looks in every place. Never fails: a folder that cannot be read is in `skipped`.
    pub fn scan(&self) -> Scan {
        let mut skipped = Vec::new();
        let disabled: BTreeSet<String> = match self.read_state() {
            Ok(state) => state.disabled.into_iter().collect(),
            Err(e) => {
                if let Some(user) = &self.roots.user {
                    skipped.push((user.join(STATE_FILE), e.to_string()));
                }
                BTreeSet::new()
            }
        };
        let mut found = Vec::new();
        let mut rank = 0;
        for root in &self.roots.dev {
            self.scan_root(root, Place::Dev, rank, &disabled, &mut found, &mut skipped);
            rank += 1;
        }
        if let Some(root) = &self.roots.bundled {
            self.scan_root(root, Place::Bundled, rank, &disabled, &mut found, &mut skipped);
            rank += 1;
        }
        if let Some(root) = &self.roots.user {
            self.scan_root(root, Place::User, rank, &disabled, &mut found, &mut skipped);
        }

        // per id: a version this application can use before one it cannot, then the highest
        // version, then the earlier place
        let mut by_id: BTreeMap<String, Vec<(usize, Installed)>> = BTreeMap::new();
        for (rank, addon) in found {
            by_id.entry(addon.id().to_string()).or_default().push((rank, addon));
        }
        let mut scan = Scan {
            skipped,
            ..Default::default()
        };
        for (_, mut copies) in by_id {
            copies.sort_by(|(rank_a, a), (rank_b, b)| {
                let blocked = |x: &Installed| x.problems.iter().any(Problem::blocks);
                blocked(a)
                    .cmp(&blocked(b))
                    .then_with(|| b.version().cmp(a.version()))
                    .then_with(|| rank_a.cmp(rank_b))
            });
            let mut copies = copies.into_iter().map(|(_, addon)| addon);
            scan.addons.extend(copies.next());
            scan.shadowed.extend(copies);
        }
        scan
    }

    /// Installs a package file in the per-user folder, with the default limits.
    pub fn install_file(&self, package: &Path) -> Result<Installed> {
        self.install_file_with(package, &Limits::default())
    }

    pub fn install_file_with(&self, package: &Path, limits: &Limits) -> Result<Installed> {
        let (sha256, _) = sha256_file(package)?;
        let file = package.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        self.install_package(package, limits, Origin::File { file, sha256 }, None)
    }

    /// The install itself: unpack in a temporary folder of the per-user folder, check, write
    /// where the package came from, then move the folder to `<id>/<version>`. Nothing is left
    /// behind when a step fails, and what was installed before stays as it was.
    pub(crate) fn install_package(&self, package: &Path, limits: &Limits, origin: Origin, expect: Option<(&str, &Version)>) -> Result<Installed> {
        let user = self.user()?;
        std::fs::create_dir_all(user).map_err(|e| Error::io("creating", user, e))?;
        let temporary = user.join(format!(".tmp-{}", unique()));
        std::fs::create_dir(&temporary).map_err(|e| Error::io("creating", &temporary, e))?;

        let placed = (|| -> Result<PathBuf> {
            let manifest = unpack(package, &temporary, limits)?;
            if let Some((id, version)) = expect {
                if manifest.addon.id != id {
                    return Err(Error::Mismatch {
                        what: "the package's add-on id",
                        expected: id.to_string(),
                        found: manifest.addon.id.clone(),
                    });
                }
                if manifest.addon.version != *version {
                    return Err(Error::Mismatch {
                        what: "the package's version",
                        expected: version.to_string(),
                        found: manifest.addon.version.to_string(),
                    });
                }
            }
            if let Some(text) = origin_text(&origin) {
                let path = temporary.join(ORIGIN_FILE);
                std::fs::write(&path, text).map_err(|e| Error::io("writing", &path, e))?;
            }
            for p in manifest.provides.iter().filter(|p| matches!(p.kind, Kind::Helper | Kind::Program)) {
                for relative in p.files.values() {
                    let program = join(&temporary, relative);
                    if program.is_file() {
                        platform::make_executable(&program).map_err(|e| Error::io("marking as a program", &program, e))?;
                    }
                }
            }

            let home = user.join(&manifest.addon.id);
            std::fs::create_dir_all(&home).map_err(|e| Error::io("creating", &home, e))?;
            let dest = home.join(manifest.addon.version.to_string());
            let mut aside = None;
            if dest.exists() {
                // the same version again: the old folder steps aside first, and comes back if
                // the new one cannot take its place
                let old = user.join(format!(".old-{}", unique()));
                std::fs::rename(&dest, &old).map_err(|e| {
                    if in_use(&e) {
                        Error::InUse { path: dest.clone() }
                    } else {
                        Error::io("replacing", &dest, e)
                    }
                })?;
                aside = Some(old);
            }
            if let Err(e) = std::fs::rename(&temporary, &dest) {
                if let Some(old) = &aside {
                    let _ = std::fs::rename(old, &dest);
                }
                return Err(Error::io("installing", &dest, e));
            }
            if let Some(old) = aside {
                let _ = std::fs::remove_dir_all(old);
            }
            Ok(dest)
        })();

        match placed {
            Ok(dest) => self.load(&dest, Place::User, user, &self.disabled()),
            Err(e) => {
                let _ = std::fs::remove_dir_all(&temporary);
                Err(e)
            }
        }
    }

    /// Removes every installed version of an add-on from the per-user folder. An add-on from a
    /// development folder or shipped with the program is not touched.
    pub fn remove(&self, id: &str) -> Result<()> {
        check_id(id).map_err(Error::Invalid)?;
        let user = self.user()?;
        let scan = self.scan();
        let copies: Vec<&Installed> = scan.addons.iter().chain(&scan.shadowed).filter(|a| a.id() == id).collect();
        let mine: Vec<&Installed> = copies.iter().copied().filter(|a| a.dir.starts_with(user)).collect();
        if mine.is_empty() {
            return Err(if copies.is_empty() {
                Error::NotInstalled { id: id.to_string() }
            } else {
                Error::NotRemovable { id: id.to_string() }
            });
        }
        for addon in mine {
            remove_folder(&addon.dir, user, ".removed-")?;
        }
        // the id's own folder, once empty
        let _ = std::fs::remove_dir(user.join(id));
        // a later install of the same id starts switched on
        if let Ok(mut state) = self.read_state() {
            if state.disabled.iter().any(|d| d == id) {
                state.disabled.retain(|d| d != id);
                let _ = self.write_state(&state);
            }
        }
        Ok(())
    }

    /// Clears the per-user folder of what is no longer needed; an application calls it at start,
    /// before it loads anything. Best effort: what cannot be removed now is left for next time.
    /// Returns what was removed.
    ///
    /// An older installed version goes when a newer installed version is the one in use and asks
    /// no more of the other applications than the older one did (the folder is shared: a
    /// version another application may still need is kept). Leftovers of interrupted installs
    /// and removals go once they are an hour old.
    pub fn prune(&self) -> Vec<PathBuf> {
        let mut removed = Vec::new();
        let Some(user) = self.roots.user.as_deref() else { return removed };
        let scan = self.scan();
        for old in scan.shadowed.iter().filter(|a| a.dir.starts_with(user)) {
            let Some(current) = scan.get(old.id()) else { continue };
            let newer_here = current.dir.starts_with(user) && current.version() > old.version() && !current.problems.iter().any(Problem::blocks);
            let asks_no_more = current
                .manifest
                .requires
                .iter()
                .filter(|(app, _)| **app != self.app.id)
                .all(|(app, needs)| old.manifest.requires.get(app).is_some_and(|was| was >= needs));
            if newer_here && asks_no_more && remove_folder(&old.dir, user, ".removed-").is_ok() {
                removed.push(old.dir.clone());
            }
        }
        let hour = Duration::from_secs(3600);
        if let Ok(entries) = std::fs::read_dir(user) {
            for entry in entries.filter_map(|e| e.ok()) {
                let name = entry.file_name().to_string_lossy().into_owned();
                if ![".tmp-", ".old-", ".removed-", ".download-", ".state.toml."]
                    .iter()
                    .any(|p| name.starts_with(p))
                {
                    continue;
                }
                let path = entry.path();
                let age = entry.metadata().and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok());
                let gone = |p: &Path| {
                    if p.is_dir() {
                        std::fs::remove_dir_all(p).is_ok()
                    } else {
                        std::fs::remove_file(p).is_ok()
                    }
                };
                if age.is_some_and(|a| a >= hour) && gone(&path) {
                    removed.push(path);
                }
            }
        }
        removed
    }

    /// Where a file an add-on fetches at first use is kept: in the per-user folder, outside the
    /// add-on's own folder, so it survives a new version of the add-on.
    pub fn fetched_path(&self, id: &str, fetch: &Fetch) -> Result<PathBuf> {
        check_id(id).map_err(Error::Invalid)?;
        crate::paths::check_relative(&fetch.name).map_err(Error::Invalid)?;
        Ok(join(&self.user()?.join(FETCHED_DIR).join(id), &fetch.name))
    }

    /// The fetched file, when it is there, has the right size and was checked against the
    /// sha256 the manifest gives when it was fetched.
    pub fn fetched(&self, id: &str, fetch: &Fetch) -> Option<PathBuf> {
        let path = self.fetched_path(id, fetch).ok()?;
        let size = std::fs::metadata(&path).ok()?.len();
        let checked = std::fs::read_to_string(fetched_mark(&path)).ok()?;
        (size == fetch.size && checked.trim() == fetch.sha256).then_some(path)
    }
}

/// The small file beside a fetched file that records the sha256 it was checked against.
pub(crate) fn fetched_mark(path: &Path) -> PathBuf {
    PathBuf::from(format!("{}.sha256", path.display()))
}

/// Looks for the add-ons of an application in the usual places.
pub fn scan(app: &App) -> Scan {
    Store::open(app.clone()).scan()
}
