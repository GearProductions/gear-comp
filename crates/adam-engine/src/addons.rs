//! Add-ons: Gear Comp's own, thin part.
//!
//! What an add-on is, where add-ons are found, how one is checked, installed, switched off and
//! removed is the shared crate's (`gear-addon`, copied in `vendor/`): the same for every Gear
//! application. This module says who is asking (the application `gear-comp` and its version),
//! keeps what was found when the program started, and hands each kind Gear Comp hosts to the
//! part of the engine that uses it:
//!
//! - `format`: a library joins the ones [`crate::format_plugins`] loads, after the `plugins`
//!   folder and `GEAR_COMP_PLUGINS`;
//! - `ofx`: a bundle's folder joins the folders searched for OpenFX plug-ins, after
//!   `OFX_PLUGIN_PATH` and the system's folder;
//! - `scripts`: a folder joins the script folders, after the user's own and `GEAR_COMP_SCRIPTS`;
//! - `helper`: a program that runs in a process of its own. Gear Comp uses the ones given for
//!   the slots of [`HELPER_SLOTS`] (the AI models). This module only lists them
//!   ([`helpers`]): the engine does not know the models, and the window hands each program to
//!   the crate that runs the model (`addons_ai.rs`).
//!
//! - `program`: a program that brings nodes and panels ([`crate::addon_programs`]);
//! - `data`: folders of plain files, for the slots of [`DATA_SLOTS`] (toolsets and gizmos, which
//!   join the user's and the studio's in the Node menu).
//!
//! The kind `models` and the other slots are listed and not used yet.
//! An add-on that is switched off gives nothing; one that needs a later Gear Comp gives nothing
//! and says why.
//!
//! Add-ons are read once, when the program starts ([`session`]): a library in use cannot be
//! swapped under a running program. What is installed, removed or switched afterwards shows in
//! [`rows_of`] as "at the next start".
//!
//! `GEAR_COMP_NO_ADDONS=1` leaves add-ons out. So does running as a test program of a build (an
//! executable in a `deps` folder): a test suite must not depend on what the computer's user
//! installed, in this crate or in another. `GEAR_COMP_NO_ADDONS=0` brings them back there, for the
//! tests that are about add-ons.

use gear_addon::{App, DataFile, DataFiles, Installed, Kind, Origin, Problem, Scan, Store};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub use gear_addon;

/// The id add-ons name in `apps` and `[requires]`.
pub const APP_ID: &str = "gear-comp";
/// `GEAR_COMP_NO_ADDONS=1`: no add-on is looked for. `0`: add-ons are looked for even in a test
/// program.
pub const NONE_ENV: &str = "GEAR_COMP_NO_ADDONS";
/// The address of an index of published add-ons. Nothing is fetched without it: there is no
/// address of our own here.
pub const INDEX_ENV: &str = "GEAR_ADDON_INDEX";

/// The kinds this application does something with, whatever their slot.
pub const HOSTED: [Kind; 4] = [Kind::Format, Kind::Ofx, Kind::Scripts, Kind::Program];
/// The slots of kind `helper` this application uses: the models an add-on's program runs in a
/// process of its own (the Matte node's, the Auto Cryptomatte's with its HD edges, the subjects'
/// edge model, the trackers' learned guide).
pub const HELPER_SLOTS: [&str; 4] = ["matte.model", "crypto.model", "edges.model", "tracker.guide"];

/// The slots of kind `data` this application reads, each with the extensions of its files:
/// toolsets (saved groups of nodes) and gizmos.
pub const DATA_SLOTS: [(&str, &[&str]); 2] = [(TOOLSETS, &adam_core::scene::TOOLSET_EXTENSIONS), (GIZMOS, &adam_core::scene::GIZMO_EXTENSIONS)];
pub const TOOLSETS: &str = "gear-comp.toolset";
pub const GIZMOS: &str = "gear-comp.gizmo";

/// Whether `slot` is one of [`DATA_SLOTS`] (else, in a list made by [`used_slots`], a helper's).
pub fn is_data_slot(slot: &str) -> bool {
    DATA_SLOTS.iter().any(|(s, _)| *s == slot)
}

/// Whether an add-on that gives these kinds is only files anyone can read: presets and scripts.
pub fn plain_files<'a>(kinds: impl IntoIterator<Item = &'a Kind>) -> bool {
    let mut kinds = kinds.into_iter().peekable();
    kinds.peek().is_some() && kinds.all(|k| matches!(k, Kind::Data | Kind::Scripts))
}

/// Whether an add-on runs something whose source code it does not name.
pub fn binary_only(manifest: &gear_addon::Manifest) -> bool {
    manifest.binary_only() && !plain_files(manifest.provides.iter().map(|p| &p.kind))
}

/// The slots of [`HELPER_SLOTS`] and [`DATA_SLOTS`] a manifest gives this application, in that
/// order.
pub fn used_slots(manifest: &gear_addon::Manifest, app: &App) -> Vec<String> {
    let given = |kind: Kind, slot: &str| manifest.provides.iter().any(|p| p.kind == kind && p.serves(&app.id) && p.slot == slot);
    let helpers = HELPER_SLOTS.iter().filter(|s| given(Kind::Helper, s)).map(|s| s.to_string());
    helpers.chain(DATA_SLOTS.iter().filter(|(s, _)| given(Kind::Data, s)).map(|(s, _)| s.to_string())).collect()
}

/// Whether this application does something with what an add-on gives of a kind (`slots`: its
/// [`used_slots`]).
pub fn uses(kind: &Kind, slots: &[String]) -> bool {
    match kind {
        Kind::Helper => slots.iter().any(|s| !is_data_slot(s)),
        Kind::Data => slots.iter().any(|s| is_data_slot(s)),
        k => HOSTED.contains(k),
    }
}

/// Gear Comp, as add-ons know it: its id, this build's version, the program's folder.
pub fn app() -> &'static App {
    static APP: OnceLock<App> = OnceLock::new();
    APP.get_or_init(|| {
        let version = env!("CARGO_PKG_VERSION");
        App::running(APP_ID, version)
            .or_else(|_| App::new(APP_ID, version, PathBuf::new()))
            .unwrap_or_else(|_| App { id: APP_ID.to_string(), version: gear_addon::Version::new(0, 0, 0), program_dir: PathBuf::new() })
    })
}

/// The add-ons' places for this application: where the window installs, removes and switches.
pub fn store() -> Store {
    Store::open(app().clone())
}

/// The address of the index of published add-ons, when one is set.
pub fn index_address() -> Option<String> {
    std::env::var(INDEX_ENV).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

/// What was found when the program started: this is what the session uses.
pub struct Session {
    pub scan: Scan,
    /// Older versions and leftovers cleared from the per-user folder at start.
    pub pruned: Vec<PathBuf>,
}

/// True when add-ons are left out of this run ([`NONE_ENV`], or a test program).
pub fn left_out() -> bool {
    match std::env::var(NONE_ENV).ok().as_deref() {
        Some("1") => true,
        Some("0") => false,
        // cargo puts a build's test programs in `deps`; the programs people run are beside it
        _ => std::env::current_exe().ok().and_then(|e| e.parent().and_then(Path::file_name).map(|n| n == "deps")).unwrap_or(false),
    }
}

/// The add-ons of this session, read the first time anything asks. A test program never reads
/// the computer's add-ons unless it asks to: it gets none, and builds its own scans.
pub fn session() -> &'static Session {
    static SESSION: OnceLock<Session> = OnceLock::new();
    SESSION.get_or_init(|| {
        if left_out() {
            return Session { scan: Scan::default(), pruned: Vec::new() };
        }
        let store = store();
        let pruned = store.prune();
        let scan = store.scan();
        for row in rows_of(&scan, &scan, app(), None) {
            let a = &row.addon;
            adam_core::session_log::line("addons", &format!("{} {} ({}): {}", a.id(), a.version(), a.dir.display(), row.state.english()));
        }
        for (dir, why) in &scan.skipped {
            adam_core::session_log::line("addons", &format!("skipped {}: {why}", dir.display()));
        }
        for (path, why) in DATA_SLOTS.iter().flat_map(|(slot, _)| data_files_of(&scan, app(), slot).problems) {
            adam_core::session_log::line("addons", &format!("skipped {}: {why}", path.display()));
        }
        Session { scan, pruned }
    })
}

/// Reads the session's add-ons, hands the OpenFX folders to the plug-in scan and adds the
/// programs' nodes to the plug-ins. Called before
/// the first OpenFX scan; calling it again does nothing.
pub fn start() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        adam_ofx::scan::add_dirs(&ofx_dirs_of(&session().scan, app()));
        adam_ofx::registry::add(crate::addon_programs::descriptions(crate::addon_programs::programs()));
    });
}

/// A format library an add-on gives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Library {
    pub path: PathBuf,
    /// The add-on's id.
    pub addon: String,
}

/// The format libraries of the add-ons in use, in the order of their ids.
pub fn format_libraries_of(scan: &Scan, app: &App) -> Vec<Library> {
    scan.provided(app, &Kind::Format).into_iter().filter(|(_, p)| p.path.is_file()).map(|(a, p)| Library { path: p.path, addon: a.id().to_string() }).collect()
}

/// The folders to search for OpenFX plug-ins: the folder that holds each bundle an add-on
/// gives (the scan looks for `*.ofx.bundle` folders inside the folders it is given), or the
/// folder itself when the add-on names a folder of bundles.
pub fn ofx_dirs_of(scan: &Scan, app: &App) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    for (_, p) in scan.provided(app, &Kind::Ofx) {
        let is_bundle = p.path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.to_ascii_lowercase().ends_with(".ofx.bundle"));
        let dir = if is_bundle { p.path.parent().map(Path::to_path_buf) } else { Some(p.path.clone()) };
        if let Some(d) = dir.filter(|d| d.is_dir() && !out.contains(d)) {
            out.push(d);
        }
    }
    out
}

/// The script folders of the add-ons in use.
pub fn script_dirs_of(scan: &Scan, app: &App) -> Vec<PathBuf> {
    scan.provided(app, &Kind::Scripts).into_iter().map(|(_, p)| p.path).filter(|p| p.is_dir()).collect()
}

/// A helper program an add-on gives for one of [`HELPER_SLOTS`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HelperProgram {
    pub slot: String,
    pub path: PathBuf,
    /// The add-on's id.
    pub addon: String,
}

/// The helper programs of the add-ons in use, one per slot of [`HELPER_SLOTS`]: when two
/// add-ons give the same slot, the first by id has it.
pub fn helpers_of(scan: &Scan, app: &App) -> Vec<HelperProgram> {
    let mut out: Vec<HelperProgram> = Vec::new();
    for (a, p) in scan.provided(app, &Kind::Helper) {
        if HELPER_SLOTS.contains(&p.slot.as_str()) && p.path.is_file() && !out.iter().any(|h| h.slot == p.slot) {
            out.push(HelperProgram { slot: p.slot, path: p.path, addon: a.id().to_string() });
        }
    }
    out
}

/// The files the add-ons in use give for `slot`, one of [`DATA_SLOTS`].
pub fn data_files_of(scan: &Scan, app: &App, slot: &str) -> DataFiles {
    let ext = DATA_SLOTS.iter().find(|(s, _)| *s == slot).map(|(_, e)| *e);
    scan.data_files(app, slot, ext.unwrap_or_default())
}

/// This session's files from add-ons for `slot`, one of [`DATA_SLOTS`]: by add-on, then by name.
pub fn data_files(slot: &str) -> Vec<DataFile> {
    data_files_of(&session().scan, app(), slot).files
}

/// This session's helper programs from add-ons.
pub fn helpers() -> Vec<HelperProgram> {
    helpers_of(&session().scan, app())
}

/// This session's format libraries from add-ons.
pub fn format_libraries() -> Vec<Library> {
    format_libraries_of(&session().scan, app())
}

/// This session's script folders from add-ons.
pub fn script_dirs() -> Vec<PathBuf> {
    script_dirs_of(&session().scan, app())
}

/// The add-on of this session whose folder holds `path` (a library, a bundle, a script).
pub fn owner(path: &Path) -> Option<&'static Installed> {
    session().scan.addons.iter().find(|a| path.starts_with(&a.dir))
}

/// Where an add-on stands for the user, comparing what is on disk now with what this session
/// read at start.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum State {
    /// The session uses it.
    InUse,
    /// On disk and usable, but not what this session read (installed, updated or switched on
    /// since the program started): used at the next start.
    AtNextStart,
    /// Switched off, and the session does not use it.
    Off,
    /// Switched off since the program started: still in use until the next start.
    OffAtNextStart,
    /// It cannot be used by this Gear Comp (the first blocking problem).
    Blocked(Problem),
    /// Nothing in it is of a kind Gear Comp uses (yet), or it is for other applications.
    NothingHere,
}

impl State {
    /// One word for programs (`--list-addons --json`).
    pub fn key(&self) -> &'static str {
        match self {
            State::InUse => "in_use",
            State::AtNextStart => "at_next_start",
            State::Off => "off",
            State::OffAtNextStart => "off_at_next_start",
            State::Blocked(_) => "blocked",
            State::NothingHere => "nothing_here",
        }
    }

    /// Plain English, for a terminal and the session log (the window has its own, translated).
    pub fn english(&self) -> String {
        match self {
            State::InUse => "in use".into(),
            State::AtNextStart => "used at the next start".into(),
            State::Off => "switched off".into(),
            State::OffAtNextStart => "switched off at the next start".into(),
            State::Blocked(p) => format!("not used: {p}"),
            State::NothingHere => "nothing in it that Gear Comp uses".into(),
        }
    }
}

/// Where an add-on came from, as one word for programs and in plain English.
pub fn origin_english(origin: &Origin) -> (&'static str, String) {
    match origin {
        Origin::Dev => ("development", "a development folder (GEAR_ADDONS)".into()),
        Origin::Bundled => ("bundled", "shipped with the program".into()),
        Origin::File { file, .. } => ("file", format!("installed from the file {file}")),
        Origin::Index { index, official: true, .. } => ("index", format!("installed from the index {index}, which marks it official")),
        Origin::Index { index, .. } => ("index", format!("installed from the index {index}")),
        Origin::Unknown => ("unknown", "copied into the add-ons folder by hand".into()),
    }
}

/// One add-on, as a list shows it.
#[derive(Clone, Debug)]
pub struct Row {
    pub addon: Installed,
    /// The kinds it has for Gear Comp, hosted or not.
    pub kinds: Vec<Kind>,
    /// The slots it gives that Gear Comp uses ([`used_slots`]).
    pub slots: Vec<String>,
    pub state: State,
    /// False for an add-on of a development folder or shipped with the program: the per-user
    /// folder is the only place add-ons are removed from.
    pub removable: bool,
}

/// The add-ons on disk (`disk`: a fresh scan) against the session's (`session`: the scan made
/// at start), one row per add-on, sorted by id.
pub fn rows_of(disk: &Scan, session: &Scan, app: &App, user_root: Option<&Path>) -> Vec<Row> {
    disk.addons
        .iter()
        .map(|a| {
            let kinds = a.kinds(app);
            let slots = used_slots(&a.manifest, app);
            let used = session.get(a.id()).filter(|s| s.usable() && s.dir == a.dir && s.version() == a.version());
            let state = if let Some(p) = a.problems.iter().find(|p| p.blocks()) {
                State::Blocked(p.clone())
            } else if !kinds.iter().any(|k| uses(k, &slots)) {
                State::NothingHere
            } else {
                match (a.enabled, used.is_some()) {
                    (true, true) => State::InUse,
                    (true, false) => State::AtNextStart,
                    (false, true) => State::OffAtNextStart,
                    (false, false) => State::Off,
                }
            };
            Row { addon: a.clone(), kinds, slots, state, removable: user_root.is_some_and(|u| a.dir.starts_with(u)) }
        })
        .collect()
}

/// What a list of add-ons shows: every add-on on disk now, and the folders that hold an
/// `addon.toml` that could not be read.
pub struct Report {
    pub rows: Vec<Row>,
    pub skipped: Vec<(PathBuf, String)>,
}

/// Reads the add-ons' places again and compares with the session. When add-ons are left out
/// ([`left_out`]) the list is empty, as the session's is.
pub fn report() -> Report {
    if left_out() {
        return Report { rows: Vec::new(), skipped: Vec::new() };
    }
    let store = store();
    let disk = store.scan();
    Report { rows: rows_of(&disk, &session().scan, app(), store.roots.user.as_deref()), skipped: disk.skipped }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gear_addon::Roots;

    fn folder(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("adam_addons_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn write(path: &Path, text: &str) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }

    fn lib_name() -> String {
        format!("bin/reader.{}", adam_core::platform::library_extension())
    }

    /// An add-on folder `<root>/<id>` with a format library for this system, an OpenFX bundle
    /// and a script folder; `extra`: lines added to the manifest before the entries.
    fn addon(root: &Path, id: &str, version: &str, extra: &str) -> PathBuf {
        let dir = root.join(id);
        let key = gear_addon::Platform::current().unwrap().key();
        let lib = lib_name();
        write(&dir.join(&lib), "not a real library");
        write(&dir.join("ofx/Blur.ofx.bundle/Contents/Info.plist"), "");
        write(&dir.join("scripts/startup.py"), "");
        write(
            &dir.join("addon.toml"),
            &format!(
                "manifest = 1\n[addon]\nid = \"{id}\"\nname = \"Test\"\nversion = \"{version}\"\npublisher = \"Test\"\nlicense = \"MIT\"\ncategory = \"image\"\n{extra}\n\
                 [[provides]]\nkind = \"format\"\n[provides.files]\n{key} = \"{lib}\"\n\
                 [[provides]]\nkind = \"ofx\"\npath = \"ofx/Blur.ofx.bundle\"\n\
                 [[provides]]\nkind = \"scripts\"\npath = \"scripts\"\n\
                 [[provides]]\nkind = \"data\"\nslot = \"workflows\"\npath = \"scripts\"\n"
            ),
        );
        dir
    }

    fn test_app() -> App {
        App::new(APP_ID, "0.3.0", PathBuf::from("nowhere")).unwrap()
    }

    fn store_of(dev: &Path, user: &Path) -> Store {
        Store::with_roots(test_app(), Roots { dev: vec![dev.to_path_buf()], bundled: None, user: Some(user.to_path_buf()) })
    }

    /// Each hosted kind gets its path; the kinds not hosted are listed and give nothing.
    #[test]
    fn each_kind_gives_its_path() {
        let (dev, user) = (folder("kinds_dev"), folder("kinds_user"));
        let dir = addon(&dev, "test.all", "1.0.0", "");
        let store = store_of(&dev, &user);
        let scan = store.scan();
        let app = test_app();
        assert_eq!(format_libraries_of(&scan, &app), vec![Library { path: dir.join("bin").join(format!("reader.{}", adam_core::platform::library_extension())), addon: "test.all".into() }]);
        // the folder that holds the bundle, which is what the plug-in scan walks
        assert_eq!(ofx_dirs_of(&scan, &app), vec![dir.join("ofx")]);
        assert_eq!(script_dirs_of(&scan, &app), vec![dir.join("scripts")]);
        let rows = rows_of(&scan, &scan, &app, Some(&user));
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].state, State::InUse);
        assert_eq!(rows[0].kinds, vec![Kind::Format, Kind::Ofx, Kind::Scripts, Kind::Data]);
        // a development folder's add-on is not removed from the window
        assert!(!rows[0].removable);
    }

    /// Switched off: nothing is given, and the list says so; switched off after the start, the
    /// session still uses it until the next one.
    #[test]
    fn a_switched_off_addon_gives_nothing() {
        let (dev, user) = (folder("off_dev"), folder("off_user"));
        addon(&dev, "test.off", "1.0.0", "");
        let store = store_of(&dev, &user);
        let app = test_app();
        let at_start = store.scan();
        store.set_enabled("test.off", false).unwrap();
        let now = store.scan();
        assert!(format_libraries_of(&now, &app).is_empty());
        assert!(ofx_dirs_of(&now, &app).is_empty());
        assert!(script_dirs_of(&now, &app).is_empty());
        assert_eq!(rows_of(&now, &at_start, &app, Some(&user))[0].state, State::OffAtNextStart);
        assert_eq!(rows_of(&now, &now, &app, Some(&user))[0].state, State::Off);
        // and back on: used at the next start, since this session read it switched off
        store.set_enabled("test.off", true).unwrap();
        assert_eq!(rows_of(&store.scan(), &now, &app, Some(&user))[0].state, State::AtNextStart);
    }

    /// An add-on that needs a later Gear Comp gives nothing and its reason is kept.
    #[test]
    fn an_addon_for_a_later_version_gives_nothing() {
        let (dev, user) = (folder("later_dev"), folder("later_user"));
        addon(&dev, "test.later", "1.0.0", "[requires]\ngear-comp = \"9.0.0\"");
        let scan = store_of(&dev, &user).scan();
        let app = test_app();
        assert!(format_libraries_of(&scan, &app).is_empty());
        let rows = rows_of(&scan, &scan, &app, Some(&user));
        assert!(matches!(&rows[0].state, State::Blocked(Problem::NeedsNewerApp { needs }) if needs.to_string() == "9.0.0"), "{:?}", rows[0].state);
    }

    /// An add-on with nothing of a kind Gear Comp hosts is listed as such, and a broken folder
    /// is reported with its reason without hiding the others.
    #[test]
    fn nothing_here_and_a_broken_folder() {
        let (dev, user) = (folder("other_dev"), folder("other_user"));
        write(
            &dev.join("test.data/addon.toml"),
            "manifest = 1\n[addon]\nid = \"test.data\"\nname = \"Data\"\nversion = \"1.0.0\"\npublisher = \"Test\"\nlicense = \"MIT\"\ncategory = \"image\"\n[[provides]]\nkind = \"data\"\nslot = \"workflows\"\npath = \"w\"\n",
        );
        std::fs::create_dir_all(dev.join("test.data/w")).unwrap();
        write(&dev.join("broken/addon.toml"), "this is not a manifest");
        let scan = store_of(&dev, &user).scan();
        let app = test_app();
        let rows = rows_of(&scan, &scan, &app, Some(&user));
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].state, State::NothingHere);
        assert_eq!(scan.skipped.len(), 1);
        assert!(scan.skipped[0].0.ends_with("broken"));
    }

    /// An installed package is removable, and is used at the next start.
    #[test]
    fn an_installed_package_waits_for_the_next_start() {
        let (dev, user, out) = (folder("inst_dev"), folder("inst_user"), folder("inst_out"));
        let src = addon(&out, "test.pack", "1.2.0", "");
        let store = store_of(&dev, &user);
        let at_start = store.scan();
        let packed = gear_addon::pack(&src, Some(&out)).unwrap();
        let verified = gear_addon::verify(&packed.file, &gear_addon::Limits::default()).unwrap();
        assert_eq!(verified.manifest.addon.id, "test.pack");
        store.install_file(&packed.file).unwrap();
        let rows = rows_of(&store.scan(), &at_start, &test_app(), Some(&user));
        assert_eq!(rows[0].state, State::AtNextStart);
        assert!(rows[0].removable);
        assert!(matches!(rows[0].addon.origin, Origin::File { .. }));
        store.remove("test.pack").unwrap();
        assert!(store.scan().addons.is_empty());
    }

    /// A package changed after it was packed (one byte past the gzip header) is refused, and
    /// nothing of it is installed: the window's Install from a file goes through install_file.
    #[test]
    fn a_package_changed_after_packing_is_not_installed() {
        let (dev, user, out) = (folder("altered_dev"), folder("altered_user"), folder("altered_out"));
        let src = addon(&out, "test.altered", "1.0.0", "");
        let noise: Vec<u8> = (0..200_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
        std::fs::write(src.join("bin").join("data.bin"), &noise).unwrap();
        let packed = gear_addon::pack(&src, Some(&out)).unwrap();
        let good = std::fs::read(&packed.file).unwrap();
        let store = store_of(&dev, &user);
        let altered = out.join("altered.gearaddon");
        for at in (10..good.len()).step_by((good.len() / 41).max(1)).chain([good.len() / 2, good.len() - 1]) {
            let mut bytes = good.clone();
            bytes[at] ^= 0xFF;
            std::fs::write(&altered, &bytes).unwrap();
            assert!(store.install_file(&altered).is_err(), "byte {at} of {} changed: installed", good.len());
            assert!(store.scan().addons.is_empty(), "byte {at}: nothing of it stays installed");
        }
        store.install_file(&packed.file).unwrap();
        assert_eq!(store.scan().addons.len(), 1, "the package as packed installs");
    }

    /// A helper program is used for the slots Gear Comp knows (the AI models), one program per
    /// slot; a helper for any other slot is listed and not used.
    #[test]
    fn a_helper_program_is_used_for_the_slots_gear_comp_knows() {
        let (dev, user) = (folder("helper_dev"), folder("helper_user"));
        let key = gear_addon::Platform::current().unwrap().key();
        let manifest = |id: &str, slots: &[&str]| {
            let mut m = format!("manifest = 1
[addon]
id = \"{id}\"
name = \"Helper\"
version = \"1.0.0\"
publisher = \"Test\"
license = \"MIT\"
category = \"ai\"
");
            for s in slots {
                m += &format!("[[provides]]
kind = \"helper\"
slot = \"{s}\"
[provides.files]
{key} = \"bin/program\"
");
            }
            m
        };
        write(&dev.join("test.ai/addon.toml"), &manifest("test.ai", &["matte.model", "tracker.guide", "something.else"]));
        write(&dev.join("test.ai/bin/program"), "not a real program");
        // a second add-on for a slot already given, and one more slot of its own
        write(&dev.join("test.ai2/addon.toml"), &manifest("test.ai2", &["matte.model", "crypto.model"]));
        write(&dev.join("test.ai2/bin/program"), "not a real program");
        write(&dev.join("test.other/addon.toml"), &manifest("test.other", &["something.else"]));
        write(&dev.join("test.other/bin/program"), "not a real program");
        let scan = store_of(&dev, &user).scan();
        let app = test_app();
        let got: Vec<(String, String)> = helpers_of(&scan, &app).into_iter().map(|h| (h.slot, h.addon)).collect();
        assert_eq!(got, vec![("matte.model".to_string(), "test.ai".to_string()), ("tracker.guide".into(), "test.ai".into()), ("crypto.model".into(), "test.ai2".into())]);
        let rows = rows_of(&scan, &scan, &app, Some(&user));
        let row = |id: &str| rows.iter().find(|r| r.addon.id() == id).unwrap();
        assert_eq!(row("test.ai").state, State::InUse);
        assert_eq!(row("test.ai").slots, vec!["matte.model".to_string(), "tracker.guide".to_string()]);
        assert!(uses(&Kind::Helper, &row("test.ai").slots));
        assert_eq!(row("test.other").state, State::NothingHere);
        assert!(row("test.other").slots.is_empty() && !uses(&Kind::Helper, &row("test.other").slots));
        // switched off: its program is no longer handed out, the other add-on's is
        let store = store_of(&dev, &user);
        store.set_enabled("test.ai", false).unwrap();
        let got: Vec<(String, String)> = helpers_of(&store.scan(), &app).into_iter().map(|h| (h.slot, h.addon)).collect();
        assert_eq!(got, vec![("matte.model".to_string(), "test.ai2".to_string()), ("crypto.model".into(), "test.ai2".into())]);
    }

    /// An add-on that is only files: its toolsets and gizmos are found by their extension, the
    /// other files and slots left out; switched off, it gives none.
    #[test]
    fn toolsets_and_gizmos_are_plain_files_of_an_addon() {
        let (dev, user) = (folder("files_dev"), folder("files_user"));
        let entry = |slot: &str, path: &str| format!("[[provides]]\nkind = \"data\"\nslot = \"{slot}\"\npath = \"{path}\"\n");
        write(
            &dev.join("test.looks/addon.toml"),
            &format!(
                "manifest = 1\n[addon]\nid = \"test.looks\"\nname = \"Looks\"\nversion = \"1.0.0\"\npublisher = \"Test\"\nlicense = \"MIT\"\ncategory = \"presets\"\n{}{}{}",
                entry(TOOLSETS, "toolsets"),
                entry(GIZMOS, "gizmos"),
                entry("other-app.preset", "other")
            ),
        );
        for f in [
            "toolsets/Night.adamnodes",
            "toolsets/Dusk.ADAMNODES",
            "toolsets/Day.gcomptoolset",
            "toolsets/readme.txt",
            "gizmos/Halo.adamgizmo",
            "gizmos/Glow.gcompgizmo",
            "other/x.adamnodes",
        ] {
            write(&dev.join("test.looks").join(f), "x");
        }
        let store = store_of(&dev, &user);
        let (scan, app) = (store.scan(), test_app());
        let names = |scan: &Scan, slot: &str| data_files_of(scan, &app, slot).files.into_iter().map(|f| (f.id, f.addon_name)).collect::<Vec<_>>();
        let of = |id: &str| (format!("test.looks/{id}"), "Looks".to_string());
        assert_eq!(names(&scan, TOOLSETS), vec![of("Day"), of("Dusk"), of("Night")]);
        assert_eq!(names(&scan, GIZMOS), vec![of("Glow"), of("Halo")]);
        assert!(names(&scan, "other-app.preset").is_empty(), "a slot of another application");
        let rows = rows_of(&scan, &scan, &app, Some(&user));
        assert_eq!((rows[0].state.clone(), rows[0].slots.clone()), (State::InUse, vec![TOOLSETS.to_string(), GIZMOS.to_string()]));
        assert!(uses(&Kind::Data, &rows[0].slots) && !uses(&Kind::Helper, &rows[0].slots));
        // it names no source code, and has none to name
        let m = &rows[0].addon.manifest;
        assert!(m.binary_only() && !binary_only(m));
        assert!(plain_files(&[Kind::Data, Kind::Scripts]) && !plain_files(&[Kind::Data, Kind::Program]) && !plain_files(&[]));
        store.set_enabled("test.looks", false).unwrap();
        assert!(names(&store.scan(), TOOLSETS).is_empty());
    }

    /// A test program never reads the computer's add-ons.
    #[test]
    fn the_session_is_empty_in_unit_tests() {
        assert!(session().scan.addons.is_empty());
        assert!(format_libraries().is_empty());
        assert!(helpers().is_empty());
    }
}
