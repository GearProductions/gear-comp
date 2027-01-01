//! Add-ons from end to end, through real folders and a real library: an add-on made around the
//! test format plugin (crate adam-format-testplugin, built here) in a development folder named
//! by `GEAR_ADDONS` gives its library to the format plugins, and a clip is read through it; an
//! add-on whose library is not one is reported with its reason; a folder that is not an add-on
//! is reported and stops nothing. The per-user folder is a temporary one: the computer's own
//! add-ons are never read. No graphics card is used.

use adam_engine::addons::{self, State};
use adam_engine::format_plugins;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

/// The test plugin's library, built in a target folder of its own (the outer build's is locked).
fn build() -> PathBuf {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("adam-format-testplugin").join("Cargo.toml");
    let target = Path::new(env!("CARGO_TARGET_TMPDIR")).join("format-testplugin-good");
    let status = Command::new(env!("CARGO")).args(["build", "--quiet", "--manifest-path"]).arg(&manifest).arg("--target-dir").arg(&target).status();
    assert!(status.expect("cargo runs").success(), "the test plugin builds");
    let lib = target.join("debug").join(adam_core::platform::library_file_name("adam_format_testplugin"));
    assert!(lib.is_file(), "{} built", lib.display());
    lib
}

fn manifest(id: &str, name: &str, library: &str) -> String {
    let key = addons::gear_addon::Platform::current().expect("a platform add-ons know").key();
    format!(
        "manifest = 1\n[addon]\nid = \"{id}\"\nname = \"{name}\"\nversion = \"1.2.0\"\npublisher = \"Test\"\nlicense = \"MIT\"\ncategory = \"image\"\n\
         [[provides]]\nkind = \"format\"\napps = [\"gear-comp\"]\n[provides.files]\n{key} = \"{library}\"\n"
    )
}

struct Setup {
    dev: PathBuf,
    user: PathBuf,
    clips: PathBuf,
    library: String,
}

/// Makes the add-ons and names their folder in `GEAR_ADDONS` before the engine first looks for
/// add-ons (they are read once per process).
fn setup() -> &'static Setup {
    static S: OnceLock<Setup> = OnceLock::new();
    S.get_or_init(|| {
        let built = build();
        let library = built.file_name().unwrap().to_string_lossy().into_owned();
        let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("addons-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (dev, user, clips) = (root.join("dev"), root.join("user"), root.join("clips"));

        // an add-on around the test plugin
        let chart = dev.join("test.chart");
        std::fs::create_dir_all(chart.join("bin")).unwrap();
        std::fs::copy(&built, chart.join("bin").join(&library)).unwrap();
        std::fs::write(chart.join("addon.toml"), manifest("test.chart", "Test chart reader", &format!("bin/{library}"))).unwrap();
        // an add-on whose library is a text file
        let torn = dev.join("test.torn");
        std::fs::create_dir_all(torn.join("bin")).unwrap();
        std::fs::write(torn.join("bin").join(&library), b"not a library").unwrap();
        std::fs::write(torn.join("addon.toml"), manifest("test.torn", "Torn", &format!("bin/{library}"))).unwrap();
        // a folder that is not an add-on
        std::fs::create_dir_all(dev.join("stray")).unwrap();
        std::fs::write(dev.join("stray").join("addon.toml"), "not a manifest").unwrap();

        std::fs::create_dir_all(&clips).unwrap();
        std::fs::write(clips.join("chart.tchart"), b"x").unwrap();
        std::fs::create_dir_all(&user).unwrap();

        // this test is about add-ons: they are read here, from these folders only
        std::env::set_var(addons::NONE_ENV, "0");
        std::env::set_var(addons::gear_addon::DEV_VARIABLE, &dev);
        for var in ["LOCALAPPDATA", "XDG_DATA_HOME", "HOME"] {
            std::env::set_var(var, &user);
        }
        std::env::remove_var(format_plugins::ENV);
        Setup { dev, user, clips, library }
    })
}

#[test]
fn an_addons_library_reads_a_clip() {
    let s = setup();
    let loaded = format_plugins::loaded();
    assert_eq!(loaded.len(), 1, "{:?}", loaded.iter().map(|l| &l.path).collect::<Vec<_>>());
    assert_eq!(loaded[0].name, "Test chart");
    assert_eq!(loaded[0].addon.as_deref(), Some("test.chart"));
    assert!(loaded[0].path.starts_with(s.dev.join("test.chart")), "{}", loaded[0].path.display());

    let path = s.clips.join("chart.tchart").to_string_lossy().replace('\\', "/");
    assert!(adam_engine::is_kit_clip(&path));
    let (format, frames, _, w, h) = adam_engine::clip_summary(&path).unwrap();
    assert_eq!((format.as_str(), frames, w, h), ("Test chart, mosaic", 5, 60, 44));
    let mut clip = adam_engine::KitClip::open(Path::new(&path)).unwrap();
    let (w, h, rgba) = clip.frame(1).unwrap();
    assert_eq!((w, h, rgba.len()), (60, 44, 60 * 44 * 4));
    assert!(rgba.iter().all(|v| v.is_finite()) && rgba[3] == 1.0);
}

#[test]
fn a_library_that_is_not_one_is_reported_with_its_addon() {
    let s = setup();
    let skipped = format_plugins::failed();
    assert_eq!(skipped.len(), 1, "{skipped:?}");
    assert_eq!(skipped[0].0, s.dev.join("test.torn").join("bin").join(&s.library));
    assert!(!skipped[0].1.is_empty());
    assert_eq!(addons::owner(&skipped[0].0).map(|a| a.id()), Some("test.torn"));
    // the libraries of add-ons are not places of their own: those stay the folder and the variable
    assert!(format_plugins::status().places.iter().all(|p| !p.starts_with(&s.dev)));
}

#[test]
fn the_list_says_what_is_in_use_and_what_was_skipped() {
    let s = setup();
    let report = addons::report();
    let ids: Vec<&str> = report.rows.iter().map(|r| r.addon.id()).collect();
    assert_eq!(ids, ["test.chart", "test.torn"]);
    assert!(report.rows.iter().all(|r| r.state == State::InUse && !r.removable), "{:?}", report.rows.iter().map(|r| &r.state).collect::<Vec<_>>());
    // they name no source code: binary only
    assert!(report.rows.iter().all(|r| r.addon.origin == addons::gear_addon::Origin::Dev && r.addon.binary_only()));
    assert_eq!(report.skipped.len(), 1);
    assert!(report.skipped[0].0.ends_with("stray"), "{:?}", report.skipped);

    // switched off in the window: still in use by this session, off at the next start
    let store = addons::store();
    assert_eq!(store.roots.user.as_deref().map(|u| u.starts_with(&s.user)), Some(true), "{:?}", store.roots.user);
    store.set_enabled("test.torn", false).unwrap();
    let after = addons::report();
    assert_eq!(after.rows[1].state, State::OffAtNextStart);
    store.set_enabled("test.torn", true).unwrap();
    assert_eq!(addons::report().rows[1].state, State::InUse);
}
