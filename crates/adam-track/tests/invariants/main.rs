//! Invariants of the trackers' learned guide, Tracker and PlanarTracker:
//! - a refused name or path touches neither the disk nor the network (no folder to look in);
//! - a guide is never loaded outside `models/track` beside the program or in the data folder,
//!   whatever the name given;
//! - a name shipped by Gear Comp (`tapnextpp_512`, `tapnextpp_256`) is never refused.
//!
//! Protected: if one of these tests fails, fix the code, not the test.

use std::path::{Path, PathBuf};

/// An empty folder of its own for one test.
fn fresh_dir(test: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("adam_track_invariants_{test}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A whole guide model written into `dir`.
fn plant_model(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    for f in adam_track::FILES {
        std::fs::write(dir.join(f), b"model").unwrap();
    }
}

/// The program's own folder, where shipped models sit.
fn program_dir() -> PathBuf {
    std::env::current_exe().unwrap().parent().unwrap().to_path_buf()
}

#[test]
fn a_backslash_network_path_gives_no_folder_to_look_in() {
    let data = fresh_dir("backslash_network");

    let dirs = adam_track::model_dirs(r"\\host\share\m", &data);

    // nothing to check, so no connection to the machine
    assert!(dirs.is_empty(), "{dirs:?}");
}

#[test]
fn a_slash_network_path_gives_no_folder_to_look_in() {
    let data = fresh_dir("slash_network");

    let dirs = adam_track::model_dirs("//host/share/m", &data);

    // nothing to check, so no connection to the machine
    assert!(dirs.is_empty(), "{dirs:?}");
}

#[test]
fn a_guide_at_an_absolute_local_path_is_never_loaded() {
    let data = fresh_dir("absolute_data");
    let elsewhere = fresh_dir("absolute_elsewhere").join("m");
    plant_model(&elsewhere);

    let found = adam_track::find_model(elsewhere.to_str().unwrap(), &data);
    let dirs = adam_track::model_dirs(elsewhere.to_str().unwrap(), &data);

    // the whole guide there is not found
    assert_eq!(found, None);
    // and its folder is not even looked at
    assert!(dirs.is_empty(), "{dirs:?}");
}

#[test]
fn a_name_climbing_out_of_the_models_folder_is_never_loaded() {
    let data = fresh_dir("climbing");
    // the models folder exists, as on an installed workstation
    std::fs::create_dir_all(data.join("models/track")).unwrap();
    // where data/models/track/.. leads
    plant_model(&data.join("models"));

    let found = adam_track::find_model("..", &data);
    let dirs = adam_track::model_dirs("..", &data);

    // the whole guide it reaches is not found
    assert_eq!(found, None);
    // and no folder is looked at
    assert!(dirs.is_empty(), "{dirs:?}");
}

#[test]
fn a_name_climbing_back_from_a_known_guide_is_never_loaded() {
    let data = fresh_dir("climbing_from_256");
    // tapnextpp_256 installed, as on a workstation
    std::fs::create_dir_all(data.join("models/track/tapnextpp_256")).unwrap();
    // where data/models/track/tapnextpp_256/../.. leads
    plant_model(&data.join("models"));

    let found = adam_track::find_model("tapnextpp_256/../..", &data);
    let dirs = adam_track::model_dirs("tapnextpp_256/../..", &data);

    // the whole guide it reaches is not found
    assert_eq!(found, None);
    // and no folder is looked at
    assert!(dirs.is_empty(), "{dirs:?}");
}

#[test]
fn an_unknown_name_is_never_loaded_even_with_its_folder_in_place() {
    let data = fresh_dir("unknown");
    plant_model(&data.join("models/track/tapnextpp_1024"));

    let found = adam_track::find_model("tapnextpp_1024", &data);
    let dirs = adam_track::model_dirs("tapnextpp_1024", &data);

    // a folder under models/track is not enough: the name is not in the list
    assert_eq!(found, None);
    // and no folder is looked at
    assert!(dirs.is_empty(), "{dirs:?}");
}

#[test]
fn an_empty_name_loads_no_guide() {
    let data = fresh_dir("empty");
    // the models folder itself holding a whole guide
    plant_model(&data.join("models/track"));

    let found = adam_track::find_model("", &data);
    let dirs = adam_track::model_dirs("", &data);

    // no guide for an empty name
    assert_eq!(found, None);
    // and no folder is looked at
    assert!(dirs.is_empty(), "{dirs:?}");
}

#[test]
fn tapnextpp_512_is_looked_for_beside_the_program_then_in_the_data_folder() {
    let data = fresh_dir("512_dirs");

    let dirs = adam_track::model_dirs("tapnextpp_512", &data);

    // its two folders, the program's first
    assert_eq!(dirs, vec![program_dir().join("models/track/tapnextpp_512"), data.join("models/track/tapnextpp_512")]);
}

#[test]
fn tapnextpp_256_is_looked_for_beside_the_program_then_in_the_data_folder() {
    let data = fresh_dir("256_dirs");

    let dirs = adam_track::model_dirs("tapnextpp_256", &data);

    // its two folders, the program's first
    assert_eq!(dirs, vec![program_dir().join("models/track/tapnextpp_256"), data.join("models/track/tapnextpp_256")]);
}

#[test]
fn tapnextpp_512_installed_in_the_data_folder_is_found() {
    let data = fresh_dir("512_found");
    let dir = data.join("models/track/tapnextpp_512");
    plant_model(&dir);

    let found = adam_track::find_model("tapnextpp_512", &data);

    // the shipped name is never refused
    assert_eq!(found, Some(dir));
}

#[test]
fn tapnextpp_256_installed_in_the_data_folder_is_found() {
    let data = fresh_dir("256_found");
    let dir = data.join("models/track/tapnextpp_256");
    plant_model(&dir);

    let found = adam_track::find_model("tapnextpp_256", &data);

    // the shipped name is never refused
    assert_eq!(found, Some(dir));
}
