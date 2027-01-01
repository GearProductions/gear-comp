//! Invariants of the Matte node's model:
//! - a refused name or path touches neither the disk nor the network (no folder to look in);
//! - a model is never loaded outside `models/matte` beside the program or in the data folder,
//!   whatever the name given;
//! - a name shipped by Gear Comp (`base_plus`, `small`) is never refused.
//!
//! Protected: if one of these tests fails, fix the code, not the test.

use std::path::{Path, PathBuf};

/// The files of a whole Matte model, as `tools/matte/export_onnx.py` writes them.
const MODEL_FILES: [&str; 6] = ["encoder.onnx", "decoder.onnx", "mem_attn.onnx", "mem_enc.onnx", "ptr_pos.onnx", "consts.bin"];

/// An empty folder of its own for one test.
fn fresh_dir(test: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("adam_matte_invariants_{test}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A whole model written into `dir`.
fn plant_model(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    for f in MODEL_FILES {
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

    let dirs = adam_matte::model_dirs(r"\\host\share\m", &data);

    // nothing to check, so no connection to the machine
    assert!(dirs.is_empty(), "{dirs:?}");
}

#[test]
fn a_slash_network_path_gives_no_folder_to_look_in() {
    let data = fresh_dir("slash_network");

    let dirs = adam_matte::model_dirs("//host/share/m", &data);

    // nothing to check, so no connection to the machine
    assert!(dirs.is_empty(), "{dirs:?}");
}

#[test]
fn a_model_at_an_absolute_local_path_is_never_loaded() {
    let data = fresh_dir("absolute_data");
    let elsewhere = fresh_dir("absolute_elsewhere").join("m");
    plant_model(&elsewhere);

    let found = adam_matte::find_model(elsewhere.to_str().unwrap(), &data);
    let dirs = adam_matte::model_dirs(elsewhere.to_str().unwrap(), &data);

    // the whole model there is not found
    assert_eq!(found, None);
    // and its folder is not even looked at
    assert!(dirs.is_empty(), "{dirs:?}");
}

#[test]
fn a_name_climbing_out_of_the_models_folder_is_never_loaded() {
    let data = fresh_dir("climbing");
    // the models folder exists, as on an installed workstation
    std::fs::create_dir_all(data.join("models/matte")).unwrap();
    // where data/models/matte/../../evil leads
    plant_model(&data.join("evil"));

    let found = adam_matte::find_model("../../evil", &data);
    let dirs = adam_matte::model_dirs("../../evil", &data);

    // the whole model it reaches is not found
    assert_eq!(found, None);
    // and no folder is looked at
    assert!(dirs.is_empty(), "{dirs:?}");
}

#[test]
fn a_name_climbing_back_from_a_known_model_is_never_loaded() {
    let data = fresh_dir("climbing_from_small");
    // small installed, as on a workstation
    std::fs::create_dir_all(data.join("models/matte/small")).unwrap();
    // where data/models/matte/small/../.. leads
    plant_model(&data.join("models"));

    let found = adam_matte::find_model("small/../..", &data);
    let dirs = adam_matte::model_dirs("small/../..", &data);

    // the whole model it reaches is not found
    assert_eq!(found, None);
    // and no folder is looked at
    assert!(dirs.is_empty(), "{dirs:?}");
}

#[test]
fn an_unknown_name_is_never_loaded_even_with_its_folder_in_place() {
    let data = fresh_dir("unknown");
    plant_model(&data.join("models/matte/large"));

    let found = adam_matte::find_model("large", &data);
    let dirs = adam_matte::model_dirs("large", &data);

    // a folder under models/matte is not enough: the name is not in the list
    assert_eq!(found, None);
    // and no folder is looked at
    assert!(dirs.is_empty(), "{dirs:?}");
}

#[test]
fn a_known_name_in_another_case_is_never_loaded() {
    let data = fresh_dir("other_case");
    plant_model(&data.join("models/matte/Small"));

    let found = adam_matte::find_model("Small", &data);
    let dirs = adam_matte::model_dirs("Small", &data);

    // the list's spelling only
    assert_eq!(found, None);
    // and no folder is looked at
    assert!(dirs.is_empty(), "{dirs:?}");
}

#[test]
fn an_empty_name_loads_no_model() {
    let data = fresh_dir("empty");
    // the models folder itself holding a whole model
    plant_model(&data.join("models/matte"));

    let found = adam_matte::find_model("", &data);
    let dirs = adam_matte::model_dirs("", &data);

    // no model for an empty name
    assert_eq!(found, None);
    // and no folder is looked at
    assert!(dirs.is_empty(), "{dirs:?}");
}

#[test]
fn small_is_looked_for_beside_the_program_then_in_the_data_folder() {
    let data = fresh_dir("small_dirs");

    let dirs = adam_matte::model_dirs("small", &data);

    // its two folders, the program's first
    assert_eq!(dirs, vec![program_dir().join("models/matte/small"), data.join("models/matte/small")]);
}

#[test]
fn base_plus_is_looked_for_beside_the_program_then_in_the_data_folder() {
    let data = fresh_dir("base_plus_dirs");

    let dirs = adam_matte::model_dirs("base_plus", &data);

    // its two folders, the program's first
    assert_eq!(dirs, vec![program_dir().join("models/matte/base_plus"), data.join("models/matte/base_plus")]);
}

#[test]
fn small_installed_in_the_data_folder_is_found() {
    let data = fresh_dir("small_found");
    let dir = data.join("models/matte/small");
    plant_model(&dir);

    let found = adam_matte::find_model("small", &data);

    // the shipped name is never refused
    assert_eq!(found, Some(dir));
}

#[test]
fn base_plus_installed_in_the_data_folder_is_found() {
    let data = fresh_dir("base_plus_found");
    let dir = data.join("models/matte/base_plus");
    plant_model(&dir);

    let found = adam_matte::find_model("base_plus", &data);

    // the shipped name is never refused
    assert_eq!(found, Some(dir));
}
