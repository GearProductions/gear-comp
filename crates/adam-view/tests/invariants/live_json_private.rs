//! Invariants of `live.json` (port and key of the agents' bridge) and `assistant.json` (the
//! assistant provider's API key):
//! - never leave `live.json` or `assistant.json` readable by another account (Linux and macOS):
//!   written, they give no right to the group or to others, and an old one left readable by all
//!   is closed off as soon as Gear Comp starts;
//! - never write or read `live.json` or `assistant.json` in the system's temporary folder: without
//!   a home folder, none is written there, and one planted there by another account is read
//!   neither by the relay and `--call` nor by the Python package;
//! - never change their contents, nor keep the agents from connecting when a home folder exists:
//!   what the window writes is what the relay, the Python package and the next launch read back.
//!
//! This file is compiled into the library tests by
//! `src/cli_assistant.rs` (`mod invariants_private`). Each test runs again in a child process of
//! this test program with an environment of its own (a fresh home folder or none, a fresh
//! temporary folder): the tests of this process run in parallel and keep theirs, and the user's
//! real `live.json` and `assistant.json` are never touched. The real functions, real files, real
//! rights read back from the disk. The launch of the real gear-comp program (an old, readable
//! `assistant.json` closed off as soon as Gear Comp starts) is tested in `gear-comp/tests/invariants.rs`, which can
//! start it through `CARGO_BIN_EXE_gear-comp`.
//!
//! Protected: if one of these tests fails, fix the code, not the test.

use super::{relay_target, write_live};
use crate::assistant::AssistantPrefs;
use serde_json::json;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Set in the child process a test runs itself in.
const CHILD: &str = "GEAR_COMP_INVARIANTS_LIVE_JSON_CHILD";

/// Whether this run is the child process of a test, in the environment the test gave it.
fn is_child() -> bool {
    std::env::var_os(CHILD).is_some()
}

/// An empty folder of its own for one test.
fn fresh_dir(test: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("adam_view_live_json_{test}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Runs the test `test` of this file again, in a child process whose temporary folder is `tmp`
/// and whose home folder is `home` (none: no home folder at all), without `XDG_DATA_HOME` nor the
/// relay's variables. Whether it ran and passed, and what it wrote.
fn run_child(test: &str, tmp: &Path, home: Option<&Path>) -> (bool, String) {
    let name = format!("{}::{test}", module_path!().split_once("::").unwrap().1);
    let mut c = Command::new(std::env::current_exe().unwrap());
    c.args(["--exact", &name, "--nocapture", "--test-threads=1"])
        .env(CHILD, "1")
        .env("TMPDIR", tmp)
        .env_remove("XDG_DATA_HOME")
        .env_remove("GEAR_COMP_RELAY_PORT")
        .env_remove("GEAR_COMP_RELAY_TOKEN");
    match home {
        Some(h) => c.env("HOME", h),
        None => c.env_remove("HOME"),
    };
    let out = c.output().unwrap();
    let text = format!("{}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    (out.status.success() && text.contains("1 passed"), text)
}

/// Whether a file named `name` is anywhere under `dir`.
#[cfg(unix)]
fn holds_file(dir: &Path, name: &str) -> bool {
    std::fs::read_dir(dir).into_iter().flatten().flatten().any(|e| {
        let p = e.path();
        if p.is_dir() {
            holds_file(&p, name)
        } else {
            p.file_name().is_some_and(|n| n == name)
        }
    })
}

/// The rights `path` gives to its group and to the other accounts (0 when none).
#[cfg(unix)]
fn others_rights(path: &Path) -> u32 {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(path).unwrap().permissions().mode() & 0o077
}

/// Where the real `gear_comp` Python package sends its calls, asked in a Python process of this same
/// environment: whether it ran, and what it printed (`<port> <token>`, or why it is not connected).
#[cfg(unix)]
fn python_connection() -> (bool, String) {
    let package = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python");
    let script = "import sys\nsys.path.insert(0, sys.argv[1])\nfrom gear_comp import _bridge\ntry:\n    c = _bridge.connection()\n    print(c['port'], c['token'])\nexcept _bridge.NotConnected as e:\n    print('not connected:', e)\n";
    let out = Command::new("python3").arg("-c").arg(script).arg(&package).output().unwrap();
    (out.status.success(), format!("{}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
}

/// Settings holding a key, as a user who chose a provider saves them.
fn settings_with_a_key() -> AssistantPrefs {
    AssistantPrefs { provider: "anthropic".into(), api_key: "sk-ant-secret-key".into(), python: true, live: true, ..AssistantPrefs::default() }
}

// Linux and macOS only: on Windows the fallback temporary folder is the user's own, and nothing changes there
#[cfg(unix)]
#[test]
fn without_a_home_folder_live_json_is_never_written_in_the_temporary_folder() {
    if is_child() {
        write_live(49152, "token-of-this-session");
        return;
    }
    let tmp = fresh_dir("no_home_write_live");

    let (passed, out) = run_child("without_a_home_folder_live_json_is_never_written_in_the_temporary_folder", &tmp, None);

    // the window's writing of live.json ran to its end
    assert!(passed, "{out}");
    // and left no live.json in the temporary folder, where every account can reach it
    assert!(!holds_file(&tmp, "live.json"), "{tmp:?}");
    // nothing of the test is left in the temporary folder
    let _ = std::fs::remove_dir_all(&tmp);
}

// Linux and macOS only: on Windows the fallback temporary folder is the user's own, and nothing changes there
#[cfg(unix)]
#[test]
fn without_a_home_folder_assistant_json_is_never_written_in_the_temporary_folder() {
    if is_child() {
        settings_with_a_key().save();
        return;
    }
    let tmp = fresh_dir("no_home_save_prefs");

    let (passed, out) = run_child("without_a_home_folder_assistant_json_is_never_written_in_the_temporary_folder", &tmp, None);

    // the saving of the settings ran to its end
    assert!(passed, "{out}");
    // and left no assistant.json, with its key, in the temporary folder
    assert!(!holds_file(&tmp, "assistant.json"), "{tmp:?}");
    // nothing of the test is left in the temporary folder
    let _ = std::fs::remove_dir_all(&tmp);
}

// Linux and macOS only: on Windows the fallback temporary folder is the user's own, and nothing changes there
#[cfg(unix)]
#[test]
fn without_a_home_folder_a_live_json_planted_in_the_temporary_folder_is_never_read() {
    if is_child() {
        // another account's live.json, where the data folder falls back without a home folder
        let fallback = adam_core::platform::data_dir();
        std::fs::create_dir_all(&fallback).unwrap();
        let planted = json!({"port": 49152, "token": "planted-by-another-account", "pid": std::process::id()});
        std::fs::write(fallback.join("live.json"), planted.to_string()).unwrap();

        let (_, token) = relay_target();

        // the relay and --call are not sent to the other account's bridge
        assert_ne!(token, "planted-by-another-account");
        return;
    }
    let tmp = fresh_dir("no_home_read_live");

    let (passed, out) = run_child("without_a_home_folder_a_live_json_planted_in_the_temporary_folder_is_never_read", &tmp, None);

    // the planted live.json was not followed
    assert!(passed, "{out}");
    // nothing of the test is left in the temporary folder
    let _ = std::fs::remove_dir_all(&tmp);
}

#[cfg(unix)]
#[test]
fn without_a_home_folder_the_python_package_never_reads_a_live_json_planted_in_the_temporary_folder() {
    if is_child() {
        // another account's live.json, where the data folder falls back without a home folder
        let fallback = adam_core::platform::data_dir();
        std::fs::create_dir_all(&fallback).unwrap();
        let planted = json!({"port": 49152, "token": "planted-by-another-account", "pid": std::process::id()});
        std::fs::write(fallback.join("live.json"), planted.to_string()).unwrap();

        let (ran, said) = python_connection();

        // the package ran and looked for Gear Comp
        assert!(ran, "{said}");
        // the Python scripts are not sent to the other account's bridge
        assert!(!said.contains("planted-by-another-account"), "{said}");
        return;
    }
    let tmp = fresh_dir("no_home_python");

    let (passed, out) = run_child("without_a_home_folder_the_python_package_never_reads_a_live_json_planted_in_the_temporary_folder", &tmp, None);

    // the planted live.json was not followed
    assert!(passed, "{out}");
    // nothing of the test is left in the temporary folder
    let _ = std::fs::remove_dir_all(&tmp);
}

// Linux and macOS only: on Windows the fallback temporary folder is the user's own, and nothing changes there
#[cfg(unix)]
#[test]
fn without_a_home_folder_an_assistant_json_planted_in_the_temporary_folder_is_never_read() {
    if is_child() {
        // another account's assistant.json letting agents run Python, where the data folder falls back
        let fallback = adam_core::platform::data_dir();
        std::fs::create_dir_all(&fallback).unwrap();
        std::fs::write(fallback.join("assistant.json"), serde_json::to_string(&settings_with_a_key()).unwrap()).unwrap();

        let loaded = AssistantPrefs::load();

        // the settings stay the defaults (Python refused to agents)
        assert_eq!(loaded, AssistantPrefs::default());
        return;
    }
    let tmp = fresh_dir("no_home_read_prefs");

    let (passed, out) = run_child("without_a_home_folder_an_assistant_json_planted_in_the_temporary_folder_is_never_read", &tmp, None);

    // the planted assistant.json was not followed
    assert!(passed, "{out}");
    // nothing of the test is left in the temporary folder
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn with_a_home_folder_the_relay_finds_the_port_and_token_the_window_wrote() {
    if is_child() {
        write_live(49152, "token-of-this-session");

        let target = relay_target();

        // the relay and --call reach the open Gear Comp, with the very port and token written
        assert_eq!(target, (49152, "token-of-this-session".to_string()));
        return;
    }
    let tmp = fresh_dir("home_live_tmp");
    let home = fresh_dir("home_live_home");

    let (passed, out) = run_child("with_a_home_folder_the_relay_finds_the_port_and_token_the_window_wrote", &tmp, Some(&home));

    // the agents connect as before
    assert!(passed, "{out}");
    // nothing of the test is left in the temporary folder
    let _ = std::fs::remove_dir_all(&tmp);
    let _ = std::fs::remove_dir_all(&home);
}

#[cfg(unix)]
#[test]
fn with_a_home_folder_the_python_package_finds_the_port_and_token_the_window_wrote() {
    if is_child() {
        write_live(49152, "token-of-this-session");

        let (ran, said) = python_connection();

        // the package ran and looked for Gear Comp
        assert!(ran, "{said}");
        // it reads live.json as before: the very port and token written
        assert!(said.contains("49152 token-of-this-session"), "{said}");
        return;
    }
    let tmp = fresh_dir("home_python_tmp");
    let home = fresh_dir("home_python_home");

    let (passed, out) = run_child("with_a_home_folder_the_python_package_finds_the_port_and_token_the_window_wrote", &tmp, Some(&home));

    // Python scripts connect as before
    assert!(passed, "{out}");
    // nothing of the test is left in the temporary folder
    let _ = std::fs::remove_dir_all(&tmp);
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn with_a_home_folder_the_saved_assistant_settings_load_back_unchanged() {
    if is_child() {
        let saved = settings_with_a_key();
        saved.save();

        let loaded = AssistantPrefs::load();

        // the next launch reads back the very settings saved, key included
        assert_eq!(loaded, saved);
        return;
    }
    let tmp = fresh_dir("home_prefs_tmp");
    let home = fresh_dir("home_prefs_home");

    let (passed, out) = run_child("with_a_home_folder_the_saved_assistant_settings_load_back_unchanged", &tmp, Some(&home));

    // the settings are kept as before
    assert!(passed, "{out}");
    // nothing of the test is left in the temporary folder
    let _ = std::fs::remove_dir_all(&tmp);
    let _ = std::fs::remove_dir_all(&home);
}

#[cfg(unix)]
#[test]
fn live_json_gives_no_right_to_other_accounts() {
    if is_child() {
        write_live(49152, "token-of-this-session");

        let file = adam_core::platform::data_dir().join("live.json");

        // neither the group nor the other accounts can read or write it
        assert_eq!(others_rights(&file), 0, "{file:?}");
        return;
    }
    let tmp = fresh_dir("rights_live_tmp");
    let home = fresh_dir("rights_live_home");

    let (passed, out) = run_child("live_json_gives_no_right_to_other_accounts", &tmp, Some(&home));

    // the rights were checked in the child, on the file the window wrote
    assert!(passed, "{out}");
    // nothing of the test is left in the temporary folder
    let _ = std::fs::remove_dir_all(&tmp);
    let _ = std::fs::remove_dir_all(&home);
}

#[cfg(unix)]
#[test]
fn assistant_json_gives_no_right_to_other_accounts() {
    if is_child() {
        settings_with_a_key().save();

        let file = adam_core::platform::data_dir().join("assistant.json");

        // neither the group nor the other accounts can read or write it
        assert_eq!(others_rights(&file), 0, "{file:?}");
        return;
    }
    let tmp = fresh_dir("rights_prefs_tmp");
    let home = fresh_dir("rights_prefs_home");

    let (passed, out) = run_child("assistant_json_gives_no_right_to_other_accounts", &tmp, Some(&home));

    // the rights were checked in the child, on the file the settings were saved to
    assert!(passed, "{out}");
    // nothing of the test is left in the temporary folder
    let _ = std::fs::remove_dir_all(&tmp);
    let _ = std::fs::remove_dir_all(&home);
}
