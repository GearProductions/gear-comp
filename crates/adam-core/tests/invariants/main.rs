//! Invariants of the files Gear Comp keeps secret, `live.json` (port and key of the agents' bridge)
//! and `assistant.json` (the assistant provider's API key), written through `adam_core::platform`:
//! - never leave `live.json` or `assistant.json` readable by another account, even an instant
//!   (Linux and macOS): a private file and its folder give no right to the group or to others;
//! - never write or read `live.json` or `assistant.json` in the system's temporary folder: without
//!   a home folder, the data folder is known as the temporary fallback (the callers then use none);
//! - never change the contents of `live.json` or `assistant.json`, nor keep the agents from
//!   connecting when a home folder exists: a private file holds exactly what was written, and with
//!   a home folder the data folder is not the temporary fallback.
//!
//! Real files in a folder of their own per test, real rights read back from the disk. Without a
//! home folder: this test program run again as a child process, with `HOME` and `XDG_DATA_HOME`
//! removed from its environment only (the tests of this process run in parallel and keep theirs).
//!
//! Protected: if one of these tests fails, fix the code, not the test.

use adam_core::platform::{data_dir_is_temp, make_private_dir, write_private};
use std::path::PathBuf;

/// An empty folder of its own for one test.
fn fresh_dir(test: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("adam_core_invariants_{test}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The rights `path` gives to its group and to the other accounts (0 when none).
#[cfg(unix)]
fn others_rights(path: &std::path::Path) -> u32 {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(path).unwrap().permissions().mode() & 0o077
}

/// Sets the rights of `path`, as a previous version or the default rights left them.
#[cfg(unix)]
fn set_mode(path: &std::path::Path, mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
}

#[cfg(unix)]
#[test]
fn a_new_private_file_gives_no_right_to_other_accounts() {
    let dir = fresh_dir("new_file");
    let file = dir.join("live.json");

    write_private(&file, br#"{"port":49152,"token":"secret"}"#).unwrap();

    // neither the group nor the other accounts can read or write it
    assert_eq!(others_rights(&file), 0, "{file:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn an_existing_file_readable_by_all_gives_no_right_to_other_accounts_once_rewritten() {
    let dir = fresh_dir("existing_file");
    let file = dir.join("assistant.json");
    std::fs::write(&file, br#"{"api_key":"old"}"#).unwrap();
    // left readable by every account, as a previous version wrote it
    set_mode(&file, 0o644);

    write_private(&file, br#"{"api_key":"new"}"#).unwrap();

    // neither the group nor the other accounts can read or write it any more
    assert_eq!(others_rights(&file), 0, "{file:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn the_missing_folder_of_a_private_file_gives_no_right_to_other_accounts() {
    let dir = fresh_dir("file_folder");
    let folder = dir.join("adam");
    // the data folder does not exist yet, as on a first launch
    let file = folder.join("live.json");

    write_private(&file, br#"{"port":49152,"token":"secret"}"#).unwrap();

    // the folder made for it is closed to the group and to the other accounts
    assert_eq!(others_rights(&folder), 0, "{folder:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn a_missing_private_folder_gives_no_right_to_other_accounts() {
    let dir = fresh_dir("missing_folder");
    let folder = dir.join("adam");

    make_private_dir(&folder).unwrap();

    // the folder made is closed to the group and to the other accounts
    assert_eq!(others_rights(&folder), 0, "{folder:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn an_existing_folder_open_to_all_gives_no_right_to_other_accounts() {
    let dir = fresh_dir("open_folder");
    let folder = dir.join("adam");
    std::fs::create_dir_all(&folder).unwrap();
    // left open to every account, as the default rights made it before
    set_mode(&folder, 0o755);

    make_private_dir(&folder).unwrap();

    // the folder is now closed to the group and to the other accounts
    assert_eq!(others_rights(&folder), 0, "{folder:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn closing_an_existing_folder_keeps_the_files_inside_as_they_were() {
    let dir = fresh_dir("folder_contents");
    let folder = dir.join("adam");
    std::fs::create_dir_all(&folder).unwrap();
    set_mode(&folder, 0o755);
    // an assistant.json readable by all, with its key, from a previous version
    let file = folder.join("assistant.json");
    let contents = br#"{"api_key":"sk-previous"}"#;
    std::fs::write(&file, contents).unwrap();
    set_mode(&file, 0o644);

    make_private_dir(&folder).unwrap();

    // the file inside still holds what it held
    assert_eq!(std::fs::read(&file).unwrap(), contents);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_private_file_holds_exactly_what_was_written() {
    let dir = fresh_dir("contents");
    let file = dir.join("live.json");
    let contents = br#"{"port":49152,"token":"0123456789abcdef"}"#;

    write_private(&file, contents).unwrap();

    // the readers find the same bytes, nothing added or removed
    assert_eq!(std::fs::read(&file).unwrap(), contents);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_rewritten_private_file_holds_only_the_new_contents() {
    let dir = fresh_dir("rewritten");
    let file = dir.join("assistant.json");
    // a longer file already there
    std::fs::write(&file, br#"{"provider":"anthropic","api_key":"a-much-longer-previous-key"}"#).unwrap();
    let contents = br#"{"api_key":"short"}"#;

    write_private(&file, contents).unwrap();

    // the new contents replace the old ones whole, with nothing of them left at the end
    assert_eq!(std::fs::read(&file).unwrap(), contents);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn with_a_home_folder_the_data_folder_is_not_the_temporary_fallback() {
    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).filter(|h| !h.is_empty());
    // this test process has a home folder, as a user's session does
    assert!(home.is_some(), "the tests need a home folder");

    let temp = data_dir_is_temp();

    // live.json and assistant.json stay in use: agents can connect
    assert!(!temp);
}

/// Set in the child process this test program runs without a home folder.
#[cfg(unix)]
const NO_HOME_CHILD: &str = "GEAR_COMP_INVARIANTS_NO_HOME_CHILD";

#[cfg(unix)]
#[test]
fn without_a_home_folder_the_data_folder_is_known_as_the_temporary_fallback() {
    if std::env::var_os(NO_HOME_CHILD).is_some() {
        // in the child, without HOME nor XDG_DATA_HOME: the data folder falls back to the temporary folder
        assert!(data_dir_is_temp(), "data folder: {:?}", adam_core::platform::data_dir());
        return;
    }

    // this very test, run again in a process of its own without a home folder
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "without_a_home_folder_the_data_folder_is_known_as_the_temporary_fallback", "--nocapture"])
        .env_remove("HOME")
        .env_remove("XDG_DATA_HOME")
        .env(NO_HOME_CHILD, "1")
        .output()
        .unwrap();

    let stdout = String::from_utf8_lossy(&out.stdout);
    // the child ran the test and it passed: live.json and assistant.json are neither read nor written there
    assert!(stdout.contains("1 passed"), "{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
}
