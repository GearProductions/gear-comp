use serde_json::Value;
use std::process::Command;

#[test]
fn build_info_is_one_json_object() {
    let out = Command::new(env!("CARGO_BIN_EXE_gear-comp")).arg("--build-info").output().unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert!(out.stderr.is_empty());
    let info: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(info.as_object().unwrap().len(), 4);
    assert_eq!(info["name"], "gear-comp");
    assert_eq!(info["version"], env!("CARGO_PKG_VERSION"));
    let commit = info["commit"].as_str().unwrap();
    if commit == "unknown" {
        assert_eq!(info["modified"], "unknown");
    } else {
        assert_eq!(commit.len(), 40);
        assert!(commit.bytes().all(|b| b.is_ascii_hexdigit()));
        assert!(info["modified"].is_boolean());
    }
}

#[test]
fn build_info_must_be_used_alone() {
    for args in [["--build-info", "--json"], ["--help", "--build-info"], ["--build-info", "--build-info"]] {
        let out = Command::new(env!("CARGO_BIN_EXE_gear-comp")).args(args).output().unwrap();
        assert_eq!(out.status.code(), Some(2));
        assert!(out.stdout.is_empty());
        assert_eq!(String::from_utf8(out.stderr).unwrap().trim(), "Use --build-info on its own.");
    }
}
