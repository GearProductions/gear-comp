//! Invariants of the Auto Cryptomatte node's model:
//! - a model is never loaded through a network path to a machine that is not trusted, and such a
//!   path is never kept (nothing left that could touch the network);
//! - a legitimate model is never refused: an installed version's name, a local path, a path to a
//!   trusted machine.
//!
//! This file is compiled into the library tests by
//! `src/aicrypto_model.rs` (`mod invariants`). The paths are resolved as on Windows, through the
//! real filter of the Read and Write nodes (`paths::guard_network`).
//!
//! Protected: if one of these tests fails, fix the code, not the test.

use super::{model_ask, ModelAsk};
use adam_engine::paths;

/// The machine a received scene points to.
const UNTRUSTED: &str = "attacker";

/// The studio's NAS, trusted on this workstation.
const TRUSTED: &str = "nas";

/// A scene path as this workstation resolves it, with `trusted` the trusted machines.
fn resolve_on_windows(p: &str, trusted: &[&str]) -> String {
    let trusted: Vec<String> = trusted.iter().map(|h| h.to_string()).collect();
    paths::guard_network(p.to_string(), &trusted, true)
}

#[test]
fn a_backslash_network_path_to_an_untrusted_machine_is_refused() {
    let model = format!(r"\\{UNTRUSTED}\share\m");

    let ask = model_ask(&model, |p| resolve_on_windows(p, &[TRUSTED]));

    // refused, naming the machine for the node's message
    assert_eq!(ask, ModelAsk::Refused { host: UNTRUSTED.to_string() });
}

#[test]
fn a_slash_network_path_to_an_untrusted_machine_is_refused() {
    let model = format!("//{UNTRUSTED}/share/m");

    let ask = model_ask(&model, |p| resolve_on_windows(p, &[TRUSTED]));

    // refused, naming the machine for the node's message
    assert_eq!(ask, ModelAsk::Refused { host: UNTRUSTED.to_string() });
}

#[test]
fn a_refused_path_keeps_nothing_that_could_be_opened() {
    let model = format!(r"\\{UNTRUSTED}\share\m");

    let ask = model_ask(&model, |p| resolve_on_windows(p, &[]));

    // not a path handed to the model's thread
    assert!(!matches!(ask, ModelAsk::Path(_)), "{ask:?}");
    // the share and the folder are gone, only the machine's name is left
    assert!(!format!("{ask:?}").contains("share"), "{ask:?}");
}

#[test]
fn an_empty_model_asks_for_the_newest_installed_version() {
    let model = "";

    let ask = model_ask(model, |p| resolve_on_windows(p, &[]));

    // a name, the empty one: the newest version
    assert_eq!(ask, ModelAsk::Name(model.to_string()));
}

#[test]
fn an_installed_version_name_is_accepted() {
    let model = "sam3_v2";

    let ask = model_ask(model, |p| resolve_on_windows(p, &[]));

    // looked for among the installed versions, as before
    assert_eq!(ask, ModelAsk::Name(model.to_string()));
}

#[test]
fn a_local_windows_path_is_accepted() {
    let model = "D:/models/aicrypto/v3";

    let ask = model_ask(model, |p| resolve_on_windows(p, &[]));

    // the folder, as this workstation opens it
    assert_eq!(ask, ModelAsk::Path(resolve_on_windows(model, &[])));
}

#[test]
fn a_local_linux_path_is_accepted() {
    let model = "/mnt/models/v3";

    let ask = model_ask(model, |p| resolve_on_windows(p, &[]));

    // the folder, as this workstation opens it
    assert_eq!(ask, ModelAsk::Path(resolve_on_windows(model, &[])));
}

#[test]
fn a_network_path_to_a_trusted_machine_is_accepted() {
    let model = format!(r"\\{TRUSTED}\models\aicrypto\v3");

    let ask = model_ask(&model, |p| resolve_on_windows(p, &[TRUSTED]));

    // the folder on the NAS, as this workstation opens it
    assert_eq!(ask, ModelAsk::Path(resolve_on_windows(&model, &[TRUSTED])));
}
