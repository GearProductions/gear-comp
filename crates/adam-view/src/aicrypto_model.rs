//! Which model an Auto Cryptomatte node asks for: its `model` field read as a name (looked for
//! among the installed versions; empty: the newest), a path accepted (local, or on a trusted
//! network machine), or a path refused for the machine it reaches (`paths::guard_network`, the
//! filter of the Read and Write nodes), decided without touching the disk or the network.
//!
//! Does not know the model's files, the panel nor the analysis thread: the path is resolved by
//! the caller (`Engine::resolve_path`). Used by `aicrypto_ui::command` before a run starts.

use adam_engine::paths;

/// What the node's `model` field asks for.
#[derive(Clone, Debug, PartialEq)]
pub enum ModelAsk {
    /// A version name under models/aicrypto (empty: the newest).
    Name(String),
    /// A folder path, resolved and accepted.
    Path(String),
    /// A path to a network machine that is not a trusted share: never reached.
    Refused { host: String },
}

/// `model` as a name, an accepted path or a refused one; `resolve` turns a path of the scene
/// into the path this workstation opens (`Engine::resolve_path`), called for a path only.
pub fn model_ask(model: &str, resolve: impl FnOnce(&str) -> String) -> ModelAsk {
    if !paths::is_absolute(model) {
        return ModelAsk::Name(model.to_string());
    }
    let resolved = resolve(model);
    match paths::blocked_host(&resolved) {
        Some(host) => ModelAsk::Refused { host },
        None => ModelAsk::Path(resolved),
    }
}

#[cfg(test)]
#[path = "../tests/invariants/aicrypto_model.rs"]
mod invariants;

#[cfg(test)]
mod tests {
    use super::*;

    fn never(_: &str) -> String {
        panic!("resolve must not be called for a name");
    }

    fn windows(p: &str, trusted: &[&str]) -> String {
        let trusted: Vec<String> = trusted.iter().map(|h| h.to_string()).collect();
        paths::guard_network(p.to_string(), &trusted, true)
    }

    #[test]
    fn empty_model_is_the_empty_name() {
        assert_eq!(model_ask("", never), ModelAsk::Name(String::new()));
    }

    #[test]
    fn version_name_is_a_name() {
        assert_eq!(model_ask("sam3_v2", never), ModelAsk::Name("sam3_v2".into()));
    }

    #[test]
    fn relative_forms_are_names_never_paths() {
        for m in ["..", "../v3", "..\\v3", "a/b", "a\\b", "./v3", "~/v3", "%TEMP%"] {
            assert_eq!(model_ask(m, never), ModelAsk::Name(m.into()), "{m}");
        }
    }

    #[test]
    fn local_paths_are_resolved() {
        for m in ["D:/models/aicrypto/v3", "/mnt/models/v3"] {
            assert_eq!(model_ask(m, |p| format!("R:{p}")), ModelAsk::Path(format!("R:{m}")), "{m}");
        }
    }

    #[test]
    fn trusted_machine_path_is_resolved() {
        let m = r"\\nas\models\v3";
        assert_eq!(model_ask(m, |p| windows(p, &["nas"])), ModelAsk::Path(m.into()));
    }

    #[test]
    fn untrusted_machine_path_is_refused_with_its_host_only() {
        let ask = model_ask(r"\\evil\share\v3", |p| windows(p, &[]));
        assert_eq!(ask, ModelAsk::Refused { host: "evil".into() });
    }

    #[test]
    fn resolve_is_called_once_with_the_model() {
        let mut seen = Vec::new();
        model_ask("/mnt/v3", |p| {
            seen.push(p.to_string());
            p.to_string()
        });
        assert_eq!(seen, ["/mnt/v3"]);
    }
}
