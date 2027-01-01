//! The add-on runs each model in a helper process. Without it, scenes keep their
//! mattes, Cryptomatte files and tracks. Only controls that need a model change.

use crate::i18n::t;

/// Give the model crates the programs found by the engine on first use.
fn register() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        for h in adam_engine::addons::helpers() {
            adam_core::session_log::line("addons", &format!("{}: run by the program of the add-on {} ({})", h.slot, h.addon, h.path.display()));
            let program = adam_matte::helper::Program { path: h.path, args: Vec::new(), app: adam_engine::addons::APP_ID.to_string() };
            adam_matte::helper::set_helper(&h.slot, Some(program));
        }
    });
}

/// The line shown in place of the Matte controls and returned by its commands.
pub fn masks_missing() -> Option<&'static str> {
    missing(adam_matte::helper::MATTE)
}

/// The same for the Auto Cryptomatte's model (its analysis and its HD edges).
pub fn crypto_missing() -> Option<&'static str> {
    missing(adam_matte::helper::CRYPTO)
}

/// The same for the subjects' edge model (the Auto Cryptomatte's high-quality edges drawn on
/// this computer).
pub fn edges_missing() -> Option<&'static str> {
    missing(adam_matte::helper::EDGES)
}

fn missing(slot: &str) -> Option<&'static str> {
    register();
    adam_matte::helper::helper(slot)
        .is_none()
        .then(|| t("The masks add-on is not installed: what this node already computed stays, nothing new can be computed on this computer."))
}

/// Whether `exe` (a program's file name, as the card's measure names it) is the helper program
/// an add-on runs the Matte node's model or the trackers' guide with.
pub fn is_model_helper(exe: &str) -> bool {
    register();
    [adam_matte::helper::MATTE, adam_matte::helper::GUIDE]
        .iter()
        .filter_map(|slot| adam_matte::helper::helper(slot))
        .any(|p| p.path.file_name().is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case(exe)))
}

/// None when the tracking guide add-on is there; else the line the Tracking section shows in
/// place of the guide's row. The trackers then work by correlation, as with the guide off.
pub fn guide_missing() -> Option<&'static str> {
    register();
    adam_matte::helper::helper(adam_track::GUIDE).is_none().then(|| t("The tracking guide add-on is not installed: tracking by correlation only."))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn without_addons_all_four_models_are_missing() {
        assert!(masks_missing().is_some());
        assert!(crypto_missing().is_some());
        assert!(edges_missing().is_some());
        assert!(guide_missing().is_some());
    }
}
