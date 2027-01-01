//! The masks add-on runs the Matte model for --track-mattes and render hooks.

use adam_matte::track::{ModelSegmenter, Segmenter};

/// Install before serving the engine's tools without a window. A test's stand-in stays.
/// The first matte that needs tracking loads the model.
pub fn install() {
    INSTALLS.with(|n| n.set(n.get() + 1));
    adam_engine::matte_track::default_segmenter_factory(segmenter);
}

thread_local! {
    static INSTALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// How many times `install` ran on this thread: the tests of each entry point check it gave the
/// model (a thread's own count, whatever the other tests do meanwhile).
pub fn installs_on_this_thread() -> usize {
    INSTALLS.with(std::cell::Cell::get)
}

fn segmenter() -> Box<dyn Segmenter> {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        for h in adam_engine::addons::helpers().into_iter().filter(|h| h.slot == adam_matte::helper::MATTE) {
            let program = adam_matte::helper::Program { path: h.path, args: Vec::new(), app: adam_engine::addons::APP_ID.to_string() };
            adam_matte::helper::set_helper(&h.slot, Some(program));
        }
    });
    Box::new(ModelSegmenter::new(adam_core::platform::data_dir()))
}

#[cfg(test)]
mod tests {
    use super::installs_on_this_thread;

    /// A scene run gives the model before anything else, even one that stops at once (no scene
    /// there): the hooks and --track-mattes never meet an engine without it.
    #[test]
    fn a_scene_run_gives_the_model_first() {
        let before = installs_on_this_thread();
        let missing = std::env::temp_dir().join(format!("no_such_scene_{}.adam", std::process::id()));
        let args: Vec<String> = vec!["--scene".into(), missing.display().to_string()];
        assert_ne!(crate::farm::run(&args), crate::farm::EXIT_OK);
        assert!(installs_on_this_thread() > before);
    }
}
