//! Only run the real model when the caller supplied a helper or add-ons folder.
use adam_engine::addons;
use adam_matte::helper::{set_helper, Program, MATTE};
use std::path::PathBuf;

pub fn register() -> anyhow::Result<()> {
    let path = std::env::var_os("GEAR_COMP_AI_HELPER").filter(|s| !s.is_empty()).map(PathBuf::from).or_else(|| {
        // Tests leave add-ons out of the engine's session. Scan only on request.
        std::env::var_os("GEAR_ADDONS").filter(|s| !s.is_empty())?;
        addons::helpers_of(&addons::store().scan(), addons::app()).into_iter().find(|h| h.slot == MATTE).map(|h| h.path)
    });
    let Some(path) = path else {
        anyhow::bail!("set GEAR_ADDONS to the add-ons folder or GEAR_COMP_AI_HELPER to the gear-comp-masks program");
    };
    set_helper(MATTE, Some(Program { path, args: Vec::new(), app: addons::APP_ID.into() }));
    Ok(())
}
