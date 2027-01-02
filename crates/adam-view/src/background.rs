//! A window an agent opens stays behind the others and takes no keyboard focus: started with
//! `--background`, or with `GEAR_BACKGROUND=1` in the environment (the same in every Gear app).

use std::ffi::OsStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use eframe::egui::{self, ViewportBuilder, ViewportCommand, ViewportId, WindowLevel};

pub const FLAG: &str = "--background";

/// Whether this run was started to stay behind.
pub fn asked() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| std::env::args_os().any(|a| a == FLAG) || on(std::env::var_os("GEAR_BACKGROUND").as_deref()))
}

/// The user clicked on one of the windows: the application is theirs from then on.
static TAKEN: AtomicBool = AtomicBool::new(false);

/// Whether its windows are to stay behind now.
pub fn behind() -> bool {
    asked() && !TAKEN.load(Ordering::Relaxed)
}

/// Whether the window layout and the full screen choice are read and kept: those saved are the
/// user's, and a run made to stay behind leaves them alone, also once clicked. An isolated session
/// (`--home`) has its own.
pub fn keeps_layout() -> bool {
    keeps(asked(), std::env::var_os("GEAR_COMP_HOME").is_some())
}

fn keeps(asked: bool, isolated: bool) -> bool {
    !asked || isolated
}

/// The variable's value: anything but nothing and `0`.
fn on(value: Option<&OsStr>) -> bool {
    value.is_some_and(|v| !v.is_empty() && v != "0")
}

/// The window as asked for: opened without the keyboard focus. Its level is not set here: a level
/// given when the window is made leaves it in front (winit 0.30 on Windows).
pub fn window(builder: ViewportBuilder) -> ViewportBuilder {
    if behind() {
        builder.with_active(false)
    } else {
        builder
    }
}

/// The main window: made off screen, and placed once it is at the back. Made where it stands, it was
/// seen in front for up to 20 ms.
pub fn main_window(builder: ViewportBuilder) -> ViewportBuilder {
    if behind() {
        window(builder).with_position([-20000.0, -20000.0])
    } else {
        builder
    }
}

/// A window beside the main one: made hidden, and shown by [`show`] once it is at the back (shown
/// as it is made, it stood in front for its first pass). True when this pass makes it.
pub fn extra(ctx: &egui::Context, id: ViewportId, builder: ViewportBuilder) -> (ViewportBuilder, bool) {
    let made = behind() && !ctx.input(|i| i.raw.viewports.contains_key(&id));
    (if made { window(builder).with_visible(false) } else { window(builder) }, made)
}

/// After the pass that made it.
pub fn show(ctx: &egui::Context, id: ViewportId) {
    ctx.send_viewport_cmd_to(id, ViewportCommand::Visible(true));
    ctx.send_viewport_cmd_to(id, ViewportCommand::WindowLevel(WindowLevel::AlwaysOnBottom));
    ctx.data_mut(|d| d.insert_temp(level_id(id), WindowLevel::AlwaysOnBottom));
}

fn level_id(id: ViewportId) -> egui::Id {
    egui::Id::new(("background-window", id))
}

/// Each frame of each window: behind the others from its first frame, which is shown by then, and
/// an ordinary window again once the user clicks on it.
pub fn frame(ctx: &egui::Context) {
    if !asked() {
        return;
    }
    if ctx.input(|i| i.viewport().focused) == Some(true) {
        TAKEN.store(true, Ordering::Relaxed);
    }
    let level = if behind() { WindowLevel::AlwaysOnBottom } else { WindowLevel::Normal };
    let id = level_id(ctx.viewport_id());
    if ctx.data(|d| d.get_temp::<WindowLevel>(id)).unwrap_or_default() != level {
        ctx.send_viewport_cmd(ViewportCommand::WindowLevel(level));
        ctx.data_mut(|d| d.insert_temp(id, level));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_variable_is_off_when_empty_or_zero() {
        assert!(on(Some(OsStr::new("1"))));
        assert!(!on(Some(OsStr::new("0"))) && !on(Some(OsStr::new(""))) && !on(None));
    }

    #[test]
    fn only_a_run_on_the_users_folders_leaves_the_layout_alone() {
        assert!(!keeps(true, false));
        assert!(keeps(true, true) && keeps(false, false) && keeps(false, true));
    }
}
