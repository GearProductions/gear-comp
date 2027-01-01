//! Add-ons that are programs. An add-on of kind `program` (gear-addon's `addon.toml`) brings
//! nodes, panels, commands and jobs to a Gear application. It is a program of its own, started when one of them
//! is first used: it may be written in any language, use any library and the graphics card, and
//! when it fails the application says so and goes on.
//!
//! The two sides write messages to each other over the program's standard input and output
//! ([`wire`]). Frames of pixels do not go through them: they are in a file both sides map
//! ([`frame`]).
//!
//! A job is work on whole files that takes seconds to hours ([`job`]). It is followed, it can be
//! stopped, and its result is a folder that appears when it is complete.
//!
//! A panel is drawn by the program, with its own egui, into triangles. The application paints
//! those triangles and sends back the pointer and the keys. No egui type crosses, so the
//! application and the add-on may have different versions of it.

#[cfg(feature = "exr")]
pub mod exr;
pub mod frame;
pub mod job;
pub mod npy;
pub mod wire;

#[cfg(feature = "host")]
pub mod commands;
#[cfg(feature = "host")]
pub mod host;
#[cfg(feature = "host")]
pub mod runs;

/// Panels in an application built on egui 0.36.
#[cfg(feature = "host-egui-036")]
pub mod view036 {
    use egui_036 as egui;
    include!("view.rs");
}

/// Panels in an application built on egui 0.37.
#[cfg(feature = "host-egui-037")]
pub mod view037 {
    use egui_037 as egui;
    include!("view.rs");
}

/// The add-on's side.
#[cfg(feature = "program")]
pub mod program;
/// The egui a program draws its panels with.
#[cfg(feature = "panels")]
pub use egui_037 as egui;
pub use gear_addon::{CommandSpec, SettingSpec, NEW_SEED};
pub use serde_json::{json, Value};
pub use wire::{CommandError, CommandInfo, CommandResult};
