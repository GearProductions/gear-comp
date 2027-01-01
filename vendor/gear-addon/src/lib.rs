//! Add-ons for the Gear applications: one format, one way to find, check and install them, for
//! every application.
//!
//! An add-on is a folder with an `addon.toml` ([`Manifest`]) that says what it is and what it
//! provides to which application: a format library, an OpenFX bundle, a helper program, scripts,
//! data, model files to fetch. It travels as a `.gearaddon` package ([`pack`], [`verify`]).
//!
//! An application says who it is ([`App`]) and asks a [`Store`] what is there:
//!
//! ```no_run
//! use gear_addon::{App, Kind, Store};
//! let app = App::running("gear-comp", "0.3.0")?;
//! let store = Store::open(app.clone());
//! store.prune();
//! let scan = store.scan();
//! for (addon, library) in scan.provided(&app, &Kind::Format) {
//!     println!("{} {} gives {}", addon.id(), addon.version(), library.path.display());
//! }
//! # Ok::<(), gear_addon::Error>(())
//! ```
//!
//! What the application does with a library or a folder is its own, thin part. Texts shown to
//! users are the application's too: this crate gives values to match on, and plain English
//! `Display` for logs.
//!
//! Features: `registry` adds the network part (an index of published add-ons, downloads);
//! `helper` adds helper programs, run in their own process. docs/ADDONS.md describes the format.

mod data;
mod error;
#[cfg(feature = "helper")]
pub mod helper;
pub mod index;
mod manifest;
mod package;
pub mod paths;
mod platform;
#[cfg(feature = "registry")]
pub mod registry;
mod setting;
mod store;
mod version;

pub use data::{DataFile, DataFiles};
pub use error::{Error, Result};
pub use index::Index;
pub use manifest::{
    Addon, Category, CommandSpec, Fetch, JobsSpec, Kind, Manifest, NodeSpec, PanelSpec, Provides, MANIFEST_FILE, MANIFEST_MAX_BYTES, MANIFEST_VERSION,
};
pub use package::{pack, package_name, sha256, sha256_file, unpack, verify, Limits, Packed, Verified, PACKAGE_EXTENSION};
pub use platform::{dev_roots, user_root, Platform, DEV_VARIABLE};
pub use setting::{SettingSpec, NEW_SEED};
pub use store::{scan, App, Installed, Origin, Problem, Provided, Roots, Scan, Store};
pub use version::Version;
