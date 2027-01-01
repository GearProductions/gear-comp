//! OpenFX (OFX) image effect plug-ins in Gear Comp.
//!
//! - `ffi`: the C API (structures, status codes, action / property / suite names), written from
//!   the public OpenFX specification (BSD-3-Clause).
//! - `props`, `host`: the host side a plug-in talks to while it loads and describes itself.
//!   Only the separate program `gear-comp-ofx-host` runs this code: plug-ins are never loaded in the
//!   application, so one that crashes takes down its host process alone.
//! - `scan`: what the application runs: the plug-in folders searched, each binary described by
//!   `gear-comp-ofx-host --describe` with a timeout, the results cached.
//! - `desc`: the description of a plug-in (`PluginDesc`), as JSON between the two.
//! - `instance`, `server`: instances and their render, in `gear-comp-ofx-host --serve`, one
//!   long-lived process per plug-in binary.
//! - `client`, `proto`: the application's side of the render (the host processes it starts,
//!   the frames exchanged through a file both map), and what the two say to each other.
//! - `registry`: the plug-ins found, for whoever renders them.

// the API's own names (kOfxStatOK, kOfxPropName…), matched in patterns
#![allow(non_upper_case_globals)]

pub mod client;
pub mod desc;
pub mod ffi;
pub mod host;
pub mod instance;
pub mod props;
pub mod proto;
pub mod registry;
pub mod scan;
pub mod server;

pub use desc::{ClipDesc, GpuFlags, ParamDesc, PluginDesc};
pub use scan::{scan, Failure, ScanOptions, ScanResult, HOST_EXE};
