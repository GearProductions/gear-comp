//! One error type for the whole crate. The messages are plain English for a log or a terminal;
//! an application that shows them to its users translates by matching on the variants.

use std::fmt;
use std::path::{Path, PathBuf};

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
pub enum Error {
    /// The system refused an operation on a file or a folder.
    Io {
        doing: &'static str,
        path: PathBuf,
        source: std::io::Error,
    },
    /// A value given by the caller breaks a rule (an application id, a version).
    Invalid(String),
    /// `addon.toml` is missing, unreadable as TOML, or breaks a rule of the format.
    Manifest(String),
    /// The manifest was written for a later version of the format than this crate reads: the
    /// application is too old for this add-on.
    TooNew { manifest: u32, supported: u32 },
    /// A package (an archive) was refused: what it holds is not allowed or not what its
    /// manifest says.
    Package(String),
    /// A package or a download went over a limit.
    TooLarge { what: &'static str, limit: u64 },
    /// A folder could not be moved or removed because a program is using it (on Windows, a
    /// library that is loaded).
    InUse { path: PathBuf },
    /// No add-on of this id is installed in the per-user folder.
    NotInstalled { id: String },
    /// The add-on comes from a development folder or from beside the program: it is not this
    /// crate's to remove.
    NotRemovable { id: String },
    /// The per-user folder could not be worked out on this system.
    NoUserFolder,
    /// An index (its source files or its JSON document) breaks a rule.
    Index(String),
    /// A request failed.
    Network(String),
    /// What was received is not what was promised (a size, a sha256, an id, a version).
    Mismatch { what: &'static str, expected: String, found: String },
    /// The caller's progress function asked to stop.
    Cancelled,
    /// A helper program could not be started.
    HelperStart { path: PathBuf, reason: String },
    /// A helper program ended while a call was waiting. `stderr` is the end of what it wrote on
    /// its standard error.
    HelperCrashed { status: String, stderr: String },
    /// A helper program did not answer in time. It was stopped.
    HelperTimeout { method: String, seconds: f64 },
    /// A helper program wrote something that is not an answer. It was stopped.
    HelperProtocol(String),
    /// The helper answered the call with an error of its own.
    HelperAnswered(String),
}

impl Error {
    pub(crate) fn io(doing: &'static str, path: &Path, source: std::io::Error) -> Error {
        Error::Io {
            doing,
            path: path.to_path_buf(),
            source,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io { doing, path, source } => write!(f, "{doing} {}: {source}", path.display()),
            Error::Invalid(why) => write!(f, "{why}"),
            Error::Manifest(why) => write!(f, "addon.toml: {why}"),
            Error::TooNew { manifest, supported } => write!(
                f,
                "addon.toml is written for manifest version {manifest}; this application reads up to version {supported} and is too old for this add-on"
            ),
            Error::Package(why) => write!(f, "package refused: {why}"),
            Error::TooLarge { what, limit } => write!(f, "{what} is over the limit of {limit}"),
            Error::InUse { path } => write!(f, "{} is in use by a running program; close the Gear applications and try again", path.display()),
            Error::NotInstalled { id } => write!(f, "no add-on \"{id}\" is installed"),
            Error::NotRemovable { id } => write!(f, "add-on \"{id}\" was not installed here (development folder, or shipped with the program)"),
            Error::NoUserFolder => write!(f, "the folder for installed add-ons could not be found on this system"),
            Error::Index(why) => write!(f, "index: {why}"),
            Error::Network(why) => write!(f, "network: {why}"),
            Error::Mismatch { what, expected, found } => write!(f, "{what} is {found}, expected {expected}"),
            Error::Cancelled => write!(f, "cancelled"),
            Error::HelperStart { path, reason } => write!(f, "helper {} did not start: {reason}", path.display()),
            Error::HelperCrashed { status, stderr } => {
                write!(f, "the helper stopped ({status})")?;
                if !stderr.trim().is_empty() {
                    write!(f, "; its last messages: {}", stderr.trim())?;
                }
                Ok(())
            }
            Error::HelperTimeout { method, seconds } => write!(f, "the helper did not answer \"{method}\" within {seconds} s and was stopped"),
            Error::HelperProtocol(why) => write!(f, "the helper did not follow the protocol: {why}"),
            Error::HelperAnswered(why) => write!(f, "{why}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}
