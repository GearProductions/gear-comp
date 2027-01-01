//! The network part (feature `registry`): fetching an index, downloading a package it lists and
//! installing it, fetching a file an add-on needs at first use. Everything downloaded is
//! checked against the size and sha256 it was promised with before it is used.
//!
//! The crate holds no address: the application says where its index is.

use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use sha2::{Digest, Sha256};

use crate::error::{Error, Result};
use crate::index::{Entry, Index, Package, Release};
use crate::manifest::Fetch;
use crate::package::Limits;
use crate::paths::address_allowed;
use crate::store::{fetched_mark, Installed, Origin, Store};

/// An index document larger than this is refused.
pub const INDEX_MAX_BYTES: u64 = 32 << 20;

/// Called while a file comes in, with the bytes received and the size expected. Returning
/// `false` stops the download ([`Error::Cancelled`]).
pub type Progress<'a> = &'a mut dyn FnMut(u64, u64) -> bool;

fn loopback(address: &str) -> bool {
    address.starts_with("http://") && address_allowed(address, true)
}

fn get(address: &str) -> Result<ureq::http::Response<ureq::Body>> {
    if !address_allowed(address, true) {
        return Err(Error::Network(format!("{address}: only https:// addresses are fetched")));
    }
    let agent: ureq::Agent = ureq::Agent::config_builder()
        // a redirect from https to plain http is refused; plain http is this machine only
        .https_only(!loopback(address))
        .timeout_resolve(Some(Duration::from_secs(20)))
        .timeout_connect(Some(Duration::from_secs(20)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .user_agent(concat!("gear-addon/", env!("CARGO_PKG_VERSION")))
        .build()
        .into();
    agent.get(address).call().map_err(|e| Error::Network(format!("{address}: {e}")))
}

/// Fetches and checks the index document at an address.
pub fn fetch_index(address: &str) -> Result<Index> {
    let mut response = get(address)?;
    let text = response
        .body_mut()
        .with_config()
        .limit(INDEX_MAX_BYTES)
        .read_to_string()
        .map_err(|e| Error::Network(format!("{address}: {e}")))?;
    Index::from_json(&text, loopback(address))
}

/// Downloads a file to `dest`, checking its size and sha256 as it comes. It is written beside
/// `dest` under a temporary name and takes its place only once it is whole and right; on any
/// failure nothing is left and `dest` is untouched.
pub fn download(url: &str, sha256: &str, size: u64, dest: &Path, progress: Progress<'_>) -> Result<()> {
    let mut response = get(url)?;
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(|e| Error::io("creating", parent, e))?;
    }
    let part = PathBuf::from(format!("{}.part-{}", dest.display(), std::process::id()));
    let received = (|| -> Result<()> {
        let mut out = File::create(&part).map_err(|e| Error::io("writing", &part, e))?;
        let mut reader = response.body_mut().with_config().limit(size.saturating_add(1)).reader();
        let mut hasher = Sha256::new();
        let mut buffer = vec![0u8; 1 << 16];
        let mut done = 0u64;
        loop {
            let n = match reader.read(&mut buffer) {
                Ok(n) => n,
                // the body went over the limit set above: more than the size promised
                Err(e) if done >= size => {
                    return Err(Error::Mismatch {
                        what: "the download's size",
                        expected: size.to_string(),
                        found: format!("more ({e})"),
                    })
                }
                Err(e) => return Err(Error::Network(format!("{url}: {e}"))),
            };
            if n == 0 {
                break;
            }
            done += n as u64;
            if done > size {
                return Err(Error::Mismatch {
                    what: "the download's size",
                    expected: size.to_string(),
                    found: "more".to_string(),
                });
            }
            hasher.update(&buffer[..n]);
            out.write_all(&buffer[..n]).map_err(|e| Error::io("writing", &part, e))?;
            if !progress(done, size) {
                return Err(Error::Cancelled);
            }
        }
        if done != size {
            return Err(Error::Mismatch {
                what: "the download's size",
                expected: size.to_string(),
                found: done.to_string(),
            });
        }
        let found = hex::encode(hasher.finalize());
        if !found.eq_ignore_ascii_case(sha256) {
            return Err(Error::Mismatch {
                what: "the download's sha256",
                expected: sha256.to_ascii_lowercase(),
                found,
            });
        }
        out.sync_all().map_err(|e| Error::io("writing", &part, e))?;
        Ok(())
    })();
    let moved = received.and_then(|()| std::fs::rename(&part, dest).map_err(|e| Error::io("writing", dest, e)));
    if moved.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    moved
}

impl Store {
    /// Downloads a package an index lists and installs it. `index` is the address the index was
    /// fetched from; it is recorded with the install. The package must hold the add-on and the
    /// version the index says, or nothing is installed.
    pub fn install_from_index(&self, index: &str, entry: &Entry, release: &Release, package: &Package, progress: Progress<'_>) -> Result<Installed> {
        let user = self.roots.user.as_deref().ok_or(Error::NoUserFolder)?;
        std::fs::create_dir_all(user).map_err(|e| Error::io("creating", user, e))?;
        let file = user.join(format!(".download-{}-{}-{}", entry.id, release.version, std::process::id()));
        let installed = download(&package.url, &package.sha256, package.size, &file, progress).and_then(|()| {
            let origin = Origin::Index {
                index: index.to_string(),
                url: package.url.clone(),
                sha256: package.sha256.to_ascii_lowercase(),
                official: entry.official,
            };
            self.install_package(&file, &Limits::default(), origin, Some((&entry.id, &release.version)))
        });
        let _ = std::fs::remove_file(&file);
        installed
    }

    /// Fetches a file an add-on needs at first use, unless it is already there and checked.
    /// Returns where it is.
    pub fn fetch(&self, id: &str, fetch: &Fetch, progress: Progress<'_>) -> Result<PathBuf> {
        if let Some(path) = self.fetched(id, fetch) {
            return Ok(path);
        }
        let path = self.fetched_path(id, fetch)?;
        let mark = fetched_mark(&path);
        // the mark goes first: a file without its mark is fetched again
        let _ = std::fs::remove_file(&mark);
        download(&fetch.url, &fetch.sha256, fetch.size, &path, progress)?;
        std::fs::write(&mark, &fetch.sha256).map_err(|e| Error::io("writing", &mark, e))?;
        Ok(path)
    }
}
