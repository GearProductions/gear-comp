//! Updating the program from its releases: which release is newer, which of its files is the
//! installer, the download, the checks made before anything is run, and running the installer.
//!
//! This module knows nothing of the window: it takes folders, addresses and file names, and
//! gives back values the interface turns into texts. It depends on `ureq`, `sha2`,
//! `serde_json` and the `windows` crate only, so that it can move to a crate shared with the
//! other Gear applications.
//!
//! What is trusted, and why. A release's page says which file is the installer, how large it
//! is and, when the site gives it, its SHA-256. That protects against a damaged download, not
//! against a release someone else published. So the installer is run only when Windows says
//! its signature is valid and its signer is the publisher who signed the program that is
//! running: the same subject on both certificates ([`sign`]). A program that is not signed has
//! nobody to compare with, and gets no installer run for it. Nothing switches these checks off.

pub mod download;
pub mod install;
pub mod sign;

use serde_json::Value;

/// The installer among a release's files: this name, exactly.
pub const INSTALLER_NAME: &str = "GearComp-Setup.exe";

/// One file of a release.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Asset {
    pub name: String,
    /// Where it is downloaded from (https, on the releases of the repository asked).
    pub url: String,
    pub size: u64,
    /// Its SHA-256 as the releases list gives it; older releases have none.
    pub sha256: Option<[u8; 32]>,
}

/// The newest release that is not a draft.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Release {
    pub tag: String,
    /// Its page, for the browser.
    pub page: String,
    /// Its installer, when it has one this program can take.
    pub installer: Option<Asset>,
}

/// `sha256:<64 hexadecimal digits>` as 32 bytes. Another algorithm is nothing to check with
/// (`Ok(None)`); a SHA-256 that cannot be read is an error, never "no checksum".
fn parse_digest(s: &str) -> Result<Option<[u8; 32]>, ()> {
    let Some(hex) = s.strip_prefix("sha256:") else { return Ok(None) };
    if hex.len() != 64 || !hex.is_ascii() {
        return Err(());
    }
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).map_err(|_| ())?;
    }
    Ok(Some(out))
}

/// The installer of a release's `assets`: the one file named [`INSTALLER_NAME`], fully uploaded,
/// with a size, downloaded from the releases of `repo` over https. Anything else (no such file,
/// two of them, an address elsewhere, a checksum that cannot be read) is no installer.
fn installer_of(assets: &Value, repo: &str) -> Option<Asset> {
    let mut found = assets.as_array()?.iter().filter(|a| a["name"].as_str() == Some(INSTALLER_NAME));
    let a = found.next()?;
    if found.next().is_some() {
        return None;
    }
    if a["state"].as_str().is_some_and(|s| s != "uploaded") {
        return None;
    }
    let size = a["size"].as_u64().filter(|s| *s > 0)?;
    let url = a["browser_download_url"].as_str()?;
    if !url.starts_with(&format!("https://github.com/{repo}/releases/download/")) || !url.ends_with(&format!("/{INSTALLER_NAME}")) {
        return None;
    }
    let sha256 = match a["digest"].as_str() {
        Some(d) => parse_digest(d).ok()?,
        None => None,
    };
    Some(Asset { name: INSTALLER_NAME.to_string(), url: url.to_string(), size, sha256 })
}

/// The newest non-draft release of `GET /repos/<repo>/releases` (the site lists the newest
/// first), with its installer.
pub fn newest(body: &str, repo: &str) -> Option<Release> {
    let v: Value = serde_json::from_str(body).ok()?;
    let r = v.as_array()?.iter().find(|r| !r["draft"].as_bool().unwrap_or(false))?;
    Some(Release { tag: r["tag_name"].as_str()?.to_string(), page: r["html_url"].as_str().unwrap_or_default().to_string(), installer: installer_of(&r["assets"], repo) })
}

/// Pre-release identifier: numbers sort numerically and before words (semver).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Ident {
    Num(u64),
    Word(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Version {
    core: (u64, u64, u64),
    pre: Vec<Ident>,
}

impl Ord for Version {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        // a release sorts after all its pre-releases (0.2.0 > 0.2.0-beta.9)
        self.core.cmp(&o.core).then_with(|| match (self.pre.is_empty(), o.pre.is_empty()) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (false, false) => self.pre.cmp(&o.pre),
        })
    }
}

impl PartialOrd for Version {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

/// `0.2.0-beta.2`, `v0.2.0-beta.2` (build metadata `+…` ignored).
pub fn parse_version(s: &str) -> Option<Version> {
    let s = s.trim();
    let s = s.strip_prefix(['v', 'V']).unwrap_or(s);
    let s = s.split('+').next()?;
    let (core, pre) = match s.split_once('-') {
        Some((c, p)) => (c, Some(p)),
        None => (s, None),
    };
    let mut n = core.split('.').map(|x| x.parse::<u64>().ok());
    let core = (n.next()??, n.next().unwrap_or(Some(0))?, n.next().unwrap_or(Some(0))?);
    if n.next().is_some() {
        return None;
    }
    let pre = match pre {
        Some(p) => p.split('.').map(|x| if x.is_empty() { None } else { Some(x.parse::<u64>().map(Ident::Num).unwrap_or_else(|_| Ident::Word(x.to_string()))) }).collect::<Option<Vec<_>>>()?,
        None => Vec::new(),
    };
    Some(Version { core, pre })
}

/// Is the release tagged `tag` newer than `current`? An unreadable tag never is.
pub fn is_newer(tag: &str, current: &str) -> bool {
    match (parse_version(tag), parse_version(current)) {
        (Some(a), Some(b)) => a > b,
        _ => false,
    }
}

/// Why a newer release is not offered as an update done from the program (the notice then
/// keeps the link to the release's page).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NoOneClick {
    /// Only the Windows installer is taken from here.
    OtherSystem,
    /// The release has no installer this program can take.
    NoInstaller,
    /// This copy was not put where it is by the installer (a portable folder, a build): the
    /// installer would update another copy.
    NotInstalled,
    /// The running program carries no signature: there is no publisher to compare with.
    Unsigned,
    /// It carries one Windows does not accept (the reason, as Windows gives it).
    BadSignature(String),
}

/// The publisher an installer must be signed by: the running program's, when this copy can be
/// updated from the program at all. `signer` reads a file's signature (the system's own check:
/// [`sign::signer_of`]; tests give their own).
pub fn publisher(installer: Option<&Asset>, exe: &std::path::Path, installed: Option<&std::path::Path>, signer: impl Fn(&std::path::Path) -> Result<sign::Signer, sign::SignError>) -> Result<sign::Signer, NoOneClick> {
    if !cfg!(windows) {
        return Err(NoOneClick::OtherSystem);
    }
    if installer.is_none() {
        return Err(NoOneClick::NoInstaller);
    }
    if !install::runs_installed_copy(exe, installed) {
        return Err(NoOneClick::NotInstalled);
    }
    match signer(exe) {
        Ok(s) => Ok(s),
        Err(sign::SignError::Unsigned) | Err(sign::SignError::Unsupported) => Err(NoOneClick::Unsigned),
        Err(sign::SignError::Untrusted(why)) => Err(NoOneClick::BadSignature(why)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const REPO: &str = "o/r";

    fn asset(name: &str, more: &str) -> String {
        format!(r#"{{"name":"{name}","state":"uploaded","size":1000,"browser_download_url":"https://github.com/o/r/releases/download/v1.0.0/{name}"{more}}}"#)
    }

    fn releases(assets: &[String]) -> String {
        format!(r#"[{{"tag_name":"v9.9.9","draft":true,"html_url":"d","assets":[]}},{{"tag_name":"v1.0.0","draft":false,"prerelease":true,"html_url":"https://x/r","assets":[{}]}}]"#, assets.join(","))
    }

    #[test]
    fn version_order() {
        assert!(is_newer("v0.2.0-beta.10", "0.2.0-beta.2"));
        assert!(is_newer("0.2.0", "0.2.0-beta.9"));
        assert!(is_newer("v0.2.0-beta.2", "0.2.0-beta.1"));
        assert!(is_newer("0.2.0-beta.1", "0.1.0"));
        assert!(is_newer("0.2.0-rc.1", "0.2.0-beta.5"));
        assert!(is_newer("1.0.0", "0.10.0"));
        assert!(!is_newer("v0.2.0-beta.1", "0.2.0-beta.1"));
        assert!(!is_newer("0.2.0-beta.1", "0.2.0"));
        assert!(!is_newer("v0.1.9", "0.2.0-beta.1"));
        assert!(!is_newer("nightly", "0.2.0-beta.1"));
        assert!(!is_newer("v0.2.0-beta..1", "0.1.0"));
        // numeric identifiers sort before words, shorter prefix first
        assert!(parse_version("1.0.0-alpha").unwrap() < parse_version("1.0.0-alpha.1").unwrap());
        assert!(parse_version("1.0.0-1").unwrap() < parse_version("1.0.0-alpha").unwrap());
        assert_eq!(parse_version("v1.2.3+build.5"), parse_version("1.2.3"));
        assert!(parse_version(env!("CARGO_PKG_VERSION")).is_some());
    }

    /// The installer is the one file with the installer's name, on the repository's own
    /// releases; the draft above it is skipped, the portable archive is never taken.
    #[test]
    fn the_installer_is_chosen_by_its_name() {
        let digest = format!(r#","digest":"sha256:{}""#, "ab".repeat(32));
        let r = newest(&releases(&[asset("GearComp-1.0.0-portable.zip", ""), asset(INSTALLER_NAME, &digest)]), REPO).unwrap();
        assert_eq!((r.tag.as_str(), r.page.as_str()), ("v1.0.0", "https://x/r"));
        let a = r.installer.unwrap();
        assert_eq!((a.name.as_str(), a.size, a.sha256), (INSTALLER_NAME, 1000, Some([0xab; 32])));
        assert_eq!(a.url, "https://github.com/o/r/releases/download/v1.0.0/GearComp-Setup.exe");

        // no checksum given: still the installer, checked by its size and its signature
        assert_eq!(newest(&releases(&[asset(INSTALLER_NAME, "")]), REPO).unwrap().installer.unwrap().sha256, None);
        // another algorithm: nothing to check with, not a refusal
        assert_eq!(newest(&releases(&[asset(INSTALLER_NAME, r#","digest":"sha512:00""#)]), REPO).unwrap().installer.unwrap().sha256, None);
    }

    #[test]
    fn what_is_not_the_installer_is_not_taken() {
        let none = |assets: &[String], repo: &str| {
            let r = newest(&releases(assets), repo).expect("the release is still found");
            assert_eq!(r.installer, None, "{assets:?}");
        };
        none(&[], REPO);
        none(&[asset("GearComp-1.0.0-portable.zip", "")], REPO);
        // names that only look like it
        none(&[asset("gearcomp-setup.exe", ""), asset("GearComp-Setup.exe.sig", ""), asset("NotGearComp-Setup.exe", "")], REPO);
        // two files of that name: which one is not ours to choose
        none(&[asset(INSTALLER_NAME, ""), asset(INSTALLER_NAME, "")], REPO);
        // the release of another repository, or an address that is not https on the site
        none(&[asset(INSTALLER_NAME, "")], "o/other");
        none(&[format!(r#"{{"name":"{INSTALLER_NAME}","size":1000,"browser_download_url":"http://github.com/o/r/releases/download/v1/{INSTALLER_NAME}"}}"#)], REPO);
        none(&[format!(r#"{{"name":"{INSTALLER_NAME}","size":1000,"browser_download_url":"https://example.com/{INSTALLER_NAME}"}}"#)], REPO);
        // still being uploaded, no size, a checksum that cannot be read
        none(&[format!(r#"{{"name":"{INSTALLER_NAME}","state":"starter","size":1000,"browser_download_url":"https://github.com/o/r/releases/download/v1/{INSTALLER_NAME}"}}"#)], REPO);
        none(&[format!(r#"{{"name":"{INSTALLER_NAME}","size":0,"browser_download_url":"https://github.com/o/r/releases/download/v1/{INSTALLER_NAME}"}}"#)], REPO);
        none(&[asset(INSTALLER_NAME, r#","digest":"sha256:xyz""#)], REPO);
        none(&[asset(INSTALLER_NAME, &format!(r#","digest":"sha256:{}""#, "zz".repeat(32)))], REPO);

        assert_eq!(newest("[]", REPO), None);
        assert_eq!(newest(r#"{"message":"Not Found"}"#, REPO), None);
    }

    /// Who an installer must be signed by, and each reason there is nobody.
    #[test]
    fn the_publisher_is_the_running_programs_signer() {
        use std::path::Path;
        let a = Asset { name: INSTALLER_NAME.into(), url: String::new(), size: 1, sha256: None };
        let (exe, dir) = (Path::new("C:/Users/u/AppData/Local/Programs/GearComp/gear-comp.exe"), Path::new("C:/Users/u/AppData/Local/Programs/GearComp"));
        let gear = || Ok(sign::Signer { subject: vec![1, 2, 3], name: "Gear".into() });
        let got = publisher(Some(&a), exe, Some(dir), |_| gear());
        if !cfg!(windows) {
            assert_eq!(got, Err(NoOneClick::OtherSystem));
            return;
        }
        assert_eq!(got.unwrap().name, "Gear");
        assert_eq!(publisher(None, exe, Some(dir), |_| gear()), Err(NoOneClick::NoInstaller));
        assert_eq!(publisher(Some(&a), exe, None, |_| gear()), Err(NoOneClick::NotInstalled));
        assert_eq!(publisher(Some(&a), Path::new("D:/portable/gear-comp.exe"), Some(dir), |_| gear()), Err(NoOneClick::NotInstalled));
        assert_eq!(publisher(Some(&a), exe, Some(dir), |_| Err(sign::SignError::Unsigned)), Err(NoOneClick::Unsigned));
        assert_eq!(publisher(Some(&a), exe, Some(dir), |_| Err(sign::SignError::Untrusted("0x800B0109".into()))), Err(NoOneClick::BadSignature("0x800B0109".into())));
    }
}
