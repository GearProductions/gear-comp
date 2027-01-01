//! The index of published add-ons: who publishes what, and for each release the address, size
//! and sha256 of its packages. The packages themselves stay where their publishers put them.
//!
//! The source of truth is one TOML file per add-on in a git repository, changed by pull
//! requests. [`Index::from_dir`] reads them, [`Index::to_json`] writes the single document
//! applications fetch.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::manifest::Category;
use crate::paths::{address_allowed, check_id, check_name, check_sha256};
use crate::platform::Platform;
use crate::store::App;
use crate::version::Version;

/// The highest `"index": N` this crate reads.
pub const INDEX_VERSION: u32 = 1;
/// The key of a package that serves every platform.
pub const ANY_PLATFORM: &str = "any";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Index {
    pub index: u32,
    pub addons: Vec<Entry>,
}

/// One add-on in the index.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Entry {
    pub id: String,
    pub name: String,
    pub category: Category,
    pub publisher: String,
    /// The index owner's statement that this add-on is its own.
    #[serde(default)]
    pub official: bool,
    #[serde(default)]
    pub description: String,
    pub license: String,
    /// Where the source code is. Empty: binary only.
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub homepage: String,
    #[serde(default, alias = "release")]
    pub releases: Vec<Release>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Release {
    pub version: Version,
    /// Withdrawn: no longer offered, still listed so the record stays. The one field of a
    /// published release that may change.
    #[serde(default)]
    pub yanked: bool,
    /// Application id to the lowest version of that application the release works with.
    #[serde(default)]
    pub requires: BTreeMap<String, Version>,
    /// The applications the release has something for. Empty: any.
    #[serde(default)]
    pub apps: Vec<String>,
    /// The kinds of thing the release provides, for display.
    #[serde(default)]
    pub kinds: Vec<String>,
    /// Platform key (or `any`) to the package for it.
    #[serde(default, alias = "package")]
    pub packages: BTreeMap<String, Package>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Package {
    pub url: String,
    pub sha256: String,
    pub size: u64,
}

/// A release an application can install on a platform.
#[derive(Clone, Copy, Debug)]
pub struct Available<'a> {
    pub entry: &'a Entry,
    pub release: &'a Release,
    pub package: &'a Package,
}

type Table = toml::map::Map<String, toml::Value>;

/// The keys of an index source file that the format does not define: a typing mistake in a
/// pull request must not pass as a silently ignored field.
fn unknown_keys(table: &Table, known: &[&str], place: &str, out: &mut Vec<String>) {
    for key in table.keys() {
        if !known.contains(&key.as_str()) {
            out.push(format!("{place}: unknown key \"{key}\""));
        }
    }
}

fn source_unknown_keys(root: &Table, file: &str) -> Vec<String> {
    let mut out = Vec::new();
    unknown_keys(
        root,
        &[
            "id",
            "name",
            "category",
            "publisher",
            "official",
            "description",
            "license",
            "source",
            "homepage",
            "release",
        ],
        file,
        &mut out,
    );
    if let Some(toml::Value::Array(releases)) = root.get("release") {
        for (i, release) in releases.iter().enumerate() {
            let place = format!("{file}: release {}", i + 1);
            let toml::Value::Table(r) = release else { continue };
            unknown_keys(r, &["version", "yanked", "requires", "apps", "kinds", "package"], &place, &mut out);
            if let Some(toml::Value::Table(packages)) = r.get("package") {
                for (platform, package) in packages {
                    if let toml::Value::Table(p) = package {
                        unknown_keys(p, &["url", "sha256", "size"], &format!("{place}, package {platform}"), &mut out);
                    }
                }
            }
        }
    }
    out
}

impl Index {
    /// Reads the source files of an index: every `<id>.toml` of a folder. All the problems
    /// found are reported together.
    pub fn from_dir(dir: &Path) -> Result<Index> {
        let mut files: Vec<_> = std::fs::read_dir(dir)
            .map_err(|e| Error::io("listing", dir, e))?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "toml") && p.is_file())
            .collect();
        files.sort();
        let mut problems = Vec::new();
        let mut addons = Vec::new();
        for path in files {
            let file = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let text = std::fs::read_to_string(&path).map_err(|e| Error::io("reading", &path, e))?;
            let root: Table = match toml::from_str(&text) {
                Ok(t) => t,
                Err(e) => {
                    problems.push(format!("{file}: not valid TOML: {}", e.message()));
                    continue;
                }
            };
            problems.extend(source_unknown_keys(&root, &file));
            if !matches!(root.get("category"), Some(toml::Value::String(_))) {
                problems.push(format!("{file}: {}", Category::RULE));
                continue;
            }
            match toml::Value::Table(root).try_into::<Entry>() {
                Ok(entry) => {
                    if entry.category == Category::Other {
                        problems.push(format!("{file}: {}", Category::RULE));
                    }
                    if file != format!("{}.toml", entry.id) {
                        problems.push(format!("{file}: the file of add-on \"{}\" must be named {}.toml", entry.id, entry.id));
                    }
                    addons.push(entry);
                }
                Err(e) => problems.push(format!("{file}: {}", e.message())),
            }
        }
        let mut index = Index {
            index: INDEX_VERSION,
            addons,
        };
        index.normalise();
        problems.extend(index.problems(false));
        if problems.is_empty() {
            Ok(index)
        } else {
            Err(Error::Index(problems.join("\n")))
        }
    }

    /// Reads the JSON document. `loopback` accepts package addresses on this machine over plain
    /// http (a local mirror, a test); published indexes hold https addresses only.
    pub fn from_json(text: &str, loopback: bool) -> Result<Index> {
        #[derive(Deserialize)]
        struct Number {
            index: u32,
        }
        let number: Number = serde_json::from_str(text).map_err(|e| Error::Index(format!("not an index document: {e}")))?;
        if number.index > INDEX_VERSION {
            return Err(Error::Index(format!(
                "the index is written in version {} of its format; this application reads up to version {INDEX_VERSION} and is too old for it",
                number.index
            )));
        }
        let mut index: Index = serde_json::from_str(text).map_err(|e| Error::Index(format!("not an index document: {e}")))?;
        index.normalise();
        let problems = index.problems(loopback);
        if problems.is_empty() {
            Ok(index)
        } else {
            Err(Error::Index(problems.join("\n")))
        }
    }

    /// The JSON document applications fetch. The same index always gives the same text.
    pub fn to_json(&self) -> String {
        let mut text = serde_json::to_string_pretty(self).expect("an index is always writable as JSON");
        text.push('\n');
        text
    }

    /// One order for everything, so the same content gives the same document.
    fn normalise(&mut self) {
        self.addons.sort_by(|a, b| a.id.cmp(&b.id));
        for entry in &mut self.addons {
            entry.releases.sort_by(|a, b| a.version.cmp(&b.version));
            for release in &mut entry.releases {
                release.apps.sort();
                release.apps.dedup();
                release.kinds.sort();
                release.kinds.dedup();
                for package in release.packages.values_mut() {
                    package.sha256 = package.sha256.to_ascii_lowercase();
                }
            }
        }
    }

    /// Every rule an index must follow, checked; an empty list means it is valid.
    pub fn problems(&self, loopback: bool) -> Vec<String> {
        let mut out = Vec::new();
        if self.index == 0 || self.index > INDEX_VERSION {
            out.push(format!(
                "index version {} is not supported (this reads version {INDEX_VERSION})",
                self.index
            ));
        }
        let one_line = |s: &str| !s.chars().any(|c| c.is_control());
        let mut ids = BTreeSet::new();
        for entry in &self.addons {
            let id = &entry.id;
            if let Err(e) = check_id(id) {
                out.push(e);
            }
            if id.starts_with("example.") {
                out.push(format!("{id}: example. is reserved for samples and cannot be published"));
            }
            if id.starts_with("gear.") && !entry.official {
                out.push(format!("{id}: gear. requires official = true"));
            } else if entry.official && !id.starts_with("gear.") {
                out.push(format!("{id}: official = true requires an id starting with gear."));
            }
            if !ids.insert(id.as_str()) {
                out.push(format!("{id}: listed twice"));
            }
            for (field, value, needed) in [
                ("name", &entry.name, true),
                ("publisher", &entry.publisher, true),
                ("license", &entry.license, true),
                ("description", &entry.description, false),
            ] {
                if needed && value.trim().is_empty() {
                    out.push(format!("{id}: {field} is missing"));
                }
                if !one_line(value) || value.chars().count() > 300 {
                    out.push(format!("{id}: {field} must be one line of at most 300 characters"));
                }
            }
            for (field, value) in [("source", &entry.source), ("homepage", &entry.homepage)] {
                if !value.is_empty() && !address_allowed(value, false) {
                    out.push(format!("{id}: {field} must be an https:// address, or empty"));
                }
            }
            if entry.releases.is_empty() {
                out.push(format!("{id}: no release"));
            }
            let mut versions = BTreeSet::new();
            for release in &entry.releases {
                let place = format!("{id} {}", release.version);
                if !versions.insert(&release.version) {
                    out.push(format!("{place}: this version is listed twice"));
                }
                for app in release.apps.iter().chain(release.requires.keys()) {
                    if let Err(e) = check_name(app, "an application id") {
                        out.push(format!("{place}: {e}"));
                    }
                }
                for kind in &release.kinds {
                    if let Err(e) = check_name(kind, "a kind") {
                        out.push(format!("{place}: {e}"));
                    }
                }
                if release.packages.is_empty() {
                    out.push(format!("{place}: no package"));
                }
                for (platform, package) in &release.packages {
                    if platform != ANY_PLATFORM && Platform::from_key(platform).is_none() {
                        out.push(format!("{place}: \"{platform}\" is not a platform (nor \"{ANY_PLATFORM}\")"));
                    }
                    if !address_allowed(&package.url, loopback) {
                        out.push(format!("{place}, {platform}: the package's address must start with https://"));
                    }
                    if let Err(e) = check_sha256(&package.sha256) {
                        out.push(format!("{place}, {platform}: {e}"));
                    }
                    if package.size == 0 {
                        out.push(format!("{place}, {platform}: size must be the package's size in bytes"));
                    }
                }
            }
        }
        out
    }

    /// What must hold between an index and the one published before it: no add-on disappears,
    /// no add-on changes publisher, and a published release never changes (it may only be
    /// withdrawn with `yanked`). An empty list means nothing published was touched.
    pub fn changes_to_published(&self, before: &Index) -> Vec<String> {
        let mut out = Vec::new();
        for old in &before.addons {
            let Some(new) = self.addons.iter().find(|e| e.id == old.id) else {
                out.push(format!("{}: removed from the index", old.id));
                continue;
            };
            if new.publisher != old.publisher {
                out.push(format!(
                    "{}: the publisher changed from \"{}\" to \"{}\"",
                    old.id, old.publisher, new.publisher
                ));
            }
            for was in &old.releases {
                let Some(now) = new.releases.iter().find(|r| r.version == was.version) else {
                    out.push(format!(
                        "{} {}: a published release was removed (withdraw it with yanked = true)",
                        old.id, was.version
                    ));
                    continue;
                };
                let mut same = now.clone();
                same.yanked = was.yanked;
                if same != *was {
                    out.push(format!("{} {}: a published release changed (publish a new version)", old.id, was.version));
                }
            }
        }
        out
    }

    /// For each add-on, the newest release this application can install on this platform: not
    /// withdrawn, meant for the application, within what it requires, with a package for the
    /// platform (or for any).
    pub fn available(&self, app: &App, platform: Platform) -> Vec<Available<'_>> {
        let mut out = Vec::new();
        for entry in &self.addons {
            let best = entry
                .releases
                .iter()
                .filter(|r| !r.yanked)
                .filter(|r| r.apps.is_empty() || r.apps.contains(&app.id))
                .filter(|r| r.requires.get(&app.id).is_none_or(|needs| *needs <= app.version))
                .filter_map(|r| r.packages.get(platform.key()).or_else(|| r.packages.get(ANY_PLATFORM)).map(|p| (r, p)))
                .max_by(|a, b| a.0.version.cmp(&b.0.version));
            if let Some((release, package)) = best {
                out.push(Available { entry, release, package });
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sha(c: char) -> String {
        c.to_string().repeat(64)
    }

    fn sample() -> Index {
        let package = |name: &str, c: char| Package {
            url: format!("https://example.org/{name}"),
            sha256: sha(c),
            size: 10,
        };
        let release = |v: &str, needs: Option<&str>, packages: Vec<(&str, Package)>| Release {
            version: Version::parse(v).unwrap(),
            yanked: false,
            requires: needs.map(|n| ("gear-comp".to_string(), Version::parse(n).unwrap())).into_iter().collect(),
            apps: vec!["gear-comp".into(), "gear-view".into()],
            kinds: vec!["format".into()],
            packages: packages.into_iter().map(|(k, p)| (k.to_string(), p)).collect(),
        };
        let mut index = Index {
            index: 1,
            addons: vec![Entry {
                id: "gear.decoders".into(),
                name: "Gear Decoders".into(),
                category: Category::Formats,
                publisher: "Gear Productions".into(),
                official: true,
                description: "Camera formats.".into(),
                license: "Proprietary".into(),
                source: String::new(),
                homepage: String::new(),
                releases: vec![
                    release("0.5.0", Some("0.4.0"), vec![("windows-x86_64", package("w5", 'c'))]),
                    release(
                        "0.4.0",
                        Some("0.3.0"),
                        vec![("windows-x86_64", package("w4", 'a')), ("linux-x86_64", package("l4", 'b'))],
                    ),
                    release("0.3.0", None, vec![("any", package("a3", 'd'))]),
                ],
            }],
        };
        index.normalise();
        index
    }

    #[test]
    fn json_round_trip_is_stable() {
        let index = sample();
        assert!(index.problems(false).is_empty(), "{:?}", index.problems(false));
        let json = index.to_json();
        let back = Index::from_json(&json, false).unwrap();
        assert_eq!(back, index);
        assert_eq!(back.to_json(), json);
        assert_eq!(index.addons[0].releases[0].version, Version::new(0, 3, 0), "releases are sorted");
    }

    #[test]
    fn a_later_index_version_says_the_application_is_too_old() {
        let e = Index::from_json("{\"index\": 2, \"addons\": [], \"new\": true}", false).unwrap_err();
        assert!(e.to_string().contains("too old"), "{e}");
        assert!(Index::from_json("[]", false).is_err());
    }

    #[test]
    fn the_newest_fitting_release_is_offered() {
        let index = sample();
        let app = |id: &str, v: &str| App::new(id, v, ".").unwrap();
        let pick = |a: &App, p: Platform| {
            index
                .available(a, p)
                .first()
                .map(|x| (x.release.version.to_string(), x.package.url.clone()))
        };
        assert_eq!(pick(&app("gear-comp", "0.4.0"), Platform::WindowsX86_64).unwrap().0, "0.5.0");
        assert_eq!(pick(&app("gear-comp", "0.3.5"), Platform::WindowsX86_64).unwrap().0, "0.4.0");
        assert_eq!(
            pick(&app("gear-comp", "0.3.0-beta.6"), Platform::WindowsX86_64).unwrap().0,
            "0.3.0",
            "a beta of 0.3.0 is before 0.3.0"
        );
        assert_eq!(pick(&app("gear-comp", "0.4.0"), Platform::LinuxX86_64).unwrap().0, "0.4.0");
        assert_eq!(
            pick(&app("gear-comp", "0.4.0"), Platform::MacosAarch64).unwrap(),
            ("0.3.0".to_string(), "https://example.org/a3".to_string())
        );
        assert_eq!(
            pick(&app("gear-view", "0.0.1"), Platform::WindowsX86_64).unwrap().0,
            "0.5.0",
            "requires names another application"
        );
        assert!(pick(&app("gear-render", "9.0.0"), Platform::WindowsX86_64).is_none());

        let mut yanked = index.clone();
        yanked.addons[0].releases[2].yanked = true;
        assert_eq!(
            yanked.available(&app("gear-comp", "0.4.0"), Platform::WindowsX86_64)[0]
                .release
                .version
                .to_string(),
            "0.4.0"
        );
    }

    #[test]
    fn every_rule_is_checked() {
        let broken = |change: &dyn Fn(&mut Index)| {
            let mut index = sample();
            change(&mut index);
            index.problems(false).join("\n")
        };
        assert!(broken(&|i| i.addons[0].id = "Decoders".into()).contains("add-on id"));
        assert!(broken(&|i| i.addons.push(i.addons[0].clone())).contains("listed twice"));
        assert!(broken(&|i| i.addons[0].name.clear()).contains("name is missing"));
        assert!(broken(&|i| i.addons[0].publisher = " ".into()).contains("publisher is missing"));
        assert!(broken(&|i| i.addons[0].license.clear()).contains("license is missing"));
        assert!(broken(&|i| i.addons[0].description = "a\nb".into()).contains("one line"));
        assert!(broken(&|i| i.addons[0].source = "http://example.org".into()).contains("source must be"));
        assert!(broken(&|i| i.addons[0].releases.clear()).contains("no release"));
        assert!(broken(&|i| i.addons[0].releases[1].version = Version::new(0, 3, 0)).contains("listed twice"));
        assert!(broken(&|i| i.addons[0].releases[0].apps.push("Gear Comp".into())).contains("application id"));
        assert!(broken(&|i| i.addons[0].releases[0].kinds.push("A Kind".into())).contains("a kind"));
        assert!(broken(&|i| i.addons[0].releases[0].packages.clear()).contains("no package"));
        assert!(broken(&|i| {
            let p = i.addons[0].releases[0].packages.remove("any").unwrap();
            i.addons[0].releases[0].packages.insert("amiga".into(), p);
        })
        .contains("not a platform"));
        let package = |i: &mut Index, change: &dyn Fn(&mut Package)| change(i.addons[0].releases[0].packages.get_mut("any").unwrap());
        assert!(broken(&|i| package(i, &|p| p.url = "http://example.org/a".into())).contains("https://"));
        assert!(broken(&|i| package(i, &|p| p.url = "http://127.0.0.1/a".into())).contains("https://"));
        assert!(broken(&|i| package(i, &|p| p.sha256 = "abc".into())).contains("sha256"));
        assert!(broken(&|i| package(i, &|p| p.size = 0)).contains("size"));
        let mut local = sample();
        local.addons[0].releases[0].packages.get_mut("any").unwrap().url = "http://127.0.0.1:9/a".into();
        assert!(local.problems(true).is_empty());
    }

    #[test]
    fn a_published_release_never_changes() {
        let before = sample();
        assert!(before.changes_to_published(&before).is_empty());

        let mut added = before.clone();
        let mut next = added.addons[0].releases[2].clone();
        next.version = Version::new(0, 6, 0);
        added.addons[0].releases.push(next);
        added.addons.push(Entry {
            id: "acme.tool".into(),
            official: false,
            ..before.addons[0].clone()
        });
        added.addons[0].description = "A better description.".into();
        assert!(
            added.changes_to_published(&before).is_empty(),
            "new releases, new add-ons and descriptions are free"
        );

        let mut yanked = before.clone();
        yanked.addons[0].releases[1].yanked = true;
        assert!(yanked.changes_to_published(&before).is_empty(), "a release may be withdrawn");

        let changed = |change: &dyn Fn(&mut Index)| {
            let mut index = before.clone();
            change(&mut index);
            index.changes_to_published(&before).join("\n")
        };
        assert!(changed(&|i| i.addons.clear()).contains("removed from the index"));
        assert!(changed(&|i| i.addons[0].publisher = "Someone Else".into()).contains("publisher changed"));
        assert!(changed(&|i| {
            i.addons[0].releases.remove(0);
        })
        .contains("was removed"));
        assert!(changed(&|i| i.addons[0].releases[0].packages.get_mut("any").unwrap().sha256 = sha('f')).contains("release changed"));
        assert!(
            changed(&|i| i.addons[0].releases[0].packages.get_mut("any").unwrap().url = "https://example.org/other".into())
                .contains("release changed")
        );
        assert!(changed(&|i| {
            i.addons[0].releases[1].requires.clear();
        })
        .contains("release changed"));
        assert!(changed(&|i| {
            let p = i.addons[0].releases[1].packages["windows-x86_64"].clone();
            i.addons[0].releases[1].packages.insert("macos-aarch64".into(), p);
        })
        .contains("release changed"));
    }
}
