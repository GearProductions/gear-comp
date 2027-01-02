//! File paths written in a scene, made openable on this workstation. A scene keeps its paths
//! as written (templates); every place that opens a file goes through `resolve`, which:
//! 1. expands environment variables `$VAR`, `${VAR}` and `%VAR%` (unknown ones stay as
//!    written; `$F`, `$F4` are frame numbers, never variables);
//! 2. applies the share table (`GEAR_COMP_PATH_MAP`, then the Settings table; the build's default,
//!    `DEFAULT_MAP`, when neither is set): each entry sends whichever side does not exist on this system to
//!    the side that does, so `X:/a` opens as `/mnt/share/a` on Linux and the other way round
//!    on Windows;
//! 3. resolves a relative path (`./`, `../`, bare name) against the scene's folder.
//! 4. refuses a network path (`\\host\…`, `//host/…`) to a machine that is not a trusted share
//!    (`trusted_hosts`): a scene received from someone else could otherwise make this
//!    workstation reach any machine, with an environment variable in its name (DNS, SMB) and the
//!    user's Windows credentials sent to it. Such a path resolves to one starting with `BLOCKED`,
//!    which opens nothing and touches no network.
//!
//! Also the comparison key of a path (`key`: case-insensitive on Windows only) and the
//! version of a scene file name (`scene_version`, `next_version`).

use std::path::{Path, PathBuf};
use std::sync::RwLock;

/// The studio's share table used when none is configured, given when Gear Comp is built
/// (`GEAR_COMP_DEFAULT_PATH_MAP`, as the Settings write it): none in a build without it, so no
/// name of a studio's network is written in the source.
pub const DEFAULT_MAP: &str = match option_env!("GEAR_COMP_DEFAULT_PATH_MAP") {
    Some(m) => m,
    None => "",
};

/// Table from the Settings (set by the application).
static PREFS_MAP: RwLock<String> = RwLock::new(String::new());

/// Trusted network machines from the Settings (set by the application).
static PREFS_HOSTS: RwLock<String> = RwLock::new(String::new());

/// Machines the user opened scenes from (the recent scenes, set by the application): trusted.
static SCENE_HOSTS: RwLock<Vec<String>> = RwLock::new(Vec::new());

/// Start of a resolved path to a network machine that is not trusted: opening it fails locally.
pub const BLOCKED: &str = "untrusted-network-host:";

/// Trusted network machines from the Settings: names or addresses, separated by `;`, `,`,
/// spaces or new lines.
pub fn set_prefs_hosts(list: &str) {
    if let Ok(mut m) = PREFS_HOSTS.write() {
        *m = list.to_string();
    }
}

/// The scenes the user opened (`files`, the recent list): the machines they are on are trusted,
/// the user went there on purpose.
pub fn set_scene_files<S: AsRef<str>>(files: &[S]) {
    let hosts: Vec<String> = files.iter().filter_map(|f| network_host(f.as_ref(), cfg!(windows))).filter(|h| h != "?").collect();
    if let Ok(mut m) = SCENE_HOSTS.write() {
        *m = hosts;
    }
}

/// Machine of a network path, lower case; None for a local path. Fails closed on Windows: a
/// device or NT prefix (`\\?\`, `\\.\`, `\??\`, either slash) is local only when a drive letter
/// follows it (`\\?\C:\…`); `\\?\UNC\host\…` (any case) names its machine; every other form after
/// such a prefix (`GLOBALROOT\Device\Mup\…`, `GLOBAL\UNC\…`, a volume, a pipe) counts as an
/// unknown machine, `?`, never trusted. Elsewhere (Linux, macOS) `//x` is an ordinary local path.
pub fn network_host(p: &str, windows: bool) -> Option<String> {
    if !windows {
        return None;
    }
    let q = p.replace('\\', "/");
    let first = |rest: &str| -> String {
        let h = rest.split('/').next().unwrap_or("").to_ascii_lowercase();
        if h.is_empty() { "?".into() } else { h }
    };
    for pre in ["//?/", "//./", "/??/"] {
        if let Some(rest) = q.strip_prefix(pre) {
            let b = rest.as_bytes();
            if b.len() >= 2 && b[1] == b':' && b[0].is_ascii_alphabetic() {
                return None;
            }
            if rest.len() >= 4 && rest[..4].eq_ignore_ascii_case("UNC/") {
                return Some(first(&rest[4..]));
            }
            return Some("?".into());
        }
    }
    q.strip_prefix("//").map(first)
}

/// Network machines a scene path may reach: those of the share table, `env_list`
/// (`GEAR_COMP_TRUSTED_HOSTS`), `prefs_list` (the Settings), and this computer.
pub fn trusted_hosts_with(table: &[(String, String)], env_list: &str, prefs_list: &str, windows: bool) -> Vec<String> {
    let mut t: Vec<String> = vec!["localhost".into(), "127.0.0.1".into()];
    for (a, b) in table {
        t.extend(network_host(a, windows));
        t.extend(network_host(b, windows));
    }
    for list in [env_list, prefs_list] {
        t.extend(list.split([';', ',', ' ', '\n', '\r', '\t']).map(|h| h.trim_start_matches(['\\', '/']).to_ascii_lowercase()).filter(|h| !h.is_empty() && h != "?"));
    }
    t.retain(|h| h != "?");
    t
}

/// The trusted network machines in force (see `trusted_hosts_with`).
pub fn trusted_hosts() -> Vec<String> {
    let prefs = PREFS_HOSTS.read().map(|s| s.clone()).unwrap_or_default();
    let mut t = trusted_hosts_with(&map_table(), &std::env::var("GEAR_COMP_TRUSTED_HOSTS").unwrap_or_default(), &prefs, cfg!(windows));
    // this computer by its own name
    if let Ok(me) = std::env::var("COMPUTERNAME") {
        t.push(me.to_ascii_lowercase());
    }
    t.extend(SCENE_HOSTS.read().map(|s| s.clone()).unwrap_or_default());
    t
}

/// `p` unchanged, or, when it reaches a network machine not in `trusted`, `BLOCKED` followed by
/// that machine's name only: no part of the path is left that some code could still open.
pub fn guard_network(p: String, trusted: &[String], windows: bool) -> String {
    match network_host(&p, windows) {
        Some(h) if !trusted.iter().any(|t| *t == h) => format!("{BLOCKED}{}", h.replace(['/', '\\', ':'], "_")),
        _ => p,
    }
}

/// The network machine a resolved path was refused for (`guard_network`), if it was.
pub fn blocked_host(resolved: &str) -> Option<String> {
    resolved.strip_prefix(BLOCKED).map(str::to_string)
}

/// Share table from the Settings: entries `from=to`, separated by `;` or new lines.
pub fn set_prefs_map(table: &str) {
    if let Ok(mut m) = PREFS_MAP.write() {
        *m = table.to_string();
    }
}

/// Entries `a=b` of a table text, in order (`;` or new lines between entries, `\` read as `/`).
pub fn parse_map(text: &str) -> Vec<(String, String)> {
    text.split([';', '\n'])
        .filter_map(|e| {
            let (a, b) = e.split_once('=')?;
            let (a, b) = (a.trim().replace('\\', "/"), b.trim().replace('\\', "/"));
            (!a.is_empty() && !b.is_empty()).then_some((a, b))
        })
        .collect()
}

/// The share table in force: `GEAR_COMP_PATH_MAP` first, then the Settings; the default one when
/// neither has an entry.
pub fn map_table() -> Vec<(String, String)> {
    let mut t = parse_map(&std::env::var("GEAR_COMP_PATH_MAP").unwrap_or_default());
    if let Ok(m) = PREFS_MAP.read() {
        t.extend(parse_map(&m));
    }
    if t.is_empty() {
        t = parse_map(DEFAULT_MAP);
    }
    t
}

/// Windows form: drive letter (`X:`) or network path (`//server`).
fn is_windows_form(p: &str) -> bool {
    let b = p.as_bytes();
    (b.len() >= 2 && b[1] == b':' && b[0].is_ascii_alphabetic()) || p.starts_with("//") || p.starts_with("\\\\")
}

/// Is `p` a path of this system's form (drive or network path on Windows, `/…` elsewhere)?
fn is_native_form(p: &str, windows: bool) -> bool {
    if windows {
        is_windows_form(p)
    } else {
        p.starts_with('/') && !p.starts_with("//")
    }
}

/// Absolute on one system or the other (a Linux path in a scene opened on Windows is not relative).
pub fn is_absolute(p: &str) -> bool {
    is_windows_form(p) || p.starts_with('/') || p.starts_with('\\')
}

/// `p` starts with prefix `pre` (whole folder names; case-insensitive for a Windows prefix):
/// what follows it.
fn strip_prefix<'a>(p: &'a str, pre: &str) -> Option<&'a str> {
    let pre = pre.trim_end_matches('/');
    let head = p.get(..pre.len())?;
    let same = if is_windows_form(pre) { head.eq_ignore_ascii_case(pre) } else { head == pre };
    let rest = &p[pre.len()..];
    (same && (rest.is_empty() || rest.starts_with('/'))).then_some(rest)
}

/// Applies the first matching entry of `table` (see the module), for a system that is Windows or not.
pub fn remap_with(p: &str, table: &[(String, String)], windows: bool) -> String {
    let norm = p.replace('\\', "/");
    for (a, b) in table {
        let (from, to) = match (is_native_form(a, windows), is_native_form(b, windows)) {
            (true, false) => (b, a),
            _ => (a, b),
        };
        if let Some(rest) = strip_prefix(&norm, from) {
            return format!("{}{rest}", to.trim_end_matches('/'));
        }
    }
    p.to_string()
}

/// Environment variables of `p` expanded with `var` (see the module).
pub fn expand_with(p: &str, var: &dyn Fn(&str) -> Option<String>) -> String {
    let ident = |s: &str| s.bytes().take_while(|c| c.is_ascii_alphanumeric() || *c == b'_').count();
    let mut out = String::with_capacity(p.len());
    let mut i = 0;
    while i < p.len() {
        let rest = &p[i..];
        if let Some(r) = rest.strip_prefix("${") {
            if let Some(end) = r.find('}') {
                if let Some(v) = var(&r[..end]) {
                    out.push_str(&v);
                    i += 3 + end;
                    continue;
                }
            }
        } else if let Some(r) = rest.strip_prefix('$') {
            let n = ident(r);
            let name = &r[..n];
            // $F, $F4: frame number
            let frame = name.starts_with('F') && name[1..].bytes().all(|c| c.is_ascii_digit());
            if n > 0 && !frame && !name.as_bytes()[0].is_ascii_digit() {
                if let Some(v) = var(name) {
                    out.push_str(&v);
                    i += 1 + n;
                    continue;
                }
            }
        } else if let Some(r) = rest.strip_prefix('%') {
            let n = ident(r);
            // %VAR% (a %04d frame number starts with a digit)
            if n > 0 && !r.as_bytes()[0].is_ascii_digit() && r[n..].starts_with('%') {
                if let Some(v) = var(&r[..n]) {
                    out.push_str(&v);
                    i += 2 + n;
                    continue;
                }
            }
        }
        let c = rest.chars().next().unwrap_or(' ');
        out.push(c);
        i += c.len_utf8();
    }
    out
}

/// A relative path joined to folder `dir` (`.` and `..` folded), with `/` separators.
pub fn join_relative(p: &str, dir: &str) -> String {
    let dir = dir.replace('\\', "/");
    // the root stays: "X:", "//server" (network path), "" (Linux root); None: relative folder
    let (root, rest): (Option<String>, &str) = if let Some(r) = dir.strip_prefix("//") {
        let (server, rest) = r.split_once('/').unwrap_or((r, ""));
        (Some(format!("//{server}")), rest)
    } else if is_windows_form(&dir) {
        (Some(dir[..2].to_string()), &dir[2..])
    } else if let Some(r) = dir.strip_prefix('/') {
        (Some(String::new()), r)
    } else {
        (None, dir.as_str())
    };
    let mut parts: Vec<&str> = rest.split('/').filter(|s| !s.is_empty() && *s != ".").collect();
    let p = p.replace('\\', "/");
    for s in p.split('/') {
        match s {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            s => parts.push(s),
        }
    }
    match root {
        Some(r) => format!("{r}/{}", parts.join("/")),
        None => parts.join("/"),
    }
}

/// Full resolution with an explicit table and system (tests); `resolve` uses the real ones.
pub fn resolve_with(p: &str, scene_dir: Option<&Path>, table: &[(String, String)], windows: bool, var: &dyn Fn(&str) -> Option<String>) -> String {
    if p.is_empty() {
        return String::new();
    }
    let p = remap_with(&expand_with(p, var), table, windows);
    match scene_dir.map(|d| d.to_string_lossy().to_string()).filter(|d| !d.is_empty()) {
        Some(dir) if !is_absolute(&p) => join_relative(&p, &remap_with(&dir, table, windows)),
        _ => p,
    }
}

/// Path `p` written in a scene, as this workstation opens it (see the module). `scene_dir`:
/// folder of the scene, for relative paths. Resolving twice gives the same path.
pub fn resolve(p: &str, scene_dir: Option<&Path>) -> String {
    let r = resolve_with(p, scene_dir, &map_table(), cfg!(windows), &|v| std::env::var(v).ok());
    if r.starts_with(BLOCKED) {
        return r;
    }
    let mut trusted = trusted_hosts();
    // the scene's own machine: the user opened the scene from there
    trusted.extend(scene_dir.and_then(|d| network_host(&d.to_string_lossy(), cfg!(windows))).filter(|h| h != "?"));
    guard_network(r, &trusted, cfg!(windows))
}

/// Same, as a `PathBuf`.
pub fn resolve_buf(p: &str, scene_dir: Option<&Path>) -> PathBuf {
    PathBuf::from(resolve(p, scene_dir))
}

/// Comparison key of a path: `/` separators; lower case on Windows only (two files differing
/// by case are different files on Linux and macOS).
pub fn key(p: &str) -> String {
    key_for(p, cfg!(windows))
}

pub fn key_for(p: &str, windows: bool) -> String {
    let s = p.replace('\\', "/");
    if windows {
        s.to_lowercase()
    } else {
        s
    }
}

/// Do two paths name the same file (see `key`)?
pub fn same(a: &str, b: &str) -> bool {
    key(a) == key(b)
}

// ------------------------------------------------------------ scene versions --

/// Version of a scene, like the studio Write (last part of the name, separated by "_" or
/// "."): seq_SHB_v22.gcomp → v22; file extensions made only of letters (.gcomp, .ron, other
/// scene formats) are ignored.
pub fn scene_version(scene: &str) -> String {
    let name = scene.replace('\\', "/");
    let mut name = name.rsplit('/').next().unwrap_or("").to_string();
    while let Some((stem, ext)) = name.rsplit_once('.') {
        if stem.is_empty() || ext.is_empty() || !ext.chars().all(|c| c.is_ascii_alphabetic()) {
            break;
        }
        name = stem.to_string();
    }
    name.rsplit(['_', '.']).next().unwrap_or("").to_string()
}

/// File name of the next version of a scene: the last `v<digits>` of its name (after "_",
/// "." or at the start) goes up by one, with the same padding (`shot_v001.gcomp` →
/// `shot_v002.gcomp`); a name without a version gets `_v002`. A new version is a new file: a scene
/// with an older ending goes on as `.gcomp`.
pub fn next_version_name(name: &str) -> String {
    let new = adam_core::scene::renewed(Path::new(name));
    let name = &*new.to_string_lossy();
    let (stem, ext) = {
        let mut stem = name;
        while let Some((s, e)) = stem.rsplit_once('.') {
            if s.is_empty() || e.is_empty() || !e.chars().all(|c| c.is_ascii_alphabetic()) {
                break;
            }
            stem = s;
        }
        (stem, &name[stem.len()..])
    };
    let b = stem.as_bytes();
    let mut found = None;
    for i in 0..b.len() {
        if (b[i] == b'v' || b[i] == b'V') && (i == 0 || b[i - 1] == b'_' || b[i - 1] == b'.') {
            let n = b[i + 1..].iter().take_while(|c| c.is_ascii_digit()).count();
            if n > 0 {
                found = Some((i + 1, i + 1 + n));
            }
        }
    }
    match found {
        Some((a, e)) => {
            let digits = &stem[a..e];
            let v: u64 = digits.parse().unwrap_or(0) + 1;
            format!("{}{:0w$}{}{ext}", &stem[..a], v, &stem[e..], w = digits.len())
        }
        None => format!("{stem}_v002{ext}"),
    }
}

/// Path of the next version of scene `path` (same folder).
pub fn next_version(path: &Path) -> PathBuf {
    let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    path.with_file_name(next_version_name(&name))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(name: &str) -> Option<String> {
        match name {
            "SHOT" => Some("sh010".into()),
            "ROOT" => Some("X:/SHOWS".into()),
            "d" => Some("BAD".into()),
            _ => None,
        }
    }

    fn studio() -> Vec<(String, String)> {
        parse_map("X:/=/mnt/studio/")
    }

    #[test]
    fn every_windows_network_spelling_is_caught() {
        let trusted = trusted_hosts_with(&[], "", "nas", true);
        // the forms the review found getting through: all refused, whatever their case
        for pre in [
            r"\\", r"\\?\UNC\", r"\\?\unc\", r"\\.\UNC\", r"\\?\Unc\", r"\\.\Unc\", r"\??\UNC\", r"\??\Unc\",
            r"\\?\GLOBALROOT\Device\Mup\", r"\\.\GLOBALROOT\Device\Mup\", r"\\?\GLOBAL\UNC\", "//?/Unc/", "//./GLOBALROOT/Device/Mup/",
        ] {
            let p = format!(r"{pre}evil.example\s\x.exr");
            assert!(guard_network(p.clone(), &trusted, true).starts_with(BLOCKED), "{p}");
        }
        // a trusted machine through a long UNC form, and local long paths, open
        assert!(!guard_network(r"\\?\Unc\NAS\s\x.exr".into(), &trusted, true).starts_with(BLOCKED));
        for p in [r"\\?\C:\long\a.exr", r"\??\D:\a.exr", "//./c:/a.exr", "X:/a.exr", "shots/a.exr"] {
            assert_eq!(guard_network(p.into(), &trusted, true), p);
        }
        // the unknown machine `?` can never be trusted
        assert!(!trusted_hosts_with(&[], "?", "", true).contains(&"?".to_string()));
        // Linux and macOS: `//mnt/x` is a local path
        assert_eq!(guard_network("//mnt/x/a.exr".into(), &trusted, false), "//mnt/x/a.exr");
    }

    /// The machine of the scene the user opened is trusted (its relative and absolute paths).
    #[cfg(windows)]
    #[test]
    fn the_scene_machine_is_trusted() {
        let scene = Path::new("//scenehost-test/shows/sh010");
        assert!(!resolve("//scenehost-test/shows/plates/a.exr", Some(scene)).starts_with(BLOCKED));
        assert!(!resolve("plates/a.exr", Some(scene)).starts_with(BLOCKED));
        assert!(resolve("//scenehost-test/shows/plates/a.exr", None).starts_with(BLOCKED));
        set_scene_files(&["//scenehost-test/shows/sh010/sh010_v01.adam"]);
        assert!(!resolve("//scenehost-test/shows/plates/a.exr", None).starts_with(BLOCKED));
        set_scene_files::<&str>(&[]);
    }

    #[test]
    fn untrusted_network_machines_are_refused() {
        let trusted = trusted_hosts_with(&parse_map("//nas/projects/=/mnt/projects/"), "render01", r"Studio-Files; \\backup", true);
        // a share of the table, the environment list, the Settings list (any case, leading \\)
        assert_eq!(guard_network("//nas/projects/a.exr".into(), &trusted, true), "//nas/projects/a.exr");
        assert_eq!(guard_network(r"\\RENDER01\out\a.exr".into(), &trusted, true), r"\\RENDER01\out\a.exr");
        assert_eq!(guard_network("//studio-files/x".into(), &trusted, true), "//studio-files/x");
        assert_eq!(guard_network("//backup/x".into(), &trusted, true), "//backup/x");
        // anything else on the network: refused, its machine named
        let leak = guard_network(r"\\jdoe.attacker.example\s\x.exr".into(), &trusted, true);
        assert!(leak.starts_with(BLOCKED), "{leak}");
        assert_eq!(blocked_host(&leak).as_deref(), Some("jdoe.attacker.example"));
        assert!(guard_network("//?/UNC/evil/s/x.exr".into(), &trusted, true).starts_with(BLOCKED));
        // local, drive and long local paths are never network paths
        for p in ["X:/SHOWS/a.exr", "/mnt/studio/a.exr", "shots/a.exr", "//?/C:/long/a.exr"] {
            assert_eq!(guard_network(p.into(), &trusted, true), p);
        }
        assert_eq!(blocked_host("X:/a.exr"), None);
        // the refused path keeps only the machine's name: nothing left to open
        assert_eq!(leak, format!("{BLOCKED}jdoe.attacker.example"));
        assert!(!leak.contains('\\') && !leak.contains('/'));
    }

    #[test]
    fn variables() {
        assert_eq!(expand_with("$ROOT/$SHOT/a.exr", &env), "X:/SHOWS/sh010/a.exr");
        assert_eq!(expand_with("${ROOT}/${SHOT}_v1/a.exr", &env), "X:/SHOWS/sh010_v1/a.exr");
        assert_eq!(expand_with("%ROOT%/%SHOT%/a.exr", &env), "X:/SHOWS/sh010/a.exr");
        // unknown variables stay as written
        assert_eq!(expand_with("$NOPE/${NOPE}/%NOPE%/a", &env), "$NOPE/${NOPE}/%NOPE%/a");
        // frame numbers are not variables
        assert_eq!(expand_with("$ROOT/a.$F4.exr", &env), "X:/SHOWS/a.$F4.exr");
        assert_eq!(expand_with("a.$F.exr", &env), "a.$F.exr");
        assert_eq!(expand_with("a.%04d.exr", &env), "a.%04d.exr");
        assert_eq!(expand_with("a_%d_%SHOT%.exr", &env), "a_%d_sh010.exr");
        assert_eq!(expand_with("50%_é$", &env), "50%_é$");
    }

    #[test]
    fn share_table_both_ways() {
        let t = studio();
        // Linux: the Windows drive goes to the share's mount point (drive letter in any case)
        assert_eq!(remap_with("X:/SHOWS/a.exr", &t, false), "/mnt/studio/SHOWS/a.exr");
        assert_eq!(remap_with("x:\\SHOWS\\a.exr", &t, false), "/mnt/studio/SHOWS/a.exr");
        assert_eq!(remap_with("/mnt/studio/SHOWS/a.exr", &t, false), "/mnt/studio/SHOWS/a.exr");
        // Windows: the mount point goes to the drive; Linux paths keep their case
        assert_eq!(remap_with("/mnt/studio/SHOWS/a.exr", &t, true), "X:/SHOWS/a.exr");
        assert_eq!(remap_with("/mnt/STUDIO/a.exr", &t, true), "/mnt/STUDIO/a.exr");
        assert_eq!(remap_with("X:/SHOWS/a.exr", &t, true), "X:/SHOWS/a.exr");
        // whole folder names only
        assert_eq!(remap_with("/mnt/studio2/a.exr", &t, true), "/mnt/studio2/a.exr");
        assert_eq!(remap_with("/mnt/studio", &t, true), "X:");
        // ordered: the first matching entry wins
        let t = parse_map("Y:/=/mnt/other/; X:/lib=/opt/lib\nX:/=/mnt/studio/");
        assert_eq!(t.len(), 3);
        assert_eq!(remap_with("X:/lib/a", &t, false), "/opt/lib/a");
        assert_eq!(remap_with("X:/library/a", &t, false), "/mnt/studio/library/a");
        assert_eq!(remap_with("/mnt/other/b", &t, true), "Y:/b");
        // two prefixes of the same system: from left to right
        let t = parse_map("/old/root=/new/root");
        assert_eq!(remap_with("/old/root/a", &t, false), "/new/root/a");
        assert!(parse_map(" ; =x; a= ;").is_empty());
    }

    #[test]
    fn relative_to_the_scene() {
        assert_eq!(join_relative("plates/a.exr", "X:/SHOWS/sh010"), "X:/SHOWS/sh010/plates/a.exr");
        assert_eq!(join_relative("./plates/a.exr", "X:\\SHOWS\\sh010\\"), "X:/SHOWS/sh010/plates/a.exr");
        assert_eq!(join_relative("../sh020/a.exr", "/mnt/studio/SHOWS/sh010"), "/mnt/studio/SHOWS/sh020/a.exr");
        assert_eq!(join_relative("../../../../a.exr", "X:/P/s"), "X:/a.exr");
        assert_eq!(join_relative("../../a.exr", "/P"), "/a.exr");
        assert_eq!(join_relative("a.exr", "//server/share/dir"), "//server/share/dir/a.exr");
        let t = studio();
        let dir = Path::new("X:/SHOWS/sh010");
        assert_eq!(resolve_with("plates/a.####.exr", Some(dir), &t, true, &env), "X:/SHOWS/sh010/plates/a.####.exr");
        // on Linux, the scene folder itself goes through the table
        assert_eq!(resolve_with("../sh020/a.exr", Some(dir), &t, false, &env), "/mnt/studio/SHOWS/sh020/a.exr");
        // absolute paths of either system are not relative; no scene folder: unchanged
        assert_eq!(resolve_with("/mnt/studio/a.exr", Some(dir), &t, true, &env), "X:/a.exr");
        assert_eq!(resolve_with("plates/a.exr", None, &t, true, &env), "plates/a.exr");
        // variables, then the table, then the scene folder; resolving twice changes nothing
        let once = resolve_with("$ROOT/$SHOT/a.exr", Some(dir), &t, false, &env);
        assert_eq!(once, "/mnt/studio/SHOWS/sh010/a.exr");
        assert_eq!(resolve_with(&once, Some(dir), &t, false, &env), once);
        assert_eq!(resolve_with("", Some(dir), &t, false, &env), "");
    }

    #[test]
    fn keys_follow_the_system() {
        assert_eq!(key_for("X:\\Shot\\A.exr", true), "x:/shot/a.exr");
        assert_eq!(key_for("/mnt/Shot/A.exr", false), "/mnt/Shot/A.exr");
        assert_ne!(key_for("/mnt/a.exr", false), key_for("/mnt/A.exr", false));
    }

    #[test]
    fn versions() {
        assert_eq!(scene_version("X:/SHOWS/DEMO/02_SCENE/seq_SHB/seq_SHB_v22.scn"), "v22");
        assert_eq!(scene_version("seq_SHB_v03.adam.ron"), "v03");
        assert_eq!(scene_version("seq_SHB_v03.gcomp"), "v03");
        assert_eq!(next_version_name("shot_v001.GComp"), "shot_v002.gcomp");
        assert_eq!(next_version_name("shot"), "shot_v002.gcomp");
        assert_eq!(next_version_name("shot_v001.adam"), "shot_v002.gcomp");
        assert_eq!(next_version_name("shot_v009.adam"), "shot_v010.gcomp");
        assert_eq!(next_version_name("shot_v99.adam"), "shot_v100.gcomp");
        assert_eq!(next_version_name("shot.V3.adam"), "shot.V4.gcomp");
        assert_eq!(next_version_name("shot_v003_comp.adam"), "shot_v004_comp.gcomp");
        assert_eq!(next_version_name("v1_shot_v012.adam.ron"), "v1_shot_v013.gcomp");
        assert_eq!(next_version_name("dev_shot.adam"), "dev_shot_v002.gcomp");
        assert_eq!(next_version_name("review.adam"), "review_v002.gcomp");
        assert_eq!(next_version(Path::new("X:/a/sh_v01.adam")), PathBuf::from("X:/a/sh_v02.gcomp"));
    }
}
