//! Rules for the names found in manifests, packages and index files: paths that stay inside an
//! add-on's folder on every system, ids, and addresses.

use std::path::{Path, PathBuf};

/// Checks a path written in a manifest or found in a package: relative, with `/` between its
/// parts, and valid on Windows, Linux and macOS alike, so the same package unpacks everywhere
/// and nothing lands outside the add-on's folder.
pub fn check_relative(path: &str) -> Result<(), String> {
    let bad = |why: &str| Err(format!("\"{path}\": {why}"));
    if path.is_empty() {
        return bad("the path is empty");
    }
    if path.len() > 1024 {
        return bad("the path is longer than 1024 characters");
    }
    if path.starts_with('/') {
        return bad("the path must be relative (it starts with '/')");
    }
    if path.contains('\\') {
        return bad("write '/' between folders, not '\\'");
    }
    for part in path.split('/') {
        if part.is_empty() {
            return bad("an empty part ('//' or a '/' at the end)");
        }
        if part == "." || part == ".." {
            return bad("no '.' or '..' part: the path must stay inside the add-on's folder");
        }
        if part.len() > 255 {
            return bad("a part is longer than 255 characters");
        }
        if part
            .chars()
            .any(|c| c.is_control() || matches!(c, ':' | '*' | '?' | '"' | '<' | '>' | '|'))
        {
            return bad("a character that is not allowed in a file name on every system (: * ? \" < > | or a control character)");
        }
        if part.ends_with('.') || part.ends_with(' ') || part.starts_with(' ') {
            return bad("a part starts with a space or ends with a space or a dot");
        }
        let stem = part.split('.').next().unwrap_or("").to_ascii_lowercase();
        let device = matches!(stem.as_str(), "con" | "prn" | "aux" | "nul")
            || (stem.len() == 4 && (stem.starts_with("com") || stem.starts_with("lpt")) && stem.as_bytes()[3].is_ascii_digit());
        if device {
            return bad("a part is the name of a Windows device (con, nul, com1...)");
        }
    }
    Ok(())
}

/// Joins a checked relative path to a folder, one part at a time.
pub(crate) fn join(dir: &Path, relative: &str) -> PathBuf {
    let mut out = dir.to_path_buf();
    for part in relative.split('/') {
        out.push(part);
    }
    out
}

/// An add-on's id: `publisher.name`, for example `acme.film-tools`.
pub fn check_id(id: &str) -> Result<(), String> {
    let bad = |why: &str| Err(format!("\"{id}\" is not an add-on id (publisher.name): {why}"));
    if id.len() > 64 {
        return bad("at most 64 characters");
    }
    if id.matches('.').count() != 1 {
        return bad("use exactly one dot between publisher and name");
    }
    if !id.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'.' || b == b'-') {
        return bad("use only lowercase letters, digits and hyphens in each part");
    }
    for part in id.split('.') {
        if part.is_empty() || part.starts_with('-') || part.ends_with('-') {
            return bad("each part must start and end with a letter or digit");
        }
    }
    if !id.as_bytes()[0].is_ascii_lowercase() {
        return bad("the publisher must start with a letter");
    }
    if id.contains("--") {
        return bad("neither part may contain '--'");
    }
    Ok(())
}

/// An application's id, or the name of a kind or of a slot: lowercase letters, digits, '-', '_'
/// and '.' (`gear-comp`, `tracker.guide`), starting with a letter, at most 64 characters.
pub fn check_name(name: &str, what: &str) -> Result<(), String> {
    let ok = !name.is_empty()
        && name.len() <= 64
        && name.as_bytes()[0].is_ascii_lowercase()
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'.' || b == b'_');
    if ok {
        Ok(())
    } else {
        Err(format!(
            "\"{name}\" is not {what}: lowercase letters, digits, '-', '_' and '.', starting with a letter, at most 64 characters"
        ))
    }
}

/// True for an address a published file may have: `https://`. With `loopback`, plain `http://`
/// to this machine is accepted too (a local mirror, a test).
pub fn address_allowed(url: &str, loopback: bool) -> bool {
    if url.len() > 2000 || url.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return false;
    }
    if let Some(rest) = url.strip_prefix("https://") {
        return !rest.is_empty() && !rest.starts_with('/');
    }
    if loopback {
        if let Some(rest) = url.strip_prefix("http://") {
            let host = rest.split(['/', '?', '#']).next().unwrap_or("");
            let host = host.rsplit_once('@').map(|(_, h)| h).unwrap_or(host);
            let name = if let Some(end) = host.strip_prefix('[') {
                end.split(']').next().unwrap_or("")
            } else {
                host.split(':').next().unwrap_or("")
            };
            return matches!(name, "127.0.0.1" | "localhost" | "::1");
        }
    }
    false
}

/// A sha256 written as 64 hexadecimal digits; returned in lowercase.
pub fn check_sha256(text: &str) -> Result<String, String> {
    if text.len() == 64 && text.bytes().all(|b| b.is_ascii_hexdigit()) {
        Ok(text.to_ascii_lowercase())
    } else {
        Err(format!("\"{text}\" is not a sha256 (64 hexadecimal digits)"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relative_paths() {
        for ok in [
            "a",
            "bin/gear_decoders.dll",
            "data/workflows",
            "a b/c.d",
            "Contents/Win64/x.ofx",
            ".hidden/file",
        ] {
            assert!(check_relative(ok).is_ok(), "{ok:?} should pass");
        }
        for bad in [
            "",
            "/etc/passwd",
            "../x",
            "a/../b",
            "a/./b",
            "./a",
            "a//b",
            "a/",
            "C:/x",
            "c:x",
            "a\\b",
            "\\\\server\\share",
            "a/b:stream",
            "nul",
            "dir/NUL.txt",
            "com1",
            "a/lpt9.dat",
            "a.",
            "a /b",
            " a",
            "a\tb",
            "a*",
            "what?",
        ] {
            assert!(check_relative(bad).is_err(), "{bad:?} should be refused");
        }
        assert!(check_relative(&"x/".repeat(600)).is_err());
        assert!(check_relative("common").is_ok(), "only com followed by one digit is a device");
    }

    #[test]
    fn ids() {
        for ok in ["gear.decoders", "a.b", "acme.film-tools", "x9.y", "a-b2.3d"] {
            assert!(check_id(ok).is_ok(), "{ok:?} should pass");
        }
        for bad in [
            "",
            "ab",
            "decoders",
            "Gear.decoders",
            "gear..decoders",
            "acme.film-tools.v2",
            "a--b.tools",
            "acme.film--tools",
            "-acme.tools",
            "acme-.tools",
            ".gear",
            "gear.",
            "9gear.x",
            "gear.-x",
            "gear.x-",
            "gear decoders.x",
            "gear/x.y",
            &"a.".repeat(40),
        ] {
            assert!(check_id(bad).is_err(), "{bad:?} should be refused");
        }
    }

    #[test]
    fn addresses() {
        assert!(address_allowed("https://example.org/a.gearaddon", false));
        assert!(!address_allowed("http://example.org/a", false));
        assert!(!address_allowed("http://example.org/a", true));
        assert!(!address_allowed("http://127.0.0.1:8000/a", false));
        assert!(address_allowed("http://127.0.0.1:8000/a", true));
        assert!(address_allowed("http://localhost/a", true));
        assert!(address_allowed("http://[::1]:9/a", true));
        assert!(!address_allowed("http://127.0.0.1.example.org/a", true));
        assert!(!address_allowed("http://localhost@example.org/a", true));
        assert!(!address_allowed("https://", false));
        assert!(!address_allowed("file:///c:/x", true));
        assert!(!address_allowed("https://example.org/a b", false));
    }

    #[test]
    fn sha256_digits() {
        assert_eq!(check_sha256(&"AB".repeat(32)).unwrap(), "ab".repeat(32));
        assert!(check_sha256("abc").is_err());
        assert!(check_sha256(&"g".repeat(64)).is_err());
    }
}
