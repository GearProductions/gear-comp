//! Versions of add-ons and of applications: `major.minor.patch`, with an optional pre-release
//! part after a dash (`0.3.0-beta.6`). Ordered as semantic versioning orders them: a pre-release
//! comes before its release.

use std::cmp::Ordering;
use std::fmt;
use std::str::FromStr;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Version {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    /// The pre-release part without its dash; empty for a release.
    pub pre: String,
}

impl Version {
    pub fn new(major: u64, minor: u64, patch: u64) -> Version {
        Version {
            major,
            minor,
            patch,
            pre: String::new(),
        }
    }

    /// Reads `major.minor.patch[-pre]`. Build metadata (`+...`) is refused: two packages that
    /// differ only by it could not be told apart in an install folder.
    pub fn parse(text: &str) -> Result<Version, String> {
        let bad = |why: &str| format!("\"{text}\" is not a version ({why}); write major.minor.patch, for example 1.2.0 or 1.2.0-beta.1");
        if text.contains('+') {
            return Err(bad("no '+' part"));
        }
        let (core, pre) = match text.split_once('-') {
            Some((c, p)) => (c, p),
            None => (text, ""),
        };
        let parts: Vec<&str> = core.split('.').collect();
        if parts.len() != 3 {
            return Err(bad("three numbers are needed"));
        }
        let mut n = [0u64; 3];
        for (i, p) in parts.iter().enumerate() {
            if p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()) {
                return Err(bad("each part is a number"));
            }
            if p.len() > 1 && p.starts_with('0') {
                return Err(bad("no leading zero"));
            }
            n[i] = p.parse::<u64>().map_err(|_| bad("a number is too large"))?;
        }
        if text.contains('-') {
            if pre.is_empty() {
                return Err(bad("nothing after the dash"));
            }
            for id in pre.split('.') {
                if id.is_empty() || !id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
                    return Err(bad("the pre-release part is made of letters, digits, '-' and '.'"));
                }
            }
        }
        Ok(Version {
            major: n[0],
            minor: n[1],
            patch: n[2],
            pre: pre.to_string(),
        })
    }

    pub fn is_prerelease(&self) -> bool {
        !self.pre.is_empty()
    }
}

/// Orders two pre-release parts, one dot-separated identifier at a time: numbers by value and
/// before words, words by their ASCII order, the shorter list first when one starts the other.
fn cmp_pre(a: &str, b: &str) -> Ordering {
    let mut ia = a.split('.');
    let mut ib = b.split('.');
    loop {
        match (ia.next(), ib.next()) {
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(x), Some(y)) => {
                let nx = x.bytes().all(|c| c.is_ascii_digit()).then(|| x.trim_start_matches('0'));
                let ny = y.bytes().all(|c| c.is_ascii_digit()).then(|| y.trim_start_matches('0'));
                let o = match (nx, ny) {
                    // digits only, compared by length then text: any size of number
                    (Some(x), Some(y)) => x.len().cmp(&y.len()).then_with(|| x.cmp(y)),
                    (Some(_), None) => Ordering::Less,
                    (None, Some(_)) => Ordering::Greater,
                    (None, None) => x.cmp(y),
                };
                if o != Ordering::Equal {
                    return o;
                }
            }
        }
    }
}

impl Ord for Version {
    fn cmp(&self, other: &Version) -> Ordering {
        (self.major, self.minor, self.patch)
            .cmp(&(other.major, other.minor, other.patch))
            .then_with(|| match (self.pre.is_empty(), other.pre.is_empty()) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                (false, false) => cmp_pre(&self.pre, &other.pre),
            })
    }
}

impl PartialOrd for Version {
    fn partial_cmp(&self, other: &Version) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)?;
        if !self.pre.is_empty() {
            write!(f, "-{}", self.pre)?;
        }
        Ok(())
    }
}

impl FromStr for Version {
    type Err = String;
    fn from_str(s: &str) -> Result<Version, String> {
        Version::parse(s)
    }
}

impl serde::Serialize for Version {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}

impl<'de> serde::Deserialize<'de> for Version {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Version, D::Error> {
        let s = String::deserialize(d)?;
        Version::parse(&s).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(s: &str) -> Version {
        Version::parse(s).unwrap()
    }

    #[test]
    fn reads_and_writes() {
        for s in ["0.0.0", "1.2.3", "10.20.30", "0.3.0-beta.6", "1.0.0-rc-1.x"] {
            assert_eq!(v(s).to_string(), s);
        }
    }

    #[test]
    fn refuses_what_is_not_a_version() {
        for s in [
            "",
            "1",
            "1.2",
            "1.2.3.4",
            "1.2.x",
            "01.2.3",
            "1.2.3-",
            "1.2.3-a..b",
            "1.2.3+build",
            "v1.2.3",
            " 1.2.3",
            "1.2.3-β",
            "1.-2.3",
            "99999999999999999999999.0.0",
        ] {
            assert!(Version::parse(s).is_err(), "{s:?} should be refused");
        }
    }

    #[test]
    fn orders_as_semantic_versioning_does() {
        let order = [
            "0.9.9",
            "1.0.0-alpha",
            "1.0.0-alpha.1",
            "1.0.0-alpha.beta",
            "1.0.0-beta",
            "1.0.0-beta.2",
            "1.0.0-beta.11",
            "1.0.0-rc.1",
            "1.0.0",
            "1.0.1",
            "1.1.0",
            "2.0.0",
        ];
        for w in order.windows(2) {
            assert!(v(w[0]) < v(w[1]), "{} should come before {}", w[0], w[1]);
        }
        assert_eq!(v("1.0.0-beta.2").cmp(&v("1.0.0-beta.2")), Ordering::Equal);
    }
}
