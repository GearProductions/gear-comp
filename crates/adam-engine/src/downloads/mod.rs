//! Files fetched over HTTPS for the models of the matte, the Auto Cryptomatte and the trackers
//! (feature `downloads`): resumed, verified, with the user's Hugging Face token where the
//! repository asks for one.
//!
//! - `download`: one file, resumed and verified;
//! - `secrets`: the token in the system's keychain.

pub mod download;
#[cfg(test)]
mod fake;
pub mod secrets;

use std::sync::atomic::AtomicBool;
use std::sync::{mpsc, Arc};

/// What a download tells the interface while it runs.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// Bytes done, the total when known, the rate per second measured over the last seconds.
    Progress { done: u64, total: Option<u64>, rate: f64 },
    /// A line for the log.
    Line(String),
}

/// Raised by the interface to stop a download at its next chunk.
pub type Cancel = Arc<AtomicBool>;
/// Where a download sends its events.
pub type Sink = mpsc::Sender<Event>;

/// A size as people read it: "21.5 GB", "250 MB".
pub fn human_size(bytes: u64) -> String {
    let b = bytes as f64;
    if b >= 1e9 {
        format!("{:.1} GB", b / 1e9)
    } else if b >= 1e6 {
        format!("{:.0} MB", b / 1e6)
    } else if b >= 1e3 {
        format!("{:.0} kB", b / 1e3)
    } else {
        format!("{bytes} bytes")
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn sizes_as_people_read_them() {
        for (bytes, text) in [(21_500_000_000, "21.5 GB"), (1_308_756_416, "1.3 GB"), (250_000_000, "250 MB"), (15_400_000, "15 MB"), (512_000, "512 kB"), (12, "12 bytes")] {
            assert_eq!(super::human_size(bytes), text);
        }
    }
}
