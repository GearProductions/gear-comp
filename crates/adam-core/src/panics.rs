//! Panics Gear Comp recovers from on purpose (an AI model answering in an unexpected way, an install
//! step), told apart from crashes: the crash report (gear-comp's panic hook) ends the process
//! after a crash, so the memory and the graphics card are given back to Windows at once, and
//! leaves the process alone while a recoverable call runs (its panic: one line of the session log).
//!
//! The count is the whole process's, not a thread's: a recoverable call may run its work on
//! other threads (a pool), whose panic comes back to it. While one runs, a panic elsewhere is
//! reported but does not end the process (as before this module).

use std::sync::atomic::{AtomicUsize, Ordering};

static RECOVERING: AtomicUsize = AtomicUsize::new(0);

/// Runs `f`; a panic inside it comes back as `Err` instead of ending the process.
pub fn recoverable<T>(f: impl FnOnce() -> T) -> std::thread::Result<T> {
    RECOVERING.fetch_add(1, Ordering::SeqCst);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    RECOVERING.fetch_sub(1, Ordering::SeqCst);
    r
}

/// A recoverable call is running somewhere in the process.
pub fn recovering() -> bool {
    RECOVERING.load(Ordering::SeqCst) > 0
}

/// The message of a panic's payload.
pub fn message(p: &(dyn std::any::Any + Send)) -> Option<String> {
    p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_recoverable_panic_comes_back_and_the_count_returns_to_zero() {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let r = recoverable(|| -> u32 {
            assert!(recovering());
            panic!("boom")
        });
        std::panic::set_hook(prev);
        assert_eq!(message(r.unwrap_err().as_ref()).as_deref(), Some("boom"));
        assert!(!recovering());
        assert_eq!(recoverable(|| 7).unwrap(), 7);
    }
}
