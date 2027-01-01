//! Memory asked for on purpose to learn whether it is there (`try_reserve` before reading a
//! file whose size it gives, say): a refusal there is an answer, not the program running out
//! of memory. The window's allocator reports every refused request as out of memory and stops
//! the program; it asks `probing()` first.

use std::cell::Cell;

thread_local! {
    static PROBING: Cell<bool> = const { Cell::new(false) };
}

/// Puts the flag back as it was, even when the probe panics.
struct Restore(bool);

impl Drop for Restore {
    fn drop(&mut self) {
        let was = self.0;
        let _ = PROBING.try_with(|p| p.set(was));
    }
}

/// Runs `f`, whose allocations may be refused on purpose: a refusal inside is not reported as
/// running out of memory.
pub fn fallible<T>(f: impl FnOnce() -> T) -> T {
    let _restore = Restore(PROBING.try_with(|p| p.replace(true)).unwrap_or(false));
    f()
}

/// Whether this thread is inside `fallible` (read by the allocator: allocates nothing).
pub fn probing() -> bool {
    PROBING.try_with(Cell::get).unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The flag holds inside a probe only, nested ones included, on its own thread, and is put
    /// back after a probe that panics.
    #[test]
    fn the_flag_holds_inside_a_probe_only() {
        assert!(!probing());
        let inside = fallible(|| (probing(), fallible(probing), probing()));
        assert_eq!(inside, (true, true, true));
        assert!(!probing());
        assert!(!fallible(|| std::thread::spawn(probing).join().unwrap()), "another thread is not probing");
        let _ = std::panic::catch_unwind(|| fallible(|| panic!("probe failed")));
        assert!(!probing());
        assert!(fallible(|| Vec::<u8>::new().try_reserve_exact(usize::MAX / 2).is_err()));
    }
}
