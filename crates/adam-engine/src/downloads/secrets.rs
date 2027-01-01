//! The Hugging Face token, kept in the system's keychain (Windows Credential Manager, the macOS
//! Keychain, the kernel keyring on Linux) under an entry of Gear Comp's. Never written to a file
//! or a log; `HF_TOKEN` in the environment takes precedence, for studios that set it.

// The keychain entries' service.
const SERVICE: &str = "Gear Comp";
const USER: &str = "huggingface";

fn env_token(names: &[&str]) -> Option<String> {
    names.iter().find_map(|n| std::env::var(n).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()))
}

fn store(user: &str, token: &str) -> Result<(), String> {
    let token = token.trim();
    if token.is_empty() {
        return Err("The token is empty".into());
    }
    sys::write(user, token)
}

/// The token to use: `HF_TOKEN` when set, else the keychain's.
pub fn hf_token() -> Option<String> {
    env_token(&["HF_TOKEN"]).or_else(|| sys::read(USER).ok().flatten())
}

/// Whether the keychain holds a token (the one [`forget_hf_token`] removes).
pub fn hf_token_kept() -> bool {
    sys::read(USER).is_ok_and(|t| t.is_some())
}

pub fn store_hf_token(token: &str) -> Result<(), String> {
    store(USER, token)
}

pub fn forget_hf_token() -> Result<(), String> {
    sys::delete(USER)
}

/// Can this system keep a secret? False where no keychain answers (a Linux without keyutils,
/// a locked-down session): the token then lives in `HF_TOKEN` only.
pub fn keychain_available() -> bool {
    sys::available()
}

#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
mod sys {
    use super::SERVICE;
    use keyring::{Entry, Error};

    fn entry(user: &str) -> Result<Entry, String> {
        Entry::new(SERVICE, user).map_err(|e| format!("The system's keychain is not available ({e})"))
    }

    pub fn read(user: &str) -> Result<Option<String>, String> {
        match entry(user)?.get_password() {
            Ok(p) => Ok(Some(p)),
            Err(Error::NoEntry) => Ok(None),
            Err(e) => Err(format!("The system's keychain could not be read ({e})")),
        }
    }

    pub fn write(user: &str, value: &str) -> Result<(), String> {
        entry(user)?.set_password(value).map_err(|e| format!("The system's keychain refused the token ({e})"))
    }

    pub fn delete(user: &str) -> Result<(), String> {
        match entry(user)?.delete_credential() {
            Ok(()) | Err(Error::NoEntry) => Ok(()),
            Err(e) => Err(format!("The system's keychain could not forget the token ({e})")),
        }
    }

    pub fn available() -> bool {
        matches!(entry("probe").map(|e| e.get_password()), Ok(Ok(_)) | Ok(Err(Error::NoEntry)))
    }
}

#[cfg(not(any(windows, target_os = "macos", target_os = "linux")))]
mod sys {
    const NONE: &str = "This system has no keychain Gear Comp can use: set the HF_TOKEN environment variable instead";

    pub fn read(_user: &str) -> Result<Option<String>, String> {
        Ok(None)
    }

    pub fn write(_user: &str, _value: &str) -> Result<(), String> {
        Err(NONE.into())
    }

    pub fn delete(_user: &str) -> Result<(), String> {
        Ok(())
    }

    pub fn available() -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Store, read back, forget, under a test-only entry; a keychain that refuses (a session
    /// without one) skips the test rather than failing it.
    #[test]
    fn store_read_forget() {
        let user = "huggingface-test";
        if let Err(e) = sys::write(user, "hf_test_value_123") {
            eprintln!("keychain unavailable here: {e}: skipped");
            assert!(!keychain_available() || cfg!(target_os = "linux"));
            return;
        }
        assert!(keychain_available());
        assert_eq!(sys::read(user).unwrap().as_deref(), Some("hf_test_value_123"));
        sys::write(user, "hf_second").unwrap();
        assert_eq!(sys::read(user).unwrap().as_deref(), Some("hf_second"));
        sys::delete(user).unwrap();
        assert_eq!(sys::read(user).unwrap(), None);
        sys::delete(user).unwrap();
        assert!(store_hf_token("   ").is_err() && store_hf_token("").is_err());
    }
}
