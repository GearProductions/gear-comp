//! What differs between systems: the platform's name in a manifest, and where the folders are.
//! Every environment variable and every system folder the crate reads is in this file.

use std::path::PathBuf;

/// A system and processor an add-on can carry files for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Platform {
    WindowsX86_64,
    LinuxX86_64,
    LinuxAarch64,
    MacosAarch64,
    MacosX86_64,
}

impl Platform {
    pub const ALL: [Platform; 5] = [
        Platform::WindowsX86_64,
        Platform::LinuxX86_64,
        Platform::LinuxAarch64,
        Platform::MacosAarch64,
        Platform::MacosX86_64,
    ];

    /// The name used as a key in manifests, in index files and in package names.
    pub fn key(self) -> &'static str {
        match self {
            Platform::WindowsX86_64 => "windows-x86_64",
            Platform::LinuxX86_64 => "linux-x86_64",
            Platform::LinuxAarch64 => "linux-aarch64",
            Platform::MacosAarch64 => "macos-aarch64",
            Platform::MacosX86_64 => "macos-x86_64",
        }
    }

    pub fn from_key(key: &str) -> Option<Platform> {
        Platform::ALL.into_iter().find(|p| p.key() == key)
    }

    /// The platform this program was built for; `None` on a system no add-on can name.
    pub fn current() -> Option<Platform> {
        let os = std::env::consts::OS;
        let arch = std::env::consts::ARCH;
        match (os, arch) {
            ("windows", "x86_64") => Some(Platform::WindowsX86_64),
            ("linux", "x86_64") => Some(Platform::LinuxX86_64),
            ("linux", "aarch64") => Some(Platform::LinuxAarch64),
            ("macos", "aarch64") => Some(Platform::MacosAarch64),
            ("macos", "x86_64") => Some(Platform::MacosX86_64),
            _ => None,
        }
    }
}

impl std::fmt::Display for Platform {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.key())
    }
}

/// The name of the variable that lists development folders (a path list, as `PATH` is).
pub const DEV_VARIABLE: &str = "GEAR_ADDONS";

/// The folders of `GEAR_ADDONS`, in order. Empty entries are dropped.
pub fn dev_roots() -> Vec<PathBuf> {
    match std::env::var_os(DEV_VARIABLE) {
        Some(list) => std::env::split_paths(&list).filter(|p| !p.as_os_str().is_empty()).collect(),
        None => Vec::new(),
    }
}

fn absolute_var(name: &str) -> Option<PathBuf> {
    let p = PathBuf::from(std::env::var_os(name)?);
    p.is_absolute().then_some(p)
}

/// The per-user folder shared by all Gear applications, where installs go.
/// Windows: `%LOCALAPPDATA%\Gear\addons`. macOS: `~/Library/Application Support/Gear/addons`.
/// Elsewhere: `$XDG_DATA_HOME/gear/addons`, or `~/.local/share/gear/addons`.
pub fn user_root() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        let base = absolute_var("LOCALAPPDATA").or_else(|| absolute_var("USERPROFILE").map(|p| p.join("AppData").join("Local")))?;
        Some(base.join("Gear").join("addons"))
    }
    #[cfg(target_os = "macos")]
    {
        Some(
            absolute_var("HOME")?
                .join("Library")
                .join("Application Support")
                .join("Gear")
                .join("addons"),
        )
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        let base = absolute_var("XDG_DATA_HOME").or_else(|| absolute_var("HOME").map(|p| p.join(".local").join("share")))?;
        Some(base.join("gear").join("addons"))
    }
}

/// Marks a file as a program the user may run. Does nothing where the system has no such mark.
pub(crate) fn make_executable(path: &std::path::Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perm = std::fs::metadata(path)?.permissions();
        perm.set_mode(perm.mode() | 0o755);
        std::fs::set_permissions(path, perm)?;
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

/// Keeps a console window from opening when a window application starts a console program.
#[cfg(feature = "helper")]
pub(crate) fn no_console_window(command: &mut std::process::Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    {
        let _ = command;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_round_trip() {
        for p in Platform::ALL {
            assert_eq!(Platform::from_key(p.key()), Some(p));
        }
        assert_eq!(Platform::from_key("windows-arm"), None);
    }

    #[test]
    fn this_machine_has_a_platform_and_a_user_folder() {
        // true on every system the Gear applications are built for
        assert!(Platform::current().is_some());
        let root = user_root().expect("a per-user folder");
        assert!(root.is_absolute());
        assert!(root.ends_with("addons"));
    }
}
