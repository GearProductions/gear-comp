//! The checks made on a downloaded installer, and running it.
//!
//! [`verify`] opens the file so that nobody can change or replace it from then on, then checks,
//! in this order: its size, its SHA-256 when the release gives one, that Windows accepts its
//! signature, and that its signer is the running program's publisher. Only the value it gives
//! back ([`Verified`], which keeps the file open) can be handed to [`launch`], so nothing that
//! was not checked is ever run.
//!
//! The installer is Gear Comp's own (Inno Setup, `installer/adam.iss`): installed per user, it
//! replaces the installed version in place. It is run with `/SILENT` (its progress window only,
//! no questions: the choices of the first install are kept), `/NORESTART` (it never restarts
//! the computer) and `/CLOSEAPPLICATIONS`. Run that way it does not start the program again
//! (its script starts it from the last page of the wizard only), so a small command does:
//! it runs the installer, waits for it, and starts the program when the installer says it
//! succeeded.

use super::sign::{same_publisher, SignError, Signer};
use super::Asset;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

/// The installer's identity in Windows' list of installed programs: `AppId` of
/// `installer/adam.iss`, with the suffix Inno Setup adds.
#[cfg_attr(not(windows), allow(dead_code))]
pub const UNINSTALL_KEY: &str = "{F7F23573-4C7F-443C-BB36-DF9241D082D8}_is1";

/// What the installer is run with.
#[cfg_attr(not(windows), allow(dead_code))]
pub const SWITCHES: &str = "/SILENT /NORESTART /CLOSEAPPLICATIONS";

/// Why a downloaded file is not run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refusal {
    /// It cannot be opened or read.
    Unreadable(String),
    /// Not the size the release announces.
    Size { expected: u64, found: u64 },
    /// Not the SHA-256 the release announces.
    Checksum,
    /// It carries no signature.
    Unsigned,
    /// Windows does not accept its signature (the code it gives).
    BadSignature(String),
    /// Validly signed, by someone else than the running program's publisher.
    OtherPublisher { installer: String, program: String },
}

/// An installer that passed every check. It keeps the file open for reading with writing and
/// deleting denied to everyone, so what was checked is what runs.
#[derive(Debug)]
pub struct Verified {
    path: PathBuf,
    file: File,
}

impl Verified {
    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// Opens a file for reading so that, while it is open, nobody can write to it, delete it or
/// rename it (Windows; elsewhere a plain open: no installer is run there).
fn open_locked(path: &Path) -> std::io::Result<File> {
    let mut o = std::fs::OpenOptions::new();
    o.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        o.share_mode(1); // FILE_SHARE_READ: others may read, not write or delete
    }
    o.open(path)
}

/// Checks the downloaded `path` against the release's `asset` and the running program's
/// `publisher`.
pub fn verify(asset: &Asset, path: &Path, publisher: &Signer) -> Result<Verified, Refusal> {
    verify_with(asset, path, publisher, super::sign::signer_of)
}

/// [`verify`] with the reading of signatures given (the tests' way in; the program only calls
/// [`verify`]).
fn verify_with(asset: &Asset, path: &Path, publisher: &Signer, signer_of: impl Fn(&Path) -> Result<Signer, SignError>) -> Result<Verified, Refusal> {
    let mut file = open_locked(path).map_err(|e| Refusal::Unreadable(e.to_string()))?;
    let found = file.metadata().map_err(|e| Refusal::Unreadable(e.to_string()))?.len();
    if found != asset.size {
        return Err(Refusal::Size { expected: asset.size, found });
    }
    if let Some(expected) = asset.sha256 {
        let mut hash = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = file.read(&mut buf).map_err(|e| Refusal::Unreadable(e.to_string()))?;
            if n == 0 {
                break;
            }
            hash.update(&buf[..n]);
        }
        if hash.finalize().as_slice() != expected {
            return Err(Refusal::Checksum);
        }
    }
    let signer = match signer_of(path) {
        Ok(s) => s,
        Err(SignError::Unsigned) | Err(SignError::Unsupported) => return Err(Refusal::Unsigned),
        Err(SignError::Untrusted(why)) => return Err(Refusal::BadSignature(why)),
    };
    if !same_publisher(&signer, publisher) {
        return Err(Refusal::OtherPublisher { installer: signer.name, program: publisher.name.clone() });
    }
    Ok(Verified { path: path.to_path_buf(), file })
}

/// Is `exe` the copy the installer put in place? `installed`: the folder Windows' list of
/// installed programs gives for it. Compared without case and whatever the slashes; the paths
/// are Windows paths and are read as text, so that the answer is the same on every system.
pub fn runs_installed_copy(exe: &Path, installed: Option<&Path>) -> bool {
    let key = |p: &Path| p.to_string_lossy().replace('\\', "/").trim_end_matches('/').to_lowercase();
    let Some(installed) = installed.map(key).filter(|k| !k.is_empty()) else {
        return false;
    };
    let exe = key(exe);
    exe.rsplit_once('/').is_some_and(|(dir, _)| dir.trim_end_matches('/') == installed)
}

/// The folder the installer last installed into, for this user (nothing: never installed, or
/// another system).
pub fn installed_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        use windows::core::{w, HSTRING};
        use windows::Win32::System::Registry::{RegGetValueW, HKEY_CURRENT_USER, RRF_RT_REG_SZ};
        let key = HSTRING::from(format!("Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\{UNINSTALL_KEY}"));
        let mut buf = [0u16; 1024];
        let mut size = (buf.len() * 2) as u32;
        // SAFETY: the buffer and its size in bytes are passed together; the text read is cut
        // at the size Windows wrote
        let r = unsafe { RegGetValueW(HKEY_CURRENT_USER, &key, w!("InstallLocation"), RRF_RT_REG_SZ, None, Some(buf.as_mut_ptr() as *mut _), Some(&mut size)) };
        if r.is_err() {
            return None;
        }
        let text = String::from_utf16_lossy(&buf[..(size as usize / 2).saturating_sub(1)]);
        (!text.trim().is_empty()).then(|| PathBuf::from(text.trim()))
    }
    #[cfg(not(windows))]
    None
}

/// The command that runs the installer, then the program when the installer succeeded. Both
/// paths come from the environment of the command (`GEARCOMP_SETUP`, `GEARCOMP_APP`), inside
/// quotes: no character of a path is ever read as part of the command.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn command_line() -> String {
    format!(r#""%GEARCOMP_SETUP%" {SWITCHES} && start "" "%GEARCOMP_APP%""#)
}

/// Runs the verified installer and, once it has succeeded, `app` again. Returns as soon as the
/// command is started: the caller then closes the program, which the installer replaces.
#[cfg(windows)]
pub fn launch(installer: Verified, app: &Path) -> std::io::Result<()> {
    use std::os::windows::io::AsRawHandle;
    use std::os::windows::process::CommandExt;
    use windows::Win32::Foundation::{SetHandleInformation, HANDLE, HANDLE_FLAG_INHERIT};
    use windows::Win32::System::SystemInformation::GetSystemDirectoryW;

    let mut buf = [0u16; 512];
    // SAFETY: the buffer is ours; the count returned is what was written
    let n = unsafe { GetSystemDirectoryW(Some(&mut buf)) } as usize;
    if n == 0 || n >= buf.len() {
        return Err(std::io::Error::other("the system folder is not known"));
    }
    let shell = PathBuf::from(String::from_utf16_lossy(&buf[..n])).join("cmd.exe");
    // the command inherits the open file: it stays out of anyone's reach for as long as the
    // command lives, that is until the installer has ended
    // SAFETY: the handle is the open file's, alive until the end of this function
    unsafe { SetHandleInformation(HANDLE(installer.file.as_raw_handle()), HANDLE_FLAG_INHERIT.0, HANDLE_FLAG_INHERIT) }.map_err(|e| std::io::Error::other(e.to_string()))?;
    let mut cmd = std::process::Command::new(shell);
    // /D: no AutoRun command; /V:OFF: no `!` expansion; /S /C "…": the line as it is
    cmd.raw_arg("/D /V:OFF /S /C").raw_arg(format!("\"{}\"", command_line()));
    cmd.env("GEARCOMP_SETUP", &installer.path).env("GEARCOMP_APP", app);
    if let Some(dir) = app.parent() {
        cmd.current_dir(dir);
    }
    cmd.stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null());
    cmd.creation_flags(0x0800_0000 | 0x0000_0200); // CREATE_NO_WINDOW, CREATE_NEW_PROCESS_GROUP
    cmd.spawn().map(|_| ())
}

#[cfg(not(windows))]
pub fn launch(_installer: Verified, _app: &Path) -> std::io::Result<()> {
    Err(std::io::Error::other("no installer is run on this system"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_file(name: &str, bytes: &[u8]) -> PathBuf {
        let p = std::env::temp_dir().join(format!("adam-install-test-{}-{name}", std::process::id()));
        std::fs::write(&p, bytes).unwrap();
        p
    }

    fn gear() -> Signer {
        Signer { subject: b"CN=Gear, C=FR".to_vec(), name: "Gear".into() }
    }

    fn asset(bytes: &[u8], with_sum: bool) -> Asset {
        let sum: [u8; 32] = Sha256::digest(bytes).into();
        Asset { name: super::super::INSTALLER_NAME.into(), url: String::new(), size: bytes.len() as u64, sha256: with_sum.then_some(sum) }
    }

    /// Each check refuses on its own, in order: a file of the wrong size is refused before its
    /// checksum is looked at, a wrong checksum before its signature, and so on.
    #[test]
    fn each_check_refuses_in_its_turn() {
        let bytes = b"an installer, for the test".to_vec();
        let path = temp_file("checks", &bytes);
        let never = |_: &Path| -> Result<Signer, SignError> { panic!("the signature is not read before the size and the checksum pass") };
        let by_gear = |_: &Path| Ok(gear());

        // size
        let wrong_size = Asset { size: bytes.len() as u64 + 1, ..asset(&bytes, true) };
        assert_eq!(verify_with(&wrong_size, &path, &gear(), never).unwrap_err(), Refusal::Size { expected: bytes.len() as u64 + 1, found: bytes.len() as u64 });
        // checksum
        let wrong_sum = Asset { sha256: Some([7; 32]), ..asset(&bytes, true) };
        assert_eq!(verify_with(&wrong_sum, &path, &gear(), never).unwrap_err(), Refusal::Checksum);
        // signature: none, one Windows refuses, someone else's
        for a in [asset(&bytes, true), asset(&bytes, false)] {
            assert_eq!(verify_with(&a, &path, &gear(), |_| Err(SignError::Unsigned)).unwrap_err(), Refusal::Unsigned);
            assert_eq!(verify_with(&a, &path, &gear(), |_| Err(SignError::Unsupported)).unwrap_err(), Refusal::Unsigned);
            assert_eq!(verify_with(&a, &path, &gear(), |_| Err(SignError::Untrusted("0x80096010".into()))).unwrap_err(), Refusal::BadSignature("0x80096010".into()));
            let other = |_: &Path| Ok(Signer { subject: b"CN=Someone, C=FR".to_vec(), name: "Someone".into() });
            assert_eq!(verify_with(&a, &path, &gear(), other).unwrap_err(), Refusal::OtherPublisher { installer: "Someone".into(), program: "Gear".into() });
            // the right publisher: accepted, with or without a checksum in the release
            let ok = verify_with(&a, &path, &gear(), by_gear).unwrap();
            assert_eq!(ok.path(), path);
        }
        // a file that is not there
        let gone = std::env::temp_dir().join("adam-install-test-not-there.exe");
        assert!(matches!(verify_with(&asset(&bytes, false), &gone, &gear(), by_gear), Err(Refusal::Unreadable(_))));
        let _ = std::fs::remove_file(path);
    }

    /// The real check, with what this computer has: a file nobody signed (this test program,
    /// then a plain file) is never accepted, whatever the release says of its size and checksum.
    #[test]
    fn an_unsigned_file_never_passes_the_real_check() {
        let me = std::env::current_exe().unwrap();
        let bytes = std::fs::read(&me).unwrap();
        assert_eq!(verify(&asset(&bytes, true), &me, &gear()).unwrap_err(), Refusal::Unsigned);
        let path = temp_file("plain", b"MZ not really a program");
        assert_eq!(verify(&asset(b"MZ not really a program", true), &path, &gear()).unwrap_err(), Refusal::Unsigned);
        let _ = std::fs::remove_file(path);
    }

    /// The real check on a file the system's publisher signed: validly signed, and refused
    /// because that publisher is not this program's.
    #[cfg(windows)]
    #[test]
    fn a_file_signed_by_another_publisher_is_refused() {
        let root = PathBuf::from(std::env::var_os("SystemRoot").unwrap());
        let Some(file) = ["explorer.exe", "regedit.exe"].iter().map(|c| root.join(c)).find(|p| super::super::sign::signer_of(p).is_ok()) else {
            panic!("no system file with a signature of its own");
        };
        let size = std::fs::metadata(&file).unwrap().len();
        let a = Asset { name: super::super::INSTALLER_NAME.into(), url: String::new(), size, sha256: None };
        match verify(&a, &file, &gear()).unwrap_err() {
            Refusal::OtherPublisher { installer, program } => assert!(installer.contains("Microsoft") && program == "Gear", "{installer} / {program}"),
            other => panic!("{other:?}"),
        }
        // and accepted when the publisher asked for is that file's own
        let its_own = super::super::sign::signer_of(&file).unwrap();
        assert!(verify(&a, &file, &its_own).is_ok());
    }

    /// While a verified file is held, nobody can write to it, delete it or put another in its
    /// place.
    #[cfg(windows)]
    #[test]
    fn a_verified_file_cannot_be_changed_or_replaced() {
        let bytes = b"checked bytes".to_vec();
        let path = temp_file("locked", &bytes);
        let held = verify_with(&asset(&bytes, true), &path, &gear(), |_| Ok(gear())).unwrap();
        assert!(std::fs::OpenOptions::new().write(true).open(&path).is_err(), "opened for writing");
        assert!(std::fs::write(&path, b"other bytes").is_err(), "overwritten");
        assert!(std::fs::remove_file(&path).is_err(), "deleted");
        assert!(std::fs::rename(&path, path.with_extension("moved")).is_err(), "renamed");
        // reading stays possible: the installer reads itself
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        drop(held);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn the_installed_copy_is_told_from_another() {
        let dir = Path::new(r"C:\Users\u\AppData\Local\Programs\GearComp\");
        assert!(runs_installed_copy(Path::new(r"C:\Users\u\AppData\Local\Programs\GearComp\gear-comp.exe"), Some(dir)));
        assert!(runs_installed_copy(Path::new("c:/users/u/appdata/local/programs/gearcomp/gear-comp.exe"), Some(dir)));
        assert!(!runs_installed_copy(Path::new(r"D:\portable\GearComp\gear-comp.exe"), Some(dir)));
        assert!(!runs_installed_copy(Path::new(r"C:\Users\u\AppData\Local\Programs\GearComp\bin\gear-comp.exe"), Some(dir)));
        assert!(!runs_installed_copy(Path::new(r"C:\Users\u\AppData\Local\Programs\GearComp\gear-comp.exe"), None));
        assert!(!runs_installed_copy(Path::new(r"C:\Users\u\AppData\Local\Programs\GearComp\gear-comp.exe"), Some(Path::new(""))));
    }

    /// The command is fixed text: the paths never enter it, only the names of the two
    /// variables that carry them, in quotes; the program starts only if the installer succeeds.
    #[test]
    fn the_command_holds_no_path() {
        assert_eq!(command_line(), r#""%GEARCOMP_SETUP%" /SILENT /NORESTART /CLOSEAPPLICATIONS && start "" "%GEARCOMP_APP%""#);
    }

    /// The command as the system's shell runs it, with stand-ins for the installer and the
    /// program (two scripts, in a folder with spaces in its name): the installer gets its
    /// switches, stays out of reach while it runs, and the program starts after it, only when
    /// it succeeded. (No `&` in the folder's name here: the shell's `start` cannot start a
    /// script from such a folder, though it starts a program from one, which is what Gear Comp
    /// is. That case was checked by hand.)
    #[cfg(windows)]
    #[test]
    fn the_command_runs_the_installer_then_the_program() {
        let dir = std::env::temp_dir().join(format!("adam install test {}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let setup = dir.join("setup stand-in.cmd");
        let app = dir.join("app stand-in.cmd");
        let (ran, ended, started) = (dir.join("ran.txt"), dir.join("ended.txt"), dir.join("started.txt"));
        std::fs::write(&app, "@echo started> \"%~dp0started.txt\"\r\n@exit\r\n").unwrap();
        let wait_for = |what: &dyn Fn() -> bool| {
            let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
            while std::time::Instant::now() < until && !what() {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            assert!(what(), "waited 30 s");
        };
        for (status, expect_started) in [(0, true), (3, false)] {
            for f in [&ran, &ended, &started] {
                let _ = std::fs::remove_file(f);
            }
            // says what it was given, takes two seconds, says it ended, ends with `status`
            std::fs::write(&setup, format!("@echo %*> \"%~dp0ran.txt\"\r\n@ping -n 3 127.0.0.1 > nul\r\n@echo ended> \"%~dp0ended.txt\"\r\n@exit /b {status}\r\n")).unwrap();
            let bytes = std::fs::read(&setup).unwrap();
            let verified = verify_with(&asset(&bytes, true), &setup, &gear(), |_| Ok(gear())).unwrap();
            launch(verified, &app).unwrap();
            // (the file exists a moment before its line is in it: read once it holds one)
            wait_for(&|| std::fs::read_to_string(&ran).is_ok_and(|t| t.ends_with('\n')));
            assert_eq!(std::fs::read_to_string(&ran).unwrap().trim(), SWITCHES, "the installer got its switches");
            // this program let go of the file; the command still holds it
            if !ended.exists() {
                assert!(std::fs::write(&setup, b"@echo replaced").is_err(), "the installer could be replaced while it ran");
                assert!(!started.exists(), "the program started before the installer ended");
            }
            wait_for(&|| ended.exists());
            if expect_started {
                wait_for(&|| started.exists());
            } else {
                std::thread::sleep(std::time::Duration::from_millis(1500));
                assert!(!started.exists(), "the program started after an installer that failed");
            }
            // the command has ended: the file can be written again
            wait_for(&|| std::fs::OpenOptions::new().write(true).open(&setup).is_ok());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
