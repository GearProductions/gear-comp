//! Who signed a program file, as Windows sees it (Authenticode).
//!
//! `signer_of` asks Windows whether the file's signature is valid and chains to a publisher it
//! trusts, then reads the signing certificate's subject. Two files have the same publisher when
//! those subjects are the same bytes: the subject is compared, not the certificate, because a
//! publisher's certificate is renewed, and some signing services issue a new one every few
//! days under the same subject.

use std::path::Path;

/// The signer of a file whose signature Windows accepts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Signer {
    /// The certificate's subject as it is encoded in the certificate.
    pub subject: Vec<u8>,
    /// Its name for a person to read.
    pub name: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SignError {
    /// The file carries no signature.
    Unsigned,
    /// It carries one Windows does not accept: tampered with, expired without a timestamp,
    /// revoked, from a publisher it does not know (the code Windows gives).
    Untrusted(String),
    /// This system has no such check.
    #[cfg_attr(windows, allow(dead_code))]
    Unsupported,
}

/// Same publisher: the same subject, and a subject at all.
pub fn same_publisher(a: &Signer, b: &Signer) -> bool {
    !a.subject.is_empty() && a.subject == b.subject
}

#[cfg(not(windows))]
pub fn signer_of(_file: &Path) -> Result<Signer, SignError> {
    Err(SignError::Unsupported)
}

/// The signer of `file`, when Windows accepts its signature (no window is shown; the
/// certificates' revocation is checked as Windows is set to check it).
#[cfg(windows)]
pub fn signer_of(file: &Path) -> Result<Signer, SignError> {
    use std::os::windows::ffi::OsStrExt;
    use windows::core::PCWSTR;
    use windows::Win32::Foundation::HWND;
    use windows::Win32::Security::Cryptography::{CertGetNameStringW, CERT_NAME_SIMPLE_DISPLAY_TYPE};
    use windows::Win32::Security::WinTrust::{
        WTHelperGetProvSignerFromChain, WTHelperProvDataFromStateData, WinVerifyTrust, WINTRUST_ACTION_GENERIC_VERIFY_V2, WINTRUST_DATA, WINTRUST_DATA_0, WINTRUST_FILE_INFO, WTD_CHOICE_FILE, WTD_REVOCATION_CHECK_CHAIN_EXCLUDE_ROOT,
        WTD_REVOKE_WHOLECHAIN, WTD_STATEACTION_CLOSE, WTD_STATEACTION_VERIFY, WTD_UI_NONE,
    };

    /// The file carries no signature (TRUST_E_NOSIGNATURE), or is of a kind that cannot carry
    /// one (TRUST_E_SUBJECT_FORM_UNKNOWN, TRUST_E_PROVIDER_UNKNOWN).
    const NO_SIGNATURE: [u32; 3] = [0x800B_0100, 0x800B_0003, 0x800B_0001];

    let wide: Vec<u16> = file.as_os_str().encode_wide().chain(Some(0)).collect();
    let mut info = WINTRUST_FILE_INFO { cbStruct: std::mem::size_of::<WINTRUST_FILE_INFO>() as u32, pcwszFilePath: PCWSTR(wide.as_ptr()), ..Default::default() };
    let mut data = WINTRUST_DATA {
        cbStruct: std::mem::size_of::<WINTRUST_DATA>() as u32,
        dwUIChoice: WTD_UI_NONE,
        fdwRevocationChecks: WTD_REVOKE_WHOLECHAIN,
        dwUnionChoice: WTD_CHOICE_FILE,
        Anonymous: WINTRUST_DATA_0 { pFile: &mut info },
        dwStateAction: WTD_STATEACTION_VERIFY,
        dwProvFlags: WTD_REVOCATION_CHECK_CHAIN_EXCLUDE_ROOT,
        ..Default::default()
    };
    let mut action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    // no window of ours to attach a question to: none is asked (WTD_UI_NONE)
    let nobody = HWND(-1isize as *mut core::ffi::c_void);
    // SAFETY: `info`, `data`, `wide` and `action` live until the state is closed below; the
    // pointers Windows hands back are read only while that state is open, and only after it
    // said the signature is valid.
    unsafe {
        let status = WinVerifyTrust(nobody, &mut action, &mut data as *mut _ as *mut core::ffi::c_void) as u32;
        let answer = if status != 0 {
            Err(if NO_SIGNATURE.contains(&status) { SignError::Unsigned } else { SignError::Untrusted(format!("0x{status:08X}")) })
        } else {
            let prov = WTHelperProvDataFromStateData(data.hWVTStateData);
            let signer = if prov.is_null() { std::ptr::null_mut() } else { WTHelperGetProvSignerFromChain(prov, 0, false, 0) };
            let cert = if signer.is_null() || (*signer).csCertChain == 0 || (*signer).pasCertChain.is_null() { std::ptr::null() } else { (*(*signer).pasCertChain).pCert };
            if cert.is_null() || (*cert).pCertInfo.is_null() {
                Err(SignError::Untrusted("no signer".into()))
            } else {
                let blob = (*(*cert).pCertInfo).Subject;
                let subject = if blob.pbData.is_null() { Vec::new() } else { std::slice::from_raw_parts(blob.pbData, blob.cbData as usize).to_vec() };
                let mut buf = [0u16; 512];
                let n = CertGetNameStringW(cert, CERT_NAME_SIMPLE_DISPLAY_TYPE, 0, None, Some(&mut buf)) as usize;
                let name = String::from_utf16_lossy(&buf[..n.saturating_sub(1).min(buf.len())]);
                if subject.is_empty() {
                    Err(SignError::Untrusted("no subject".into()))
                } else {
                    Ok(Signer { subject, name })
                }
            }
        };
        data.dwStateAction = WTD_STATEACTION_CLOSE;
        let _ = WinVerifyTrust(nobody, &mut action, &mut data as *mut _ as *mut core::ffi::c_void);
        answer
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_publisher_is_the_same_subject() {
        let s = |subject: &[u8], name: &str| Signer { subject: subject.to_vec(), name: name.into() };
        // a renewed certificate: another certificate, the same subject
        assert!(same_publisher(&s(b"CN=Gear, O=Gear, C=FR", "Gear"), &s(b"CN=Gear, O=Gear, C=FR", "Gear (renewed)")));
        // the same name to read, another subject
        assert!(!same_publisher(&s(b"CN=Gear, O=Gear, C=FR", "Gear"), &s(b"CN=Gear, O=Gear, C=US", "Gear")));
        assert!(!same_publisher(&s(b"CN=Gear", "Gear"), &s(b"CN=Gear ", "Gear")));
        // no subject is nobody, never "the same"
        assert!(!same_publisher(&s(b"", ""), &s(b"", "")));
    }

    /// With what the system already has: a file signed by the system's own publisher is read as
    /// validly signed, by a publisher that is not this test program's; this test program, which
    /// nobody signed, is read as unsigned.
    #[cfg(windows)]
    #[test]
    fn a_system_file_is_signed_and_this_program_is_not() {
        let root = std::path::PathBuf::from(std::env::var_os("SystemRoot").expect("SystemRoot"));
        // files that carry their signature in themselves on Windows 10 and 11 (most system
        // files are signed in a catalogue beside them, which is not what an installer has)
        let candidates = ["explorer.exe", "System32/ntoskrnl.exe", "regedit.exe", "System32/ntdll.dll"];
        let signed: Vec<(String, Signer)> = candidates.iter().filter_map(|c| signer_of(&root.join(c)).ok().map(|s| (c.to_string(), s))).collect();
        let (file, system) = signed.first().unwrap_or_else(|| panic!("none of {candidates:?} carries a signature Windows accepts: {:?}", candidates.iter().map(|c| signer_of(&root.join(c))).collect::<Vec<_>>()));
        assert!(!system.subject.is_empty() && system.name.contains("Microsoft"), "{file}: {system:?}");
        assert!(same_publisher(system, system));

        let me = std::env::current_exe().unwrap();
        assert_eq!(signer_of(&me), Err(SignError::Unsigned), "{}", me.display());
        // a file that is no program at all
        let text = std::env::temp_dir().join(format!("adam-sign-test-{}.txt", std::process::id()));
        std::fs::write(&text, b"not a program").unwrap();
        assert_eq!(signer_of(&text), Err(SignError::Unsigned));
        let _ = std::fs::remove_file(&text);
        // nobody's signature is the system publisher's
        assert!(!same_publisher(system, &Signer { subject: b"CN=Someone else".to_vec(), name: "Someone else".into() }));
    }

    /// A signed file changed after it was signed is refused: one byte flipped in a copy.
    #[cfg(windows)]
    #[test]
    fn a_signed_file_changed_afterwards_is_refused() {
        let root = std::path::PathBuf::from(std::env::var_os("SystemRoot").expect("SystemRoot"));
        let Some(source) = ["explorer.exe", "regedit.exe"].iter().map(|c| root.join(c)).find(|p| signer_of(p).is_ok()) else {
            panic!("no system file with a signature of its own to copy");
        };
        let copy = std::env::temp_dir().join(format!("adam-sign-test-{}.exe", std::process::id()));
        let mut bytes = std::fs::read(&source).unwrap();
        std::fs::write(&copy, &bytes).unwrap();
        assert!(signer_of(&copy).is_ok(), "an exact copy keeps its signature");
        // in the code, well before the signature at the end of the file
        let at = bytes.len() / 3;
        bytes[at] ^= 0xFF;
        std::fs::write(&copy, &bytes).unwrap();
        let got = signer_of(&copy);
        let _ = std::fs::remove_file(&copy);
        assert!(matches!(got, Err(SignError::Untrusted(_))), "{got:?}");
    }
}
