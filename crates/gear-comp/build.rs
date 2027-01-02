use std::path::Path;
use std::process::Command;

const ROOT: &str = "../..";
const INPUTS: [&str; 3] = ["Cargo.lock", "Cargo.toml", "crates"];

fn git(args: &[&str]) -> Option<String> {
    let mut cmd = Command::new("git");
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().to_ascii_uppercase().starts_with("GIT_") {
            cmd.env_remove(key);
        }
    }
    let output = cmd.current_dir(ROOT).arg("--no-optional-locks").args(args).output().ok()?;
    output.status.success().then(|| String::from_utf8_lossy(&output.stdout).trim_end().to_owned())
}

fn watch(path: &Path) {
    if path.exists() {
        println!("cargo:rerun-if-changed={}", path.display());
    }
}

fn revision() -> Option<(String, bool)> {
    // A copy inside another repository must never report its parent's commit.
    let root = Path::new(ROOT);
    let link = root.join(".git");
    if !link.exists() {
        return None;
    }
    if link.is_file() {
        watch(&link);
    }
    let info = git(&["rev-parse", "--show-toplevel", "--absolute-git-dir", "--git-common-dir", "--verify", "HEAD"])?;
    let mut lines = info.lines();
    if Path::new(lines.next()?).canonicalize().ok()? != root.canonicalize().ok()? {
        return None;
    }
    let dir = Path::new(lines.next()?);
    // Relative to the root it was asked in: `--path-format=absolute` needs git 2.31, and an older one prints it back.
    let common = root.join(lines.next()?);
    for item in ["HEAD", "index", "logs/HEAD"] {
        watch(&dir.join(item));
    }
    // Linked worktrees share branch refs but have their own HEAD and index.
    if let Some(name) = git(&["symbolic-ref", "-q", "HEAD"]) {
        let branch = common.join(name);
        if branch.exists() {
            watch(&branch);
        } else {
            watch(&common.join("packed-refs"));
            watch(&common.join("refs/heads"));
        }
    }
    let head = lines.next()?;
    if head.len() != 40 || !head.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut status = vec!["status", "--porcelain", "--untracked-files=normal", "--"];
    status.extend(INPUTS);
    Some((head.to_owned(), !git(&status)?.is_empty()))
}

fn main() {
    // `--build-info` names the commit in a build for a package only (`GEAR_PACKAGE_BUILD`): naming it takes watching
    // the sources and git, and each edit or commit would then compile this package again, its tests and all that uses it.
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=GEAR_PACKAGE_BUILD");
    let named = std::env::var_os("GEAR_PACKAGE_BUILD").and_then(|_| {
        for input in INPUTS {
            watch(&Path::new(ROOT).join(input));
        }
        revision()
    });
    let (commit, modified) = named.map_or_else(|| ("unknown".into(), "unknown".into()), |(c, m)| (c, m.to_string()));
    println!("cargo:rustc-env=GEAR_COMP_RENDER_COMMIT={commit}");
    println!("cargo:rustc-env=GEAR_COMP_RENDER_MODIFIED={modified}");

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let icon = "../adam-view/assets/icon.ico";
        watch(Path::new(icon));
        let mut res = winresource::WindowsResource::new();
        res.set_icon(icon);
        res.set("ProductName", "Gear Comp");
        res.set("FileDescription", "Gear Comp");
        res.set_manifest(
            r#"<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">
  <application xmlns="urn:schemas-microsoft-com:asm.v3">
    <windowsSettings>
      <consoleAllocationPolicy xmlns="http://schemas.microsoft.com/SMI/2024/WindowsSettings">detached</consoleAllocationPolicy>
    </windowsSettings>
  </application>
</assembly>"#,
        );
        res.compile_for("gear-comp").expect("Windows icon and manifest");
    }

    let target = std::env::var("TARGET").unwrap_or_default();
    if target.contains("windows-msvc") {
        // A node computes its inputs by recursion: Windows' default stack (1 MB) overflowed on a
        // chain of 200 to 300 nodes, ending the program. Reserved address space, not memory:
        // only what a chain really uses is committed.
        println!("cargo:rustc-link-arg-bins=/STACK:33554432");
    }
}
