//! Makes an add-on's folder (its `addon.toml` and its files) into one file to hand over, with the
//! checks an install makes, and prints its sha256.
//!
//!   cargo run --release -p adam-ai-helper --no-default-features --example pack_addon -- <folder> [<package.gearaddon>]
use gear_addon::{pack, verify, Limits};
use std::path::PathBuf;

fn main() {
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let Some(folder) = args.next() else {
        eprintln!("usage: pack_addon <folder with addon.toml> [<package.gearaddon>]");
        std::process::exit(2);
    };
    let made = pack(&folder, args.next().as_deref()).and_then(|p| verify(&p.file, &Limits::default()).map(|_| p));
    match made {
        Ok(p) => println!("{}\nsha256 {}", p.file.display().to_string().trim_start_matches(r"\\?\"), p.sha256),
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    }
}
