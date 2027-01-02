//! Gear Comp Server: Adam Corpo's shared scene, on a machine of the studio network.
//! `gear-comp-server <scene.gcomp> [--port 7878] [--bind 0.0.0.0] [--key CODE] [--master-key CODE]`
//! Only the workstations that give the session code get in; the master code also gives the
//! master's rights. Both are made at start unless given (`--key` / `--master-key`, or
//! `GEAR_COMP_SERVER_KEY` / `GEAR_COMP_SERVER_MASTER_KEY`).
use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let Some(scene) = a.get(1).filter(|s| !s.starts_with("--")) else {
        eprintln!("usage: gear-comp-server <scene.gcomp> [--port 7878] [--bind 0.0.0.0] [--key CODE] [--master-key CODE]");
        std::process::exit(2);
    };
    let arg = |name: &str| a.iter().position(|x| x == name).and_then(|i| a.get(i + 1)).cloned();
    let env = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
    let port: u16 = arg("--port").and_then(|p| p.parse().ok()).unwrap_or(adam_collab::DEFAULT_PORT);
    let bind = arg("--bind").unwrap_or_else(|| "0.0.0.0".into());
    let keys = adam_collab::Keys {
        join: arg("--key").or_else(|| env("GEAR_COMP_SERVER_KEY")).unwrap_or_else(adam_collab::new_code),
        master: arg("--master-key").or_else(|| env("GEAR_COMP_SERVER_MASTER_KEY")).unwrap_or_else(adam_collab::new_code),
    };
    if arg("--master").is_some() {
        eprintln!("--master is no longer used: the master's rights come from the master code below.");
    }
    let scene = PathBuf::from(scene);
    eprintln!("Gear Comp Server: {} (port {port})", scene.display());
    eprintln!();
    eprintln!("  Session code, for your colleagues: {}", keys.join);
    eprintln!("  Master code, for you only:         {}", keys.master);
    eprintln!();
    adam_collab::server::run(&format!("{bind}:{port}"), scene, keys, |p| eprintln!("listening on port {p}"))
}
