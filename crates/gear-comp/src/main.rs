//! Gear Comp: one program for the window and for the command line (`gear-comp --help`). `mode` tells which one the
//! arguments ask for; a build without the `window` feature only has the second.
//! A render's exit codes: 0 done, 1 render or file error, 2 bad arguments or nothing to render, 3 missing input.

mod mode;

use adam_render::farm;
use serde_json::json;
use std::io::Write;

/// OCIO nodes resolve their working space during graph evaluation, before the Write runs.
/// Use the CLI's config for both, without leaking a job's settings to library callers.
fn config_arg(args: &[String]) -> Option<String> {
    if args.iter().any(|a| a == "--check-kernel") {
        return None;
    }
    if farm::is_scene_form(args) {
        farm::parse_args(args).ok()?.ocio
    } else {
        args.windows(2).find(|a| a[0] == "--ocio").map(|a| a[1].clone())
    }
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match mode::select(&args) {
        mode::Mode::Help => {
            // (the reader may stop early: `gear-comp --help | head`)
            let mut out = std::io::stdout().lock();
            #[cfg(feature = "window")]
            let _ = writeln!(out, "{}", adam_view::help_text());
            let _ = writeln!(out, "{}", farm::USAGE);
        }
        #[cfg(feature = "window")]
        mode::Mode::Window => return adam_view::run(&args),
        #[cfg(not(feature = "window"))]
        mode::Mode::Window => {
            if args.is_empty() {
                eprintln!("{}", farm::USAGE);
            } else {
                eprintln!("This build of Gear Comp has no window. To render a scene: gear-comp --scene shot.gcomp (--help: every option).");
            }
            std::process::exit(farm::EXIT_USAGE);
        }
        mode::Mode::Render => render(&args),
    }
    Ok(())
}

fn render(args: &[String]) {
    if args.iter().any(|a| a == "--build-info") {
        if args.len() != 1 {
            eprintln!("Use --build-info on its own.");
            std::process::exit(farm::EXIT_USAGE);
        }
        let modified = match env!("GEAR_COMP_RENDER_MODIFIED") {
            "unknown" => json!("unknown"),
            value => json!(value == "true"),
        };
        let info = json!({
            "name": env!("CARGO_PKG_NAME"),
            "version": env!("CARGO_PKG_VERSION"),
            "commit": env!("GEAR_COMP_RENDER_COMMIT"),
            "modified": modified,
        });
        println!("{info}");
        return;
    }
    if let Some(path) = config_arg(args) {
        adam_ocio::set_process_config(path).expect("a single render per invocation");
    }
    std::process::exit(farm::run(args));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn selected(cmd: &str) -> Option<String> {
        config_arg(&cmd.split_whitespace().map(str::to_string).collect::<Vec<_>>())
    }

    #[test]
    fn config_follows_both_cli_forms() {
        assert_eq!(selected("--scene s.adam --ocio cfg.ocio").as_deref(), Some("cfg.ocio"));
        assert_eq!(selected("--scene=s.adam --ocio=cfg.ocio").as_deref(), Some("cfg.ocio"));
        assert_eq!(selected("a.exr g.ron --ocio cfg.ocio").as_deref(), Some("cfg.ocio"));
        assert_eq!(selected("--scene s.adam"), None);
        assert_eq!(selected("--scene s.adam --ocio"), None);
        assert_eq!(selected("--check-kernel k.wgsl --ocio x"), None);
    }

    #[test]
    fn graph_and_write_resolve_the_same_cli_config() {
        // This is a private binary test process. No change to OCIO or the filesystem.
        let path = selected("--scene s.adam --ocio cfg.ocio").unwrap();
        adam_ocio::set_process_config(path.clone()).unwrap();
        assert_eq!(adam_ocio::find_config(None), adam_ocio::find_config(Some(&path)));
        assert!(adam_ocio::set_process_config("other.ocio".into()).is_err());
        assert_eq!(adam_ocio::find_config(Some("explicit.ocio")).as_deref(), Some("explicit.ocio"));
    }
}
