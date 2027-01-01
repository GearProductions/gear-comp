#[derive(Debug, PartialEq)]
pub enum Mode {
    Help,
    Window,
    Render,
}

pub fn select(args: &[String]) -> Mode {
    use Mode::*;
    // Agent commands own everything after their name, including option-like arguments.
    let first = if args.first().is_some_and(|s| s == "--home") { 2 } else { 0 };
    if matches!(args.get(first).map(String::as_str), Some("--agent" | "--agent-chat" | "--mcp-relay" | "--mcp" | "--call")) {
        return Window;
    }
    // The renderer enforces --build-info on its own, even alongside --help.
    if args.iter().any(|a| a == "--build-info") {
        return Render;
    }
    if args.iter().any(|a| matches!(a.as_str(), "--help" | "-h" | "/?")) {
        return Help;
    }
    // File names alone: several files dropped on the program's icon open the window with the first
    // one. Only the renderer's older form, <source> <graph.ron>, renders without an option.
    if args.iter().all(|a| !a.starts_with('-')) {
        let older_form = args.len() == 2 && args[1].to_ascii_lowercase().ends_with(".ron");
        return if older_form { Render } else { Window };
    }
    const WINDOW_OPTIONS: &[&str] =
        &["--open", "--play", "--frame", "--background", "--capture", "--fps", "--capture-frame-timeout", "--exit", "--synthetic", "--home"];
    if args.iter().any(|a| WINDOW_OPTIONS.contains(&a.as_str())) {
        return Window;
    }
    Render
}

#[cfg(test)]
mod tests {
    use super::{select, Mode::*};

    #[test]
    fn command_modes() {
        for (command, mode) in [
            ("", Window),
            ("shot.gcomp", Window),
            ("plate.exr", Window),
            ("a.exr b.exr", Window),
            ("a.exr b.exr c.exr", Window),
            ("shot.gcomp plate.exr", Window),
            ("--agent", Window),
            ("--agent-chat", Window),
            ("--mcp-relay", Window),
            ("--mcp", Window),
            ("--call --scene shot list_nodes", Window),
            ("--home tmp --call --help", Window),
            ("--home tmp", Window),
            ("--open shot.gcomp", Window),
            ("clip.mov --play", Window),
            ("clip.mov --frame -2", Window),
            ("--background", Window),
            ("--frames 1-3 --capture out", Window),
            ("--fps 25", Window),
            ("--capture-frame-timeout 10", Window),
            ("--exit", Window),
            ("--synthetic 8x8", Window),
            ("--help", Help),
            ("-h", Help),
            ("/?", Help),
            ("--build-info", Render),
            ("--help --build-info", Render),
            ("shot.gcomp --frames 1-3", Render),
            ("--scene=x.gcomp --frame-timeout 30", Render),
            ("--scene shot.gcomp", Render),
            ("--render", Render),
            ("--frames 1-2", Render),
            ("--worker queue", Render),
            ("--check-kernel k.wgsl", Render),
            ("--list-gpus", Render),
            ("--unknown", Render),
            ("plate.exr graph.ron", Render),
            ("plate.exr graph.ron --frames 1-3", Render),
        ] {
            let args = command.split_whitespace().map(String::from).collect::<Vec<_>>();
            assert_eq!(select(&args), mode, "{command}");
        }
    }
}
