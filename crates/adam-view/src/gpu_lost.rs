//! The graphics card lost while Gear Comp is open (a driver reset, Windows' TDR after about 2 s of
//! one GPU computation, a driver or hardware failure). The window's device is eframe's, shared
//! with the engine (the viewer draws the engine's tiles in place), and eframe cannot be given a
//! new device: neither the engine nor the window can be recreated in this process. So: an
//! emergency copy of the scene at once (where the backups go, backup.rs), nothing evaluated any
//! more, every agent call answered with the error, and a message offering to restart Gear Comp on
//! the scene with its changes. The window cannot draw on a lost device, so the message is also
//! a system dialog.
//!
//! Also: GPU errors that do not lose the device are shown in the status line and the log.
//!
//! Tests: `GEAR_COMP_TEST_DEVICE_LOSS=after:<s>` destroys the device after s seconds (the real path,
//! system dialog); `mark:<s>` marks the engine lost without destroying it (the window keeps
//! drawing: its message can be captured with GEAR_COMP_SCREENSHOT).

use crate::i18n::{fill, t};
use crate::App;
use eframe::egui;
use std::path::PathBuf;

/// What the window knows of the graphics card.
#[derive(Default)]
pub struct GpuWatch {
    /// GPU errors already reported (the engine's error count).
    seen: u64,
    /// The device is lost.
    lost: Option<Lost>,
    /// The test hook ran (`GEAR_COMP_TEST_DEVICE_LOSS`), and marked the engine only.
    test_done: bool,
    mark_only: bool,
    /// This session opened the emergency copy of a lost session (`GEAR_COMP_RECOVER`).
    pub recovered: Option<PathBuf>,
    /// Its message, shown once the start's own messages (colour tables) have passed.
    recovered_msg: Option<String>,
    /// The card as the whole machine uses it (gpu_use.rs), and its latest snapshot.
    usage: Option<crate::gpu_use::Watcher>,
    last_use: Option<crate::gpu_use::Snapshot>,
    /// The card was said almost full (again once it went back under CLEAR_SHARE).
    full_warned: bool,
    /// Programs already said to keep the card busy (once each per session).
    busy_warned: std::collections::HashSet<String>,
    /// The tile pool was made smaller at launch: the message saying so, shown with the start's.
    pool_note: Option<String>,
}

impl GpuWatch {
    /// Watching the card `adapter_name` (wgpu's name for it) as other programs use it; `pool_note`:
    /// the tile pool was made smaller at launch (lib.rs session_pool).
    pub fn watching(adapter_name: &str, pool_note: Option<String>) -> GpuWatch {
        GpuWatch { usage: Some(crate::gpu_use::Watcher::start(adapter_name)), pool_note, ..Default::default() }
    }

    /// No card to watch (Gear Comp runs on the processor): no GPU readout, no warnings about
    /// what other programs take of a card it does not use.
    pub fn without_card(pool_note: Option<String>) -> GpuWatch {
        GpuWatch { pool_note, ..Default::default() }
    }

    /// The card's latest snapshot (the viewer's GPU readout).
    pub fn use_snapshot(&self) -> Option<&crate::gpu_use::Snapshot> {
        self.last_use.as_ref()
    }
}

struct Lost {
    /// The selected adapter and when the window lost it. The launch preference alone does
    /// not tell us which device actually drew the window.
    processor: bool,
    startup: bool,
    /// The card just before it was lost (gpu_use.rs): the likely cause.
    before: Option<crate::gpu_use::Snapshot>,
    reason: String,
    /// The emergency copy, or why it could not be written.
    copy: Result<PathBuf, String>,
    /// The restarted Gear Comp opens the copy (unsaved changes, or an untitled scene).
    recover: bool,
    /// The system dialog was shown.
    asked: bool,
}

/// `GEAR_COMP_RECOVER` (set by the restart after a lost device): the emergency copy to open in place
/// of the scene's file, once; removed from the environment so nothing started later inherits it.
pub fn take_recover() -> Option<PathBuf> {
    let p = std::env::var_os("GEAR_COMP_RECOVER").map(PathBuf::from)?;
    std::env::remove_var("GEAR_COMP_RECOVER");
    p.is_file().then_some(p)
}

/// The message's parts: what was kept, the likely cause, what to do, the question, the driver's
/// own words (last: they mean little to most users).
struct Texts {
    title: &'static str,
    safe: String,
    cause: String,
    todo: String,
    ask: String,
    details: String,
}

fn texts(l: &Lost) -> Texts {
    use crate::gpu_use::{gb, Cause};
    let safe = match &l.copy {
        Ok(p) => fill(t("A copy of your scene was saved to:\n{}"), &[&p.display()]),
        Err(e) => fill(t("The emergency copy could not be written: {}"), &[e]),
    };
    let ask = if l.recover {
        t("Restart Gear Comp now? The scene opens again with its unsaved changes.")
    } else {
        t("Restart Gear Comp now? The scene opens again.")
    };
    let details = fill(t("Technical details: {}"), &[&l.reason]);
    if l.processor {
        let cause = if l.startup { t("The window lost its software renderer during startup.") } else { t("The window lost its software renderer.") };
        let todo =
            t("If you have a graphics card, launch gear-comp with GEAR_COMP_GPU=0. To render Write nodes without a window, try gear-comp --gpu cpu.");
        return Texts {
            title: t("Gear Comp cannot draw the window"),
            safe,
            cause: cause.to_string(),
            todo: todo.to_string(),
            ask: ask.to_string(),
            details,
        };
    }
    let none = t("none of note").to_string();
    let others = |s: &crate::gpu_use::Snapshot| Some(s.others_text()).filter(|o| !o.is_empty());
    let cause = match l.before.as_ref().map(|s| (s.cause(), s)) {
        Some((Cause::MemoryFull, s)) => fill(
            t("The graphics card's memory was almost full ({} of {} GB in use; other programs: {}). When the card runs out of memory, the graphics driver can take it away from a program."),
            &[&gb(s.used), &gb(s.total), &others(s).unwrap_or(none)],
        ),
        Some((Cause::OtherBusy, s)) => fill(
            t("Another program was using the graphics card heavily at that moment: {}. Very heavy work in another program can make the graphics driver take the card away from Gear Comp."),
            &[&s.busy_text()],
        ),
        _ if l.reason.contains("Unexpected") => t("The graphics driver reported an unexpected error. The session log identifies the active device and driver.").to_string(),
        _ => t("The graphics driver stopped answering or was reset. This can follow a very long computation on the card (for example a Kernel node with a huge loop), a driver update, or a driver or hardware problem.").to_string(),
    };
    let mut todo = t("Gear Comp cannot use the card any more until it restarts.").to_string();
    let culprits = l.before.as_ref().map(|s| s.culprits()).unwrap_or_default();
    if !culprits.is_empty() {
        todo.push(' ');
        todo.push_str(&fill(t("If you can, close or pause {} before restarting."), &[&culprits.join(", ")]));
    }
    Texts { title: t("Gear Comp lost the graphics card"), safe, cause, todo, ask: ask.to_string(), details }
}

impl App {
    /// Both the window's logic (also when hidden) and its UI can discover a loss. Save once
    /// before a capture with --exit can quit, leaving interactive recovery available otherwise.
    pub(crate) fn record_device_loss(&mut self) -> bool {
        if self.gpu.lost.is_some() {
            return true;
        }
        let Some(reason) = self.engine.gpu_lost_reason() else { return false };
        let lost = self.emergency_copy(reason);
        let mut failure = adam_engine::gpu_health::lost_text(&lost.reason);
        if lost.processor {
            let x = texts(&lost);
            let help = format!("{} {}", x.cause, x.todo);
            if !self.capturing() {
                adam_core::session_log::line("gpu", &help);
                note!("{help}");
            }
            failure.push_str(". ");
            failure.push_str(&help);
        }
        self.gpu.lost = Some(lost);
        self.capture_device_lost(failure);
        true
    }

    /// Once per frame, before anything uses the engine. Returns true when the device is lost:
    /// the frame then shows only the message.
    pub(crate) fn gpu_frame(&mut self, root: &mut egui::Ui) -> bool {
        let ctx = root.ctx().clone();
        self.gpu_test_hook(&ctx);
        if self.boot.is_none() && !self.lut_dirty {
            if let Some(m) = self.gpu.recovered_msg.take().or_else(|| self.gpu.pool_note.take()) {
                self.message = m;
            }
        }
        self.gpu_use_tick();
        // errors that did not lose the device: status line, log
        let n = self.engine.gpu_mark();
        if n > self.gpu.seen {
            if let Some(f) = self.engine.gpu_failure_since(self.gpu.seen).filter(|_| !self.engine.gpu_lost()) {
                self.message = fill(t("Graphics card error: {}"), &[&f]);
                crate::diag_line(&format!("GPU: {f}"));
            }
            self.gpu.seen = n;
        }
        if !self.record_device_loss() {
            return false;
        }
        // agents waiting for an answer get the error, never a hang
        let msg = {
            let l = self.gpu.lost.as_ref().expect("set above");
            let copy = match &l.copy {
                Ok(p) => format!("An emergency copy was saved to {}", p.display()),
                Err(e) => format!("The emergency copy failed: {e}"),
            };
            let x = texts(l);
            format!("{}. {copy}. {} {}", adam_engine::gpu_health::lost_text(&l.reason), x.cause, x.todo)
        };
        self.assistant.live_tick();
        self.assistant.serve_live(|_| Err(msg.clone()));
        self.assistant.serve_bridge(|_| Err(msg.clone()));
        self.assistant.run_pending(|_| Err(msg.clone()));
        self.gpu_lost_window(&ctx, root);
        ctx.request_repaint_after(std::time::Duration::from_millis(100));
        // the window cannot draw on a lost device: the same message as a system dialog, once
        // (opened behind the others, --background: once someone clicks on it, never before)
        let ask = self.gpu.lost.as_ref().is_some_and(|l| !l.asked) && !self.gpu.mark_only && !crate::background::behind();
        if ask {
            if let Some(l) = self.gpu.lost.as_mut() {
                l.asked = true;
            }
            let l = self.gpu.lost.as_ref().expect("set above");
            let x = texts(l);
            // Yes / No, whose meaning the text gives: Windows' message box shows OK / Cancel in place
            // of custom labels (without the common controls 6 manifest), and Cancel read as "close
            // this message" while it quit
            let r = rfd::MessageDialog::new()
                .set_level(rfd::MessageLevel::Error)
                .set_title(x.title)
                .set_description(format!(
                    "{}\n\n{}\n{}\n\n{}\n{}\n\n{}",
                    x.safe,
                    x.cause,
                    x.todo,
                    x.ask,
                    t("Yes restarts Gear Comp, No closes it."),
                    x.details
                ))
                .set_buttons(rfd::MessageButtons::YesNo)
                .show();
            match r {
                rfd::MessageDialogResult::Yes | rfd::MessageDialogResult::Ok => self.restart_after_loss(),
                _ => std::process::exit(0),
            }
        }
        true
    }

    /// The card as the machine uses it: the latest snapshot for the readout, and a word in the
    /// status line when it is almost full or another program keeps it busy (before it is lost).
    fn gpu_use_tick(&mut self) {
        use crate::gpu_use::{gb, CLEAR_SHARE, FULL_SHARE};
        let Some(s) = self.gpu.usage.as_ref().and_then(|w| w.latest(std::time::Duration::from_secs(15))) else { return };
        if self.gpu.last_use.as_ref() == Some(&s) {
            return;
        }
        let share = s.share_used();
        if share >= FULL_SHARE && !self.gpu.full_warned {
            self.gpu.full_warned = true;
            // one line for the status bar; the other programs' share is in the log
            self.message = fill(t("Graphics card memory almost full ({} of {} GB). Save your scene."), &[&gb(s.used), &gb(s.total)]);
            adam_core::session_log::line("gpu", &format!("almost full: {}", s.log_line()));
        } else if share < CLEAR_SHARE {
            self.gpu.full_warned = false;
        }
        for o in s.others.iter().filter(|o| o.heavy) {
            if self.gpu.busy_warned.insert(o.name.clone()) {
                self.message =
                    fill(t("{} is using the graphics card heavily ({} %). Save your scene."), &[&o.name, &format!("{:.0}", o.busy.unwrap_or(0.0))]);
                adam_core::session_log::line("gpu", &format!("busy: {}", s.log_line()));
            }
        }
        self.gpu.last_use = Some(s);
    }

    /// `GEAR_COMP_TEST_DEVICE_LOSS=after:<s>` / `mark:<s>`.
    fn gpu_test_hook(&mut self, ctx: &egui::Context) {
        if self.gpu.test_done {
            return;
        }
        let Some(v) = std::env::var("GEAR_COMP_TEST_DEVICE_LOSS").ok() else {
            self.gpu.test_done = true;
            return;
        };
        let (mode, secs) =
            v.split_once(':').map(|(m, s)| (m.trim().to_string(), s.trim().parse::<f64>().unwrap_or(5.0))).unwrap_or((v.trim().to_string(), 5.0));
        if !matches!(mode.as_str(), "after" | "mark") {
            self.gpu.test_done = true;
            return;
        }
        if ctx.input(|i| i.time) < secs || self.boot.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(200));
            return;
        }
        self.gpu.test_done = true;
        if mode == "mark" {
            self.gpu.mark_only = true;
            self.engine.mark_gpu_lost_for_test("simulated for a test (GEAR_COMP_TEST_DEVICE_LOSS=mark): the device still works");
        } else {
            self.engine.simulate_device_loss();
        }
    }

    /// The scene written where this session's backup goes (`Scene.backup.<session>.<ext>` beside
    /// it, or the data folder's backup/ for an untitled scene), at once and in full.
    fn emergency_copy(&mut self, reason: String) -> Lost {
        let path = self.backup_path();
        // the scenes of the other tabs with changes: their backups written now too (offered at
        // the next start, or when their scene is opened)
        if self.scenes.len() > 1 {
            self.backup_tick_stored(0.0, true);
        }

        let written = ron::ser::to_string_pretty(&self.engine.graph, ron::ser::PrettyConfig::new().compact_structs(true))
            .map_err(|e| e.to_string())
            .and_then(|text| crate::backup::write_file(&path, &text).map_err(|e| format!("{}: {e}", path.display())))
            .map(|_| path.clone());
        adam_core::session_log::line("gpu", &format!("device lost ({reason}); emergency copy: {written:?}"));
        crate::diag_line(&format!("GPU lost: {reason}; copy {written:?}"));
        // changed since saved (this frame's changes included), or never saved
        let changed = self.engine.graph.to_ron_string() != self.saved_snapshot;
        let recover = (changed && self.graph_path.is_some()) || (self.graph_path.is_none() && self.engine.graph.ids().next().is_some());
        let before = self.gpu.usage.as_ref().and_then(|w| w.latest(std::time::Duration::from_secs(15)));
        if let Some(b) = &before {
            adam_core::session_log::line("gpu", &format!("just before: {}", b.log_line()));
        }
        Lost { processor: self.engine.on_processor(), startup: self.boot.is_some(), before, reason, copy: written, recover, asked: false }
    }

    /// The message in the window (seen when the window still draws).
    fn gpu_lost_window(&mut self, ctx: &egui::Context, root: &mut egui::Ui) {
        let Some(l) = &self.gpu.lost else { return };
        let x = texts(l);
        egui::CentralPanel::default().show(root, |_| {});
        let mut choice = None;
        egui::Modal::new(egui::Id::new("gpu_lost")).show(ctx, |ui| {
            ui.set_width(520.0);
            ui.heading(x.title);
            ui.add_space(6.0);
            ui.add(egui::Label::new(egui::RichText::new(x.safe).strong()).wrap());
            ui.add_space(6.0);
            ui.add(egui::Label::new(x.cause).wrap());
            ui.add(egui::Label::new(x.todo).wrap());
            ui.add_space(6.0);
            ui.add(egui::Label::new(x.ask).wrap());
            ui.add_space(6.0);
            ui.add(egui::Label::new(egui::RichText::new(x.details).small().weak()).wrap());
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                if crate::guide_ui::button(ui, "Restart Gear Comp").clicked() {
                    choice = Some(true);
                }
                if crate::guide_ui::button(ui, "Quit").clicked() {
                    choice = Some(false);
                }
            });
        });
        match choice {
            Some(true) => self.restart_after_loss(),
            Some(false) => std::process::exit(0),
            None => {}
        }
    }

    /// A new Gear Comp on the scene (with `GEAR_COMP_RECOVER` = the emergency copy when it has changes),
    /// then this one ends: its device is gone.
    fn restart_after_loss(&mut self) {
        let Some(l) = &self.gpu.lost else { return };
        let exe = match std::env::current_exe() {
            Ok(e) => e,
            Err(e) => {
                self.message = fill(t("Gear Comp could not be restarted: {}"), &[&e]);
                return;
            }
        };
        let mut cmd = std::process::Command::new(exe);
        adam_core::platform::no_console(&mut cmd);
        if let Some(p) = &self.graph_path {
            cmd.arg(p);
        }
        if let (true, Ok(c)) = (l.recover, &l.copy) {
            cmd.env("GEAR_COMP_RECOVER", c);
        }
        // the test hook does not follow into the new Gear Comp
        cmd.env_remove("GEAR_COMP_TEST_DEVICE_LOSS");
        match cmd.spawn() {
            Ok(_) => {
                adam_core::session_log::line("gpu", "restarted after the device was lost");
                std::process::exit(0);
            }
            Err(e) => self.message = fill(t("Gear Comp could not be restarted: {}"), &[&e]),
        }
    }

    /// At the end of the start: a scene opened from the emergency copy is marked modified (its
    /// changes are not in the scene's file yet).
    pub(crate) fn recovered_note(&mut self) {
        if let Some(p) = &self.gpu.recovered {
            self.saved_snapshot.clear();
            self.gpu.recovered_msg = Some(fill(
                t("Scene recovered from the emergency copy {} after the graphics card was lost: save it to keep the changes."),
                &[&p.display()],
            ));
            adam_core::session_log::line("gpu", &format!("scene recovered from {}", p.display()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovery_guidance_follows_the_device_that_drew_the_window() {
        let mut lost = Lost {
            processor: true,
            startup: true,
            before: None,
            reason: "Unexpected error variant".into(),
            copy: Ok("scene.backup.adam".into()),
            recover: true,
            asked: false,
        };
        let x = texts(&lost);
        assert!(x.cause.contains("software renderer during startup"));
        assert!(x.todo.contains("GEAR_COMP_GPU=0"));
        assert!(x.todo.contains("gear-comp --gpu cpu"));
        assert!(x.details.contains(&lost.reason));
        assert!(x.safe.contains("scene.backup.adam"));
        assert!(x.ask.contains("unsaved changes"));
        lost.startup = false;
        assert!(!texts(&lost).cause.contains("startup"));

        // A missing snapshot, even at startup, does not identify a processor device.
        lost.processor = false;
        lost.startup = true;
        lost.copy = Err("disk full".into());
        let x = texts(&lost);
        assert!(!x.todo.contains("cpu"));
        assert!(!x.todo.contains("GEAR_COMP_GPU"));
        assert!(x.cause.contains("unexpected error"));
        assert!(!x.cause.contains("reset"));
        assert!(x.safe.contains("disk full"));
        assert!(x.details.contains(&lost.reason));
    }
}
