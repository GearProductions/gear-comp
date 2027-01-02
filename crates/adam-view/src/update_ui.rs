//! The update notice: a newer release is offered in the window's corner,
//! with its page and, on Windows, "Update now".
//!
//! "Update now" exists only when the running program can vouch for what it would run: it was
//! put in place by the installer, it is signed, and the release has an installer
//! (`update::publisher`). Then the installer is downloaded in a thread (the notice shows the
//! progress and can stop it), checked (`update::install::verify`: size, checksum, a signature
//! Windows accepts, by the publisher of the running program), and offered: "Install and
//! restart" asks about unsaved changes as quitting does, runs the installer and closes Gear
//! Comp. In every other case the notice is the link to the release's page, with the reason on
//! hover. The buttons that download or run anything are the user's alone to click.

use crate::i18n::{fill, t};
use crate::update::download::{self, DownloadError, Progress};
use crate::update::install::{self, Refusal, Verified};
use crate::update::sign::Signer;
use crate::update::{Asset, NoOneClick, Release};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;

/// A newer release, and what can be done about it from the program.
#[derive(Debug, Clone)]
pub struct Offer {
    /// The release's version, as shown (no leading `v`).
    pub version: String,
    pub tag: String,
    /// The release's page.
    pub page: String,
    /// The installer and the publisher it must be signed by, or why there is no "Update now".
    pub one_click: Result<(Asset, Signer), NoOneClick>,
}

/// What stopped an update.
#[derive(Debug, Clone, PartialEq)]
pub enum Problem {
    Download(DownloadError),
    Refused(Refusal),
    /// The installer passed its checks and could not be started (the system's reason).
    Launch(String),
}

pub enum Msg {
    Offer(Offer),
    Done(Result<Verified, Problem>),
}

enum Stage {
    Offered,
    /// Downloading, then checking.
    Running { progress: Arc<Progress>, checking: Arc<AtomicBool> },
    /// Checked: waiting for the user. (Nothing held: a state drawn for a screenshot, which
    /// installs nothing.)
    Ready(Option<Verified>),
    Failed(Problem),
}

pub struct Updater {
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    offer: Option<Offer>,
    stage: Stage,
    /// "Install and restart" was clicked: the window asks about the scene, then calls
    /// [`Updater::start_installer`].
    request: bool,
}

impl Default for Updater {
    fn default() -> Self {
        let (tx, rx) = channel();
        Self { tx, rx, offer: None, stage: Stage::Offered, request: false }
    }
}

/// Where the installer is downloaded: a folder of the user's own.
pub fn folder() -> PathBuf {
    adam_core::platform::cache_root().join("update")
}

/// The offer for a newer release, as this copy of the program can take it. Reads this
/// program's own signature: call it from a thread.
pub fn offer(release: Release) -> Offer {
    let one_click = match std::env::current_exe() {
        Ok(exe) => crate::update::publisher(release.installer.as_ref(), &exe, install::installed_dir().as_deref(), crate::update::sign::signer_of).and_then(|publisher| release.installer.clone().map(|a| (a, publisher)).ok_or(NoOneClick::NoInstaller)),
        Err(_) => Err(NoOneClick::NotInstalled),
    };
    Offer { version: release.tag.trim_start_matches(['v', 'V']).to_string(), tag: release.tag, page: release.page, one_click }
}

fn mb(bytes: u64) -> u64 {
    bytes.div_ceil(1 << 20)
}

/// Why the notice has no "Update now", for the hover text of its link (nothing to say on the
/// systems that never have it).
fn why_no_one_click(why: &NoOneClick) -> Option<String> {
    Some(match why {
        NoOneClick::OtherSystem => return None,
        NoOneClick::NoInstaller => t("This release has no installer Gear Comp can take from here: its page has the files.").to_string(),
        NoOneClick::NotInstalled => t("This copy of Gear Comp was not put here by its installer (a portable folder, a build): the installer would update another copy. The release's page has the files.").to_string(),
        NoOneClick::Unsigned => t("This copy of Gear Comp is not signed by its publisher, so it cannot check that an installer comes from the same publisher, and runs none. The release's page has the files.").to_string(),
        NoOneClick::BadSignature(code) => fill(t("Windows does not accept the signature of this copy of Gear Comp ({}), so it cannot check that an installer comes from the same publisher, and runs none. The release's page has the files."), &[code]),
    })
}

/// What stopped an update, in a sentence.
fn problem_text(p: &Problem) -> String {
    match p {
        Problem::Download(DownloadError::Cancelled) => String::new(),
        Problem::Download(DownloadError::Network(e)) => fill(t("The download stopped ({}). What was received is kept: Try again goes on from there."), &[e]),
        Problem::Download(DownloadError::Status(s)) => fill(t("The server refused the download (answer {})."), &[s]),
        Problem::Download(DownloadError::TooLong) => t("The server sent more than the release announces: nothing was kept.").to_string(),
        Problem::Download(DownloadError::NoRoom(need)) => fill(t("Not enough room on the disk for the download: {} MB are needed in {}."), &[&mb(*need), &folder().display()]),
        Problem::Download(DownloadError::Io(e)) => fill(t("The download could not be written: {}"), &[e]),
        Problem::Refused(Refusal::Unreadable(e)) => fill(t("The downloaded installer cannot be read: {}"), &[e]),
        Problem::Refused(Refusal::Size { expected, found }) => fill(t("The downloaded file is not the size the release announces ({} bytes, not {}): it was removed and not run."), &[found, expected]),
        Problem::Refused(Refusal::Checksum) => t("The downloaded file does not match the checksum of the release: it was removed and not run.").to_string(),
        Problem::Refused(Refusal::Unsigned) => t("The downloaded installer is not signed: it was removed and not run.").to_string(),
        Problem::Refused(Refusal::BadSignature(code)) => fill(t("Windows does not accept the downloaded installer's signature ({}): it was removed and not run."), &[code]),
        Problem::Refused(Refusal::OtherPublisher { installer, program }) => fill(t("The downloaded installer is signed by “{}”, and this copy of Gear Comp by “{}”: it was removed and not run."), &[installer, program]),
        Problem::Launch(e) => fill(t("The installer could not be started: {}"), &[e]),
    }
}

impl Updater {
    /// Where the release check sends its answer.
    pub fn sender(&self) -> Sender<Msg> {
        self.tx.clone()
    }

    /// A state of the notice drawn without any network (`GEAR_COMP_SHOW_BETA`, test screenshots):
    /// `update` (the link alone), `update-now`, `update-running`, `update-ready`,
    /// `update-failed`.
    pub fn show_for_screenshot(&mut self, words: &str, repo: &str) {
        let asset = Asset { name: crate::update::INSTALLER_NAME.into(), url: format!("https://github.com/{repo}/releases/download/v0.2.0-beta.2/{}", crate::update::INSTALLER_NAME), size: 747 << 20, sha256: None };
        let publisher = Signer { subject: b"example".to_vec(), name: "Gear Productions".into() };
        let eligible = ["update-now", "update-running", "update-ready", "update-failed"].iter().any(|w| words.contains(w));
        self.offer = Some(Offer {
            version: "0.2.0-beta.2".into(),
            tag: "v0.2.0-beta.2".into(),
            page: format!("https://github.com/{repo}/releases"),
            one_click: if eligible { Ok((asset, publisher)) } else { Err(NoOneClick::Unsigned) },
        });
        if words.contains("update-running") {
            let progress = Arc::new(Progress::default());
            progress.done.store(312 << 20, Ordering::Relaxed);
            progress.total.store(747 << 20, Ordering::Relaxed);
            self.stage = Stage::Running { progress, checking: Arc::new(AtomicBool::new(false)) };
        } else if words.contains("update-ready") {
            self.stage = Stage::Ready(None);
        } else if words.contains("update-failed") {
            self.stage = Stage::Failed(Problem::Refused(Refusal::OtherPublisher { installer: "Someone Else Ltd".into(), program: "Gear Productions".into() }));
        }
    }

    /// "Install and restart" was clicked since the last call.
    pub fn take_request(&mut self) -> bool {
        std::mem::take(&mut self.request)
    }

    /// Runs the checked installer; true when it was started (the caller then closes the
    /// program). Otherwise the notice says why.
    pub fn start_installer(&mut self) -> bool {
        let Stage::Ready(held) = &mut self.stage else { return false };
        let Some(verified) = held.take() else { return false };
        let started = std::env::current_exe().and_then(|exe| install::launch(verified, &exe));
        match started {
            Ok(()) => {
                adam_core::session_log::line("update", "the installer was started: Gear Comp closes");
                true
            }
            Err(e) => {
                adam_core::session_log::line("update", &format!("the installer could not be started: {e}"));
                self.stage = Stage::Failed(Problem::Launch(e.to_string()));
                false
            }
        }
    }

    /// Starts the download and the checks, in a thread.
    fn start_download(&mut self, ctx: &egui::Context) {
        let Some(Offer { tag, one_click: Ok((asset, publisher)), .. }) = self.offer.clone() else { return };
        let progress = Arc::new(Progress::default());
        progress.total.store(asset.size, Ordering::Relaxed);
        let checking = Arc::new(AtomicBool::new(false));
        self.stage = Stage::Running { progress: progress.clone(), checking: checking.clone() };
        let (tx, ctx) = (self.tx.clone(), ctx.clone());
        std::thread::spawn(move || {
            let dir = folder();
            let source = download::Https::new(&format!("GearComp/{}", crate::beta::VERSION));
            let result = download::fetch(&source, &tag, &asset, &dir, adam_core::platform::free_disk(&adam_core::platform::cache_root()), &progress).map_err(Problem::Download).and_then(|file| {
                checking.store(true, Ordering::Relaxed);
                ctx.request_repaint();
                install::verify(&asset, &file, &publisher).map_err(|refusal| {
                    // a file that failed its checks is not kept: the next try downloads it again
                    download::clear(&dir, &asset.name);
                    Problem::Refused(refusal)
                })
            });
            match &result {
                Ok(v) => adam_core::session_log::line("update", &format!("{} downloaded and checked: signed by the publisher of this program", v.path().display())),
                Err(p) => adam_core::session_log::line("update", &format!("update stopped: {p:?}")),
            }
            let _ = tx.send(Msg::Done(result));
            ctx.request_repaint();
        });
    }

    /// Every frame: the threads' answers, then the notice.
    pub fn frame(&mut self, ctx: &egui::Context) {
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                Msg::Offer(o) => {
                    self.offer = Some(o);
                    self.stage = Stage::Offered;
                }
                Msg::Done(Ok(v)) => self.stage = Stage::Ready(Some(v)),
                Msg::Done(Err(Problem::Download(DownloadError::Cancelled))) => self.stage = Stage::Offered,
                Msg::Done(Err(p)) => self.stage = Stage::Failed(p),
            }
        }
        self.notice(ctx);
    }

    fn notice(&mut self, ctx: &egui::Context) {
        let Some(offer) = self.offer.clone() else { return };
        enum Do {
            Download,
            Cancel,
            Install,
            Page,
            Hide,
        }
        let mut action = None;
        let running = matches!(self.stage, Stage::Running { .. });
        egui::Area::new(egui::Id::new("beta_update")).anchor(egui::Align2::RIGHT_TOP, egui::vec2(-12.0, 34.0)).order(egui::Order::Foreground).show(ctx, |ui| {
            egui::Frame::popup(ui.style()).show(ui, |ui| {
                ui.set_max_width(460.0);
                ui.horizontal(|ui| {
                    match &self.stage {
                        Stage::Ready(_) => ui.label(fill(t("Gear Comp {} is ready to install"), &[&offer.version])),
                        _ => ui.label(fill(t("Gear Comp {} is available"), &[&offer.version])),
                    };
                    match (&self.stage, &offer.one_click) {
                        (Stage::Offered, Ok((asset, publisher))) => {
                            // downloads a program to run it: the user's alone to click, never an agent's
                            let _user = crate::guide_ui::UserOnly::scope();
                            let tip = fill(t("Downloads the installer ({} MB), checks that it is signed by “{}” as this copy of Gear Comp is, then offers to install it. You can go on working meanwhile."), &[&mb(asset.size), &publisher.name]);
                            if crate::guide_ui::button(ui, "Update now").on_hover_text(tip).clicked() {
                                action = Some(Do::Download);
                            }
                        }
                        (Stage::Failed(_), Ok(_)) => {
                            let _user = crate::guide_ui::UserOnly::scope();
                            if crate::guide_ui::button(ui, "Try again").clicked() {
                                action = Some(Do::Download);
                            }
                        }
                        (Stage::Ready(_), _) => {
                            // runs the installer: the user's alone to click as well
                            let _user = crate::guide_ui::UserOnly::scope();
                            if crate::guide_ui::button(ui, "Install and restart").on_hover_text(t("Gear Comp asks about unsaved changes, closes, the installer replaces this version, and Gear Comp starts again.")).clicked() {
                                action = Some(Do::Install);
                            }
                        }
                        _ => {}
                    }
                    if !running {
                        let link = ui.link(t("Download"));
                        crate::guide_ui::mark_response(ui, t("Download"), &link);
                        let tip = match &offer.one_click {
                            Err(why) => why_no_one_click(why),
                            Ok(_) => None,
                        };
                        let link = link.on_hover_text(tip.unwrap_or_else(|| t("Opens the release's page in the browser.").to_string()));
                        if link.clicked() {
                            action = Some(Do::Page);
                        }
                        if ui.small_button("×").on_hover_text(t("Hide")).clicked() {
                            action = Some(Do::Hide);
                        }
                    }
                });
                match &self.stage {
                    Stage::Running { progress, checking } => {
                        ui.horizontal(|ui| {
                            if checking.load(Ordering::Relaxed) {
                                ui.spinner();
                                ui.label(t("Checking the download…"));
                            } else {
                                let (done, total) = (progress.done.load(Ordering::Relaxed), progress.total.load(Ordering::Relaxed).max(1));
                                ui.add(egui::ProgressBar::new(done as f32 / total as f32).text(fill(t("{} of {} MB"), &[&(done >> 20), &mb(total)])).desired_width(280.0));
                                if crate::guide_ui::button(ui, "Cancel").on_hover_text(t("Stops the download. What was received is kept for the next time.")).clicked() {
                                    action = Some(Do::Cancel);
                                }
                            }
                        });
                        // the bar moves without any input
                        ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
                    }
                    Stage::Failed(p) => {
                        ui.colored_label(ui.visuals().warn_fg_color, problem_text(p));
                    }
                    _ => {}
                }
            });
        });
        match action {
            Some(Do::Download) => self.start_download(ctx),
            Some(Do::Cancel) => {
                if let Stage::Running { progress, .. } = &self.stage {
                    progress.cancel.store(true, Ordering::Relaxed);
                }
            }
            Some(Do::Install) => self.request = true,
            Some(Do::Page) => {
                crate::beta::open_url(&offer.page);
            }
            // the checked file stays where it is: the next launch finds it and checks it again
            Some(Do::Hide) => {
                self.offer = None;
                self.stage = Stage::Offered;
            }
            None => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frames(u: &mut Updater) -> Vec<String> {
        let ctx = egui::Context::default();
        crate::theme::install_fonts(&ctx);
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1600.0, 1000.0));
        for _ in 0..3 {
            let raw = egui::RawInput { screen_rect: Some(screen), ..Default::default() };
            let _ = crate::test_frame(&ctx, raw, |ui| u.frame(ui.ctx()));
        }
        crate::guide_ui::visible()
    }

    fn refused(path: &str) {
        for python_ok in [false, true] {
            let err = crate::guide_ui::ask_click(path, python_ok).unwrap_err();
            assert!(err.contains("can only be clicked by the user"), "{path}: {err}");
        }
    }

    /// What downloads or runs the installer is the user's alone to click: list_ui marks it
    /// "user only" and an agent's click is refused, with or without the Python box. The link
    /// to the release's page is an ordinary element.
    #[test]
    fn update_now_and_install_are_the_users_alone_to_click() {
        let user_only = |seen: &[String], name: &str| seen.iter().any(|v| v.starts_with(&format!("{name}  @")) && v.ends_with("(user only)"));
        let mut u = Updater::default();
        u.show_for_screenshot("update-now", "o/r");
        let seen = frames(&mut u);
        assert!(user_only(&seen, "update now"), "{seen:?}");
        assert!(seen.iter().any(|v| v.starts_with("download  @") && !v.contains("user only")), "{seen:?}");
        refused("Update now");

        let mut u = Updater::default();
        u.show_for_screenshot("update-ready", "o/r");
        let seen = frames(&mut u);
        assert!(user_only(&seen, "install and restart"), "{seen:?}");
        refused("Install and restart");

        let mut u = Updater::default();
        u.show_for_screenshot("update-failed", "o/r");
        let seen = frames(&mut u);
        assert!(user_only(&seen, "try again"), "{seen:?}");
        refused("Try again");
        assert!(!u.take_request(), "drawing asks for nothing");
    }

    /// A copy that cannot vouch for an installer (not signed, not installed, another system)
    /// gets the link alone: nothing on screen downloads or runs anything.
    #[test]
    fn without_a_publisher_the_notice_is_the_link_alone() {
        for why in [NoOneClick::Unsigned, NoOneClick::NotInstalled, NoOneClick::NoInstaller, NoOneClick::OtherSystem, NoOneClick::BadSignature("0x800B0109".into())] {
            let mut u = Updater::default();
            u.offer = Some(Offer { version: "9.0.0".into(), tag: "v9.0.0".into(), page: "https://github.com/o/r/releases/tag/v9.0.0".into(), one_click: Err(why.clone()) });
            let seen = frames(&mut u);
            assert!(seen.iter().any(|v| v.starts_with("download  @")), "{why:?}: {seen:?}");
            for name in ["update now", "install and restart", "try again"] {
                assert!(!seen.iter().any(|v| v.starts_with(&format!("{name}  @"))), "{why:?}: {name} is drawn: {seen:?}");
            }
            // the reason is said, except where there is nothing to explain
            assert_eq!(why_no_one_click(&why).is_some(), why != NoOneClick::OtherSystem);
            // and nothing can be started behind the notice's back
            assert!(!u.start_installer());
        }
    }

    /// A screenshot state holds no checked file, so it starts nothing; neither does a notice
    /// that is only offered, downloading or failed.
    #[test]
    fn only_a_checked_file_is_ever_started() {
        for words in ["update", "update-now", "update-running", "update-ready", "update-failed"] {
            let mut u = Updater::default();
            u.show_for_screenshot(words, "o/r");
            assert!(!u.start_installer(), "{words}");
        }
    }

    /// Every stop has its sentence, and a refusal says the file was not run.
    #[test]
    fn every_problem_is_said() {
        let refusals = [
            Refusal::Size { expected: 10, found: 9 },
            Refusal::Checksum,
            Refusal::Unsigned,
            Refusal::BadSignature("0x80096010".into()),
            Refusal::OtherPublisher { installer: "Someone".into(), program: "Gear".into() },
        ];
        for r in refusals {
            let text = problem_text(&Problem::Refused(r.clone()));
            assert!(text.contains("not run"), "{r:?}: {text}");
        }
        for d in [DownloadError::Network("timeout".into()), DownloadError::Status(404), DownloadError::TooLong, DownloadError::NoRoom(5 << 20), DownloadError::Io("disk".into())] {
            assert!(!problem_text(&Problem::Download(d.clone())).is_empty(), "{d:?}");
        }
        assert!(problem_text(&Problem::Download(DownloadError::Cancelled)).is_empty(), "a cancel is not a problem to show");
        assert!(problem_text(&Problem::Launch("denied".into())).contains("denied"));
    }
}
