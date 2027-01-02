//! Reports and the update check, made for a public repository: no sign-in, no token, and
//! nothing posted by the program.
//!
//! - Update notice: the repository's releases are read from the public API, once per launch, in
//!   a thread (unless the user switched the check off in the settings: then nothing is asked).
//!   A private repository, no network, a rate limit: nothing is shown. What the notice offers,
//!   and what it downloads and runs on Windows, is `update_ui.rs`.
//! - Help > Send a report…: the user writes the report, sees the facts that go with it, then
//!   copies it, or opens the project's new-issue page with title and text filled in. The log
//!   is never part of that: the user saves it to a file, reads it, and attaches it or not.
//!
//! An older build's sign-in in the Credential Manager is neither read nor removed.

use super::*;
use crate::i18n::{fill, t};
use crate::update_ui::{Msg, Updater};
use std::sync::mpsc::Sender;
use std::sync::OnceLock;

/// Longest address handed to the browser. Browsers and the project's site take more; the way a
/// system passes an address to its browser is the short link of the chain (about 2,000
/// characters on Windows).
const ADDRESS_LIMIT: usize = 2000;
/// Ends a description that did not fit in the address.
const CUT_NOTE: &str = "… (cut to fit the address: paste the full report here)";

// ---------------------------------------------------------------------------------------------
// Pure parts (unit-tested, no network)

/// `owner/name` when `s` is one (letters, digits, `-`, `_`, `.`): what the addresses are built
/// from. Nothing for an empty or odd value: no update check, no issue page.
fn repo_name(s: &str) -> Option<&str> {
    let ok = |p: &str| !p.is_empty() && p != "." && p != ".." && p.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
    let (owner, name) = s.split_once('/')?;
    (ok(owner) && ok(name)).then_some(s)
}

fn repo() -> Option<&'static str> {
    repo_name(REPO)
}

/// A request as it will be sent: its address and every header.
#[derive(Debug, Clone, PartialEq)]
struct Get {
    url: String,
    headers: Vec<(&'static str, String)>,
}

/// The public list of releases: no account, no token.
fn releases_request(repo: &str) -> Get {
    Get {
        url: format!("https://api.github.com/repos/{repo}/releases?per_page=10"),
        headers: vec![("Accept", "application/vnd.github+json".into()), ("X-GitHub-Api-Version", "2022-11-28".into()), ("User-Agent", user_agent())],
    }
}

/// `[0.3.0] first line of the description` (cut at about 70 characters).
pub fn issue_title(version: &str, desc: &str) -> String {
    let first = desc.lines().map(str::trim).find(|l| !l.is_empty()).unwrap_or("report");
    let line = match first.char_indices().nth(TITLE_CHARS) {
        Some((i, _)) => format!("{}…", first[..i].trim_end()),
        None => first.to_string(),
    };
    format!("[{version}] {line}")
}

/// The facts as the table the issue page shows.
fn facts_table(rows: &[(&str, String)]) -> String {
    let mut s = String::from("| | |\n|---|---|\n");
    for (k, v) in rows {
        s.push_str(&format!("| {k} | {} |\n", cell(v)));
    }
    s
}

/// The whole report: the description, then the facts. Nothing else is ever shared.
pub fn report_text(desc: &str, rows: &[(&str, String)]) -> String {
    format!("{}\n\n{}", desc.trim(), facts_table(rows))
}

/// One character of an address's query: letters, digits and `-._~` as they are, the rest as
/// the `%XX` of its UTF-8 bytes.
fn encode_char(c: char, out: &mut String) {
    if c.is_ascii_alphanumeric() || matches!(c, '-' | '.' | '_' | '~') {
        out.push(c);
    } else {
        let mut b = [0u8; 4];
        for byte in c.encode_utf8(&mut b).bytes() {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
}

fn encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 3);
    s.chars().for_each(|c| encode_char(c, &mut out));
    out
}

/// The project's new-issue page with the title and the report filled in, at most `limit`
/// characters long: (address, whole). When the report does not fit, the description is cut
/// (the facts stay) and `whole` is false: the user pastes the full report on the page.
pub fn issue_address(repo: &str, title: &str, desc: &str, rows: &[(&str, String)], limit: usize) -> (String, bool) {
    let base = format!("https://github.com/{repo}/issues/new?title={}&body=", encode(title));
    let full = encode(&report_text(desc, rows));
    if base.len() + full.len() <= limit {
        return (format!("{base}{full}"), true);
    }
    let tail = encode(&format!("\n\n{CUT_NOTE}\n\n{}", facts_table(rows)));
    if base.len() + tail.len() > limit {
        // not even the facts fit (a title of long characters): the title and the note alone
        return (format!("{base}{}", encode(CUT_NOTE)), false);
    }
    let room = limit - base.len() - tail.len();
    let mut head = String::new();
    let mut one = String::new();
    for c in desc.trim().chars() {
        one.clear();
        encode_char(c, &mut one);
        if head.len() + one.len() > room {
            break;
        }
        head.push_str(&one);
    }
    (format!("{base}{head}{tail}"), false)
}

/// The file "Save the log…" writes: the crash report when there is a recent one, then the end
/// of the session log, as plain text the user can read before sharing it.
pub fn log_file_text(version: &str, crash: Option<&str>, log: &str) -> String {
    let mut s = format!("Gear Comp {version}\n");
    if let Some(c) = crash {
        let c = match c.char_indices().nth(CRASH_CHARS) {
            Some((i, _)) => format!("{}\n… (crash report cut)", &c[..i]),
            None => c.to_string(),
        };
        s.push_str(&format!("\n== Crash report (last 24 h) ==\n{}\n", c.trim_end()));
    }
    let lines = log.lines().count();
    if lines == 0 {
        s.push_str("\n== Session log: empty ==\n");
    } else {
        s.push_str(&format!("\n== Session log (last {lines} lines) ==\n{}\n", log.trim_end()));
    }
    s
}

// ---------------------------------------------------------------------------------------------
// Network (a thread, once per launch)

fn get(req: &Get) -> Result<(u16, String), String> {
    let mut call = agent().get(&req.url);
    for (name, value) in &req.headers {
        call = call.header(*name, value.as_str());
    }
    let mut r = call.call().map_err(|e| e.to_string())?;
    let status = r.status().as_u16();
    Ok((status, r.body_mut().read_to_string().map_err(|e| e.to_string())?))
}

/// A newer release, or nothing: a private repository, no network or a refusal only leave a
/// line in the session log.
fn update_thread(tx: Sender<Msg>, ctx: egui::Context, repo: &'static str) {
    match get(&releases_request(repo)) {
        Ok((200, b)) => match crate::update::newest(&b, repo) {
            Some(release) if is_newer(&release.tag, VERSION) => {
                let offer = crate::update_ui::offer(release);
                let how = match &offer.one_click {
                    Ok((_, publisher)) => format!("its installer can be run from here if “{}” signed it", publisher.name),
                    Err(why) => format!("offered as a link to its page ({why:?})"),
                };
                adam_core::session_log::line("update", &format!("Gear Comp {} is available: {how}", offer.tag));
                let _ = tx.send(Msg::Offer(offer));
                ctx.request_repaint();
            }
            // nothing newer: what an earlier update downloaded has been installed, or is out of date
            Some(_) => crate::update::download::clear(&crate::update_ui::folder(), crate::update::INSTALLER_NAME),
            None => {}
        },
        Ok((s, b)) => adam_core::session_log::line("update", &format!("no update check: {s} {}", api_message(&b))),
        Err(e) => adam_core::session_log::line("update", &format!("no update check: {e}")),
    }
}

// ---------------------------------------------------------------------------------------------
// Interface

/// The facts that go with a report, in the order shown and written.
fn facts(scene: Option<&str>, gpu: &str) -> Vec<(&'static str, String)> {
    static SYSTEM: OnceLock<String> = OnceLock::new();
    let mut rows = vec![
        ("Version", VERSION.to_string()),
        ("System", SYSTEM.get_or_init(os_version).clone()),
        ("GPU", gpu.to_string()),
        ("RAM", format!("{} GB", crate::prefs::total_ram_gb())),
    ];
    if let Some(s) = scene {
        rows.push(("Scene", s.to_string()));
    }
    rows
}

struct Report {
    text: String,
    scene: bool,
    /// What the last button did, or why it could not.
    note: Option<Result<String, String>>,
}

pub struct Beta {
    started: bool,
    /// The setting "Check for updates at startup"; off, no request is made.
    check_updates: bool,
    /// The releases were asked for (once per launch).
    checked: bool,
    /// The notice of a newer release and what it can do (update_ui.rs).
    updater: Updater,
    /// The report being written, kept while its window is closed so a text is never lost.
    report: Report,
    report_open: bool,
}

impl Default for Beta {
    fn default() -> Self {
        Self { started: false, check_updates: true, checked: false, updater: Updater::default(), report: Report { text: String::new(), scene: true, note: None }, report_open: false }
    }
}

impl Beta {
    pub fn open_report(&mut self) {
        self.report_open = true;
        self.report.note = None;
    }

    /// The setting "Check for updates at startup", told before each frame: the releases are
    /// asked for once, at the first frame where it is on.
    pub fn check_updates(&mut self, on: bool) {
        self.check_updates = on;
    }

    /// "Install and restart" was clicked: the window asks about the scene as it does before
    /// quitting, then calls [`Beta::start_installer`].
    pub fn take_update_request(&mut self) -> bool {
        self.updater.take_request()
    }

    /// Runs the checked installer; true when the window must now close.
    pub fn start_installer(&mut self) -> bool {
        self.updater.start_installer()
    }

    fn start(&mut self) {
        self.started = true;
        // GEAR_COMP_SHOW_BETA=report,form,update…: windows and states shown without any network
        // (test screenshots)
        if let Ok(v) = std::env::var("GEAR_COMP_SHOW_BETA") {
            if v.contains("report") {
                self.report_open = true;
            }
            if v.contains("form") {
                self.report.text = "Viewer goes black after switching OCIO view\nSteps: open a scene, change the view twice.".into();
            }
            if v.contains("update") {
                self.updater.show_for_screenshot(&v, REPO);
            }
            // no request in a screenshot run
            self.checked = true;
        }
    }

    /// The reports part of the About window.
    pub fn about_ui(&mut self, ui: &mut egui::Ui) {
        ui.strong(t("Reports"));
        ui.weak(t("Gear Comp prepares the report and you post it yourself: nothing is sent without you."));
        if ui.link(t("Send a report…")).clicked() {
            self.open_report();
        }
    }

    /// Every frame: the update thread's answer, the report window and the update notice.
    pub fn frame(&mut self, ctx: &egui::Context, scene: &str, gpu: &str) {
        if !self.started {
            self.start();
        }
        if self.check_updates && !self.checked {
            self.checked = true;
            if let Some(repo) = repo() {
                let (tx, c) = (self.updater.sender(), ctx.clone());
                std::thread::spawn(move || update_thread(tx, c, repo));
            }
        }
        if self.report_open {
            self.report_window(ctx, scene, gpu);
        }
        self.updater.frame(ctx);
    }

    fn report_window(&mut self, ctx: &egui::Context, scene: &str, gpu: &str) {
        enum Do {
            Copy,
            SaveLog,
            OpenPage,
        }
        let mut open = true;
        let mut close = false;
        let mut action = None;
        // Esc closes the window once the text box has let go of the keyboard (its own Esc does that)
        crate::guide_ui::close_on_esc(ctx, &mut open);
        let rows = facts(self.report.scene.then_some(scene), gpu);
        egui::Window::new(t("Send a report")).id(egui::Id::new("beta_report")).open(&mut open).collapsible(false).default_width(540.0).pivot(egui::Align2::CENTER_CENTER).default_pos(ctx.content_rect().center()).show(ctx, |ui| {
            crate::guide_ui::mark(ui.ctx(), ui.layer_id(), t("Send a report"), ui.max_rect());
            let r = &mut self.report;
            ui.label(t("What happened, and what did you expect?"));
            ui.add(egui::TextEdit::multiline(&mut r.text).desired_rows(8).desired_width(f32::INFINITY).hint_text(t("Describe the problem or the suggestion. The first line becomes the title.")));
            ui.horizontal(|ui| {
                crate::guide_ui::checkbox(ui, &mut r.scene, "Include the scene name");
                if r.scene {
                    ui.weak(format!("({scene})"));
                }
            });
            ui.add_space(4.0);
            ui.label(t("The report is your text and these facts, nothing else:"));
            egui::Grid::new("beta_report_facts").num_columns(2).spacing([12.0, 2.0]).show(ui, |ui| {
                for (k, v) in &rows {
                    // the facts are shown as they are written in the report
                    ui.weak(*k);
                    ui.label(v);
                    ui.end_row();
                }
            });
            ui.add_space(4.0);
            ui.weak(t("Gear Comp posts nothing itself: you do, on the project's page, where issues are public."));
            ui.weak(t("The log is not in the report. It may contain file and folder names: save it and read it before you attach it."));
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                // the first line is the report's title: the buttons that share the text wait for one
                let empty = r.text.trim().is_empty();
                let b = crate::guide_ui::button_enabled(ui, !empty, "Copy the report");
                let b = if empty { b.on_disabled_hover_text(t("Give the report a title")) } else { b };
                if b.clicked() {
                    action = Some(Do::Copy);
                }
                if crate::guide_ui::button(ui, "Save the log…").clicked() {
                    action = Some(Do::SaveLog);
                }
                let b = crate::guide_ui::button_enabled(ui, !empty && repo().is_some(), "Open the issue page");
                let b = match (repo(), empty) {
                    (None, _) => b.on_disabled_hover_text(t("This build names no project page: copy the report and send it to whoever gave you Gear Comp.")),
                    (_, true) => b.on_disabled_hover_text(t("Give the report a title")),
                    _ => b.on_hover_text(t("Opens the page in your browser with the title and the report filled in. Nothing is posted until you submit it there.")),
                };
                if b.clicked() {
                    action = Some(Do::OpenPage);
                }
                if crate::guide_ui::button(ui, "Close").clicked() {
                    close = true;
                }
            });
            match &r.note {
                Some(Ok(m)) => {
                    ui.label(m);
                }
                Some(Err(e)) => {
                    ui.colored_label(ui.visuals().error_fg_color, e);
                }
                None => {}
            }
        });
        let r = &mut self.report;
        match action {
            Some(Do::Copy) => {
                ctx.copy_text(report_text(&r.text, &rows));
                r.note = Some(Ok(t("Report copied: paste it where you send it.").to_string()));
            }
            Some(Do::SaveLog) => {
                if let Some(path) = rfd::FileDialog::new().add_filter("Text", &["txt"]).set_file_name("gear-comp-log.txt").save_file() {
                    r.note = Some(match std::fs::write(&path, log_file_text(VERSION, recent_crash().as_deref(), &log_tail())) {
                        Ok(()) => Ok(fill(t("Log saved: {}"), &[&path.display()])),
                        Err(e) => Err(fill(t("The log was not saved: {}"), &[&e])),
                    });
                }
            }
            Some(Do::OpenPage) => {
                if let Some(repo) = repo() {
                    let (address, whole) = issue_address(repo, &issue_title(VERSION, &r.text), &r.text, &rows, ADDRESS_LIMIT);
                    if !whole {
                        ctx.copy_text(report_text(&r.text, &rows));
                    }
                    r.note = Some(match (open_url(&address), whole) {
                        (true, true) => Ok(t("The issue page is open in your browser. Nothing is posted until you submit it there.").to_string()),
                        (true, false) => Ok(t("The issue page is open in your browser with a shortened text, and the full report is copied: paste it there. Nothing is posted until you submit it.").to_string()),
                        (false, _) => Err(t("The browser could not be opened. Copy the report and post it on the project's page.").to_string()),
                    });
                }
            }
            None => {}
        }
        self.report_open = open && !close;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows() -> Vec<(&'static str, String)> {
        vec![("Version", "0.3.0".into()), ("GPU", "RTX | 5090".into()), ("Scene", "shot_010.adam".into())]
    }

    /// The address decoded back: what the browser will show in the form.
    fn decode(s: &str) -> String {
        let b = s.as_bytes();
        let mut out = Vec::new();
        let mut i = 0;
        while i < b.len() {
            if b[i] == b'%' {
                out.push(u8::from_str_radix(&s[i + 1..i + 3], 16).unwrap());
                i += 3;
            } else {
                out.push(b[i]);
                i += 1;
            }
        }
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn repository_names() {
        assert_eq!(repo_name("GearProductions/gear-comp"), Some("GearProductions/gear-comp"));
        assert_eq!(repo_name("some.one/a_fork-2"), Some("some.one/a_fork-2"));
        // nothing named, or something an address must not be built from
        for bad in ["", "gear-comp", "a/b/c", "/b", "a/", "a/..", "a b/c", "a/b?x=1", "a/b#c", "https://github.com/a/b"] {
            assert_eq!(repo_name(bad), None, "{bad}");
        }
        // the default repository is a usable name
        assert!(repo_name("GearProductions/gear-comp").is_some());
    }

    #[test]
    fn titles() {
        assert_eq!(issue_title("0.3.0", "\n  Crash when opening EXR  \nmore"), "[0.3.0] Crash when opening EXR");
        assert_eq!(issue_title("0.3.0", &"é".repeat(100)), format!("[0.3.0] {}…", "é".repeat(70)));
        assert_eq!(issue_title("1", "   "), "[1] report");
    }

    #[test]
    fn the_report_is_the_text_and_the_facts() {
        let r = report_text("  It broke.\nTwice.\n", &rows());
        assert_eq!(r, "It broke.\nTwice.\n\n| | |\n|---|---|\n| Version | 0.3.0 |\n| GPU | RTX \\| 5090 |\n| Scene | shot_010.adam |\n");
    }

    #[test]
    fn the_address_escapes_everything() {
        let desc = "Crash & burn: 100% of the time?\n#1 \"quoted\" + é / \\ <b>";
        let (a, whole) = issue_address("o/r", &issue_title("0.3.0", desc), desc, &rows(), ADDRESS_LIMIT);
        assert!(whole);
        let query = a.strip_prefix("https://github.com/o/r/issues/new?").unwrap();
        // only the two separators of the query are left as they are
        assert!(query.chars().all(|c| c.is_ascii_alphanumeric() || "-._~%=&".contains(c)), "{query}");
        assert_eq!(query.matches('&').count(), 1);
        assert_eq!(query.matches('=').count(), 2);
        let (title, body) = query.strip_prefix("title=").unwrap().split_once("&body=").unwrap();
        assert_eq!(decode(title), "[0.3.0] Crash & burn: 100% of the time?");
        assert_eq!(decode(body), report_text(desc, &rows()));
        assert_eq!(encode("a b+c&d=e/é\n"), "a%20b%2Bc%26d%3De%2F%C3%A9%0A");
    }

    #[test]
    fn a_long_report_is_cut_to_the_limit_and_keeps_its_facts() {
        for desc in ["word ".repeat(2000), "é".repeat(5000), "漢".repeat(5000), format!("title\n{}", "line\n".repeat(4000))] {
            let (a, whole) = issue_address("o/r", &issue_title("0.3.0", &desc), &desc, &rows(), ADDRESS_LIMIT);
            assert!(!whole);
            assert!(a.len() <= ADDRESS_LIMIT, "{}", a.len());
            // never cut inside an escaped character
            let body = decode(a.split_once("&body=").unwrap().1);
            assert!(body.ends_with(&format!("\n\n{CUT_NOTE}\n\n{}", facts_table(&rows()))), "{body}");
            assert!(desc.trim().starts_with(body.split(CUT_NOTE).next().unwrap().trim_end()));
        }
        // a short limit: the title and the note, still within it when they fit at all
        let (a, whole) = issue_address("o/r", "[1] t", "desc", &rows(), 200);
        assert!(!whole && a.len() <= 200, "{}", a.len());
        assert_eq!(decode(a.split_once("&body=").unwrap().1), CUT_NOTE);
    }

    #[test]
    fn the_log_never_goes_in_the_report_or_the_address() {
        let log = "12:00:01 opened D:/secret project/shot_010.adam";
        let desc = "It broke.";
        assert!(!report_text(desc, &rows()).contains("secret"));
        assert!(!issue_address("o/r", &issue_title("1", desc), desc, &rows(), ADDRESS_LIMIT).0.contains("secret"));
        // it only goes in the file the user saves
        let f = log_file_text("0.3.0", Some("panic at x\nstack"), log);
        assert_eq!(f, "Gear Comp 0.3.0\n\n== Crash report (last 24 h) ==\npanic at x\nstack\n\n== Session log (last 1 lines) ==\n12:00:01 opened D:/secret project/shot_010.adam\n");
        assert_eq!(log_file_text("0.3.0", None, ""), "Gear Comp 0.3.0\n\n== Session log: empty ==\n");
        let long = log_file_text("1", Some(&"c".repeat(CRASH_CHARS + 10)), "");
        assert!(long.contains("crash report cut") && long.matches('c').count() < CRASH_CHARS + 40);
    }

    /// The update check asks the public API and sends nothing that names the user.
    #[test]
    fn the_update_request_carries_no_token() {
        let req = releases_request("o/r");
        assert_eq!(req.url, "https://api.github.com/repos/o/r/releases?per_page=10");
        let names: Vec<String> = req.headers.iter().map(|(k, _)| k.to_ascii_lowercase()).collect();
        assert_eq!(names, ["accept", "x-github-api-version", "user-agent"]);
        for (k, v) in &req.headers {
            let (k, v) = (k.to_ascii_lowercase(), v.to_ascii_lowercase());
            assert!(!k.contains("auth") && !k.contains("cookie") && !v.contains("bearer") && !v.contains("token"), "{k}: {v}");
        }
    }

    /// This build has nothing to sign in with: no sign-in address, no application id, no token
    /// store in its source.
    #[test]
    fn nothing_of_the_sign_in_is_here() {
        let src = include_str!("open.rs");
        let code = src.split("#[cfg(test)]").next().unwrap();
        for word in ["Authorization", "client_id", "login/device", "access_token", "CredReadW", "CredWriteW", "CRED_TARGET"] {
            assert!(!code.contains(word), "{word}");
        }
    }
}
