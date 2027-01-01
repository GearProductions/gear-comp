//! Interface elements the assistant can point at, in the main window and in the detached ones
//! (second screen). Buttons, menus, check boxes, labels, tabs and windows register their place
//! under their visible text as they are drawn; a guide step naming one ("Assistant > Connection…") gets
//! an orange frame around it, and the rest of its window darkens around a soft lit circle that
//! closes in on it. A menu entry that is not open yet falls back to its menu. The assistant can
//! also click them, element by element along a path (the menu opens, then its entry is clicked):
//! pointer events given to the main window, a system click (the pointer put back after) in a
//! detached one.
//!
//! Elements drawn inside a `RunsPython` scope (Scripts menu entries, the Script Editor's Run,
//! script panels…) are marked as running Python: an agent's click on one is refused unless the
//! user ticked Assistant > Let agents run Python scripts. The user's own clicks are not affected.
//!
//! Elements drawn inside a `UserOnly` scope decide what agents or third-party code may do on this
//! computer (the Assistant menu's boxes, the Add-ons window, a server's start and network
//! controls): an agent's click on one is always refused. A click is also refused when it would
//! land on a guarded element drawn over the one named (a dialog or an open menu on top of it).

use std::cell::RefCell;
use std::collections::HashMap;

use egui::ViewportId;

use crate::i18n::t;

/// How long a place stays known after it was last drawn (seconds): a closed menu's entries are
/// forgotten quickly, so a click never lands where an entry used to be.
const KEEP: f64 = 0.25;
const KEEP_CLICK: f64 = 0.15;

/// What an agent's click on an element is held to, from the scopes open when it was drawn.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
struct Guard {
    /// Clicking it runs Python: only once the user lets agents run Python.
    python: bool,
    /// Only the user clicks it.
    user_only: bool,
}

impl Guard {
    /// Why an agent may not click `what`, drawn under this guard (None: it may).
    fn refusal(self, what: &str, python_ok: bool) -> Option<String> {
        if self.user_only {
            Some(user_refusal(what))
        } else if self.python && !python_ok {
            Some(python_refusal(what))
        } else {
            None
        }
    }
}

#[derive(Default)]
struct Places {
    /// Each element: its place, when it was drawn (seconds, and the pass of the main window),
    /// what an agent's click on it is held to. The menu bar's own entries (`bar_menu`) are kept
    /// apart: "Workspace > Assistant" is the Workspace menu's entry, not the bar's Assistant menu.
    marks: HashMap<(ViewportId, String, bool), (egui::Rect, f64, Guard, u64)>,
    /// The menus drawn open: their name, whether it is the menu bar's, and the pass that drew them.
    opened: HashMap<(String, bool), u64>,
    spots: Vec<(ViewportId, egui::Rect, f64)>,
    /// Each window: where its inside starts on the desktop (points), its scale, its title.
    views: HashMap<ViewportId, (egui::Pos2, f32, String)>,
}

thread_local! {
    static PLACES: RefCell<Places> = RefCell::new(Places::default());
    /// The guide step whose darkening the user lifted by pointing at what it shows (to see live
    /// the knob being turned); back at the next step.
    static LIFTED: std::cell::Cell<u64> = const { std::cell::Cell::new(u64::MAX) };
    static START: std::time::Instant = std::time::Instant::now();
    /// `RunsPython` scopes open now: the elements drawn meanwhile run Python.
    static PYTHON_SCOPE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// `UserOnly` scopes open now: the elements drawn meanwhile are the user's alone to click.
    static USER_SCOPE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// Passes of the main window so far (counted in `drive`).
    static PASS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Whether an element drawn at `at` (seconds) in pass `pass` still counts as on screen: drawn in
/// the last `keep` seconds, or in this pass or the one before. A pass that takes seconds (a
/// tracking step on a large image, say) leaves the panel's elements known, while a closed menu's
/// entries are still forgotten after a pass.
fn fresh(now: f64, at: f64, pass: u64, keep: f64) -> bool {
    now - at <= keep || pass + 1 >= PASS.with(|p| p.get())
}

/// While it lives, the elements drawn are marked as running Python when clicked (whatever draws
/// them: guide_ui widgets or `mark`): `let _py = guide_ui::RunsPython::scope();`.
pub struct RunsPython(());

impl RunsPython {
    pub fn scope() -> RunsPython {
        PYTHON_SCOPE.with(|d| d.set(d.get() + 1));
        RunsPython(())
    }
}

impl Drop for RunsPython {
    fn drop(&mut self) {
        PYTHON_SCOPE.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

/// An agent's click refused on an element that runs Python ({}: the element).
pub const PYTHON_CLICK: &str = "“{}” runs Python code: an agent may click it only once the user has ticked Assistant > Let agents run Python scripts (ask the user to tick it, or to click it themselves)";

fn python_refusal(what: &str) -> String {
    PYTHON_CLICK.replace("{}", what)
}

/// While it lives, the elements drawn are marked as the user's alone to click (whatever draws
/// them: guide_ui widgets or `mark`): `let _user = guide_ui::UserOnly::scope();`. For what
/// decides the rights of agents or of third-party code on this computer: an agent's click on
/// one is refused whatever the user has allowed.
pub struct UserOnly(());

impl UserOnly {
    pub fn scope() -> UserOnly {
        USER_SCOPE.with(|d| d.set(d.get() + 1));
        UserOnly(())
    }
}

impl Drop for UserOnly {
    fn drop(&mut self) {
        USER_SCOPE.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

/// An agent's click refused on an element only the user clicks ({}: the element).
pub const USER_CLICK: &str = "“{}” can only be clicked by the user (it decides what agents or third-party code may do on this computer): ask the user to do it";

fn user_refusal(what: &str) -> String {
    USER_CLICK.replace("{}", what)
}

/// Seconds, the same clock for every window.
fn clock() -> f64 {
    START.with(|s| s.elapsed().as_secs_f64())
}

fn global(ctx: &egui::Context, layer: egui::LayerId, rect: egui::Rect) -> egui::Rect {
    match ctx.layer_transform_to_global(layer) {
        Some(tr) => tr * rect,
        None => rect,
    }
}

/// Comparable form of a visible text: no case, no surrounding blanks, no trailing "…" / ":".
fn norm(s: &str) -> String {
    // a name copied from list_ui keeps its place after "  @": not part of the text
    let s = s.split("  @ ").next().unwrap_or(s);
    let mut s = s.trim().to_lowercase();
    loop {
        let cut = s.trim_end_matches(['…', ':', '.', ' ']).to_string();
        if cut == s {
            break;
        }
        s = cut;
    }
    s.trim_start_matches(['⧉', '◀', '▶', ' ']).trim().to_string()
}

fn note_view(ctx: &egui::Context, p: &mut Places) {
    let (inner, title) = ctx.input(|i| (i.viewport().inner_rect, i.viewport().title.clone()));
    if let Some(r) = inner {
        p.views.insert(ctx.viewport_id(), (r.min, ctx.pixels_per_point(), title.unwrap_or_default()));
    }
}

/// Records where `text` is drawn, in the window being drawn.
pub fn mark(ctx: &egui::Context, layer: egui::LayerId, text: &str, rect: egui::Rect) {
    mark_as(ctx, layer, text, rect, false);
}

fn mark_as(ctx: &egui::Context, layer: egui::LayerId, text: &str, rect: egui::Rect, bar: bool) {
    let rect = global(ctx, layer, rect);
    PLACES.with(|p| {
        let mut p = p.borrow_mut();
        note_view(ctx, &mut p);
        let guard = Guard { python: PYTHON_SCOPE.with(|d| d.get() > 0), user_only: USER_SCOPE.with(|d| d.get() > 0) };
        p.marks.insert((ctx.viewport_id(), norm(text), bar), (rect, clock(), guard, PASS.with(|p| p.get())));
    });
}

fn mark_ui(ui: &egui::Ui, text: &str, rect: egui::Rect) {
    mark(ui.ctx(), ui.layer_id(), text, rect);
}

/// Where an element was drawn in the last `keep` seconds: the main window first, otherwise the
/// detached window that drew it last; and what an agent's click on it is held to. `first`: it
/// starts the path, where the menu bar's entry of that name comes before any other.
fn find_within(text: &str, first: bool, keep: f64) -> Option<(ViewportId, egui::Rect, Guard)> {
    let keys = [norm(text), norm(&crate::i18n::t_dyn(text))];
    let now = clock();
    PLACES.with(|p| {
        let p = p.borrow();
        let mut best: Option<(ViewportId, egui::Rect, f64, Guard)> = None;
        for ((vp, k, bar), (r, at, py, pass)) in &p.marks {
            if !fresh(now, *at, *pass, keep) || !keys.contains(k) || (*bar && !first) {
                continue;
            }
            if *bar {
                return Some((*vp, *r, *py));
            }
            let better = match best {
                None => true,
                Some((bv, _, bat, _)) => (*vp == ViewportId::ROOT && bv != ViewportId::ROOT) || (bv != ViewportId::ROOT && *vp != ViewportId::ROOT && *at > bat),
            };
            if better {
                best = Some((*vp, *r, *at, *py));
            }
        }
        best.map(|(v, r, _, py)| (v, r, py))
    })
}

/// Why an agent's press at `pos` of window `vp`, aimed at `what`, is refused: a guarded element
/// is drawn there (a dialog's button, an open menu's entry on top of what was named), so the
/// click would land on it. Where two elements overlap the marks do not say which is on top: the
/// click is refused either way.
fn refusal_at(what: &str, vp: ViewportId, pos: egui::Pos2, python_ok: bool) -> Option<String> {
    let now = clock();
    PLACES.with(|p| {
        let p = p.borrow();
        let mut over: Vec<(&String, String)> = p
            .marks
            .iter()
            .filter(|((v, ..), (r, at, _, pass))| *v == vp && fresh(now, *at, *pass, KEEP) && r.contains(pos))
            .filter_map(|((_, k, _), (_, _, guard, _))| guard.refusal(k, python_ok).map(|why| (k, why)))
            .collect();
        // the same answer whatever the map's order
        over.sort();
        over.first().map(|(k, why)| format!("a click on “{what}” would land on “{k}”: {why}"))
    })
}

/// The element a path names ("Assistant > Connection…"): the deepest one on screen, its window, and
/// whether it is the one asked for (false: a menu to open first).
pub fn locate(path: &str) -> Option<(ViewportId, egui::Rect, bool)> {
    let parts: Vec<&str> = path.split('>').map(str::trim).filter(|s| !s.is_empty()).collect();
    for (i, p) in parts.iter().enumerate().rev() {
        if let Some((v, r, _)) = find_within(p, i == 0, KEEP) {
            return Some((v, r, i + 1 == parts.len()));
        }
    }
    None
}

/// Every element on screen (visible text @ its centre in points, and its window when it is a
/// detached one), for the assistant to choose from.
pub fn visible() -> Vec<String> {
    let now = clock();
    PLACES.with(|p| {
        let p = p.borrow();
        let mut v: Vec<String> = p
            .marks
            .iter()
            .filter(|(_, (_, at, _, pass))| fresh(now, *at, *pass, 1.0))
            .map(|((vp, k, _), (r, _, guard, _))| {
                let win = if *vp == ViewportId::ROOT { String::new() } else { format!("  (window “{}”)", p.views.get(vp).map(|w| w.2.as_str()).unwrap_or("detached")) };
                // what click_ui refuses, said where the agent chooses
                let held = if guard.user_only {
                    "  (user only)"
                } else if guard.python {
                    "  (runs Python)"
                } else {
                    ""
                };
                format!("{k}  @ {:.0},{:.0}{win}{held}", r.center().x, r.center().y)
            })
            .collect();
        v.sort();
        v
    })
}

/// Keeps `rect` (drawn on `layer`) lit while the guide darkens the rest of its window.
pub fn spot(ctx: &egui::Context, layer: egui::LayerId, rect: egui::Rect) {
    if !rect.is_positive() {
        return;
    }
    let (rect, at, vp) = (global(ctx, layer, rect), clock(), ctx.viewport_id());
    PLACES.with(|p| {
        let mut p = p.borrow_mut();
        p.spots.retain(|(v, r, t)| at - t <= KEEP && !(*v == vp && *r == rect));
        p.spots.push((vp, rect, at));
    });
}

/// The part of a window that is on its screen (a window larger than the screen, as left by a
/// session on a bigger one, would hide what is placed at its far edges).
pub fn visible_rect(ctx: &egui::Context) -> egui::Rect {
    let c = ctx.content_rect();
    ctx.input(|i| {
        let v = i.viewport();
        match (v.monitor_size, v.inner_rect) {
            (Some(m), Some(r)) if m.x > 0.0 && m.y > 0.0 => {
                let w = (m.x - r.min.x.max(0.0) % m.x).max(300.0);
                let h = (m.y - r.min.y.max(0.0) % m.y).max(200.0);
                egui::Rect::from_min_size(c.min, egui::vec2(c.width().min(w), c.height().min(h)))
            }
            _ => c,
        }
    })
}

fn smoothstep(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// The window being drawn darkened around what the guide shows in it: a soft lit circle around
/// each place, at once (no animation), and `also` (the guide's own window) left lit. Nothing when
/// the step shows no place in this window, nor once the user has pointed at one of its places
/// during step `rev` (they are trying it: the whole window stays visible until the next step).
pub fn spotlight(ctx: &egui::Context, also: Option<egui::Rect>, rev: u64) {
    let (tnow, vp) = (clock(), ctx.viewport_id());
    let spots: Vec<egui::Rect> = PLACES.with(|p| p.borrow().spots.iter().filter(|(v, _, at)| *v == vp && tnow - at <= KEEP).map(|(_, r, _)| *r).collect());
    if spots.is_empty() {
        return;
    }
    if let Some(p) = ctx.input(|i| i.pointer.hover_pos()) {
        if spots.iter().any(|r| r.expand(6.0).contains(p)) {
            LIFTED.with(|l| l.set(rev));
        }
    }
    if LIFTED.with(|l| l.get()) == rev {
        return;
    }
    let screen = visible_rect(ctx);
    // only what is shown stays lit: its own rectangle (a few pixels around it), a short soft edge
    let lit: Vec<egui::Rect> = spots.iter().map(|r| r.expand(5.0)).chain(also).collect();
    let dim = 165.0;
    let alpha = |p: egui::Pos2| -> u8 {
        let mut a = 1.0f32;
        for w in &lit {
            let d = egui::vec2((w.left() - p.x).max(p.x - w.right()).max(0.0), (w.top() - p.y).max(p.y - w.bottom()).max(0.0)).length();
            a = a.min(smoothstep(d / 6.0));
        }
        (dim * a) as u8
    };
    // grid lines on the lit rectangles' edges and their soft border (the darkness is even
    // elsewhere): sharp edges exactly where the elements are
    let lines = |lo: f32, hi: f32, edges: &mut dyn Iterator<Item = (f32, f32)>| -> Vec<f32> {
        let mut v = vec![lo, hi];
        for (a, b) in edges {
            v.extend([a - 6.0, a, b, b + 6.0]);
        }
        let mut v: Vec<f32> = v.into_iter().map(|x| x.clamp(lo, hi)).collect();
        v.sort_by(f32::total_cmp);
        v.dedup_by(|a, b| (*a - *b).abs() < 0.5);
        v
    };
    let xs = lines(screen.left(), screen.right(), &mut lit.iter().map(|r| (r.left(), r.right())));
    let ys = lines(screen.top(), screen.bottom(), &mut lit.iter().map(|r| (r.top(), r.bottom())));
    let (nx, ny) = (xs.len() as u32, ys.len() as u32);
    let mut mesh = egui::Mesh::default();
    for &y in &ys {
        for &x in &xs {
            let p = egui::pos2(x, y);
            mesh.colored_vertex(p, egui::Color32::from_black_alpha(alpha(p)));
        }
    }
    for j in 0..ny - 1 {
        for i in 0..nx - 1 {
            let v = j * nx + i;
            mesh.add_triangle(v, v + 1, v + nx);
            mesh.add_triangle(v + 1, v + nx + 1, v + nx);
        }
    }
    ctx.layer_painter(egui::LayerId::new(egui::Order::Tooltip, egui::Id::new("adam_guide_dim"))).add(egui::Shape::mesh(mesh));
}

/// Orange frame around the element `path` names when it is in the window being drawn, on top of
/// menus and windows; a pulsing outline when it is the menu to open first. Its place, if so.
pub fn paint(ctx: &egui::Context, path: &str) -> Option<egui::Rect> {
    let (vp, rect, exact) = locate(path)?;
    if vp != ctx.viewport_id() {
        return None;
    }
    spot(ctx, egui::LayerId::background(), rect);
    let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Tooltip, egui::Id::new("adam_guide_ui")));
    let orange = egui::Color32::from_rgb(255, 150, 30);
    let pulse = if exact { 1.0 } else { 0.55 + 0.45 * (clock() * 4.0).sin().abs() as f32 };
    painter.rect_stroke(rect.expand(4.0), 5.0, egui::Stroke::new(3.0, orange.gamma_multiply(pulse)), egui::StrokeKind::Outside);
    if !exact {
        ctx.request_repaint_after(std::time::Duration::from_millis(50));
    }
    Some(rect)
}

/// In a detached window: the step's element framed when it is there, its text in a bubble beside
/// it, the rest of the window darkened around it and around the nodes the step shows there (the
/// guide's own window, with Next / Close, stays in the main window).
pub fn detached_overlay(ctx: &egui::Context, ui_path: &str, text: &str, rev: u64) {
    let mut bubble = None;
    let framed = if ui_path.is_empty() { None } else { paint(ctx, ui_path) };
    if let Some(r) = framed.filter(|_| !text.is_empty()) {
        let vis = visible_rect(ctx);
        let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Tooltip, egui::Id::new("adam_guide_bubble")));
        let ink = egui::Color32::from_gray(25);
        let galley = painter.layout(text.to_string(), egui::FontId::proportional(13.0), ink, 280.0);
        let size = galley.size() + egui::Vec2::splat(16.0);
        let x = if r.right() + 24.0 + size.x < vis.right() { r.right() + 24.0 } else { (r.left() - 24.0 - size.x).max(vis.left() + 4.0) };
        let b = egui::Rect::from_min_size(egui::pos2(x, r.top().min(vis.bottom() - size.y - 4.0).max(vis.top() + 4.0)), size);
        let orange = egui::Color32::from_rgb(255, 150, 30);
        painter.rect_filled(b, 6.0, egui::Color32::from_rgb(255, 218, 150));
        painter.rect_stroke(b, 6.0, egui::Stroke::new(2.0, orange), egui::StrokeKind::Inside);
        painter.galley(b.min + egui::Vec2::splat(8.0), galley, ink);
        bubble = Some(b);
    }
    spotlight(ctx, bubble, rev);
}

/// A click the assistant asked for: the path's elements clicked one after the other.
struct Click {
    parts: Vec<String>,
    i: usize,
    /// The user lets agents run Python: elements that run it may be clicked.
    python_ok: bool,
    /// Pressed in the main window (pointer events) or by the system (pointer put back after).
    pressed: Option<Pressed>,
    wait: u32,
    tries: u32,
}

enum Pressed {
    Main(egui::Pos2),
    System { back: (i32, i32) },
}

thread_local! {
    static CLICK: RefCell<Option<Click>> = const { RefCell::new(None) };
    static LAST_CLICK: RefCell<String> = const { RefCell::new(String::new()) };
    static FLASH: RefCell<Option<(ViewportId, egui::Pos2, f64)>> = const { RefCell::new(None) };
}

/// Passes to wait for an element to appear (a menu opening, a panel being drawn) before giving up.
const CLICK_TRIES: u32 = 120;

/// Elements an agent may not click (they change what agents may do), by their text: refused
/// before they are drawn, and in any path. What is drawn in a `UserOnly` scope is refused too.
const USER_ONLY: &[&str] = &["Let agents run Python scripts", "Untick"];

/// Does `part` of a click path start a render? The Render menu's "Render …" entries (F7's,
/// per Write, in the background) and the Write panel's button (Render the sequence / the frame,
/// also marked "Render"), in English or as translated; `last`: the path's last part ("Render"
/// before another part is the menu being opened, allowed). An agent renders with the `render`
/// tool, which checks the files it would replace.
fn starts_render(part: &str, last: bool) -> bool {
    let n = norm(part);
    // "Render passes" (a section) and "Render region" (a viewer tool) are refused too: a Write
    // named "passes" or "region" has a Render menu entry of that very name.
    // "Render" / "Rendre" by themselves: the Write button's mark, or the menu when not last
    (last && (n == "render" || n == "rendre")) || n.starts_with("render ") || n.starts_with("rendre ")
}

/// Asks for a click on the element `path` names ("Assistant > Connection…": the menu, then its entry),
/// for an agent: elements that run Python only when `python_ok` (the Assistant menu's box ticked);
/// never an element that starts a render (`starts_render`), nor one only the user clicks
/// (`USER_ONLY`, `UserOnly` scopes).
pub fn ask_click(path: &str, python_ok: bool) -> Result<(), String> {
    let parts: Vec<String> = path.split('>').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
    if parts.is_empty() {
        return Err("missing argument “ui”".into());
    }
    // what only the user may decide: an agent never ticks it for itself
    if parts.iter().any(|p| USER_ONLY.iter().any(|u| norm(p) == norm(u) || norm(p) == norm(t(u)))) {
        return Err(format!("“{path}” can only be clicked by the user (it decides what agents may do): ask the user to do it"));
    }
    // what starts a render: the `render` tool checks the files it would replace, a click cannot
    if parts.iter().enumerate().any(|(i, p)| starts_render(p, i + 1 == parts.len())) {
        return Err(format!("“{path}” starts a render, and an agent may not click it: use the render tool, which refuses to replace existing files"));
    }
    // an element on screen that only the user clicks, or that runs Python: refused now (one not
    // drawn yet is checked when found)
    if let Some(why) = parts.iter().enumerate().find_map(|(i, p)| find_within(p, i == 0, KEEP).and_then(|(_, _, guard)| guard.refusal(p, python_ok))) {
        return Err(why);
    }
    CLICK.with(|c| {
        let mut c = c.borrow_mut();
        if c.is_some() {
            return Err("a click is already in progress: try again in a moment".to_string());
        }
        *c = Some(Click { parts, i: 0, python_ok, pressed: None, wait: 0, tries: 0 });
        LAST_CLICK.with(|l| *l.borrow_mut() = format!("clicking “{path}”…"));
        Ok(())
    })
}

/// What became of the last click asked for.
pub fn last_click() -> String {
    LAST_CLICK.with(|l| l.borrow().clone())
}

/// The system pointer: where it is, moved, pressed / released (left button).
#[cfg(windows)]
mod system {
    #[repr(C)]
    struct Point {
        x: i32,
        y: i32,
    }
    #[link(name = "user32")]
    extern "system" {
        fn GetCursorPos(p: *mut Point) -> i32;
        fn SetCursorPos(x: i32, y: i32) -> i32;
        fn mouse_event(flags: u32, dx: u32, dy: u32, data: u32, extra: usize);
    }
    pub fn pos() -> (i32, i32) {
        let mut p = Point { x: 0, y: 0 };
        unsafe { GetCursorPos(&mut p) };
        (p.x, p.y)
    }
    pub fn press_at(x: i32, y: i32) {
        unsafe {
            SetCursorPos(x, y);
            mouse_event(0x0002, 0, 0, 0, 0);
        }
    }
    pub fn release_and_put_back(x: i32, y: i32) {
        unsafe {
            mouse_event(0x0004, 0, 0, 0, 0);
            SetCursorPos(x, y);
        }
    }
}

#[cfg(not(windows))]
mod system {
    pub fn pos() -> (i32, i32) {
        (0, 0)
    }
    pub fn press_at(_x: i32, _y: i32) {}
    pub fn release_and_put_back(_x: i32, _y: i32) {}
}

/// Notes a menu whose entries were drawn.
fn note_open<R>(text: &str, bar: bool, r: &egui::InnerResponse<Option<R>>) {
    if r.inner.is_some() {
        PLACES.with(|p| p.borrow_mut().opened.insert((norm(text), bar), PASS.with(|p| p.get())));
    }
}

/// Whether the menu `text` was open in the last pass drawn; `first`: it starts the path, so it is
/// the menu bar's.
fn is_open(text: &str, first: bool) -> bool {
    let last = PASS.with(|p| p.get()).saturating_sub(1);
    let open = |name: String| PLACES.with(|p| p.borrow().opened.get(&(name, first)).is_some_and(|pass| *pass >= last));
    open(norm(text)) || open(norm(&crate::i18n::t_dyn(text)))
}

/// Called before each pass of the main window with its input: presses, then releases, the
/// pointer on the next element of the click in progress (in a detached window, with the system
/// pointer, put back where it was).
pub fn drive(ctx: &egui::Context, raw: &mut egui::RawInput) {
    PASS.with(|p| p.set(p.get() + 1));
    CLICK.with(|c| {
        let mut slot = c.borrow_mut();
        let Some(job) = slot.as_mut() else { return };
        ctx.request_repaint();
        if job.wait > 0 {
            job.wait -= 1;
            return;
        }
        let modifiers = egui::Modifiers::NONE;
        if let Some(p) = job.pressed.take() {
            match p {
                Pressed::Main(pos) => {
                    raw.events.push(egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed: false, modifiers });
                    FLASH.with(|f| *f.borrow_mut() = Some((ViewportId::ROOT, pos, clock())));
                }
                Pressed::System { back } => system::release_and_put_back(back.0, back.1),
            }
            job.i += 1;
            job.tries = 0;
            job.wait = 8;
            if job.i == job.parts.len() {
                LAST_CLICK.with(|l| *l.borrow_mut() = format!("clicked “{}”", job.parts.join(" > ")));
                *slot = None;
            }
            return;
        }
        // a menu that is open already is not clicked again, which would close it
        while job.i + 1 < job.parts.len() && is_open(&job.parts[job.i], job.i == 0) {
            job.i += 1;
        }
        let found = find_within(&job.parts[job.i], job.i == 0, KEEP_CLICK);
        // found now (a menu entry, a dialog's button): refused when the element is guarded, or
        // when a guarded element is drawn where the click would land
        let refused = found.and_then(|(vp, r, guard)| {
            let what = &job.parts[job.i];
            guard.refusal(what, job.python_ok).or_else(|| refusal_at(what, vp, r.center(), job.python_ok))
        });
        if let Some(why) = refused {
            LAST_CLICK.with(|l| *l.borrow_mut() = format!("not clicked: {why}"));
            *slot = None;
            return;
        }
        match found {
            Some((ViewportId::ROOT, r, _)) => {
                let pos = r.center();
                raw.events.push(egui::Event::PointerMoved(pos));
                raw.events.push(egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed: true, modifiers });
                job.pressed = Some(Pressed::Main(pos));
            }
            Some((vp, r, _)) => {
                let Some((origin, ppp, _)) = PLACES.with(|p| p.borrow().views.get(&vp).cloned()) else {
                    job.tries += 1;
                    return;
                };
                let at = (origin + r.center().to_vec2()) * ppp;
                let back = system::pos();
                system::press_at(at.x.round() as i32, at.y.round() as i32);
                FLASH.with(|f| *f.borrow_mut() = Some((vp, r.center(), clock())));
                job.pressed = Some(Pressed::System { back });
            }
            None => {
                job.tries += 1;
                if job.tries > CLICK_TRIES {
                    let what = job.parts[job.i].clone();
                    LAST_CLICK.with(|l| *l.borrow_mut() = format!("not clicked: “{what}” is not on screen (see list_ui)"));
                    *slot = None;
                }
            }
        }
    });
}

/// A short orange ring where the assistant just clicked, in the window being drawn.
pub fn paint_flash(ctx: &egui::Context) {
    let Some((vp, pos, at)) = FLASH.with(|f| *f.borrow()) else { return };
    if vp != ctx.viewport_id() {
        return;
    }
    let age = clock() - at;
    if age >= 0.8 {
        FLASH.with(|f| *f.borrow_mut() = None);
        return;
    }
    let k = (age.max(0.0) / 0.8) as f32;
    let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Tooltip, egui::Id::new("adam_guide_click")));
    painter.circle_stroke(pos, 8.0 + 22.0 * k, egui::Stroke::new(3.0, egui::Color32::from_rgb(255, 150, 30).gamma_multiply(1.0 - k)));
    ctx.request_repaint();
}

pub fn button(ui: &mut egui::Ui, en: &'static str) -> egui::Response {
    let r = ui.button(t(en));
    mark_ui(ui, t(en), r.rect);
    r
}

/// An OS or library error as the end of a sentence for the user: the usual ones in plain words,
/// the others as they are, without the "(os error N)" tail. The code is read whole ("(os error
/// 2)" is neither 20 nor 206) and means what it means on this system: Windows 2 (file), 3 (path),
/// 5 and 32; errno 2, 13, 16 and 30 elsewhere. The English texts stand in for a message without
/// a code.
pub fn plain_error(e: &str) -> String {
    let s = e.trim();
    let lower = s.to_ascii_lowercase();
    let code = os_error_code(&lower);
    let is = |n: u32| code == Some(n);
    let has = |p: &str| lower.contains(p);
    let (win, unix) = (cfg!(windows), cfg!(unix));
    if (win && is(5)) || (unix && (is(13) || is(30))) || has("access is denied") || has("permission denied") || has("read-only file system") {
        return t("this folder is read-only for you").to_string();
    }
    if (win && is(32)) || (unix && is(16)) || has("being used by another process") || has("resource busy") {
        return t("the file is open in another program").to_string();
    }
    if (win && is(2)) || has("cannot find the file specified") {
        return t("the file does not exist").to_string();
    }
    if (win && is(3)) || has("cannot find the path specified") {
        return t("the folder does not exist").to_string();
    }
    if (unix && is(2)) || has("no such file or directory") {
        return t("the file or folder does not exist").to_string();
    }
    let mut s = s.to_string();
    if let Some(i) = s.find(" (os error") {
        s.truncate(i);
    }
    s.trim_end_matches('.').to_string()
}

/// The N of a "(os error N)" tail, read whole.
fn os_error_code(lower: &str) -> Option<u32> {
    let rest = &lower[lower.rfind("(os error ")? + "(os error ".len()..];
    rest[..rest.find(')')?].trim().parse().ok()
}

/// A dialog's button (one size for the row, named for the assistant); `main`: the default
/// action, filled and bold. The row is laid out from the right (`Layout::right_to_left` inside
/// `ui.horizontal`): Cancel or the secondary answer first, the main action last, so the main
/// action is the left-most button and the cancel the right-most, as Windows dialogs do.
pub fn dialog_button(ui: &mut egui::Ui, en: &'static str, main: bool) -> bool {
    let size = egui::vec2(104.0, 26.0);
    let r = if main {
        let pal = crate::gear_theme::look().pal;
        ui.add(egui::Button::new(egui::RichText::new(t(en)).family(crate::theme::bold_family()).color(pal.on_accent)).fill(pal.accent).min_size(size))
    } else {
        ui.add(egui::Button::new(t(en)).min_size(size))
    };
    mark(ui.ctx(), ui.layer_id(), t(en), r.rect);
    r.clicked()
}

/// A floating window's place: the first time it opens, centred in the main window (`size`: about
/// what it will measure; egui's own first place is the top left corner, on the menus), and from
/// then on kept under the top band, which is the title bar: a window over it hid the menus, the
/// workspaces and the window's own buttons, with nothing left to drag the main window by.
pub fn floating<'a>(ctx: &egui::Context, window: egui::Window<'a>, size: [f32; 2]) -> egui::Window<'a> {
    let screen = ctx.content_rect();
    // a detached window keeps the system's title bar: no band to stay under
    let band = if ctx.viewport_id() == egui::ViewportId::ROOT { crate::titlebar::BAND } else { 0.0 };
    let below = egui::Rect::from_min_max(egui::pos2(screen.left(), (screen.top() + band).min(screen.bottom())), screen.max);
    let at = below.center() - egui::vec2(size[0], size[1]) * 0.5;
    window.default_pos(egui::pos2(at.x.max(below.left() + 8.0), at.y.max(below.top() + 8.0))).constrain_to(below)
}

/// Closes a window on Esc, like its × does: `open` is the window's flag. The key is left alone
/// while it is spoken for: a text field had the keyboard (its Esc only lets go of it) or a key
/// field of the shortcut editor is waiting (its Esc cancels the capture). The Esc that closes a
/// window is consumed, so nothing else reacts to it in the same frame.
pub fn close_on_esc(ctx: &egui::Context, open: &mut bool) {
    if *open && take_esc(ctx) {
        *open = false;
    }
}

/// Esc pressed in this frame and not spoken for (see `close_on_esc`): true once, the key consumed.
/// What Esc stops or closes asks here, so the Esc that leaves a text field stops nothing else.
pub fn take_esc(ctx: &egui::Context) -> bool {
    !was_typing(ctx) && !crate::shortcuts::capturing(ctx) && ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape))
}

/// Whether a text field had the keyboard when this frame's input arrived. egui drops the focus
/// at the start of the frame of an Esc, before anything sees the key: `note_typing`, called from
/// the raw input hook, remembers it for the frame.
pub fn was_typing(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp(egui::Id::new("typing_before_frame"))).unwrap_or(false)
}

pub fn note_typing(ctx: &egui::Context) {
    let typing = crate::graph_ui::text_field_focused(ctx);
    ctx.data_mut(|d| d.insert_temp(egui::Id::new("typing_before_frame"), typing));
}

pub fn button_enabled(ui: &mut egui::Ui, enabled: bool, en: &'static str) -> egui::Response {
    let r = ui.add_enabled(enabled, egui::Button::new(t(en)));
    mark_ui(ui, t(en), r.rect);
    r
}

pub fn small_button(ui: &mut egui::Ui, en: &'static str) -> egui::Response {
    let r = ui.small_button(t(en));
    mark_ui(ui, t(en), r.rect);
    r
}

pub fn label(ui: &mut egui::Ui, en: &'static str) -> egui::Response {
    let r = ui.label(t(en));
    mark_ui(ui, t(en), r.rect);
    r
}

pub fn checkbox(ui: &mut egui::Ui, v: &mut bool, en: &'static str) -> egui::Response {
    let r = crate::theme::checkbox(ui, v, t(en));
    mark_ui(ui, t(en), r.rect);
    r
}

pub fn menu_button<R>(ui: &mut egui::Ui, en: &'static str, add_contents: impl FnOnce(&mut egui::Ui) -> R) -> egui::InnerResponse<Option<R>> {
    menu_button_text(ui, t(en), add_contents)
}

/// A menu of the menu bar.
pub fn bar_menu<R>(ui: &mut egui::Ui, en: &'static str, add_contents: impl FnOnce(&mut egui::Ui) -> R) -> egui::InnerResponse<Option<R>> {
    bar_menu_text(ui, t(en), add_contents)
}

/// A menu of the menu bar whose text is already translated.
pub fn bar_menu_text<R>(ui: &mut egui::Ui, text: &str, add_contents: impl FnOnce(&mut egui::Ui) -> R) -> egui::InnerResponse<Option<R>> {
    let r = ui.menu_button(text, add_contents);
    mark_as(ui.ctx(), ui.layer_id(), text, r.response.rect, true);
    note_open(text, true, &r);
    r
}

/// A menu whose text is already translated (a menu with its own context).
pub fn menu_button_text<R>(ui: &mut egui::Ui, text: &str, add_contents: impl FnOnce(&mut egui::Ui) -> R) -> egui::InnerResponse<Option<R>> {
    let r = ui.menu_button(text, add_contents);
    mark_ui(ui, text, r.response.rect);
    note_open(text, false, &r);
    r
}

/// A response drawn some other way (shortcut text, enabled state…), under its visible text.
pub fn mark_response(ui: &egui::Ui, text: &str, r: &egui::Response) {
    mark_ui(ui, text, r.rect);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The code of an OS error is read whole: 20, 206 and 50 are not 2 and 5, 32 (open elsewhere)
    /// is not 2 (missing), and a missing file is told from a missing folder where the system does.
    #[test]
    fn os_errors_in_plain_words() {
        assert_eq!(plain_error("The system cannot find the file specified. (os error 2)"), t("the file does not exist"));
        assert_eq!(plain_error("The system cannot find the path specified. (os error 3)"), t("the folder does not exist"));
        assert_eq!(plain_error("No such file or directory"), t("the file or folder does not exist"));
        assert_eq!(plain_error("Access is denied. (os error 5)"), t("this folder is read-only for you"));
        assert_eq!(plain_error("Permission denied (os error 13)"), t("this folder is read-only for you"));
        assert_eq!(plain_error("The process cannot access the file because it is being used by another process. (os error 32)"), t("the file is open in another program"));
        assert_eq!(plain_error("The system cannot find the device specified. (os error 20)"), "The system cannot find the device specified");
        assert_eq!(plain_error("The filename or extension is too long. (os error 206)"), "The filename or extension is too long");
        assert_eq!(plain_error("The request is not supported. (os error 50)"), "The request is not supported");
        assert_eq!(plain_error("a message without a code."), "a message without a code");
        // the system's own words, in its own language, with the code telling what happened
        if cfg!(windows) {
            assert_eq!(plain_error("Le chemin d’accès spécifié est introuvable. (os error 3)"), t("the folder does not exist"));
            assert_eq!(plain_error("Le fichier spécifié est introuvable. (os error 2)"), t("the file does not exist"));
        }
        assert_eq!(os_error_code("x (os error 232)"), Some(232));
        assert_eq!(os_error_code("x (os error )"), None);
    }

    /// Esc closes one window and is consumed by it; it is left alone while a text field had the
    /// keyboard or a key field of the shortcut editor is waiting for its key.
    #[test]
    fn esc_closes_one_window_unless_spoken_for() {
        let ctx = egui::Context::default();
        let esc = || egui::RawInput {
            events: vec![egui::Event::Key { key: egui::Key::Escape, physical_key: None, pressed: true, repeat: false, modifiers: egui::Modifiers::NONE }],
            ..Default::default()
        };
        let (mut a, mut b) = (true, true);
        let _ = crate::test_frame(&ctx, esc(), |ui| {
            close_on_esc(ui.ctx(), &mut a);
            close_on_esc(ui.ctx(), &mut b);
        });
        assert!(!a && b, "the first window takes the key, the second does not see it");
        let (mut a, mut b) = (true, true);
        ctx.data_mut(|d| d.insert_temp(egui::Id::new("typing_before_frame"), true));
        let _ = crate::test_frame(&ctx, esc(), |ui| close_on_esc(ui.ctx(), &mut a));
        assert!(a, "a text field had the keyboard: its Esc only lets go of it");
        ctx.data_mut(|d| d.insert_temp(egui::Id::new("typing_before_frame"), false));
        ctx.data_mut(|d| d.insert_temp(egui::Id::new(crate::shortcuts::WAIT_ID), "Blur".to_string()));
        let _ = crate::test_frame(&ctx, esc(), |ui| close_on_esc(ui.ctx(), &mut b));
        assert!(b, "a key field is waiting: its Esc cancels the capture");
        ctx.data_mut(|d| d.remove::<String>(egui::Id::new(crate::shortcuts::WAIT_ID)));
        let _ = crate::test_frame(&ctx, esc(), |ui| close_on_esc(ui.ctx(), &mut b));
        assert!(!b);
        let _ = crate::test_frame(&ctx, egui::RawInput::default(), |ui| close_on_esc(ui.ctx(), &mut a));
        assert!(a, "no key, no change");
    }

    /// The Esc that stops a run (a track, a Matte follow) is the one no text field nor key field
    /// is waiting for: typing in a field and pressing Esc to leave it stopped the run.
    #[test]
    fn esc_stops_a_run_unless_spoken_for() {
        let ctx = egui::Context::default();
        let esc = || egui::RawInput {
            events: vec![egui::Event::Key {
                key: egui::Key::Escape,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            }],
            ..Default::default()
        };
        let mut got = (false, false);
        ctx.data_mut(|d| d.insert_temp(egui::Id::new("typing_before_frame"), true));
        let _ = crate::test_frame(&ctx, esc(), |ui| got.0 = take_esc(ui.ctx()));
        assert!(!got.0, "a text field had the keyboard");
        ctx.data_mut(|d| d.insert_temp(egui::Id::new("typing_before_frame"), false));
        ctx.data_mut(|d| d.insert_temp(egui::Id::new(crate::shortcuts::WAIT_ID), "Blur".to_string()));
        let _ = crate::test_frame(&ctx, esc(), |ui| got.0 = take_esc(ui.ctx()));
        assert!(!got.0, "a key field is waiting");
        ctx.data_mut(|d| d.remove::<String>(egui::Id::new(crate::shortcuts::WAIT_ID)));
        let _ = crate::test_frame(&ctx, esc(), |ui| got = (take_esc(ui.ctx()), take_esc(ui.ctx())));
        assert_eq!(got, (true, false), "taken once, consumed");
    }

    #[test]
    fn texts_compare_loosely() {
        assert_eq!(norm("  Connection… "), "connection");
        assert_eq!(norm("AI mask..."), "ai mask");
        assert_eq!(norm("Margin:"), "margin");
        assert_eq!(norm("⧉ Separate window"), "separate window");
        assert_eq!(norm("connection  @ 430,82  (window “Gear Comp — Node graph”)"), "connection");
    }

    #[test]
    fn a_path_falls_back_to_its_menu() {
        let ctx = egui::Context::default();
        let layer = egui::LayerId::background();
        let r = egui::Rect::from_min_size(egui::pos2(10.0, 0.0), egui::vec2(30.0, 20.0));
        mark(&ctx, layer, "Assistant", r);
        assert_eq!(locate("Assistant > Connection…"), Some((ViewportId::ROOT, r, false)));
        let e = egui::Rect::from_min_size(egui::pos2(10.0, 30.0), egui::vec2(90.0, 20.0));
        mark(&ctx, layer, "Connection…", e);
        assert_eq!(locate("Assistant > Connection…"), Some((ViewportId::ROOT, e, true)));
        assert_eq!(locate("Nothing here"), None);
        // the permission to run Python is the user's to give
        assert!(ask_click("Assistant > Let agents run Python scripts", true).unwrap_err().contains("only be clicked by the user"));
        // so is taking it back from the Assistant's warning (the button's label, by itself or in a path)
        for path in ["Untick", "Assistant > Untick"] {
            assert!(ask_click(path, true).unwrap_err().contains("only be clicked by the user"), "{path}");
        }
    }

    /// Elements drawn in a RunsPython scope: an agent's click is refused while the user has not
    /// let agents run Python, whether the element is on screen when asked or appears later (a
    /// menu entry); allowed once they have; list_ui says which ones run Python.
    #[test]
    fn python_elements_need_the_box() {
        let ctx = egui::Context::default();
        let layer = egui::LayerId::background();
        let at = |y: f32| egui::Rect::from_min_size(egui::pos2(10.0, y), egui::vec2(60.0, 20.0));
        mark(&ctx, layer, "Scripts", at(0.0));
        {
            let _py = RunsPython::scope();
            mark(&ctx, layer, "▶ Run", at(30.0));
        }
        mark(&ctx, layer, "Clear", at(60.0));
        let err = ask_click("▶ Run", false).unwrap_err();
        assert!(err.contains("runs Python") && err.contains("Assistant > Let agents run Python scripts"), "{err}");
        assert!(visible().iter().any(|v| v.starts_with("run  @") && v.ends_with("(runs Python)")), "{:?}", visible());
        assert!(visible().iter().any(|v| v.starts_with("clear  @") && !v.contains("Python")));
        // allowed: the click goes ahead (pressed at the next pass)
        ask_click("▶ Run", true).unwrap();
        let mut raw = egui::RawInput::default();
        drive(&ctx, &mut raw);
        assert!(raw.events.iter().any(|e| matches!(e, egui::Event::PointerButton { pressed: true, .. })));
        CLICK.with(|c| *c.borrow_mut() = None);
        // an entry that appears once its menu opens: refused when it is found, nothing pressed
        ask_click("Publish shot", false).unwrap();
        {
            let _py = RunsPython::scope();
            mark(&ctx, layer, "Publish shot", at(90.0));
        }
        let mut raw = egui::RawInput::default();
        drive(&ctx, &mut raw);
        assert!(raw.events.iter().all(|e| !matches!(e, egui::Event::PointerButton { .. })), "{:?}", raw.events);
        assert!(last_click().starts_with("not clicked: “Publish shot” runs Python"), "{}", last_click());
        assert!(CLICK.with(|c| c.borrow().is_none()));
        // other elements: clicked as before
        ask_click("Clear", false).unwrap();
        CLICK.with(|c| *c.borrow_mut() = None);
    }

    /// A menu of the bar and an entry of another menu may have one name: the path says which.
    #[test]
    fn a_menu_and_an_entry_of_one_name() {
        let ctx = egui::Context::default();
        let layer = egui::LayerId::background();
        let at = |y: f32| egui::Rect::from_min_size(egui::pos2(10.0, y), egui::vec2(60.0, 20.0));
        mark_as(&ctx, layer, "Node", at(0.0), true);
        mark_as(&ctx, layer, "Add-ons", at(30.0), true);
        // the Node menu is closed: it is what to open first
        assert_eq!(locate("Node > Add-ons"), Some((ViewportId::ROOT, at(0.0), false)));
        mark(&ctx, layer, "Add-ons", at(60.0));
        assert_eq!(locate("Node > Add-ons"), Some((ViewportId::ROOT, at(60.0), true)));
        for path in ["Add-ons", "Add-ons > Manage add-ons…"] {
            assert_eq!(locate(path).map(|l| l.1), Some(at(30.0)), "{path}");
        }
    }

    /// The path of an entry whose menu is open already: the entry is clicked, the menu is not
    /// closed first.
    #[test]
    fn a_click_in_a_menu_that_is_open() {
        let ctx = egui::Context::default();
        crate::theme::install_fonts(&ctx);
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0));
        let clicked = std::cell::Cell::new(0);
        let frames = |n: usize| {
            for _ in 0..n {
                let mut raw = egui::RawInput { screen_rect: Some(screen), ..Default::default() };
                drive(&ctx, &mut raw);
                let _ = crate::test_frame(&ctx, raw, |ui| {
                    bar_menu(ui, "Add-ons", |ui| {
                        menu_button_text(ui, "Tools", |ui| {
                            if button(ui, "Close").clicked() {
                                clicked.set(clicked.get() + 1);
                            }
                        });
                    });
                });
            }
        };
        frames(2);
        for (path, times) in [("Add-ons", 0), ("Add-ons > Tools", 0), ("Add-ons > Tools > Close", 1), ("Add-ons > Tools > Close", 2)] {
            ask_click(path, false).unwrap();
            frames(60);
            assert_eq!((last_click(), clicked.get()), (format!("clicked “{path}”"), times));
        }
    }

    /// Elements drawn in a UserOnly scope: an agent's click is refused whether or not the user
    /// lets agents run Python, whether the element is on screen when asked or appears later (a
    /// dialog's button); list_ui says which ones; the elements around them are clicked as before.
    #[test]
    fn user_only_elements_are_never_clicked() {
        let ctx = egui::Context::default();
        let layer = egui::LayerId::background();
        let at = |y: f32| egui::Rect::from_min_size(egui::pos2(10.0, y), egui::vec2(60.0, 20.0));
        mark(&ctx, layer, "Add-ons", at(0.0));
        {
            let _user = UserOnly::scope();
            mark(&ctx, layer, "Install from a file…", at(30.0));
            // what also runs Python stays the user's alone
            let _py = RunsPython::scope();
            mark(&ctx, layer, "Run at every start", at(60.0));
        }
        mark(&ctx, layer, "Close", at(90.0));
        for python_ok in [false, true] {
            for path in ["Install from a file…", "install from a file", "Add-ons > Install from a file…", "Run at every start"] {
                let err = ask_click(path, python_ok).unwrap_err();
                assert!(err.contains("can only be clicked by the user") && err.contains("ask the user"), "{path}: {err}");
                assert!(!err.contains("Let agents run Python scripts"), "nothing the user ticks opens it: {err}");
            }
            assert!(CLICK.with(|c| c.borrow().is_none()), "refusing starts nothing");
        }
        let seen = visible();
        assert!(seen.iter().any(|v| v.starts_with("install from a file  @") && v.ends_with("(user only)")), "{seen:?}");
        assert!(seen.iter().any(|v| v.starts_with("run at every start  @") && v.ends_with("(user only)")), "{seen:?}");
        assert!(seen.iter().any(|v| v.starts_with("add-ons  @") && !v.contains("user only")), "{seen:?}");
        assert!(seen.iter().any(|v| v.starts_with("close  @") && !v.contains("user only")), "{seen:?}");
        // a confirmation that appears later: refused when it is found, nothing pressed
        for python_ok in [false, true] {
            ask_click("Install", python_ok).unwrap();
            {
                let _user = UserOnly::scope();
                mark(&ctx, layer, "Install", at(120.0));
            }
            let mut raw = egui::RawInput::default();
            drive(&ctx, &mut raw);
            assert!(raw.events.iter().all(|e| !matches!(e, egui::Event::PointerButton { .. })), "{:?}", raw.events);
            assert!(last_click().starts_with("not clicked: “Install” can only be clicked by the user"), "{}", last_click());
            assert!(CLICK.with(|c| c.borrow().is_none()));
            // drawn again outside any scope (another window's button of the same name): clickable
            mark(&ctx, layer, "Install", at(120.0));
        }
        // the scope is closed: what is drawn after it, and the elements around, are clicked as before
        for path in ["Close", "Add-ons", "Install"] {
            mark(&ctx, layer, "Add-ons", at(0.0));
            mark(&ctx, layer, "Close", at(90.0));
            mark(&ctx, layer, "Install", at(120.0));
            ask_click(path, false).unwrap_or_else(|e| panic!("{path}: {e}"));
            let mut raw = egui::RawInput::default();
            drive(&ctx, &mut raw);
            assert!(raw.events.iter().any(|e| matches!(e, egui::Event::PointerButton { pressed: true, .. })), "{path}: {}", last_click());
            CLICK.with(|c| *c.borrow_mut() = None);
        }
    }

    /// A click lands where it is pressed, on whatever is drawn on top: when a guarded element (a
    /// dialog's button, an open menu's entry) covers the centre of the element named, the click is
    /// refused, by the rule of the element it would reach.
    #[test]
    fn a_click_that_would_land_on_a_guarded_element_is_refused() {
        let ctx = egui::Context::default();
        let layer = egui::LayerId::background();
        let under = egui::Rect::from_min_size(egui::pos2(100.0, 100.0), egui::vec2(60.0, 20.0));
        let over = egui::Rect::from_min_size(egui::pos2(110.0, 95.0), egui::vec2(104.0, 26.0));
        let aside = egui::Rect::from_min_size(egui::pos2(400.0, 100.0), egui::vec2(60.0, 20.0));
        // one pass of the interface (`top`: what is drawn over "Fit"), then the click asked for:
        // was the pointer pressed?
        let pressed = |top: &dyn Fn(), path: &str, python_ok: bool| {
            PLACES.with(|p| p.borrow_mut().marks.clear());
            mark(&ctx, layer, "Fit", under);
            mark(&ctx, layer, "Zoom", aside);
            top();
            ask_click(path, python_ok).unwrap_or_else(|e| panic!("{path}: {e}"));
            let mut raw = egui::RawInput::default();
            drive(&ctx, &mut raw);
            CLICK.with(|c| *c.borrow_mut() = None);
            raw.events.iter().any(|e| matches!(e, egui::Event::PointerButton { .. }))
        };
        assert!(pressed(&|| {}, "Fit", false), "{}", last_click());
        // the Add-ons window's question opens over it
        let question = || {
            let _user = UserOnly::scope();
            mark(&ctx, layer, "Remove", over);
        };
        for python_ok in [false, true] {
            assert!(!pressed(&question, "Fit", python_ok));
            assert_eq!(last_click(), format!("not clicked: a click on “Fit” would land on “remove”: {}", user_refusal("remove")));
            assert!(pressed(&question, "Zoom", python_ok), "an element beside it is clicked as before: {}", last_click());
        }
        // a Scripts menu entry over it: by the Python rule
        let entry = || {
            let _py = RunsPython::scope();
            mark(&ctx, layer, "Publish shot", over);
        };
        assert!(!pressed(&entry, "Fit", false));
        assert_eq!(last_click(), format!("not clicked: a click on “Fit” would land on “publish shot”: {}", python_refusal("publish shot")));
        assert!(pressed(&entry, "Fit", true), "{}", last_click());
        // the same place of another window is another place
        let elsewhere = || {
            let guard = Guard { python: false, user_only: true };
            PLACES.with(|p| p.borrow_mut().marks.insert((ViewportId::from_hash_of("detached"), norm("Remove"), false), (over, clock(), guard, PASS.with(|p| p.get()))));
        };
        assert!(pressed(&elsewhere, "Fit", false), "{}", last_click());
    }

    /// What starts a render, as the interface names it (menus.rs, the Write panel, fr_*.rs): the
    /// Render menu's entries and the Write button, in English and French, any case or spacing; the
    /// menu being opened, the Renders panel and the other "Render …" elements are not.
    #[test]
    fn starts_render_tells_the_render_entries_from_the_rest() {
        for part in [
            "Render selected Write",
            "Render Comp",
            "Render Comp in the background",
            "Render all Writes in the background",
            "Render the sequence",
            "Render the frame",
            "Rendre le Write sélectionné",
            "Rendre Comp",
            "Rendre Comp en arrière-plan",
            "Rendre tous les Write en arrière-plan",
            "Rendre la séquence",
            "Rendre l'image",
            "  render   the sequence… ",
            "RENDER ALL WRITES IN THE BACKGROUND",
            "Render selected Write  @ 10,20",
            // also a Write named "passes" or "region"
            "Render passes",
            "Render region",
        ] {
            assert!(starts_render(part, true), "{part}");
            assert!(starts_render(part, false), "{part}");
        }
        // the Write button's mark, by itself: a click on it renders; before another part it is the menu
        for part in ["Render", "Rendre", " render ", "Render…"] {
            assert!(starts_render(part, true), "{part}");
            assert!(!starts_render(part, false), "{part}");
        }
        for part in [
            "Rendu",
            "Renders panel",
            "Renders",
            "Panneau Rendus",
            "Rendus",
            "Passes de rendu",
            "Render3D",
            "Rendering Comp",
            "Rendered",
            "Renderer",
            "Assistant",
            "",
        ] {
            assert!(!starts_render(part, true), "{part}");
            assert!(!starts_render(part, false), "{part}");
        }
    }

    /// The whole path is looked at, not only its last part, and refusing starts nothing.
    #[test]
    fn a_click_path_with_a_render_part_is_refused() {
        for path in [
            "Render > Render selected Write",
            "Render>Render Comp in the background",
            "Render > Render all Writes in the background",
            "Rendu > Rendre Comp",
            "Render the sequence",
            "Render",
            "Render > Render the frame > OK",
        ] {
            for python_ok in [true, false] {
                let err = ask_click(path, python_ok).unwrap_err();
                assert!(err.contains("render") && err.contains(path.trim()), "{path}: {err}");
            }
        }
        assert!(CLICK.with(|c| c.borrow().is_none()));
        // opening the menu, and the Renders panel, stay allowed
        for path in ["Rendu", "Render > Renders panel", "Rendu > Panneau Rendus"] {
            ask_click(path, false).unwrap_or_else(|e| panic!("{path}: {e}"));
            CLICK.with(|c| *c.borrow_mut() = None);
        }
    }
}

#[cfg(test)]
#[path = "../tests/invariants/guide_ui_render_click.rs"]
mod invariants;
