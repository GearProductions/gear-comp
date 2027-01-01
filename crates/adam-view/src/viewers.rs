//! Several viewers, floating viewers, the viewer's pause and the broadcast monitor.
//!
//! - New Viewer (Ctrl+Shift+I): a viewer of its own, with inputs 1 to 9, in a panel of its own
//!   (`Tab::ExtraViewer`); the first viewer is `Tab::Viewer`. The scene keeps every viewer's
//!   inputs (`Graph::viewers`); the current one is the one the keys 1 to 9, the graph's badges
//!   and every tool act on. Each panel shows its viewer's image at the same time; the current
//!   one carries the viewer's tools (a click in another viewer's panel makes it current).
//! - ` over a viewer: that viewer in a window of its own (again: back in the main window).
//! - P over the viewer: pause, the image stays as it is while the scene changes; U: updated once.
//! - Ctrl+U: the viewer's image full screen on another screen (Settings > Viewer).

use crate::gpu::{self, Params, ViewerCallback, LUT_SIZE};
use crate::i18n::{fill, t};
use crate::shortcuts::{self as keys, Act};
use crate::Tab;
use adam_core::{level_count, level_size, tiles_covering};
use adam_engine::RGBA;
use eframe::egui;
use eframe::egui_wgpu;
use std::collections::HashMap;

/// The display slot of the broadcast monitor (`ViewerCallback::slot`): after the viewers'.
const BROADCAST_SLOT: usize = 1 + adam_engine::MAX_VIEWERS;

/// The viewport of the broadcast monitor.
fn broadcast_viewport() -> egui::ViewportId {
    egui::ViewportId::from_hash_of("adam_broadcast_monitor")
}

/// A view of an image other than the current viewer's: pan and zoom, and what was drawn last
/// (shown again while the viewers are paused).
#[derive(Clone, Default)]
pub struct SideView {
    pub view_x: f32,
    pub view_y: f32,
    pub scale: f32,
    /// Fitted to its image once (a new viewer, or the first image of an empty one).
    pub fitted: bool,
    /// The node it showed last: another node is fitted again.
    pub node: Option<usize>,
    /// The tile table and parameters drawn last.
    pub last: Option<(Vec<u32>, Params)>,
}

impl SideView {
    /// The whole image of `w` × `h` pixels in a view of `vw` × `vh` pixels, centred.
    pub fn fit(&mut self, w: u32, h: u32, vw: f32, vh: f32) {
        let s = (w as f32 / vw.max(1.0)).max(h as f32 / vh.max(1.0));
        self.scale = if s.is_finite() && s > 0.0 { s } else { 1.0 };
        self.view_x = (w as f32 - vw * self.scale) * 0.5;
        self.view_y = (h as f32 - vh * self.scale) * 0.5;
        self.fitted = true;
    }

    /// Zoom by `factor` around the view pixel (`sx`, `sy`).
    pub fn zoom_at(&mut self, factor: f32, sx: f32, sy: f32) {
        let ix = self.view_x + sx * self.scale;
        let iy = self.view_y + sy * self.scale;
        self.scale = (self.scale * factor).clamp(1.0 / 64.0, 512.0);
        self.view_x = ix - sx * self.scale;
        self.view_y = iy - sy * self.scale;
    }
}

/// The state of the viewers besides the current one's (which lives in the App as before).
#[derive(Default)]
pub struct ViewersUi {
    /// Each other viewer's view, by viewer; the broadcast monitor's under `BROADCAST_SLOT`.
    pub side: HashMap<usize, SideView>,
    /// Viewer panels drawn this frame, and those of the last frame.
    pub drawn: Vec<usize>,
    pub drawn_last: Vec<usize>,
    /// A viewer to make current at the next frame (a click in its panel).
    pub switch_to: Option<usize>,
    /// Pause (P): the viewers keep their images while the scene changes; `update_once` (U):
    /// computed once more.
    pub paused: bool,
    /// Frames left that compute while paused (U: this frame and the next, so that every viewer
    /// panel, drawn before or after the key was seen, computes once).
    pub update_once: u8,
    /// The broadcast monitor is on (Ctrl+U), and where its window was last placed (Windows).
    pub broadcast: bool,
    pub broadcast_placed: Option<[i32; 4]>,
    /// A viewer panel to float in its own window, or to put back (`).
    pub float_request: Option<Tab>,
}

/// The panel of viewer `k`: the first viewer's own, the others' numbered.
pub fn viewer_tab(k: usize) -> Tab {
    if k == 0 {
        Tab::Viewer
    } else {
        Tab::ExtraViewer(k as u8)
    }
}

/// The viewer a panel shows, None for another panel.
pub fn viewer_of_tab(tab: Tab) -> Option<usize> {
    match tab {
        Tab::Viewer => Some(0),
        Tab::ExtraViewer(k) => Some(k as usize),
        _ => None,
    }
}

/// The panel's title of viewer `k` (≥ 1): "Viewer 2"…, kept for the session (a few bytes each).
pub fn extra_label(k: u8) -> &'static str {
    use std::sync::Mutex;
    static LABELS: Mutex<Vec<(String, u8, &'static str)>> = Mutex::new(Vec::new());
    let lang = format!("{:?}", crate::i18n::lang());
    let mut l = LABELS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, _, s)) = l.iter().find(|(g, n, _)| *g == lang && *n == k) {
        return s;
    }
    let s: &'static str = Box::leak(fill(t("Viewer {}"), &[&(k as usize + 1)]).into_boxed_str());
    l.push((lang, k, s));
    s
}

/// The panels' indices after viewer `removed` left: the ones after it move down a place; its own
/// panel is None.
pub fn shift_tab(tab: Tab, removed: usize) -> Option<Tab> {
    match viewer_of_tab(tab) {
        Some(k) if k == removed => None,
        Some(k) if k > removed => Some(viewer_tab(k - 1)),
        _ => Some(tab),
    }
}

/// The screens of this computer: their rectangles in pixels (x, y, width, height), the main one
/// first.
pub fn screens() -> Vec<[i32; 4]> {
    #[cfg(windows)]
    {
        use windows::core::BOOL;
        use windows::Win32::Foundation::{LPARAM, RECT};
        use windows::Win32::Graphics::Gdi::{EnumDisplayMonitors, GetMonitorInfoW, HDC, HMONITOR, MONITORINFO};
        use windows::Win32::UI::WindowsAndMessaging::MONITORINFOF_PRIMARY;
        unsafe extern "system" fn each(m: HMONITOR, _: HDC, _: *mut RECT, data: LPARAM) -> BOOL {
            // SAFETY: `data` is the address of the Vec given below, alive during the call
            let out = unsafe { &mut *(data.0 as *mut Vec<(bool, [i32; 4])>) };
            let mut mi = MONITORINFO { cbSize: std::mem::size_of::<MONITORINFO>() as u32, ..Default::default() };
            // SAFETY: plain query of a monitor handle the system gave
            if unsafe { GetMonitorInfoW(m, &mut mi) }.as_bool() {
                let r = mi.rcMonitor;
                out.push((mi.dwFlags & MONITORINFOF_PRIMARY != 0, [r.left, r.top, r.right - r.left, r.bottom - r.top]));
            }
            BOOL(1)
        }
        let mut v: Vec<(bool, [i32; 4])> = Vec::new();
        // SAFETY: the callback only writes into `v`, which outlives the call
        unsafe {
            let _ = EnumDisplayMonitors(None, None, Some(each), LPARAM(&mut v as *mut _ as isize));
        }
        v.sort_by_key(|(primary, r)| (!primary, r[0], r[1]));
        v.into_iter().map(|(_, r)| r).collect()
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

/// The screen the broadcast monitor goes to: the one chosen (1: the first), else the first that is
/// not the one under `main_at` (the main window's middle, in pixels); None with a single screen
/// and nothing chosen.
pub fn broadcast_screen(screens: &[[i32; 4]], chosen: u32, main_at: Option<[i32; 2]>) -> Option<[i32; 4]> {
    if chosen > 0 {
        return screens.get(chosen as usize - 1).copied();
    }
    let inside = |r: &[i32; 4], p: [i32; 2]| p[0] >= r[0] && p[0] < r[0] + r[2] && p[1] >= r[1] && p[1] < r[1] + r[3];
    match main_at {
        Some(p) => screens.iter().find(|r| !inside(r, p)).copied(),
        None => screens.get(1).copied(),
    }
}

/// Settings > Viewer: the screen of the broadcast monitor.
pub fn broadcast_setting(ui: &mut egui::Ui, chosen: &mut u32) {
    let all = screens();
    let name = |k: u32| match k {
        0 => t("automatic (a screen other than Gear Comp's)").to_string(),
        k => match all.get(k as usize - 1) {
            Some(r) => fill(t("screen {} ({} × {})"), &[&k, &r[2], &r[3]]),
            None => fill(t("screen {} (not connected)"), &[&k]),
        },
    };
    crate::combo::show(ui, egui::ComboBox::from_label(t("broadcast monitor (Ctrl+U)")).selected_text(name(*chosen)), |ui| {
        for k in 0..=(all.len() as u32).max(*chosen) {
            crate::combo::value(ui, chosen, k, name(k));
        }
    });
}

/// The broadcast window placed over screen `r` (pixels), above the others, borderless (Windows).
fn place_window(title: &str, r: [i32; 4]) -> bool {
    #[cfg(windows)]
    {
        use windows::core::HSTRING;
        use windows::Win32::Foundation::HWND;
        use windows::Win32::System::Threading::GetCurrentProcessId;
        use windows::Win32::UI::WindowsAndMessaging::{FindWindowExW, GetWindowThreadProcessId, SetWindowPos, HWND_TOPMOST, SWP_NOACTIVATE, SWP_SHOWWINDOW};
        let name = HSTRING::from(title);
        // SAFETY: plain window queries; only a window of this program is moved
        unsafe {
            let me = GetCurrentProcessId();
            let mut h = HWND::default();
            loop {
                let Ok(next) = FindWindowExW(None, Some(h), None, &name) else { return false };
                h = next;
                let mut pid = 0u32;
                GetWindowThreadProcessId(h, Some(&mut pid));
                if pid == me {
                    break;
                }
            }
            SetWindowPos(h, Some(HWND_TOPMOST), r[0], r[1], r[2], r[3], SWP_NOACTIVATE | SWP_SHOWWINDOW).is_ok()
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (title, r);
        false
    }
}

impl crate::App {
    /// The panel of viewer `k` (the first one's tab and the others'): the current viewer with its
    /// bar and tools, another one as an image of its own.
    pub(crate) fn viewer_panel(&mut self, ui: &mut egui::Ui, k: usize) {
        let rect = ui.available_rect_before_wrap();
        // ` over a viewer: in a window of its own, and back
        let typing = crate::graph_ui::text_field_focused(ui.ctx());
        if ui.rect_contains_pointer(rect) && !typing && ui.input(|i| keys::pressed(i, Act::FloatViewer)) {
            self.viewers.float_request = Some(viewer_tab(k));
        }
        if k >= self.engine.graph.viewer_count() {
            // its viewer was removed (undone): the panel goes at the next frame
            ui.weak(t("This viewer is no longer in the scene."));
            return;
        }
        self.viewers.drawn.push(k);
        if k == self.engine.graph.current_viewer {
            // Alt+↑ over the viewer hides its bar (viewer2d.rs)
            if !self.v2d.hide_bar {
                self.viewer_bar(ui);
            }
            self.viewer_area(ui);
        } else {
            self.side_viewer(ui, k);
        }
    }

    /// A viewer that is not the current one: its image, its own pan and zoom (middle button or
    /// Alt + drag, wheel, F, H); a click makes it the current one.
    fn side_viewer(&mut self, ui: &mut egui::Ui, k: usize) {
        let ctx = ui.ctx().clone();
        let rect = ui.available_rect_before_wrap();
        let resp = ui.allocate_rect(rect, egui::Sense::click_and_drag());
        let alt = ctx.input(|i| i.modifiers.alt);
        if resp.clicked() || resp.secondary_clicked() || (resp.drag_started_by(egui::PointerButton::Primary) && !alt) {
            self.viewers.switch_to = Some(k);
        }
        let node = self.engine.graph.viewed_by(k);
        self.navigate(&ctx, &resp, rect, k, node);
        let drawn = self.paint_node(ui, rect, node, k, 1 + k, 1.0);
        // what it shows, and how to make it the current one
        let pal = crate::gear_theme::look().pal;
        let name = node.and_then(|n| self.engine.graph.get(n)).map(|n| n.name.clone());
        let head = match &name {
            Some(n) => fill(t("Viewer {} · {}"), &[&(k + 1), n]),
            None => fill(t("Viewer {}"), &[&(k + 1)]),
        };
        let p = ui.painter_at(rect);
        let g = p.layout_no_wrap(head, egui::FontId::proportional(12.5), pal.ink);
        let at = rect.min + egui::vec2(10.0, 8.0);
        p.rect_filled(egui::Rect::from_min_size(at, g.size()).expand(4.0), 4.0, egui::Color32::from_black_alpha(150));
        p.galley(at, g, pal.ink);
        if !drawn {
            p.text(rect.center(), egui::Align2::CENTER_CENTER, t("Click here to make this viewer the current one, then press 1 to 9 over the graph with a node selected."), egui::FontId::proportional(12.5), pal.ink_faint);
        }
        if resp.hovered() {
            resp.on_hover_text(tip_with_keys(
                t("Click: make this viewer the current one (its bar and tools) · middle button or Alt + drag: pan · wheel: zoom"),
                &[(t("{}: fit"), keys::menu_label(Act::FitImage)), (t("{}: own window"), keys::menu_label(Act::FloatViewer))],
            ));
        }
    }

    /// Pan and zoom of another viewer's image (or the broadcast monitor's: `key`).
    fn navigate(&mut self, ctx: &egui::Context, resp: &egui::Response, rect: egui::Rect, key: usize, node: Option<usize>) {
        let ppp = ctx.pixels_per_point();
        let (w, h) = node.map(|n| self.engine.graph.size(n, &self.engine.sources)).unwrap_or((1, 1));
        let typing = crate::graph_ui::text_field_focused(ctx);
        let v = self.viewers.side.entry(key).or_default();
        let (vw, vh) = (rect.width() * ppp, rect.height() * ppp);
        let fit_key = resp.hovered() && ctx.input(|i| (!typing && keys::pressed(i, Act::FitImage)) || i.pointer.button_clicked(egui::PointerButton::Middle));
        if (node.is_some() && w > 1 && (!v.fitted || v.node != node)) || fit_key {
            v.fit(w, h, vw, vh);
        }
        v.node = node;
        if resp.hovered() && !typing && ctx.input(|i| keys::pressed(i, Act::ImageOneToOne)) {
            let c = resp.hover_pos().unwrap_or(rect.center());
            let (sx, sy) = ((c.x - rect.min.x) * ppp, (c.y - rect.min.y) * ppp);
            v.zoom_at(1.0 / v.scale, sx, sy);
        }
        let pan = resp.dragged_by(egui::PointerButton::Middle) || (resp.dragged_by(egui::PointerButton::Primary) && ctx.input(|i| i.modifiers.alt));
        if pan {
            let d = resp.drag_delta() * ppp;
            v.view_x -= d.x * v.scale;
            v.view_y -= d.y * v.scale;
        }
        if let Some(pos) = resp.hover_pos() {
            let scroll = ctx.input(|i| i.smooth_scroll_delta.y);
            let zoom = ctx.input(|i| i.zoom_delta());
            let factor = if scroll != 0.0 { (-scroll * 0.002).exp() } else { 1.0 / zoom };
            if factor != 1.0 {
                v.zoom_at(factor, (pos.x - rect.min.x) * ppp, (pos.y - rect.min.y) * ppp);
            }
        }
    }

    /// Node `node`'s image drawn in `rect` with the view `key` keeps (`ViewersUi::side`), on
    /// display slot `slot`, with the viewer's display settings: computed for the tiles in sight
    /// (held for this view until it computes again), or, while the viewers are paused, the image
    /// drawn last. `exposure_gain`: 1 for a viewer. Returns whether an image was drawn.
    fn paint_node(&mut self, ui: &mut egui::Ui, rect: egui::Rect, node: Option<usize>, key: usize, slot: usize, exposure_gain: f32) -> bool {
        let ctx = ui.ctx().clone();
        let ppp = ctx.pixels_per_point();
        let bg = crate::VIEWER_BGS[self.viewer_bg.min(crate::VIEWER_BGS.len() - 1)].1;
        let frozen = self.viewers.paused && self.viewers.update_once == 0;
        let Some(n) = node else {
            self.engine.release_hold(slot);
            if let Some(v) = self.viewers.side.get_mut(&key) {
                v.last = None;
            }
            return false;
        };
        let v = self.viewers.side.entry(key).or_default().clone();
        let (vp_w, vp_h) = (rect.width() * ppp, rect.height() * ppp);
        let (table, mut params) = match v.last.clone().filter(|_| frozen) {
            Some(last) => last,
            None => {
                let (w, h) = self.engine.graph.size(n, &self.engine.sources);
                if w <= 1 && h <= 1 {
                    return false;
                }
                let levels = level_count(w, h);
                let playing = self.timeline.playing != 0;
                let proxy = if self.prefs.proxy_enabled { self.proxy } else { 0 };
                let ideal = (v.scale.max(1.0).log2().floor() as u32).max(proxy);
                let level = if playing { ideal.max(self.play_level_now()) } else { ideal }.min(levels - 1);
                let d = (1u32 << level) as f32;
                let (lw, lh) = level_size(w, h, level);
                let tiles = tiles_covering(lw, lh, v.view_x / d, v.view_y / d, (v.view_x + vp_w * v.scale) / d, (v.view_y + vp_h * v.scale) / d);
                self.engine.begin_frame();
                let slots = self.engine.eval_fit(n, RGBA, level, &tiles);
                self.engine.hold_for(slot, &slots);
                let st = self.engine.stats;
                self.engine.end_frame();
                if st.dispatches + st.jobs + st.uploads > 0 || slots.iter().any(|s| s[0] == adam_engine::NONE) {
                    self.viewer_worked = true;
                    ctx.request_repaint();
                }
                let table = gpu::tile_table(&tiles, &slots);
                let params = Params {
                    img_w: lw,
                    img_h: lh,
                    level,
                    channel: 0,
                    view_x: v.view_x,
                    view_y: v.view_y,
                    scale: v.scale,
                    exposure: self.exposure * exposure_gain,
                    display_mode: self.display_mode,
                    lut_size: LUT_SIZE,
                    shaper_lo: adam_ocio::SHAPER_LO,
                    shaper_hi: adam_ocio::SHAPER_HI,
                    gamma: self.review.gamma,
                    ..bytemuck::Zeroable::zeroed()
                };
                (table, params)
            }
        };
        // placed in today's rectangle, with today's pan and zoom (a paused image moves with them)
        params.vp_x = rect.min.x * ppp;
        params.vp_y = rect.min.y * ppp;
        params.vp_w = vp_w;
        params.vp_h = vp_h;
        params.view_x = v.view_x;
        params.view_y = v.view_y;
        params.scale = v.scale;
        params.bg = if slot == BROADCAST_SLOT { [0.0, 0.0, 0.0, 1.0] } else { bg };
        if let Some(s) = self.viewers.side.get_mut(&key) {
            s.last = Some((table.clone(), params));
        }
        let pools = (self.engine.pool_generation, self.engine.pool_buffers().to_vec());
        ui.painter().add(egui_wgpu::Callback::new_paint_callback(rect, ViewerCallback { params, table, table_b: None, lut_upload: None, scope: None, pools, slot }));
        true
    }

    /// Makes viewer `k` the current one: its inputs become the live ones, the view of each viewer
    /// goes with it.
    pub(crate) fn switch_viewer(&mut self, k: usize) {
        let cur = self.engine.graph.current_viewer;
        if k == cur || !self.engine.graph.switch_viewer(k) {
            return;
        }
        let mine = crate::viewers::SideView { view_x: self.view_x, view_y: self.view_y, scale: self.scale, fitted: true, node: self.graph_ui.viewed, last: self.last_shown.clone() };
        let next = self.viewers.side.insert(cur, mine);
        match next.filter(|v| v.fitted) {
            Some(v) => {
                self.view_x = v.view_x;
                self.view_y = v.view_y;
                self.scale = v.scale;
                self.last_shown = v.last;
            }
            None => {
                self.fit_pending = true;
                self.last_shown = None;
            }
        }
        // the main display takes this viewer's tiles over (held again at its next computation)
        self.engine.release_hold(1 + k);
        self.graph_ui.viewed = self.engine.graph.viewed();
        self.last_full = None;
        self.region_frozen = None;
        self.computed_view = None;
        self.had_image = self.graph_ui.viewed.is_some();
    }

    /// New Viewer (Ctrl+Shift+I): a viewer showing the selected node, in a panel beside the
    /// current viewer's, made current.
    pub(crate) fn new_viewer(&mut self) {
        let before = crate::viewers::viewer_tab(self.engine.graph.current_viewer);
        let Some(k) = self.engine.graph.add_viewer() else {
            self.message = fill(t("A scene holds {} viewers at most"), &[&adam_engine::MAX_VIEWERS]);
            return;
        };
        self.switch_viewer(k);
        if let Some(sel) = self.graph_ui.selected {
            self.engine.graph.set_viewer(0, Some(sel));
            self.engine.graph.viewer_active = 0;
            self.graph_ui.viewed = self.engine.graph.viewed();
        }
        let tab = viewer_tab(k);
        if !self.detached.iter().any(|d| d.has(tab)) && self.dock.find_tab(&tab).is_none() {
            match self.dock.find_tab(&before) {
                Some(p) => {
                    self.dock.set_focused_node_and_surface(p.node_path());
                    self.dock.push_to_focused_leaf(tab);
                }
                None => self.dock.push_to_first_leaf(tab),
            }
        }
        self.show_tab(tab);
        self.graph_ui.acted = true;
        self.message = fill(t("{} added: it shows the selected node; 1 to 9 over the graph connect nodes to it"), &[&extra_label(k as u8)]);
    }

    /// Removes viewer `k` from the scene and its panel; the panels of the ones after it follow.
    pub(crate) fn remove_viewer(&mut self, k: usize) {
        let cur = self.engine.graph.current_viewer;
        if k == cur {
            self.switch_viewer(if k == 0 { 1 } else { 0 });
        }
        if !self.engine.graph.remove_viewer(k) {
            self.message = t("The last viewer stays").into();
            return;
        }
        self.retarget_viewer_tabs(k);
        let mut side = HashMap::new();
        for (j, v) in std::mem::take(&mut self.viewers.side) {
            match j {
                j if j == BROADCAST_SLOT => {
                    side.insert(j, v);
                }
                j if j == k => {}
                j if j > k => {
                    side.insert(j - 1, v);
                }
                j => {
                    side.insert(j, v);
                }
            }
        }
        self.viewers.side = side;
        for key in self.engine.holders() {
            if key != BROADCAST_SLOT {
                self.engine.release_hold(key);
            }
        }
        self.graph_ui.viewed = self.engine.graph.viewed();
        self.graph_ui.acted = true;
    }

    /// The viewer panels after viewer `removed` left: its own closed, the ones after it renamed.
    fn retarget_viewer_tabs(&mut self, removed: usize) {
        let fix = |dock: &mut egui_dock::DockState<Tab>| {
            if let Some(p) = dock.find_tab(&viewer_tab(removed)) {
                dock.remove_tab(p);
            }
            for (_, tab) in dock.iter_all_tabs_mut() {
                if let Some(t) = shift_tab(*tab, removed) {
                    *tab = t;
                }
            }
        };
        fix(&mut self.dock);
        // a window holding only its panel closes; the others follow the new numbers
        self.detached.retain(|w| w.dock.is_some() || viewer_of_tab(w.tab) != Some(removed));
        for w in self.detached.iter_mut() {
            if w.dock.is_some() {
                fix(w.dock_mut());
            }
            if let Some(t) = shift_tab(w.tab, removed) {
                w.tab = t;
            }
        }
        self.tidy_detached();
    }

    /// Start of a frame, before the panels: a viewer clicked becomes current; when the current
    /// viewer's panel is hidden (another tab of its group chosen) the viewer shown there becomes
    /// current; the panels of viewers no longer in the scene (an undo) close; the tiles of
    /// viewers no longer shown are given back.
    pub(crate) fn viewers_frame_start(&mut self) {
        let count = self.engine.graph.viewer_count();
        self.viewers.update_once = self.viewers.update_once.saturating_sub(1);
        let drawn = std::mem::take(&mut self.viewers.drawn);
        let cur = self.engine.graph.current_viewer;
        let want = self.viewers.switch_to.take().or_else(|| (!drawn.is_empty() && !drawn.contains(&cur)).then(|| drawn[0]));
        if let Some(k) = want.filter(|&k| k < count) {
            self.switch_viewer(k);
        }
        // panels of viewers that left (undo of New Viewer)
        let gone = |t: &Tab| viewer_of_tab(*t).is_some_and(|k| k >= count);
        while let Some(p) = self.dock.find_tab_from(gone) {
            self.dock.remove_tab(p);
        }
        for w in self.detached.iter_mut() {
            if let Some(d) = w.dock.as_mut() {
                while let Some(p) = d.find_tab_from(gone) {
                    d.remove_tab(p);
                }
            }
        }
        self.detached.retain(|w| w.dock.is_some() || !gone(&w.tab));
        self.tidy_detached();
        let cur = self.engine.graph.current_viewer;
        for key in self.engine.holders() {
            let shown = if key == BROADCAST_SLOT { self.viewers.broadcast } else { key >= 1 && drawn.contains(&(key - 1)) && key - 1 != cur };
            if !shown {
                self.engine.release_hold(key);
            }
        }
        self.viewers.drawn_last = drawn;
        // a ` asked last frame
        if let Some(tab) = self.viewers.float_request.take() {
            self.float_viewer(tab);
        }
    }

    /// ` over a viewer: into a window of its own, or back into the main window when it is in one.
    fn float_viewer(&mut self, tab: Tab) {
        if let Some(w) = self.detached.iter().find(|w| w.has(tab)) {
            let key = w.tab;
            let alone = w.tabs() == vec![tab];
            if alone {
                self.detached.retain(|w| w.tab != key);
            } else {
                self.undetach(tab);
            }
            if let Some(before) = self.max_restore.take() {
                self.dock = before;
            }
            self.dock.push_to_focused_leaf(tab);
        } else {
            self.detach_request = Some(tab);
        }
    }

    /// This lot's keys anywhere in the main window (one place, for the shortcut table to come):
    /// Ctrl+Shift+I new viewer, Ctrl+U broadcast monitor, Alt+F flipbook, Ctrl+B node buffer,
    /// Ctrl+Shift+A close every properties panel.
    pub(crate) fn handle_viewers_keys(&mut self, ctx: &egui::Context) {
        if crate::graph_ui::text_field_focused(ctx) {
            return;
        }
        let (new_viewer, broadcast, flipbook, buffer, close_all) = ctx.input(|i| {
            (
                keys::pressed(i, Act::NewViewer),
                keys::pressed(i, Act::BroadcastMonitor),
                keys::pressed(i, Act::Flipbook),
                keys::pressed(i, Act::NodeBuffer),
                keys::pressed(i, Act::CloseAllPanels),
            )
        });
        if new_viewer {
            self.new_viewer();
        }
        if broadcast {
            self.toggle_broadcast();
        }
        if flipbook {
            match self.graph_ui.selected {
                Some(id) => self.start_flipbook(id),
                None => self.message = t("Flipbook: select a node first").into(),
            }
        }
        if buffer {
            self.toggle_buffers();
        }
        if close_all {
            self.close_all_panels();
        }
    }

    /// Ctrl+B: the node buffer on the selected nodes (off when they all have it).
    pub(crate) fn toggle_buffers(&mut self) {
        let mut ids: Vec<usize> = self.graph_ui.selection.iter().copied().chain(self.graph_ui.selected).collect();
        ids.sort_unstable();
        ids.dedup();
        if ids.is_empty() {
            self.message = t("Node buffer: select a node first").into();
            return;
        }
        let all = ids.iter().all(|&i| self.engine.graph.is_buffered(i));
        for &i in &ids {
            if self.engine.graph.is_buffered(i) == all {
                self.engine.graph.toggle_buffer(i);
            }
        }
        self.graph_ui.acted = true;
        self.message = if all { t("Node buffer released").into() } else { fill(t("Node buffer on {} node(s): their output stays in memory"), &[&ids.len()]) };
    }

    /// Ctrl+U: the broadcast monitor on or off.
    pub(crate) fn toggle_broadcast(&mut self) {
        self.viewers.broadcast = !self.viewers.broadcast;
        self.viewers.broadcast_placed = None;
        if self.viewers.broadcast {
            self.viewers.side.remove(&BROADCAST_SLOT);
            if screens().len() < 2 && self.prefs.broadcast_screen == 0 {
                self.message = t("Broadcast monitor: a single screen, shown in a window (choose a screen in Settings > Viewer)").into();
            } else {
                self.message = t("Broadcast monitor on (Ctrl+U again: off)").into();
            }
        } else {
            self.engine.release_hold(BROADCAST_SLOT);
            self.message = t("Broadcast monitor off").into();
        }
    }

    /// The broadcast monitor: the current viewer's image alone, fitted, full screen on the screen
    /// chosen in the settings (the first other screen by default).
    pub(crate) fn broadcast_window(&mut self, ctx: &egui::Context) {
        if !self.viewers.broadcast {
            return;
        }
        let title = "Gear Comp — broadcast";
        let all = screens();
        let main_at = ctx.input(|i| i.viewport().outer_rect).map(|r| {
            let c = r.center() * ctx.pixels_per_point();
            [c.x as i32, c.y as i32]
        });
        let target = broadcast_screen(&all, self.prefs.broadcast_screen, main_at);
        let builder = egui::ViewportBuilder::default().with_title(title).with_decorations(false).with_inner_size([960.0, 540.0]).with_icon(crate::window_icon());
        let node = self.graph_ui.viewed;
        let mut close = false;
        let (builder, made) = crate::background::extra(ctx, broadcast_viewport(), builder);
        ctx.show_viewport_immediate(broadcast_viewport(), builder, |ui, _| {
            let ctx = ui.ctx().clone();
            crate::background::frame(&ctx);
            egui::CentralPanel::default().frame(egui::Frame::NONE.fill(egui::Color32::BLACK)).show(ui, |ui| {
                let rect = ui.max_rect();
                let resp = ui.allocate_rect(rect, egui::Sense::click());
                // always the whole image, fitted to the screen
                let ppp = ctx.pixels_per_point();
                let (w, h) = node.map(|n| self.engine.graph.size(n, &self.engine.sources)).unwrap_or((1, 1));
                let v = self.viewers.side.entry(BROADCAST_SLOT).or_default();
                v.fit(w, h, rect.width() * ppp, rect.height() * ppp);
                self.paint_node(ui, rect, node, BROADCAST_SLOT, BROADCAST_SLOT, 1.0);
                // Esc or a double-click on it: off
                let mut open = true;
                crate::guide_ui::close_on_esc(&ctx, &mut open);
                if resp.double_clicked() || !open {
                    close = true;
                }
            });
            if ctx.input(|i| i.viewport().close_requested()) {
                close = true;
            }
        });
        if made {
            crate::background::show(ctx, broadcast_viewport());
        }
        // over the whole screen, above everything: not while the windows stay behind (--background)
        if let Some(r) = target.filter(|_| !crate::background::behind()) {
            if self.viewers.broadcast_placed != Some(r) && place_window(title, r) {
                self.viewers.broadcast_placed = Some(r);
            }
        }
        if close {
            self.toggle_broadcast();
        }
    }

    /// The viewers' list in the viewer bar, with several viewers: which one is current, New
    /// Viewer, Remove.
    pub(crate) fn viewers_pill(&mut self, ui: &mut egui::Ui) {
        let count = self.engine.graph.viewer_count();
        let cur = self.engine.graph.current_viewer;
        if count <= 1 {
            return;
        }
        let label = fill(t("Viewer {}"), &[&(cur + 1)]);
        let mut pick = None;
        let mut new = false;
        let mut remove = false;
        egui::ComboBox::from_id_salt("adam_viewer_pick").selected_text(label).width(96.0).show_ui(ui, |ui| {
            for k in 0..count {
                let name = self.engine.graph.viewed_by(k).and_then(|n| self.engine.graph.get(n)).map(|n| n.name.clone()).unwrap_or_else(|| "·".into());
                if ui.selectable_label(k == cur, format!("{} · {name}", fill(t("Viewer {}"), &[&(k + 1)]))).clicked() {
                    pick = Some(k);
                }
            }
            ui.separator();
            if ui.add(egui::Button::new(t("New viewer")).shortcut_text(crate::shortcuts::menu_label(crate::shortcuts::Act::NewViewer))).clicked() {
                new = true;
            }
            if ui.button(t("Remove this viewer")).clicked() {
                remove = true;
            }
        });
        if let Some(k) = pick {
            self.switch_viewer(k);
            self.show_tab(viewer_tab(k));
        }
        if new {
            self.new_viewer();
        }
        if remove {
            self.remove_viewer(cur);
        }
    }

    /// The View menu's entries of the viewers: New Viewer, pause, update, broadcast monitor,
    /// flipbook, node buffer, the properties panels.
    pub(crate) fn viewers_menu(&mut self, ui: &mut egui::Ui) {
        if ui.add(egui::Button::new(t("New viewer")).shortcut_text(keys::menu_label(Act::NewViewer))).clicked() {
            self.new_viewer();
            ui.close();
        }
        if ui.add(egui::Button::new(t("Pause the viewer")).selected(self.viewers.paused).shortcut_text(keys::menu_label(Act::PauseViewer))).clicked() {
            self.viewers.paused = !self.viewers.paused;
            ui.close();
        }
        if ui.add_enabled(self.viewers.paused, egui::Button::new(t("Update the viewer once")).shortcut_text(keys::menu_label(Act::UpdateViewer))).clicked() {
            self.viewers.update_once = 2;
            ui.close();
        }
        if ui.add(egui::Button::new(t("Broadcast monitor")).selected(self.viewers.broadcast).shortcut_text(keys::menu_label(Act::BroadcastMonitor))).clicked() {
            self.toggle_broadcast();
            ui.close();
        }
        let sel = self.graph_ui.selected;
        if ui.add_enabled(sel.is_some(), egui::Button::new(t("Flipbook of the selected node")).shortcut_text(keys::menu_label(Act::Flipbook))).clicked() {
            if let Some(id) = sel {
                self.start_flipbook(id);
            }
            ui.close();
        }
        if ui.add_enabled(sel.is_some(), egui::Button::new(t("Buffer the selected nodes")).shortcut_text(keys::menu_label(Act::NodeBuffer))).clicked() {
            self.toggle_buffers();
            ui.close();
        }
        if ui.add(egui::Button::new(t("Close all properties panels")).shortcut_text(keys::menu_label(Act::CloseAllPanels))).clicked() {
            self.close_all_panels();
            ui.close();
        }
    }

    /// The paused viewer's mark: a frame around the image and a word at its top.
    pub(crate) fn paused_mark(&self, ui: &egui::Ui, rect: egui::Rect) {
        if !self.viewers.paused {
            return;
        }
        let red = egui::Color32::from_rgb(220, 70, 60);
        let p = ui.painter_at(rect);
        p.rect_stroke(rect.shrink(1.5), 0.0, egui::Stroke::new(3.0, red), egui::StrokeKind::Inside);
        let g = p.layout_no_wrap(t("Paused · P: resume · U: update once").to_string(), egui::FontId::proportional(12.5), egui::Color32::WHITE);
        let at = egui::pos2(rect.center().x - g.size().x * 0.5, rect.min.y + 10.0);
        p.rect_filled(egui::Rect::from_min_size(at, g.size()).expand(5.0), 4.0, red.gamma_multiply(0.85));
        p.galley(at, g, egui::Color32::WHITE);
    }

    /// P and U over the viewer (Mask selected: P stays its pen tool).
    pub(crate) fn pause_keys(&mut self, ctx: &egui::Context, hovered: bool, mask_selected: bool) {
        if !hovered || crate::graph_ui::text_field_focused(ctx) {
            return;
        }
        // P is the Mask pen while a Mask node is selected (Mask tools context)
        let (p, u) = ctx.input(|i| (keys::pressed(i, Act::PauseViewer), keys::pressed(i, Act::UpdateViewer)));
        if p && !mask_selected {
            self.viewers.paused = !self.viewers.paused;
            self.message = if self.viewers.paused { t("Viewer paused: it keeps its image while the scene changes (U: update once, P: resume)").into() } else { t("Viewer resumed").into() };
        }
        if u {
            self.viewers.update_once = 2;
            ctx.request_repaint();
        }
    }
}

/// `head`, then each `(template, key)` filled with its key; a part whose action has no key is
/// left out (it would read ": fit").
fn tip_with_keys(head: &str, parts: &[(&str, String)]) -> String {
    let mut tip = head.to_string();
    for (text, key) in parts.iter().filter(|(_, k)| !k.is_empty()) {
        tip.push_str(" · ");
        tip.push_str(&fill(text, &[key]));
    }
    tip
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The viewer's tooltip names the keys in use, and leaves out an action that has none.
    #[test]
    fn the_tooltip_leaves_out_actions_without_a_key() {
        let parts = |fit: &str, float: &str| [("{}: fit", fit.to_string()), ("{}: own window", float.to_string())];
        assert_eq!(tip_with_keys("wheel: zoom", &parts("F", "`")), "wheel: zoom · F: fit · `: own window");
        assert_eq!(tip_with_keys("wheel: zoom", &parts("", "Ctrl+W")), "wheel: zoom · Ctrl+W: own window");
        assert_eq!(tip_with_keys("wheel: zoom", &parts("", "")), "wheel: zoom");
    }

    #[test]
    fn viewer_tabs_and_their_viewers() {
        assert_eq!(viewer_tab(0), Tab::Viewer);
        assert_eq!(viewer_tab(3), Tab::ExtraViewer(3));
        assert_eq!(viewer_of_tab(Tab::Viewer), Some(0));
        assert_eq!(viewer_of_tab(Tab::ExtraViewer(2)), Some(2));
        assert_eq!(viewer_of_tab(Tab::Graph), None);
        // viewer 2 removed: its panel goes, viewer 3's becomes viewer 2's, the others stay
        assert_eq!(shift_tab(Tab::ExtraViewer(2), 2), None);
        assert_eq!(shift_tab(Tab::ExtraViewer(3), 2), Some(Tab::ExtraViewer(2)));
        assert_eq!(shift_tab(Tab::ExtraViewer(1), 2), Some(Tab::ExtraViewer(1)));
        assert_eq!(shift_tab(Tab::Viewer, 2), Some(Tab::Viewer));
        assert_eq!(shift_tab(Tab::Graph, 0), Some(Tab::Graph));
        // the first viewer removed: the second takes its panel
        assert_eq!(shift_tab(Tab::ExtraViewer(1), 0), Some(Tab::Viewer));
    }

    #[test]
    fn a_side_view_fits_and_zooms_around_the_pointer() {
        let mut v = SideView::default();
        v.fit(2000, 1000, 1000.0, 1000.0);
        assert_eq!(v.scale, 2.0);
        assert_eq!((v.view_x, v.view_y), (0.0, -500.0));
        // the image point under the pointer stays under it
        let (sx, sy) = (250.0, 400.0);
        let before = (v.view_x + sx * v.scale, v.view_y + sy * v.scale);
        v.zoom_at(0.5, sx, sy);
        assert_eq!(v.scale, 1.0);
        assert_eq!((v.view_x + sx * v.scale, v.view_y + sy * v.scale), before);
        // an empty view keeps a usable scale
        v.fit(0, 0, 0.0, 0.0);
        assert!(v.scale > 0.0);
    }

    #[test]
    fn the_broadcast_goes_to_another_screen() {
        let two = [[0, 0, 1920, 1080], [1920, 0, 3840, 2160]];
        // nothing chosen: the screen the main window is not on
        assert_eq!(broadcast_screen(&two, 0, Some([500, 500])), Some(two[1]));
        assert_eq!(broadcast_screen(&two, 0, Some([2500, 500])), Some(two[0]));
        // chosen: that one, even the main window's
        assert_eq!(broadcast_screen(&two, 1, Some([500, 500])), Some(two[0]));
        assert_eq!(broadcast_screen(&two, 3, None), None);
        // a single screen: none (a window instead)
        assert_eq!(broadcast_screen(&two[..1], 0, Some([500, 500])), None);
    }
}
