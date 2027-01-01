//! The main window without Windows' title bar: the top band (the logo, the menus, the scene's name,
//! the workspaces, Customise, the theme, the Assistant) is the title bar, and its right end has the
//! three window buttons, drawn as Windows 11 draws them.
//!
//! Windows keeps its frame on the left, right and bottom (invisible, its edges resize the window,
//! the shadow and the round corners stay); only the caption is taken off (`WM_NCCALCSIZE`). The
//! band tells Windows, each frame, where its empty zones are: there `WM_NCHITTEST` answers
//! `HTCAPTION`, so Windows itself drags the window, maximises it on a double-click, snaps it to a
//! screen edge and opens the system menu on a right-click (Alt+Space too). Over the maximise button
//! it answers `HTMAXBUTTON`, which opens Windows 11's snap layouts on hover; that button's hover and
//! click then come as non-client messages, handled here. The top edge resizes the window (not
//! maximised). Detached windows keep Windows' title bar; elsewhere than on Windows nothing changes.

use egui::{Color32, Rect, Stroke};

/// The band's height, in points.
pub const BAND: f32 = 34.0;
/// A window button's width, in points (Windows 11's).
pub const BUTTON_W: f32 = 46.0;

#[cfg(windows)]
mod win {
    use std::sync::Mutex;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicIsize, AtomicU8, Ordering};

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct RectI {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }
    #[repr(C)]
    struct Point {
        x: i32,
        y: i32,
    }
    #[repr(C)]
    struct TrackMouse {
        size: u32,
        flags: u32,
        hwnd: isize,
        hover: u32,
    }
    type SubProc = unsafe extern "system" fn(isize, u32, usize, isize, usize, usize) -> isize;
    #[link(name = "comctl32")]
    unsafe extern "system" {
        fn SetWindowSubclass(hwnd: isize, proc: SubProc, id: usize, data: usize) -> i32;
        fn DefSubclassProc(hwnd: isize, msg: u32, w: usize, l: isize) -> isize;
    }
    #[link(name = "user32")]
    unsafe extern "system" {
        fn SetWindowPos(hwnd: isize, after: isize, x: i32, y: i32, cx: i32, cy: i32, flags: u32) -> i32;
        fn IsZoomed(hwnd: isize) -> i32;
        fn ShowWindow(hwnd: isize, cmd: i32) -> i32;
        fn ScreenToClient(hwnd: isize, p: *mut Point) -> i32;
        fn GetClientRect(hwnd: isize, r: *mut RectI) -> i32;
        fn GetWindowRect(hwnd: isize, r: *mut RectI) -> i32;
        fn GetDpiForWindow(hwnd: isize) -> u32;
        fn GetSystemMetricsForDpi(index: i32, dpi: u32) -> i32;
        fn TrackMouseEvent(t: *mut TrackMouse) -> i32;
    }
    const WM_NCCALCSIZE: u32 = 0x0083;
    const WM_NCHITTEST: u32 = 0x0084;
    const WM_NCMOUSEMOVE: u32 = 0x00A0;
    const WM_NCLBUTTONDOWN: u32 = 0x00A1;
    const WM_NCLBUTTONUP: u32 = 0x00A2;
    const WM_NCLBUTTONDBLCLK: u32 = 0x00A3;
    const WM_MOUSEMOVE: u32 = 0x0200;
    const WM_NCMOUSELEAVE: u32 = 0x02A2;
    const HTCLIENT: isize = 1;
    const HTCAPTION: isize = 2;
    const HTMAXBUTTON: isize = 9;
    const HTTOP: isize = 12;
    const HTTOPLEFT: isize = 13;
    const HTTOPRIGHT: isize = 14;
    const SM_CYSIZEFRAME: i32 = 33;
    const SM_CXPADDEDBORDER: i32 = 92;
    const SWP_FRAMECHANGED: u32 = 0x0020;
    const SWP_NOMOVE_SIZE_Z_ACT: u32 = 0x0002 | 0x0001 | 0x0004 | 0x0010;
    const SWP_NOMOVE_Z_ACT: u32 = 0x0002 | 0x0004 | 0x0010;
    const TME_LEAVE: u32 = 0x0002;
    const TME_NONCLIENT: u32 = 0x0010;
    const SW_MAXIMIZE: i32 = 3;
    const SW_RESTORE: i32 = 9;

    /// The band's zones, in the client's pixels: the band, the zones that are the app's (menus,
    /// buttons) and the maximise button. `on`: the band is shown (not in full screen).
    struct Zones {
        on: bool,
        band: [f32; 4],
        holes: Vec<[f32; 4]>,
        max: [f32; 4],
    }
    static ZONES: Mutex<Zones> = Mutex::new(Zones { on: false, band: [0.0; 4], holes: Vec::new(), max: [0.0; 4] });
    static HWND: AtomicIsize = AtomicIsize::new(0);
    /// The maximise button: 0 at rest, 1 hovered, 2 pressed.
    pub static MAX_STATE: AtomicU8 = AtomicU8::new(0);
    static CTX: OnceLock<egui::Context> = OnceLock::new();

    fn inside(r: &[f32; 4], x: f32, y: f32) -> bool {
        x >= r[0] && x < r[2] && y >= r[1] && y < r[3]
    }

    fn set_max(v: u8) {
        if MAX_STATE.swap(v, Ordering::Relaxed) != v {
            if let Some(c) = CTX.get() {
                c.request_repaint();
            }
        }
    }

    /// What a point of the client (in pixels) is for Windows, when it is not the app's.
    unsafe fn hit(h: isize, x: i32, y: i32) -> Option<isize> {
        let z = ZONES.lock().unwrap_or_else(|e| e.into_inner());
        if !z.on {
            return None;
        }
        let (fx, fy) = (x as f32, y as f32);
        // the top edge resizes the window (its frame's thickness), its ends diagonally
        if unsafe { IsZoomed(h) } == 0 {
            let dpi = unsafe { GetDpiForWindow(h) }.max(96);
            let edge = unsafe { GetSystemMetricsForDpi(SM_CYSIZEFRAME, dpi) }.max(2);
            let corner = edge + unsafe { GetSystemMetricsForDpi(SM_CXPADDEDBORDER, dpi) } + (12 * dpi / 96) as i32;
            if y < edge {
                let mut c = RectI::default();
                unsafe { GetClientRect(h, &mut c) };
                return Some(if x < corner {
                    HTTOPLEFT
                } else if x >= c.right - corner {
                    HTTOPRIGHT
                } else {
                    HTTOP
                });
            }
        }
        if inside(&z.max, fx, fy) {
            return Some(HTMAXBUTTON);
        }
        if inside(&z.band, fx, fy) && !z.holes.iter().any(|r| inside(r, fx, fy)) {
            return Some(HTCAPTION);
        }
        None
    }

    unsafe extern "system" fn proc(h: isize, msg: u32, w: usize, l: isize, _id: usize, _data: usize) -> isize {
        match msg {
            // the caption off: the client goes up to the window's top; maximised, the window
            // overhangs the screen by its frame, which the top then leaves out (as the sides do)
            WM_NCCALCSIZE if w != 0 => {
                let r = l as *mut RectI;
                let before = unsafe { *r };
                let res = unsafe { DefSubclassProc(h, msg, w, l) };
                let after = unsafe { &mut *r };
                after.top = before.top + if unsafe { IsZoomed(h) } != 0 { after.left - before.left } else { 0 };
                return res;
            }
            WM_NCHITTEST => {
                let res = unsafe { DefSubclassProc(h, msg, w, l) };
                if res != HTCLIENT {
                    return res;
                }
                let mut p = Point { x: (l & 0xFFFF) as i16 as i32, y: ((l >> 16) & 0xFFFF) as i16 as i32 };
                unsafe { ScreenToClient(h, &mut p) };
                return unsafe { hit(h, p.x, p.y) }.unwrap_or(res);
            }
            WM_NCMOUSEMOVE => {
                let on = w as isize == HTMAXBUTTON;
                if on {
                    let mut t = TrackMouse { size: std::mem::size_of::<TrackMouse>() as u32, flags: TME_LEAVE | TME_NONCLIENT, hwnd: h, hover: 0 };
                    unsafe { TrackMouseEvent(&mut t) };
                }
                let now = MAX_STATE.load(Ordering::Relaxed);
                set_max(if on { if now == 2 { 2 } else { 1 } } else { 0 });
            }
            WM_NCMOUSELEAVE | WM_MOUSEMOVE => set_max(0),
            WM_NCLBUTTONDOWN | WM_NCLBUTTONDBLCLK if w as isize == HTMAXBUTTON => {
                set_max(2);
                return 0;
            }
            WM_NCLBUTTONUP if w as isize == HTMAXBUTTON => {
                if MAX_STATE.load(Ordering::Relaxed) == 2 {
                    unsafe { ShowWindow(h, if IsZoomed(h) != 0 { SW_RESTORE } else { SW_MAXIMIZE }) };
                }
                set_max(1);
                return 0;
            }
            _ => {}
        }
        unsafe { DefSubclassProc(h, msg, w, l) }
    }

    /// Takes the caption off the main window, once.
    pub fn install(frame: &eframe::Frame, ctx: &egui::Context) {
        use raw_window_handle::{HasWindowHandle, RawWindowHandle};
        if HWND.load(Ordering::Relaxed) != 0 {
            return;
        }
        let Ok(handle) = frame.window_handle() else { return };
        let RawWindowHandle::Win32(win) = handle.as_raw() else { return };
        let h = win.hwnd.get();
        let _ = CTX.set(ctx.clone());
        // SAFETY: the window is this thread's; the subclass lives as long as it
        unsafe {
            if SetWindowSubclass(h, proc, 0x4743, 0) == 0 {
                return;
            }
            HWND.store(h, Ordering::Relaxed);
            let mut before = RectI::default();
            GetClientRect(h, &mut before);
            SetWindowPos(h, 0, 0, 0, 0, 0, SWP_FRAMECHANGED | SWP_NOMOVE_SIZE_Z_ACT);
            // the caption's room given to the client: the window shorter by as much, its client
            // the size asked for (else it ran under the taskbar)
            let mut after = RectI::default();
            GetClientRect(h, &mut after);
            let grown = (after.bottom - after.top) - (before.bottom - before.top);
            let mut w = RectI::default();
            if grown > 0 && IsZoomed(h) == 0 && GetWindowRect(h, &mut w) != 0 {
                SetWindowPos(h, 0, 0, 0, w.right - w.left, w.bottom - w.top - grown, SWP_NOMOVE_Z_ACT);
            }
        }
    }

    pub fn set_zones(on: bool, band: [f32; 4], holes: Vec<[f32; 4]>, max: [f32; 4]) {
        let mut z = ZONES.lock().unwrap_or_else(|e| e.into_inner());
        *z = Zones { on, band, holes, max };
    }
}

#[cfg(windows)]
pub use win::install;

#[cfg(not(windows))]
pub fn install(_frame: &eframe::Frame, _ctx: &egui::Context) {}

/// The band's zones for this frame (in points): the band, the app's own zones in it, and the
/// maximise button. `on` false: the band is not the title bar (full screen).
pub fn zones(ctx: &egui::Context, on: bool, band: Rect, holes: &[Rect], max: Rect) {
    #[cfg(windows)]
    {
        let s = ctx.pixels_per_point();
        let px = |r: &Rect| [r.min.x * s, r.min.y * s, r.max.x * s, r.max.y * s];
        win::set_zones(on, px(&band), holes.iter().map(px).collect(), px(&max));
    }
    #[cfg(not(windows))]
    let _ = (ctx, on, band, holes, max);
}

/// The maximise button's state from Windows (0 at rest, 1 hovered, 2 pressed): over it, the
/// pointer is in Windows' hands (the snap layouts), not the app's.
fn max_state() -> u8 {
    #[cfg(windows)]
    {
        win::MAX_STATE.load(std::sync::atomic::Ordering::Relaxed)
    }
    #[cfg(not(windows))]
    {
        0
    }
}

/// The three window buttons in `rect` (minimise, maximise / restore, close; 46 points each, the
/// band's height), as Windows 11 draws them: a glyph of 10 points in `ink`, the hovered one on
/// `hover`, close hovered in red with a white cross. Returns the maximise button's rectangle.
pub fn buttons(ui: &mut egui::Ui, rect: Rect, ink: Color32, hover: Color32) -> Rect {
    let ctx = ui.ctx().clone();
    let maximized = ctx.input(|i| i.viewport().maximized).unwrap_or(false);
    let ppp = ctx.pixels_per_point();
    // a glyph's lines on whole pixels: 1 pixel wide, as Windows' at any scale
    let px = 1.0 / ppp;
    let snap = |v: f32| ((v * ppp).floor() + 0.5) / ppp;
    let mut max_rect = Rect::NOTHING;
    for k in 0..3 {
        let b = Rect::from_min_size(egui::pos2(rect.left() + k as f32 * BUTTON_W, rect.top()), egui::vec2(BUTTON_W, rect.height()));
        let r = ui.interact(b, egui::Id::new(("window-button", k)), egui::Sense::click());
        let hot = r.hovered() || (k == 1 && max_state() > 0);
        let pressed = r.is_pointer_button_down_on() || (k == 1 && max_state() == 2);
        let close = k == 2;
        let (fill, glyph) = match (close, hot, pressed) {
            (true, true, true) => (Color32::from_rgb(0xc4, 0x2b, 0x1c).gamma_multiply(0.85), Color32::WHITE),
            (true, true, false) => (Color32::from_rgb(0xc4, 0x2b, 0x1c), Color32::WHITE),
            (false, true, true) => (hover.gamma_multiply(0.7), ink),
            (false, true, false) => (hover, ink),
            _ => (Color32::TRANSPARENT, ink),
        };
        if fill != Color32::TRANSPARENT {
            ui.painter().rect_filled(b, 0.0, fill);
        }
        let c = egui::pos2(snap(b.center().x), snap(b.center().y));
        let s = Stroke::new(px, glyph);
        // half the glyph's 10 points, in whole pixels (its lines stay on pixels' middles)
        let h = (5.0 * ppp).round() / ppp;
        let two = (2.0 * ppp).round() / ppp;
        let p = ui.painter();
        match k {
            0 => {
                p.line_segment([egui::pos2(c.x - h, c.y), egui::pos2(c.x + h, c.y)], s);
            }
            1 if maximized => {
                // restore: a square, another behind it up and to the right
                let front = Rect::from_min_max(egui::pos2(c.x - h, c.y - h + two), egui::pos2(c.x + h - two, c.y + h));
                p.rect_stroke(front, 1.0, s, egui::StrokeKind::Middle);
                p.line_segment([egui::pos2(c.x - h + two, c.y - h), egui::pos2(c.x + h, c.y - h)], s);
                p.line_segment([egui::pos2(c.x + h, c.y - h), egui::pos2(c.x + h, c.y + h - two)], s);
            }
            1 => {
                p.rect_stroke(Rect::from_min_max(egui::pos2(c.x - h, c.y - h), egui::pos2(c.x + h, c.y + h)), 1.0, s, egui::StrokeKind::Middle);
            }
            _ => {
                p.line_segment([egui::pos2(c.x - h, c.y - h), egui::pos2(c.x + h, c.y + h)], s);
                p.line_segment([egui::pos2(c.x - h, c.y + h), egui::pos2(c.x + h, c.y - h)], s);
            }
        }
        let tip = ["Minimize", if maximized { "Restore Down" } else { "Maximize" }, "Close"][k];
        let r = r.on_hover_text(tip);
        if r.clicked() {
            match k {
                0 => ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(true)),
                1 => ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(!maximized)),
                _ => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
            }
        }
        if k == 1 {
            max_rect = b;
        }
    }
    max_rect
}
