//! Splash screen: the Gear Comp opening image from the start until the main window is ready,
//! then a 150 ms fade. Under the name, the real loading progress (a thin bar and the current
//! step); at the bottom, the credits of the main components it is built on.

use eframe::egui;
use std::path::PathBuf;

/// Opening images (3200 × 1200, rounded corners), French and English: empty when
/// `assets/splash_fr.png` / `splash_en.png` are absent (see build.rs), a plain background then.
const SPLASH_FR: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/splash_fr.png"));
const SPLASH_EN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/splash_en.png"));
/// The window, in points: a quarter of the screen it took before, 1600 × 600 (the images are
/// drawn at four times that, never stretched nor cropped).
pub const SIZE: [f32; 2] = [800.0, 300.0];
/// Time on screen at least (s): none, the program opens as soon as it is ready (the opening
/// screen held 8.5 s before; its credits are in the About window).
pub const MIN_SECS: f32 = 0.0;
/// The opening screen shows only when the start takes longer than this (s): a scene with heavy
/// files to open. A start without one goes straight to the window.
const SHOW_AFTER: f32 = 0.5;
/// The fade at the end (s).
pub const FADE_SECS: f32 = 0.15;

/// `MIN_SECS`, or GEAR_COMP_TEST_SPLASH_SECS (tests: the opening screen held long enough to capture it).
pub fn min_secs() -> f32 {
    std::env::var("GEAR_COMP_TEST_SPLASH_SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(MIN_SECS)
}

/// After how long the opening screen shows: `SHOW_AFTER`, or at once when a test holds it.
pub fn show_after() -> f32 {
    if min_secs() > 0.0 {
        0.0
    } else {
        SHOW_AFTER
    }
}
/// The images' ground, behind their rounded corners (the window is not transparent).
const GROUND: egui::Color32 = egui::Color32::from_rgb(0x03, 0x1c, 0x19);

/// The image's corner radius, in the window's points (140 px of the 3200 × 1200 image).
pub const RADIUS: f32 = 35.0;

/// Cuts the window to the image's rounded rectangle and puts a soft shadow behind it (`on`), or
/// gives the window back its whole rectangle and removes the shadow; done again only when the
/// window moves or changes size.
#[cfg(windows)]
pub fn round_window(frame: &eframe::Frame, ctx: &egui::Context, on: bool, shadow_on: bool) {
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};
    use windows::Win32::{
        Foundation::{HWND, RECT},
        Graphics::Gdi::{CreateRoundRectRgn, SetWindowRgn},
        UI::WindowsAndMessaging::GetWindowRect,
    };
    static LAST: std::sync::Mutex<Option<([i32; 4], bool, bool)>> = std::sync::Mutex::new(None);
    let Ok(handle) = frame.window_handle() else { return };
    let RawWindowHandle::Win32(win) = handle.as_raw() else { return };
    let hwnd = HWND(win.hwnd.get() as *mut std::ffi::c_void);
    let mut rc = RECT::default();
    if unsafe { GetWindowRect(hwnd, &mut rc) }.is_err() {
        return;
    }
    let (w, h) = (rc.right - rc.left, rc.bottom - rc.top);
    let key = ([rc.left, rc.top, w, h], on, shadow_on);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if *last == Some(key) || w <= 0 || h <= 0 {
        return;
    }
    // the image is drawn at the window's size: its radius scales with it
    // (the window's SIZE[0] points are `w` pixels)
    let r = (RADIUS * w as f32 / SIZE[0]).round() as i32;
    let size_changed = last.is_none_or(|(l, o, _)| l[2] != w || l[3] != h || o != on);
    unsafe {
        if on {
            if size_changed {
                // Windows 11 draws a 1 px light line along the top of a window without title bar:
                // no border colour, and the region starts one row lower (that row is cut too)
                let none: u32 = 0xFFFF_FFFE; // DWMWA_COLOR_NONE
                let _ = windows::Win32::Graphics::Dwm::DwmSetWindowAttribute(hwnd, windows::Win32::Graphics::Dwm::DWMWA_BORDER_COLOR, &none as *const u32 as *const std::ffi::c_void, 4);
                let rgn = CreateRoundRectRgn(0, 1, w + 1, h + 1, 2 * r, 2 * r);
                let _ = SetWindowRgn(hwnd, Some(rgn), true);
            }
            if shadow_on {
                shadow::show(hwnd, [rc.left, rc.top, w, h], r, ctx.pixels_per_point());
            } else {
                shadow::hide();
            }
        } else {
            let _ = SetWindowRgn(hwnd, None, true);
            shadow::hide();
        }
    }
    *last = Some(key);
}

/// The opening window's shadow: a layered window of its own (per-pixel alpha), click-through,
/// just under the opening window, drawn once per size.
#[cfg(windows)]
mod shadow {
    use windows::core::w;
    use windows::Win32::{
        Foundation::{COLORREF, HWND, LPARAM, LRESULT, POINT, SIZE, WPARAM},
        Graphics::Gdi::{CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, SelectObject, AC_SRC_ALPHA, AC_SRC_OVER, BITMAPINFO, BITMAPINFOHEADER, BLENDFUNCTION, DIB_RGB_COLORS},
        System::LibraryLoader::GetModuleHandleW,
        UI::WindowsAndMessaging::{
            CreateWindowExW, DefWindowProcW, DestroyWindow, RegisterClassW, SetWindowPos, ShowWindow, UpdateLayeredWindow, SWP_NOACTIVATE, SWP_NOSIZE, SW_SHOWNOACTIVATE, ULW_ALPHA, WNDCLASSW,
            WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TRANSPARENT, WS_POPUP,
        },
    };

    /// The shadow window and the size it was drawn for (0: none).
    static STATE: std::sync::Mutex<(isize, i32, i32)> = std::sync::Mutex::new((0, 0, 0));

    unsafe extern "system" fn proc(h: HWND, m: u32, w: WPARAM, l: LPARAM) -> LRESULT {
        unsafe { DefWindowProcW(h, m, w, l) }
    }

    /// Spread of the shadow around the window and how far down it falls (points).
    const SPREAD: f32 = 18.0;
    const DROP: f32 = 5.0;
    /// Darkest opacity, right under the window's edge.
    const DARK: f32 = 0.55;

    pub unsafe fn show(splash: HWND, [x, y, w, h]: [i32; 4], r: i32, ppp: f32) {
        let m = (SPREAD * ppp).round() as i32;
        let drop = (DROP * ppp).round() as i32;
        let (sw, sh) = (w + 2 * m, h + 2 * m);
        let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            if st.0 == 0 {
                let inst = GetModuleHandleW(None).unwrap_or_default();
                let class = WNDCLASSW { lpfnWndProc: Some(proc), hInstance: inst.into(), lpszClassName: w!("GearSplashShadow"), ..Default::default() };
                RegisterClassW(&class);
                let Ok(hw) = CreateWindowExW(
                    WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
                    w!("GearSplashShadow"),
                    w!(""),
                    WS_POPUP,
                    0,
                    0,
                    1,
                    1,
                    None,
                    None,
                    Some(inst.into()),
                    None,
                ) else {
                    return;
                };
                st.0 = hw.0 as isize;
            }
            let hw = HWND(st.0 as *mut std::ffi::c_void);
            let pos = POINT { x: x - m, y: y - m + drop };
            if st.1 != sw || st.2 != sh {
                // the shadow: a blurred rounded rectangle of the window's size, black with alpha
                // (premultiplied BGRA), drawn once for this size
                let mut bmi = BITMAPINFO::default();
                bmi.bmiHeader = BITMAPINFOHEADER { biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32, biWidth: sw, biHeight: -sh, biPlanes: 1, biBitCount: 32, ..Default::default() };
                let dc = CreateCompatibleDC(None);
                let mut bits: *mut std::ffi::c_void = std::ptr::null_mut();
                let Ok(bmp) = CreateDIBSection(Some(dc), &bmi, DIB_RGB_COLORS, &mut bits, None, 0) else {
                    let _ = DeleteDC(dc);
                    return;
                };
                let px = std::slice::from_raw_parts_mut(bits as *mut u32, (sw * sh) as usize);
                let (hx, hy) = (w as f32 * 0.5, h as f32 * 0.5);
                let rf = r as f32;
                let mf = m as f32;
                for j in 0..sh {
                    for i in 0..sw {
                        // signed distance to the rounded rectangle centred in the bitmap
                        let qx = ((i - m) as f32 + 0.5 - hx).abs() - (hx - rf);
                        let qy = ((j - m) as f32 + 0.5 - hy).abs() - (hy - rf);
                        let out = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt() + qx.max(qy).min(0.0) - rf;
                        let t = (out / mf).clamp(0.0, 1.0);
                        let a = (DARK * (1.0 - t) * (1.0 - t) * 255.0).round() as u32;
                        px[(j * sw + i) as usize] = a << 24;
                    }
                }
                let old = SelectObject(dc, bmp.into());
                let blend = BLENDFUNCTION { BlendOp: AC_SRC_OVER as u8, BlendFlags: 0, SourceConstantAlpha: 255, AlphaFormat: AC_SRC_ALPHA as u8 };
                let _ = UpdateLayeredWindow(hw, None, Some(&pos), Some(&SIZE { cx: sw, cy: sh }), Some(dc), Some(&POINT { x: 0, y: 0 }), COLORREF(0), Some(&blend), ULW_ALPHA);
                SelectObject(dc, old);
                let _ = DeleteObject(bmp.into());
                let _ = DeleteDC(dc);
                st.1 = sw;
                st.2 = sh;
            }
            // just under the opening window, at its place
            let _ = SetWindowPos(hw, Some(splash), pos.x, pos.y, 0, 0, SWP_NOSIZE | SWP_NOACTIVATE);
            let _ = ShowWindow(hw, SW_SHOWNOACTIVATE);
        }
    }

    pub unsafe fn hide() {
        let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if st.0 != 0 {
            unsafe {
                let _ = DestroyWindow(HWND(st.0 as *mut std::ffi::c_void));
            }
            *st = (0, 0, 0);
        }
    }
}

/// Hides the window from the screen while it still draws (DWM cloaking), or shows it again: the
/// few frames where the opening window is not yet cut to its shape, or the main window not yet
/// maximised, are never seen.
#[cfg(windows)]
pub fn cloak(frame: &eframe::Frame, on: bool) {
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};
    use windows::Win32::{Foundation::HWND, Graphics::Dwm::{DwmSetWindowAttribute, DWMWA_CLOAK}};
    static LAST: std::sync::Mutex<Option<bool>> = std::sync::Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if *last == Some(on) {
        return;
    }
    let Ok(handle) = frame.window_handle() else { return };
    let RawWindowHandle::Win32(win) = handle.as_raw() else { return };
    let hwnd = HWND(win.hwnd.get() as *mut std::ffi::c_void);
    let v: i32 = on as i32;
    let _ = unsafe { DwmSetWindowAttribute(hwnd, DWMWA_CLOAK, &v as *const i32 as *const std::ffi::c_void, 4) };
    *last = Some(on);
}

/// Frames drawn hidden at the start of the opening (placed, sized and cut meanwhile), and after
/// it while the main window takes its size.
pub const HIDDEN_FRAMES: u32 = 4;

/// Windows' display language is French (the opening image in French, else in English);
/// GEAR_COMP_SPLASH_LANG=fr / en forces it (captures).
fn windows_in_french() -> bool {
    static FR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FR.get_or_init(|| match std::env::var("GEAR_COMP_SPLASH_LANG") {
        Ok(l) => l.starts_with("fr"),
        Err(_) => windows_in_french_now(),
    })
}
#[cfg(windows)]
fn windows_in_french_now() -> bool {
    // primary language of the user's interface language: LANG_FRENCH = 0x0C
    (unsafe { windows::Win32::Globalization::GetUserDefaultUILanguage() } & 0x3ff) == 0x0c
}
#[cfg(not(windows))]
fn windows_in_french_now() -> bool {
    crate::i18n::french()
}

/// `en` in the opening screen's language: its words follow its image, so Windows' language
/// (the designer, 17/11), not the interface's.
pub fn tr(en: &'static str) -> &'static str {
    if windows_in_french() {
        crate::i18n::french_of(en)
    } else {
        en
    }
}

pub struct Boot {
    tex: Option<egui::TextureHandle>,
    /// Step: 0 read the scene, 1 open the files, 2 reattach the Reads, 3 decode the
    /// layers of still images, 4 done.
    pub step: u32,
    pub graph_path: Option<PathBuf>,
    /// `graph_path` is a scene asked for at start (not where the scene of an image given at start
    /// would be saved, which is not there yet).
    pub scene_asked: bool,
    pub reads: Vec<String>,
    pub n_reads: usize,
    /// Sources whose layers are decoded during startup.
    pub preload: Vec<usize>,
    pub n_preload: usize,
    /// Bytes decoded in advance so far (budget: `App::preload_fits`).
    pub preloaded: u64,
    pub progress: f32,
    pub label: String,
    /// Window already sized according to the screen.
    pub placed: bool,
    /// Decoding in progress (separate thread: the splash screen stays alive).
    pub loader: Option<std::thread::JoinHandle<()>>,
    /// Startup start (the screen stays at least `MIN_SECS`).
    pub t0: std::time::Instant,
    /// The opening screen was shown (a start shorter than `show_after` never shows it, nor fades it).
    pub seen: bool,
    /// The fade's start, once the main window is ready.
    pub fade: Option<std::time::Instant>,
    /// Frames drawn so far (the first `HIDDEN_FRAMES` hidden).
    pub frames: u32,
}

impl Boot {
    pub fn new(graph_path: Option<PathBuf>, scene_asked: bool) -> Self {
        Boot {
            tex: None,
            step: 0,
            graph_path,
            scene_asked,
            reads: Vec::new(),
            n_reads: 0,
            preload: Vec::new(),
            n_preload: 0,
            preloaded: 0,
            progress: 0.0,
            label: tr("Starting…").into(),
            placed: false,
            loader: None,
            t0: std::time::Instant::now(),
            seen: false,
            fade: None,
            frames: 0,
        }
    }

    fn texture(&mut self, ctx: &egui::Context) -> &egui::TextureHandle {
        self.tex.get_or_insert_with(|| {
            let bytes = if windows_in_french() { SPLASH_FR } else { SPLASH_EN };
            let dec = png::Decoder::new(std::io::Cursor::new(bytes));
            let img = dec.read_info().ok().and_then(|mut r| {
                let mut buf = vec![0; r.output_buffer_size()?];
                let info = r.next_frame(&mut buf).ok()?;
                let rgba: Vec<u8> = match info.color_type {
                    png::ColorType::Rgb => buf[..info.buffer_size()].chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect(),
                    _ => buf[..info.buffer_size()].to_vec(),
                };
                Some(egui::ColorImage::from_rgba_unmultiplied([info.width as usize, info.height as usize], &rgba))
            });
            ctx.load_texture("adam-splash", img.unwrap_or_else(|| egui::ColorImage::new([4, 4], vec![GROUND; 16])), egui::TextureOptions::LINEAR)
        })
    }

    /// Draws the screen: the image fitted to the window on its ground, the loading bar and step
    /// under the name, the credits at the bottom; all fading out once `fade` has started.
    pub fn draw(&mut self, ui: &mut egui::Ui) {
        let rect = ui.max_rect();
        let tex = self.texture(ui.ctx()).id();
        let p = ui.painter();
        p.rect_filled(rect, 0.0, GROUND);
        let k = (rect.width() / SIZE[0]).min(rect.height() / SIZE[1]);
        let img = egui::Rect::from_center_size(rect.center(), egui::vec2(SIZE[0] * k, SIZE[1] * k));
        let a = self.fade.map_or(1.0, |f| 1.0 - (f.elapsed().as_secs_f32() / FADE_SECS).clamp(0.0, 1.0));
        p.image(tex, img, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), egui::Color32::WHITE.gamma_multiply(a));
        // positions in the window's points (800 × 300): the text column under "GEAR COMP"
        let at = |x: f32, y: f32| egui::pos2(img.min.x + x * k, img.min.y + y * k);
        let (x0, x1) = (313.5, 651.5);
        let bar = egui::Rect::from_min_max(at(x0, 223.0), at(x1, 225.0));
        // the real loading (held to the clock only when a test keeps the screen up)
        let shown = if min_secs() > 0.0 { self.progress.min(self.t0.elapsed().as_secs_f32() / min_secs()) } else { self.progress }.clamp(0.0, 1.0);
        let fill = egui::Rect::from_min_max(bar.min, egui::pos2(bar.min.x + bar.width() * shown, bar.max.y));
        let r = bar.height() * 0.5;
        p.rect_filled(bar, r, egui::Color32::from_white_alpha(28).gamma_multiply(a));
        p.rect_filled(fill, r, egui::Color32::from_rgb(0x30, 0xc9, 0xa6).gamma_multiply(a));
        let ink = egui::Color32::from_rgb(0xc8, 0xbf, 0xb3);
        // text kept readable: 10 and 8 points, not half of 12 and 10
        p.text(at(x0, 231.0), egui::Align2::LEFT_TOP, &self.label, egui::FontId::proportional(10.0 * k), ink.gamma_multiply(0.85 * a));
        // 7 points, a line every 10 (the designer, 17/11): each ends before x 740
        for (i, line) in CREDITS.iter().enumerate() {
            p.text(at(x0, 263.0 + i as f32 * 10.0), egui::Align2::LEFT_TOP, tr(line), egui::FontId::proportional(7.0 * k), ink.gamma_multiply(0.6 * a));
        }
    }
}

/// The credits shown at the bottom of the opening screen and in the About window (the full list
/// and licences: THIRD-PARTY-NOTICES.html, beside the program).
pub const CREDITS: [&str; 3] = [
    "Built with FFmpeg (LGPL 2.1), OpenColorIO, ACES 2.0, OpenUSD, Python, Mesa, egui, wgpu.",
    "Learned models: SAM 2.1 (Meta), TAPNext++ (Google DeepMind).",
    "Fonts: Inter, JetBrains Mono (OFL). Licences: THIRD-PARTY-NOTICES.html.",
];
