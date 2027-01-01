//! Windows can replace the small icon when the window decorations change.
//! Keep the title bar legible with a charcoal tile on light bars and a transparent mark on dark ones.

#[cfg(windows)]
pub fn set(frame: &eframe::Frame, light_bar: bool) {
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};
    use std::sync::atomic::{AtomicIsize, Ordering};
    #[link(name = "user32")]
    unsafe extern "system" {
        fn CreateIconFromResourceEx(bits: *const u8, size: u32, icon: i32, ver: u32, cx: i32, cy: i32, flags: u32) -> isize;
        fn SendMessageW(hwnd: isize, msg: u32, wparam: usize, lparam: isize) -> isize;
    }
    const WM_GETICON: u32 = 0x007F;
    const WM_SETICON: u32 = 0x0080;
    const ICON_SMALL: usize = 0;
    // the mark for a dark title bar, for a light one
    static ICONS: [AtomicIsize; 2] = [AtomicIsize::new(0), AtomicIsize::new(0)];
    const PNGS: [&[u8]; 2] = [include_bytes!("../assets/mark.png"), include_bytes!("../assets/mark_dark.png")];
    let (slot, png) = (&ICONS[light_bar as usize], PNGS[light_bar as usize]);
    let Ok(handle) = frame.window_handle() else { return };
    let RawWindowHandle::Win32(win) = handle.as_raw() else { return };
    let hwnd = win.hwnd.get();
    let mut icon = slot.load(Ordering::Relaxed);
    if icon == 0 {
        // a PNG is a valid icon image for Windows (Vista and later): no decoding here
        icon = unsafe { CreateIconFromResourceEx(png.as_ptr(), png.len() as u32, 1, 0x0003_0000, 0, 0, 0) };
        if icon == 0 {
            return;
        }
        slot.store(icon, Ordering::Relaxed);
    }
    if unsafe { SendMessageW(hwnd, WM_GETICON, ICON_SMALL, 0) } != icon {
        unsafe { SendMessageW(hwnd, WM_SETICON, ICON_SMALL, icon) };
    }
}

#[cfg(not(windows))]
pub fn set(_frame: &eframe::Frame, _light_bar: bool) {}
