//! Windows presentation for Gear Comp's processor renderer. The bundled
//! lavapipe renders an image correctly but can fail its first
//! `vkQueuePresentKHR` with `ERROR_MEMORY_MAP_FAILED`. Use the same approach
//! as Gear Render on affected drivers. Draw the frame into a texture
//! and let the window system put the finished pixels on screen.
use core::time::Duration;
use std::borrow::Cow;
use std::sync::mpsc;
use windows_sys::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, DIB_RGB_COLORS, GetClipBox, GetDC, NULLREGION, ReleaseDC,
    SetDIBitsToDevice,
};
use winit::raw_window_handle::{HasWindowHandle as _, RawWindowHandle};
use winit::window::Window;

fn needs_readback(
    backend: wgpu::Backend,
    kind: wgpu::DeviceType,
    name: &str,
    driver: &str,
    format: wgpu::TextureFormat,
) -> bool {
    backend == wgpu::Backend::Vulkan
        && kind == wgpu::DeviceType::Cpu
        && (name.starts_with("llvmpipe") || driver.eq_ignore_ascii_case("llvmpipe"))
        && matches!(format, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm)
}

struct Transfer {
    buffer: wgpu::Buffer,
    ready: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

pub(super) struct Target {
    pub(super) texture: wgpu::Texture,
    row: u32,
    readback: Option<wgpu::Buffer>,
    pending: Option<Transfer>,
}

impl Target {
    pub(super) fn for_window(
        adapter: &wgpu::Adapter,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Option<Self> {
        let info = adapter.get_info();
        if !needs_readback(info.backend, info.device_type, &info.name, &info.driver, format) {
            return None;
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("window on processor"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let row = wgpu::util::align_to(width * 4, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        Some(Self { texture, row, readback: None, pending: None })
    }

    pub(super) fn copy(&mut self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder) {
        if self.pending.is_some() {
            return;
        }
        let extent = self.texture.size();
        let size = u64::from(self.row) * u64::from(extent.height);
        let buffer = self.readback.get_or_insert_with(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("window pixels on processor"),
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
        encoder.copy_texture_to_buffer(
            self.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.row),
                    rows_per_image: None,
                },
            },
            extent,
        );
    }

    pub(super) fn present(
        &mut self,
        window: &Window,
        device: &wgpu::Device,
        submitted: wgpu::SubmissionIndex,
    ) -> bool {
        let delayed = self.pending.is_some();
        let transfer = if let Some(transfer) = self.pending.take() {
            let _ = device.poll(wgpu::PollType::Poll);
            transfer
        } else {
            let Some(buffer) = self.readback.take() else { return false };
            let (tx, rx) = mpsc::channel();
            buffer.slice(..).map_async(wgpu::MapMode::Read, move |status| {
                let _ = tx.send(status);
            });
            // Keep the window responsive when a render shares the processor.
            // If the pixels are late the next repaint checks this same transfer.
            let _ = device.poll(wgpu::PollType::Wait {
                submission_index: Some(submitted),
                timeout: Some(Duration::from_millis(100)),
            });
            Transfer { buffer, ready: rx }
        };
        match transfer.ready.try_recv() {
            Ok(Ok(())) => {}
            Err(mpsc::TryRecvError::Empty) => {
                self.pending = Some(transfer);
                return false;
            }
            other => {
                log::warn!("Processor window readback failed: {other:?}");
                return false;
            }
        }
        let buffer = transfer.buffer;
        let shown = match buffer.slice(..).get_mapped_range() {
            Ok(view) => {
                let bgra = blue_first(&view, self.texture.format());
                paint(window, self.texture.width(), self.texture.height(), self.row, &bgra)
            }
            Err(err) => {
                log::warn!("Cannot read processor window: {err}");
                false
            }
        };
        buffer.unmap();
        self.readback = Some(buffer);
        // After showing an earlier frame ask for another repaint. That brings
        // the latest scene to the window even when the user has stopped editing.
        shown && !delayed
    }
}

fn blue_first(bytes: &[u8], format: wgpu::TextureFormat) -> Cow<'_, [u8]> {
    if format == wgpu::TextureFormat::Rgba8Unorm {
        let mut data = bytes.to_vec();
        for pixel in data.as_chunks_mut::<4>().0 {
            pixel.swap(0, 2);
        }
        Cow::Owned(data)
    } else {
        Cow::Borrowed(bytes)
    }
}

// GDI accepts wider source rows. Describe the padded stride as bitmap width,
// then draw just the visible columns. The negative height puts the top row first.
fn header(width: u32, height: u32, row: u32, available: usize) -> Option<BITMAPINFOHEADER> {
    if width == 0
        || height == 0
        || !row.is_multiple_of(4)
        || width > row / 4
        || (row as usize).checked_mul(height as usize)? > available
    {
        return None;
    }
    Some(BITMAPINFOHEADER {
        biSize: size_of::<BITMAPINFOHEADER>() as u32,
        biWidth: (row / 4) as i32,
        biHeight: -i32::try_from(height).ok()?,
        biPlanes: 1,
        biBitCount: 32,
        biCompression: BI_RGB,
        ..Default::default()
    })
}

/// # Safety
///
/// The caller must own a live device context for the duration of this call.
unsafe fn copy_pixels(
    dc: windows_sys::Win32::Graphics::Gdi::HDC,
    width: u32,
    height: u32,
    row: u32,
    bgra: &[u8],
) -> bool {
    let Some(bmi_header) = header(width, height, row, bgra.len()) else { return false };
    let info = BITMAPINFO { bmiHeader: bmi_header, ..Default::default() };
    // SAFETY: the checked header covers at most bgra.len() bytes. Both
    // arguments remain live throughout the call. A covered window may
    // consume zero scan lines without error.
    let lines = unsafe {
        SetDIBitsToDevice(
            dc,
            0,
            0,
            width,
            height,
            0,
            0,
            0,
            height,
            bgra.as_ptr().cast(),
            &info,
            DIB_RGB_COLORS,
        )
    };
    if lines != 0 {
        return lines > 0;
    }
    let mut clip = windows_sys::Win32::Foundation::RECT::default();
    // SAFETY: dc is still live. The call writes one rectangle into clip.
    unsafe { GetClipBox(dc, &mut clip) == NULLREGION }
}

fn paint(window: &Window, width: u32, height: u32, row: u32, bgra: &[u8]) -> bool {
    let Ok(handle) = window.window_handle() else { return false };
    let RawWindowHandle::Win32(handle) = handle.as_raw() else { return false };
    let hwnd = handle.hwnd.get() as *mut _;
    // SAFETY: the live winit window supplies its own handle. Its DC is
    // released here on the same thread.
    unsafe {
        let dc = GetDC(hwnd);
        if dc.is_null() {
            return false;
        }
        let shown = copy_pixels(dc, width, height, row, bgra);
        ReleaseDC(hwnd, dc);
        shown
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::{Backend, DeviceType, TextureFormat};

    #[test]
    fn only_the_windows_processor_driver() {
        let chosen = |backend, kind, name| {
            needs_readback(backend, kind, name, "", TextureFormat::Bgra8Unorm)
        };
        assert!(chosen(Backend::Vulkan, DeviceType::Cpu, "llvmpipe (LLVM)"));
        assert!(!chosen(Backend::Vulkan, DeviceType::DiscreteGpu, "llvmpipe"));
        assert!(!chosen(Backend::Dx12, DeviceType::Cpu, "Microsoft Basic Render Driver"));
        assert!(!chosen(Backend::Vulkan, DeviceType::Cpu, "another driver"));
        assert!(needs_readback(
            Backend::Vulkan,
            DeviceType::Cpu,
            "Mesa",
            "llvmpipe",
            TextureFormat::Rgba8Unorm
        ));
        assert!(!needs_readback(
            Backend::Vulkan,
            DeviceType::Cpu,
            "Mesa",
            "llvmpipe",
            TextureFormat::Rgba16Float
        ));
    }

    #[test]
    fn readback_padding_and_orientation() {
        let info = header(641, 3, 2816, 8448).unwrap();
        assert_eq!((info.biWidth, info.biHeight, info.biBitCount), (704, -3, 32));
        assert!(header(641, 3, 2816, 8447).is_none());
        assert!(header(641, 3, 2560, 9000).is_none());
        assert!(header(641, 3, 2815, 9000).is_none());
        assert!(header(641, 0, 2816, 0).is_none());
        assert!(header(1, u32::MAX, 4, usize::MAX).is_none());
    }

    #[test]
    fn gdi_displays_the_visible_columns_in_row_order() {
        use core::ptr::null_mut;
        use windows_sys::Win32::Graphics::Gdi::{
            CreateCompatibleDC, CreateDIBSection, CreateRectRgn, DeleteDC, DeleteObject, GetPixel,
            SelectClipRgn, SelectObject,
        };

        // A 3 x 2 frame. The first row ends in red and the second row
        // starts in blue. The unused part of each source row is green.
        let mut pixels = [0; 512];
        for p in pixels.as_chunks_mut::<4>().0 {
            p.copy_from_slice(&[0, 255, 0, 255]);
        }
        pixels[8..12].copy_from_slice(&[0, 0, 255, 255]);
        pixels[256..260].copy_from_slice(&[255, 0, 0, 255]);
        let info = BITMAPINFO { bmiHeader: header(3, 2, 12, 24).unwrap(), ..Default::default() };
        // SAFETY: this test owns a memory DC and a 32-bit bitmap. Restore
        // the previous selection before releasing the two test objects.
        let (drawn, top, bottom) = unsafe {
            let dc = CreateCompatibleDC(null_mut());
            assert!(!dc.is_null());
            let mut bits = null_mut();
            let bmp = CreateDIBSection(dc, &info, DIB_RGB_COLORS, &mut bits, null_mut(), 0);
            assert!(!bmp.is_null());
            let old = SelectObject(dc, bmp);
            assert!(!old.is_null());
            let result =
                (copy_pixels(dc, 3, 2, 256, &pixels), GetPixel(dc, 2, 0), GetPixel(dc, 0, 1));
            let empty = CreateRectRgn(0, 0, 0, 0);
            assert!(!empty.is_null());
            SelectClipRgn(dc, empty);
            DeleteObject(empty);
            let mut clip = windows_sys::Win32::Foundation::RECT::default();
            assert_eq!(GetClipBox(dc, &mut clip), NULLREGION);
            assert!(copy_pixels(dc, 3, 2, 256, &pixels));
            SelectClipRgn(dc, null_mut());
            pixels[8..12].copy_from_slice(&[0, 255, 0, 255]);
            assert!(copy_pixels(dc, 3, 2, 256, &pixels));
            assert_eq!(GetPixel(dc, 2, 0), 0x00ff00);
            SelectObject(dc, old);
            DeleteObject(bmp);
            DeleteDC(dc);
            result
        };
        assert!(drawn);
        assert_eq!((top, bottom), (0x0000ff, 0xff0000));
    }

    #[test]
    fn channel_order_and_alpha() {
        let rgba = [1, 2, 3, 4, 5, 6, 7, 8];
        let bgra = blue_first(&rgba, TextureFormat::Rgba8Unorm);
        assert_eq!(bgra.as_ref(), [3, 2, 1, 4, 7, 6, 5, 8]);
        assert!(matches!(blue_first(&rgba, TextureFormat::Bgra8Unorm), Cow::Borrowed(_)));
    }
}
