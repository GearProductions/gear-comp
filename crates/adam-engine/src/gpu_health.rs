//! The graphics card's health: the errors wgpu reports outside an error scope and the loss of
//! the device (a driver reset, Windows' TDR after about 2 s of one GPU job, an eGPU unplugged),
//! kept where the engine, the window and the farm read them. wgpu's default for both is a
//! panic, which ended Gear Comp; here an error is recorded and a lost device stops the engine
//! cleanly (`Engine::gpu_lost`), so the window can save the scene and the farm retry the frame.
//!
//! Waits for the card go through `Engine::wait_gpu`: a timeout (`GEAR_COMP_GPU_TIMEOUT`, 60 s), and
//! wgpu's own panic when the wait finds the device lost is caught there.

use crate::Engine;
use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

/// Errors kept, oldest dropped: enough to report them, bounded when a broken dispatch repeats
/// every frame.
const KEEP_ERRORS: usize = 64;
/// Errors written to the session log and stderr (the following ones are only counted).
const LOG_ERRORS: u64 = 20;

/// Longest wait for the card: `GEAR_COMP_GPU_TIMEOUT` seconds, 60 by default. A wait past it is an
/// error (a GPU job far too long, or a hung driver), never an endless hang.
pub fn wait_timeout() -> Duration {
    wait_timeout_for(false)
}

/// The same for a device that computes on the processor (`soft_gpu`): 600 s by default, a frame
/// there takes several times as long as on a card, and far longer on a busy machine.
pub fn wait_timeout_for(on_cpu: bool) -> Duration {
    let default = if on_cpu { crate::soft_gpu::CPU_TIMEOUT_S } else { 60.0 };
    let s = std::env::var("GEAR_COMP_GPU_TIMEOUT").ok().and_then(|v| v.trim().parse::<f64>().ok()).filter(|s| *s > 0.0).unwrap_or(default);
    Duration::from_secs_f64(s)
}

/// What the device's callbacks recorded. Shared with wgpu (its callbacks run on whatever thread
/// meets the error); holds no GPU object, so no reference cycle with the device.
#[derive(Default)]
pub struct GpuHealth {
    /// The device computes on the processor: longer waits (`wait_timeout_for`).
    on_cpu: AtomicBool,
    /// Publish the first loss and its explanation together. A capture can quit as soon as
    /// another thread sees the loss, even while the callback is still writing its log.
    loss: OnceLock<String>,
    /// Errors recorded since the engine started (the index of the next one).
    count: AtomicU64,
    errors: Mutex<VecDeque<(u64, String)>>,
}

impl GpuHealth {
    pub fn record_error(&self, msg: String) {
        let k = self.count.fetch_add(1, Ordering::SeqCst);
        if k < LOG_ERRORS {
            eprintln!("GPU error: {msg}");
            adam_core::session_log::try_line("gpu", &format!("error: {msg}"));
        }
        if let Ok(mut v) = self.errors.lock() {
            v.push_back((k, msg));
            while v.len() > KEEP_ERRORS {
                v.pop_front();
            }
        }
    }

    /// The device is lost (only the first reason is kept).
    pub fn mark_lost(&self, reason: String) {
        if self.loss.set(reason.clone()).is_err() {
            return;
        }
        eprintln!("GPU device lost: {reason}");
        adam_core::session_log::try_line("gpu", &format!("device lost: {reason}"));
    }

    pub fn is_lost(&self) -> bool {
        self.loss.get().is_some()
    }

    pub fn lost_reason(&self) -> Option<String> {
        self.loss.get().cloned()
    }

    pub fn error_count(&self) -> u64 {
        self.count.load(Ordering::SeqCst)
    }

    /// Errors recorded from index `mark` on (those still kept).
    pub fn errors_since(&self, mark: u64) -> Vec<String> {
        self.errors.lock().map(|v| v.iter().filter(|(k, _)| *k >= mark).map(|(_, m)| m.clone()).collect()).unwrap_or_default()
    }
}

/// Text of a lost device, the start every tool and render error shares ("GPU device lost: …").
pub fn lost_text(reason: &str) -> String {
    format!("GPU device lost: {reason}")
}

/// Handlers on the device: errors recorded instead of wgpu's panic, loss marked.
pub(crate) fn install(device: &wgpu::Device) -> Arc<GpuHealth> {
    install_panic_filter();
    let h = Arc::new(GpuHealth::default());
    h.on_cpu.store(crate::soft_gpu::is_cpu(&device.adapter_info()), Ordering::Relaxed);
    let he = h.clone();
    device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| he.record_error(e.to_string().trim().to_string())));
    let hl = h.clone();
    device.set_device_lost_callback(move |why, msg| {
        let reason = match (why, msg.trim()) {
            (wgpu::DeviceLostReason::Destroyed, "") => "the device was destroyed".to_string(),
            (wgpu::DeviceLostReason::Destroyed, m) => format!("the device was destroyed ({m})"),
            (_, "") => "the graphics card was reset or stopped answering (driver reset, TDR)".to_string(),
            (_, m) => m.to_string(),
        };
        hl.mark_lost(reason);
    });
    h
}

thread_local! {
    /// A guarded GPU call is running on this thread: its panic is expected (wgpu panics in
    /// `Device::poll` when the wait finds the device lost) and is not a crash.
    static GUARD: Cell<bool> = const { Cell::new(false) };
}

/// A guarded GPU call is running on this thread (a panic hook skips the crash report).
pub fn guard_active() -> bool {
    GUARD.with(Cell::get)
}

/// Runs `f`, a panic inside it returned as an error (its message).
pub(crate) fn guarded<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    let was = GUARD.with(|g| g.replace(true));
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    GUARD.with(|g| g.set(was));
    r.map_err(|p| {
        p.downcast_ref::<String>()
            .cloned()
            .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_else(|| "panic in the graphics driver layer".into())
    })
}

/// The panic hook in place (Gear Comp's crash report, the default one) skips guarded panics: they are
/// recorded as a lost device, not reported as a crash.
fn install_panic_filter() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if !guard_active() {
                prev(info);
            }
        }));
    });
}

/// `GEAR_COMP_TEST_DEVICE_LOSS=once`: the first engine of the process loses its device at its first
/// frame; `always`: every engine does (farm retry tests). Other values are the window's.
fn test_loss_armed() -> bool {
    static USED: AtomicBool = AtomicBool::new(false);
    match std::env::var("GEAR_COMP_TEST_DEVICE_LOSS").ok().as_deref().map(str::trim) {
        Some("always") => true,
        Some("once") => !USED.swap(true, Ordering::SeqCst),
        _ => false,
    }
}

pub(crate) fn armed_at_start() -> bool {
    test_loss_armed()
}

impl Engine {
    /// The graphics device is lost: nothing more is computed (results are black) until a new
    /// engine is made (the farm) or Gear Comp restarts (the window). A long GPU computation (a Kernel
    /// node) can check it between its dispatches.
    pub fn gpu_lost(&self) -> bool {
        self.gpu.is_lost()
    }

    /// Why the device was lost (None while it works).
    pub fn gpu_lost_reason(&self) -> Option<String> {
        self.gpu.lost_reason()
    }

    /// The device's health, for a watcher on another thread.
    pub fn gpu_health(&self) -> Arc<GpuHealth> {
        self.gpu.clone()
    }

    /// What the device actually runs on, even after it was lost. A processor request can
    /// fall back to a card when the processor driver is missing.
    pub fn on_processor(&self) -> bool {
        self.gpu.on_cpu.load(Ordering::Relaxed)
    }

    /// Position in the GPU error record: `gpu_failure_since` tells what happened after it.
    pub fn gpu_mark(&self) -> u64 {
        self.gpu.error_count()
    }

    /// The device lost, or GPU errors recorded since `mark`: the message a frame, a render or a
    /// tool fails with. None: the card worked.
    pub fn gpu_failure_since(&self, mark: u64) -> Option<String> {
        if let Some(r) = self.gpu.lost_reason() {
            return Some(lost_text(&r));
        }
        let n = self.gpu.error_count().saturating_sub(mark);
        if n == 0 {
            return None;
        }
        let errs = self.gpu.errors_since(mark);
        let first = errs.first().cloned().unwrap_or_else(|| "(not kept)".into());
        Some(if n == 1 { format!("GPU error: {first}") } else { format!("{n} GPU errors, the first: {first}") })
    }

    /// The last GPU errors recorded (at most 64).
    pub fn gpu_errors(&self) -> Vec<String> {
        self.gpu.errors_since(0)
    }

    /// For a window: the work sent finished before the next image of the window is asked for. On
    /// Windows the Vulkan swapchain waits for the image's acquire fence for at most 1 s.
    /// Our vendored wgpu-hal treats a timeout as a skipped frame. Waiting here also avoids
    /// those skips after heavy frames computed in bands at full resolution.
    pub fn finish_work(&self) -> Result<(), String> {
        self.wait_gpu()
    }

    /// Waits for the card to finish the work sent (bounded by `wait_timeout`). A lost device or
    /// a timeout is an error, never a panic or a hang.
    pub(crate) fn wait_gpu(&self) -> Result<(), String> {
        if let Some(r) = self.gpu.lost_reason() {
            return Err(lost_text(&r));
        }
        let t = wait_timeout_for(self.on_processor());
        match guarded(|| self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(t) })) {
            Ok(Ok(_)) => {}
            Ok(Err(wgpu::PollError::Timeout)) => {
                let m = format!("the graphics card did not finish its work within {:.0} s (a GPU job far too long, or a hung driver; GEAR_COMP_GPU_TIMEOUT sets the limit)", t.as_secs_f64());
                self.gpu.record_error(m.clone());
                return Err(format!("GPU error: {m}"));
            }
            Ok(Err(e)) => {
                self.gpu.record_error(e.to_string());
                return Err(format!("GPU error: {e}"));
            }
            // wgpu panics when the wait meets a lost device; the lost callback ran before
            Err(p) => self.gpu.mark_lost(p.trim().to_string()),
        }
        match self.gpu.lost_reason() {
            Some(r) => Err(lost_text(&r)),
            None => Ok(()),
        }
    }

    /// Lets the card report finished work, without waiting (mapping callbacks).
    pub(crate) fn poll_gpu(&self) {
        if self.gpu.is_lost() {
            return;
        }
        if let Err(p) = guarded(|| self.device.poll(wgpu::PollType::Poll)) {
            self.gpu.mark_lost(p.trim().to_string());
        }
    }

    /// Test hook: the device destroyed as a driver reset would lose it (`Device::destroy`, which
    /// runs the lost callback). Every later GPU call fails, nothing panics.
    pub fn simulate_device_loss(&mut self) {
        self.gpu.mark_lost("the device was destroyed (simulated GPU reset, test)".into());
        self.device.destroy();
        let _ = guarded(|| self.device.poll(wgpu::PollType::Poll));
    }

    /// Test hook for the window: the engine behaves as with a lost device (tools and renders
    /// refused, the window's message), the device itself left working so the window still draws.
    pub fn mark_gpu_lost_for_test(&self, reason: &str) {
        self.gpu.mark_lost(reason.to_string());
    }

    /// `GEAR_COMP_TEST_DEVICE_LOSS` (once / always): this engine's device lost at its first frame.
    pub(crate) fn test_device_loss_hook(&mut self) {
        if std::mem::take(&mut self.test_loss_armed) {
            self.simulate_device_loss();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Errors are counted and kept from a mark; a lost device keeps its first reason.
    #[test]
    fn record_and_lost() {
        let h = GpuHealth::default();
        h.record_error("a".into());
        let mark = h.error_count();
        h.record_error("b".into());
        h.record_error("c".into());
        assert_eq!(h.errors_since(mark), vec!["b".to_string(), "c".to_string()]);
        for k in 0..100 {
            h.record_error(format!("e{k}"));
        }
        assert_eq!(h.errors_since(0).len(), KEEP_ERRORS);
        assert_eq!(h.error_count(), 103);
        assert!(h.lost_reason().is_none());
        h.mark_lost("first".into());
        h.mark_lost("second".into());
        assert_eq!(h.lost_reason().as_deref(), Some("first"));
    }

    /// A panic inside a guarded call comes back as an error, without the crash report.
    #[test]
    fn guarded_panic() {
        install_panic_filter();
        let r: Result<(), String> = guarded(|| panic!("Error in Device::poll: lost"));
        assert_eq!(r.unwrap_err(), "Error in Device::poll: lost");
        assert!(!guard_active());
        assert_eq!(guarded(|| 3), Ok(3));
    }
}
