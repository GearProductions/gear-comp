//! Rendering on the processor, for machines without a graphics card (a CPU render farm, a
//! server, a virtual machine): lavapipe, Mesa's Vulkan driver that runs on the CPU. The engine's
//! shaders run there unchanged and give the same images as on a card (1e-6 mean difference
//! measured at 1080p), several times slower (1.3 s a 1080p frame on 20 cores against 0.17 s on a
//! high-end card; much more when other programs keep the processor busy).
//!
//! Where lavapipe comes from:
//! - Linux: the distribution's Mesa Vulkan drivers (`mesa-vulkan-drivers` on Debian, Ubuntu and
//!   Fedora, `vulkan-swrast` on Arch); the Vulkan loader finds it on its own.
//! - Windows: shipped in the install folder, `runtime/lavapipe/vulkan_lvp.dll` (Mesa's Windows
//!   build by mesa-dist-win, staged by `tools/setup_dev.ps1`). The Vulkan loader reads a relative
//!   path in a driver manifest from the working folder, so Gear Comp writes the manifest itself, with
//!   the DLL's absolute path, in its data folder, and adds it with `VK_ADD_DRIVER_FILES` before
//!   the first wgpu instance is made. The loader itself (`vulkan-1.dll`) comes with any graphics
//!   driver; a machine with none needs the Vulkan Runtime of LunarG.
//! - macOS: none.
//!
//! Microsoft's software device (WARP, "Microsoft Basic Render Driver", DX12) is present on every
//! Windows machine but is a last resort: Gear Comp's shaders did not finish a 1080p frame there in half
//! an hour. When it is all a machine offers, lavapipe is taken instead, WARP only without it.
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Longest wait for a processor device by default (`GEAR_COMP_GPU_TIMEOUT` still decides): a frame
/// that takes 0.2 s on a card takes 1 to 10 s here (more on a busy machine), a heavy 4K one minutes.
pub const CPU_TIMEOUT_S: f64 = 600.0;

/// What `--gpu` (or `GEAR_COMP_GPU` when no choice is given) names the processor with.
pub const CPU_NAME: &str = "cpu";

/// The processor is asked for: `gpu` is "cpu", or no choice is given and `GEAR_COMP_GPU=cpu`.
pub fn asked(gpu: Option<&str>) -> bool {
    let env = std::env::var("GEAR_COMP_GPU").ok();
    let choice = gpu.map(str::trim).filter(|g| !g.is_empty()).or(env.as_deref().map(str::trim));
    choice.is_some_and(|g| g.eq_ignore_ascii_case(CPU_NAME))
}

/// The device computes on the processor (lavapipe, WARP, SwiftShader…).
pub fn is_cpu(info: &wgpu::AdapterInfo) -> bool {
    info.device_type == wgpu::DeviceType::Cpu
}

/// Microsoft's software DX12 device, too slow for Gear Comp's shaders.
pub fn is_warp(info: &wgpu::AdapterInfo) -> bool {
    is_cpu(info) && info.backend == wgpu::Backend::Dx12
}

/// Features to ask the device for: on the processor, buffers the kernels use that can also be
/// mapped (the pool's memory is the machine's: the kernels computed in Rust, `native_cpu`, read and
/// write it in place instead of copying the tiles out and back).
pub fn device_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    let want = wgpu::Features::MAPPABLE_PRIMARY_BUFFERS;
    if is_cpu(&adapter.get_info()) && adapter.features().contains(want) {
        want
    } else {
        wgpu::Features::empty()
    }
}

/// Whether the engine computes kernels in Rust on this device (`native_cpu`): only on a processor
/// device whose buffers can be mapped while the kernels use them (`device_features`), unless
/// `GEAR_COMP_NATIVE=0`. Never on a graphics card: its pool and dispatches stay exactly as they were.
pub fn rust_kernels(info: &wgpu::AdapterInfo, features: wgpu::Features, native_env: Option<&str>) -> bool {
    is_cpu(info) && features.contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS) && native_env.is_none_or(|v| v.trim() != "0")
}

/// The processor device Gear Comp renders with: a Vulkan one (lavapipe).
pub fn is_usable_cpu(info: &wgpu::AdapterInfo) -> bool {
    is_cpu(info) && info.backend == wgpu::Backend::Vulkan
}

/// The lavapipe library shipped in the install folder (Windows; a Linux package may ship one
/// too): `GEAR_COMP_LAVAPIPE` (its folder), else `runtime/lavapipe` beside the exe or above it (the
/// tests and examples of a build sit in `deps/` and `examples/` under the staged folder).
pub fn bundled() -> Option<PathBuf> {
    let rel = format!("runtime/lavapipe/{}", library_name());
    if let Some(dir) = std::env::var_os("GEAR_COMP_LAVAPIPE").filter(|d| !d.is_empty()).map(PathBuf::from) {
        return Some(dir.join(library_name())).filter(|p| p.is_file());
    }
    crate::install::find(&rel).or_else(|| {
        let exe = std::env::current_exe().ok()?;
        exe.ancestors().skip(2).take(3).map(|a| a.join(&rel)).find(|p| p.is_file())
    })
}

fn library_name() -> &'static str {
    if cfg!(windows) {
        "vulkan_lvp.dll"
    } else if cfg!(target_os = "macos") {
        "libvulkan_lvp.dylib"
    } else {
        "libvulkan_lvp.so"
    }
}

/// Vulkan driver manifest naming `lib` by its absolute path. Forward slashes: the loader takes
/// them on Windows and they need no escaping.
pub fn manifest_text(lib: &Path) -> String {
    let path = lib.to_string_lossy().replace('\\', "/");
    serde_json::to_string_pretty(&serde_json::json!({
        "file_format_version": "1.0.1",
        "ICD": {"library_path": path, "api_version": "1.4.0"}
    }))
    .unwrap_or_default()
}

/// `file` holds `text`, written if it did not. Several renders may start at once on a machine that
/// has none yet: each writes a part file of its own, and one that cannot put it in place (another
/// has just done so, or is reading it) takes the file that is there.
fn write_manifest(file: &Path, text: &str) -> bool {
    static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let there = || std::fs::read_to_string(file).is_ok_and(|t| t == text);
    if there() {
        return true;
    }
    if let Some(dir) = file.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let part = file.with_extension(format!("part{}-{n}", std::process::id()));
    let placed = std::fs::write(&part, text).is_ok() && std::fs::rename(&part, file).is_ok();
    if !placed {
        let _ = std::fs::remove_file(&part);
    }
    placed || there()
}

/// Makes the shipped lavapipe visible to the Vulkan loader of this process (once): writes its
/// manifest in the data folder (named after the library's path) and adds it to
/// `VK_ADD_DRIVER_FILES`. Call it before the wgpu instance that should see it. None when no
/// lavapipe is shipped (on Linux the system's is seen anyway) or the manifest cannot be written.
pub fn register() -> Option<PathBuf> {
    static DONE: OnceLock<Option<PathBuf>> = OnceLock::new();
    DONE.get_or_init(|| {
        let lib = bundled()?;
        let lib = std::fs::canonicalize(&lib).map(strip_verbatim).unwrap_or(lib);
        // one manifest per library: two installs starting at once never point at each other's
        let dir = adam_core::platform::data_dir();
        let key = blake3::hash(lib.to_string_lossy().as_bytes()).to_hex();
        let file = dir.join(format!("lavapipe_icd_{}.json", &key[..12]));
        let text = manifest_text(&lib);
        if !write_manifest(&file, &text) {
            return None;
        }
        let sep = if cfg!(windows) { ";" } else { ":" };
        let value = match std::env::var("VK_ADD_DRIVER_FILES") {
            Ok(v) if !v.trim().is_empty() => format!("{v}{sep}{}", file.display()),
            _ => file.display().to_string(),
        };
        // before any wgpu instance, from the thread that makes it: nothing reads it meanwhile
        std::env::set_var("VK_ADD_DRIVER_FILES", value);
        adam_core::session_log::try_line("gpu", &format!("processor driver lavapipe added: {}", lib.display()));
        Some(file)
    })
    .clone()
}

/// `\\?\C:\…` (what canonicalize gives on Windows) back to `C:\…`, which the loader opens.
fn strip_verbatim(p: PathBuf) -> PathBuf {
    let s = p.to_string_lossy();
    match s.strip_prefix(r"\\?\") {
        Some(rest) if !rest.starts_with("UNC") => PathBuf::from(rest),
        _ => p,
    }
}

/// The processor device among `infos`: the first usable one (lavapipe).
pub fn pick(infos: &[wgpu::AdapterInfo]) -> Option<usize> {
    infos.iter().position(is_usable_cpu)
}

/// Why no processor device is there, and how to get one on this system.
pub fn missing_text() -> String {
    if cfg!(windows) {
        let loader = std::env::var_os("SystemRoot").map(|r| PathBuf::from(r).join("System32").join("vulkan-1.dll"));
        if loader.is_some_and(|l| !l.is_file()) {
            return "no Vulkan loader on this machine (vulkan-1.dll comes with any graphics driver): install the Vulkan Runtime of LunarG, then render with --gpu cpu again".into();
        }
        if bundled().is_none() {
            return "lavapipe is missing from the install folder (runtime\\lavapipe\\vulkan_lvp.dll): reinstall Gear Comp, or run tools\\setup_dev.ps1 for a build".into();
        }
        "lavapipe (runtime\\lavapipe) did not start on this machine. In a program run as administrator, Vulkan leaves it out: run Gear Comp as a normal user".into()
    } else if cfg!(target_os = "macos") {
        "no processor renderer on macOS".into()
    } else {
        "lavapipe is not installed: install the Mesa Vulkan drivers (mesa-vulkan-drivers on Debian, Ubuntu and Fedora, vulkan-swrast on Arch)".into()
    }
}

/// Default tile pool on a processor device: the pool lives in the machine's memory there, so at
/// most a quarter of it (and at least 512 MB), whatever a card would have been given.
pub fn default_pool_mb(want_mb: u64) -> u64 {
    match adam_core::platform::total_ram() {
        Some(ram) => want_mb.min((ram / 4 / (1024 * 1024)).max(512)),
        None => want_mb,
    }
}

/// Largest tile pool on a processor device, even when asked for more: half the memory.
pub fn max_pool_bytes() -> Option<u64> {
    adam_core::platform::total_ram().map(|ram| (ram / 2).max(512 * 1024 * 1024))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(device_type: wgpu::DeviceType, backend: wgpu::Backend) -> wgpu::AdapterInfo {
        wgpu::AdapterInfo::new(device_type, backend)
    }

    #[test]
    fn warp_is_never_the_processor_device() {
        use wgpu::{Backend, DeviceType};
        let warp = info(DeviceType::Cpu, Backend::Dx12);
        let lvp = info(DeviceType::Cpu, Backend::Vulkan);
        let card = info(DeviceType::DiscreteGpu, Backend::Vulkan);
        assert!(is_warp(&warp) && !is_usable_cpu(&warp));
        assert!(is_usable_cpu(&lvp) && !is_warp(&lvp));
        assert_eq!(pick(&[card.clone(), warp.clone(), lvp.clone()]), Some(2));
        assert_eq!(pick(&[card, warp]), None);
    }

    /// Renders starting at once where no manifest is yet: every one of them has it (they shared one
    /// part file, and those whose part another had moved went without the processor renderer).
    #[test]
    fn manifest_written_by_many_at_once() {
        let dir = std::env::temp_dir().join(format!("adam_lavapipe_manifest_{}", std::process::id()));
        for round in 0..20 {
            let _ = std::fs::remove_dir_all(&dir);
            let file = dir.join("icd.json");
            let text = manifest_text(Path::new("/opt/adam/libvulkan_lvp.so"));
            let start = std::sync::Barrier::new(16);
            let had = std::thread::scope(|s| {
                let all: Vec<_> = (0..16)
                    .map(|_| {
                        s.spawn(|| {
                            start.wait();
                            write_manifest(&file, &text)
                        })
                    })
                    .collect();
                all.into_iter().map(|h| h.join().unwrap()).filter(|ok| *ok).count()
            });
            assert_eq!(had, 16, "round {round}");
            assert_eq!(std::fs::read_to_string(&file).unwrap(), text);
            assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "a part file was left");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn manifest_names_the_library_by_its_absolute_path() {
        let t = manifest_text(Path::new(r"C:\Users\a b\AppData\Local\Programs\GearComp\runtime\lavapipe\vulkan_lvp.dll"));
        let v: serde_json::Value = serde_json::from_str(&t).unwrap();
        assert_eq!(v["ICD"]["library_path"], "C:/Users/a b/AppData/Local/Programs/GearComp/runtime/lavapipe/vulkan_lvp.dll");
        assert_eq!(v["file_format_version"], "1.0.1");
        assert_eq!(strip_verbatim(PathBuf::from(r"\\?\C:\x\y.dll")), PathBuf::from(r"C:\x\y.dll"));
        assert_eq!(strip_verbatim(PathBuf::from(r"\\?\UNC\srv\s\y.dll")), PathBuf::from(r"\\?\UNC\srv\s\y.dll"));
    }

    #[test]
    fn a_graphics_card_never_gets_the_rust_kernels() {
        use wgpu::{Backend, DeviceType, Features};
        let all = Features::all();
        for t in [DeviceType::DiscreteGpu, DeviceType::IntegratedGpu, DeviceType::VirtualGpu, DeviceType::Other] {
            for b in [Backend::Vulkan, Backend::Dx12, Backend::Metal, Backend::Gl] {
                assert!(!rust_kernels(&info(t, b), all, None), "{t:?} {b:?}");
            }
        }
        let lvp = info(DeviceType::Cpu, Backend::Vulkan);
        assert!(rust_kernels(&lvp, Features::MAPPABLE_PRIMARY_BUFFERS, None));
        assert!(rust_kernels(&lvp, Features::MAPPABLE_PRIMARY_BUFFERS, Some("1")));
        assert!(!rust_kernels(&lvp, Features::MAPPABLE_PRIMARY_BUFFERS, Some("0")));
        assert!(!rust_kernels(&lvp, Features::empty(), None));
    }

    #[test]
    fn the_processor_is_asked_by_name() {
        assert!(asked(Some("cpu")) && asked(Some(" CPU ")));
        assert!(!asked(Some("rtx")) && !asked(Some("0")));
    }

    #[test]
    fn the_pool_stays_within_the_memory() {
        let Some(ram) = adam_core::platform::total_ram() else { return };
        let quarter = ram / 4 / (1024 * 1024);
        assert_eq!(default_pool_mb(u64::MAX), quarter.max(512));
        assert_eq!(default_pool_mb(100), 100);
        assert!(max_pool_bytes().unwrap() >= ram / 2);
    }
}
