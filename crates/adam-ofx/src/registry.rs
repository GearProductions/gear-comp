//! The plug-ins this computer has, for whoever renders them: the window sets the list once its
//! scan is done; a program that never scanned (a command-line render) scans on first need.

use crate::desc::PluginDesc;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};

static PLUGINS: RwLock<Option<Arc<Vec<PluginDesc>>>> = RwLock::new(None);
static SCANNING: AtomicBool = AtomicBool::new(false);

/// Plug-ins that no scan finds: the nodes an add-on's program renders.
static ADDED: Mutex<Vec<PluginDesc>> = Mutex::new(Vec::new());

/// Adds plug-ins to every list set from now on. Before the first scan.
pub fn add(plugins: Vec<PluginDesc>) {
    ADDED.lock().unwrap_or_else(|p| p.into_inner()).extend(plugins);
}

/// The plug-ins added so far: known without a scan.
pub fn added() -> Arc<Vec<PluginDesc>> {
    Arc::new(ADDED.lock().unwrap_or_else(|p| p.into_inner()).clone())
}

/// Sets the plug-ins found.
pub fn set(mut plugins: Arc<Vec<PluginDesc>>) {
    let added = ADDED.lock().unwrap_or_else(|p| p.into_inner());
    if !added.is_empty() {
        Arc::make_mut(&mut plugins).extend(added.iter().cloned());
    }
    drop(added);
    *PLUGINS.write().unwrap_or_else(|p| p.into_inner()) = Some(plugins);
    SCANNING.store(false, Ordering::Release);
}

/// A scan has started and will `set` its result: renders wait for it rather than scan again.
pub fn mark_scanning() {
    SCANNING.store(true, Ordering::Release);
}

/// Whether a scan started by `mark_scanning` is still running.
pub fn scanning() -> bool {
    SCANNING.load(Ordering::Acquire) && get().is_none()
}

/// The plug-ins found, None before any scan.
pub fn get() -> Option<Arc<Vec<PluginDesc>>> {
    PLUGINS.read().unwrap_or_else(|p| p.into_inner()).clone()
}

/// The plug-ins, scanned now when no scan ran yet (the cache file `cache`, the host beside the
/// running program). One scan at a time.
pub fn get_or_scan(cache: Option<PathBuf>) -> Arc<Vec<PluginDesc>> {
    if let Some(p) = get() {
        return p;
    }
    static SCANNING: Mutex<()> = Mutex::new(());
    let _one = SCANNING.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(p) = get() {
        return p;
    }
    let Some(dir) = std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.to_path_buf())) else { return Arc::default() };
    let r = crate::scan::scan(&crate::scan::ScanOptions::standard(&dir, cache));
    set(Arc::new(r.plugins));
    get().unwrap_or_default()
}

/// The plug-in `id`: the same major version first, else the newest.
pub fn find(plugins: &[PluginDesc], id: &str, major: u32) -> Option<PluginDesc> {
    plugins.iter().filter(|p| p.id == id).max_by_key(|p| ((p.version_major == major) as u8, p.version_major, p.version_minor)).cloned()
}
