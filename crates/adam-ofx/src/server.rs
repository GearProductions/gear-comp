//! `gear-comp-ofx-host --serve <binary>`: the long-lived process that renders the plug-ins of one
//! binary for the application (see `proto` for what they say, `client` for the other side).

use crate::ffi::*;
use crate::host::{bundle_of, cstr, load_library, Anim, Host};
use crate::instance::{pval_of, Frame, Instance, ParamSet, PluginRt, Setup};
use crate::proto::{Reply, Request, MARK};
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::Path;

/// The full name of a context from its short one.
fn context_name(short: &str) -> String {
    if short.starts_with("OfxImageEffectContext") {
        short.to_string()
    } else {
        format!("OfxImageEffectContext{short}")
    }
}

fn send(out: &mut impl Write, r: &Reply) -> bool {
    let line = format!("{MARK}{}\n", serde_json::to_string(r).unwrap_or_else(|_| "{}".into()));
    // one write for the whole line: a plug-in printing meanwhile does not cut it
    out.write_all(line.as_bytes()).and_then(|_| out.flush()).is_ok()
}

/// The file shared with the application, mapped.
struct Shared {
    path: String,
    map: memmap2::MmapMut,
}

/// Serves requests on standard input until it closes or `quit`; returns the exit code.
pub fn serve(binary: &Path) -> i32 {
    let mut out = std::io::stdout();
    // SAFETY: this process exists to run plug-in code
    let plugins = match unsafe { load(binary) } {
        Ok(p) => p,
        Err(e) => {
            send(&mut out, &Reply::error(e.clone()));
            eprintln!("{e}");
            return 1;
        }
    };
    let mut plugins: Vec<Option<PluginRt>> = plugins;
    send(&mut out, &Reply { ok: true, ..Default::default() });
    let mut instances: HashMap<u64, Instance> = HashMap::new();
    let mut shared: Option<Shared> = None;
    let stdin = std::io::stdin();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let req: Request = match serde_json::from_str(&line) {
            Ok(r) => r,
            Err(e) => {
                send(&mut out, &Reply::error(format!("bad request: {e}")));
                continue;
            }
        };
        let reply = match req {
            Request::Quit => break,
            Request::Create { instance, index, context, project, fps, range } => {
                if let Some(old) = instances.remove(&instance) {
                    // SAFETY: plug-in code, in its process
                    unsafe { old.destroy() };
                }
                match plugins.get_mut(index).and_then(Option::as_mut) {
                    None => Reply::error(format!("no plug-in {index} in the binary")),
                    Some(p) => {
                        let setup = Setup { project: (project[0], project[1]), fps, range: (range[0], range[1]) };
                        // SAFETY: plug-in code, in its process
                        match unsafe { Instance::create(p, &context_name(&context), setup) } {
                            Ok(i) => {
                                let inputs = i.inputs.clone();
                                instances.insert(instance, i);
                                Reply { ok: true, inputs, ..Default::default() }
                            }
                            Err(e) => Reply::error(e),
                        }
                    }
                }
            }
            Request::Destroy { instance } => {
                if let Some(i) = instances.remove(&instance) {
                    // SAFETY: plug-in code, in its process
                    unsafe { i.destroy() };
                }
                Reply { ok: true, ..Default::default() }
            }
            Request::Render(r) => render(&mut instances, &mut shared, r),
        };
        if !send(&mut out, &reply) {
            break;
        }
    }
    for (_, i) in instances.drain() {
        // SAFETY: plug-in code, in its process
        unsafe { i.destroy() };
    }
    0
}

fn render(instances: &mut HashMap<u64, Instance>, shared: &mut Option<Shared>, r: crate::proto::RenderRequest) -> Reply {
    let Some(inst) = instances.get_mut(&r.instance) else { return Reply::error("no such instance (create it first)") };
    // the shared file: mapped again when the application made a new one
    if shared.as_ref().is_none_or(|s| s.path != r.shm || (s.map.len() as u64) < r.shm_len) {
        *shared = None;
        let f = match std::fs::OpenOptions::new().read(true).write(true).open(&r.shm) {
            Ok(f) => f,
            Err(e) => return Reply::error(format!("{}: {e}", r.shm)),
        };
        // SAFETY: the application leaves the file alone while a request is being served
        match unsafe { memmap2::MmapMut::map_mut(&f) } {
            Ok(map) => *shared = Some(Shared { path: r.shm.clone(), map }),
            Err(e) => return Reply::error(format!("cannot map {}: {e}", r.shm)),
        }
    }
    let Some(sh) = shared.as_mut() else { return Reply::error("no shared image file") };
    let (w, h) = (r.size[0], r.size[1]);
    let bytes = w as u64 * h as u64 * 16;
    let base = sh.map.as_mut_ptr();
    let len = sh.map.len() as u64;
    let at = |off: u64| -> Option<*mut f32> {
        (off.is_multiple_of(4) && off.checked_add(bytes)? <= len).then(|| unsafe { base.add(off as usize) as *mut f32 })
    };
    let Some(output) = at(r.output) else { return Reply::error("output outside the shared file") };
    let mut inputs = Vec::new();
    for (i, off) in r.inputs.iter().enumerate() {
        match off {
            Some(o) => match at(*o) {
                Some(p) => inputs.push(Some(p)),
                None => return Reply::error(format!("input {i} outside the shared file")),
            },
            None => inputs.push(None),
        }
    }
    inputs.resize(inst.inputs.len(), None);
    let params: Vec<ParamSet> = r
        .params
        .iter()
        .map(|p| ParamSet {
            name: p.name.clone(),
            value: pval_of(&p.value),
            anim: p.anim.as_ref().map(|a| Anim { first: a.first, samples: a.samples.clone(), keys: a.keys.clone() }),
        })
        .collect();
    let t0 = std::time::Instant::now();
    // SAFETY: plug-in code, in its process; the images are inside the mapped file
    let result = unsafe {
        inst.set_params(&params, r.time, r.scale);
        inst.render(&Frame { time: r.time, scale: r.scale, full: (r.full[0], r.full[1]), size: (w, h), inputs, output })
    };
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    match result {
        Ok(done) => Reply { ok: true, identity: done.identity, messages: done.messages, ms, ..Default::default() },
        Err(e) => Reply { ok: false, error: e, ms, ..Default::default() },
    }
}

/// Loads the binary, gives it the host, and lists its image effect plug-ins (None for the
/// others).
unsafe fn load(binary: &Path) -> Result<Vec<Option<PluginRt>>, String> {
    let lib = load_library(binary)?;
    // loaded until the process ends (plug-ins keep pointers into it)
    let lib: &'static libloading::Library = Box::leak(Box::new(lib));
    let count: libloading::Symbol<OfxGetNumberOfPluginsFn> =
        lib.get(SYM_GET_NUMBER_OF_PLUGINS).map_err(|_| "not an OFX plug-in binary (no OfxGetNumberOfPlugins)".to_string())?;
    let get: libloading::Symbol<OfxGetPluginFn> = lib.get(SYM_GET_PLUGIN).map_err(|_| "not an OFX plug-in binary (no OfxGetPlugin)".to_string())?;
    let host = Host::new();
    if let Ok(set_host) = lib.get::<OfxSetHostFn>(SYM_SET_HOST) {
        let s = set_host(host.ofx());
        if s != kOfxStatOK {
            return Err(format!("OfxSetHost refused Gear Comp ({})", status_name(s)));
        }
    }
    let n = count().max(0) as usize;
    let file_path = match bundle_of(binary) {
        Some(b) => b.display().to_string(),
        None => binary.parent().map(|p| p.display().to_string()).unwrap_or_default(),
    };
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let p = get(i as std::ffi::c_int);
        if p.is_null() {
            out.push(None);
            continue;
        }
        let p = &*p;
        let ie = cstr(p.plugin_api) == Some(kOfxImageEffectPluginApi) && p.api_version == kOfxImageEffectPluginApiVersion;
        match (ie, p.main_entry) {
            (true, Some(entry)) => {
                if let Some(set_host) = p.set_host {
                    set_host(host.ofx());
                }
                out.push(Some(PluginRt::new(entry, cstr(p.plugin_identifier).unwrap_or(""), &file_path)));
            }
            _ => out.push(None),
        }
    }
    Ok(out)
}
