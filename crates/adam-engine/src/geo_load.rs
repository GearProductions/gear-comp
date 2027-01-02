//! ReadGeo mesh loading: the meshes of a USD scene are read one by one (usd_geo.py, one file
//! per mesh in the disk cache's `usd/geo` folder, also kept in memory), so a piece added to
//! the selection only reads that piece; the selection's hierarchy is then built from the pieces.
//! The scene stays open in a Python reader (one per scene version) between readings: a piece
//! added costs that piece only.

use crate::texture::{MeshBvh, Tri};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex, OnceLock};

const USD_GEO_PY: &str = include_str!("usd_geo.py");

/// Meshes of a USD scene: prim paths, which are proxies, whether the scene is Z up.
#[derive(Clone, Debug, Default)]
pub struct MeshList {
    pub meshes: Vec<String>,
    pub proxy: Vec<bool>,
    pub zup: bool,
}

impl MeshList {
    /// Proxy meshes (all of them when the scene has none).
    pub fn proxies(&self) -> Vec<String> {
        let p: Vec<String> = self.meshes.iter().zip(&self.proxy).filter(|(_, p)| **p).map(|(m, _)| m.clone()).collect();
        if p.is_empty() {
            self.meshes.clone()
        } else {
            p
        }
    }

    /// Meshes chosen by a selection (prim paths: a mesh or a group; empty: all; "/-": none;
    /// "-/path": that mesh or group left out). The deepest entry above a mesh decides.
    /// `proxy_only`: only the proxies among them (when the scene has some).
    pub fn chosen(&self, prims: &[String], proxy_only: bool) -> Vec<String> {
        let sel: std::collections::HashSet<&str> = prims.iter().map(|s| s.as_str()).filter(|s| !s.starts_with("-/")).collect();
        let out: std::collections::HashSet<&str> = prims.iter().filter_map(|s| s.strip_prefix('-').filter(|p| p.starts_with('/'))).collect();
        let only = proxy_only && self.proxy.iter().any(|p| *p);
        let all = sel.is_empty() || sel.contains("/");
        self.meshes
            .iter()
            .zip(&self.proxy)
            .filter(|(_, p)| !only || **p)
            .map(|(m, _)| m)
            .filter(|m| {
                // the mesh or its nearest listed parent
                let mut p = m.as_str();
                loop {
                    if out.contains(p) {
                        return false;
                    }
                    if sel.contains(p) {
                        return true;
                    }
                    match p.rfind('/') {
                        Some(i) if i > 0 => p = &p[..i],
                        _ => return all,
                    }
                }
            })
            .cloned()
            .collect()
    }
}

fn mtime(path: &str) -> Result<u64, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("{path}: {e}"))?;
    Ok(meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0))
}

/// A Python reader keeping a scene open (usd_geo.py --serve).
struct Reader {
    child: std::process::Child,
    stdin: std::process::ChildStdin,
    out: BufReader<std::process::ChildStdout>,
}

impl Reader {
    fn start(usd: &str) -> Result<Reader, String> {
        let py = crate::install::python().ok_or(crate::install::PYTHON_MISSING)?;
        let dir = adam_core::platform::cache_dir().join("usd");
        let _ = std::fs::create_dir_all(&dir);
        // one script per version (two readers never write the same file)
        let script = dir.join(format!("usd_geo_{}.py", &blake3::hash(USD_GEO_PY.as_bytes()).to_hex()[..8]));
        if !script.is_file() {
            let tmp = script.with_extension(format!("{}.tmp", std::process::id()));
            std::fs::write(&tmp, USD_GEO_PY).map_err(|e| e.to_string())?;
            let _ = std::fs::rename(&tmp, &script);
        }
        let mut cmd = crate::install::python_command(&py);
        cmd.arg(&script).arg(usd).arg("--serve");
        cmd.stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::null());
        let mut child = cmd.spawn().map_err(|e| e.to_string())?;
        let stdin = child.stdin.take().ok_or("no stdin")?;
        let out = BufReader::new(child.stdout.take().ok_or("no stdout")?);
        let mut r = Reader { child, stdin, out };
        let first = r.line()?;
        if first != "ready" {
            return Err(format!("USD read: {}", first.strip_prefix("err ").unwrap_or(&first)));
        }
        Ok(r)
    }

    fn line(&mut self) -> Result<String, String> {
        let mut l = String::new();
        if self.out.read_line(&mut l).map_err(|e| e.to_string())? == 0 {
            return Err("USD read: the reader stopped".into());
        }
        Ok(l.trim_end().to_string())
    }

    fn ask(&mut self, cmd: &str) -> Result<String, String> {
        writeln!(self.stdin, "{cmd}").and_then(|_| self.stdin.flush()).map_err(|e| e.to_string())?;
        self.line()
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Runs `f` with the reader of `usd` (started when needed; one per scene version, the older
/// ones stopped; restarted after a failure).
fn with_reader<T>(usd: &str, f: impl FnOnce(&mut Reader) -> Result<T, String>) -> Result<T, String> {
    type Readers = Mutex<HashMap<String, (u64, Arc<Mutex<Option<Reader>>>)>>;
    static READERS: OnceLock<Readers> = OnceLock::new();
    let mt = mtime(usd)?;
    let slot = {
        let mut m = READERS.get_or_init(Default::default).lock().unwrap();
        let e = m.entry(usd.to_string()).or_insert_with(|| (mt, Arc::new(Mutex::new(None))));
        if e.0 != mt {
            *e = (mt, Arc::new(Mutex::new(None)));
        }
        e.1.clone()
    };
    let mut g = slot.lock().unwrap();
    if g.is_none() {
        *g = Some(Reader::start(usd)?);
    }
    let r = f(g.as_mut().unwrap());
    if r.is_err() {
        *g = None;
    }
    r
}

/// Meshes of a USD scene, listed once per version of the file.
pub fn mesh_list(path: &str) -> Result<Arc<MeshList>, String> {
    static LISTS: OnceLock<Mutex<HashMap<(String, u64), Arc<MeshList>>>> = OnceLock::new();
    let key = (path.to_string(), mtime(path)?);
    let lists = LISTS.get_or_init(Default::default);
    if let Some(l) = lists.lock().unwrap().get(&key) {
        return Ok(l.clone());
    }
    let v: serde_json::Value = with_reader(path, |r| {
        let l = r.ask("list")?;
        match l.strip_prefix("err ") {
            Some(e) => Err(format!("USD read: {e}")),
            None => serde_json::from_str(&l).map_err(|e| e.to_string()),
        }
    })?;
    let meshes: Vec<String> = v["meshes"].as_array().map(|a| a.iter().filter_map(|c| c.as_str().map(String::from)).collect()).unwrap_or_default();
    let mut proxy: Vec<bool> = v["proxy"].as_array().map(|a| a.iter().map(|c| c.as_bool().unwrap_or(false)).collect()).unwrap_or_default();
    proxy.resize(meshes.len(), false);
    let l = Arc::new(MeshList { meshes, proxy, zup: v["up"].as_str() == Some("Z") });
    lists.lock().unwrap().insert(key, l.clone());
    Ok(l)
}

/// Pieces read, in memory (bounded: emptied beyond 2 GB).
struct Parts {
    map: HashMap<String, Arc<Vec<Tri>>>,
    bytes: usize,
}

fn parts() -> &'static Mutex<Parts> {
    static PARTS: OnceLock<Mutex<Parts>> = OnceLock::new();
    PARTS.get_or_init(|| Mutex::new(Parts { map: HashMap::new(), bytes: 0 }))
}

/// Forgets the pieces kept in memory (they are read again from the disk cache or the file).
pub fn forget_parts() {
    let mut p = parts().lock().unwrap();
    p.map.clear();
    p.bytes = 0;
}

/// A piece written by usd_geo.py: u32 n, n × 9 f32 corners, n × 6 f32 UVs.
fn read_part(path: &Path) -> Result<Vec<Tri>, String> {
    let b = std::fs::read(path).map_err(|e| e.to_string())?;
    let n = u32::from_le_bytes(b.get(..4).ok_or("short file")?.try_into().unwrap()) as usize;
    if b.len() < 4 + n * 60 {
        return Err(format!("{}: truncated", path.display()));
    }
    let f = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let (pos, uv) = (4, 4 + n * 36);
    Ok((0..n)
        .map(|i| {
            let p = pos + i * 36;
            let u = uv + i * 24;
            Tri { p: [0, 1, 2].map(|v| [0, 1, 2].map(|k| f(p + (v * 3 + k) * 4))), uv: [0, 1, 2].map(|v| [0, 1].map(|k| f(u + (v * 2 + k) * 4))) }
        })
        .collect())
}

/// Reads the selection's meshes of `usd` at `frame` and builds their hierarchy, in a thread.
pub fn start_geo_job(usd: String, frame: i32, uv_set: String, prims: Vec<String>, proxy_only: bool) -> mpsc::Receiver<Result<(MeshBvh, Vec<u32>), String>> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let run = || -> Result<(MeshBvh, Vec<u32>), String> {
            let t0 = std::time::Instant::now();
            let list = mesh_list(&usd)?;
            let chosen = list.chosen(&prims, proxy_only);
            if chosen.is_empty() {
                return Err(crate::geo3d::NO_MESH.into());
            }
            let mt = mtime(&usd)?;
            let dir = adam_core::platform::cache_dir().join("usd").join("geo");
            let _ = std::fs::create_dir_all(&dir);
            // one cache file per mesh: scene and its version, script version, frame, UV set, mesh
            let file_of = |m: &str| {
                let mut h = blake3::Hasher::new();
                h.update(usd.as_bytes());
                h.update(&mt.to_le_bytes());
                h.update(USD_GEO_PY.as_bytes());
                h.update(&frame.to_le_bytes());
                h.update(uv_set.as_bytes());
                h.update(m.as_bytes());
                dir.join(format!("{}.bin", &h.finalize().to_hex()[..24]))
            };
            let files: Vec<PathBuf> = chosen.iter().map(|m| file_of(m)).collect();
            let known: Vec<bool> = {
                let p = parts().lock().unwrap();
                files.iter().map(|f| p.map.contains_key(&f.to_string_lossy().to_string())).collect()
            };
            let missing: Vec<usize> = (0..files.len()).filter(|&i| !known[i] && !files[i].is_file()).collect();
            if !missing.is_empty() {
                with_reader(&usd, |r| {
                    for &i in &missing {
                        let l = r.ask(&format!("mesh\t{frame}\t{uv_set}\t{}\t{}", chosen[i], files[i].to_string_lossy()))?;
                        if let Some(e) = l.strip_prefix("err ") {
                            return Err(format!("USD read ({}): {e}", chosen[i]));
                        }
                    }
                    Ok(())
                })?;
            }
            let t_read = t0.elapsed();
            let mut tris = Vec::new();
            let mut names = Vec::with_capacity(files.len());
            for (f, prim) in files.iter().zip(&chosen) {
                names.push((tris.len() as u32, prim.clone()));
                let k = f.to_string_lossy().to_string();
                let got = parts().lock().unwrap().map.get(&k).cloned();
                let part = match got {
                    Some(p) => p,
                    None => {
                        let p = Arc::new(read_part(f)?);
                        let mut c = parts().lock().unwrap();
                        c.bytes += p.len() * std::mem::size_of::<Tri>();
                        if c.bytes > 2 << 30 {
                            c.map.clear();
                            c.bytes = p.len() * std::mem::size_of::<Tri>();
                        }
                        c.map.insert(k, p.clone());
                        p
                    }
                };
                tris.extend_from_slice(&part);
            }
            if tris.is_empty() {
                return Err(crate::geo3d::NO_TRIANGLE.into());
            }
            let n = tris.len();
            let mut bvh = MeshBvh::build(tris);
            bvh.set_parts(names);
            let words = bvh.gpu_words();
            if std::env::var_os("GEAR_COMP_PROF").is_some() {
                eprintln!("readgeo: {} meshes ({} read), {n} triangles: reading {:.2} s, total {:.2} s", files.len(), missing.len(), t_read.as_secs_f64(), t0.elapsed().as_secs_f64());
            }
            Ok((bvh, words))
        };
        let _ = tx.send(run());
    });
    rx
}
