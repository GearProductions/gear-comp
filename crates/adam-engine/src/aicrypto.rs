//! Auto Cryptomatte node: a Cryptomatte made by a model (adam_matte::crypto) from the image itself,
//! for a photo or a shot without render passes. Its input passes through with the layers
//! `crypto_ai00..02` added, as a render's Cryptomatte, so a Cryptomatte node after it picks
//! skies, trees, houses or people by name, picker and jokers (`/tree_1/*`).
//!
//! The model runs in Gear Comp's window and writes one standard Cryptomatte EXR per frame
//! analysed into the node's folder (beside the scene once it is saved); this node only reads
//! them back, so a render (farm, other workstation) gives the same image without the model.
//! A frame not analysed is black, but for a still: its one frame analysed stands for every
//! frame. An analysis is a snapshot of the input: one whose size no longer matches the input's
//! is not used (black, the panel says to analyse again).
//!
//! Names are given per frame (the largest tree is `/tree_1` on each frame): on a shot, pick by
//! class (`/tree_*`) rather than by number.

use crate::*;
use std::collections::BTreeSet;
use std::path::PathBuf;

/// The Cryptomatte layer the node adds (its ranks are `crypto_ai00`, `crypto_ai01`, `crypto_ai02`).
pub const AICRYPTO_LAYER: &str = "crypto_ai";

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct AiCryptoParams {
    /// The model: a folder name under models/aicrypto, or a folder path (a network path only if it leads to a trusted machine,
    /// as for Read and Write nodes: `paths::guard_network`); empty: the newest found.
    pub model: String,
    /// Lowest score a detection needs (0..1).
    pub threshold: f32,
    /// Names in English (`/tree_1/leaves`) rather than French (`/arbre_1/feuilles`).
    pub english: bool,
    /// A still: its one frame analysed stands for every frame.
    pub still: bool,
    /// HD edges: the objects cut again at the plate's own size (adam_matte::hd), when the model
    /// has them and the plate is larger than the coarse grid.
    pub hd: bool,
    /// Folder of the Cryptomatte files (`<frame>.exr`); relative paths are read from the scene's
    /// folder.
    pub dir: String,
    /// Frames analysed.
    pub frames: BTreeSet<i32>,
    /// Changed by each analysis (hashed into the node's key): the images cached from the earlier
    /// files go stale.
    pub rev: u64,
    /// High-quality subjects: top-level objects (`/person_1`) whose edges are drawn again
    /// (adam-view's aicrypto_hq).
    pub subjects: Vec<String>,
    /// The subjects' edges drawn by an add-on (minutes per subject) rather than by the
    /// edge model of this computer (seconds).
    pub server_edges: bool,
}

impl Default for AiCryptoParams {
    fn default() -> Self {
        AiCryptoParams {
            model: String::new(),
            threshold: 0.5,
            english: true,
            still: true,
            hd: true,
            dir: String::new(),
            frames: BTreeSet::new(),
            rev: 0,
            subjects: Vec::new(),
            server_edges: false,
        }
    }
}

impl AiCryptoParams {
    /// The frame whose file stands for `frame`: itself when analysed, a still's only one.
    pub fn file_frame(&self, frame: i32) -> Option<i32> {
        if self.frames.contains(&frame) {
            Some(frame)
        } else if self.still && self.frames.len() == 1 {
            self.frames.first().copied()
        } else {
            None
        }
    }
}

/// Whether `layer` is one the node adds.
pub fn is_aicrypto_layer(layer: &str) -> bool {
    layer.strip_prefix(AICRYPTO_LAYER).is_some_and(|r| matches!(r, "00" | "01" | "02" | "edge0" | "edge1"))
}

/// The layers the node adds: its Cryptomatte (float data, as a render's), and with the HD edges
/// how far the two strongest objects' own colours are from the plate's in their soft edges
/// (`edge0`, `edge1`: half, as images; black in a file without them).
pub fn aicrypto_layers() -> Vec<LayerDesc> {
    let rgba = || ["R", "G", "B", "A"].map(String::from).to_vec();
    let mut v: Vec<LayerDesc> = (0..3).map(|r| LayerDesc { name: format!("{AICRYPTO_LAYER}{r:02}"), channels: rgba(), float: true }).collect();
    v.extend((0..2).map(|r| LayerDesc { name: format!("{AICRYPTO_LAYER}edge{r}"), channels: rgba(), float: false }));
    v
}

impl Engine {
    /// The Cryptomatte file of frame `frame` of Auto Cryptomatte node `id` (whether it exists or not).
    pub fn aicrypto_file(&self, id: usize, frame: i32) -> Option<PathBuf> {
        let Some(NodeKind::AiCryptomatte(ap)) = self.graph.get(id).map(|n| &n.kind) else { return None };
        if ap.dir.is_empty() {
            return None;
        }
        Some(PathBuf::from(self.resolve_path(&ap.dir)).join(format!("{frame}.exr")))
    }

    /// The source of the file standing for the current frame of node `id`, opened if needed, and
    /// whether it fits the input (a file of another size is not used).
    fn aicrypto_file_source(&mut self, id: usize) -> Option<(usize, bool)> {
        let f = match self.graph.get(id).map(|n| &n.kind) {
            Some(NodeKind::AiCryptomatte(ap)) => ap.file_frame(self.graph.frame)?,
            _ => return None,
        };
        let file = self.aicrypto_file(id, f)?;
        if !file.is_file() {
            return None;
        }
        let i = self.source_for_path(&file).ok()?;
        // through the sequence RAM cache, as a shot's frames: not one full source kept per frame
        self.sources[i].set_seq(true);
        let fits = (self.sources[i].width, self.sources[i].height) == self.graph.size(id, &self.sources);
        Some((i, fits))
    }

    /// The source read for the current frame of node `id`: its file when it fits the input.
    pub(crate) fn aicrypto_source(&mut self, id: usize) -> Option<usize> {
        self.aicrypto_file_source(id).and_then(|(i, fits)| fits.then_some(i))
    }

    /// Whether the current frame's file of node `id` was made from an input of another size.
    pub fn aicrypto_stale(&mut self, id: usize) -> bool {
        self.aicrypto_file_source(id).is_some_and(|(_, fits)| !fits)
    }

    /// The source whose manifest names the objects of Cryptomatte `layer` arriving at node `id`:
    /// an Auto Cryptomatte's file, else the Read upstream (10 000 steps at most: a cycle guard).
    pub(crate) fn crypto_source(&mut self, id: usize, layer: &str) -> Option<usize> {
        let mut cur = id;
        for _ in 0..10_000 {
            let n = self.graph.get(cur)?;
            match &n.kind {
                NodeKind::Read { source, .. } => return Some(*source),
                NodeKind::AiCryptomatte(_) if layer == AICRYPTO_LAYER && !n.disabled => return self.aicrypto_source(cur),
                _ => cur = self.graph.passthrough(cur)?,
            }
        }
        None
    }

    /// The Cryptomatte manifests arriving at node `id`: its Auto Cryptomattes' and the upstream
    /// Read's (the nearest first for a layer found twice).
    pub fn crypto_manifests(&mut self, id: usize) -> Vec<CryptoManifest> {
        let mut out: Vec<CryptoManifest> = Vec::new();
        let mut cur = id;
        for _ in 0..10_000 {
            let Some(n) = self.graph.get(cur) else { break };
            let found: Vec<CryptoManifest> = match &n.kind {
                NodeKind::Read { source, .. } => self.sources.get(*source).map(|s| s.crypto.clone()).unwrap_or_default(),
                NodeKind::AiCryptomatte(_) if !n.disabled => self.aicrypto_source(cur).and_then(|s| self.sources.get(s)).map(|s| s.crypto.clone()).unwrap_or_default(),
                _ => Vec::new(),
            };
            let is_read = matches!(self.graph.get(cur).map(|n| &n.kind), Some(NodeKind::Read { .. }));
            for m in found {
                if !out.iter().any(|o| o.layer == m.layer) {
                    out.push(m);
                }
            }
            match self.graph.passthrough(cur) {
                Some(p) if !is_read => cur = p,
                _ => break,
            }
        }
        out
    }

    /// The node's file for a frame was written again: its source, if open, is read afresh (one
    /// not open yet is read when first needed).
    pub fn aicrypto_reload(&mut self, file: &std::path::Path) {
        let want = paths::key(&file.to_string_lossy());
        if let Some(i) = self.sources.iter().position(|s| paths::key(&s.name) == want) {
            if let Ok(s) = Source::open_exr(file, DiskCache::from_env()) {
                self.sources.replace(i, s);
            }
        }
    }
}
