//! Light Mix: relights a multi-layer CG render without rendering it again. The output rgb is
//! the sum of the render's light passes (lobes direct / indirect, light groups, emission,
//! custom passes such as "led"), each multiplied by its colour × 2^exposure; the alpha is the
//! input's. Solo: only the soloed lights count. Compare: the input as it is (the beauty).
//! With "all passes", each light pass of the mix also comes out × its gain, and the passes
//! that sum some of them (`diffuse` = `diffuse_direct` + `diffuse_indirect`, `direct`…) are
//! summed again from the relit parts, so a node reading a pass sees the same light as rgba.

use crate::*;

/// One light pass of the mix.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct LightEntry {
    /// Layer of the input (e.g. `diffuse_direct`, `lg_key`).
    pub layer: String,
    pub enabled: bool,
    /// Stops: the pass × 2^exposure_ev.
    pub exposure_ev: f32,
    /// Linear tint (white: unchanged).
    pub color: [f32; 3],
    pub solo: bool,
}

impl Default for LightEntry {
    fn default() -> Self {
        LightEntry { layer: String::new(), enabled: true, exposure_ev: 0.0, color: [1.0; 3], solo: false }
    }
}

impl LightEntry {
    pub fn new(layer: &str) -> Self {
        LightEntry { layer: layer.to_string(), ..Default::default() }
    }
}

#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct LightMixParams {
    pub lights: Vec<LightEntry>,
    /// Stops applied to every light.
    pub exposure_ev: f32,
    /// Shows the input (the render's beauty) instead of the mix, to compare.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub compare: bool,
    /// Relights every light pass too (and the passes summing them), not only rgba.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub all_passes: bool,
}

impl LightMixParams {
    /// Entries for the passes detected in `layers` (all on, white, 0 EV).
    pub fn from_layers(layers: &[String]) -> Self {
        LightMixParams { lights: detect_lights(layers).iter().map(|l| LightEntry::new(l)).collect(), ..Default::default() }
    }

    /// The lights that contribute and their rgb gain: with a solo, only the soloed ones
    /// (whether on or off), otherwise the ones on.
    pub fn gains(&self) -> Vec<(&str, [f32; 3])> {
        let solo = self.lights.iter().any(|l| l.solo);
        self.lights
            .iter()
            .filter(|l| if solo { l.solo } else { l.enabled })
            .filter(|l| !l.layer.is_empty())
            .map(|l| {
                let g = 2f32.powf(l.exposure_ev + self.exposure_ev);
                (l.layer.as_str(), l.color.map(|c| c * g))
            })
            .filter(|(_, g)| g.iter().any(|&c| c != 0.0))
            .collect()
    }

    /// The passes of the mix that make `layer` with "all passes": the layer itself when it is a
    /// light of the mix, the lights of the mix it sums when it is an aggregate (a combined lobe
    /// such as `diffuse`: its direct and indirect; `direct` / `indirect`: every lobe's). None:
    /// the layer is not relit and leaves the node as it came.
    pub fn parts(&self, layer: &str) -> Option<Vec<&str>> {
        let lights = self.lights.iter().map(|l| l.layer.as_str()).filter(|n| !n.is_empty());
        if let Some(l) = self.lights.iter().find(|l| l.layer == layer) {
            return Some(vec![l.layer.as_str()]);
        }
        let v: Vec<&str> = match (lobe_of(layer), split_of(layer)) {
            (Some((k, 0)), _) => lights.filter(|n| lobe_of(n).is_some_and(|(kn, s)| kn == k && s > 0)).collect(),
            (None, Some(s)) => lights.filter(|n| lobe_of(n).is_some_and(|(_, sn)| sn == s)).collect(),
            _ => Vec::new(),
        };
        (!v.is_empty()).then_some(v)
    }

    /// The lights summed into `layer` and their gain: every contributing light for rgba;
    /// with "all passes", those among its `parts` (none: black, all of them off). None: the
    /// layer is not relit (another layer, or "rgba only"), or compare is on (rgba: the input).
    pub fn layer_gains(&self, layer: &str) -> Option<Vec<(&str, [f32; 3])>> {
        if self.compare {
            return None;
        }
        if layer == RGBA {
            return Some(self.gains());
        }
        if !self.all_passes {
            return None;
        }
        let parts = self.parts(layer)?;
        Some(self.gains().into_iter().filter(|(n, _)| parts.contains(n)).collect())
    }

    /// Adds the light passes of `layers` not in the list yet (all on, white, 0 EV); the lights
    /// already there keep their settings. The number added.
    pub fn detect_new(&mut self, layers: &[String]) -> usize {
        let new: Vec<String> = detect_lights(layers).into_iter().filter(|n| !self.lights.iter().any(|l| &l.layer == n)).collect();
        self.lights.extend(new.iter().map(|n| LightEntry::new(n)));
        new.len()
    }

    /// Back to the render: every light on, white, 0 EV, no solo.
    pub fn reset(&mut self) {
        for l in &mut self.lights {
            *l = LightEntry::new(&l.layer);
        }
        self.exposure_ev = 0.0;
    }
}

/// Lobes summed back by the recompose (and their usual variants), in display order.
const LOBES: [&str; 11] = ["diffuse", "specular", "coat", "sheen", "transmission", "sss", "subsurface", "volume", "reflection", "refraction", "emission"];

/// Data passes, never light: normals, positions, depth, albedos, alphas, shadows, IDs, motion, UVs…
pub(crate) fn is_utility(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    const EXACT: [&str; 20] = ["rgba", "rgb", "a", "n", "p", "z", "uv", "st", "ao", "id", "mv", "pref", "nref", "vel", "cputime", "raycount", "coverage", "opacity", "wireframe", "facingratio"];
    const PART: [&str; 18] = ["albedo", "alpha", "shadow", "depth", "crypto", "motion", "vector", "velocity", "normal", "position", "occlusion", "matte", "mask", "curvature", "fresnel", "uvs", "deep", "sample"];
    if EXACT.contains(&n.as_str()) || PART.iter().any(|p| n.contains(p)) {
        return true;
    }
    // object / instance / primitive IDs: "instanceId", "prim_id", "objectID"
    n.ends_with("_id") || (name.len() > 2 && name.ends_with("Id")) || name.ends_with("ID")
}

/// Not light to add, though not data either: the beauty again (`beauty`, the denoiser's
/// `beauty_noisy`), the sum of the light groups (`lightgroup`), and the optical effects drawn
/// over the beauty after the render (`lens_flare`, `bloom`, glare).
fn is_not_light(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    n.starts_with("beauty") || n.contains("noisy") || n == "lightgroup" || n == "lightgroups" || ["flare", "bloom", "glare"].iter().any(|p| n.contains(p))
}

/// Light group names: "lg_key", "LightGroup_rim", "RGBA_fill", "key_light"…
fn is_light_group(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    n.contains("light") || n.starts_with("lg_") || n.starts_with("rgba_")
}

/// Lobe pass: (lobe rank, 0 combined / 1 direct / 2 indirect).
fn lobe_of(name: &str) -> Option<(usize, u8)> {
    let n = name.to_ascii_lowercase();
    for (k, l) in LOBES.iter().enumerate() {
        if n == *l {
            return Some((k, 0));
        }
        if let Some(rest) = n.strip_prefix(l) {
            let rest = rest.trim_start_matches(['_', '.']);
            match rest {
                "direct" => return Some((k, 1)),
                "indirect" => return Some((k, 2)),
                _ => {}
            }
        }
    }
    None
}

/// Total of every lobe's direct (1) or indirect (2) light: `direct`, `indirect`.
fn split_of(name: &str) -> Option<u8> {
    match name.to_ascii_lowercase().as_str() {
        "direct" => Some(1),
        "indirect" => Some(2),
        _ => None,
    }
}

/// The light passes of a render (same passes as the recompose sums): lobes direct / indirect
/// (a combined lobe only when it has no direct / indirect), light groups, emission, then the
/// remaining non-data passes ("led"…). With light groups, the lobes are left out: they hold
/// the same light again; so is the emission when a group holds it (Gear Render gives the
/// emissive surfaces a group of their own, `lightgroup_emission`). `direct` /
/// `indirect` count only without per-lobe direct / indirect passes (they are their sum).
/// Utility passes (N, P, depth, albedo, alpha, shadow, crypto, motion, uv, IDs), the beauty
/// again (`beauty_noisy`) and the optical effects (`lens_flare`, `bloom`) never count.
pub fn detect_lights(layers: &[String]) -> Vec<String> {
    let mut lobes: Vec<((usize, u8), &str)> = Vec::new();
    let mut groups: Vec<&str> = Vec::new();
    let mut custom: Vec<&str> = Vec::new();
    // `direct` / `indirect` next to the lobes' would count twice
    let splits: Vec<u8> = layers.iter().filter(|n| !is_utility(n)).filter_map(|n| lobe_of(n)).map(|(_, s)| s).filter(|&s| s > 0).collect();
    for name in layers {
        if split_of(name).is_some_and(|s| splits.contains(&s)) {
            continue;
        }
        if is_utility(name) || is_not_light(name) {
            continue;
        }
        if let Some(l) = lobe_of(name) {
            lobes.push((l, name));
        } else if is_light_group(name) {
            groups.push(name);
        } else {
            custom.push(name);
        }
    }
    // a combined lobe next to its direct / indirect would count twice
    let split: Vec<usize> = lobes.iter().filter(|((_, s), _)| *s > 0).map(|((k, _), _)| *k).collect();
    lobes.retain(|((k, s), _)| *s > 0 || !split.contains(k));
    lobes.sort_by_key(|(l, _)| *l);
    let emission = LOBES.len() - 1;
    let mut out: Vec<String> = Vec::new();
    if groups.is_empty() {
        out.extend(lobes.iter().filter(|((k, _), _)| *k != emission).map(|(_, n)| n.to_string()));
    } else {
        out.extend(groups.iter().map(|n| n.to_string()));
    }
    // the emission, unless a group holds it already (`lightgroup_emission`)
    let emission_grouped = groups.iter().any(|g| {
        let g = g.to_ascii_lowercase();
        ["_emission", "_emissive"].iter().any(|e| g.ends_with(e))
    });
    if !emission_grouped {
        out.extend(lobes.iter().filter(|((k, _), _)| *k == emission).map(|(_, n)| n.to_string()));
    }
    out.extend(custom.iter().map(|n| n.to_string()));
    out
}

impl Graph {
    /// New Light Mix under `read` (connected to it), one light per pass detected in `layers`.
    /// None when the render has no light pass.
    pub fn add_light_mix(&mut self, read: usize, layers: &[LayerDesc]) -> Option<usize> {
        let names: Vec<String> = layers.iter().map(|l| l.name.clone()).collect();
        let lp = LightMixParams::from_layers(&names);
        if lp.lights.is_empty() {
            return None;
        }
        let pos = self.get(read)?.pos;
        let name = self.unique_name("LightMix");
        Some(self.add(&name, NodeKind::LightMix(Box::new(lp)), vec![Some(read)], [pos[0], pos[1] + 140.0]))
    }
}

impl Engine {
    /// The mix of `tiles`: one pass over the light layers, summed in 32-bit float.
    /// `layer`: rgba, or with "all passes" a light pass or a pass summing some (its alpha is
    /// kept, `float_out`: in the format of the pass).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lightmix_eval(
        &mut self,
        lp: &LightMixParams,
        inp: usize,
        layer: &str,
        float_out: bool,
        level: u32,
        missing: &[(usize, TileCoord)],
        key_of: &dyn Fn(TileCoord) -> TileKey,
        out: &mut [TileRef],
    ) {
        let tiles: Vec<TileCoord> = missing.iter().map(|(_, t)| *t).collect();
        // the layer itself: its alpha (and, in compare, the rgba shown)
        let own = self.eval(inp, layer, level, &tiles);
        let Some(gains) = lp.layer_gains(layer) else {
            for ((i, _), r) in missing.iter().zip(own) {
                out[*i] = r;
            }
            return;
        };
        let layers = self.graph.layers(inp, &self.sources);
        let own_float = layers.iter().find(|l| l.name == layer).is_some_and(|l| l.float);
        let terms: Vec<(String, [f32; 3], bool)> =
            gains.into_iter().filter_map(|(name, g)| layers.iter().find(|l| l.name == name).map(|l| (name.to_string(), g, l.float))).collect();
        let ins: Vec<Vec<TileRef>> = terms.iter().map(|(name, _, _)| self.eval(inp, name, level, &tiles)).collect();
        // aux block: count, then per light gain rgb and float flag, then per tile the slot pairs
        let n = terms.len();
        let mut blk: Vec<u32> = vec![n as u32];
        for (_, g, f) in &terms {
            blk.extend(g.map(f32::to_bits));
            blk.push(*f as u32);
        }
        let head = blk.len() as u32;
        for q in 0..tiles.len() {
            for t in &ins {
                blk.extend_from_slice(&t[q]);
            }
        }
        let Some(base) = self.push_aux(&blk) else { return };
        let (w, h) = self.graph.size(inp, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let mut jobs = Vec::with_capacity(missing.len());
        let mut p = [0.0f32; 16];
        p[0] = float_out as u32 as f32;
        p[1] = own_float as u32 as f32;
        for (q, (i, t)) in missing.iter().enumerate() {
            let Some(r) = self.alloc_ref(key_of(*t), float_out) else { continue };
            let mut j = Job::new(r[0], level, *t, lw, lh, p);
            j.a[4] = own[q][0];
            j.a[5] = own[q][1];
            j.a[6] = base;
            j.a[7] = base + head + (q * n * 2) as u32;
            j.pad2 = r[1];
            jobs.push(j);
            out[*i] = r;
        }
        self.dispatch(Kernel::LightMix, &jobs);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn passes_du_rendu_sha06() {
        let l = names(&[
            "rgba", "N", "P", "albedo", "alphatransmission", "coat_albedo", "coat_direct", "coat_indirect", "crypto_mat", "crypto_mat00", "crypto_obj01", "depth",
            "diffuse_albedo", "diffuse_direct", "diffuse_indirect", "emission", "led", "shadow", "specular_albedo", "specular_direct", "specular_indirect", "instanceId",
            "primId",
        ]);
        assert_eq!(
            detect_lights(&l),
            names(&["diffuse_direct", "diffuse_indirect", "specular_direct", "specular_indirect", "coat_direct", "coat_indirect", "emission", "led"])
        );
    }

    #[test]
    fn groupes_de_lumieres() {
        let l = names(&["rgba", "diffuse_direct", "diffuse_indirect", "lg_key", "LightGroup_rim", "RGBA_fill", "emission", "motionvector", "uv", "Z"]);
        assert_eq!(detect_lights(&l), names(&["lg_key", "LightGroup_rim", "RGBA_fill", "emission"]));
        // a combined lobe counts only without its direct / indirect
        let l = names(&["diffuse", "diffuse_direct", "diffuse_indirect", "specular", "sheen"]);
        assert_eq!(detect_lights(&l), names(&["diffuse_direct", "diffuse_indirect", "specular", "sheen"]));
    }

    /// A Gear Render EXR: the light once. Its groups (`lightgroup_<name>`, the emissive
    /// surfaces' `lightgroup_emission` among them) add up to the beauty: no lobe, no emission
    /// next to them; never the beauty again (`beauty_noisy`), the optical effects or the data.
    #[test]
    fn gear_render_passes() {
        let mut l = names(&[
            "rgba", "beauty_noisy", "lens_flare", "bloom", "shadow_catcher", "N", "P", "Z", "denoise_albedo", "denoise_normal", "CryptoObject", "CryptoObject00", "emission",
        ]);
        for lobe in ["diffuse", "specular", "coat", "sss"] {
            for p in ["", "_direct", "_indirect", "_albedo"] {
                l.push(format!("{lobe}{p}"));
            }
        }
        // without groups: every lobe's direct and indirect (sss too), then the emission
        assert_eq!(
            detect_lights(&l),
            names(&["diffuse_direct", "diffuse_indirect", "specular_direct", "specular_indirect", "coat_direct", "coat_indirect", "sss_direct", "sss_indirect", "emission"])
        );
        // with groups: the groups alone, the emission being one of them
        l.extend(names(&["lightgroup_dome", "lightgroup_key", "lightgroup_emission"]));
        assert_eq!(detect_lights(&l), names(&["lightgroup_dome", "lightgroup_key", "lightgroup_emission"]));
        // "all passes": a combined lobe has no part among the groups, it leaves as it came
        let p = LightMixParams::from_layers(&l);
        assert_eq!(p.parts("sss"), None);
        assert_eq!(p.parts("lightgroup_key"), Some(vec!["lightgroup_key"]));
    }

    #[test]
    fn gains_solo_exposition() {
        let mut p = LightMixParams { lights: vec![LightEntry::new("a"), LightEntry::new("b"), LightEntry::new("c")], ..Default::default() };
        p.lights[0].exposure_ev = 1.0;
        p.lights[1].color = [1.0, 0.5, 0.0];
        p.lights[2].enabled = false;
        p.exposure_ev = 1.0;
        assert_eq!(p.gains(), vec![("a", [4.0; 3]), ("b", [2.0, 1.0, 0.0])]);
        // solo: only the soloed light, even when off
        p.lights[2].solo = true;
        assert_eq!(p.gains(), vec![("c", [2.0; 3])]);
        p.reset();
        assert_eq!(p.gains().len(), 3);
        assert!(p.gains().iter().all(|(_, g)| *g == [1.0; 3]));
    }

    #[test]
    fn direct_indirect_totals() {
        // `direct` / `indirect` sum the lobes' direct / indirect: left out next to them
        let l = names(&["rgba", "direct", "indirect", "diffuse_direct", "diffuse_indirect", "specular_direct", "emission"]);
        assert_eq!(detect_lights(&l), names(&["diffuse_direct", "diffuse_indirect", "specular_direct", "emission"]));
        // alone, they are the light
        assert_eq!(detect_lights(&names(&["rgba", "direct", "indirect"])), names(&["direct", "indirect"]));
    }

    /// "All passes": each light × its gain, the aggregates summed from their relit parts,
    /// a light that does not count is black, the other layers are left alone.
    #[test]
    fn all_passes_gains() {
        let l = names(&["rgba", "diffuse", "diffuse_direct", "diffuse_indirect", "specular_direct", "direct", "emission", "N"]);
        let mut p = LightMixParams::from_layers(&l);
        assert_eq!(p.lights.iter().map(|l| l.layer.as_str()).collect::<Vec<_>>(), ["diffuse_direct", "diffuse_indirect", "specular_direct", "emission"]);
        p.lights[0].exposure_ev = 1.0;
        p.lights[1].color = [1.0, 0.5, 0.0];
        p.lights[2].enabled = false;
        p.exposure_ev = 1.0;
        // rgba only: the passes leave unchanged
        assert_eq!(p.layer_gains(RGBA), Some(vec![("diffuse_direct", [4.0; 3]), ("diffuse_indirect", [2.0, 1.0, 0.0]), ("emission", [2.0; 3])]));
        assert_eq!(p.layer_gains("diffuse_direct"), None);
        p.all_passes = true;
        assert_eq!(p.layer_gains("diffuse_direct"), Some(vec![("diffuse_direct", [4.0; 3])]));
        assert_eq!(p.layer_gains("emission"), Some(vec![("emission", [2.0; 3])]));
        // off: black
        assert_eq!(p.layer_gains("specular_direct"), Some(vec![]));
        // aggregates: their parts in the mix, relit
        assert_eq!(p.layer_gains("diffuse"), Some(vec![("diffuse_direct", [4.0; 3]), ("diffuse_indirect", [2.0, 1.0, 0.0])]));
        assert_eq!(p.layer_gains("direct"), Some(vec![("diffuse_direct", [4.0; 3])]));
        assert_eq!(p.parts("direct"), Some(vec!["diffuse_direct", "specular_direct"]));
        // not light: as it came
        assert_eq!(p.layer_gains("N"), None);
        assert_eq!(p.layer_gains("coat"), None);
        // a combined lobe whose parts are all off: black, like them
        assert_eq!(p.layer_gains("specular"), Some(vec![]));
        // solo: the others black
        p.lights[3].solo = true;
        assert_eq!(p.layer_gains("diffuse"), Some(vec![]));
        assert_eq!(p.layer_gains("emission"), Some(vec![("emission", [2.0; 3])]));
        // compare: everything as it came
        p.compare = true;
        assert_eq!(p.layer_gains(RGBA), None);
        assert_eq!(p.layer_gains("emission"), None);
    }

    /// Older scenes (no `all_passes`) stay "rgba only", and the choice changes the node's hash.
    #[test]
    fn old_scenes_and_hash() {
        let p: LightMixParams = ron::from_str("(lights: [(layer: \"lg_key\", exposure_ev: 1.0)], exposure_ev: 0.5)").unwrap();
        assert!(!p.all_passes && p.lights[0].exposure_ev == 1.0);
        let mut g = Graph::default();
        let r = g.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let m = g.add("LightMix1", NodeKind::LightMix(Box::new(p.clone())), vec![Some(r)], [0.0, 0.0]);
        let back = Graph::from_ron_str(&g.to_ron_string()).unwrap();
        assert_eq!(back.get(m).unwrap().kind, NodeKind::LightMix(Box::new(p)));
        let sources = vec![std::sync::Arc::new(Source::synthetic(64, 64))];
        g.rehash(&sources);
        let h0 = g.get(m).unwrap().hash;
        if let NodeKind::LightMix(lp) = &mut g.get_mut(m).unwrap().kind {
            lp.all_passes = true;
        }
        g.rehash(&sources);
        assert_ne!(g.get(m).unwrap().hash, h0);
    }

    #[test]
    fn detect_keeps_settings() {
        let mut p = LightMixParams::from_layers(&names(&["rgba", "diffuse_direct", "specular_direct"]));
        p.lights[0].exposure_ev = 2.0;
        p.lights[1].enabled = false;
        let before = p.lights.clone();
        assert_eq!(p.detect_new(&names(&["rgba", "diffuse_direct", "specular_direct", "emission"])), 1);
        assert_eq!(p.lights[..2], before[..]);
        assert_eq!(p.lights[2], LightEntry::new("emission"));
        assert_eq!(p.detect_new(&names(&["rgba", "diffuse_direct"])), 0);
        assert_eq!(p.lights.len(), 3);
    }
}
