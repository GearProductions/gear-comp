//! Measure node: one value per frame read from the image, for any setting to follow through an
//! expression (`Measure1.value.g`, `Measure1.value[1]`).
//!
//! The node passes its input through unchanged. It reads, at full resolution whatever the
//! viewer's proxy level, either the pixel under a point or the pixels of a rectangle, and reduces
//! them to four numbers: the average, minimum or maximum of each channel, or the average
//! luminance (ACEScg weights, in r, g and b, with the average alpha in a).
//!
//! Expressions are evaluated on the processor before any image is computed (knob_expr.rs), so
//! they cannot read pixels while they run. The value is therefore a snapshot: an analysis over a
//! frame range measures each frame and keys `value` there, as a tracker keeps its tracks. When
//! the image upstream (or the point, the region, the statistic) changes, the analysis must be run
//! again: each analysed frame keeps a fingerprint of what it measured, and the panel says when it
//! no longer matches.
//!
//! Coordinates are full-resolution pixels, y up, origin bottom left, as the Tracker's and the
//! Crop's. Pixel (i, j) covers [i, i+1) × [j, j+1): a point reads the pixel it lies in, a region
//! the pixels whose centre lies inside it (clipped to the image).

use crate::anim::Interp;
use crate::tracker::StepRun;
use crate::*;
use std::collections::BTreeMap;

/// Luminance weights of ACEScg (AP1 primaries), as the rest of the engine uses them.
pub const LUMA_ACESCG: [f32; 3] = [0.272229, 0.674082, 0.0536895];

/// What the node reads: one pixel, or a rectangle.
pub const MODES: [&str; 2] = ["point", "region"];
/// How the pixels read become one value.
pub const STATISTICS: [&str; 4] = ["average", "minimum", "maximum", "luminance"];

/// The settings paths of `value` (r, g, b, a), the ones an analysis keys.
pub const VALUE_PATHS: [&str; 4] = ["/kind/Measure/value/0", "/kind/Measure/value/1", "/kind/Measure/value/2", "/kind/Measure/value/3"];

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct MeasureParams {
    /// "point" or "region" (MODES).
    pub mode: String,
    /// "average", "minimum", "maximum" (each channel) or "luminance" (average luminance in r, g
    /// and b, average alpha in a) (STATISTICS).
    pub statistic: String,
    /// The point: full-resolution pixels, y up.
    pub point: [f32; 2],
    /// The region: x, y, r, t (left, bottom, right, top), full-resolution pixels, y up, as a
    /// Crop's box.
    pub area: [f32; 4],
    /// The result at the current frame (r, g, b, a): keyed on every analysed frame.
    pub value: [f32; 4],
    /// The fingerprint of what each analysed frame measured (input image, pixels read,
    /// statistic): a frame whose fingerprint differs now is out of date.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub analysed: BTreeMap<i32, u64>,
}

impl Default for MeasureParams {
    fn default() -> Self {
        MeasureParams { mode: "point".into(), statistic: "average".into(), point: [960.0, 540.0], area: [860.0, 440.0, 1060.0, 640.0], value: [0.0; 4], analysed: BTreeMap::new() }
    }
}

/// The state of the value at one frame, as the panel shows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Freshness {
    /// Never analysed at this frame.
    NotAnalysed,
    /// Analysed, and the image, the pixels and the statistic are still the same.
    UpToDate,
    /// Analysed, but something changed since: the value is out of date.
    Stale,
}

impl MeasureParams {
    /// The pixels read in an image of `w` × `h`: [x0, y0, x1, y1) in image rows (y down), clipped
    /// to the image. None when no pixel is left (outside the image, or a region holding no pixel
    /// centre).
    pub fn pixels(&self, w: u32, h: u32) -> Option<[i32; 4]> {
        // (whole pixels, y up, as wide numbers: a setting of 1e30 must not wrap)
        let (cols, rows) = if self.mode == "region" {
            let a = self.area;
            let centre_in = |lo: f32, hi: f32| ((lo.min(hi) - 0.5).ceil() as f64, (lo.max(hi) - 0.5).ceil() as f64);
            (centre_in(a[0], a[2]), centre_in(a[1], a[3]))
        } else {
            let (i, j) = (self.point[0].floor() as f64, self.point[1].floor() as f64);
            ((i, i + 1.0), (j, j + 1.0))
        };
        if ![cols.0, cols.1, rows.0, rows.1].iter().all(|v| v.is_finite()) {
            return None;
        }
        let (w, h) = (w as f64, h as f64);
        let (x0, x1) = (cols.0.max(0.0), cols.1.min(w));
        let (j0, j1) = (rows.0.max(0.0), rows.1.min(h));
        if x1 <= x0 || j1 <= j0 {
            return None;
        }
        // rows y up [j0, j1) are image rows (y down) [h - j1, h - j0)
        Some([x0 as i32, (h - j1) as i32, x1 as i32, (h - j0) as i32])
    }

    /// The statistic of `px` (rgba). Values that are not numbers (NaN, infinities) are left out;
    /// a channel without any number gives 0.
    pub fn reduce(&self, px: &[[f32; 4]]) -> [f32; 4] {
        let mut out = [0f32; 4];
        if self.statistic == "luminance" {
            let lum = mean(px.iter().filter(|p| p[..3].iter().all(|x| x.is_finite())).map(|p| LUMA_ACESCG[0] * p[0] + LUMA_ACESCG[1] * p[1] + LUMA_ACESCG[2] * p[2]));
            let alpha = mean(px.iter().map(|p| p[3]).filter(|x| x.is_finite()));
            return [lum, lum, lum, alpha];
        }
        for (k, o) in out.iter_mut().enumerate() {
            let vals = px.iter().map(|p| p[k]).filter(|x| x.is_finite());
            *o = match self.statistic.as_str() {
                "minimum" => vals.reduce(f32::min).unwrap_or(0.0),
                "maximum" => vals.reduce(f32::max).unwrap_or(0.0),
                _ => mean(vals),
            };
        }
        out
    }

    /// The fingerprint of a measure: the input image (`input_hash`, `Graph::stable_hash`), the
    /// pixels read and the statistic.
    pub fn fingerprint(&self, input_hash: u64, pixels: [i32; 4]) -> u64 {
        let mut h = blake3::Hasher::new();
        h.update(&input_hash.to_le_bytes());
        for v in pixels {
            h.update(&v.to_le_bytes());
        }
        h.update(self.statistic.as_bytes());
        let b = h.finalize();
        u64::from_le_bytes(b.as_bytes()[..8].try_into().expect("8 bytes"))
    }

    /// What the node reads, as messages name it: "point" or "region".
    pub fn label(&self) -> &'static str {
        if self.mode == "region" {
            "region"
        } else {
            "point"
        }
    }
}

/// The average of `v` (summed in double precision); 0 without any value.
fn mean(v: impl Iterator<Item = f32>) -> f32 {
    let (mut s, mut n) = (0f64, 0usize);
    for x in v {
        s += x as f64;
        n += 1;
    }
    if n == 0 {
        0.0
    } else {
        (s / n as f64) as f32
    }
}

/// The value `v` and fingerprint `fp` of Measure `id` at frame `f`: a key on each channel of
/// `value` (linear between frames), the value itself, the fingerprint.
pub fn store(g: &mut Graph, id: usize, f: i32, v: [f32; 4], fp: u64) {
    let Some(n) = g.get_mut(id) else { return };
    let uid = n.uid;
    let NodeKind::Measure(mp) = &mut n.kind else { return };
    mp.value = v;
    mp.analysed.insert(f, fp);
    for (k, p) in VALUE_PATHS.iter().enumerate() {
        let c = n.anim.entry(p.to_string()).or_default();
        c.set_key(f as f32, v[k]);
        if let Some(i) = c.key_at(f as f32) {
            c.keys[i].interp = Interp::Linear;
        }
    }
    // the value written is the curve's at this frame: not a change by hand to key again
    for (k, p) in VALUE_PATHS.iter().enumerate() {
        g.anim_applied.insert((uid, p.to_string()), (f as f32, v[k]));
    }
}

/// Frame `f` of Measure `id` measured nothing (the point or region outside the image): its old
/// keys and fingerprint go, the value there comes from the frames around it. When that was the
/// last key, the value goes back to its default: no curve rewrites it any more, and expressions
/// must not keep reading a measure that is gone.
pub fn forget(g: &mut Graph, id: usize, f: i32) {
    let Some(n) = g.get_mut(id) else { return };
    let NodeKind::Measure(mp) = &mut n.kind else { return };
    mp.analysed.remove(&f);
    let rest = MeasureParams::default().value;
    for (k, p) in VALUE_PATHS.iter().enumerate() {
        if let Some(c) = n.anim.get_mut(*p) {
            c.remove_key(f as f32);
            if c.keys.is_empty() && !c.has_expr() {
                n.anim.remove(*p);
                mp.value[k] = rest[k];
            }
        }
    }
}

impl Engine {
    /// Measure `id`'s input (its point or region) at the current frame, full resolution: the
    /// value and its fingerprint. The graph is rehashed first.
    pub fn measure_now(&mut self, id: usize) -> Result<([f32; 4], u64), String> {
        let mp = match self.graph.get(id).map(|n| &n.kind) {
            Some(NodeKind::Measure(mp)) => mp.clone(),
            Some(_) => return Err("not a Measure node".into()),
            None => return Err("no node with this id".into()),
        };
        let input = self.graph.passthrough(id).ok_or("nothing is connected to the Measure node's input")?;
        self.graph.rehash(&self.sources);
        crate::agent::wait_meshes(self, input, RGBA);
        let (w, h) = self.graph.size(input, &self.sources);
        let r = mp.pixels(w, h).ok_or_else(|| format!("the {} is outside the image ({w} × {h})", mp.label()))?;
        // level 0: the full-resolution image, whatever level the viewer shows; a tile not
        // computed (memory, the card) or a frame error is no measurement: its zeros are not
        // the image
        let mark = self.gpu_mark();
        let (_, _, px, missing) = self.read_pixels_with(input, RGBA, r, true);
        if let Some(f) = self.gpu_failure_since(mark) {
            return Err(f);
        }
        if missing > 0 {
            return Err(format!("{missing} tile(s) of the {} could not be computed", mp.label()));
        }
        // a Read upstream set to stop on a missing frame (set when the frame was): black, not the image
        if !self.frame_errors.is_empty() {
            let mut up = std::collections::HashSet::new();
            let mut stack = vec![input];
            while let Some(n) = stack.pop() {
                if up.insert(n) {
                    stack.extend(self.graph.get(n).into_iter().flat_map(|nd| nd.inputs.iter().flatten().copied()));
                }
            }
            if let Some((_, why)) = self.frame_errors.iter().find(|(n, _)| up.contains(n)) {
                return Err(why.clone());
            }
        }
        Ok((mp.reduce(&px), mp.fingerprint(self.graph.stable_hash(input, &self.sources, false), r)))
    }

    /// Measures Measure `id` at the current frame and keeps the result (keys, value,
    /// fingerprint); a frame that measures nothing loses its old value.
    pub fn measure_frame(&mut self, id: usize) -> Result<[f32; 4], String> {
        let f = self.graph.frame;
        match self.measure_now(id) {
            Ok((v, fp)) => {
                store(&mut self.graph, id, f, v, fp);
                Ok(v)
            }
            Err(e) => {
                forget(&mut self.graph, id, f);
                Err(e)
            }
        }
    }

    /// Whether Measure `id`'s value at the current frame is up to date (cheap enough for every
    /// redraw of its panel: a hash of the graph upstream, no pixel read).
    pub fn measure_freshness(&self, id: usize) -> Freshness {
        let Some(NodeKind::Measure(mp)) = self.graph.get(id).map(|n| &n.kind) else { return Freshness::NotAnalysed };
        let Some(&was) = mp.analysed.get(&self.graph.frame) else { return Freshness::NotAnalysed };
        let Some(input) = self.graph.passthrough(id) else { return Freshness::Stale };
        let (w, h) = self.graph.size(input, &self.sources);
        let now = mp.pixels(w, h).map(|r| mp.fingerprint(self.graph.stable_hash(input, &self.sources, false), r));
        if now == Some(was) {
            Freshness::UpToDate
        } else {
            Freshness::Stale
        }
    }
}

/// Measure `id` analysed from `first` to `last` (in either order), frame by frame; the engine
/// is put back on the frame it was on. Each frame: its value, or why it has none. Fails only
/// when the node cannot measure at all (not a Measure, nothing connected).
pub fn analyze(e: &mut Engine, id: usize, first: i32, last: i32) -> Result<FrameValues, String> {
    check(e, id)?;
    let (a, b) = (first.min(last), first.max(last));
    // (a range past what anyone would analyse: refused rather than run for hours)
    if (b as i64 - a as i64) >= MAX_FRAMES {
        return Err(format!("{} frames asked: at most {MAX_FRAMES} at once", b as i64 - a as i64 + 1));
    }
    let back = e.graph.frame;
    let mut out = Vec::with_capacity((b - a + 1) as usize);
    for f in a..=b {
        e.set_frame(f);
        out.push((f, e.measure_frame(id)));
    }
    e.set_frame(back);
    e.graph.rehash(&e.sources);
    Ok(out)
}

/// Each frame analysed: its value, or why it has none.
pub type FrameValues = Vec<(i32, Result<[f32; 4], String>)>;

/// The most frames one analysis takes.
pub const MAX_FRAMES: i64 = 100_000;

/// Why Measure `id` cannot measure anything (not a Measure, nothing connected).
fn check(e: &Engine, id: usize) -> Result<(), String> {
    match e.graph.get(id).map(|n| &n.kind) {
        Some(NodeKind::Measure(_)) => {}
        Some(_) => return Err("not a Measure node".into()),
        None => return Err("no node with this id".into()),
    }
    e.graph.passthrough(id).map(|_| ()).ok_or_else(|| "nothing is connected to the Measure node's input".into())
}

/// An analysis run frame by frame in the window, as a tracking is (the viewer follows, Esc
/// stops it): the caller moves the engine to each next frame and calls `step`.
pub struct MeasureRun {
    pub node: usize,
    pub frame: i32,
    /// Frames that got a value.
    pub measured: usize,
    /// Frames left without a value, and why.
    pub skipped: Vec<(i32, String)>,
}

impl MeasureRun {
    /// Starts at frame `first` (the engine is moved there) and measures it.
    pub fn start(e: &mut Engine, node: usize, first: i32) -> Result<MeasureRun, String> {
        check(e, node)?;
        if e.graph.frame != first {
            e.set_frame(first);
        }
        let mut run = MeasureRun { node, frame: first, measured: 0, skipped: Vec::new() };
        run.measure(e);
        Ok(run)
    }

    fn measure(&mut self, e: &mut Engine) {
        match e.measure_frame(self.node) {
            Ok(_) => self.measured += 1,
            Err(why) => self.skipped.push((self.frame, why)),
        }
    }
}

impl StepRun for MeasureRun {
    fn node(&self) -> usize {
        self.node
    }
    fn frame(&self) -> i32 {
        self.frame
    }
    fn dir(&self) -> i32 {
        1
    }
    /// Measures the next frame (the engine must already be there); false when the node can no
    /// longer measure (gone, or its input disconnected).
    fn step(&mut self, e: &mut Engine) -> bool {
        if check(e, self.node).is_err() {
            return false;
        }
        self.frame += 1;
        self.measure(e);
        true
    }
    fn analysis(&self) -> Option<(usize, Vec<(i32, String)>)> {
        Some((self.measured, self.skipped.clone()))
    }
    fn is_analysis(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(mode: &str, statistic: &str) -> MeasureParams {
        MeasureParams { mode: mode.into(), statistic: statistic.into(), ..Default::default() }
    }

    /// A point reads the pixel it lies in; y up is turned into image rows.
    #[test]
    fn a_point_reads_the_pixel_it_lies_in() {
        let p = MeasureParams { point: [10.5, 2.25], ..params("point", "average") };
        // y up row 2 of a 20-high image is image row 17
        assert_eq!(p.pixels(32, 20), Some([10, 17, 11, 18]));
        let edge = MeasureParams { point: [0.0, 0.0], ..params("point", "average") };
        assert_eq!(edge.pixels(32, 20), Some([0, 19, 1, 20]));
        for out in [[-0.5, 3.0], [32.0, 3.0], [3.0, 20.0], [f32::NAN, 1.0], [1e30, 1.0]] {
            assert_eq!(MeasureParams { point: out, ..params("point", "average") }.pixels(32, 20), None, "{out:?}");
        }
    }

    /// A region reads the pixels whose centre lies inside it, clipped to the image, whatever
    /// the order of its corners.
    #[test]
    fn a_region_reads_the_pixel_centres_inside() {
        let r = MeasureParams { area: [2.0, 3.0, 6.0, 5.0], ..params("region", "average") };
        assert_eq!(r.pixels(10, 10), Some([2, 5, 6, 7]));
        let swapped = MeasureParams { area: [6.0, 5.0, 2.0, 3.0], ..params("region", "average") };
        assert_eq!(swapped.pixels(10, 10), Some([2, 5, 6, 7]));
        // half pixels: a centre at 2.5 is in [2.4, 3.6), one at 3.5 too
        let half = MeasureParams { area: [2.4, 0.0, 3.6, 1.0], ..params("region", "average") };
        assert_eq!(half.pixels(10, 10), Some([2, 9, 4, 10]));
        let clipped = MeasureParams { area: [-5.0, -5.0, 3.0, 100.0], ..params("region", "average") };
        assert_eq!(clipped.pixels(10, 10), Some([0, 0, 3, 10]));
        let thin = MeasureParams { area: [2.6, 0.0, 3.4, 5.0], ..params("region", "average") };
        assert_eq!(thin.pixels(10, 10), None);
        let outside = MeasureParams { area: [20.0, 0.0, 30.0, 5.0], ..params("region", "average") };
        assert_eq!(outside.pixels(10, 10), None);
    }

    /// Each statistic, channel by channel; values that are not numbers are left out.
    #[test]
    fn the_statistics() {
        let px = [[0.5, 1.0, 0.0, 1.0], [0.25, 3.0, f32::NAN, 0.5], [1.0, -1.0, 2.0, f32::INFINITY]];
        assert_eq!(params("point", "average").reduce(&px), [0.5833333, 1.0, 1.0, 0.75]);
        assert_eq!(params("point", "minimum").reduce(&px), [0.25, -1.0, 0.0, 0.5]);
        assert_eq!(params("point", "maximum").reduce(&px), [1.0, 3.0, 2.0, 1.0]);
        let l = |p: [f32; 4]| LUMA_ACESCG[0] * p[0] + LUMA_ACESCG[1] * p[1] + LUMA_ACESCG[2] * p[2];
        let lum = ((l(px[0]) as f64 + l(px[2]) as f64) / 2.0) as f32;
        assert_eq!(params("point", "luminance").reduce(&px), [lum, lum, lum, 0.75]);
        assert_eq!(params("point", "average").reduce(&[]), [0.0; 4]);
    }

    /// What a Measure measured changes no key below it: not a time node's (which reads the
    /// keys upstream), not an Add-on Task's result key, not a DiskCache's file name.
    #[test]
    fn measuring_moves_no_key_below() {
        let mut g = Graph::default();
        let c = g.add("Constant1", NodeKind::Constant(Box::default()), vec![], [0.0, 0.0]);
        let m = g.add("Measure1", NodeKind::Measure(Box::default()), vec![Some(c)], [0.0, 100.0]);
        let hold = g.add("FrameHold1", NodeKind::FrameHold(Box::default()), vec![Some(m)], [0.0, 200.0]);
        let keys = |g: &Graph| (g.stable_hash(hold, &[], false), crate::workflow::clip_hash(g, hold, &[], Some((1, 10)), &|p: &str| p.to_string()));
        let before = keys(&g);
        store(&mut g, m, 3, [0.1, 0.2, 0.3, 0.4], 7);
        store(&mut g, m, 5, [0.5, 0.6, 0.7, 0.8], 9);
        if let Some(NodeKind::Measure(mp)) = g.get_mut(m).map(|n| &mut n.kind) {
            mp.point = [12.0, 34.0];
        }
        assert_eq!(keys(&g), before);
    }

    /// Storing keys every channel at the frame (linear), and a frame that measured nothing
    /// loses its keys.
    #[test]
    fn store_keys_and_forget() {
        let mut g = Graph::default();
        let id = g.add("Measure1", NodeKind::Measure(Box::default()), vec![None], [0.0, 0.0]);
        store(&mut g, id, 3, [0.1, 0.2, 0.3, 0.4], 7);
        store(&mut g, id, 5, [0.5, 0.6, 0.7, 0.8], 9);
        let n = g.get(id).unwrap();
        for (k, p) in VALUE_PATHS.iter().enumerate() {
            let c = &n.anim[*p];
            assert_eq!(c.keys.len(), 2);
            assert!(c.keys.iter().all(|k| k.interp == Interp::Linear));
            assert_eq!(c.eval(3.0), [0.1, 0.2, 0.3, 0.4][k]);
            assert!((c.eval(4.0) - [0.3, 0.4, 0.5, 0.6][k]).abs() < 1e-6);
        }
        let NodeKind::Measure(mp) = &n.kind else { panic!() };
        assert_eq!(mp.value, [0.5, 0.6, 0.7, 0.8]);
        assert_eq!(mp.analysed.iter().map(|(f, h)| (*f, *h)).collect::<Vec<_>>(), vec![(3, 7), (5, 9)]);
        forget(&mut g, id, 5);
        let n = g.get(id).unwrap();
        assert_eq!(n.anim[VALUE_PATHS[1]].keys.len(), 1);
        let NodeKind::Measure(mp) = &n.kind else { panic!() };
        assert!(!mp.analysed.contains_key(&5));
        // one key left: the value keeps coming from it
        let NodeKind::Measure(mp) = &g.get(id).unwrap().kind else { panic!() };
        assert_eq!(mp.value, [0.5, 0.6, 0.7, 0.8]);
        forget(&mut g, id, 3);
        assert!(g.get(id).unwrap().anim.is_empty());
        // the last key gone: the value is the default again, not the old measure
        let NodeKind::Measure(mp) = &g.get(id).unwrap().kind else { panic!() };
        assert_eq!(mp.value, MeasureParams::default().value);
    }

    /// A frame left without a value that held the only key: expressions read the default value,
    /// not the measure that is gone, on every frame.
    #[test]
    fn expressions_do_not_read_a_forgotten_value() {
        let mut g = Graph::default();
        let m = g.add("Measure1", NodeKind::Measure(Box::default()), vec![None], [0.0, 0.0]);
        let grade = g.add("Grade1", NodeKind::Grade, vec![None, None], [0.0, 100.0]);
        store(&mut g, m, 4, [0.0, 0.75, 0.0, 1.0], 1);
        g.set_expression(grade, "/params/3", "Measure1.value.g").unwrap();
        g.apply_anim(4.0);
        assert_eq!(g.get(grade).unwrap().params[3], 0.75);
        forget(&mut g, m, 4);
        for f in [4.0, 5.0] {
            g.apply_anim(f);
            assert_eq!(g.get(grade).unwrap().params[3], MeasureParams::default().value[1], "frame {f}");
        }
    }

    /// Expressions read the value by the names the brief gives: `Measure1.value.g` and
    /// `Measure1.value[1]`, each frame the keyed one.
    #[test]
    fn expressions_read_the_value() {
        let mut g = Graph::default();
        let m = g.add("Measure1", NodeKind::Measure(Box::default()), vec![None], [0.0, 0.0]);
        let grade = g.add("Grade1", NodeKind::Grade, vec![None, None], [0.0, 100.0]);
        store(&mut g, m, 1, [0.0, 0.25, 0.0, 1.0], 1);
        store(&mut g, m, 2, [0.0, 0.5, 0.0, 1.0], 2);
        g.set_expression(grade, "/params/3", "Measure1.value.g").unwrap();
        g.set_expression(grade, "/params/4", "Measure1.value[1] * 2").unwrap();
        for (f, want) in [(1, 0.25), (2, 0.5)] {
            g.apply_anim(f as f32);
            let p = g.get(grade).unwrap().params;
            assert_eq!((p[3], p[4]), (want, want * 2.0), "frame {f}");
        }
    }
}
