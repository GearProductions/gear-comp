//! A heavy view does not hold the window: its image is computed a slice at a time, one an image of
//! the window, and shown when it is whole. Meanwhile the last image stays, moved with the pan and
//! the zoom; when what is shown changed (a setting, another node), a coarse image of the new
//! result comes first, at once. A view quick enough comes whole in its first slice, as before.

use adam_core::TileCoord;
use adam_engine::slices::Slices;
use std::hash::{Hash, Hasher};
use std::time::Instant;

/// How long a slice should hold the window (ms), the card's work included.
const SLICE_MS: f32 = 45.0;
/// ... and at most, when going through the tree again takes most of a shorter one.
const SLICE_MAX_MS: f32 = 120.0;
/// While a button is held or the wheel turns, the slices leave most of the window's time to the
/// gesture: one at most every so often (s).
const REST_S: f32 = 0.2;
/// A view longer than this is heavy: the next change of its settings shows a coarse image first.
const HEAVY_MS: f32 = 120.0;
/// How many levels coarser that first image is (a sixteenth of the pixels).
const COARSER: u32 = 2;
/// "Computing…" is shown over the image kept once it is this late (ms).
const LATE_MS: f32 = 400.0;

pub struct FineView {
    /// The view being computed, and since when.
    job: Option<(u64, Slices, Instant)>,
    /// When its last slice was asked for: a viewer no longer drawn asks for none.
    asked: Option<Instant>,
    /// Tiles a slice is given, from the time the ones before took.
    tiles: usize,
    /// About what a slice takes whatever its tiles (ms): the walk through the tree.
    walk: f32,
    /// What the image on screen shows (`content`), coarse or not.
    shown: Option<u64>,
    heavy: bool,
}

impl Default for FineView {
    fn default() -> Self {
        Self { job: None, asked: None, tiles: 1024, walk: SLICE_MAX_MS, shown: None, heavy: false }
    }
}

/// The result shown: the node's fingerprint, the layer and the frame.
pub fn content(hash: u64, layer: &str, frame: i32) -> u64 {
    let mut h = std::hash::DefaultHasher::new();
    (hash, layer, frame).hash(&mut h);
    h.finish()
}

/// One view of it: the level and the tiles.
pub fn view(content: u64, level: u32, channel: u32, tiles: &[TileCoord]) -> u64 {
    let mut h = std::hash::DefaultHasher::new();
    (content, level, channel, tiles).hash(&mut h);
    h.finish()
}

impl FineView {
    /// The level to compute now: the view's own, or a coarser one for the first image of a result
    /// that takes long. `asked`: the change comes from the user (what a background job brings, a
    /// film's grain, replaces the image without a coarse one in between).
    pub fn level(&self, content: u64, ideal: u32, levels: u32, asked: bool) -> u32 {
        if self.heavy && self.shown != Some(content) && (asked || self.shown.is_none()) {
            (ideal + COARSER).min(levels - 1)
        } else {
            ideal
        }
    }

    /// The work of view `key` and the tiles its next slice is given; another view's is dropped.
    pub fn next(&mut self, key: u64) -> (&mut Slices, usize) {
        if self.job.as_ref().is_none_or(|j| j.0 != key) {
            self.job = Some((key, Slices::default(), Instant::now()));
        }
        self.asked = Some(Instant::now());
        (&mut self.job.as_mut().unwrap().1, self.tiles)
    }

    /// Whether this image of the window goes without a slice (`gesture`: a button held, the wheel).
    pub fn rests(&self, key: u64, gesture: bool) -> bool {
        gesture && self.job.as_ref().is_some_and(|j| j.0 == key) && self.asked.is_some_and(|t| t.elapsed().as_secs_f32() < REST_S)
    }

    /// After a slice that used all it was given, the card's work included.
    pub fn slice_took(&mut self, ms: f32) {
        self.walk = (self.walk * 1.02).min(ms);
        let aim = (1.7 * self.walk).clamp(SLICE_MS, SLICE_MAX_MS);
        self.tiles = (self.tiles as f32 * (aim / ms.max(1.0)).clamp(0.5, 2.0)).clamp(256.0, 32768.0) as usize;
    }

    /// Not whole yet: the image on screen stays. A result it does not show gets a coarse image.
    pub fn more(&mut self, content: u64) {
        self.heavy |= self.shown != Some(content);
    }

    /// The view came, whole (`worked`: something had to be computed).
    pub fn done(&mut self, content: u64, ms: f32, worked: bool) {
        self.shown = Some(content);
        if let Some((_, _, since)) = self.job.take() {
            if worked {
                self.heavy = ms.max(since.elapsed().as_secs_f32() * 1000.0) > HEAVY_MS;
            }
        }
    }

    /// The coarse image of `content` is on screen.
    pub fn coarse(&mut self, content: u64) {
        self.shown = Some(content);
        self.job = None;
    }

    /// The image on screen is of `content`: a pan or a zoom moves it until the view comes.
    pub fn shows(&self, content: u64) -> bool {
        self.shown == Some(content)
    }

    /// A view is on its way: what else computes the scene (thumbnails, histogram) waits.
    pub fn working(&self) -> bool {
        self.job.is_some() && self.asked.is_some_and(|t| t.elapsed().as_secs_f32() < 2.0)
    }

    pub fn late(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.2.elapsed().as_secs_f32() * 1000.0 > LATE_MS)
    }

    /// No view to compute any more (nothing viewed, paused, played, another way of computing).
    pub fn stop(&mut self) {
        self.job = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_heavy_result_shows_a_coarse_image_once_and_a_light_one_never() {
        let mut v = FineView::default();
        // the first view of a scene: not whole in one slice
        assert_eq!(v.level(1, 0, 8, true), 0);
        v.next(10);
        v.more(1);
        assert!(v.working());
        // a coarse one next, once, then the view itself
        assert_eq!(v.level(1, 0, 8, true), 2);
        v.coarse(1);
        assert_eq!(v.level(1, 0, 8, true), 0);
        // moved while it is computed: no coarse image again
        v.next(11);
        v.more(1);
        assert_eq!(v.level(1, 1, 8, true), 1);
        v.done(1, 300.0, true);
        assert!(!v.working());
        // a setting changed: coarse at once; the film's grain ready: not
        assert_eq!(v.level(2, 7, 8, true), 7);
        assert_eq!(v.level(2, 1, 8, true), 3);
        assert_eq!(v.level(2, 1, 8, false), 1);
        // light again
        v.next(12);
        v.done(2, 5.0, true);
        assert_eq!(v.level(3, 0, 8, true), 0);
    }

    #[test]
    fn slices_follow_the_time_they_take() {
        // a slow card: 1 ms a tile
        let mut v = FineView::default();
        for _ in 0..20 {
            v.slice_took(v.tiles as f32);
        }
        assert_eq!(v.tiles, 256);
        // a fast one: 50 tiles a ms, and 50 ms through the tree each time
        let mut v = FineView::default();
        let mut ms = 0.0;
        for _ in 0..60 {
            ms = 50.0 + v.tiles as f32 / 50.0;
            v.slice_took(ms);
        }
        assert!((70.0..=125.0).contains(&ms), "{ms} ms a slice");
        assert!(v.tiles > 1000, "most of the time goes to the walk: {} tiles", v.tiles);
    }

    #[test]
    fn a_gesture_comes_before_the_slices() {
        let mut v = FineView::default();
        assert!(!v.rests(1, true));
        v.next(1);
        assert!(v.rests(1, true));
        assert!(!v.rests(1, false));
        assert!(!v.rests(2, true));
    }
}
