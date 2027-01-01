//! A view computed a slice at a time: each call computes a limited number of tiles, then gives the
//! hand back with what it finished kept, and the next call goes on from there. A window that asks
//! for a heavy view this way goes on answering while it is computed.

use crate::{Engine, TileCoord, TileKey, TileRef};
use std::collections::HashSet;

/// What the slices of one view share. A new one for another view (another node, setting, level or
/// place).
#[derive(Default)]
pub struct Slices {
    /// The tiles finished so far: a slice that finishes none that is not here gets nowhere.
    seen: HashSet<TileKey>,
    /// The fewest tiles a slice must be given: doubled after one that finished nothing (a node
    /// that works on the whole image wants all its tiles in one slice).
    least: usize,
}

pub enum Sliced {
    /// The view, whole.
    Done(Vec<TileRef>),
    /// Something was finished, something is left: call again, in another frame.
    More,
    /// The pool is too small for what is left, even alone: `Engine::eval_fit` is what remains.
    Stuck,
}

impl Engine {
    /// `eval` of at most about `max` new tiles, in the open frame. The caller submits the frame
    /// (`end_frame`) and calls again in the next one until `Done`.
    pub fn eval_slice(&mut self, n: usize, layer: &str, level: u32, tiles: &[TileCoord], job: &mut Slices, max: usize) -> Sliced {
        let refused = self.stats.out_of_memory;
        let max = max.max(job.least).max(1);
        self.slice_left = Some(max);
        let out = self.eval(n, layer, level, tiles);
        let spent = self.slice_left.take() == Some(0);
        if self.stats.out_of_memory == refused {
            return Sliced::Done(out);
        }
        let new = self.keep_finished(&mut job.seen);
        // (nothing is missing from a view that is not there yet)
        self.stats.out_of_memory = refused;
        if new > 0 {
            return Sliced::More;
        }
        if spent && max < self.slots as usize {
            job.least = 2 * max;
            return Sliced::More;
        }
        Sliced::Stuck
    }
}
