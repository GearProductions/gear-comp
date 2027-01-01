//! The files a render asked for by an agent would replace: for each Write of the render, its
//! output files already on disk, on the path and the frames the render itself uses; the
//! `render` tool's refusal that names them; and the one decision on an agent's render
//! (`agent_render_plan`: refused, or the Writes to start). A Write with Skip existing replaces
//! nothing.
//!
//! Does not know who asks for the render, the window nor the status bar: it reads the scene and
//! lists folders. Used by the `render` tool (`App::assistant_run`) and by
//! `App::start_agent_render` just before an agent's render starts, both through
//! `agent_render_plan`, and by `App::render_range` (the frames of a render).

use adam_engine::{Engine, NodeKind};

/// Files a render asked for by an agent would replace: the Write, the folder of its output and
/// how many of its files are already on disk.
#[derive(Debug, PartialEq)]
pub struct Overwrite {
    write: String,
    dir: String,
    files: usize,
}

/// Frames a render of Write `id` covers, as the farm renders it (`farm::write_range`): the
/// Write's own range when it has one; else, for a sequence, the in / out points, or the range
/// of what feeds this Write, or the animation's; else the current frame alone. The flag says
/// whether the frames are numbered. The body of `App::render_range`, which calls it.
pub fn render_range(engine: &mut Engine, id: usize) -> (i32, i32, bool) {
    let frame = engine.graph.frame;
    if !adam_render::write_is_seq(engine, id) {
        return (frame.max(1), frame.max(1), false);
    }
    match adam_render::farm::write_range(engine, id) {
        Some((a, b)) => (a, b, true),
        None => (frame.max(1), frame.max(1), false),
    }
}

/// Every enabled Write of the scene: the list of a render of all of them (the background
/// render's, `App::start_background_renders`).
pub fn enabled_writes(engine: &Engine) -> Vec<usize> {
    engine.graph.ids().filter(|&i| engine.graph.get(i).is_some_and(|n| matches!(n.kind, NodeKind::Write { .. }) && !n.disabled)).collect()
}

/// Frames of a sequence pattern on disk, one listing of its folder, names compared without case:
/// a case-insensitive server (a NAS over SMB) replaces `SHOT.0001.EXR` when `shot.####.exr`
/// renders, which `seq::scan_frames` (case-sensitive off Windows) would not count. A false
/// positive only costs a refusal too many.
fn frames_ignoring_case(pattern: &str) -> Vec<i32> {
    let pattern = pattern.replace('\\', "/");
    let (dir, name) = pattern.rsplit_once('/').unwrap_or((".", &pattern));
    let dir = if dir.is_empty() || dir.ends_with(':') { format!("{dir}/") } else { dir.to_string() };
    let Some(t) = adam_engine::seq::frame_token(name) else { return Vec::new() };
    let (pre, suf) = (name[..t.start].to_lowercase(), name[t.end..].to_lowercase());
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let n = e.file_name().to_string_lossy().to_lowercase();
            let mid = n.strip_prefix(&pre)?.strip_suffix(&suf)?;
            // the number as the render writes it (padding, sign), not any run of digits
            let frame: i32 = mid.parse().ok()?;
            (adam_engine::seq::frame_number(frame, t.pad) == mid).then_some(frame)
        })
        .collect()
}

/// Output files of a render already on disk: for a sequence pattern, its frames in
/// `first..=last` found by one listing of its folder (`frames_ignoring_case`), never one test
/// per frame; for a still or a clip, 1 when the file exists, else 0.
pub fn existing_outputs(output: &str, first: i32, last: i32) -> usize {
    if adam_engine::seq::is_pattern(output) {
        let mut frames = frames_ignoring_case(output);
        frames.sort_unstable();
        frames.dedup();
        frames.iter().filter(|f| (first..=last).contains(f)).count()
    } else {
        usize::from(std::path::Path::new(output).is_file())
    }
}

/// The Writes of a render an agent asks for (`id`; None: every enabled Write, as the
/// background render takes them) whose render would replace files, on the output path and the
/// frames the render itself uses (`write_output_template`, `render_range`). A Write with Skip
/// existing replaces nothing: never listed.
pub fn render_overwrites(engine: &mut Engine, id: Option<usize>) -> Vec<Overwrite> {
    let ids = id.map_or_else(|| enabled_writes(engine), |i| vec![i]);
    let mut found = Vec::new();
    for id in ids {
        let Some(node) = engine.graph.get(id) else { continue };
        if adam_render::farm::skips_existing(&node.kind) {
            continue;
        }
        let write = node.name.clone();
        let Ok(output) = adam_render::write_output_template(engine, id) else { continue };
        let (first, last, _) = render_range(engine, id);
        let files = existing_outputs(&output, first, last);
        if files > 0 {
            let dir = output.replace('\\', "/").rsplit_once('/').map_or(".", |(d, _)| d).to_string();
            found.push(Overwrite { write, dir, files });
        }
    }
    found
}

/// The `render` tool's refusal (English, for the agent): each Write with its folder and its
/// number of files, nothing rendered, and what to do instead: ask the user to start the render
/// (Render menu, F7), or point the Write at a new name.
pub fn overwrite_refusal(found: &[Overwrite]) -> String {
    let list: Vec<String> = found.iter().map(|o| format!("{} ({} file(s) in {})", o.write, o.files, o.dir)).collect();
    format!(
        "Render refused, nothing was rendered: it would replace existing files: {}. Ask the user to start this render themselves (Render menu, F7), or point the Write at a new name.",
        list.join("; ")
    )
}

/// The only decision on a render an agent asks for, on the scene as it is at the call: when
/// `render_overwrites` lists a Write, `Err(overwrite_refusal)` and no Write starts; else
/// `Ok(the Writes to start)`: `[id]`, or for None every enabled Write (the list
/// `start_background_renders` takes). Called twice: by the `render` tool's answer and again by
/// `App::start_agent_render` when the render would start, on the Write's path as it is then.
pub fn agent_render_plan(engine: &mut Engine, id: Option<usize>) -> Result<Vec<usize>, String> {
    let found = render_overwrites(engine, id);
    if !found.is_empty() {
        return Err(overwrite_refusal(&found));
    }
    Ok(id.map_or_else(|| enabled_writes(engine), |i| vec![i]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use adam_engine::NodeKind;
    use std::path::{Path, PathBuf};

    fn engine() -> Engine {
        adam_render::headless_engine(256).expect("a headless engine (graphics card or lavapipe)").0
    }

    fn fresh_dir(test: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("adam_view_render_guard_tests_{test}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn fwd(p: &Path) -> String {
        p.to_string_lossy().replace('\\', "/")
    }

    fn put(file: &Path) {
        std::fs::write(file, b"kept").unwrap();
    }

    /// A Write into `path` (no extension), `range` 1 sequence, 2 still, 3 own frames `first` to `last`.
    fn add_write(e: &mut Engine, name: &str, path: &str, format: &str, range: u8, first: i32, last: i32, skip_existing: bool) -> usize {
        let kind = NodeKind::Write {
            path: path.to_string(),
            format: format.into(),
            display: String::new(),
            view: String::new(),
            extra: String::new(),
            proj_id: 0,
            cam_id: 2,
            follow_viewer: false,
            range,
            exr_compression: String::new(),
            out_space: String::new(),
            custom_first: first,
            custom_last: last,
            skip_existing,
            keep_source: false,
        };
        e.graph.add(name, kind, vec![None], [0.0, 0.0])
    }

    fn output_file(e: &Engine, w: usize, frame: i32) -> PathBuf {
        adam_render::resolve_path(&adam_render::write_output_template(e, w).unwrap(), frame)
    }

    /// Frames `frames` of `dir/shot.####.exr` on disk; returns the pattern.
    fn frames_on_disk(dir: &Path, frames: &[i32]) -> String {
        for f in frames {
            put(&dir.join(format!("shot.{f:04}.exr")));
        }
        format!("{}/shot.####.exr", fwd(dir))
    }

    #[test]
    fn a_sequence_counts_its_frames_inside_the_range_only() {
        let dir = fresh_dir("count");
        let pattern = frames_on_disk(&dir, &[1, 2, 3, 10, 11]);
        assert_eq!(existing_outputs(&pattern, 1, 3), 3);
    }

    #[test]
    fn a_sequence_with_no_frame_on_disk_counts_zero() {
        let dir = fresh_dir("none");
        assert_eq!(existing_outputs(&format!("{}/shot.####.exr", fwd(&dir)), 1, 5), 0);
    }

    #[test]
    fn a_missing_folder_counts_zero() {
        let dir = fresh_dir("missing_folder");
        assert_eq!(existing_outputs(&format!("{}/nope/shot.####.exr", fwd(&dir)), 1, 5), 0);
        assert_eq!(existing_outputs(&format!("{}/nope/still.exr", fwd(&dir)), 1, 1), 0);
    }

    #[test]
    fn a_range_whose_first_is_after_its_last_counts_zero() {
        let dir = fresh_dir("reversed");
        let pattern = frames_on_disk(&dir, &[1, 2, 3]);
        assert_eq!(existing_outputs(&pattern, 3, 1), 0);
    }

    #[test]
    fn files_of_another_name_or_extension_are_not_counted() {
        let dir = fresh_dir("other_names");
        let pattern = frames_on_disk(&dir, &[1]);
        put(&dir.join("other.0002.exr"));
        put(&dir.join("shot.0003.png"));
        put(&dir.join("shot.notes.exr"));
        assert_eq!(existing_outputs(&pattern, 1, 5), 1);
    }

    #[test]
    fn frames_whose_name_differs_by_case_are_counted_once_each() {
        let dir = fresh_dir("case");
        put(&dir.join("SHOT.0001.EXR"));
        put(&dir.join("Shot.0002.exr"));
        put(&dir.join("shot.0002.EXR"));
        assert_eq!(existing_outputs(&format!("{}/shot.####.exr", fwd(&dir)), 1, 5), 2);
    }

    #[test]
    fn a_still_or_a_clip_counts_one_when_present_and_zero_when_absent() {
        let dir = fresh_dir("still");
        let still = format!("{}/still.exr", fwd(&dir));
        let clip = format!("{}/clip.mp4", fwd(&dir));
        assert_eq!((existing_outputs(&still, 1, 1), existing_outputs(&clip, 1, 50)), (0, 0));
        put(&dir.join("still.exr"));
        put(&dir.join("clip.mp4"));
        assert_eq!((existing_outputs(&still, 1, 1), existing_outputs(&clip, 1, 50)), (1, 1));
    }

    #[test]
    fn a_write_with_skip_existing_is_never_listed() {
        let dir = fresh_dir("skip");
        let mut e = engine();
        let w = add_write(&mut e, "Comp", &format!("{}/comp", fwd(&dir)), "exr16", 3, 1, 3, true);
        put(&output_file(&e, w, 1));
        put(&output_file(&e, w, 2));
        assert_eq!(render_overwrites(&mut e, Some(w)), vec![]);
    }

    #[test]
    fn of_two_writes_only_the_one_that_would_overwrite_is_listed() {
        let dir = fresh_dir("two");
        let mut e = engine();
        let _fresh = add_write(&mut e, "Fresh", &format!("{}/fresh", fwd(&dir)), "exr16", 3, 1, 3, false);
        let delivered = add_write(&mut e, "Delivered", &format!("{}/delivered", fwd(&dir)), "exr16", 3, 1, 3, false);
        put(&output_file(&e, delivered, 2));
        put(&output_file(&e, delivered, 3));
        let found = render_overwrites(&mut e, None);
        assert_eq!(found, vec![Overwrite { write: "Delivered".into(), dir: fwd(&dir), files: 2 }]);
    }

    #[test]
    fn frames_of_a_write_outside_its_range_do_not_overwrite() {
        let dir = fresh_dir("outside");
        let mut e = engine();
        let w = add_write(&mut e, "Comp", &format!("{}/comp", fwd(&dir)), "exr16", 3, 1, 3, false);
        put(&output_file(&e, w, 7));
        assert_eq!(render_overwrites(&mut e, Some(w)), vec![]);
    }

    #[test]
    fn the_refusal_names_the_write_the_folder_the_count_f7_and_a_new_name() {
        let r = overwrite_refusal(&[Overwrite { write: "Comp".into(), dir: "/x/out".into(), files: 12 }]);
        for part in ["Comp", "/x/out", "12", "F7", "new name"] {
            assert!(r.contains(part), "{part} missing from: {r}");
        }
    }

    #[test]
    fn a_plan_of_every_write_with_no_write_starts_nothing() {
        assert_eq!(agent_render_plan(&mut engine(), None), Ok(vec![]));
    }

    #[test]
    fn a_still_write_range_is_the_current_frame_alone() {
        let dir = fresh_dir("range_still");
        let mut e = engine();
        let w = add_write(&mut e, "Still", &format!("{}/still", fwd(&dir)), "exr16", 2, 0, 0, false);
        assert_eq!(render_range(&mut e, w), (1, 1, false));
    }

    #[test]
    fn a_write_with_its_own_frames_renders_them() {
        let dir = fresh_dir("range_own");
        let mut e = engine();
        let w = add_write(&mut e, "Comp", &format!("{}/comp", fwd(&dir)), "exr16", 3, 5, 9, false);
        assert_eq!(render_range(&mut e, w), (5, 9, true));
    }
}

#[cfg(test)]
#[path = "../tests/invariants/render_guard.rs"]
mod invariants;

#[cfg(test)]
#[path = "../tests/invariants/render_guard_plan.rs"]
mod invariants_plan;
