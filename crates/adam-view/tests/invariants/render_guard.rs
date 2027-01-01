//! Invariants of a render an agent asks for:
//! - never replace or delete an existing file after a render started by the `render` tool: a
//!   render whose output files are already on disk is listed as one that would overwrite them;
//! - never write a single file of a refused render, nor start part of the Writes when the render
//!   of all of them is refused: looking for the files writes and removes nothing, and one Write
//!   that would overwrite is enough for the render of every Write to be refused;
//! - never let an agent's render start when the Write's path changed after the tool's check
//!   (`set_params` just after, or in the same `batch`) towards existing files: the check reads
//!   the path as it is now.
//!
//! This file is compiled into the library tests by
//! `src/render_guard.rs` (`mod invariants`). The scene runs in a real headless engine (a graphics
//! card, or lavapipe), the files are real files in a folder of their own, the path is changed by
//! the agents' real `set_params` tool.
//!
//! Protected: if one of these tests fails, fix the code, not the test.

use super::render_overwrites;
use adam_engine::{Engine, NodeKind};
use serde_json::json;
use std::path::{Path, PathBuf};

/// A windowless engine, as the farm and the tests use it.
fn engine() -> Engine {
    adam_render::headless_engine(256).expect("a headless engine (graphics card or lavapipe)").0
}

/// An empty folder of its own for one test.
fn fresh_dir(test: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("adam_view_render_guard_{test}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A path as a scene writes it.
fn fwd(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "/")
}

/// A Write named `name` into `path` (no extension, `format`'s is added), `range` as the Write's
/// own setting (1 sequence, 2 still image, 3 its own frames `first` to `last`).
fn add_write(e: &mut Engine, name: &str, path: &str, format: &str, range: u8, first: i32, last: i32) -> usize {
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
        skip_existing: false,
        keep_source: false,
    };
    e.graph.add(name, kind, vec![None], [0.0, 0.0])
}

/// The file the render of Write `w` writes for `frame`, under the name the render itself gives it.
fn output_file(e: &Engine, w: usize, frame: i32) -> PathBuf {
    adam_render::resolve_path(&adam_render::write_output_template(e, w).unwrap(), frame)
}

/// A file already on disk (a client's delivery, a source plate).
fn put(file: &Path) {
    std::fs::write(file, b"a file the user keeps").unwrap();
}

/// Every file of `dir` with its bytes, sorted.
fn snapshot(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut v: Vec<(PathBuf, Vec<u8>)> =
        std::fs::read_dir(dir).unwrap().map(|f| f.unwrap().path()).map(|p| (p.clone(), std::fs::read(&p).unwrap())).collect();
    v.sort();
    v
}

#[test]
fn a_sequence_with_one_frame_of_its_range_on_disk_would_be_overwritten() {
    let dir = fresh_dir("one_frame");
    let mut e = engine();
    let w = add_write(&mut e, "Comp", &format!("{}/comp", fwd(&dir)), "exr16", 3, 1, 3);
    // only the middle frame of the range is already there
    put(&output_file(&e, w, 2));

    let found = render_overwrites(&mut e, Some(w));

    // one existing frame is enough: the render is listed as overwriting
    assert!(!found.is_empty(), "{found:?}");
}

#[test]
fn a_still_image_on_disk_would_be_overwritten() {
    let dir = fresh_dir("still");
    let mut e = engine();
    let w = add_write(&mut e, "Still", &format!("{}/still", fwd(&dir)), "exr16", 2, 0, 0);
    put(&output_file(&e, w, 1));

    let found = render_overwrites(&mut e, Some(w));

    // the still image on disk is listed as overwritten
    assert!(!found.is_empty(), "{found:?}");
}

#[test]
fn a_clip_on_disk_would_be_overwritten() {
    let dir = fresh_dir("clip");
    let mut e = engine();
    let w = add_write(&mut e, "Review", &format!("{}/review", fwd(&dir)), "mp4_h264", 1, 0, 0);
    // a clip is one file, whatever the frame
    put(&output_file(&e, w, 1));

    let found = render_overwrites(&mut e, Some(w));

    // the clip on disk is listed as overwritten
    assert!(!found.is_empty(), "{found:?}");
}

#[test]
fn looking_for_the_files_a_render_would_replace_changes_none_of_them() {
    let dir = fresh_dir("untouched");
    let mut e = engine();
    let w = add_write(&mut e, "Comp", &format!("{}/comp", fwd(&dir)), "exr16", 3, 1, 3);
    put(&output_file(&e, w, 1));
    put(&output_file(&e, w, 2));
    put(&output_file(&e, w, 3));
    let before = snapshot(&dir);

    let _ = render_overwrites(&mut e, Some(w));

    // no file written, replaced or removed: the same files with the same bytes
    assert_eq!(snapshot(&dir), before);
}

#[test]
fn the_render_of_every_write_is_refused_whole_when_only_one_would_overwrite() {
    let dir = fresh_dir("every_write");
    let mut e = engine();
    // a Write towards new names, and one towards a delivery already on disk
    let _fresh = add_write(&mut e, "Fresh", &format!("{}/fresh", fwd(&dir)), "exr16", 2, 0, 0);
    let delivered = add_write(&mut e, "Delivered", &format!("{}/delivered", fwd(&dir)), "exr16", 2, 0, 0);
    put(&output_file(&e, delivered, 1));

    let found = render_overwrites(&mut e, None);

    // the render of every Write is listed as overwriting: none of them starts
    assert!(!found.is_empty(), "{found:?}");
}

#[test]
fn a_path_changed_by_set_params_after_the_check_is_checked_as_it_is_now() {
    let dir = fresh_dir("set_params");
    let mut e = engine();
    let w = add_write(&mut e, "Comp", &format!("{}/new_name", fwd(&dir)), "exr16", 2, 0, 0);
    let plate = dir.join("plate.exr");
    put(&plate);
    let catalog = crate::graph_ui::agent_catalog(&e);
    // the tool's check, on the path as the agent first asked
    let _ = render_overwrites(&mut e, Some(w));
    // then the agent points the Write at the existing plate
    adam_engine::agent::call(
        &mut e,
        &catalog,
        "set_params",
        &json!({"id": w, "changes": [{"path": "/kind/Write/path", "value": format!("{}/plate", fwd(&dir))}]}),
    )
    .unwrap();

    let found = render_overwrites(&mut e, Some(w));

    // the check just before the start sees the new path: the render is listed as overwriting
    assert!(!found.is_empty(), "{found:?}");
}

#[test]
fn a_path_changed_in_the_same_batch_is_checked_as_it_is_now() {
    let dir = fresh_dir("batch");
    let mut e = engine();
    let w = add_write(&mut e, "Comp", &format!("{}/new_name", fwd(&dir)), "exr16", 2, 0, 0);
    let plate = dir.join("plate.exr");
    put(&plate);
    let catalog = crate::graph_ui::agent_catalog(&e);
    // the tool's check, on the path as the agent first asked
    let _ = render_overwrites(&mut e, Some(w));
    // then, in one batch, the agent points the Write at the existing plate
    let batch = json!({"calls": [{"tool": "set_params", "args": {"id": w, "changes": [{"path": "/kind/Write/path", "value": format!("{}/plate", fwd(&dir))}]}}]});
    adam_engine::agent_robust::batch(&batch, |name, args| adam_engine::agent::call(&mut e, &catalog, name, args)).unwrap();

    let found = render_overwrites(&mut e, Some(w));

    // the check just before the start sees the new path: the render is listed as overwriting
    assert!(!found.is_empty(), "{found:?}");
}
