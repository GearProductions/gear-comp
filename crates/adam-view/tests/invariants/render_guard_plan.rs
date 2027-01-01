//! Invariants of the decision on a render an agent asks for, `render_guard::agent_render_plan`:
//! - never start an agent's render, at the tool's answer or at the start, other than by the
//!   decision of `agent_render_plan`: refused when a file on disk would be replaced, else exactly
//!   the Writes to start;
//! - never replace an existing file after a render started by the `render` tool;
//! - never start part of the Writes when the render of all of them is refused;
//! - never let an agent's render start when the Write's path changed after the tool's check
//!   towards existing files: the decision, taken again at the start, reads the path as it is then.
//!
//! What the window does with the decision (that it calls it at both moments and follows it) needs
//! the whole window, `App`: left to the review, as the note says.
//!
//! This file is compiled into the library tests by
//! `src/render_guard.rs` (`mod invariants_plan`). The scene runs in a real headless engine (a
//! graphics card, or lavapipe), the files are real files in a folder of their own, the path is
//! changed by the agents' real `set_params` tool.
//!
//! Protected: if one of these tests fails, fix the code, not the test.

use super::agent_render_plan;
use adam_engine::{Engine, NodeKind};
use serde_json::json;
use std::path::{Path, PathBuf};

/// A windowless engine, as the farm and the tests use it.
fn engine() -> Engine {
    adam_render::headless_engine(256).expect("a headless engine (graphics card or lavapipe)").0
}

/// An empty folder of its own for one test.
fn fresh_dir(test: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("adam_view_render_plan_{test}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A path as a scene writes it.
fn fwd(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "/")
}

/// A Write named `name` into `path` (no extension, the format's is added), its own frames
/// `first` to `last` (range 3), or a still image (range 2); `skip_existing` as its setting.
fn add_write(e: &mut Engine, name: &str, path: &str, range: u8, first: i32, last: i32, skip_existing: bool) -> usize {
    let kind = NodeKind::Write {
        path: path.to_string(),
        format: "exr16".into(),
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

/// The file the render of Write `w` writes for `frame`, under the name the render itself gives it.
fn output_file(e: &Engine, w: usize, frame: i32) -> PathBuf {
    adam_render::resolve_path(&adam_render::write_output_template(e, w).unwrap(), frame)
}

/// A file already on disk (a client's delivery, a source plate).
fn put(file: &Path) {
    std::fs::write(file, b"a file the user keeps").unwrap();
}

#[test]
fn an_agent_render_towards_an_empty_folder_starts_its_write() {
    let dir = fresh_dir("empty");
    let mut e = engine();
    let w = add_write(&mut e, "Comp", &format!("{}/comp", fwd(&dir)), 3, 1, 3, false);

    let plan = agent_render_plan(&mut e, Some(w));

    // nothing on disk: the render starts, that Write alone
    assert_eq!(plan, Ok(vec![w]));
}

#[test]
fn an_agent_render_onto_files_on_disk_is_refused_and_names_the_write() {
    let dir = fresh_dir("present");
    let mut e = engine();
    let w = add_write(&mut e, "Comp", &format!("{}/comp", fwd(&dir)), 3, 1, 3, false);
    // a frame of the range is already there
    put(&output_file(&e, w, 2));

    let plan = agent_render_plan(&mut e, Some(w));

    // the render is refused: no Write starts
    let refusal = plan.expect_err("a render replacing a file on disk must be refused");
    // the refusal names the Write
    assert!(refusal.contains("Comp"), "{refusal}");
}

#[test]
fn an_agent_render_whose_path_changed_onto_files_after_the_tool_check_is_refused_at_the_start() {
    let dir = fresh_dir("changed");
    let mut e = engine();
    let w = add_write(&mut e, "Comp", &format!("{}/new_name", fwd(&dir)), 2, 0, 0, false);
    put(&dir.join("plate.exr"));
    let catalog = crate::graph_ui::agent_catalog(&e);
    // the tool's answer: the path as the agent first asked leads to no file
    let at_answer = agent_render_plan(&mut e, Some(w));
    // then the agent points the Write at the existing plate
    adam_engine::agent::call(
        &mut e,
        &catalog,
        "set_params",
        &json!({"id": w, "changes": [{"path": "/kind/Write/path", "value": format!("{}/plate", fwd(&dir))}]}),
    )
    .unwrap();

    let at_start = agent_render_plan(&mut e, Some(w));

    // the first decision let the render go
    assert_eq!(at_answer, Ok(vec![w]));
    // the decision taken again at the start sees the new path: refused
    assert!(at_start.is_err(), "{at_start:?}");
}

#[test]
fn an_agent_render_of_every_write_is_refused_whole_when_one_would_overwrite() {
    let dir = fresh_dir("every_write");
    let mut e = engine();
    // a Write towards new names, and one towards a delivery already on disk
    let _fresh = add_write(&mut e, "Fresh", &format!("{}/fresh", fwd(&dir)), 2, 0, 0, false);
    let delivered = add_write(&mut e, "Delivered", &format!("{}/delivered", fwd(&dir)), 2, 0, 0, false);
    put(&output_file(&e, delivered, 1));

    let plan = agent_render_plan(&mut e, None);

    // the render of every Write is refused: none of them starts, not even the fresh one
    let refusal = plan.expect_err("one Write replacing a file must refuse the render of all");
    // the refusal names the Write that would overwrite
    assert!(refusal.contains("Delivered"), "{refusal}");
}

#[test]
fn an_agent_render_of_every_write_starts_every_enabled_write_when_none_would_overwrite() {
    let dir = fresh_dir("all_fresh");
    let mut e = engine();
    let a = add_write(&mut e, "A", &format!("{}/a", fwd(&dir)), 2, 0, 0, false);
    let b = add_write(&mut e, "B", &format!("{}/b", fwd(&dir)), 2, 0, 0, false);
    // a disabled Write is not rendered in the background
    let off = add_write(&mut e, "Off", &format!("{}/off", fwd(&dir)), 2, 0, 0, false);
    e.graph.get_mut(off).unwrap().disabled = true;

    let mut plan = agent_render_plan(&mut e, None).expect("nothing on disk: the render starts");
    plan.sort();

    // exactly the enabled Writes start
    assert_eq!(plan, vec![a, b]);
}

#[test]
fn an_agent_render_with_skip_existing_onto_files_on_disk_starts() {
    let dir = fresh_dir("skip_existing");
    let mut e = engine();
    let w = add_write(&mut e, "Comp", &format!("{}/comp", fwd(&dir)), 3, 1, 3, true);
    // every frame of the range is already there
    put(&output_file(&e, w, 1));
    put(&output_file(&e, w, 2));
    put(&output_file(&e, w, 3));

    let plan = agent_render_plan(&mut e, Some(w));

    // Skip existing replaces nothing: the render starts, that Write alone
    assert_eq!(plan, Ok(vec![w]));
}
