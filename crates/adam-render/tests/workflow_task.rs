//! Add-on Task node running a task of an add-on, end to end on the graphics card (skipped
//! without one). The add-on is a real program, `examples/task_addon.rs`, in a development folder
//! of add-ons: the node's frames go to it in the colour space it takes, what it gives becomes the
//! node's picture, and a run that fails or is stopped leaves nothing behind.

use adam_core::{tile_grid, TileCoord};
use adam_engine::addon_programs::{self, gear_addon_live::job::Listing};
use adam_engine::addons;
use adam_engine::workflow::encode::{self, Encoding};
use adam_engine::workflow::{cache, Range, State, TaskParams, WorkflowParams};
use adam_engine::{anim, ConstantParams, Engine, NodeKind, RGBA};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

const ADDON: &str = "test.tasks";

/// The cache folder is one for the process.
static LOCK: Mutex<()> = Mutex::new(());

fn engine() -> Option<Engine> {
    adam_render::headless_engine(256).ok().map(|(e, _, _)| e)
}

/// Installs the add-on for this process, and gives what it says it can do.
fn addon() -> (PathBuf, Arc<Listing>) {
    (installed(), addon_programs::jobs_of(ADDON).unwrap().wait_listing().unwrap())
}

/// Installs the add-on for this process, its program not started. The cache is a folder of the
/// test's.
fn installed() -> PathBuf {
    static ROOT: OnceLock<PathBuf> = OnceLock::new();
    let root = ROOT.get_or_init(|| {
        let root = std::env::temp_dir().join(format!("gc-workflow-task-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        // cargo builds a package's examples with its tests, next to them
        let exe = format!("task_addon{}", std::env::consts::EXE_SUFFIX);
        let built = std::env::current_exe().unwrap().parent().unwrap().with_file_name("examples").join(&exe);
        assert!(built.is_file(), "{} is not there: build the examples of adam-render", built.display());
        let dir = root.join("dev").join(ADDON);
        std::fs::create_dir_all(dir.join("bin")).unwrap();
        std::fs::copy(&built, dir.join("bin").join(&exe)).unwrap();
        let key = addons::gear_addon::Platform::current().expect("a platform add-ons know").key();
        let manifest = format!(
            "manifest = 1\n[addon]\nid = \"{ADDON}\"\nname = \"Test tasks\"\nversion = \"1.0.0\"\npublisher = \"Test\"\nlicense = \"MIT\"\ncategory = \"image\"\n\
             [[provides]]\nkind = \"program\"\n[provides.files]\n{key} = \"bin/{exe}\"\n[provides.jobs]\nname = \"Test tasks\"\n\
             [[provides.command]]\nid = \"go\"\nname = \"Go to\"\nsummary = \"Go to a frame\"\n[[provides.command.setting]]\nid = \"frame\"\nname = \"Frame\"\nkind = \"integer\"\n\
             [[provides.command]]\nid = \"stuck\"\nsummary = \"Ask for what only a window has\"\n"
        );
        std::fs::write(dir.join("addon.toml"), manifest).unwrap();
        // the add-ons are read once, from here only: never the computer's own
        let user = root.join("user");
        std::fs::create_dir_all(&user).unwrap();
        std::env::set_var(addons::NONE_ENV, "0");
        std::env::set_var(addons::gear_addon::DEV_VARIABLE, root.join("dev"));
        for var in ["LOCALAPPDATA", "XDG_DATA_HOME", "HOME"] {
            std::env::set_var(var, &user);
        }
        std::env::set_var("GEAR_COMP_CACHE", root.join("cache"));
        root
    });
    assert_eq!(addon_programs::programs().len(), 1, "{:?}", addons::report().skipped);
    root.clone()
}

fn constant(e: &mut Engine, name: &str, color: [f32; 4]) -> usize {
    e.graph.add(name, NodeKind::Constant(Box::new(ConstantParams { color, width: 64, height: 48 })), vec![], [0.0, 0.0])
}

/// The plate of the tests that need one that moves: its red, frame by frame.
const PLATE: [[f32; 4]; 3] = [[0.2, 0.3, 0.1, 1.0], [0.8, 0.3, 0.1, 1.0], [0.5, 0.3, 0.1, 1.0]];

fn moving_plate(e: &mut Engine) -> usize {
    let plate = constant(e, "Plate", PLATE[0]);
    let mut curve = anim::Curve::default();
    for (i, c) in PLATE.iter().enumerate() {
        curve.set_key((i + 1) as f32, c[0]);
    }
    e.graph.get_mut(plate).unwrap().anim.insert("/kind/Constant/color/0".into(), curve);
    plate
}

fn task_node(e: &mut Engine, listing: &Listing, task: &str, inputs: Vec<Option<usize>>) -> usize {
    let t = TaskParams::new(ADDON, listing, task).unwrap();
    let wp = WorkflowParams { task: Some(Box::new(t)), range: Range::Custom { first: 1, last: 2 } };
    e.graph.add("Task", NodeKind::Workflow(Box::new(wp)), inputs, [0.0, 100.0])
}

fn set(e: &mut Engine, node: usize, id: &str, value: serde_json::Value) {
    let Some(NodeKind::Workflow(wp)) = e.graph.get_mut(node).map(|n| &mut n.kind) else { panic!("not a Workflow node") };
    wp.task.as_mut().unwrap().settings.insert(id.into(), value);
    // (the window does it at each repaint: the result's key follows)
    e.graph.rehash(&e.sources);
}

/// Pixel (0, 0) of a node at frame `f`.
fn pixel(e: &mut Engine, node: usize, f: i32) -> [f32; 4] {
    e.set_frame(f);
    e.workflow_refresh();
    e.graph.rehash(&e.sources);
    let (w, h) = e.graph.size(node, &e.sources);
    let (gx, gy) = tile_grid(w, h);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    e.begin_frame();
    let refs = e.eval(node, RGBA, 0, &tiles);
    e.end_frame();
    let words = e.read_tiles_half(&refs);
    adam_engine::vectorblur::vb_raw(false, &words[0], None, 0)
}

fn near(a: [f32; 4], b: [f32; 4]) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() < 2e-3)
}

/// What the task makes of a colour: red and blue swapped in sRGB values, back to ACEScg.
fn swapped(c: [f32; 4]) -> [f32; 4] {
    let mut img = encode::Img::solid(1, 1, c);
    encode::encode(&mut img, Encoding::Srgb, None).unwrap();
    img.rgba.swap(0, 2);
    encode::decode(&mut img, Encoding::Srgb, None).unwrap();
    [img.rgba[0], img.rgba[1], img.rgba[2], img.rgba[3]]
}

/// What a run leaves in the cache beside the results.
fn leftovers(root: &Path) -> Vec<PathBuf> {
    let list = |d: PathBuf| std::fs::read_dir(d).into_iter().flatten().flatten().map(|f| f.path());
    let results = root.join("cache").join("workflows");
    list(results.clone()).filter(|p| p.extension().is_some_and(|e| e == "tmp")).chain(list(results.join("jobs"))).collect()
}

#[test]
fn a_task_of_an_add_on_runs_and_its_result_is_the_nodes_picture() {
    let _g = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (root, listing) = addon();
    let Some(mut e) = engine() else { return };
    let plate = constant(&mut e, "Plate", [0.2, 0.3, 0.1, 1.0]);
    let mut curve = anim::Curve::default();
    curve.set_key(1.0, 0.2);
    curve.set_key(2.0, 0.5);
    e.graph.get_mut(plate).unwrap().anim.insert("/kind/Constant/color/0".into(), curve);
    let node = task_node(&mut e, &listing, "swap", vec![Some(plate)]);

    let details = e.workflow_details(node);
    assert_eq!(details["addon"], ADDON);
    assert_eq!(details["task"], "swap");
    assert_eq!(details["params"][0]["choices"], json!(["Work", "Fail", "Wait"]));
    assert_eq!(details["params"][1]["path"], "/kind/Workflow/task/settings/strength");
    assert_eq!(details["params"][1]["hidden"], true);

    // before the run: the input, and the node says so
    let plates = [[0.2, 0.3, 0.1, 1.0], [0.5, 0.3, 0.1, 1.0]];
    assert!(near(pixel(&mut e, node, 1), plates[0]), "passes through");
    assert!(
        e.workflow_issues(node).iter().any(|i| i.text.contains("not run yet")),
        "{:?}",
        e.workflow_issues(node).iter().map(|i| &i.text).collect::<Vec<_>>()
    );

    e.workflow_blocking = true;
    e.workflow_run(node).unwrap();
    let st = e.workflow_status(node).unwrap();
    assert_eq!(st.state, State::Done, "{}", st.label);
    assert!(st.label.contains("the second pass was skipped"), "the add-on's warning is shown: {}", st.label);
    assert!(!st.label.contains("clipped"), "{}", st.label);
    let (key, first, last) = e.workflow_key(node).unwrap();
    let info = cache::ready(&key).expect("the result is on disk under the node's key");
    assert_eq!((first, last, info.first, info.last, info.width, info.height), (1, 2, 1, 2, 64, 48));
    assert_eq!((info.workflow.as_str(), info.version.as_str()), ("test.tasks/swap", "1.0.0"));
    for (f, c) in [(1, plates[0]), (2, plates[1])] {
        let (got, want) = (pixel(&mut e, node, f), swapped(c));
        assert!(near(got, want), "frame {f}: {got:?}, expected {want:?}");
    }
    assert_eq!(leftovers(&root), Vec::<PathBuf>::new());

    // an extra setting that is only added changes nothing; its value does, and back again
    set(&mut e, node, "strength", json!(1.0));
    assert_eq!(e.workflow_key(node).unwrap().0, key);
    set(&mut e, node, "strength", json!(0.5));
    let details = e.workflow_details(node);
    assert_eq!(details["params"][1]["hidden"], false);
    assert_eq!(details["params"][1]["value"], 0.5);
    assert_ne!(e.workflow_key(node).unwrap().0, key);
    assert!(near(pixel(&mut e, node, 1), plates[0]), "no result for this value: passes through");
    set(&mut e, node, "strength", json!(1.0));
    assert!(near(pixel(&mut e, node, 1), swapped(plates[0])), "the result is found again");

    // more light than the task's space holds: said
    let bright = constant(&mut e, "Bright", [6.0, 6.0, 6.0, 1.0]);
    let node = task_node(&mut e, &listing, "swap", vec![Some(bright)]);
    e.workflow_run(node).unwrap();
    let label = e.workflow_status(node).unwrap().label;
    assert!(label.contains("clipped"), "{label}");
}

#[test]
fn a_mask_goes_to_the_task_and_a_matte_comes_back() {
    let _g = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (_, listing) = addon();
    let Some(mut e) = engine() else { return };
    let plate = constant(&mut e, "Plate", [0.2, 0.3, 0.1, 1.0]);
    let mask = constant(&mut e, "Mask", [0.25, 0.9, 0.9, 1.0]);
    let node = task_node(&mut e, &listing, "matte", vec![Some(plate), Some(mask)]);
    e.workflow_blocking = true;
    e.workflow_run(node).unwrap();
    // half of the mask's first channel, in the four channels
    assert!(near(pixel(&mut e, node, 2), [0.125; 4]), "{:?}", pixel(&mut e, node, 2));
}

/// Two tasks in a chain, as a farm sees them: both are run once, a machine that opens the scene
/// afterwards finds both results at its first look, and a new run of the first makes the second
/// one's result out of date, as it was made from other frames.
#[test]
fn a_chain_is_run_once_and_follows_its_first_result() {
    let _g = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (_, listing) = addon();
    let Some(mut e) = engine() else { return };
    let plate = constant(&mut e, "Plate", [0.23, 0.31, 0.12, 1.0]);
    let first = task_node(&mut e, &listing, "swap", vec![Some(plate)]);
    let second = task_node(&mut e, &listing, "swap", vec![Some(first)]);
    e.graph.rehash(&e.sources);
    let quiet = &mut |_: &str, _: &adam_engine::workflow::WorkflowStatus| {};
    assert_eq!(e.workflow_prepare_upstream(second, quiet).unwrap(), [first, second]);

    let Some(mut other) = engine() else { return };
    other.graph = e.graph.clone();
    other.graph.workflow_ready.clear();
    other.graph.rehash(&other.sources);
    assert_eq!(other.workflow_prepare_upstream(second, quiet).unwrap(), Vec::<usize>::new(), "both results are there");

    e.workflow_blocking = true;
    e.workflow_run(first).unwrap();
    e.workflow_refresh();
    let ready = |e: &Engine, n: usize| e.graph.workflow_ready.get(&n).is_some_and(|s| s.info.is_some());
    assert!(ready(&e, first) && !ready(&e, second), "the second result was made from other frames");
}

#[test]
fn a_run_that_fails_or_is_stopped_leaves_nothing() {
    let _g = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (root, listing) = addon();
    let Some(mut e) = engine() else { return };
    let plate = constant(&mut e, "Plate", [0.21, 0.3, 0.1, 1.0]);
    let node = task_node(&mut e, &listing, "swap", vec![Some(plate)]);
    e.workflow_blocking = true;
    set(&mut e, node, "mode", json!("Fail"));
    let why = e.workflow_run(node).unwrap_err();
    assert!(why.contains("does not fit in memory") && why.contains("take fewer frames"), "{why}");
    assert!(cache::ready(&e.workflow_key(node).unwrap().0).is_none());
    assert_eq!(leftovers(&root), Vec::<PathBuf>::new());

    set(&mut e, node, "mode", json!("Wait"));
    e.workflow_blocking = false;
    e.workflow_run(node).unwrap();
    let t0 = Instant::now();
    while !matches!(e.workflow_status(node).unwrap().state, State::Running { .. }) {
        assert!(t0.elapsed() < Duration::from_secs(60), "{}", e.workflow_status(node).unwrap().label);
        e.workflow_service();
        std::thread::sleep(Duration::from_millis(10));
    }
    e.workflow_cancel(node);
    assert_eq!(e.workflow_wait(node, &mut |_| {}).unwrap_err(), "cancelled");
    assert_eq!(e.workflow_status(node).unwrap().state, State::Cancelled);
    assert_eq!(leftovers(&root), Vec::<PathBuf>::new());

    // the add-on is still there for the next run
    set(&mut e, node, "mode", json!("Work"));
    e.workflow_blocking = true;
    e.workflow_run(node).unwrap();
    assert!(near(pixel(&mut e, node, 1), swapped([0.21, 0.3, 0.1, 1.0])));
}

/// A result once on disk: held past the ends of its range, forgotten by the node when a setting
/// changes, replaced when the task runs again (here or in another program).
#[test]
fn a_result_is_served_until_another_takes_its_place() {
    let _g = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (_, listing) = addon();
    let Some(mut e) = engine() else { return };
    let plate = moving_plate(&mut e);
    let node = task_node(&mut e, &listing, "swap", vec![Some(plate)]);
    e.workflow_blocking = true;
    e.workflow_run(node).unwrap();
    let (key, ..) = e.workflow_key(node).unwrap();
    // at frame 3 the node holds its result's last frame while the plate has moved on
    assert!(near(pixel(&mut e, plate, 3), PLATE[2]));
    assert!(near(pixel(&mut e, node, 3), swapped(PLATE[1])), "held at the range's end");
    assert_eq!(e.graph.layers(node, &e.sources).iter().map(|l| l.name.as_str()).collect::<Vec<_>>(), ["rgba"]);
    assert!(e.workflow_issues(node).is_empty(), "{:?}", e.workflow_issues(node));

    // a setting changes: another key, nothing on disk for it, the input passes through again
    set(&mut e, node, "strength", json!(0.25));
    assert!(near(pixel(&mut e, node, 3), PLATE[2]), "passes through");
    assert_ne!(e.workflow_key(node).unwrap().0, key);
    let catalog = vec![("Add-on Task", NodeKind::Workflow(Box::default()))];
    let d = adam_engine::agent::call(&mut e, &catalog, "node_details", &json!({"id": node})).unwrap();
    assert_eq!(d["workflow"]["ready"], json!(false));
    let s = adam_engine::agent::call(&mut e, &catalog, "workflow_status", &json!({"id": node})).unwrap();
    assert_eq!(s["status"]["state"], json!("done"));

    // a run superseded by another is forgotten at once (one run per node); the new one ends well
    e.workflow_blocking = false;
    e.workflow_run(node).unwrap();
    e.workflow_run(node).unwrap();
    assert_eq!(e.workflow_statuses().len(), 1, "one run per node");
    e.workflow_wait(node, &mut |_| {}).unwrap();
    assert_eq!(e.workflow_status(node).map(|s| s.state), Some(State::Done));
    let (key, ..) = e.workflow_key(node).unwrap();
    let job_a = cache::ready(&key).expect("result on disk").job_id.clone();
    assert!(near(pixel(&mut e, node, 3), swapped(PLATE[1])));
    let opened = |e: &Engine| {
        e.sources.iter().position(|s| !s.is_missing() && s.name.replace('\\', "/").contains(&key)).expect("the served frame is an opened source")
    };
    let src_a = opened(&e);

    // the same key run again (Run pressed again): the new frames are served, not the old ones
    e.workflow_blocking = true;
    e.workflow_run(node).unwrap();
    let job_b = cache::ready(&key).expect("result on disk").job_id.clone();
    assert_ne!(job_a, job_b, "another run under the same key");
    assert!(e.sources[src_a].is_missing(), "the old frames were retired");
    assert!(near(pixel(&mut e, node, 3), swapped(PLATE[1])), "served from the new files");

    // the cache rewritten by someone else (the farm, another Gear Comp): the opened frames are
    // retired as soon as the node sees the new run's id
    let src_b = opened(&e);
    let dir = cache::dir(&key);
    let mut info = cache::read_info(&dir).unwrap();
    info.job_id = "elsewhere".into();
    cache::write_info(&dir, &info).unwrap();
    cache::refresh(&key);
    assert!(near(pixel(&mut e, node, 3), swapped(PLATE[1])));
    assert!(e.sources[src_b].is_missing(), "frames of the previous run retired on the id change");
    assert_eq!(e.graph.workflow_ready[&node].info.as_ref().map(|i| i.job_id.as_str()), Some("elsewhere"));

    // a run whose scene is in another tab goes on: served with its scene only, its outcome kept
    // for it
    let (first, other) = (e.scene_session, e.scene_session + 1_000_000);
    set(&mut e, node, "strength", json!(0.25));
    e.workflow_blocking = false;
    e.workflow_run(node).unwrap();
    e.open_sessions = vec![first, other];
    let here = std::mem::take(&mut e.graph);
    e.scene_session = other;
    assert!(e.workflow_service() && e.workflow_statuses().is_empty() && e.workflows_of(first));
    e.graph = here;
    e.scene_session = first;
    e.workflow_wait(node, &mut |_| {}).unwrap();
    assert!(e.workflow_status(node).is_some_and(|s| s.state == State::Done));
    e.scene_session = other;
    assert!(e.workflow_status(node).is_none(), "not the outcome of the same node in another scene");
    e.scene_session = first;
    e.open_sessions.clear();

    // a run started on a scene that is replaced (File > New / Open) is dropped
    set(&mut e, node, "mode", json!("Wait"));
    e.workflow_run(node).unwrap();
    assert_eq!(e.workflow_statuses().len(), 1);
    e.new_scene_session();
    assert!(!e.workflow_service(), "nothing left to serve");
    assert!(e.workflow_statuses().is_empty(), "the run of the other scene is gone");
    assert!(e.workflow_status(node).is_none(), "no outcome recorded for it");
}

/// A task that enlarges: the node has its result's size.
#[test]
fn a_result_of_another_size_keeps_its_size() {
    let _g = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (_, listing) = addon();
    let Some(mut e) = engine() else { return };
    let plate = moving_plate(&mut e);
    let node = task_node(&mut e, &listing, "double", vec![Some(plate)]);
    e.set_frame(1);
    assert_eq!(e.graph.size(node, &e.sources), (64, 48), "before the run: the plate's size");
    e.workflow_blocking = true;
    e.workflow_run(node).unwrap();
    let info = cache::ready(&e.workflow_key(node).unwrap().0).expect("result on disk");
    assert_eq!((info.width, info.height, info.frames()), (128, 96, 2));
    assert!(near(pixel(&mut e, node, 2), PLATE[1]));
    assert_eq!(e.graph.size(node, &e.sources), (128, 96));
}

/// An agent lists the add-ons' commands and runs one, which itself asks Gear Comp to go to a
/// frame and waits for it to be there: answered here, with no window.
#[test]
fn an_agent_runs_a_command_of_an_add_on() {
    let _g = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    addon();
    let Some(mut e) = engine() else { return };
    let mut call = |tool: &str, args: serde_json::Value| adam_engine::agent::call(&mut e, &Vec::new(), tool, &args);
    let list = call("addon_commands", json!({})).unwrap();
    let first = &list["addons"][0];
    assert_eq!((&first["id"], &first["commands"][0]["name"]), (&json!(ADDON), &json!("go")), "{list}");
    assert_eq!(first["commands"][0]["schema"]["required"], json!(["frame"]), "{list}");
    assert_eq!(addon_programs::programs()[0].menu_commands().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["Go to"]);
    let mut run = |command: &str, arguments: serde_json::Value| call("addon_command", json!({"addon": ADDON, "command": command, "arguments": arguments}));
    assert_eq!(run("go", json!({"frame": 12})), Ok(json!({"at": 12, "session": 1})));
    for (command, args, code) in [("go", json!({}), "bad_argument: "), ("nope", json!({}), "unknown_command: "), ("stuck", json!({}), "no_window: ")] {
        let why = run(command, args).unwrap_err();
        assert!(why.starts_with(code), "{why}");
    }
    // started again, the program has lost what it held: the number says so
    addon_programs::session_of(ADDON).unwrap().restart();
    assert_eq!(run("go", json!({"frame": 12})), Ok(json!({"at": 12, "session": 2})));
    assert_eq!(addon_programs::sessions(), json!([{"id": ADDON, "session": 2}]));
    let batch = call("batch", json!({"calls": [{"tool": "addon_command", "args": {"addon": ADDON, "command": "go", "arguments": {"frame": 3}}}]})).unwrap();
    assert_eq!((&batch["failed"], e.graph.frame), (&json!(1), 12), "{batch}");
}

/// An agent gives an empty node its task: node_details lists what the add-ons offer, set_params
/// takes one of them, and the node has its inputs and settings.
#[test]
fn an_agent_gives_a_node_its_task() {
    let _g = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    addon();
    let Some(mut e) = engine() else { return };
    let catalog = vec![("Add-on Task", NodeKind::Workflow(Box::default()))];
    let node = e.graph.add("AI", NodeKind::Workflow(Box::default()), vec![None], [0.0, 0.0]);
    assert!(e.workflow_run(node).unwrap_err().contains("choose what the node does"));
    assert!(e.workflow_issues(node)[0].text.contains("choose what it does"));
    let mut call = |tool: &str, args: serde_json::Value| adam_engine::agent::call(&mut e, &catalog, tool, &args).unwrap();
    let d = call("node_details", json!({"id": node}));
    let offered = &d["workflow"]["offered"][0];
    assert_eq!((&offered["addon"], &offered["tasks"][1]["task"]), (&json!(ADDON), &json!("matte")), "{d}");
    call("set_params", json!({"id": node, "changes": [{"path": "/kind/Workflow/task", "value": {"addon": ADDON, "task": "matte"}}]}));
    let d = call("node_details", json!({"id": node}));
    assert_eq!(d["workflow"]["inputs"].as_array().map(Vec::len), Some(2), "{d}");
    assert_eq!(e.graph.get(node).unwrap().inputs.len(), 2);
    assert_eq!(e.graph.get(node).unwrap().kind.input_names(), ["clip", "mask"]);
}

/// The first thing asked of the add-on is what a task takes: its program is still starting.
#[test]
fn a_task_given_by_a_tool_brings_its_inputs_at_once() {
    let _g = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    installed();
    let Some(mut e) = engine() else { return };
    let catalog = vec![("Add-on Task", NodeKind::Workflow(Box::default()))];
    let (plate, mask) = (constant(&mut e, "Plate", PLATE[0]), constant(&mut e, "Mask", PLATE[1]));
    let node = e.graph.add("AI", NodeKind::Workflow(Box::default()), vec![Some(plate)], [0.0, 0.0]);
    let give = |e: &mut Engine, addon: &str, task: &str| {
        let changes = json!([{"path": "/kind/Workflow/task", "value": {"addon": addon, "task": task}}]);
        adam_engine::agent::call(e, &catalog, "set_params", &json!({"id": node, "changes": changes}))
    };
    let inputs = |e: &Engine| e.graph.get(node).unwrap().inputs.clone();

    // a window is not held up: refused until the add-on has answered, the node left as it was
    let t0 = Instant::now();
    while let Err(why) = give(&mut e, ADDON, "matte") {
        assert!(why.contains("ask again in a moment"), "{why}");
        assert_eq!(inputs(&e), [Some(plate)]);
        assert!(t0.elapsed() < Duration::from_secs(20), "{why}");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(inputs(&e), [Some(plate), None]);
    adam_engine::agent::call(&mut e, &catalog, "connect", &json!({"from": mask, "to": node, "input": 1})).unwrap();

    // without a window, the answer is waited for
    e.workflow_blocking = true;
    let new = adam_engine::agent::call(&mut e, &catalog, "create_node", &json!({"type": "Add-on Task", "inputs": [plate]})).unwrap();
    let changes = json!([{"path": "/kind/Workflow/task", "value": {"addon": ADDON, "task": "matte"}}]);
    adam_engine::agent::call(&mut e, &catalog, "set_params", &json!({"id": new["id"], "changes": changes})).unwrap();
    adam_engine::agent::call(&mut e, &catalog, "connect", &json!({"from": mask, "to": new["id"], "input": 1})).unwrap();

    // what cannot run is refused, and changes nothing
    assert!(give(&mut e, ADDON, "paint").unwrap_err().contains("paint"));
    assert!(give(&mut e, "test.other", "matte").unwrap_err().contains("not installed"));
    assert_eq!(inputs(&e), [Some(plate), Some(mask)]);

    // the wires follow the inputs' names from one task to the next
    give(&mut e, ADDON, "swap").unwrap();
    assert_eq!(inputs(&e), [Some(plate)]);
    let none = json!([{"path": "/kind/Workflow/task", "value": null}]);
    adam_engine::agent::call(&mut e, &catalog, "set_params", &json!({"id": node, "changes": none})).unwrap();
    assert_eq!(inputs(&e), [Some(plate)]);
}

fn temp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("gc-workflow-task-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn still_png(path: &Path) {
    let mut buf = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut buf, 4, 2);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().unwrap();
        w.write_image_data(&[120; 4 * 2 * 3]).unwrap();
    }
    std::fs::write(path, &buf).unwrap();
}

/// A Write on Auto (range 0) writing a numbered sequence of PNG files.
fn auto_write(e: &mut Engine, d: &str, input: usize) -> usize {
    e.graph.add(
        "Write1",
        NodeKind::Write {
            path: format!("{d}/out.####.png"),
            format: "png8".into(),
            display: String::new(),
            view: String::new(),
            extra: String::new(),
            proj_id: 0,
            cam_id: 2,
            follow_viewer: false,
            range: 0,
            exr_compression: String::new(),
            out_space: String::new(),
            custom_first: 0,
            custom_last: 0,
            skip_existing: false,
            keep_source: false,
        },
        vec![Some(input)],
        [0.0, 200.0],
    )
}

/// One still image through an Add-on Task node over frames 1 to 17 into a Write left on Auto: the
/// node makes a sequence out of the still, so the Write renders its 17 frames (it rendered only
/// the first, the Read upstream being a still), with or without `--frames`, as numbered files.
/// A still straight into a Write, or through a node over one frame, stays one frame.
#[test]
fn auto_write_behind_a_workflow_renders_its_whole_range() {
    use adam_render::farm;
    let _g = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let Some(mut e) = engine() else { return };
    let root = temp("auto_write");
    let d = root.to_string_lossy().replace('\\', "/");
    still_png(&root.join("still.png"));
    let rd = e.graph.add("Read1", NodeKind::read(0, format!("{d}/still.png")), vec![], [0.0, 0.0]);
    let wp = WorkflowParams { range: Range::Custom { first: 1, last: 17 }, task: None };
    let wf = e.graph.add("Task", NodeKind::Workflow(Box::new(wp)), vec![Some(rd)], [0.0, 100.0]);
    let w = auto_write(&mut e, &d, wf);
    e.resolve_reads();

    // the Workflow's own range gives the Write's range, and the Write a sequence
    assert!(e.upstream_is_seq(w));
    assert!(adam_render::write_is_seq(&e, w));
    assert_eq!(e.frame_range_of(w), Some((1, 17)));
    assert_eq!(farm::write_range(&mut e, w), Some((1, 17)));
    let all: Vec<i32> = (1..=17).collect();
    let range = farm::write_range(&mut e, w);
    let none = farm::Options::default();
    assert_eq!(farm::frames_for(&none, range, adam_render::write_is_seq(&e, w)).unwrap(), all);
    let asked = farm::Options { frames: Some("1-17".into()), ..Default::default() };
    assert_eq!(farm::frames_for(&asked, range, adam_render::write_is_seq(&e, w)).unwrap(), all);

    // 17 numbered files, none of them the unnumbered name of a still
    for f in &all {
        e.set_frame(*f);
        e.graph.rehash(&e.sources);
        if let Err(err) = adam_render::render_write(&mut e, w, None, *f) {
            panic!("frame {f}: {err}");
        }
    }
    let written = std::fs::read_dir(&root).unwrap().filter_map(|x| x.ok()).filter(|x| x.file_name().to_string_lossy().starts_with("out.")).count();
    assert_eq!(written, 17);
    assert!(root.join("out.0001.png").exists() && root.join("out.0017.png").exists());

    // a Workflow over one frame: still a still
    if let Some(NodeKind::Workflow(wp)) = e.graph.get_mut(wf).map(|n| &mut n.kind) {
        wp.range = Range::Custom { first: 1, last: 1 };
    }
    assert!(!adam_render::write_is_seq(&e, w));
    // a disabled Workflow does not count
    if let Some(NodeKind::Workflow(wp)) = e.graph.get_mut(wf).map(|n| &mut n.kind) {
        wp.range = Range::Custom { first: 1, last: 17 };
    }
    e.graph.get_mut(wf).unwrap().disabled = true;
    assert!(!adam_render::write_is_seq(&e, w));

    // regression: a still straight into a Write on Auto is one frame, even with --frames
    let w2 = auto_write(&mut e, &d, rd);
    assert!(!adam_render::write_is_seq(&e, w2));
    let range = farm::write_range(&mut e, w2);
    assert_eq!(farm::frames_for(&asked, range, false).unwrap(), vec![1]);
    let _ = std::fs::remove_dir_all(&root);
}

/// The range of a node behind an Add-on Task node over frames 3 to 9 is that range; on Auto the
/// node passes the range of its input through.
#[test]
fn frame_range_through_a_workflow_with_a_custom_range() {
    let _g = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let Some(mut e) = engine() else { return };
    let root = temp("frame_range");
    let d = root.to_string_lossy().replace('\\', "/");
    still_png(&root.join("still.png"));
    let rd = e.graph.add("Read1", NodeKind::read(0, format!("{d}/still.png")), vec![], [0.0, 0.0]);
    let wp = WorkflowParams { range: Range::Custom { first: 3, last: 9 }, task: None };
    let wf = e.graph.add("Task", NodeKind::Workflow(Box::new(wp)), vec![Some(rd)], [0.0, 100.0]);
    let rf = e.graph.add("Reformat1", NodeKind::Dot, vec![Some(wf)], [0.0, 200.0]);
    e.resolve_reads();
    assert_eq!(e.frame_range_of(rf), Some((3, 9)));
    if let Some(NodeKind::Workflow(wp)) = e.graph.get_mut(wf).map(|n| &mut n.kind) {
        wp.range = Range::Auto;
    }
    assert_eq!(e.frame_range_of(rf), None, "a still: no range of its own");
    let _ = std::fs::remove_dir_all(&root);
}

/// Every file of a folder (and its subfolders) copied to `to`: a project moved elsewhere.
fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap().flatten() {
        let p = entry.path();
        if p.is_dir() {
            copy_tree(&p, &to.join(entry.file_name()));
        } else {
            std::fs::copy(&p, to.join(entry.file_name())).unwrap();
        }
    }
}

/// Modified time of every file of a folder, by name.
fn stamps(dir: &Path) -> Vec<(String, std::time::SystemTime)> {
    let mut v: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .map(|e| (e.file_name().to_string_lossy().to_string(), e.metadata().unwrap().modified().unwrap()))
        .collect();
    v.sort();
    v
}

/// Collect next to scene: the result is copied out of the cache beside the saved scene and a Read
/// names it relative to the scene, so the scene opens the frames with the cache emptied, and
/// after its folder moves; collecting again changes nothing, another setting gets its own folder.
#[test]
fn collect_next_to_scene() {
    let _g = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (_, listing) = addon();
    let Some(mut e) = engine() else { return };
    let root = temp("collect");
    let plate = moving_plate(&mut e);
    // a name that is not a file name as it stands
    let wf = task_node(&mut e, &listing, "swap", vec![Some(plate)]);
    e.graph.get_mut(wf).unwrap().name = "AI Refine".into();
    // (a value no other test runs: they share one cache)
    set(&mut e, wf, "strength", json!(0.75));
    e.set_frame(1);
    // nothing in the cache yet
    let err = e.workflow_collect(wf).unwrap_err();
    assert!(err.contains("run the node first") || err.contains("no result key"), "{err}");
    e.workflow_blocking = true;
    e.workflow_run(wf).unwrap();
    assert_eq!(e.workflow_status(wf).unwrap().state, State::Done);
    let (key, _, _) = e.workflow_key(wf).unwrap();

    // a scene never saved: nowhere to copy to
    assert_eq!(e.workflow_collect(wf).unwrap_err(), "save the scene first: the result is copied into a folder beside it");

    let proj = root.join("proj");
    std::fs::create_dir_all(&proj).unwrap();
    let scene = proj.join("shot.adam");
    e.scene_name = scene.to_string_lossy().replace('\\', "/");
    let (rid, dest) = e.workflow_collect(wf).unwrap();
    let folder = format!("AI_Refine_{}", &key[..12]);
    assert_eq!(dest, proj.join("task_results").join(&folder));
    for f in ["f0000.exr", "f0001.exr", "job.json"] {
        assert!(dest.join(f).is_file(), "{f} copied");
    }
    assert_eq!(cache::read_info(&dest).unwrap().key, key);
    let path = match e.graph.get(rid).map(|n| &n.kind) {
        Some(NodeKind::Read { path, frame_offset, .. }) => {
            assert_eq!(*frame_offset, 1, "file frame 0 at the range's first frame");
            path.clone()
        }
        k => panic!("not a Read: {k:?}"),
    };
    assert_eq!(path, format!("./task_results/{folder}/f####.exr"));
    assert_eq!(e.graph.get(rid).unwrap().name, "AI Refine_result");
    let shows = |e: &mut Engine, node: usize| (1..=2).all(|f| near(pixel(e, node, f), swapped(PLATE[f as usize - 1])));
    assert!(shows(&mut e, rid) && shows(&mut e, wf));

    // again, through the agents' tool: the files are left as they are
    let before = stamps(&dest);
    let catalog = vec![("Add-on Task", NodeKind::Workflow(Box::default()))];
    let r = adam_engine::agent::call(&mut e, &catalog, "collect_workflow_result", &json!({"id": wf})).unwrap();
    assert_eq!(r["path"], json!(path));
    assert_eq!(r["frames"], json!(2));
    assert_eq!(PathBuf::from(r["folder"].as_str().unwrap()), dest);
    let rid2 = r["read"].as_u64().unwrap() as usize;
    assert!(matches!(e.graph.get(rid2).map(|n| &n.kind), Some(NodeKind::Read { .. })));
    assert_eq!(stamps(&dest), before, "a second collect changes nothing");
    assert!(adam_engine::agent::call(&mut e, &catalog, "collect_workflow_result", &json!({})).unwrap_err().contains("“id”"));

    // another setting: another key, another folder; the first one untouched
    set(&mut e, wf, "strength", json!(0.8));
    e.workflow_run(wf).unwrap();
    let (key2, _, _) = e.workflow_key(wf).unwrap();
    assert_ne!(key2, key);
    let (_, dest2) = e.workflow_collect(wf).unwrap();
    assert_eq!(dest2, proj.join("task_results").join(format!("AI_Refine_{}", &key2[..12])));
    assert!(dest2.join("f0001.exr").is_file());
    assert_eq!(stamps(&dest), before, "the first variant untouched");
    // the same settings run again (a seed drawn anew keeps the key): a folder of its own too
    let before2 = stamps(&dest2);
    e.workflow_run(wf).unwrap();
    let job = cache::ready(&key2).expect("result on disk").job_id.clone();
    let (_, dest3) = e.workflow_collect(wf).unwrap();
    assert_eq!(dest3, proj.join("task_results").join(format!("AI_Refine_{}_{job}", &key2[..12])));
    assert_eq!(cache::read_info(&dest3).unwrap().job_id, job);
    assert_eq!(stamps(&dest2), before2, "the previous run's copy untouched");

    // offline: both results gone from the cache, the Read still gives the frames
    assert!(e.workflow_forget(wf).unwrap());
    assert!(cache::forget(&key).unwrap());
    assert!(!cache::dir(&key).exists() && !cache::dir(&key2).exists());
    e.clear_cache();
    assert!(shows(&mut e, rid), "offline");

    // the project moved to another folder: the reopened scene finds its frames there
    e.graph.save(&scene).unwrap();
    let moved = root.join("elsewhere").join("proj_v2");
    copy_tree(&proj, &moved);
    let _ = std::fs::remove_dir_all(&proj);
    let missing = adam_render::load_scene(&mut e, &moved.join("shot.adam")).unwrap();
    assert!(missing.is_empty(), "{missing:?}");
    assert!(matches!(e.graph.get(rid).map(|n| &n.kind), Some(NodeKind::Read { path: p, .. }) if *p == path));
    assert!(shows(&mut e, rid), "after the move");
    let moved_key = adam_engine::paths::key(&moved.to_string_lossy());
    assert!(
        e.sources.iter().any(|s| !s.is_missing() && adam_engine::paths::key(&s.name).starts_with(&moved_key)),
        "the frames opened from the moved folder"
    );
    let _ = std::fs::remove_dir_all(&root);
}
