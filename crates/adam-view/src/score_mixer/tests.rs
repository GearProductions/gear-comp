use super::{document::Level, *};
use std::fs;

fn fixture(tag: &str, data: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("adam_mixer_{}_{tag}.json", std::process::id()));
    fs::write(&path, data).unwrap();
    path
}

const MIX: &str = r#" {
  "length": 120, "fps": [24000, 1001], "output": "mix.wav", "math": "portable",
  "recordings": [
    {"file":"..\/audio\/café.wav","frame":0,"offset":35,"source_in":99,"duration_ms":100.00000,"speed":9.50000e-1},
    {"file":"..\/audio\/café.wav","frame":3,"pan":-0.1234567890123456789,"duration_ms":100,"gain_db":0.6500,"muted":false}
  ],
  "cues": [{"frame":0,"hz":401.0472,"duration_ms":90,"gain_db":-19,"seed":858585,"bandwidth_hz":12.02}],
  "gain_db": -1e-1, "room_seconds":1.3, "fade_out_ms": 125
}
"#;

#[test]
fn bow_edits_preserve_unrelated_tokens_in_the_cue_and_its_keys() -> Result<()> {
    let path = fixture("bow_tokens", BOW);
    let mut doc = Document::open(path.clone())?;
    assert_eq!(doc.text(), BOW);
    doc.set_instrument(1, 0, 0.1, false);
    doc.set_instrument(1, 7, -1.02, false);
    assert!(!doc.dirty());
    doc.set_instrument(1, 0, 0.83, false);
    doc.set_instrument(1, 1, 0.45, false);
    doc.set_instrument(1, 2, 412.8, false);
    for speed in [0.7, 0.21, -0.5] {
        doc.set_instrument(1, 7, speed, true);
    }
    doc.end_drag();
    doc.set_instrument(1, 9, 0.34, false);
    doc.set(1, Level { gain: -11., muted: false }, false);
    doc.save()?;
    let expected = BOW
        .replace("4.1e2", "412.8")
        .replace(r#""bow":{"speed""#, r#""bow":{"body_scale": 0.83,"speed""#)
        .replace(r#""grain":null"#, r#""grain":0.45"#)
        .replace(r#"{"at_ms":231"#, r#"{"position": 0.34,"at_ms":231"#)
        .replace("-0.4341", "-0.5")
        .replace("-9.0500", "-11");
    let reopened = Document::open(path.clone())?;
    assert_eq!(reopened.text(), expected);
    assert!(!doc.dirty());
    for _ in 0..6 {
        doc.undo();
    }
    assert!(!doc.can_undo() && doc.dirty());
    assert_eq!(doc.text(), BOW);
    for _ in 0..6 {
        doc.redo();
    }
    assert_eq!(doc.text(), expected);
    assert!(!doc.dirty());
    fs::remove_file(path)?;
    Ok(())
}

const BOW: &str = r#"{
  "fps":[24,1],"length":12,"math":"portable","output":"original.wav",
  "cues":[{"frame":0,"duration_ms":498.123456789012345,"gain_db":-9.0500,"hz":4.1e2,
    "bow":{"speed":0.621,"pressure":0.34,"position":0.136,"grain":null,"seed":123,
      "keys":[{"at_ms":231.0,"hz":412,"pressure":0.31,"speed":-0.4341},
              {"at_ms":357.12345678901,"hz":433,"speed":-0.41,"pressure":0.25}]}}]
}"#;

#[test]
fn edit_bow_preview_unsaved_audio_and_restore_without_opening_a_device() -> Result<()> {
    let path = fixture("bow_controls", BOW);
    let ctx = egui::Context::default();
    let mut editor = Mixer::open(path.clone())?;
    let render = |editor: &mut Mixer| -> Result<Vec<u8>> {
        editor.start(None, true)?;
        Ok(editor.job.take().unwrap().join().unwrap()?.preview.unwrap())
    };
    let original = render(&mut editor)?;
    click(&mut editor, &ctx, &format!("{} 1", t("Edit bow…")));
    assert_eq!(editor.instrument, Some((1, 0)));
    for _ in 0..4 {
        frame(&mut editor, &ctx, vec![]);
    }
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());
    assert_eq!(editor.doc.text(), BOW);
    click(&mut editor, &ctx, t("Bow pressure"));
    assert!(editor.doc.dirty());
    assert_ne!(original, render(&mut editor)?);
    assert_eq!(fs::read_to_string(&path)?, BOW);
    click(&mut editor, &ctx, t("Save"));
    assert_eq!(Document::open(path.clone())?.text(), editor.doc.text());
    click(&mut editor, &ctx, t("Mixer tracks"));
    assert!(editor.instrument.is_none());
    click(&mut editor, &ctx, t("Undo"));
    click(&mut editor, &ctx, t("Save"));
    assert_eq!(original, render(&mut editor)?);
    assert_eq!(fs::read_to_string(&path)?, BOW);
    fs::remove_file(path)?;
    Ok(())
}

#[test]
fn patch_only_changed_fields_and_keep_history_across_save() -> Result<()> {
    let path = fixture("preserve", MIX);
    let mut doc = Document::open(path.clone())?;
    assert_eq!(doc.channels.len(), 4);
    assert_eq!(doc.channels[1].offset, 35);
    assert_eq!(doc.channels[2].label, "../audio/café.wav");
    assert_eq!(doc.text(), MIX);
    for gain in [-2., -4., -13.1] {
        doc.set(2, Level { gain, muted: false }, true);
    }
    doc.end_drag();
    doc.set(3, Level { gain: -19., muted: true }, false);
    doc.set(1, Level { gain: -2.35, muted: true }, false);
    doc.set(0, Level { gain: -1., muted: false }, false);
    doc.save()?;
    assert!(!doc.dirty());
    let reopened = Document::open(path.clone())?;
    let expected = MIX.replace("-1e-1", "-1").replace("0.6500", "-13.1").replace(r#"{"frame":0,"hz""#, r#"{"muted": true,"frame":0,"hz""#).replacen(
        r#"{"file""#,
        r#"{"gain_db": -2.35,"muted": true,"file""#,
        1,
    );
    assert_eq!(reopened.text(), expected);
    assert!(reopened.channels[1].level.muted);
    assert_eq!(reopened.channels[1].level.gain, -2.35);
    for _ in 0..4 {
        doc.undo();
    }
    assert!(doc.dirty());
    assert_eq!(doc.text(), MIX);
    assert!(!doc.can_undo());
    doc.redo();
    assert_eq!(doc.text(), MIX.replace("0.6500", "-13.1"));
    doc.undo();
    doc.save()?;
    assert_eq!(fs::read_to_string(&path)?, MIX);
    fs::remove_file(path)?;
    Ok(())
}

#[test]
fn refuse_an_unrecognised_document_or_a_conflicting_save() -> Result<()> {
    let path = fixture("stale", MIX);
    let mut doc = Document::open(path.clone())?;
    doc.set(1, Level { gain: 33., muted: true }, false);
    assert!(!doc.dirty());
    doc.set(1, Level { gain: 0., muted: true }, false);
    fs::write(&path, "{}")?;
    assert!(doc.save().is_err());
    assert!(doc.dirty());
    assert_eq!(fs::read_to_string(&path)?, "{}");
    assert!(Document::open(path.clone()).is_err());
    fs::remove_file(path)?;
    Ok(())
}

fn frame(editor: &mut Mixer, ctx: &egui::Context, events: Vec<egui::Event>) {
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1024., 720.));
    let input = egui::RawInput { screen_rect: Some(screen), events, ..Default::default() };
    let _ = crate::test_frame(ctx, input, |ui| {
        assert!(!editor.show(ui.ctx()));
    });
}

fn click(editor: &mut Mixer, ctx: &egui::Context, name: &str) {
    for _ in 0..3 {
        frame(editor, ctx, vec![]);
    }
    let at = guide_ui::locate(name).unwrap_or_else(|| panic!("missing {name}")).1.center();
    for pressed in [true, false] {
        let button = egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: egui::Modifiers::NONE };
        frame(editor, ctx, vec![egui::Event::PointerMoved(at), button]);
    }
}

fn drag_control(editor: &mut Mixer, ctx: &egui::Context, name: &str, end: f32) {
    frame(editor, ctx, vec![]);
    let rect = guide_ui::locate(name).unwrap().1;
    frame(editor, ctx, vec![egui::Event::PointerMoved(rect.center())]);
    for (x, pressed) in [(0.4, Some(true)), (0.53, None), (end, None), (end, Some(false))] {
        let pos = egui::pos2(rect.left() + x * rect.width(), rect.center().y);
        let mut events = vec![egui::Event::PointerMoved(pos)];
        if let Some(pressed) = pressed {
            events.push(egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: egui::Modifiers::NONE });
        }
        frame(editor, ctx, events);
    }
}

fn exercise_controls(path: PathBuf) -> Result<()> {
    let ctx = egui::Context::default();
    let mut editor = Mixer::open(path.clone())?;
    let original = editor.doc.text();
    let level = editor.doc.channels[1].level;
    let mute = format!("{} 1", t("Mute"));
    click(&mut editor, &ctx, &mute);
    assert_eq!(editor.doc.channels[1].level, Level { muted: !level.muted, ..level });
    click(&mut editor, &ctx, t("Save"));
    let other = Mixer::open(path.clone())?;
    assert_eq!(other.doc.channels[1].level, editor.doc.channels[1].level);
    click(&mut editor, &ctx, t("Undo"));
    assert_eq!(editor.doc.text(), original);
    click(&mut editor, &ctx, t("Save"));
    assert_eq!(fs::read_to_string(&path)?, original);
    drag_control(&mut editor, &ctx, "1 dB", if level.gain < -24. { 0.84 } else { 0.16 });
    assert_ne!(editor.doc.channels[1].level.gain, level.gain);
    click(&mut editor, &ctx, t("Close"));
    assert!(editor.confirm);
    click(&mut editor, &ctx, t("Cancel"));
    assert!(!editor.confirm);
    click(&mut editor, &ctx, t("Undo"));
    assert_eq!(editor.doc.text(), original);
    assert!(!editor.doc.can_undo());
    if let Some(instrument) = &editor.doc.channels[1].instrument {
        let label = instrument.label();
        let (control, middle) = if label == t("Edit pluck…") { (t("Pitch (Hz)"), 3000.) } else { (t("Body scale"), 1.25) };
        click(&mut editor, &ctx, &format!("{label} 1"));
        assert_eq!(editor.instrument, Some((1, 0)));
        for _ in 0..5 {
            frame(&mut editor, &ctx, vec![]);
        }
        assert!(!editor.doc.dirty() && !editor.doc.can_undo());
        let current = editor.doc.channels[1].instrument.as_ref().unwrap().params[0].value.unwrap_or(1.);
        drag_control(&mut editor, &ctx, control, if current < middle { 0.84 } else { 0.16 });
        assert!(editor.doc.dirty());
        assert_ne!(editor.doc.channels[1].instrument.as_ref().unwrap().params[0].value, Some(current));
        click(&mut editor, &ctx, t("Save"));
        let other = Mixer::open(path.clone())?;
        assert_eq!(other.doc.text(), editor.doc.text());
        click(&mut editor, &ctx, t("Undo"));
        click(&mut editor, &ctx, t("Save"));
        assert_eq!(fs::read_to_string(&path)?, original);
    }
    Ok(())
}

#[test]
fn mixer_controls_save_undo_and_reopen() -> Result<()> {
    for (name, data) in [("controls", MIX), ("solo", BOW), ("pluck", PLUCK)] {
        let path = fixture(name, data);
        exercise_controls(path.clone())?;
        fs::remove_file(path)?;
    }
    Ok(())
}

#[test]
fn the_scene_shortcuts_wait_and_a_typed_level_is_one_step() -> Result<()> {
    let path = fixture("typed", MIX);
    let ctx = egui::Context::default();
    let mut editor = Mixer::open(path.clone())?;
    for _ in 0..3 {
        frame(&mut editor, &ctx, vec![]);
    }
    assert!(crate::graph_ui::text_field_focused(&ctx) && !crate::graph_ui::typing_in_field(&ctx));
    let fader = guide_ui::locate("1 dB").unwrap().1;
    let at = egui::pos2(fader.right() + 45., fader.center().y);
    for pressed in [true, false] {
        let button = egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: egui::Modifiers::NONE };
        frame(&mut editor, &ctx, vec![egui::Event::PointerMoved(at), button]);
    }
    frame(&mut editor, &ctx, vec![]);
    assert!(crate::graph_ui::typing_in_field(&ctx));
    let key = |key| egui::Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers: egui::Modifiers::NONE };
    for typed in ["-", "1", "2"] {
        frame(&mut editor, &ctx, vec![egui::Event::Text(typed.into())]);
    }
    frame(&mut editor, &ctx, vec![key(egui::Key::Enter)]);
    frame(&mut editor, &ctx, vec![]);
    assert_eq!(editor.doc.channels[1].level.gain, -12.);
    editor.doc.undo();
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());
    let mut closed = false;
    let _ =
        crate::test_frame(&ctx, egui::RawInput { events: vec![key(egui::Key::Escape)], ..Default::default() }, |ui| closed |= editor.show(ui.ctx()));
    assert!(closed && !crate::graph_ui::text_field_focused(&ctx));
    fs::remove_file(path)?;
    Ok(())
}

/// Exercise the same widgets against rendered examples without editing the examples.
/// Only the JSON crosses into the scratch folder. Audio verification uses the
/// original directory to resolve the unchanged relative paths.
#[test]
#[ignore = "set GEAR_COMP_TEST_SCORES to a path list of rendered score JSON files"]
fn rendered_score_round_trip() -> Result<()> {
    let paths = std::env::var_os("GEAR_COMP_TEST_SCORES").expect("GEAR_COMP_TEST_SCORES");
    for source in std::env::split_paths(&paths) {
        let copy = fixture("round_trip", &fs::read_to_string(&source)?);
        exercise_controls(copy.clone())?;
        let restored: ReviewScore = serde_json::from_slice(&fs::read(&copy)?)?;
        let output = restored.run(source.parent().unwrap(), ScoreMode::Verify)?;
        eprintln!("{}: {} sample pairs verified", source.display(), output.samples);
        fs::remove_file(copy)?;
    }
    Ok(())
}

#[test]
fn check_and_render_use_the_unsaved_edit_and_leave_existing_outputs_alone() -> Result<()> {
    let path = fixture("render", r#"{"length":1,"fps":[24,1],"output":"original.wav","cues":[{"frame":0,"duration_ms":20,"gain_db":-8,"hz":300}]}"#);
    let mut mixer = Mixer::open(path.clone())?;
    mixer.doc.set(1, Level { gain: -8., muted: true }, false);
    mixer.start(None, false)?;
    assert_eq!(mixer.job.take().unwrap().join().unwrap()?.summary.peak, 0.);
    let dest = path.with_extension("wav");
    mixer.doc.undo();
    mixer.start(Some(dest.clone()), false)?;
    let summary = mixer.job.take().unwrap().join().unwrap()?.summary;
    assert!(summary.peak > 0.1);
    assert!(mixer.start(Some(dest.clone()), false).is_err());
    fs::remove_file(dest)?;
    fs::remove_file(path)?;
    Ok(())
}

const PLUCK: &str = r#"{
  "fps":[24,1],"length":12,"math":"portable","output":"original.wav",
  "cues":[{"frame":0,"duration_ms":498.123456789012345,"gain_db":-9.0500,"hz":4.1e2,
    "pluck":{"position":0.179,"width":0.2,"stiffness":null,"pickup":0.1310}}]
}"#;

#[test]
fn keep_pluck_contact_inside_the_string_and_preserve_unedited_tokens() -> Result<()> {
    let path = fixture("pluck_tokens", PLUCK);
    let mut doc = Document::open(path.clone())?;
    for (param, value) in [(0, 6000.01), (1, 0.1), (2, 0.358), (3, 1.), (4, 0.1), (5, 0.), (6, -1.)] {
        doc.set_instrument(1, param, value, false);
    }
    assert!(!doc.dirty() && !doc.can_undo());
    for position in [0.201, 0.31, 0.37] {
        doc.set_instrument(1, 1, position, true);
    }
    doc.end_drag();
    doc.set_instrument(1, 2, 0.5, false);
    doc.set_instrument(1, 4, 0.00012, false);
    doc.set_instrument(1, 5, 2.4, false);
    let expected = PLUCK
        .replace("0.179", "0.37")
        .replace("0.2,", "0.5,")
        .replace("null", "0.00012")
        .replace(r#""pluck":{"position""#, r#""pluck":{"ring_seconds": 2.4,"position""#);
    doc.save()?;
    assert_eq!(Document::open(path.clone())?.text(), expected);
    for _ in 0..4 {
        doc.undo();
    }
    assert_eq!(doc.text(), PLUCK);
    assert!(!doc.can_undo());
    for _ in 0..4 {
        doc.redo();
    }
    assert_eq!(doc.text(), expected);
    fs::remove_file(path)?;
    Ok(())
}

#[test]
fn preview_a_pluck_edit_and_restore_the_original_score() -> Result<()> {
    let path = fixture("pluck_controls", PLUCK);
    let ctx = egui::Context::default();
    let mut editor = Mixer::open(path.clone())?;
    let render = |editor: &mut Mixer| -> Result<Vec<u8>> {
        editor.start(None, true)?;
        Ok(editor.job.take().unwrap().join().unwrap()?.preview.unwrap())
    };
    let original = render(&mut editor)?;
    click(&mut editor, &ctx, &format!("{} 1", t("Edit pluck…")));
    assert_eq!(editor.instrument, Some((1, 0)));
    for _ in 0..4 {
        frame(&mut editor, &ctx, vec![]);
    }
    assert!(!editor.doc.can_undo());
    assert_eq!(editor.doc.text(), PLUCK);
    click(&mut editor, &ctx, t("Pickup position"));
    assert!(editor.doc.dirty());
    assert_ne!(original, render(&mut editor)?);
    assert_eq!(fs::read_to_string(&path)?, PLUCK);
    click(&mut editor, &ctx, t("Save"));
    assert_eq!(Document::open(path.clone())?.text(), editor.doc.text());
    click(&mut editor, &ctx, t("Mixer tracks"));
    assert!(editor.instrument.is_none());
    click(&mut editor, &ctx, t("Undo"));
    click(&mut editor, &ctx, t("Save"));
    assert_eq!(original, render(&mut editor)?);
    assert_eq!(fs::read_to_string(&path)?, PLUCK);
    fs::remove_file(path)?;
    Ok(())
}
