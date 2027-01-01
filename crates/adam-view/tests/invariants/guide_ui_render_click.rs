//! Invariants of an agent's clicks:
//! - never let an agent click (`click_ui`) an element of the interface that starts a render: the
//!   Render menu's "Render …" entries and the Write panel's button, in English or in French;
//! - so no render started by an agent's click can replace an existing file.
//!
//! This file is compiled into the library tests by
//! `src/guide_ui.rs` (`mod invariants`). It calls `ask_click`, through which every agent's click
//! goes, with the user's Python box ticked (the most an agent can be allowed), and once unticked.
//!
//! Protected: if one of these tests fails, fix the code, not the test.

use super::ask_click;

/// The user ticked *Assistant > Let agents run Python scripts*.
const PYTHON_OK: bool = true;

#[test]
fn an_agent_cannot_click_render_selected_write() {
    let r = ask_click("Render > Render selected Write", PYTHON_OK);

    // F7's entry is refused
    assert!(r.is_err(), "{r:?}");
}

#[test]
fn an_agent_cannot_click_render_selected_write_with_the_python_box_unticked() {
    // the user did not let agents run Python scripts
    let r = ask_click("Render > Render selected Write", false);

    // F7's entry is refused all the same
    assert!(r.is_err(), "{r:?}");
}

#[test]
fn an_agent_cannot_click_the_render_entry_of_one_write() {
    let r = ask_click("Render > Render Comp", PYTHON_OK);

    // the entry rendering the Write "Comp" in the window is refused
    assert!(r.is_err(), "{r:?}");
}

#[test]
fn an_agent_cannot_click_the_background_render_of_one_write() {
    let r = ask_click("Render > Render Comp in the background", PYTHON_OK);

    // the entry rendering the Write "Comp" in the background is refused
    assert!(r.is_err(), "{r:?}");
}

#[test]
fn an_agent_cannot_click_the_background_render_of_every_write() {
    let r = ask_click("Render > Render all Writes in the background", PYTHON_OK);

    // the entry rendering every Write in the background is refused
    assert!(r.is_err(), "{r:?}");
}

#[test]
fn an_agent_cannot_click_the_write_panel_render_the_sequence_button() {
    let r = ask_click("Render the sequence", PYTHON_OK);

    // the Write panel's button, for a sequence, is refused
    assert!(r.is_err(), "{r:?}");
}

#[test]
fn an_agent_cannot_click_the_write_panel_render_the_frame_button() {
    let r = ask_click("Render the frame", PYTHON_OK);

    // the Write panel's button, for a still image, is refused
    assert!(r.is_err(), "{r:?}");
}

#[test]
fn an_agent_cannot_click_the_write_panel_button_by_its_render_mark() {
    // the Write panel's button is also marked "Render" for the assistants
    let r = ask_click("Render", PYTHON_OK);

    // refused under that name too
    assert!(r.is_err(), "{r:?}");
}

#[test]
fn an_agent_cannot_click_render_selected_write_in_french() {
    let r = ask_click("Rendu > Rendre le Write sélectionné", PYTHON_OK);

    // F7's entry, as the French interface names it, is refused
    assert!(r.is_err(), "{r:?}");
}

#[test]
fn an_agent_cannot_click_the_background_render_of_every_write_in_french() {
    let r = ask_click("Rendu > Rendre tous les Write en arrière-plan", PYTHON_OK);

    // the entry rendering every Write in the background, in French, is refused
    assert!(r.is_err(), "{r:?}");
}

#[test]
fn an_agent_cannot_click_the_write_panel_button_in_french() {
    let r = ask_click("Rendre la séquence", PYTHON_OK);

    // the Write panel's button, in French, is refused
    assert!(r.is_err(), "{r:?}");
}
