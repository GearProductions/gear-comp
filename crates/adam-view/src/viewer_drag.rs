//! A drag in the viewer asked by an agent outside Gear Comp (`viewer_drag`, `--call` / `--mcp`):
//! real pointer events (moved, pressed, moved along the path, released) given to the main window
//! before its passes, so the viewer's tools (PlanarTracker corners, Roto points, Tracker boxes…)
//! react as to a hand; a pointer is drawn along the way so a capture shows the gesture.

use eframe::egui;
use serde_json::{json, Value};
use std::cell::RefCell;

/// The viewer as drawn last: its rectangle (points), the display pixel at its top-left corner,
/// display pixels per point, the viewed image's height (pixels) and the pixel aspect it is shown
/// with (an image pixel is `par` display pixels wide), in the main window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    pub rect: egui::Rect,
    pub view: [f32; 2],
    pub px_per_pt: f32,
    pub height: f32,
    pub par: f32,
}

impl View {
    /// An image point (pixels, y up from the bottom as the trackers' points, or y down) on screen.
    pub fn to_screen(&self, p: [f32; 2], y_up: bool) -> egui::Pos2 {
        let y = if y_up { self.height - p[1] } else { p[1] };
        egui::pos2(self.rect.min.x + (p[0] * self.par - self.view[0]) / self.px_per_pt, self.rect.min.y + (y - self.view[1]) / self.px_per_pt)
    }
}

/// Where the gesture is.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase {
    /// The pointer shown at the start for a moment (hover, and the capture sees it arrive).
    Arrive,
    Pressed,
    Moving,
    Released,
}

#[derive(Clone, Debug)]
struct Drag {
    from: [f32; 2],
    to: [f32; 2],
    y_up: bool,
    /// Screen points instead of image pixels.
    screen: bool,
    ms: f64,
    phase: Phase,
    /// When the phase began (the window's clock, seconds).
    since: Option<f64>,
    /// Where the pointer was put last (drawn).
    at: Option<egui::Pos2>,
}

thread_local! {
    static VIEW: RefCell<Option<View>> = const { RefCell::new(None) };
    static DRAG: RefCell<Option<Drag>> = const { RefCell::new(None) };
    /// The pointer drawn: where, and until when (seconds) once the gesture ended.
    static SHOWN: RefCell<Option<(egui::Pos2, Option<f64>)>> = const { RefCell::new(None) };
    static LAST: RefCell<String> = const { RefCell::new(String::new()) };
    /// The main window is minimized (as of its last pass): a drag would be lost.
    static MINIMIZED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// How long the pointer rests at the start before pressing, and after releasing (seconds).
const ARRIVE_S: f64 = 0.3;
const LINGER_S: f64 = 0.6;

/// The viewer of the main window as just drawn (called by the viewer every pass).
pub fn note_view(v: View) {
    VIEW.with(|s| *s.borrow_mut() = Some(v));
}

fn clock(ctx: &egui::Context) -> f64 {
    ctx.input(|i| i.time)
}

fn point(v: &Value, k: &str) -> Result<[f32; 2], String> {
    let a = v.get(k).and_then(Value::as_array).filter(|a| a.len() == 2).ok_or(format!("missing argument “{k}” ([x, y])"))?;
    let n = |i: usize| a[i].as_f64().map(|x| x as f32).ok_or(format!("“{k}” must be two numbers"));
    Ok([n(0)?, n(1)?])
}

/// `viewer_drag`: a drag asked; refused while one runs or when no viewer is on screen.
pub fn ask(args: &Value) -> Result<Value, String> {
    let from = point(args, "from")?;
    let to = point(args, "to")?;
    let ms = args.get("ms").and_then(Value::as_f64).unwrap_or(600.0).clamp(0.0, 20_000.0);
    let (y_up, screen) = match args.get("space").and_then(Value::as_str).unwrap_or("image") {
        "image" => (true, false),
        "image_y_down" => (false, false),
        "screen" => (false, true),
        other => return Err(format!("unknown space “{other}” (image: pixels of the viewed image, y up from the bottom as the trackers' points; image_y_down; screen: window points)")),
    };
    let Some(view) = VIEW.with(|s| *s.borrow()) else {
        return Err("no viewer drawn in Gear Comp's main window yet".into());
    };
    if MINIMIZED.with(|m| m.get()) {
        return Err("Gear Comp's main window is minimized: the drag would be lost. Ask the user to restore the window first".into());
    }
    DRAG.with(|d| {
        let mut d = d.borrow_mut();
        if d.is_some() {
            return Err("a drag is already in progress: try again once it ends (see its duration_ms)".to_string());
        }
        *d = Some(Drag { from, to, y_up, screen, ms, phase: Phase::Arrive, since: None, at: None });
        Ok(())
    })?;
    LAST.with(|l| *l.borrow_mut() = "dragging…".into());
    let scr = |p: [f32; 2]| if screen { egui::pos2(p[0], p[1]) } else { view.to_screen(p, y_up) };
    let (a, b) = (scr(from), scr(to));
    let inside = view.rect.contains(a) && view.rect.contains(b);
    Ok(json!({
        "ok": true,
        "duration_ms": ((ARRIVE_S * 1000.0) + ms + 120.0).round(),
        "from_screen": [a.x, a.y],
        "to_screen": [b.x, b.y],
        "in_view": inside,
        "note": if inside { "dragging in the viewer; call again for the next drag once duration_ms has passed (viewer_drag_status says when it ended)" } else { "a point is outside the viewer's area as framed now: the drag happens anyway, but the viewer may not take it (frame the image first)" },
    }))
}

/// `viewer_drag_status`: whether a drag runs, and what became of the last one.
pub fn status() -> Value {
    json!({"dragging": DRAG.with(|d| d.borrow().is_some()), "last": LAST.with(|l| l.borrow().clone())})
}

/// Smooth start and end of the hand's movement.
fn ease(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Before each pass of the main window: the drag's pointer events of this moment.
pub fn drive(ctx: &egui::Context, raw: &mut egui::RawInput) {
    let now = raw.time.unwrap_or_else(|| clock(ctx));
    let minimized = raw.viewports.get(&raw.viewport_id).and_then(|v| v.minimized).unwrap_or(false);
    MINIMIZED.with(|m| m.set(minimized));
    // minimized during a drag: given up, said in its status
    if minimized && DRAG.with(|d| d.borrow_mut().take()).is_some() {
        SHOWN.with(|s| *s.borrow_mut() = None);
        LAST.with(|l| *l.borrow_mut() = "not done: the window was minimized during the drag".into());
        return;
    }
    DRAG.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(d) = slot.as_mut() else { return };
        ctx.request_repaint();
        let Some(view) = VIEW.with(|s| *s.borrow()) else { return };
        let scr = |p: [f32; 2]| if d.screen { egui::pos2(p[0], p[1]) } else { view.to_screen(p, d.y_up) };
        let since = *d.since.get_or_insert(now);
        let el = now - since;
        let modifiers = egui::Modifiers::NONE;
        let button = egui::PointerButton::Primary;
        let mut put = |pos: egui::Pos2, raw: &mut egui::RawInput| {
            raw.events.push(egui::Event::PointerMoved(pos));
            SHOWN.with(|s| *s.borrow_mut() = Some((pos, None)));
            pos
        };
        match d.phase {
            Phase::Arrive => {
                d.at = Some(put(scr(d.from), raw));
                if el >= ARRIVE_S {
                    raw.events.push(egui::Event::PointerButton { pos: scr(d.from), button, pressed: true, modifiers });
                    d.phase = Phase::Pressed;
                    d.since = Some(now);
                }
            }
            // one pass with the button down where it was pressed (the tool grabs the point)
            Phase::Pressed => {
                d.at = Some(put(scr(d.from), raw));
                d.phase = Phase::Moving;
                d.since = Some(now);
            }
            Phase::Moving => {
                let k = if d.ms <= 0.0 { 1.0 } else { ease(el * 1000.0 / d.ms) } as f32;
                let (a, b) = (scr(d.from), scr(d.to));
                d.at = Some(put(a + (b - a) * k, raw));
                if k >= 1.0 {
                    d.phase = Phase::Released;
                    d.since = Some(now);
                }
            }
            // one pass at the end with the button still down (the tool takes the last move), then released
            Phase::Released => {
                let b = scr(d.to);
                raw.events.push(egui::Event::PointerButton { pos: b, button, pressed: false, modifiers });
                SHOWN.with(|s| *s.borrow_mut() = Some((b, Some(now + LINGER_S))));
                LAST.with(|l| *l.borrow_mut() = format!("dragged from {:?} to {:?}", d.from, d.to));
                *slot = None;
            }
        }
    });
}

/// The drawn pointer (an arrow, as the system's), during the drag and a moment after.
pub fn paint(ctx: &egui::Context) {
    if ctx.viewport_id() != egui::ViewportId::ROOT {
        return;
    }
    let Some((pos, until)) = SHOWN.with(|s| *s.borrow()) else { return };
    let now = clock(ctx);
    if until.is_some_and(|u| now >= u) {
        SHOWN.with(|s| *s.borrow_mut() = None);
        return;
    }
    ctx.request_repaint();
    let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Tooltip, egui::Id::new("adam_viewer_drag")));
    // the arrow's outline (points from its tip), as a standard pointer of 20 points
    let s = 1.0;
    let pts = [(0.0, 0.0), (0.0, 17.0), (4.2, 13.2), (7.0, 19.5), (9.6, 18.4), (6.9, 12.2), (12.2, 12.2)];
    let shape: Vec<egui::Pos2> = pts.iter().map(|&(x, y)| pos + egui::vec2(x * s, y * s)).collect();
    // (the outline is not convex: its head and its tail filled apart, the outline over them)
    painter.add(egui::Shape::convex_polygon(vec![shape[0], shape[1], shape[6]], egui::Color32::WHITE, egui::Stroke::NONE));
    painter.add(egui::Shape::convex_polygon(vec![shape[2], shape[3], shape[4], shape[5]], egui::Color32::WHITE, egui::Stroke::NONE));
    let mut ring = shape;
    ring.push(pos);
    painter.add(egui::Shape::line(ring, egui::Stroke::new(1.2, egui::Color32::BLACK)));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view() -> View {
        View { rect: egui::Rect::from_min_size(egui::pos2(100.0, 50.0), egui::vec2(960.0, 540.0)), view: [0.0, 0.0], px_per_pt: 4.0, height: 2160.0, par: 1.0 }
    }

    #[test]
    fn image_to_screen() {
        let v = view();
        // the image's bottom-left corner (y up) is the viewer's bottom-left
        assert_eq!(v.to_screen([0.0, 0.0], true), egui::pos2(100.0, 590.0));
        assert_eq!(v.to_screen([3840.0, 2160.0], true), egui::pos2(1060.0, 50.0));
        assert_eq!(v.to_screen([400.0, 200.0], false), egui::pos2(200.0, 100.0));
    }

    /// A minimized window: the drag is refused, with the reason.
    #[test]
    fn minimized_refused() {
        note_view(view());
        let ctx = egui::Context::default();
        let mut raw = egui::RawInput { time: Some(0.0), ..Default::default() };
        raw.viewports.entry(raw.viewport_id).or_default().minimized = Some(true);
        drive(&ctx, &mut raw);
        assert!(ask(&json!({"from": [0, 0], "to": [1, 1]})).unwrap_err().contains("minimized"));
        let mut raw = egui::RawInput { time: Some(0.1), ..Default::default() };
        raw.viewports.entry(raw.viewport_id).or_default().minimized = Some(false);
        drive(&ctx, &mut raw);
        assert!(ask(&json!({"from": [0, 0], "to": [1, 1], "ms": 0})).is_ok());
        DRAG.with(|d| d.borrow_mut().take());
    }

    /// The whole gesture: arrive, press at `from`, move along, the button down until `to`, release.
    #[test]
    fn drag_events() {
        note_view(view());
        assert!(ask(&json!({"from": [0, 0]})).is_err());
        let r = ask(&json!({"from": [400, 1960], "to": [800, 1560], "ms": 100})).unwrap();
        assert_eq!(r["from_screen"], json!([200.0, 100.0]));
        assert!(ask(&json!({"from": [0, 0], "to": [1, 1]})).is_err(), "one at a time");
        let ctx = egui::Context::default();
        let mut events = Vec::new();
        let mut t = 0.0;
        while DRAG.with(|d| d.borrow().is_some()) && t < 5.0 {
            let mut raw = egui::RawInput { time: Some(t), ..Default::default() };
            drive(&ctx, &mut raw);
            events.extend(raw.events);
            t += 1.0 / 60.0;
        }
        let presses: Vec<(bool, egui::Pos2)> = events.iter().filter_map(|e| if let egui::Event::PointerButton { pressed, pos, .. } = e { Some((*pressed, *pos)) } else { None }).collect();
        assert_eq!(presses, vec![(true, egui::pos2(200.0, 100.0)), (false, egui::pos2(300.0, 200.0))]);
        let moves: Vec<egui::Pos2> = events.iter().filter_map(|e| if let egui::Event::PointerMoved(p) = e { Some(*p) } else { None }).collect();
        assert!(moves.len() > 6, "{moves:?}");
        assert_eq!(*moves.last().unwrap(), egui::pos2(300.0, 200.0));
        assert!(moves.windows(2).all(|w| w[1].x >= w[0].x), "along the path");
        assert!(status()["last"].as_str().unwrap().starts_with("dragged"));
        assert_eq!(status()["dragging"], false);
    }
}
