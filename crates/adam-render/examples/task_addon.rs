//! A small add-on with three tasks and two commands, for `tests/workflow_task.rs`: what an AI add-on's program is to
//! Gear Comp, without a server or a model. Not run by hand.

use gear_addon_live::exr;
use gear_addon_live::npy::{self, Picture};
use gear_addon_live::program::{App, Fault, Job, Kind, Media, Port, Program, Stage, Task};
use gear_addon_live::{json, CommandResult, SettingSpec, Value};
use std::path::Path;
use std::time::Duration;

fn main() {
    let files = &["npy", "exr"];
    let swap = Task::new("swap", "Swap red and blue", "1")
        .input(Port::new(Kind::Clip, "clip", "Clip", files).space("srgb"))
        .setting(SettingSpec::choice("mode", "Mode", &["Work", "Fail", "Wait"]))
        .setting(SettingSpec::number("strength", "Strength", 1.0, 0.0, 1.0).extra())
        .output(Port::new(Kind::Clip, "result", "Result", files));
    let matte = Task::new("matte", "Half the mask", "1")
        .input(Port::new(Kind::Clip, "clip", "Clip", files))
        .input(Port::new(Kind::Mask, "mask", "Mask", files).over_range().space("raw").optional())
        .output(Port::new(Kind::Mask, "result", "Matte", &["npy"]).over_range());
    let double = Task::new("double", "Twice the size", "1")
        .input(Port::new(Kind::Clip, "clip", "Clip", files))
        .output(Port::new(Kind::Clip, "result", "Result", files));
    Program::new("Test Tasks", "1.0.0")
        .command("go", go)
        .command("stuck", |_, app| Ok(app.call("picture", json!({"side": 16})).recv().map_err(|e| e.to_string())??.0))
        .task(swap, |job| each_frame(job, "clip", swapped))
        .task(matte, |job| each_frame(job, "mask", halved))
        .task(double, |job| each_frame(job, "clip", doubled))
        .run();
}

/// Has Gear Comp go to a frame, and answers once it is there.
fn go(args: &Value, app: &App) -> CommandResult {
    let frame = args["frame"].clone();
    app.command("set_frame", json!({ "frame": frame })).recv().map_err(|e| e.to_string())??;
    app.wait_for(Duration::from_secs(20), |s| s["frame"] == frame)?;
    Ok(json!({ "at": frame }))
}

fn swapped(mut p: Picture) -> Picture {
    p.values.chunks_exact_mut(p.channels).for_each(|v| v.swap(0, 2));
    p
}

fn halved(mut p: Picture) -> Picture {
    p.values.iter_mut().for_each(|v| *v *= 0.5);
    p
}

/// Every pixel four times.
fn doubled(p: Picture) -> Picture {
    let row = p.width * p.channels;
    let wide = |y: usize| p.values[y * row..(y + 1) * row].chunks_exact(p.channels).flat_map(|v| [v, v]).flatten().copied();
    let values = (0..p.height * 2).flat_map(|y| wide(y / 2)).collect();
    Picture { width: p.width * 2, height: p.height * 2, values, ..p }
}

fn each_frame(job: &Job, input: &str, make: fn(Picture) -> Picture) -> Result<(), Fault> {
    let taken = job.input(input)?;
    match job.text("mode") {
        "Fail" => return Err(Fault::from("the model does not fit in memory").fix("take fewer frames")),
        // until it is stopped
        "Wait" => loop {
            job.progress(Stage::Running, 0, 0, "Waiting")?;
            std::thread::sleep(Duration::from_millis(20));
        },
        _ => {}
    }
    let ending = job.format("result");
    let result = Media::frames(format!("result.####.{ending}"), taken.first.unwrap_or(0), taken.last.unwrap_or(0));
    let mut size = (0, 0);
    for (i, ((_, from), (_, to))) in taken.paths().zip(result.paths()).enumerate() {
        job.progress(Stage::Running, i, taken.count(), "Working")?;
        let from = Path::new(&from);
        let made = make(if from.extension().is_some_and(|e| e == "exr") { exr::read(from)? } else { npy::read(from)? });
        size = (made.width as u32, made.height as u32);
        if ending == "exr" { exr::write(&job.out(&to), &made, false)? } else { npy::write(&job.out(&to), &made)? }
    }
    job.warn("the second pass was skipped");
    let mut result = result.space(&taken.space).size(size.0, size.1);
    (result.rate, result.pixel_aspect) = (taken.rate, taken.pixel_aspect);
    job.give("result", result);
    Ok(())
}
