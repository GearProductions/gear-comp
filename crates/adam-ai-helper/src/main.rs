//! The AI models' helper program: see Cargo.toml. One process serves one loaded model; the
//! application starts as many as it has models loaded.
//!
//! `--stand-in` (or `GEAR_COMP_AI_STAND_IN=1`, for a program started by an application that passes
//! no argument): answer with small arithmetic instead of the models, for the tests of the
//! transport. `--version`: say what this is and leave, without touching a model.

use adam_matte::helper::SLOTS;
use gear_addon::helper::{serve, Info};
use serde_json::json;

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let runtime = if cfg!(all(windows, feature = "onnx")) { "with ONNX Runtime" } else { "stand-in only (no ONNX Runtime)" };
    if args.iter().any(|a| a == "--version") {
        println!("gear-comp-masks {VERSION}, {runtime}");
        return;
    }
    let stand_in = args.iter().any(|a| a == "--stand-in") || std::env::var("GEAR_COMP_AI_STAND_IN").is_ok_and(|v| v == "1");
    if let Some(other) = args.iter().find(|a| *a != "--stand-in") {
        eprintln!("gear-comp-masks: unknown argument {other}");
        std::process::exit(2);
    }
    if stand_in {
        eprintln!("gear-comp-masks {VERSION}: stand-in, no model is run");
    }
    let info = Info { name: "Masks and tracking".into(), version: VERSION.into(), slots: SLOTS.iter().map(|s| s.to_string()).collect() };
    let mut masks = adam_matte::serve::Server::new(stand_in);
    let mut guide = adam_track::serve::Server::new(stand_in);
    let served = serve(info, |call| {
        // what a test needs to see the application's side cope with a helper that misbehaves
        if stand_in {
            match call.method {
                "test.exit" => std::process::exit(3),
                "test.hang" => loop {
                    std::thread::sleep(std::time::Duration::from_secs(60));
                },
                "test.garbage" => {
                    println!("this is not an answer");
                    return Ok(json!({}));
                }
                "test.kept" => return Ok(json!({ "kept": masks.kept() + guide.kept() })),
                _ => {}
            }
        }
        let mut answer = masks.call(call).or_else(|| guide.call(call)).unwrap_or_else(|| Err(format!("unknown method {}", call.method)))?;
        if stand_in {
            answer["standin_ns"] = json!(adam_matte::serve::standin::elapsed_ns());
        }
        Ok(answer)
    });
    if let Err(e) = served {
        eprintln!("gear-comp-masks: {e}");
        std::process::exit(1);
    }
}
