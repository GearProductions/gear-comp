//! text_check: the Text node on the GPU against its CPU reference (`text::rasterize`, then
//! "over"): over an image, alone in the project format, limited by a mask, with a background
//! box and several lines, and a frame token that changes the image from one frame to the next.
//! Without a GPU (or without any font installed) it says so and stops.
use adam_engine::text::{expand, rasterize};
use adam_engine::{Engine, ExpressionParams, NodeKind, TextParams, RGBA};

const W: u32 = 600;
const H: u32 = 400;

fn h(v: f32) -> f32 {
    half::f16::from_f32(v).to_f32()
}

fn pixels(e: &mut Engine, n: usize) -> Vec<[f32; 4]> {
    e.graph.rehash(&e.sources);
    e.read_pixels(n, RGBA, 0, 0, W as i32, H as i32).2
}

/// Largest difference, relative to max(1, |want|), and the number of differing values.
fn compare(got: &[[f32; 4]], want: &[[f32; 4]]) -> (f32, usize) {
    let mut worst = 0f32;
    let mut bad = 0;
    for (g, w) in got.iter().zip(want) {
        for c in 0..4 {
            if g[c].to_bits() == w[c].to_bits() {
                continue;
            }
            bad += 1;
            worst = worst.max((g[c] - w[c]).abs() / w[c].abs().max(1.0));
        }
    }
    (worst, bad)
}

/// The text of node `n` as the CPU draws it (half values, like the uploaded tiles), full frame.
fn text_ref(e: &mut Engine, n: usize, tp: &TextParams) -> Vec<[f32; 4]> {
    let ctx = e.text_context(n);
    let msg = expand(&tp.message, &ctx);
    let mut out = vec![[0f32; 4]; (W * H) as usize];
    if let Some(r) = rasterize(tp, &msg, 1.0, W, H) {
        for y in 0..H as i64 {
            for x in 0..W as i64 {
                out[(y * W as i64 + x) as usize] = r.at(x, y).map(h);
            }
        }
    }
    out
}

fn main() -> anyhow::Result<()> {
    let (mut e, _, gpu) = match adam_render::headless_engine(1000) {
        Ok(v) => v,
        Err(err) => {
            println!("no GPU ({err}): text_check skipped");
            return Ok(());
        }
    };
    if adam_engine::text::font_data("").is_none() {
        println!("no font installed: text_check skipped");
        return Ok(());
    }
    println!("GPU: {gpu}");
    e.scene_name = "C:/shows/demo/sh010_comp_v003.gcomp".into();
    e.sources.push(adam_engine::Source::synthetic(W, H));
    let rd = e.graph.add("Read", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
    // mask: alpha from 0 (left) to 1 (right)
    let ramp = e.graph.add(
        "Ramp",
        NodeKind::Expression(Box::new(ExpressionParams { program: "a = clamp((x - 150) / 300, 0, 1)".into(), ..Default::default() })),
        vec![Some(rd), None],
        [0.0, 0.0],
    );
    let bg = pixels(&mut e, rd);
    let m: Vec<f32> = pixels(&mut e, ramp).iter().map(|p| p[3]).collect();
    let mut fails = 0;
    let mut check = |name: &str, (worst, bad): (f32, usize), tol: f32| {
        let ok = worst <= tol;
        fails += (!ok) as usize;
        println!("{name:<48} {} ({bad} values not bit-identical, max difference {worst:.6})", if ok { "OK" } else { "MISMATCH" });
    };
    let cases = [
        (
            "over the image",
            TextParams {
                message: "{scene}  {frame:04}  {tc}".into(),
                size: 40.0,
                position: [30.0, 40.0],
                color: [1.0, 0.8, 0.2],
                opacity: 0.9,
                ..Default::default()
            },
            true,
            false,
        ),
        (
            "alone, project format",
            TextParams {
                message: "SLATE\n{node} · {date}".into(),
                size: 64.0,
                position: [300.0, 200.0],
                justify: 1,
                anchor: 1,
                leading: 1.2,
                tracking: 3.0,
                ..Default::default()
            },
            false,
            false,
        ),
        (
            "burn-in box, masked",
            TextParams {
                message: "TC {tc}\n{fps} fps".into(),
                size: 28.0,
                position: [570.0, 380.0],
                justify: 2,
                anchor: 2,
                background: true,
                bg_padding: 12.0,
                bg_opacity: 0.7,
                ..Default::default()
            },
            true,
            true,
        ),
        (
            "alone, masked (inverted)",
            TextParams { message: "Wg Ag 12".into(), size: 120.0, position: [20.0, 120.0], mask_invert: true, ..Default::default() },
            false,
            true,
        ),
    ];
    for (name, tp, over, masked) in cases {
        let n = e.graph.add("Text1", NodeKind::Text(Box::new(tp.clone())), vec![over.then_some(rd), masked.then_some(ramp)], [0.0, 0.0]);
        let got = pixels(&mut e, n);
        let t = text_ref(&mut e, n, &tp);
        let want: Vec<[f32; 4]> = t
            .iter()
            .enumerate()
            .map(|(i, a)| {
                let b = if over { bg[i] } else { [0.0; 4] };
                let mut k = if masked { m[i] } else { 1.0 };
                if tp.mask_invert && masked {
                    k = 1.0 - k;
                }
                // Merge "over", then the mask: B + (A + B (1 − a) − B) · mask
                std::array::from_fn(|c| h(b[c] + (a[c] + b[c] * (1.0 - a[3]) - b[c]) * k))
            })
            .collect();
        let ink = t.iter().filter(|p| p[3] > 0.0).count();
        check(&format!("Text {name} ({ink} px of text)"), compare(&got, &want), 2e-3);
        if ink == 0 {
            check(&format!("Text {name}: something drawn"), (1.0, 0), 0.0);
        }
    }

    // a frame token: another image at another frame, the same image back at the first one
    let n = e.graph.add(
        "Burn",
        NodeKind::Text(Box::new(TextParams { message: "{frame:04}".into(), size: 50.0, ..Default::default() })),
        vec![Some(rd), None],
        [0.0, 0.0],
    );
    e.set_frame(1);
    let f1 = pixels(&mut e, n);
    e.set_frame(2);
    let f2 = pixels(&mut e, n);
    e.set_frame(1);
    let f1b = pixels(&mut e, n);
    check("Text {frame:04}: frames 1 and 2 differ", (if f1 != f2 { 0.0 } else { 1.0 }, 0), 0.0);
    check("Text {frame:04}: frame 1 again", compare(&f1b, &f1), 0.0);

    if fails > 0 {
        anyhow::bail!("{fails} check(s) failed");
    }
    println!("all checks passed");
    Ok(())
}
