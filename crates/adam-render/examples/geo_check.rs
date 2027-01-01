//! Geometry node parity: each case = a chain of Gear Comp nodes on an
//! image, rendered as float EXR (exact export), then compared with the reference renders.
//! `cargo run --release -p adam-render --example geo_check -- cases.json input.exr folder`
//! Cases: {"name": [["Transform", {TransformParams settings}], ["Reformat", {...}], ...]}
use adam_engine::{ConstantParams, CropFactorParams, CropParams, NodeKind, ReformatParams, TransformParams};
use std::path::Path;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let cases: serde_json::Map<String, serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(&a[1])?)?;
    let out = Path::new(&a[3]);
    std::fs::create_dir_all(out)?;
    let (mut e, _, _) = adam_render::headless_engine(4000)?;
    let (src, keep) = e.read_file(Path::new(&a[2]))?;
    let rd = e.graph.add("Read", NodeKind::read(src, keep), vec![], [0.0, 0.0]);
    for (name, chain) in cases {
        let mut prev = Some(rd);
        for step in chain.as_array().unwrap() {
            let kind = step[0].as_str().unwrap();
            let p = step[1].clone();
            let k = match kind {
                "Transform" => NodeKind::Transform(Box::new(serde_json::from_value::<TransformParams>(p)?)),
                "Reformat" => NodeKind::Reformat(Box::new(serde_json::from_value::<ReformatParams>(p)?)),
                "Crop" => NodeKind::Crop(Box::new(serde_json::from_value::<CropParams>(p)?)),
                "CropFactor" => NodeKind::CropFactor(Box::new(serde_json::from_value::<CropFactorParams>(p)?)),
                "Constant" => NodeKind::Constant(Box::new(serde_json::from_value::<ConstantParams>(p)?)),
                "Erode" => NodeKind::Erode(Box::new(serde_json::from_value::<adam_engine::ErodeParams>(p)?)),
                "Bokeh" => NodeKind::Bokeh(Box::new(serde_json::from_value::<adam_engine::BokehParams>(p)?)),
                "Raw" => NodeKind::Raw(Box::new(serde_json::from_value::<adam_engine::RawParams>(p)?)),
                "Mask" => NodeKind::Mask(Box::new(serde_json::from_value::<adam_engine::MaskParams>(p)?)),
                "RampP" => NodeKind::RampP(Box::new(serde_json::from_value::<adam_engine::RampPParams>(p)?)),
                "Ramp" => NodeKind::Ramp(Box::new(serde_json::from_value::<adam_engine::RampParams>(p)?)),
                _ => anyhow::bail!("unknown node {kind}"),
            };
            let inputs = if kind == "Constant" { vec![] } else { vec![prev] };
            prev = Some(e.graph.add(kind, k, inputs, [0.0, 0.0]));
        }
        let path = out.join(format!("{name}.exr")).to_string_lossy().replace('\\', "/");
        let w = e.graph.add("Write", NodeKind::Write { path, format: "exr32".into(), display: String::new(), view: String::new(), extra: String::new(), proj_id: 0, cam_id: 2, follow_viewer: false, range: 0, exr_compression: String::new(), out_space: String::new(), custom_first: 0, custom_last: 0, skip_existing: false, keep_source: false }, vec![prev], [0.0, 0.0]);
        let st = adam_render::render_write(&mut e, w, None, 1)?;
        let (ow, oh) = e.graph.size(prev.unwrap(), &e.sources);
        println!("{name}: {ow}×{oh} {st}");
    }
    Ok(())
}
