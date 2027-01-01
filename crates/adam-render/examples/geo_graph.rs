//! Test graph for geometry nodes (Read → Transform or Crop Factor…), for the UI.
//! `cargo run --release -p adam-render --example geo_graph -- source.exr out.ron case`
use adam_engine::{CropFactorParams, CropParams, NodeKind, TransformParams};
use std::path::Path;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let (mut e, _, _) = adam_render::headless_engine(1000)?;
    let (src, keep) = e.read_file(Path::new(&a[1]))?;
    let (w, h) = (e.sources[src].width as f32, e.sources[src].height as f32);
    let rd = e.graph.add("Read1", NodeKind::read(src, keep), vec![], [0.0, 0.0]);
    let node = match a[3].as_str() {
        "transform" => {
            let tp = TransformParams {
                rotate: 12.0,
                scale: [0.8, 0.8],
                corners: Some([[w * 0.05, 0.0], [w * 0.97, h * 0.08], [w, h], [0.0, h * 0.9]]),
                ..Default::default()
            };
            e.graph.add("Transform1", NodeKind::Transform(Box::new(tp)), vec![Some(rd)], [0.0, 120.0])
        }
        "raw" => e.graph.add("Raw1", NodeKind::Raw(Box::default()), vec![Some(rd)], [0.0, 120.0]),
        "crop" => e.graph.add("Crop1", NodeKind::Crop(Box::new(CropParams { area: Some([w * 0.1, h * 0.2, w * 0.8, h * 0.9]), softness: 40.0, reformat: false })), vec![Some(rd)], [0.0, 120.0]),
        "bokeh" => e.graph.add(
            "Bokeh1",
            NodeKind::Bokeh(Box::new(adam_engine::BokehParams { real_lens: true, focal_length: 50.0, fstop: 4.0, focal_plane: 30.0, kernel: "blades".into(), ..Default::default() })),
            vec![Some(rd)],
            [0.0, 120.0],
        ),
        _ => e.graph.add("Crop Factor1", NodeKind::CropFactor(Box::new(CropFactorParams { ratio: "9:16".into(), rotate: 4.0, ..Default::default() })), vec![Some(rd)], [0.0, 120.0]),
    };
    e.graph.viewer[0] = Some(node);
    e.graph.save(Path::new(&a[2]))?;
    Ok(())
}
