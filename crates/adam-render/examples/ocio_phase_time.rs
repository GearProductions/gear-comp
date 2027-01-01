//! Timing of the OCIO steps: config, processor, apply.
use adam_ocio::ops::{self, Spec};
fn main() {
    let path = adam_ocio::find_config(None).unwrap();
    let t = std::time::Instant::now();
    ops::config(&path).unwrap();
    println!("config {:?}", t.elapsed());
    let (display, view) = adam_ocio::default_display_view(&path).unwrap();
    for inverse in [false, true] {
        let spec = Spec::DisplayView { src: ops::scene_linear(&path), display: display.clone(), view: view.clone(), inverse };
        let t = std::time::Instant::now();
        let p = ops::processor(Some(&path), &spec).unwrap();
        let t2 = t.elapsed();
        let mut px = vec![0.5f32; 4 * 20000];
        let t = std::time::Instant::now();
        p.apply_interleaved(&mut px, 4);
        let t3 = t.elapsed();
        println!("inverse {inverse}: processor {t2:?}, 20000 px {t3:?}");
        let mut big = vec![0.5f32; 4 * 97 * 97 * 97];
        for (i, x) in big.iter_mut().enumerate() {
            *x = (i % 977) as f32 / 977.0;
        }
        let t = std::time::Instant::now();
        adam_ocio::transform_display(&path, &display, &view, inverse, &mut big).unwrap();
        println!("   transform_display 97³ in parallel ({} threads): {:?}", rayon::current_num_threads(), t.elapsed());
    }
}
