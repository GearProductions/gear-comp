//! mesh_check: ReadGeo meshes ray traced by Render3D (GPU; the USD scene is written by the
//! bundled Python). Checks: (1) a quad mesh with UVs equals the same Card; (2) an image
//! projected from the render camera onto a mesh gives itself back; (3) a blocker in the
//! mesh shadows the wall from the projector (shadow ray), the rest of the wall receives it.
use adam_engine::geo3d;
use adam_engine::{AxisParams, CameraParams, CardParams, NodeKind, ProjectParams, ReadGeoParams, Render3DParams};

const W: u32 = 960;
const H: u32 = 540;

const MAKE: &str = r#"
import sys
from pxr import Usd, UsdGeom, Sdf, Vt, Gf
out, a = sys.argv[1], float(sys.argv[2])
stage = Usd.Stage.CreateNew(out)
UsdGeom.SetStageUpAxis(stage, "Y")
def quad(path, pts):
    m = UsdGeom.Mesh.Define(stage, path)
    m.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*p) for p in pts]))
    m.GetFaceVertexCountsAttr().Set([4])
    m.GetFaceVertexIndicesAttr().Set([0, 1, 2, 3])
    st = UsdGeom.PrimvarsAPI(m.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    st.Set(Vt.Vec2fArray([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)]))
# (1) the card's quad: 1 wide, aspect a, at the origin, facing +z
quad("/card", [(-0.5, -a / 2, 0), (0.5, -a / 2, 0), (0.5, a / 2, 0), (-0.5, a / 2, 0)])
stage.Save()
out2 = out.replace(".usda", "_wall.usda")
stage = Usd.Stage.CreateNew(out2)
UsdGeom.SetStageUpAxis(stage, "Y")
# (3) a 4 × 4 wall and a 0.5 blocker at z = 2.5, one scene
quad("/wall", [(-2, -2, 0), (2, -2, 0), (2, 2, 0), (-2, 2, 0)])
quad("/blocker", [(-0.25, -0.25, 2.5), (0.25, -0.25, 2.5), (0.25, 0.25, 2.5), (-0.25, 0.25, 2.5)])
stage.Save()
"#;

fn mad(a: &adam_engine::tracker::Region, b: &adam_engine::tracker::Region) -> f64 {
    a.data.iter().zip(&b.data).map(|(x, y)| (x - y).abs() as f64).sum::<f64>() / a.data.len() as f64
}

fn main() -> anyhow::Result<()> {
    let py = adam_engine::install::python().ok_or_else(|| anyhow::anyhow!("USD Python not found"))?;
    let dir = std::env::temp_dir().join("adam_mesh_check");
    std::fs::create_dir_all(&dir)?;
    let script = dir.join("make.py");
    std::fs::write(&script, MAKE)?;
    let usd = dir.join("quad.usda");
    let _ = std::fs::remove_file(&usd);
    let _ = std::fs::remove_file(dir.join("quad_wall.usda"));
    let out = adam_engine::install::python_command(&py).arg(&script).arg(&usd).arg((H as f64 / W as f64).to_string()).output()?;
    if !out.status.success() {
        anyhow::bail!("{}", String::from_utf8_lossy(&out.stderr));
    }
    let quad = usd.to_string_lossy().replace('\\', "/");
    let wall = quad.replace(".usda", "_wall.usda");

    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    e.exact = true; // meshes read before rendering
    e.sources.push(adam_engine::Source::synthetic(W, H));
    let rd = e.graph.add("Read", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
    let expr = |e: &mut adam_engine::Engine, program: &str| e.graph.add("Tex", NodeKind::Expression(Box::new(adam_engine::ExpressionParams { program: program.into(), ..Default::default() })), vec![Some(rd), None], [0.0, 100.0]);
    let tex = expr(&mut e, "l = 0.5 + 0.2 * sin(x * 0.21 + 1.3) * cos(y * 0.17) + 0.15 * sin((x + y) * 0.03) + 0.1 * cos(x * 0.05 - y * 0.11)\nr = l; g = l * 0.9; b = 1 - l; a = 1");
    let grey = expr(&mut e, "r = 0.2; g = 0.2; b = 0.2; a = 1");
    // a slightly turned camera looking at the origin
    let cp = CameraParams { translate: [0.3, 0.2, 1.4], rotate: [-8.0, 12.0, 0.0], focal: 24.576, ..Default::default() };
    let cam = e.graph.add("Camera", NodeKind::Camera(Box::new(cp)), vec![], [0.0, 0.0]);
    let render = |e: &mut adam_engine::Engine, bg: Option<usize>, scn, c| e.graph.add("Render3D", NodeKind::Render3D(Box::new(Render3DParams::default())), vec![bg, Some(scn), Some(c)], [0.0, 0.0]);
    let geo = |e: &mut adam_engine::Engine, file: &str, img: Option<usize>| e.graph.add("ReadGeo", NodeKind::ReadGeo(Box::new(ReadGeoParams { file: file.into(), ..Default::default() })), vec![img], [0.0, 0.0]);
    // (1) mesh vs card
    let card = e.graph.add("Card", NodeKind::Card(Box::new(CardParams::default())), vec![Some(tex)], [0.0, 0.0]);
    let mesh = geo(&mut e, &quad, Some(tex));
    let r_card = render(&mut e, None, card, cam);
    let r_mesh = render(&mut e, None, mesh, cam);
    // (2) projection from the render camera onto the wall mesh
    let proj = e.graph.add("Project", NodeKind::Project(Box::new(ProjectParams::default())), vec![Some(tex), Some(cam)], [0.0, 0.0]);
    let wall_p = geo(&mut e, &wall, Some(proj));
    let r_self = render(&mut e, None, wall_p, cam);
    // (3) projector in front of the wall, seen from the side
    let projector = e.graph.add("Camera", NodeKind::Camera(Box::new(CameraParams { translate: [0.0, 0.0, 5.0], focal: 24.576, ..Default::default() })), vec![], [0.0, 0.0]);
    let side = e.graph.add("Camera", NodeKind::Camera(Box::new(CameraParams { translate: [6.0, 0.0, 5.0], rotate: [0.0, 6f32.atan2(5.0).to_degrees(), 0.0], focal: 24.576, ..Default::default() })), vec![], [0.0, 0.0]);
    let proj2 = e.graph.add("Project", NodeKind::Project(Box::new(ProjectParams::default())), vec![Some(tex), Some(projector)], [0.0, 0.0]);
    let wall_s = geo(&mut e, &wall, Some(proj2));
    let r_side = render(&mut e, Some(grey), wall_s, side);
    // (5) as in a scene: an untextured mesh over a background
    let plain = geo(&mut e, &quad, None);
    let r_plain = render(&mut e, Some(grey), plain, cam);
    e.set_frame(1);
    e.graph.rehash(&e.sources);
    let mut fails = 0;
    let mut check = |name: &str, v: f64, tol: f64| {
        let ok = v <= tol;
        fails += (!ok) as usize;
        println!("{name}: {v:.6} (tolerance {tol}) {}", if ok { "OK" } else { "DIFFERS" });
    };
    let full = |e: &mut adam_engine::Engine, n| e.read_luma(n, 0, 0, W as i32, H as i32);
    let t0 = std::time::Instant::now();
    let a = full(&mut e, r_mesh);
    println!("mesh render: {:.2} s (USD reading included)", t0.elapsed().as_secs_f64());
    let b = full(&mut e, r_card);
    // inside the card (edges: the card's coverage is analytic, the mesh's is ray sampled)
    let inner = |r: &adam_engine::tracker::Region| -> Vec<f32> { (150..390).flat_map(|y| (250..710).map(move |x| (x, y))).map(|(x, y)| r.data[y * W as usize + x]).collect() };
    let (ia, ib) = (inner(&a), inner(&b));
    check("mesh with UVs = card (mean difference at the centre)", ia.iter().zip(&ib).map(|(x, y)| (x - y).abs() as f64).sum::<f64>() / ia.len() as f64, 1e-3);
    check("mesh with UVs = card (mean difference, whole image)", mad(&a, &b), 5e-3);
    // the mesh's data passes equal the card's (inside)
    for pass in ["depth", "P", "N"] {
        let (_, _, pa) = e.read_pixels(r_mesh, pass, 250, 150, 710, 390);
        let (_, _, pb) = e.read_pixels(r_card, pass, 250, 150, 710, 390);
        let d = pa.iter().zip(&pb).map(|(a, b)| (0..3).map(|k| (a[k] - b[k]).abs()).fold(0.0f32, f32::max)).fold(0.0f32, f32::max);
        check(&format!("pass {pass} of the mesh = the card's (max difference)"), d as f64, 1e-4);
    }
    let texi = full(&mut e, tex);
    let s = full(&mut e, r_self);
    check("projection from the render camera = the image (mean difference)", mad(&s, &texi), 2e-3);
    let at = |r: &adam_engine::tracker::Region, x: i32, y: i32| r.data[(y * W as i32 + x) as usize];
    let lum = |c: [f32; 3]| 0.272229 * c[0] + 0.674082 * c[1] + 0.0536895 * c[2];
    let sidec = geo3d::camera_of(&e.graph, side).unwrap();
    let projc = geo3d::camera_of(&e.graph, projector).unwrap();
    let px = |p: [f64; 3]| {
        let (q, _) = sidec.project(p, W, H).unwrap();
        (q[0] as i32, (H as f64 - q[1]) as i32)
    };
    let side_img = full(&mut e, r_side);
    let (ox, oy) = px([0.0, 0.0, 0.0]);
    check("shadow of the blocker: centre of the wall without projection (background)", (at(&side_img, ox, oy) - lum([0.2, 0.2, 0.2])).abs() as f64, 1e-3);
    let lit = [1.0, 0.5, 0.0];
    let (lx, ly) = px(lit);
    let (pq, _) = projc.project(lit, W, H).unwrap();
    check("out of the shadow: the wall receives the image", (at(&side_img, lx, ly) - at(&texi, pq[0] as i32, (H as f64 - pq[1]) as i32)).abs() as f64, 0.03);
    // (4) shadows between objects: a card in front of a projected mesh, a mesh in front of a
    // projected card (projector at z = 5, blocker 0.2 wide at z = 2.5: shadow 0.4 wide)
    let camc = geo3d::camera_of(&e.graph, cam).unwrap();
    let pxc = |p: [f64; 3]| {
        let (q, _) = camc.project(p, W, H).unwrap();
        (q[0] as i32, (H as f64 - q[1]) as i32)
    };
    let proj3 = e.graph.add("Project", NodeKind::Project(Box::new(ProjectParams::default())), vec![Some(tex), Some(projector)], [0.0, 0.0]);
    let blocker_card = e.graph.add("Card", NodeKind::Card(Box::new(CardParams { translate: [0.0, 0.0, 2.5], uniform_scale: 0.2, ..Default::default() })), vec![Some(grey)], [0.0, 0.0]);
    let quad_p = geo(&mut e, &quad, Some(proj3));
    let scn_a = e.graph.add("Scene", NodeKind::Scene, vec![Some(quad_p), Some(blocker_card), None, None, None, None], [0.0, 0.0]);
    let r_a = render(&mut e, Some(grey), scn_a, cam);
    let wall_card = e.graph.add("Card", NodeKind::Card(Box::new(CardParams::default())), vec![Some(proj3)], [0.0, 0.0]);
    let quad_plain = geo(&mut e, &quad, None);
    let ax = e.graph.add("Axis", NodeKind::Axis(Box::new(AxisParams { translate: [0.0, 0.0, 2.5], uniform_scale: 0.2, ..Default::default() })), vec![Some(quad_plain)], [0.0, 0.0]);
    let scn_b = e.graph.add("Scene", NodeKind::Scene, vec![Some(wall_card), Some(ax), None, None, None, None], [0.0, 0.0]);
    let r_b = render(&mut e, Some(grey), scn_b, cam);
    e.graph.rehash(&e.sources);
    let (cx0, cy0) = pxc([0.0, 0.0, 0.0]);
    let lit2 = [0.38, 0.1, 0.0];
    let (lx2, ly2) = pxc(lit2);
    let (pq2, _) = projc.project(lit2, W, H).unwrap();
    let expect2 = at(&texi, pq2[0] as i32, (H as f64 - pq2[1]) as i32);
    let ia = full(&mut e, r_a);
    let ib = full(&mut e, r_b);
    check("card in front of a projected mesh: shadow at the centre (background)", (at(&ia, cx0, cy0) - lum([0.2, 0.2, 0.2])).abs() as f64, 1e-3);
    check("card in front of a projected mesh: out of the shadow, the image", (at(&ia, lx2, ly2) - expect2).abs() as f64, 0.03);
    check("mesh in front of a projected card: shadow at the centre (background)", (at(&ib, cx0, cy0) - lum([0.2, 0.2, 0.2])).abs() as f64, 1e-3);
    check("mesh in front of a projected card: out of the shadow, the image", (at(&ib, lx2, ly2) - expect2).abs() as f64, 0.03);
    // S in the 3D view: the mesh under the centre of the render picks its ReadGeo and its prim
    let camc = geo3d::camera_of(&e.graph, cam).unwrap();
    let hit = e.pick_3d(mesh, &camc, (W, H), [W as f64 / 2.0, H as f64 / 2.0]);
    println!("pick at the centre: {:?}", hit.as_ref().map(|h| (h.node, &h.prim)));
    check("click on the mesh: its ReadGeo and a prim with its box", if hit.as_ref().is_some_and(|h| h.node == mesh && h.prim.is_some() && h.corners.is_some()) { 0.0 } else { 1.0 }, 0.0);
    check("click off the mesh: nothing", if e.pick_3d(mesh, &camc, (W, H), [2.0, 2.0]).is_none() { 0.0 } else { 1.0 }, 0.0);
    // the image again after the passes were viewed (viewer: rgba, depth, forward, rgba)
    for r in [r_mesh, r_side, r_plain] {
        let before = full(&mut e, r);
        for layer in ["depth", "forward", "P", "N"] {
            let _ = e.read_pixels(r, layer, 0, 0, W as i32, H as i32);
        }
        check("rgba viewed again after the passes = rgba before (mean difference)", mad(&full(&mut e, r), &before), 0.0);
    }
    println!("{}", if fails == 0 { "MESHES: CONFORMING" } else { "MESHES: DIFFERENCES" });
    Ok(())
}
