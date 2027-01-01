//! usd_camera_check (no GPU): a USD scene with an animated camera (film offsets, rotation,
//! Y-up and Z-up stages) is written by the bundled Python; USD itself projects a few world
//! points (its frustum); Gear Comp imports the camera and projects the same points. The pixel
//! positions must match.
use adam_engine::geo3d;

const W: u32 = 1920;
const H: u32 = 1080;

const MAKE: &str = r#"
import json, sys
from pxr import Usd, UsdGeom, Gf
out, up = sys.argv[1], sys.argv[2]
stage = Usd.Stage.CreateNew(out)
UsdGeom.SetStageUpAxis(stage, up)
stage.SetStartTimeCode(1); stage.SetEndTimeCode(3)
rig = UsdGeom.Xform.Define(stage, "/rig")
rig.AddRotateYOp().Set(12.0)
cam = UsdGeom.Camera.Define(stage, "/rig/cam")
x = UsdGeom.Xformable(cam.GetPrim())
t = x.AddTranslateOp()
for f, v in ((1, (1.0, 2.0, 10.0)), (3, (3.0, 1.0, 8.0))):
    t.Set(Gf.Vec3d(*v), f)
x.AddRotateXYZOp().Set(Gf.Vec3f(-10.0, 20.0, 5.0))
cam.GetFocalLengthAttr().Set(35.0)
cam.GetHorizontalApertureAttr().Set(36.0)
cam.GetVerticalApertureAttr().Set(20.25)
cam.GetHorizontalApertureOffsetAttr().Set(1.2)
cam.GetVerticalApertureOffsetAttr().Set(-0.6)
cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.5, 5000.0))
stage.Save()
pts = [(0.0, 0.0, 0.0), (2.0, 1.0, -3.0), (-1.5, 2.5, 1.0)]
res = {}
for f in (1, 2, 3):
    gc = cam.GetCamera(Usd.TimeCode(f))
    fr = gc.frustum
    vp = fr.ComputeViewMatrix() * fr.ComputeProjectionMatrix()
    row = []
    for p in pts:
        q = vp.Transform(Gf.Vec3d(*p))  # world (stage axes) -> NDC
        row.append(((q[0] + 1) / 2 * %W%, (q[1] + 1) / 2 * %H%))
    res[f] = row
print(json.dumps({"pts": pts, "res": res}))
"#;

fn main() -> anyhow::Result<()> {
    let py = adam_engine::install::python().ok_or_else(|| anyhow::anyhow!("USD Python not found"))?;
    let dir = std::env::temp_dir().join("adam_usd_camera_check");
    std::fs::create_dir_all(&dir)?;
    let script = dir.join("make.py");
    std::fs::write(&script, MAKE.replace("%W%", &W.to_string()).replace("%H%", &H.to_string()))?;
    let mut fails = 0;
    for up in ["Y", "Z"] {
        let usd = dir.join(format!("cam_{up}.usda"));
        let _ = std::fs::remove_file(&usd);
        let out = adam_engine::install::python_command(&py).arg(&script).arg(&usd).arg(up).output()?;
        if !out.status.success() {
            anyhow::bail!("{}", String::from_utf8_lossy(&out.stderr));
        }
        let v: serde_json::Value = serde_json::from_slice(&out.stdout)?;
        let path = usd.to_string_lossy().to_string();
        let (cams, start, end) = geo3d::usd_cameras(&path).map_err(|e| anyhow::anyhow!(e))?;
        let samples = geo3d::usd_camera_samples(&path, "/rig/cam").map_err(|e| anyhow::anyhow!(e))?;
        println!("{up} up: cameras {cams:?}, frames {start} to {end}, {} samples", samples.len());
        let cp = geo3d::CameraParams { samples, use_file: true, ..Default::default() };
        let mut worst = 0f64;
        for f in 1..=3 {
            let cam = cp.at(f);
            for (i, p) in v["pts"].as_array().unwrap().iter().enumerate() {
                let p: Vec<f64> = p.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
                // the stage's axes: a Z-up point is turned like the camera (x, y, z) → (x, z, −y)
                let pw = if up == "Z" { [p[0], p[2], -p[1]] } else { [p[0], p[1], p[2]] };
                let r = &v["res"][f.to_string()][i];
                let (ex, ey) = (r[0].as_f64().unwrap(), r[1].as_f64().unwrap());
                let (q, _) = cam.project(pw, W, H).expect("point behind the camera");
                worst = worst.max((q[0] - ex).abs().max((q[1] - ey).abs()));
            }
        }
        let ok = worst < 1e-3;
        fails += (!ok) as usize;
        println!("   max difference {worst:.6} px {}", if ok { "OK" } else { "DIFFERS" });
    }
    println!("{}", if fails == 0 { "USD CAMERA: CONFORMING" } else { "USD CAMERA: DIFFERENCES" });
    Ok(())
}
