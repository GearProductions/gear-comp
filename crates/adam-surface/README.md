# Resolve a surface through a moving camera

Build with `cargo build --release --locked -p adam-surface`. Run `gear-comp-surface shot.json` once per uninterrupted shot. It writes one JSON record per selected output, then a summary. A failure returns a nonzero exit and an error record. Completed frames can be reused.

```json
{
  "output": "patch/v001",
  "settings": {
    "rgb_part": 0, "depth_part": 1, "depth_channel": "Z.Z",
    "min": [-20, -0.15, -100], "max": [20, 0.15, 100],
    "feather": 0.1, "tolerance": 0.02,
    "drift": [0.0, 0.0, 0.005], "radius": 1, "strength": 0.75
  },
  "frames": [
    {"file":"lit.0101.exr","eye":[1,3,7],"aim":[0,0,0],"up":[0,1,0],"focal_px":1500},
    {"file":"lit.0102.exr","eye":[2,3,7],"aim":[0,0,0],"up":[0,1,0],"focal_px":1500},
    {"file":"lit.0103.exr","eye":[3,3,7],"aim":[0,0,0],"up":[0,1,0],"focal_px":1500}
  ],
  "select": [1]
}
```

All paths are relative to the manifest; the output folder must be inside the manifest's folder. Use an owned output directory and immutable inputs. Supply consecutive frames at a uniform interval. Use separate jobs for cuts, exposure changes and dissolves. `select` is optional and uses ascending zero-based array indices. Each patch is numbered like its plate: the number ending the plate's file name, or the plate's optional `"frame"`, else its index. With the example above, composite `surface.0102.exr` over `lit.0102.exr` in scene-linear light.

- The source is straight linear RGB with positive forward camera Z and matching zero-origin display windows, in square pixels (an anamorphic plate is refused: unsqueeze it first). A pixel with depth 0, an infinite depth or a colour that is not a finite number is no sample: it gets no coverage and is not used by the other frames. Supply the camera position, a target point, a nonparallel up axis and focal length in square pixels. Use centered perspective cameras without distortion.
- The world box selects visible first hits. This depth-based matte works without the `gear.ai-models` add-on. Feather is the distance inside the box. Set radius 0 for extraction alone. Outputs are full-float premultiplied RGBA patches with the box matte in alpha. The source plates, transforms and AOVs are left alone.
- Radius 1–8 gives a symmetric window shortened at the shot ends. Each pixel is projected into the other cameras with optional constant world displacement per frame. Bilinear taps outside the box, or whose depth differs from the expected Z by more than `tolerance` times that Z (0.02: 2 %), are discarded. Inside the feather a neighbour's sample weighs as much as its matte, and the patch's alpha is the centre plate's matte, applied once. The centre always contributes. Start with a low strength and inspect silhouettes and moving reflections. Fast acceleration, independent objects and breaking surf need their own motion treatment.
- The rolling window holds at most 2 × radius + 1 decoded frames. Per-output BLAKE3 records cover the input bytes and cameras in that window, settings, implementation source and output bytes. A new selection can reuse overlaps. Recheck after dependency or toolchain changes in a fresh directory. Do not edit the cached images as source material.
