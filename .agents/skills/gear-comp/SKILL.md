---
name: gear-comp
description: Composite or grade shots in Gear Comp (Adam), inspect a live graph, reproduce a Write or render sparse review frames from the command line. Use for linear EXR passes, OCIO and movie delivery with sound.
---

# Work from the actual graph

Open a working copy of the scene (`.gcomp`; older ones end in `.adam`) with its relative assets intact. Enumerate Read and Write paths, including absolute paths. Identify the intended output and its display transform. A copy can still write to the approved plate. Redirect the review Write to a fresh folder.

For unstable surface reflections, `gear-comp-surface shot.json` (build it first: `cargo build --release -p adam-surface`) projects linear RGB and camera Z across one shot and writes a premultiplied EXR patch. Use radius 0 for a world-space matte. Review edges and real motion before increasing strength. See crates/adam-surface/README.md.

## Reproduce one frame

Use the graph frame from the edit. Preserve its number for animated kernels and grain. On a flight composite check the subject, full volume and mist up to the surface against the same camera and resolution. A plate baked against an older mountain silhouette can leave a ghost. Check the occlusion boundary before adjusting the grade.

```text
gear-comp --scene shot.gcomp --write Delivery --frames 21,35-37,47 --ocio path/to/config.ocio --json
```

To list destinations on a machine without plates or a graphics device, run `gear-comp --scene shot.gcomp --dry-run --paths-only --json`. Use explicit Sequence, Still or Custom range Writes. Supply the frames in a custom range, scene in/out or `--frames`. For images a `--chunk` can supply them too. Select a subset with `--write`. The command rejects Auto, `{proj}`, `{cam}`, edits and hooks. Resume options can still inspect output files. The list says where frames would go. Check the source files separately. Omit `--paths-only` for a dry run with the scene open.

For a growing sequence, set the Read’s first and last source frames explicitly. Use the error rule for missing input and check the requested files before launch. With an inferred range, even `--strict` can legally hold the last file when a render arrives late. Verify motion across batch joins before adding grain.

A Read's `exr_space` setting says how an EXR's colour layers reach ACEScg: `auto` goes by the header of each layer's part, a name (`acescg`, `aces2065-1`, `lin_rec709`, `lin_p3d65`, `lin_rec2020`, `lin_awg4`) comes before it, and nothing (every scene made before the setting) leaves the pixels as they are. An EXR written by Gear Comp itself (`gear-comp/version` in its header) is taken as ACEScg whatever space it names: earlier Writes copied that name from their source. The node says so; name the space yourself if its pixels were passed through unconverted. Before you turn it on in an older scene, look for an OCIOColorSpace after the Read: both together convert twice. Depth, normals, Cryptomatte and other data are never converted.

Use the actual Write name. Without a selector multiple enabled Writes may run. Check each rendered frame, the exit code and missing conversion warnings. On older builds set the OCIO environment to the same absolute config. Compare the reference through a real colour conversion. A matching thumbnail alone cannot prove the path.

Group sparse frames per graph. Reuse unchanged linear inputs on fast storage. When profiling, separate source decode, GPU work, colour conversion, readback and output. For moving work inspect consecutive frames across the cut, especially the last moving image under a lockup. A focus correction can overshoot by one frame.

## Change a scene without the window

```text
gear-comp --scene shot.gcomp --set Grade1.gain=1.2,1.1,1,1 --set Plate.path=plates/v02.####.exr --save shot_v002.gcomp --json
gear-comp --apply steps.json --save new.gcomp --render
```

`--set` takes a node's name and a setting as an expression names it. `steps.json` is a list of agent tool calls, `{"tool", "args", "label"}`; `"$label.id"` is a value of an earlier result, and `node_types` lists what `create_node` makes (Read included). Without `--scene` the steps start from an empty scene. Read the `changed` events for the old and new values. The first failure exits with 2 and writes nothing. `--save` alone renders nothing. A new Write carries a display transform: clear it (`--set Write1.display=`) for a linear EXR.

With `--track-mattes`, Gear Comp computes missing mattes beside the saved scene and renders. Computing mattes requires the Windows add-on `gear.ai-models` and the model files. Stored mattes, Cryptomatte files and tracks render without it.

## Check a movie with sound

For timed tones, resonances and surface noise, inspect `gear-comp-review --score --schema`. Run `--score --check score.json` to measure the mix, `--score score.json` to render it and `--score --verify score.json` to compare the resulting WAV with the score. Its `recordings` place parts of WAV files beside the tones. [Example and timing rules](../../../crates/adam-video/REVIEW.md#render-a-timed-stereo-score).

For loudness, cancellation and possible peaks between samples, look for `measure_mix` in `gear-comp-review --take --schema`. Run `--take --check levels.json` on the rendered 48 kHz WAV with a fresh output name and [read the mix report](../../../crates/adam-video/REVIEW.md#measure-a-finished-mix). Listen to the result too.

Read `gear-comp-review --schema`, then preflight the ordered frames and conformed mix with `gear-comp-review --check job.json`. Round the total stereo sample count once over the cut. For a 48 kHz, 24-bit source, confirm PCM24 support and compare the recovered MOV audio payload with the WAV samples. MP4 encodes AAC. Check the first audible hit against the decoded picture. A clean preflight checks headers, so test a real export too.

For a partial reprint, send changed frames to a fresh folder and keep the approved paths for the rest. If `--schema` lists `frame_sha256`, pin reused PNGs in edit order with SHA-256 values from the approved transfer receipt. Use `null` for new pictures. Check `frames_sha256_verified` in the export summary against the number of pinned positions, including holds. [Reprint example](../../../crates/adam-video/REVIEW.md#reuse-approved-pngs).

Check the finished mix with `gear-comp-review --verify-audio master.mov mix.wav` or `gear-comp-review --verify-audio review.mp4 mix.wav --exact-aac`. On MP4 the flag compares AAC packets with the same encoder. Omit it on a different encoder build for a decoded signal comparison. Inspect silent channels, full-scale samples and timing in [the report](../../../crates/adam-video/REVIEW.md#verify-the-finished-soundtrack).

When listed in `--help`, run `gear-comp-review --verify job.json` after writing the main output and review copies. Check `verification` for each output. ProRes PCM must match the WAV exactly. For AAC, inspect the per-channel `error_dbfs` and `snr_db` against the mix. A wrong equal-length WAV can still pass the timing checks. Use Gear View conform for picture content.

For a picture-only review of existing footage, check for `silent` in `gear-comp-review --extract --schema`. Use `"silent": true` and omit `soundtrack`. Run `--extract --check`, export, then `--extract --verify` to compare picture packets and reject extra tracks. See [the silent copy example](../../../crates/adam-video/REVIEW.md#copy-pictures-without-audio).

For a mix change on a locked H.264 MP4, check `gear-comp-review --extract --schema` for MP4 support. Use the approved file as `source`, one `windows` range from zero through the final frame, the same `fps`, the new `soundtrack` and a separate MP4 `output`. Check the job, then run `--extract` to copy the video and encode only the audio. Run `--extract --verify-pictures` on the same job to check the MP4 video, then check the decoded AAC separately.

For a pickup, use `gear-comp-review --conform-wav plan.json mix.wav pickup.wav` if listed in `--help`. Use Gear Cut plan windows, the complete mix and a fresh output. Add `--fps N/D` for fractional rates. Use the full mix again for the full edit.

For a shot revision, encode only the changed windows and request independent pictures at their starts. If `--extract --schema` advertises MP4 replacement, provide the full timeline, matching avc1 pickup, Gear Cut ranges and full WAV. Run `--extract --check` to prove IDR joins and timing. After export run `--extract --verify-pictures`. See [the example](../../../crates/adam-video/REVIEW.md#revise-complete-shots-in-an-h264-mp4).

## Edit in the artist's window

For an authorized live edit inspect `gear-comp --call --list`, `gear-comp --call list_scenes` and `gear-comp --call scene_overview`. Confirm the scene, current frame and actual node ID. Read the parameter paths, animation and values before applying edits. Check the viewer, histogram, graph readback and a rendered Write. Deliver the editable graph and its required plates together.

For a partial revision of a MOV or MXF master, encode the changed ranges in ascending order with the same settings. In `gear-comp-review --extract` set `replacement.source` to that movie and `replacement.windows` to the inclusive zero-based master ranges. Use the complete conformed mix for the selected edit. Preflight with `--check`. After export run `gear-comp-review --extract --verify job.json` against the same inputs to compare all picture packets, PCM and timing. View every join. See crates/adam-video/REVIEW.md.
