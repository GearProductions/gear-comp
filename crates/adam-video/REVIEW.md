# Review movies with or without a synchronized mix

Build Gear Comp's video tools with `cargo build --release --locked -p adam-video --bin gear-comp-review` and the shared libraries in [BUILDING.md](../../BUILDING.md). The input pictures already contain the display transform. The writer uses the existing Rec.709 presets, with no second grade. Flatten alpha before export.

| Command | Result |
| --- | --- |
| `gear-comp-review --schema` | Print the JSON job schema |
| `gear-comp-review --check job.json` | Read all PNG headers, dimensions and any WAV metadata without creating a movie |
| `gear-comp-review job.json` | Decode each picture, interleave any mix and publish on success |
| `gear-comp-review --verify job.json` | Read the existing outputs, verify picture timing and check each mix or the absence of audio |
| `gear-comp-review --verify --measure-pictures job.json` | Measure decoded RGB and alpha against the source edit after verification. |

Paths are relative to the manifest. List each frame in play order, repeating a path to hold it. Supply the frame rate as two positive integers. This example needs a stereo PCM16 or PCM24 WAV of 4,004 sample pairs at 48 kHz.

```json
{
  "frames": ["frames/0001.png", "frames/0002.png"],
  "fps": [24000, 1001],
  "soundtrack": "mix.wav",
  "preset": "mp4_h264",
  "output": "review.mp4"
}
```

For a silent loop or working picture edit, replace the `"soundtrack": "mix.wav"` line with `"silent": true`. This writes a video track only on the primary and every companion. `--verify` checks each picture clock and rejects any audio track, even one containing silence. Leaving both fields out fails. Keep `soundtrack` for a mixed edit. A missing file, a null value or a bad mix length always fails.

For MP4 review, add an optional `"intra_frames": [0, 24, 72]` to request independently coded pictures at selected edits. Use zero-based indices into the ordered frame list, with no repeats and in increasing order. For example, an edit of 288 frames ends at index 287. A request at that index can reduce residual detail in a fade to black. The check validates indices before writing. The encoder decides whether to honour a request. Verify the decoded pictures when fades or cuts matter. ProRes already codes every picture independently.

With `h264_nvenc`, the writer requests an IDR picture at each listed frame so a player can start decoding there. NVENC can still use B pictures elsewhere. Before replacing pictures with `--extract`, run `--extract --check` on the job. MP4 replacement also requires presentation in decode order.

For a QuickTime master, choose `mov_prores422hq`, `mov_prores4444` or `mov_prores4444xq` and a `.mov` suffix. All three preserve the PCM mix at the source bit depth. All presets accept the same stereo 16-bit or 24-bit WAV. MP4 carries AAC at 256 kb/s. The writer checks the sample count rounded once over the entire edit. It starts audio at the first picture and requires an exact fit. Trim or pad the source mix before exporting.

Choose `mov_prores4444` for full chroma resolution, fine coloured edges or a PNG alpha channel. Choose `mov_prores4444xq` for fine textures if larger files are acceptable. The XQ preset selects the encoder's default quantization matrix explicitly. Automatic selection can yield the same pictures as ordinary 4444. File size and any reduction in error depend on the material. For either profile the writer feeds 10-bit YUVA 4:4:4 samples to the encoder. RGB images become opaque. RGBA samples keep straight alpha. Both variants work as the primary output and in `extra_outputs`. Verification checks each profile separately. Size reductions average each channel separately, including alpha. For translucent edges, keep the full size or prepare the scaled plates in Comp. Other presets ignore alpha, so composite against the intended background before making opaque reviews.

For network plates or slow PNG decoding, set `"decode_workers": 2` in the manifest. Values from 1 to 4 overlap decoding with the encoder while retaining edit order, including repeated frames and intra requests. Each worker may hold one extra RGBA float frame (about 127 MiB at 3840 × 2160) plus decoder scratch space. Try a short representative cut before increasing this value. Omit the field or set it to zero for inline decoding. The PNG header check uses the same worker limit by default.

On shared storage, try `GEAR_COMP_REVIEW_HEADER_WORKERS=12` to overlap more PNG opens during the header check in `--check`, export and `--verify`. This machine setting accepts 0 (inline) through 16. It leaves full frame decoding at the job's `decode_workers` limit. Failures still report the first bad frame in edit order.

A failed job exits with code 1 and prints a JSON error. A successful export prints JSON progress every 24 frames followed by a summary with the selected encoder. The encoder and full pixel data are exercised only on export. Fix a rejected frame or mix and run the same job again. Only the completed movie replaces the existing output. Run one job per destination at a time.

`cargo test --release --locked -p adam-video --bin gear-comp-review --test review` creates synthetic plates, tests a missing frame and a wrong duration, then checks every PCM sample of the recovered export. No window is needed.

## Reuse approved PNGs

Print changed frames to a fresh folder. Keep the approved PNGs in place and list both folders' pictures in play order. To catch a stale file or swapped frames, copy SHA-256 values from the approved transfer receipt in the original edit order. Replace the example digest below with the one for the first picture.

```json
{
  "frames": ["approved/0001.png", "new/0002.png"],
  "frame_sha256": ["b1ddadef82d94540a7e7c647b527468683f75aa985f0a197a15e79ec197366d5", null],
  "fps": [24000, 1001],
  "soundtrack": "mix.wav",
  "preset": "mp4_h264",
  "output": "revision.mp4"
}
```

Omit `frame_sha256` for an unpinned edit. Otherwise give one entry per frame and pin at least one. Each entry is 64 hexadecimal digits in either case or `null` to skip that position. Repeat the digest for each held frame. The digest covers the entire PNG file, so even a metadata change counts.

`--check` and plain `--verify` validate the list without hashing PNGs. Export compares each pinned file with its digest and decodes the same bytes. Each active worker can hold one extra compressed PNG. A mismatch stops the export before any movie is replaced. The successful export summary gives the number of checked edit positions in `frames_sha256_verified`. Extra outputs leave that count unchanged.

## Measure the decoded pictures

```sh
gear-comp-review --verify --measure-pictures job.json
```

This optional readback runs the normal timing and audio checks, then decodes every picture of every output. It reopens the ordered PNGs once for all outputs and checks each supplied SHA-256 pin against the bytes it decodes. It uses the exporter's floating-point averages for half and quarter size. For an edit with three companions, allow for four open movie decoders as well as the PNG workers.

Each output gains a `pictures` object with the frame and pixel counts, combined `rgb`, individual `red`, `green`, `blue` and, for profiles that carry it, `alpha`. The stream fields give the declared format and colour tags. The comparison uses the reader’s decoded display values clamped to 0 through 1. Each group reports `bias` (decoded minus reference), mean absolute error (`mae`), root mean squared error (`rmse`) and maximum absolute error (`max_abs`). The RGB figures weight every colour component equally and exclude alpha. `worst_rgb.index` is the zero-based edit position with the highest RGB RMSE, taking the first on a tie. Use `worst_rgb.rmse` to decide which pictures to inspect.

Measurement reports errors without imposing a quality threshold. A successful command means that the checks and readback completed. Lossy codecs normally give nonzero errors. A failed pin, missing alpha or unreadable frame fails the command before the report.

## Verify the finished soundtrack

Compare a delivered movie with its 48 kHz stereo WAV, including an export made from PNGs. These commands read the picture clock, skip picture payloads where the demuxer permits and decode only audio. They write no files.

~~~text
gear-comp-review --verify-audio master.mov mix.wav
gear-comp-review --verify-audio review.mp4 mix.wav
gear-comp-review --verify-audio review.mp4 mix.wav --exact-aac
gear-comp-review --verify-audio review.mp4 mix.wav --measure-mix
~~~

Add `--measure-mix` to see how the finished movie sounds next to the reference WAV. The same verification pass reports programme loudness, estimated fourfold peak, stereo correlation and mono RMS under `mix.wav` and `mix.movie`. These use the [take measurements](#measure-a-finished-mix) on the same span of the picture clock, excluding AAC priming and tail padding. The flag also works with `--exact-aac`. It changes neither the pass criteria nor the existing `audio` report.

The audio track determines the comparison. PCM requires matching 16- or 24-bit samples. A single changed sample fails with its zero-based pair and channel. For MP4 made here, **use `--exact-aac` on the export machine**. It compares every AAC packet and timestamp with a fresh in-memory encode of the WAV. The same encoder build and settings matter. Lossy encoding can map different WAVs to the same packets.

Without that flag the AAC check detects timing, level and content errors by comparing each decoded channel at zero lag. It can miss small balance changes. RMS error may reach 20% of the reference overall and 30% in a half-second window, with noise allowances of −100 and −60 dBFS respectively added in power. A one-sample shift that improves total squared error by over 15% above the noise floor fails too.

Broadband noise can exceed the RMS limits even with a correct encode. When every packet matches, `within_tolerance: false` flags the channel for listening and the check can still pass. Unexpected silence, a timing error or a better one-sample alignment still fails.

Check `audio_verified` and `audio.channels` for left and right peak, RMS, error RMS, normalized correlation, exact silence and full-scale sample counts. Review full-scale samples by ear. A peak at full scale alone cannot prove clipping. `audio.samples` counts stereo pairs on the picture clock. AAC `priming` and `padding` count the excluded leading and trailing pairs. `decoded_samples` may include the tail if the decoder leaves it for the player to trim. The comparison stops at the WAV boundary. A failed check exits with code 1 and a JSON error.

## Set the target rate of an H.264 review

For fast motion or fine textures, try `"h264_kbps": 60000` on an `mp4_h264` output. This requests 60 Mbit/s of video. The encoder controls the achieved rate and may constrain the range. Audio stays at its usual setting.

The primary output and each entry in `extra_outputs` accept independent targets. For example, a ProRes master could include these copies.

~~~json
"extra_outputs": [
  {"preset":"mp4_h264", "output":"detail.mp4", "h264_kbps":60000},
  {"preset":"mp4_h264", "output":"small.mp4", "half_size":true, "h264_kbps":8000}
]
~~~

Omitting the field keeps the existing target of 0.2 bits per pixel per picture, with a 1 Mbit/s floor. An explicit target is a positive integer in decimal kbit/s. The writer requests a peak of twice the target. Both must fit a signed 32-bit bit rate. `--check` and the export summary echo each explicit request. An explicit rate on a ProRes output is an error.

## Request Media Foundation quality on Windows

For very fine texture or dark gradients, `"h264_mf_quality": 95` selects the Windows `h264_mf` encoder with quality control and the archive scenario. Higher values request more detail. File size varies with the pictures. This mode is useful when increasing the bit rate alone leaves the decoded pictures unchanged.

Use one integer from 1 through 100 on an `mp4_h264` output. Omit `h264_kbps` on that output. Other outputs can still use their own bit rates or quality settings. For example, these two review copies can share a ProRes master job.

~~~json
"extra_outputs": [
  {"preset":"mp4_h264", "output":"texture.mp4", "h264_mf_quality":95},
  {"preset":"mp4_h264", "output":"proxy.mp4", "half_size":true, "h264_kbps":6000}
]
~~~

`--check` validates the request without opening an encoder. Export requires Media Foundation for this output, overriding the automatic encoder list and `GEAR_COMP_H264_ENCODER`. If it cannot open, the export fails. Omit `h264_mf_quality` to restore the usual encoder selection. The summary records the request and the encoder used. Compare the decoded image with its plate before selecting a setting.

## Make a master and review copies from one read

An ordinary PNG edit can include up to three `extra_outputs` that share the same decoded frames. A master using `"preset": "mov_prores422hq"` and `"output": "spot.mov"` could include this property.

~~~json
"extra_outputs": [
  {"preset": "mp4_h264", "output": "spot.mp4"},
  {"preset": "mp4_h264", "output": "spot-HD.mp4", "half_size": true},
  {"preset": "mp4_h264", "output": "spot-mobile.mp4", "quarter_size": true}
]
~~~

Each output gets the same edit, intra-frame requests and soundtrack. Choose one size per copy. Without a size flag the copy keeps the original dimensions. `half_size` averages 2 × 2 display-ready samples. Both input dimensions must be divisible by four. `quarter_size` averages 4 × 4 samples and requires both dimensions to be divisible by eight. For example, 3840 × 2160 gives 1920 × 1080 and 960 × 540. The writer builds each requested size once per frame, reusing the floating-point half-size buffer for the second reduction.

Keep all output paths distinct. Run `--check` to inspect the resolved paths and dimensions. Each active encoder uses resources, so test concurrent hardware sessions on a short selection first. Pixel decoding must succeed for the whole edit before any file is published. Each file is finalized independently. The summary lists the encoder selected for each destination.

## Verify the published movies

Run `gear-comp-review --verify job.json` after export. Give it the same job
file, PNG headers and WAV as the writer. It reads each existing movie
once and leaves it untouched. The result adds a `verification` object to
the main output and each requested companion. A missing file, unexpected
dimensions, codec, frame timestamp, missing mix or broken sample clock
fails the command.

- `video_packets` and `keyframes` count the movie's picture packets.
  Presentation order can differ from packet order in H.264.
- `audio_sample_pairs` counts the stereo mix at 48 kHz. A ProRes 422 HQ
  MOV must contain every sample of the job's PCM16 or PCM24 WAV, in
  order. A successful comparison sets `pcm_exact` to true.
- For MP4 the check decodes AAC, aligns to presentation time and compares
  only the occupied samples after priming and before padding. Inspect
  `aac.signal_dbfs`, `aac.error_dbfs` and `aac.snr_db`, each a pair of
  left and right values. The first is the RMS level of the reference,
  the second the RMS of decoded minus reference and the third their
  difference in dB. Zero power and undefined ratios give JSON null.
  `pcm_exact` is false. A successful run confirms timing and decodability.
  A different WAV of equal length can still pass. Set quality limits on
  the reported errors for your material.

Check picture content separately. For example, with a matching sequence
use `gear-view-cli conform review.mp4 --reference frames/0001.png`
and inspect any ambiguous frames in still holds.

## Change only the sound of an H.264 MP4

Keep the approved MP4 and the exact cut. Supply a stereo 48 kHz PCM16 or PCM24 WAV and a different MP4 output. For a 240-frame review at 24 fps, use 480,000 sample pairs.

~~~json
{
  "source": "approved.mp4",
  "windows": [[0, 239]],
  "fps": [24, 1],
  "soundtrack": "mix.wav",
  "output": "revised.mp4"
}
~~~

Run `gear-comp-review --extract --check mix.json` and then `gear-comp-review --extract mix.json`. The source needs one constant-rate H.264 video track starting at zero. Use a single inclusive window spanning **all** the pictures. The command copies the video packets in decode order, retains their presentation times and encodes the supplied mix to AAC. It needs no video encoder or GPU. It drops the original audio and other tracks. Export checks packet timing, including reordered pictures, before replacing the output.

Run `gear-comp-review --extract --verify-pictures mix.json` to compare the delivered MP4 with its source. It reads both videos in decode order and compares stream headers, payloads, keyframe flags, presentation times, decode times and durations. No frames are decoded or written. Success returns `"pictures_verified":true` and `"audio_verified":false`. [Check the AAC against the WAV](#verify-the-finished-soundtrack) separately. The full `--verify` check below requires a MOV with PCM.

## Render a timed stereo score

Use `gear-comp-review --score` to layer tones and filtered noise on the film clock. Save this short strike and its second, softer resonance as `score.json`.

~~~json
{
  "length": 48,
  "fps": [24, 1],
  "output": "mix.wav",
  "gain_db": -3,
  "room_seconds": 1.4,
  "fade_out_ms": 100,
  "cues": [
    {"frame": 6, "hz": 370, "duration_ms": 1100, "gain_db": -9, "attack_ms": 1, "decay_ms": 310, "release_ms": 120, "send": 0.3},
    {"frame": 6, "offset": 41, "hz": 928, "end_hz": 901, "duration_ms": 380, "gain_db": -17, "pan": 0.2, "decay_ms": 82, "release_ms": 30},
    {"frame": 6, "hz": 3100, "bandwidth_hz": 1400, "seed": 37, "duration_ms": 32, "gain_db": -22, "decay_ms": 5, "release_ms": 6}
  ]
}
~~~

~~~sh
gear-comp-review --score --schema
gear-comp-review --score --check score.json
gear-comp-review --score score.json
gear-comp-review --score --verify score.json
~~~

`--check` renders into a meter without writing a file. Check `peak` and `rms` as linear amplitudes before quantization. `peak_sample` counts stereo pairs from zero. A mix over full scale fails and reports how far to lower the master gain. Export replaces the destination only on success. `--verify` reads the resulting WAV and compares every PCM24 sample against a fresh render. A mismatch reports the first sample and channel, both zero-based.

Existing scores default to `"math":"native"`. Use the same build and platform to verify them. Omit the field for compatibility with older readers.

For a new score that will move between machines, add `"math":"portable"` at the top level **before export**. This uses a pinned Rust implementation of powers, exponentials and rotations. Keep this setting for the check, export and verification. Changing the setting on an existing mix can change low PCM bits, especially in narrow resonances.

The output is a stereo 48 kHz PCM24 WAV beside the job, ready for `soundtrack` in a review or extract job. To revise audio over approved H.264 pictures, use the [sound-only replacement](#change-only-the-sound-of-an-h264-mp4) above.

* `length` counts pictures. `frame` is zero-based. The first cue above starts at sample 12,000. The next starts at 12,041. At fractional rates, each boundary is rounded once from the start of the cut. `offset` must stay inside its picture. Every cue must end within the cut.
* `duration_ms` must round to at least one sample (half a sample is 1/96 ms). The sum of the rounded cue and recording durations, counting overlaps, cannot exceed 17,179,869,184 samples.
* `hz` sets the sine frequency. Optional `end_hz` sweeps linearly to a second frequency over the cue. Omit it or use `null` to hold the frequency. `phase` gives the initial fraction of a cycle. For a resonant burst set a positive `bandwidth_hz` and choose a different `seed` for each independent sound. Noise requires zero phase and tones require zero seed. Both default to zero.
* Cue `gain_db` sets the level before equal-power `pan` from −1 to 1. The default pan is centre. `attack_ms` and `release_ms` are smooth fades within the duration. `decay_ms` is the exponential time constant after attack. Zero holds the note. All three default to zero.
* `send` from 0 to 1 feeds the room before pan. Set `room_seconds` to the low-frequency time to decay by 60 dB. The default room is off. Master `gain_db` and `fade_out_ms` apply to dry sound and room together. Both default to zero.

### Bow a string

Use one `bow` cue for a continuous gesture. The string runs at twice the
mix sample rate. Reflections from the bridge and finger meet at the moving
bow. Stick and slip excite the string, whose motion drives a bank of damped
body resonances. The waves and resonances continue across key changes.

Save this exercise as `stroke.json` and run `gear-comp-review --score stroke.json`.

~~~json
{
  "fps": [24, 1], "length": 24, "output": "stroke.wav", "math": "portable",
  "cues": [{
    "frame": 0, "hz": 330, "gain_db": -10, "duration_ms": 1000,
    "attack_ms": 5, "release_ms": 50,
    "bow": {
      "speed": 0, "pressure": 0.3, "position": 0.17,
      "body_scale": 1, "grain": 0.35, "seed": 17,
      "keys": [
        {"at_ms": 35, "hz": 330, "speed": 0.62, "pressure": 0.31},
        {"at_ms": 428, "hz": 330, "speed": 0.5, "pressure": 0.28},
        {"at_ms": 480, "hz": 333, "speed": 0, "pressure": 0.1},
        {"at_ms": 541, "hz": 350, "speed": -0.6, "pressure": 0.31, "position": 0.18},
        {"at_ms": 890, "hz": 350, "speed": -0.5, "pressure": 0.25},
        {"at_ms": 960, "hz": 350, "speed": 0, "pressure": 0}
      ]
    }
  }]
}
~~~

* The cue supplies the starting `hz` (60–1600). Set signed `speed` (−1 to 1)
  and `pressure` (0 to 1) inside `bow`. Cross zero speed to reverse the stroke.
  At zero pressure the bow lifts and the string rings down.
* `position` measures distance from the bridge as a fraction of string
  length (0.05–0.4, default 0.13). A key without a position targets the
  starting position. `body_scale` shifts resonant frequencies together
  (0.5–2, default 1). `grain` controls friction irregularity (0–1, default
  0.35). The optional `bow.seed` is an unsigned 32-bit integer, default 0.
* Keys use milliseconds from the start of the cue. After rounding to the
  48 kHz clock, key times must increase by at least one sample, from a
  positive time up to the cue duration. Pitch, speed, pressure and position
  interpolate linearly. The last state holds to the end of the cue.
* Omit cue `end_hz`, `phase`, `bandwidth_hz` and cue-level `seed` for bows.
  The usual level, mute, pan, envelope, room and clipping checks apply.
  A score accepts up to 1024 bowed cues with up to 65,536 keys per bow.
  Each bowed sample counts as 16 samples in the total work limit.

Older versions cannot open `bow` cues. To share the part with an earlier
mixer, render it separately and insert that WAV as a recording.

### Pluck a string

Use a `pluck` cue to release a string from rest at an exact picture or sample.
For example, the following score plays a single pluck.
The first 35% of the string separates the bridge from the centre of contact.
A pad presses across 12% of the length.

~~~json
{
  "fps": [24, 1], "length": 48, "output": "pluck.wav", "math": "portable",
  "cues": [{
    "frame": 0, "offset": 82, "hz": 155, "gain_db": -6,
    "duration_ms": 1900, "release_ms": 60,
    "pluck": {
      "position": 0.35, "width": 0.12, "pickup": 0.23,
      "stiffness": 0.00015, "ring_seconds": 2.5, "damping": 0.014
    }
  }]
}
~~~

* Set the fundamental with cue `hz` (20–6000). Use either `bow` or `pluck`.
  Omit cue `end_hz`, `phase`, `bandwidth_hz` and `seed` for a pluck.
* Measure both `position` (required) and `pickup` (default 0.21) from the
  bridge as fractions of the span, from 0.02 to 0.98. One controls where
  the string is pulled. The other sets where to hear its velocity.
* `width` defaults to zero for a point pull. A wide contact spreads the
  load evenly and softens the higher partials. Divide the full contact
  width by the string length. Both edges must be inside the string.
* `stiffness` (0–0.01, default 0.0001) stretches the upper partials while
  keeping the first at the requested pitch. Use zero for exact harmonics.
  The voice sums up to 64 sine modes below 24 kHz with a combined peak
  bound of one before the cue gain and envelope.
* `ring_seconds` (0.01–30, default 3) is the time for the fundamental to
  fade by 60 dB. `damping` (0–1, default 0.018) makes higher modes die
  out faster. Mode n decays at 1 + damping × (n² − 1) times that rate.
  Give the note a short release if its duration cuts the decay short.
* Up to 4096 plucked cues can appear in a score. Each counts at 32 times
  its duration toward the sample work limit. A pluck can be panned, muted,
  metered and sent to the room like any other cue.

### Edit a score in Gear Comp

Choose **Render > Review score mixer…** and select the JSON document, or run
`gear-comp --open score.json`. The image graph stays open with its own history.
Use **Master** for the whole mix. Recordings come first, followed by the cues in
document order. Hover over the label to see the source and its start frame and offset.
Move a fader or edit the number for the full range from −180 to +24 dB. Double-click
a fader to reset it to 0 dB. One drag makes one **Undo** step.

Choose **Edit pluck…** on a plucked cue. Change pitch, pull position, contact
width, pickup position, stiffness, ring time or overtone damping. Both edges
of the contact must stay inside the string. The mixer preserves omitted
defaults until edited.

Choose **Edit bow…** on a bowed cue. Select a key on the signed speed curve
or enter its index. Key 0 is the onset. Set pitch, speed, pressure and
contact for that key. **Body scale** and **Bow grain** affect the whole
cue. **Mixer tracks** returns to the faders. Key times stay fixed. To
add, remove or retime keys, edit the source JSON with the mixer closed.

On Windows, **Play** renders the current mix, including unsaved edits, to
a stereo 48 kHz PCM16 buffer in memory and plays it on the default audio
device. **Stop**, editing or closing the mixer ends playback. The audition
limit is five minutes. Checks and PCM24 exports keep their usual limits.

**Mute** silences a channel and its room send while retaining its level. It writes
the optional `"muted": true` field on a recording or cue. It defaults to false.
Older versions of `gear-comp-review` reject documents containing this field. The source
and its timing must still be valid for a muted recording.

**Check levels** runs the score in memory and shows its peak and RMS in dBFS.
**Render WAV…** renders the current settings to a new file, leaving the document's
output path alone. Both actions include unsaved changes. **Save** writes just the
edited controls back to the open JSON. It refuses to overwrite a document changed
elsewhere. You can still undo and save again. To keep variants, edit copies beside
the original so their relative recordings still resolve.

### Add recordings

Add `recordings` at the top level to mix parts of WAV files with the cues, or alone without `cues`. These two fit the score above.

~~~json
"recordings": [
  {"frame": 12, "file": "sounds/door.wav", "source_in": 22050, "duration_ms": 850, "gain_db": -4, "attack_ms": 3, "release_ms": 60, "pan": -0.3, "send": 0.2},
  {"frame": 24, "offset": 120, "file": "sounds/cello.wav", "duration_ms": 900, "speed": 1.122462, "gain_db": -8, "attack_ms": 2, "release_ms": 200, "send": 0.25}
]
~~~

* `file` is a mono or stereo WAV relative to the job, in PCM16, PCM24 or 32-bit float, at 8 to 384 kHz. It cannot be the score's own output. Keep the files in place to verify the mix later.
* `source_in` is the first sample to play, zero-based at the file's own rate. `duration_ms` is the time in the mix. The part must end within both the cut and the file.
* `speed` from 0.25 to 4 changes pitch and pace together. For a shift of n semitones use 2^(n/12): the example raises the note by two. The default is 1.
* `frame`, `offset`, `attack_ms`, `release_ms` and `send` work as on a cue. `gain_db` defaults to zero, the recorded level. Give a part that starts or stops inside a sound a few milliseconds of attack and release to avoid a click.
* `pan` places a mono file like a cue, 3 dB down in each channel at centre. On a stereo file it is a balance: zero keeps both channels as recorded, and a move to one side only lowers the other. The room receives the mean of the two channels.

A 48 kHz file at speed 1 plays sample for sample. With no gain, fade, pan or room, stereo PCM reaches the mix unchanged, except that the lowest code (−8,388,608 in PCM24) rises by one step. Other rates and speeds go through a Kaiser-windowed sinc with 64 zero crossings on each side. It is designed to pass 90 % of the lower Nyquist limit of the file and the mix, about 20 kHz for a 44.1 kHz file.

Takes from the same file share their source samples, including the extra samples needed by the resampler. Gear Comp skips gaps between these ranges. It checks float samples for non-finite values only in the ranges it reads. The sample offsets also work with 24-bit PCM stored in four bytes.

All files together can hold 268,435,456 samples in memory, counting channels (46 minutes of 48 kHz stereo). In the sum of durations above, a resampled recording counts 34 times, more when read faster than 48 kHz. `--check`, export and `--verify` all read the sounds and refuse the same missing, damaged or unsupported files.

Run `cargo test --release --locked -p adam-video --test score` for timing, overlap, deterministic noise, recordings, clipping and verification checks. The dense test renders 2,825 cues over 24 seconds with one worker, then checks every sample with four.

## A click track to check sync

To check that picture and sound line up in a review movie, make a reference sound with a short click at chosen pictures, then lay it on the H.264 MP4 with the sound change above.

~~~sh
gear-comp-review --clicks 76,91,119 --fps 25 --length 200 --output clicks.wav
~~~

`--clicks` takes zero-based picture indices (0 is the first picture, as in `windows`), comma separated; `10-20` means every picture from 10 to 20. `--fps` is `25`, `25/1` or `24000/1001`. `--length` is the number of pictures. Optional: `--rate` (default 48000), `--bits 16|24` (default 24), `--level` in dBFS (default -6) and `--force` to replace an existing file (without it an existing output is an error). A picture outside `0..length`, an empty list or a bad value stops the command and writes nothing.

The WAV is stereo, with the same sound on both channels, and exactly round(length x rate / fps) sample pairs long: the rule the soundtrack check uses, so the extract job accepts it. The click is 2 ms of a 1 kHz cosine under an exponential decay (time constant 0.5 ms), so its first sample is its loudest. That first sample is the onset, at exactly sample round(picture x rate / fps), the start of the picture. In the example the onsets are 145,920, 174,720 and 228,480. The summary line lists `onsets`, `samples` and `duration`.

Then lay it on the movie:

~~~sh
gear-comp-review --extract --check mix.json
gear-comp-review --extract mix.json
~~~

with `"source": "review.mp4"`, `"windows": [[0, 199]]`, `"fps": [25, 1]` and `"soundtrack": "clicks.wav"`. Play the result and compare each click with the picture it belongs to. In an editor, a peak search on the track finds each onset to the sample.

## Cut the mix to Gear Cut windows

A pickup movie needs sound for just the selected frames. Use the same Gear Cut plan for both.

~~~sh
gear-cut plan film.otio --frames 36-59,170-204 > plan.json
gear-comp-review --conform-wav plan.json mix.wav pickup.wav
~~~

Supply the original 48 kHz stereo PCM16 or PCM24 WAV for the entire film and a fresh output name. For a fractional frame rate, append the exact fraction, for example `--fps 30000/1001` for 29.97. The rate must agree with the plan. The JSON result reports the selected frames, exact rate, bit depth and stereo sample count.

Use `pickup.wav` for the pickup encode or for an extract containing only those windows. Use the full mix when putting revised shots back into the full film. Gear Cut counts the time on screen in `selected`. Its `pictures` counts work for the renderer and can differ on holds and transitions.

This is a straight cut. Windows are ordered, inclusive film indices starting at zero. Contiguous windows are read together. At fractional frame rates each source start and cumulative output boundary rounds to the nearest sample pair. A window can lose its final pair or repeat it once so the output fits the selected pictures without taking sound from a gap. Listen at each join before using an extract as a finished edit.

## Copy pictures without audio

To check a cut on a separate machine, make a silent packet copy. This works for an H.264 MP4 or an intra-frame MOV or MXF. Use the same windows, frame rate and optional replacement as for a mixed edit. Write a separate MP4 for MP4 input or a MOV for MOV and MXF inputs.

~~~json
{
  "source": "approved.mp4",
  "windows": [[0, 119]],
  "fps": [24, 1],
  "silent": true,
  "output": "screen.mp4"
}
~~~

~~~sh
gear-comp-review --extract --check screen.json
gear-comp-review --extract screen.json
gear-comp-review --extract --verify screen.json
~~~

The example copies a complete 120-frame film. A whole MP4 with no replacement can retain reordered pictures. Excerpts and replacements still need independent entry points as described below. No audio from the source or a replacement is carried into the copy.

Verification compares every selected video packet and timestamp and rejects any extra stream, including a track of digital silence. Look for both `pictures_verified` and `silence_verified`. Use `--verify-reuse` only for a MOV with its PCM mix.

Choose either `"silent": true` or a `soundtrack` path. Omitting both, supplying null or combining silence with a path fails. The original source and any replacement can contain audio.

## Extract shots from an H.264 MP4

Copy one or more sections from an approved review without another video encode. For a 24 fps reel, these two shots total 48 frames. Supply a 48 kHz WAV of exactly 96,000 stereo sample pairs.

~~~json
{
  "source": "approved.mp4",
  "windows": [[0, 23], [96, 119]],
  "fps": [24, 1],
  "soundtrack": "excerpt.wav",
  "output": "excerpt.mp4"
}
~~~

Use `gear-comp-review --extract --check excerpt.json` before writing. Each inclusive range must begin on a sync IDR picture. The stream must be avc1 with four-byte NAL lengths, fixed parameters and no picture reordering. The end may fall between IDRs. For a new encode, set `intra_frames` at the intended entry points and use an encoder without B pictures. A whole-track sound revision still accepts reordered pictures.

Run `gear-comp-review --extract excerpt.json` to join the ranges from time zero. If the job also includes a replacement, both lists of ranges use frame numbers from the original master. Each selected start must be independent in the stream being copied at that point. All input packet times are checked, including the omitted intervals.

Run `gear-comp-review --extract --verify-pictures excerpt.json` to compare the selected payloads, flags and new timestamps. Check the mix with `gear-comp-review --verify-audio excerpt.mp4 excerpt.wav --exact-aac`.

## Revise complete shots in an H.264 MP4

Keep the full timeline in `windows`. Give `replacement` the new shot file and its original inclusive ranges. This example replaces frames 0–23 and 96–119 in a 120-frame review.

~~~json
{
  "source": "approved.mp4",
  "windows": [[0, 119]],
  "replacement": { "source": "shots.mp4", "windows": [[0, 23], [96, 119]] },
  "fps": [24, 1],
  "soundtrack": "mix.wav",
  "output": "revised.mp4"
}
~~~

Encode the 48 new frames end to end using the same encoder and settings. Request `intra_frames: [24]` for the start of the second shot in that file. Master frame 24 must also be an IDR. Use the full 120-frame WAV in the final job. MP4 picture changes require avc1, four-byte NAL lengths, matching stream headers and parameter sets, and presentation in decode order. Each switch must land on a sync IDR. The track rate can be fractional.

Run `gear-comp-review --extract --check job.json` to scan both packet streams before writing. Run `gear-comp-review --extract job.json` to publish. Check `replaced` and run `gear-comp-review --extract --verify-pictures job.json` against the same inputs to compare all delivered video packets. [Check the decoded AAC](#verify-the-finished-soundtrack) separately. If a join is unsafe, extend the pickup to the next independent boundary or use the frame export. For shorter cuts, use the [MP4 excerpt job](#extract-shots-from-an-h264-mp4) or an independent-frame master.

`cargo test --release --locked -p adam-video --test remix` covers B pictures, fractional timing, mix changes, picture pickups and rejection of unsafe joins.

## Extract review windows from a master

Use this path when the pictures are approved and only the selection or mix changes, or when some ranges were rendered again (see Revise part of a master below). It copies encoded picture packets with fresh timestamps. For new pixels across the whole review, grading, retimes, transitions, or a different codec, use the PNG job above.

~~~sh
gear-comp-review --extract --schema
gear-comp-review --extract --check extract.json
gear-comp-review --extract extract.json
~~~

~~~json
{
  "source": "master.mov",
  "windows": [[20, 43], [100, 123]],
  "fps": [24, 1],
  "soundtrack": "review.wav",
  "output": "review.mov"
}
~~~

Copy the `windows` array from a Gear Cut plan for the matching master. Windows are ascending, disjoint, zero-based and inclusive. This example selects 48 pictures and requires a stereo 48 kHz PCM16 or PCM24 WAV containing exactly 96,000 sample pairs in the same order. For fractional rates, round the sample count once over the complete output. Paths resolve from the manifest directory.

For a selection the input must be a local MOV or MXF with one constant-rate video stream starting at zero, in a codec whose pictures each stand alone: ProRes, DNxHD/DNxHR, Motion JPEG, JPEG 2000, PNG, uncompressed and the other codecs FFmpeg marks intra-only. Use the PNG job to cut new H.264 or HEVC reviews when you have no independent-frame master. The result contains that picture selection and the supplied mix. Other tracks, source audio and original timecode are omitted. Preflight checks stream headers, windows and WAV metadata. Export verifies selected packet timestamps and keyframe flags before publishing. The tool does not decode the pictures to check their visual content. Review the resulting movie in Gear View.

### Revise part of a master

When a few ranges of the master were rendered again, add a `replacement` instead of encoding the whole master a second time. Its pictures take the place of the master's in those ranges. Every other picture is still the master's own packet, and the mix is the one supplied with the job.

~~~json
{
  "source": "master.mov",
  "windows": [[0, 239]],
  "fps": [24, 1],
  "soundtrack": "review.wav",
  "output": "review.mov",
  "replacement": { "source": "changes.mov", "windows": [[20, 43], [100, 123]] }
}
~~~

The replacement `windows` are frame ranges of the whole master, ascending, disjoint, zero-based and inclusive, whatever the review selects. The replacement file holds exactly those pictures end to end, 48 in this example, at the master's rate (its time base may differ: every packet is stamped again). A range the review does not select is left unused, so one replacement serves several review cuts of the same master.

Both files must be in the same container (a MOV for a MOV master, an MXF for an MXF one) and made the same way: same codec and profile, size, pixel format, colour tags, pixel aspect, field order and extradata. Preflight compares the two stream headers and the picture count. Export also checks each replacement picture's timing and, for ProRes and DNxHD/DNxHR, that its own header declares the same size, profile, layout, colour and alpha as the picture it replaces. Any mismatch stops the job with the existing output untouched. A master picture inside a replaced range need not be usable itself (a revision can repair a damaged picture): its timing is still checked, and the replacement is then compared with the last usable master picture.

The summary line gives `frames`, the pictures written, and `replaced`, how many of them came from the replacement.

### Verify an existing extract

After the export, run `gear-comp-review --extract --verify job.json` with the same manifest. This opens the output read-only. It checks every picture packet against the selected master or replacement packet, every stereo PCM sample against the conformed WAV and the timing of both streams. Memory use stays bounded as the length grows. The summary includes `"verified":true`. A mismatch exits with an error identifying the picture or sample pair when known. A missing output is an error.

Keep the master, replacement and WAV available. This check compares payloads and timing. Decode the delivered file in Gear View to inspect colour, focus and motion across the joins.

#### Return a revised MOV to a machine that has the source

Run `gear-comp-review --extract --verify-reuse job.json` on the worker with the finished files held still. It performs the same picture and PCM verification and adds a read-only `reuse` plan. A failed verification produces no plan. The usual `--verify` does no extra reads.

The receiver checks its old file length against `source_bytes`. Append each `ranges` entry in order to a new temporary file. Copy `bytes` bytes at `source_start` from the local source, including when that offset is zero. When `source_start` is null, fetch `bytes` bytes at `output_start` from the worker’s output. Offsets start at zero. The sum to fetch is `fetch_bytes`. Check the complete file against `output_bytes` and `output_sha256` before publishing. On a mismatch, discard the temporary file and check which master you have. Leave the old master in place.

This pass compares 256 KiB blocks at matching offsets from the start or end, so a change in shot size can still leave the tail reusable. Only byte-identical blocks qualify. It uses two block buffers and caps the plan at 4,096 ranges by fetching any remaining bytes. Widely scattered changes can cost a full transfer. No frame decoding or network connection is needed for the plan.

Run `cargo test --release --locked -p adam-video --test extract` for a fractional-rate fixture with distinct pictures, packet and PCM comparison, replaced ranges, and failure cases.

### Bring a local recording into a score

A take decodes once at its own rate, preserving channel order, MP3 trimming from the decoder and peaks above unity.
For example, save this as `take.json` beside the recording.

```json
{"source":"rehearsal.mp3","output":"rehearsal.wav","window_ms":10}
```

```sh
gear-comp-review --take --schema
gear-comp-review --take --check take.json
gear-comp-review --take take.json
gear-comp-review --take --verify take.json
```

Use the new float WAV in a score's `recordings`. Keep `source_in` in original sample frames, counted from zero.
Only the score converts to 48 kHz. Set its gain using `take.peak` and check for clipping again after mixing.
Check mode decodes without writing. Verify mode compares the layout, length and every float bit with a fresh decode
using the same decoder build. The output must be new, in an existing directory. It is published only after the WAV
has closed successfully, and never over a file created there meanwhile.

Input is a mono or stereo MP3 or WAV (PCM16, PCM24, PCM32 or float32), 8–384 kHz, at most 268435456 samples
counting both channels. The take follows decoded samples continuously, ignoring container start offsets.
When `window_ms` is set (5 to 60000), `take.levels` holds up to one million rows. Each gives the first
sample frame and three linear RMS values measured across the channels. They measure the full signal, a one-pole
low pass at 145 Hz and the residual of a one-pole low pass at 3200 Hz. They help locate bass attacks and
percussion by ear. A row is a measurement, with no assumption about meter or tempo. Window boundaries round
from the origin every time, including at 44.1 kHz. The last row may be short. Omit the interval for a small report.

Run `cargo test --release --locked -p adam-video --test take` for the stereo, timing, verification and file checks.

### Measure a finished mix

Give `gear-comp-review --take --check levels.json` a 48 kHz mono or stereo file. The check reads the whole recording without playing it or writing the reserved output. Use a fresh output name even for a check.

```json
{"source":"mix.wav","output":"metered.wav","measure_mix":true}
```

In the JSON response look under `take.mix`. The measures use the decoded samples without changing them. They also work during import and verification. Omit `measure_mix` for the faster basic check, or to import a recording at any other supported sample rate. The optional `window_ms` controls the separate `take.levels` table.

- `integrated_lufs` estimates programme loudness. Each complete 400 ms block starts 100 ms after the previous one. `blocks` counts them and `gated_blocks` counts those above both thresholds. The reading is null if no blocks survive, including clips shorter than 400 ms. The K filters, channel weights and two thresholds follow [ITU-R BS.1770-5, Annex 1](https://www.itu.int/rec/R-REC-BS.1770-5-202311-I/en) at 48 kHz.
- `peak_4x` includes the original samples and three interpolated points between adjacent samples. Divide `peak_4x_quarter` by four for the location in sample frames. `peak_channel` counts from zero, left first. `peak_4x_dbfs` gives the same peak in decibels, or null for silence. Compare this with the linear sample peak `take.peak` to spot a possible overload between samples.
- `correlation` compares the two channels at zero delay, dividing their dot product by their lengths. It ranges from −1 to +1 and is null for mono or a silent channel. A value near −1 warns of cancellation. Compare `mono_rms` (RMS of the half-sum or the original mono channel) with `take.rms` to see how much remains.

The peak estimate uses 32-tap Blackman-windowed sinc interpolation with zeros beyond the file edges. This is a review aid. A certified delivery meter may report a different peak.
