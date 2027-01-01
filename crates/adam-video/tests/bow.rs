use adam_video::{ReviewScore, ScoreMode};
use anyhow::Result;
use serde_json::{json, Value};
use std::io::Cursor;
use std::path::Path;

fn score() -> Value {
    json!({
        "length":24, "fps":[24,1], "output":"untouched.wav", "math":"portable",
        "cues":[{
            "frame":1,"offset":15,"duration_ms":900,"hz":440,"gain_db":-8,"attack_ms":5,"release_ms":30,"pan":-1,
            "bow":{"speed":0,"pressure":0.37,"position":0.19,"grain":0.3,"seed":92,"keys":[
                {"at_ms":26,"hz":440,"speed":0.78,"pressure":0.37},
                {"at_ms":365,"hz":440,"speed":0.78,"pressure":0.37},
                {"at_ms":439,"hz":515,"speed":0,"pressure":0.21,"position":0.24},
                {"at_ms":511,"hz":660,"speed":-0.71,"pressure":0.34},
                {"at_ms":867,"hz":660,"speed":-0.71,"pressure":0.34},
                {"at_ms":900,"hz":660,"speed":0,"pressure":0}
            ]}
        }]
    })
}

fn render(value: &Value) -> Result<Vec<i16>> {
    let dir = Path::new(".");
    let cue: ReviewScore = serde_json::from_value(value.clone())?;
    let (stats, wav) = cue.preview_wav(dir)?;
    assert_eq!(cue.run(dir, ScoreMode::Check)?, stats);
    let mut reader = hound::WavReader::new(Cursor::new(wav))?;
    assert_eq!((reader.spec().channels, reader.spec().sample_rate, reader.spec().bits_per_sample, reader.duration()), (2, 48000, 16, stats.samples));
    Ok(reader.samples().collect::<Result<_, _>>()?)
}

#[test]
fn continuous_bow_plays_both_strokes_and_preserves_sample_timing() -> Result<()> {
    let mut value = score();
    let data = render(&value)?;
    assert_eq!(data, render(&value)?);
    assert_eq!(data.len(), 96000);
    assert!(data.iter().skip(1).step_by(2).all(|&y| y == 0));
    let onset = 2000 + 15;
    assert!(data[..onset * 2].iter().all(|&y| y == 0));
    assert!(data[(onset + 43200) * 2..].iter().all(|&y| y == 0));
    let x = data.iter().step_by(2).map(|&s| f64::from(s)).collect::<Vec<_>>();
    // Each held note should correlate strongly one period later. The pitch changes
    // and the reversal are inside one cue, across several renderer blocks.
    for (begin, delay) in [(onset + 4500, 109), (onset + 29000, 73)] {
        let span = begin..begin + 6500;
        let energy: f64 = span.clone().map(|i| x[i] * x[i]).sum();
        let same: f64 = span.map(|i| x[i] * x[i + delay]).sum();
        assert!(energy > 1e7 && same > 0.8 * energy, "energy {energy}, correlation {}", same / energy);
    }
    value["cues"][0]["bow"]["seed"] = json!(93);
    assert_ne!(data, render(&value)?);
    value["room_seconds"] = json!(1.4);
    value["cues"][0]["send"] = json!(0.25);
    value["cues"][0]["muted"] = json!(true);
    assert!(render(&value)?.iter().all(|&sample| sample == 0));
    Ok(())
}

#[test]
fn bow_stops_when_lifted_and_direction_reverses_the_motion() -> Result<()> {
    let mut value = score();
    let mut bow = json!({"speed":0.53, "pressure":0.32, "grain":0});
    value["cues"][0]["bow"] = bow.clone();
    let x = render(&value)?;
    assert!(x.iter().any(|&v| v != 0));
    bow["speed"] = json!(-0.53);
    value["cues"][0]["bow"] = bow.clone();
    let y = render(&value)?;
    assert!(x.iter().zip(&y).all(|(&a, &b)| (i32::from(a) + i32::from(b)).abs() <= 1));
    for field in ["pressure", "speed"] {
        value["cues"][0]["bow"] = bow.clone();
        value["cues"][0]["bow"][field] = json!(0);
        assert!(render(&value)?.iter().all(|&v| v == 0));
    }
    Ok(())
}

#[test]
fn reject_invalid_keys_and_ambiguous_sound_sources_even_when_muted() -> Result<()> {
    let mut baseline = score();
    baseline["cues"][0]["muted"] = json!(true);
    for (pointer, invalid) in [
        ("/hz", json!(59)),
        ("/end_hz", json!(443)),
        ("/phase", json!(0.2)),
        ("/bandwidth_hz", json!(20)),
        ("/seed", json!(123)),
        ("/bow/position", json!(0.001)),
        ("/bow/body_scale", json!(2.01)),
        ("/bow/grain", json!(-0.01)),
        ("/bow/pressure", json!(-1)),
        ("/bow/speed", json!(1.1)),
        ("/bow/keys/2/hz", json!(1601)),
        ("/bow/keys/2/position", json!(0.43)),
        ("/bow/keys/2/speed", json!(-1.1)),
        ("/bow/keys/2/pressure", json!(1.001)),
        ("/bow/keys/0/at_ms", json!(0.001)),
        ("/bow/keys/1/at_ms", json!(26.001)),
        ("/bow/keys/5/at_ms", json!(900.02)),
        ("/bow/keys/0/unknown", json!(0)),
    ] {
        let mut job = baseline.clone();
        let (part, field) = pointer.rsplit_once('/').unwrap();
        job["cues"][0].pointer_mut(part).unwrap()[field] = invalid;
        assert!(render(&job).is_err(), "{pointer}");
    }
    Ok(())
}

#[test]
fn limit_state_work_and_audition_memory_before_render() -> Result<()> {
    let mut value = score();
    value["length"] = json!(7201);
    let job: ReviewScore = serde_json::from_value(value.clone())?;
    assert!(job.preview_wav(Path::new(".")).unwrap_err().to_string().contains("five minutes"));
    value["cues"] = json!(vec![value["cues"][0].clone(); 1025]);
    assert!(render(&value).unwrap_err().to_string().contains("five minutes"));
    value["length"] = json!(24);
    assert!(render(&value).unwrap_err().to_string().contains("1024"));
    let mut dense = score();
    dense["length"] = json!(345600);
    dense["cues"][0]["duration_ms"] = json!(14000000);
    dense["cues"] = json!(vec![dense["cues"][0].clone(); 2]);
    let job: ReviewScore = serde_json::from_value(dense)?;
    assert!(job.run(Path::new("."), ScoreMode::Check).unwrap_err().to_string().contains("samples to compute"));
    Ok(())
}
