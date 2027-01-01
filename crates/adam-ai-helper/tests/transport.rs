//! Each function of the four `net` modules through the helper program, against the stand-in:
//! what comes back must be, to the bit, what the stand-in's arithmetic gives in this process for
//! the same inputs. No model file, no ONNX Runtime call, no graphics card.
//!
//! Then what the application's side does with a helper that dies, hangs or writes something
//! that is not an answer.

use adam_matte::helper::Program;
use adam_matte::serve::{probe, standin};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::time::Duration;

fn program() -> Program {
    Program { path: PathBuf::from(env!("CARGO_BIN_EXE_gear-comp-masks")), args: vec!["--stand-in".into()], app: "test".into() }
}

/// Numbers a test can make again: a small generator, the same on every machine.
fn noise(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 8) as f32 / (1 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
}

fn bytes(n: usize, seed: u32) -> Vec<u8> {
    noise(n, seed).iter().map(|v| ((v * 0.5 + 0.5) * 255.0) as u8).collect()
}

fn same(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: sizes");
    if let Some(i) = (0..a.len()).find(|&i| a[i].to_bits() != b[i].to_bits()) {
        panic!("{what}: differs at {i}: {} against {}", a[i], b[i]);
    }
}

fn kept(conn: &mut adam_matte::helper::Conn) -> u64 {
    conn.call("test.kept", json!({})).unwrap()["kept"].as_u64().unwrap()
}

const SIDE: usize = adam_matte::SIDE;
const LOW: usize = adam_matte::LOW;

#[test]
fn the_matte_model_function_by_function() {
    let mut m = probe::Matte::load(program(), Path::new("no/such/folder")).unwrap();
    let img = noise(3 * SIDE * SIDE, 1);
    let [s0, s1, feat, pos] = standin::matte_encode(&img);

    let f = m.encode(&img).unwrap();
    same(&m.feat(&f).unwrap(), &feat, "encode: feat");

    let t = vec![0.0, 0.25, -1.0, f32::MAX];
    same(&m.ptr_pos(t.clone()).unwrap(), &standin::matte_ptr_pos(&t), "ptr_pos");

    // two memories of 4096 tokens and three pointers of four tokens each
    let (mem, mem_pos, ptr, ptr_pos) = (noise(2 * 4096 * 64, 2), noise(2 * 4096 * 64, 3), noise(12 * 64, 4), noise(12 * 64, 5));
    let n = 4096 * 64;
    let a = probe::MatteMemory::new(mem[..n].to_vec());
    let b = probe::MatteMemory::new(mem[n..].to_vec());
    let mut positions = noise(7 * n, 17);
    positions[6 * n..].copy_from_slice(&mem_pos[..n]);
    positions[n..2 * n].copy_from_slice(&mem_pos[n..]);
    let positions = probe::MatteMemory::new(positions);
    let memories = [(&a, 6), (&b, 1)];
    let pix = standin::matte_attend(&feat, &pos, &mem, &mem_pos, &ptr, &ptr_pos);
    // no pointer at all: empty arrays travel too
    let alone = m.attend(&f, &memories, &positions, Vec::new(), Vec::new()).unwrap();
    same(&m.inspect(&alone).unwrap(), &standin::matte_attend(&feat, &pos, &mem, &mem_pos, &[], &[]), "attend without pointers");
    assert_eq!(kept(m.conn()), 5);
    drop(alone);
    assert_eq!(kept(m.conn()), 4);

    let (coords, labels) = (vec![300.0, 700.0, 10.0, 20.0], vec![1.0, 0.0]);
    for mask_in in [None, Some(noise(LOW * LOW, 6))] {
        let fused = m.attend(&f, &memories, &positions, ptr.clone(), ptr_pos.clone()).unwrap();
        same(&m.inspect(&fused).unwrap(), &pix, "attend");
        let got = m.decode(fused, &f, coords.clone(), labels.clone(), mask_in.as_deref()).unwrap();
        let want = standin::matte_decode(&pix, &s0, &s1, &coords, &labels, mask_in.as_deref());
        same(&got.0, &want.0, "decode: masks");
        same(&got.1, &want.1, "decode: iou");
        same(&got.2, &want.2, "decode: pointers");
        assert_eq!(got.3.to_bits(), want.3.to_bits(), "decode: object score");
        // the mask is where the click was: the transport did not shuffle rows or candidates
        let at = |k: usize, x: usize, y: usize| got.0[k * LOW * LOW + y * LOW + x];
        assert!(at(0, 75, 175) > 0.0 && at(0, 75, 190) < 0.0 && at(3, 75, 190) > 0.0);
    }

    let no_mem = noise(256, 18);
    let first: Vec<_> = feat.iter().enumerate().map(|(i, v)| v + no_mem[i / 4096]).collect();
    let got = m.first(&no_mem, &f, coords.clone(), labels.clone()).unwrap();
    let want = standin::matte_decode(&first, &s0, &s1, &coords, &labels, None);
    same(&got.1, &want.1, "first key: iou");
    same(&got.2, &want.2, "first key: pointers");

    let low = noise(LOW * LOW, 7);
    // a score that is not a number must travel as it is
    for (from_pts, obj) in [(true, 2.5f32), (false, f32::NAN)] {
        let got = m.remember(&f, &low, from_pts, obj).unwrap();
        let want = standin::matte_remember(&feat, &low, from_pts, obj);
        let tokens = |v: &[f32]| (0..n).map(|i| v[(i % 64) * 4096 + i / 64]).collect::<Vec<_>>();
        same(got.0.data(), &tokens(&want.0), "remember: memory");
        same(got.1.data(), &tokens(&want.1).repeat(7), "remember: position");
    }
}

fn check_follow(restart: bool) {
    let (mut here, mut there) = (probe::model_here(), probe::model(program()).unwrap());
    let (mut a, mut b) = (adam_matte::Tracker::new(31), adam_matte::Tracker::new(31));
    let mut img = adam_matte::prepare_display(vec![0.5; 3 * 64 * 64], 64, 64);
    for i in 0..=30 {
        if restart && i == 16 {
            let conn = probe::connection(&mut there);
            conn.call("test.exit", json!({})).unwrap_err();
            assert!(!conn.is_running());
        }
        img.model_in = noise(3 * SIDE * SIDE, 30 + i as u32);
        let step = |model: &mut adam_matte::Model, tr: &mut adam_matte::Tracker| {
            let f = model.encode(&img).unwrap();
            if i == 0 {
                tr.click(model, i, &img, &f, &[[16.0, 40.0, 1.0]]).unwrap()
            } else {
                tr.follow(model, i, &f, false).unwrap()
            }
        };
        let want = step(&mut here, &mut a);
        let mut got = None;
        let calls = probe::measure(|| {
            got = Some(step(&mut there, &mut b));
            Ok(())
        })
        .unwrap();
        let got = got.unwrap();
        let restored = calls.iter().filter(|c| c.method == "matte.restore").count();
        assert_eq!(restored, if restart && i == 16 { 8 } else { 0 }, "frame {i}");
        same(&got.low, &want.low, "follow: mask");
        assert_eq!(got.present, want.present, "frame {i}");
        same(&[got.iou, got.score], &[want.iou, want.score], "follow: scores");
        let (mm, ptr) = probe::memory(&got);
        same(mm, probe::memory(&want).0, "follow: memory");
        same(ptr, probe::memory(&want).1, "follow: pointer");
        // One key, the positions, and the current frame plus the pointers' reach.
        let n = kept(probe::connection(&mut there));
        assert!(n <= 19, "frame {i} kept {n}");
        if !restart || i < 16 {
            assert_eq!(n, 2 + i.min(17) as u64);
        } else {
            // Only the key and six recent memories were needed at the restart.
            assert_eq!(n, (9 + i - 16).min(19) as u64);
        }
    }
    drop(b);
    assert_eq!(kept(probe::connection(&mut there)), 1, "only the model's positions");
}

#[test]
fn thirty_followed_frames_match_in_process() {
    check_follow(false);
}

#[test]
fn thirty_followed_frames_match_across_a_restart() {
    check_follow(true);
}

#[test]
fn what_the_helper_keeps_for_a_frame_is_let_go_with_it() {
    let mut m = probe::Matte::load(program(), Path::new("x")).unwrap();
    let img = noise(3 * SIDE * SIDE, 8);
    let a = m.encode(&img).unwrap();
    let b = m.encode(&img).unwrap();
    assert_eq!(kept(m.conn()), 2);
    drop(a);
    // told at the next call, not by a call of its own
    assert_eq!(kept(m.conn()), 1);
    // the one still held answers
    m.remember(&b, &noise(LOW * LOW, 9), true, 1.0).unwrap();
    drop(b);
    assert_eq!(kept(m.conn()), 0);
    // The session file is reused even when several tests run at once.
    let left: Vec<_> = std::fs::read_dir(std::env::temp_dir()).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().starts_with(&format!("gear-helper-{}-", std::process::id()))).collect();
    for folder in left {
        let files: Vec<_> = std::fs::read_dir(folder.path()).map(|d| d.flatten().map(|e| e.file_name()).collect()).unwrap_or_default();
        assert!(files.len() <= 8, "arrays pile up in {}: {files:?}", folder.path().display());
    }
}

#[test]
fn the_ai_cryptomatte_model_function_by_function() {
    use adam_matte::crypto::{MASK, SIDE as CSIDE};
    let dir = std::env::temp_dir().join(format!("adam_ai_helper_crypto_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut m = probe::Crypto::load(program(), &dir, true).unwrap();
    assert!(!m.has_hd());

    let img = bytes(3 * CSIDE * CSIDE, 10);
    let f = m.encode(img.clone()).unwrap();
    // three prompts: scores 0.9, 0.2 and 0.8 on the channels 0, 1 and 2; the third's first token masked out
    let prompt = |score: f32, channel: f32, seen: bool| {
        let mut features = noise(32 * 256, 11);
        (features[0], features[1]) = (score, channel);
        let mut mask = vec![true; 32];
        mask[0] = seen;
        (mask, features)
    };
    let prompts = [prompt(0.9, 0.0, true), prompt(0.2, 1.0, true), prompt(0.8, 2.0, false), prompt(0.7, 2.0, true)];
    let got = m.decode(&f, &prompts, 0.5).unwrap();
    let flat_mask: Vec<u8> = prompts.iter().flat_map(|(m, _)| m.iter().map(|b| *b as u8)).collect();
    let flat_features: Vec<f32> = prompts.iter().flat_map(|(_, f)| f.iter().copied()).collect();
    let want = standin::crypto_decode(&standin::crypto_encode(&img), &flat_mask, &flat_features, 0.5);
    assert_eq!(got.iter().map(|g| g.0).collect::<Vec<_>>(), vec![0, 3], "which prompts found something");
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(&want) {
        assert_eq!((g.0, g.1.to_bits()), (w.0, w.1.to_bits()));
        same(&g.2, &w.2, "decode: mask");
    }
    // a threshold nothing reaches: no find, and empty arrays travel
    assert!(m.decode(&f, &prompts, 0.95).unwrap().is_empty());
    assert_eq!(kept(m.conn()), 1);
    drop(f);

    let clic = m.encode_clic(img.clone()).unwrap();
    let want_clic = standin::crypto_encode_clic(&img);
    for k in 0..3 {
        same(&clic[k], &want_clic[k], "encode_clic");
    }
    let (points, labels, hint) = ([[504.0f32, 252.0], [10.0, 10.0]], [1.0f32, 0.0], noise(MASK * MASK, 12));
    let flat: Vec<f32> = points.iter().flatten().copied().collect();
    let want_mask = standin::crypto_decode_clic(&want_clic, &flat, &labels, &hint);
    // the features the helper still holds are named, not sent again...
    same(&m.decode_clic(&clic, &points, &labels, hint.clone()).unwrap(), &want_mask, "decode_clic, features held");
    // ...and any others (here a copy, elsewhere in memory) are sent
    let copy = clic.clone();
    same(&m.decode_clic(&copy, &points, &labels, hint.clone()).unwrap(), &want_mask, "decode_clic, features sent");
    // the click's place survived the trip: 10 more than its neighbours'
    let got = m.decode_clic(&clic, &points, &labels, vec![0.0; MASK * MASK]).unwrap();
    assert!((got[72 * MASK + 144] - got[72 * MASK + 145] - 10.0).abs() < 1e-4);

    let side = adam_matte::hd::MATTE_TILE;
    let x = noise(4 * side * side, 13);
    same(&m.matte(x.clone()).unwrap(), &standin::crypto_matte(&x), "matte");

    // the HD edges are said to be there when the folder has their two files
    drop(m);
    for f in ["point_decoder.onnx", "matting.onnx"] {
        std::fs::write(dir.join(f), b"").unwrap();
    }
    assert!(probe::Crypto::load(program(), &dir, false).unwrap().has_hd());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_edge_model() {
    let side = adam_matte::birefnet::SIDE;
    let mut m = probe::Edges::load(program(), Path::new("no/such/file")).unwrap();
    let x = noise(3 * side * side, 14);
    same(&m.run(x.clone()).unwrap(), &standin::edges_run(&x), "run");
    // a picture of another size is refused by the helper, and the helper lives on
    let e = format!("{:#}", m.conn().call("edges.run", json!({})).unwrap_err());
    assert!(e.contains("no array"), "{e}");
    assert!(m.conn().is_running());
}

#[test]
fn the_tracking_guide_keeps_a_run_in_the_helper() {
    use adam_track::serve::{probe as track, standin as guide};
    let info = adam_track::Info { resolution: 64, grid: 8, width: 4, depth: 2, query_space: 64.0, conv_dtype: String::new() };
    let mut m = track::Guide::load(program(), Path::new("x")).unwrap();
    let mut p = adam_track::Points::new(&info, &[[0.25, 0.5], [0.9, 0.1]]);
    let queries = track::queries(&p).to_vec();
    assert_eq!(queries.len(), 2 * adam_track::SLOTS);
    for step in 0..4u32 {
        // the frame's mean moves the points down: 0, then 0.5 a frame
        let frame = vec![if step == 0 { 0.0 } else { 0.5 }; 64 * 64 * 3];
        let (tracks, visible) = m.step(&info, &mut p, &frame).unwrap();
        let want = guide::guide_step(&queries, step, &frame, info.query_space);
        same(&tracks, &want.0, "step: tracks");
        same(&visible, &want.1, "step: visible");
    }
    // the second point left the picture on the way: the helper counted the frames, not us
    assert_eq!(kept(m.conn()), 1);
    // another run beside it, then both let go
    let mut q = adam_track::Points::new(&info, &[[0.5, 0.5]]);
    m.step(&info, &mut q, &vec![0.0; 64 * 64 * 3]).unwrap();
    assert_eq!(kept(m.conn()), 2);
    drop((p, q));
    assert_eq!(kept(m.conn()), 0);
    // a frame of another size is refused before it leaves, and the helper lives on
    let mut r = adam_track::Points::new(&info, &[[0.5, 0.5]]);
    let e = format!("{:#}", m.step(&info, &mut r, &[0.0; 12]).unwrap_err());
    assert!(e.contains("size in bytes"), "{e}");
    assert!(m.conn().is_running());
    m.step(&info, &mut r, &vec![0.0; 64 * 64 * 3]).unwrap();
}

#[test]
fn a_helper_that_dies_gives_an_error_then_works_again() {
    let mut m = probe::Matte::load(program(), Path::new("x")).unwrap();
    let img = noise(3 * SIDE * SIDE, 15);
    let before = m.encode(&img).unwrap();
    let e = format!("{:#}", m.conn().call("test.exit", json!({})).unwrap_err());
    assert!(e.contains("the masks add-on") && e.contains("stopped"), "{e}");
    assert!(!m.conn().is_running());
    // the next call starts it again and loads the model again
    let t = vec![0.5];
    same(&m.ptr_pos(t.clone()).unwrap(), &standin::matte_ptr_pos(&t), "after the restart");
    assert!(m.conn().is_running());
    // what the dead process kept is gone, and says so
    let e = format!("{:#}", m.remember(&before, &noise(LOW * LOW, 16), true, 1.0).err().unwrap());
    assert!(e.contains("started again"), "{e}");
    // a frame encoded since works
    let after = m.encode(&img).unwrap();
    m.remember(&after, &noise(LOW * LOW, 16), true, 1.0).unwrap();
}

#[test]
fn a_helper_that_hangs_is_stopped_at_the_timeout() {
    let mut m = probe::Edges::load(program(), Path::new("x")).unwrap();
    m.conn().call_timeout = Duration::from_millis(600);
    let t0 = std::time::Instant::now();
    let e = format!("{:#}", m.conn().call("test.hang", json!({})).unwrap_err());
    assert!(e.contains("did not answer"), "{e}");
    assert!(t0.elapsed() < Duration::from_secs(10));
    assert!(!m.conn().is_running());
    m.conn().call_timeout = Duration::from_secs(60);
    let side = adam_matte::birefnet::SIDE;
    assert_eq!(m.run(vec![0.0; 3 * side * side]).unwrap().len(), side * side);
}

#[test]
fn a_helper_that_writes_something_else_is_stopped() {
    let mut m = probe::Crypto::load(program(), Path::new("x"), true).unwrap();
    let e = format!("{:#}", m.conn().call("test.garbage", json!({})).unwrap_err());
    assert!(e.contains("did not follow the protocol"), "{e}");
    assert!(!m.conn().is_running());
    let side = adam_matte::hd::MATTE_TILE;
    assert_eq!(m.matte(vec![0.0; 4 * side * side]).unwrap().len(), side * side);
}

#[test]
fn a_program_that_is_not_there_or_not_a_helper_is_an_error_not_a_crash() {
    let missing = Program::new("no/such/program");
    let e = format!("{:#}", probe::Matte::load(missing, Path::new("x")).err().unwrap());
    assert!(e.contains("did not start"), "{e}");
    // without --stand-in, a helper built without ONNX Runtime says so (with ONNX Runtime this
    // would be the real program: never started by a test)
    #[cfg(not(feature = "onnx"))]
    {
        let real = Program::new(env!("CARGO_BIN_EXE_gear-comp-masks"));
        let e = format!("{:#}", probe::Matte::load(real, Path::new("no/such/folder")).err().unwrap());
        assert!(e.contains("built without ONNX Runtime"), "{e}");
    }
}

/// What the trip itself costs on this machine, with the Matte model's real sizes and no model:
/// `cargo test --release -p adam-ai-helper --no-default-features -- --ignored --nocapture --skip aiserver::server`.
#[test]
#[ignore = "a measurement, not a check"]
fn what_the_trip_costs() {
    let mut m = probe::Matte::load(program(), Path::new("x")).unwrap();
    let img = noise(3 * SIDE * SIDE, 20);
    let mem: Vec<_> = (0..7).map(|i| probe::MatteMemory::new(noise(4096 * 64, 21 + i))).collect();
    let memories: Vec<_> = mem.iter().enumerate().map(|(i, m)| (m, i)).collect();
    let pos = probe::MatteMemory::new(noise(7 * 4096 * 64, 22));
    let (ptr, ptr_pos) = (noise(16 * 4 * 64, 23), noise(16 * 4 * 64, 24));
    let low = noise(LOW * LOW, 25);
    let (mut encode, mut attend, mut decode, mut remember) = (0.0, 0.0, 0.0, 0.0);
    let frames = 10;
    for _ in 0..frames {
        let t = std::time::Instant::now();
        let f = m.encode(&img).unwrap();
        encode += t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let pix = m.attend(&f, &memories, &pos, ptr.clone(), ptr_pos.clone()).unwrap();
        attend += t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        m.decode(pix, &f, vec![0.0, 0.0], vec![-1.0], None).unwrap();
        decode += t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        m.remember(&f, &low, false, 1.0).unwrap();
        remember += t.elapsed().as_secs_f64();
    }
    let ms = |s: f64| s * 1000.0 / frames as f64;
    eprintln!("a followed frame, the stand-in's own arithmetic included: encode {:.0} ms, attend {:.0} ms, decode {:.0} ms, remember {:.0} ms", ms(encode), ms(attend), ms(decode), ms(remember));
}
