//! gear-comp-bench <file.exr> | --synthetic WxH   [--pool MB]
//! Headless engine measurements: disk cache, pyramid, chain
//! Grade→Blur→Merge, ROI, incremental recompute, layers, Cryptomatte.

use adam_core::{level_count, level_size, tile_grid, tiles_covering, TileCoord, TILE};
use adam_engine::{DiskCache, Engine, NodeKind, Source, TileRef, RGBA, SLOT_U32};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

fn block_on<F: std::future::Future>(mut fut: F) -> F::Output {
    use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};
    fn noop(_: *const ()) {}
    fn clone(p: *const ()) -> RawWaker {
        RawWaker::new(p, &VT)
    }
    static VT: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
    let waker = unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VT)) };
    let mut cx = Context::from_waker(&waker);
    let mut fut = unsafe { std::pin::Pin::new_unchecked(&mut fut) };
    loop {
        if let Poll::Ready(v) = fut.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

fn all_tiles(w: u32, h: u32, level: u32) -> Vec<TileCoord> {
    let (lw, lh) = level_size(w, h, level);
    let (gx, gy) = tile_grid(lw, lh);
    let mut v = Vec::with_capacity((gx * gy) as usize);
    for ty in 0..gy {
        for tx in 0..gx {
            v.push(TileCoord { tx, ty });
        }
    }
    v
}

struct Bench<'a> {
    engine: &'a mut Engine,
    device: &'a wgpu::Device,
}

impl Bench<'_> {
    fn wait(&self) {
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .expect("poll");
    }

    fn run(
        &mut self,
        label: &str,
        node: usize,
        layer: &str,
        level: u32,
        tiles: &[TileCoord],
    ) -> Vec<TileRef> {
        let t0 = Instant::now();
        self.engine.begin_frame();
        let slots = self.engine.eval(node, layer, level, tiles);
        self.engine.end_frame();
        let cpu = t0.elapsed().as_secs_f64() * 1000.0;
        self.wait();
        let total = t0.elapsed().as_secs_f64() * 1000.0;
        let st = self.engine.stats;
        let missing = slots.iter().filter(|s| s[0] == adam_engine::NONE).count();
        println!(
            "  {:<44} L{} {:5} tiles | cpu {:7.1} ms  total {:7.1} ms | {:4} dispatches {:6} jobs {:5} uploads {:6} hits {:5} evict | pool {:.0} MB{}",
            label,
            level,
            tiles.len(),
            cpu,
            total,
            st.dispatches,
            st.jobs,
            st.uploads,
            st.cache_hits,
            st.evictions,
            self.engine.used_slots() as f64 * adam_engine::SLOT_BYTES as f64 / 1e6,
            if missing > 0 { format!("  !! {missing} tiles missing (pool full: {})", st.out_of_memory) } else { String::new() }
        );
        slots
    }
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pool_mb: u64 = args
        .iter()
        .position(|a| a == "--pool")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(8000);
    let synthetic = args.get(1).map(|s| s == "--synthetic").unwrap_or(false);

    let source = if synthetic {
        let (w, h) = args[2].split_once('x').expect("WxH");
        Source::synthetic(w.parse()?, h.parse()?)
    } else {
        let path = PathBuf::from(&args[1]);
        println!("[0] Disk cache of the source layers (test folder emptied)");
        let dir = PathBuf::from("C:/adam-test/cache-bench");
        let _ = std::fs::remove_dir_all(&dir);
        let disk = Arc::new(DiskCache::new(dir.clone(), 20 << 30));
        let s1 = Source::open_exr(&path, Some(disk.clone()))?;
        let t0 = Instant::now();
        let _ = s1.layer(0);
        let exr_s = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        disk.flush();
        let write_s = t1.elapsed().as_secs_f64();
        let size: u64 = std::fs::read_dir(&dir)?
            .flatten()
            .filter_map(|e| e.metadata().ok())
            .map(|m| m.len())
            .sum();
        drop(s1);
        let s2 = Source::open_exr(&path, Some(disk.clone()))?;
        let t2 = Instant::now();
        let _ = s2.layer(0);
        let disk_s = t2.elapsed().as_secs_f64();
        println!(
            "  rgba: EXR {:.2} s | cache write {:.2} s in the background, {:.0} MB on disk | cache read back {:.2} s",
            exr_s,
            write_s,
            size as f64 / 1e6,
            disk_s
        );
        s2
    };
    let (w, h) = (source.width, source.height);
    let levels = level_count(w, h);
    println!(
        "source {}: {}x{}, {} levels, {} layers, {} Cryptomatte manifests",
        source.name,
        w,
        h,
        levels,
        source.layers.len(),
        source.crypto.len()
    );

    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12);
    let instance = wgpu::Instance::new(desc);
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))?;
    let info = adapter.get_info();
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("adam bench"),
        required_features: wgpu::Features::empty(),
        required_limits: adapter.limits(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))?;

    let mut engine = Engine::new(device.clone(), queue.clone(), pool_mb * 1024 * 1024);
    println!(
        "GPU {} ({:?}), pool {} buffers × {} slots = {:.0} MB",
        info.name,
        info.backend,
        engine.pool_buffers_used,
        engine.slots_per_buffer,
        engine.slots as f64 * adam_engine::SLOT_BYTES as f64 / 1e6
    );
    let second_layer = source.layers.get(1).map(|l| l.name.clone());
    let crypto = source
        .crypto
        .iter()
        .find(|m| m.layer == "crypto_obj")
        .or(source.crypto.first())
        .cloned();
    engine.sources.push(source);
    let n_read = engine.graph.add(
        "Read",
        NodeKind::read(0, String::new()),
        vec![],
        [0.0, 0.0],
    );
    let n_grade = engine
        .graph
        .add("Grade", NodeKind::Grade, vec![Some(n_read)], [0.0, 0.0]);
    let n_blur = engine
        .graph
        .add("Blur", NodeKind::Blur, vec![Some(n_grade)], [0.0, 0.0]);
    let n_merge = engine.graph.add(
        "Merge",
        NodeKind::Merge,
        vec![Some(n_blur), Some(n_read)],
        [0.0, 0.0],
    );
    engine.graph.get_mut(n_merge).unwrap().params[0] = 1.0;
    engine.graph.get_mut(n_merge).unwrap().params[1] = 0.5;
    engine.graph.get_mut(n_blur).unwrap().params[0] = 20.0;

    let mut b = Bench {
        engine: &mut engine,
        device: &device,
    };

    println!("\n[1] Pyramid of the Read alone (rgba, at the coarsest level, full frame)");
    let tiles = all_tiles(w, h, levels - 1);
    b.run(
        "Read full frame, coarse level",
        n_read,
        RGBA,
        levels - 1,
        &tiles,
    );
    println!("\n[2] Grade→Blur→Merge chain, full frame, level 2");
    let tiles = all_tiles(w, h, 2.min(levels - 1));
    b.run(
        "Merge full frame",
        n_merge,
        RGBA,
        2.min(levels - 1),
        &tiles,
    );
    println!("\n[3] ROI 4K (3840x2160) at level 0");
    let roi = tiles_covering(
        w,
        h,
        (w as f32) * 0.3,
        (h as f32) * 0.3,
        (w as f32) * 0.3 + 3840.0,
        (h as f32) * 0.3 + 2160.0,
    );
    b.run("Merge ROI 4K (1st time)", n_merge, RGBA, 0, &roi);
    b.run(
        "Merge ROI 4K (2nd time, all cached)",
        n_merge,
        RGBA,
        0,
        &roi,
    );
    println!("\n[4] One setting changed");
    b.engine.graph.get_mut(n_grade).unwrap().params[3] = 1.5;
    b.run("Grade gain changed → ROI 4K", n_merge, RGBA, 0, &roi);
    b.engine.graph.get_mut(n_blur).unwrap().params[0] = 60.0;
    b.run("Blur size changed → ROI 4K", n_merge, RGBA, 0, &roi);
    b.engine.graph.get_mut(n_merge).unwrap().params[1] = 0.8;
    b.run("Merge mix changed → ROI 4K", n_merge, RGBA, 0, &roi);
    println!("\n[5] Pan of half a width at level 0");
    let roi2 = tiles_covering(
        w,
        h,
        (w as f32) * 0.3 + 1920.0,
        (h as f32) * 0.3,
        (w as f32) * 0.3 + 1920.0 + 3840.0,
        (h as f32) * 0.3 + 2160.0,
    );
    b.run("Merge ROI shifted", n_merge, RGBA, 0, &roi2);
    if let Some(layer) = second_layer {
        println!("\n[6] Layer '{layer}' through the Merge (routing only) and Shuffle→Grade");
        b.run("Merge → layer, ROI 4K level 0", n_merge, &layer, 0, &roi);
        let n_shuffle = b.engine.graph.add(
            "Shuffle",
            NodeKind::Shuffle {
                layer: layer.clone(),
            },
            vec![Some(n_read)],
            [0.0, 0.0],
        );
        let n_grade2 =
            b.engine
                .graph
                .add("Grade2", NodeKind::Grade, vec![Some(n_shuffle)], [0.0, 0.0]);
        b.engine.graph.get_mut(n_grade2).unwrap().params[3] = 2.0;
        b.run(
            "Shuffle(layer)→Grade, ROI 4K level 0",
            n_grade2,
            RGBA,
            0,
            &roi,
        );
    }
    println!("\n[7] Level 1 full frame in one go, whole chain");
    let tiles = all_tiles(w, h, 1);
    b.run("Merge full frame level 1", n_merge, RGBA, 1, &tiles);

    if let Some(m) = crypto {
        println!(
            "\n[8] Cryptomatte '{}' ({} entries)",
            m.layer,
            m.entries.len()
        );
        let wanted: Vec<String> = m
            .entries
            .iter()
            .filter(|(n, _)| n.contains("steering_wheel") || n.contains("dashboard"))
            .take(adam_engine::CRYPTO_MAX_IDS)
            .map(|(n, _)| n.clone())
            .collect();
        let wanted = if wanted.is_empty() {
            m.entries.iter().take(5).map(|(n, _)| n.clone()).collect()
        } else {
            wanted
        };
        println!("  selection: {} entries (e.g. {})", wanted.len(), wanted[0]);
        let n_crypto = b.engine.graph.add(
            "Crypto",
            NodeKind::Cryptomatte {
                layer: m.layer.clone(),
                selection: wanted.clone(),
                matte_only: true,
                preview: false,
                strokes: vec![],
                edge_colours: false,
            },
            vec![Some(n_read)],
            [0.0, 0.0],
        );
        let tiles = all_tiles(w, h, levels - 1);
        b.run(
            "Crypto coarse level (3 float ranks)",
            n_crypto,
            RGBA,
            levels - 1,
            &tiles,
        );
        let refs = b.run("Crypto ROI 4K level 0", n_crypto, RGBA, 0, &roi);
        b.run("Crypto ROI 4K level 0 (cache)", n_crypto, RGBA, 0, &roi);

        // CPU reference on the same float data
        let ids = b.engine.crypto_ids(n_crypto, &m.layer, &wanted);
        let src = &b.engine.sources[0];
        let ranks: Vec<Arc<adam_engine::TiledData>> = (0..3)
            .filter_map(|r| {
                src.layer_index(&format!("{}{r:02}", m.layer))
                    .map(|i| src.layer(i))
            })
            .collect();
        let cpu_matte = |t: TileCoord| -> Vec<f32> {
            let slot = SLOT_U32 as usize;
            let mut out = vec![0.0f32; (TILE * TILE) as usize];
            for rank in &ranks {
                let words = rank.tile(t);
                for (px, o) in out.iter_mut().enumerate() {
                    let id0 = words[px * 2];
                    let c0 = f32::from_bits(words[px * 2 + 1]);
                    let id1 = words[slot + px * 2];
                    let c1 = f32::from_bits(words[slot + px * 2 + 1]);
                    if ids.contains(&id0) {
                        *o += c0;
                    }
                    if ids.contains(&id1) {
                        *o += c1;
                    }
                }
            }
            out.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
            out
        };
        let (best, sum) = roi
            .iter()
            .map(|t| (*t, cpu_matte(*t).iter().sum::<f32>()))
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .unwrap();
        let k = roi.iter().position(|t| *t == best).unwrap();
        let gpu = b.engine.read_tile(refs[k]);
        let cpu = cpu_matte(best);
        let mut max_err = 0.0f32;
        for px in 0..cpu.len() {
            let a = half::f16::from_bits((gpu[px * 2 + 1] >> 16) as u16).to_f32();
            max_err = max_err.max((a - cpu[px]).abs());
        }
        println!(
            "  tile check ({},{}): CPU coverage {:.0} px, max GPU/CPU difference {:.5} → {}",
            best.tx,
            best.ty,
            sum,
            max_err,
            if max_err < 1e-3 && sum > 0.0 {
                "OK"
            } else {
                "FAILED"
            }
        );
    }

    println!("\n[9] Level 0 full frame, whole chain, in bands of 128 tiles (render mode)");
    let tiles = all_tiles(w, h, 0);
    let t0 = Instant::now();
    let st = b
        .engine
        .eval_banded(n_merge, RGBA, 0, &tiles, 128, |_, _, _| {});
    b.wait();
    println!(
        "  {} tiles in {:.0} ms: {} dispatches, {} jobs, {} uploads, {} hits, {} evictions, {} missing",
        tiles.len(),
        t0.elapsed().as_secs_f64() * 1000.0,
        st.dispatches,
        st.jobs,
        st.uploads,
        st.cache_hits,
        st.evictions,
        st.out_of_memory
    );
    Ok(())
}
