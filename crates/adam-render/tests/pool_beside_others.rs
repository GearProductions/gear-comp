//! A card whose memory other programs hold: the engine takes a smaller tile pool, with room for its
//! other buffers, and computes the same image. The memory is not filled: wgpu is told to refuse what
//! passes a few percent of the card. Skipped without a graphics card, and on Vulkan where the card
//! shows the processor a small part of its memory only: the limit counts there too, and refuses the
//! device itself.

use adam_engine::{soft_gpu, ConstantParams, Engine, NodeKind, RGBA};

fn block_on<F: std::future::Future>(f: F) -> F::Output {
    let mut f = std::pin::pin!(f);
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    loop {
        if let std::task::Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

/// An engine asking for a pool of `pool_mb` on a card that gives `percent` of its memory.
fn engine(backend: wgpu::Backends, percent: Option<u8>, pool_mb: u64) -> Option<Engine> {
    engine_with_limit(backend, percent, pool_mb, u64::MAX)
}

fn engine_with_limit(backend: wgpu::Backends, percent: Option<u8>, pool_mb: u64, buffer_limit: u64) -> Option<Engine> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backend;
    desc.memory_budget_thresholds.for_resource_creation = percent;
    let options = wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() };
    let adapter = block_on(wgpu::Instance::new(desc).request_adapter(&options)).ok()?;
    if adapter.get_info().device_type == wgpu::DeviceType::Cpu {
        return None;
    }
    let mut required_limits = adapter.limits();
    required_limits.max_storage_buffer_binding_size = required_limits.max_storage_buffer_binding_size.min(buffer_limit);
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: soft_gpu::device_features(&adapter),
        required_limits,
        memory_hints: wgpu::MemoryHints::Performance,
        ..Default::default()
    }))
    .ok()?;
    Some(Engine::new(device, queue, pool_mb << 20))
}

fn image(e: &mut Engine) -> Vec<[f32; 4]> {
    let size = ConstantParams { width: 1024, height: 768, ..Default::default() };
    let c = e.graph.add("Constant1", NodeKind::Constant(Box::new(size)), vec![], [0.0, 0.0]);
    let n = e.graph.add("Noise1", NodeKind::Noise(Box::default()), vec![Some(c)], [0.0, 0.0]);
    e.graph.rehash(&e.sources);
    e.read_pixels(n, RGBA, 0, 0, 1024, 768).2
}

fn pool_mb(e: &Engine) -> u64 {
    (e.slots as u64 * adam_engine::SLOT_BYTES) >> 20
}

#[test]
fn a_smaller_pool_leaves_room_for_the_rest() {
    for backend in [wgpu::Backends::VULKAN, wgpu::Backends::DX12, wgpu::Backends::METAL] {
        let Some(mut whole) = engine(backend, None, 512) else { continue };
        let want = image(&mut whole);
        assert!(want.iter().any(|p| p[0] != want[0][0]), "a flat image shows nothing");
        drop(whole);
        // the part of this card that holds a pool of half a gigabyte, and what it gives of 8 GB
        let found = [3, 10, 30].into_iter().find_map(|percent| {
            let got = pool_mb(&engine(backend, Some(percent), 8192)?);
            (512..8192).contains(&got).then_some((percent, got))
        });
        let Some((percent, first)) = found else { continue };
        // the largest pool given whole: the one that leaves the least to the other buffers
        let (mut low, mut high) = (first, first * 2);
        for step in 0..6 {
            let asked = if step == 5 { low } else { (low + high) / 2 };
            let mut e = engine(backend, Some(percent), asked).expect("the card gave an engine before");
            let got = pool_mb(&e);
            let same = image(&mut e) == want;
            println!("{backend:?}, {percent} %: {asked} MB asked, {got} MB taken, same image: {same}");
            assert_eq!(e.gpu_failure_since(0), None, "{backend:?}, {percent} %: {asked} MB asked, {got} MB taken");
            assert!(same, "{backend:?}, {percent} %: {asked} MB asked, {got} MB taken: another image");
            if got >= asked {
                low = asked;
            } else {
                high = asked;
            }
        }
    }
}

/// Two small pool buffers. Record work before and after the first crossing in
/// one submission, reading the last tile of the first buffer from the second.
#[test]
fn batch_pool_crosses_buffers_in_one_submission() {
    use adam_core::{TileCoord, TILE};
    let backend = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY);
    let Some(mut e) = engine_with_limit(backend, None, 160, 128 << 20) else { return };
    e.prepare_batch_pool();
    assert_eq!((e.slots, e.slots_per_buffer), (320, 160));
    let params = ConstantParams { width: TILE * 16, height: TILE * 10, color: [0.25; 4] };
    let src = e.graph.add("Constant", NodeKind::Constant(Box::new(params)), vec![], [0.0, 0.0]);
    let grade = e.graph.add("Grade", NodeKind::Grade, vec![Some(src)], [0.0, 100.0]);
    let tiles: Vec<_> = (0..160).map(|i| TileCoord { tx: i % 16, ty: i / 16 }).collect();
    e.begin_frame();
    let low = e.eval(src, RGBA, 0, &tiles)[159];
    let high = e.eval(grade, RGBA, 0, &tiles[159..])[0];
    e.end_frame();
    assert_eq!((low[0], high[0]), (159, 160));
    let q = u32::from(half::f16::from_f32(0.25).to_bits());
    for tile in [low, high] {
        assert!(e.try_read_tile(tile).unwrap().iter().all(|&word| word == q | (q << 16)));
    }
    assert!(e.gpu_errors().is_empty(), "{:?}", e.gpu_errors());
}
