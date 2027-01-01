//! Occupies GPU memory (like another graphics program open alongside).
//! `vram_hog GB seconds`
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let gb: u64 = a[1].parse()?;
    let secs: u64 = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(900);
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12);
    let instance = wgpu::Instance::new(desc);
    let adapter = adam_render::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, force_fallback_adapter: false, compatible_surface: None, apply_limit_buckets: false }))?;
    let (device, queue) = adam_render::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("hog"),
        required_features: wgpu::Features::empty(),
        required_limits: adapter.limits(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))?;
    let mut bufs = Vec::new();
    for i in 0..gb * 2 {
        let b = device.create_buffer(&wgpu::BufferDescriptor { label: Some("hog"), size: 512 << 20, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.clear_buffer(&b, 0, None);
        queue.submit(Some(enc.finish()));
        bufs.push(b);
        if i % 4 == 3 {
            let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        }
    }
    let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
    println!("{} GB taken", gb);
    std::thread::sleep(std::time::Duration::from_secs(secs));
    drop(bufs);
    Ok(())
}
