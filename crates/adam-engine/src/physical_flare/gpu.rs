//! Physical Flare on the graphics card: Gear Render's GPU post passes (gear_pt::post and its
//! GLSL shaders) ported to WGSL (shaders/), working on Gear Comp's tiles. The input's tiles are
//! read as they are (half floats, tile-major), the ghosts drawn into a half-float image, the
//! bloom convolved in FFT grids, and the result written as tiles, ready to be copied into the
//! pool: nothing goes through the processor.
//!
//! Its buffers are its own (not the tile pool's) and freed after each computation; the work
//! is submitted a source at a time (a single long submission can make Windows reset the
//! card). Any error from the card (out of memory, a limit) comes back as an `Err`: the node
//! then computes on the processor (cpu.rs), which stays the reference.

use super::camera::Camera;
use super::optics::Otf;
use super::setup::{bloom_transfer, flare_params, FlareParams, Layout, ATLAS_COLS, ATLAS_ROWS, ATLAS_TILE, FLARE_BANDS, FLARE_BATCH, FLARE_GRID, FLARE_MAX_SOURCES, FLARE_N, FLARE_PROBE, PATCH_STRIDE};
use bytemuck::{Pod, Zeroable};

const COMMON: &str = include_str!("shaders/common.wgsl");
/// Ghost kernels and ghost image: half floats (additive blending on 32-bit floats is an
/// optional feature of the cards).
const GHOST_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Gear Comp's tile: 256 x 256 pixels, two words (rgba, half floats) a pixel.
const TILE: u32 = 256;
const SLOT_BYTES: u64 = (TILE * TILE * 8) as u64;
/// Largest FFT line done in workgroup memory (fft.wgsl MAX_N); longer: a pass per stage.
const FFT_SHARED_MAX: u32 = 2048;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct PrepU {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    grid_w: u32,
    grid_h: u32,
    scale: u32,
    gx: u32,
    src_off: u32,
    dst_off: u32,
    threshold: f32,
    knee: f32,
    ghosts: u32,
    pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct SourcesU {
    off: u32,
    w: u32,
    h: u32,
    count: u32,
    texel_px: f32,
    natural_vignetting: u32,
    pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct PatchU {
    first_level: u32,
    last_level: u32,
    base_scale: f32,
    count: u32,
    natural_vignetting: u32,
    pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct PassU {
    instances: u32,
    first: u32,
    source: u32,
    image_sources: u32,
    ghost_base: u32,
    probe: u32,
    pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct FftU {
    n: u32,
    log2n: u32,
    stride: u32,
    line_stride: u32,
    dir: f32,
    batch_stride: u32,
    offset: u32,
    stage: u32,
    lines: u32,
    pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct BloomU {
    w: u32,
    h: u32,
    low_w: u32,
    low_h: u32,
    grid_w: u32,
    grid_h: u32,
    gx: u32,
    view: u32,
    norm: f32,
    bloom_k: f32,
    threshold: f32,
    knee: f32,
    spread: [f32; 3],
    mix: f32,
    flags: u32,
    pad: [u32; 3],
}

/// A binding of a pass: a buffer or a texture.
enum Res<'a> {
    B(&'a wgpu::Buffer),
    T(&'a wgpu::TextureView),
}

struct Pipes {
    pyramid0: wgpu::ComputePipeline,
    halve: wgpu::ComputePipeline,
    grids: wgpu::ComputePipeline,
    sources: wgpu::ComputePipeline,
    patch: wgpu::ComputePipeline,
    clear_bbox: wgpu::ComputePipeline,
    trace: wgpu::ComputePipeline,
    bounds: wgpu::ComputePipeline,
    layouts: wgpu::ComputePipeline,
    kernel: wgpu::RenderPipeline,
    pack: wgpu::ComputePipeline,
    conv_mul: wgpu::ComputePipeline,
    fft_lines: wgpu::ComputePipeline,
    fft_stage: wgpu::ComputePipeline,
    ghost: wgpu::RenderPipeline,
    bloom_mul: wgpu::ComputePipeline,
    composite: wgpu::ComputePipeline,
}

/// What the node shows (node.rs PhysicalFlareView): 0 the result, 1 the ghosts, 2 the bloom;
/// mixed, and limited to the mask (its tiles, as the input's).
pub struct Output<'a> {
    pub view: u32,
    pub mix: f32,
    pub mask: Option<&'a wgpu::Buffer>,
    pub mask_invert: bool,
}

/// The card's pipelines and the bloom's transfer function (kept between computations).
pub struct GpuFlare {
    pipes: Pipes,
    otf: Option<((u32, u32), Otf)>,
    kernel: Option<(Vec<u32>, wgpu::Buffer, [f32; 3])>,
}

fn module(dev: &wgpu::Device, name: &str, src: &str) -> wgpu::ShaderModule {
    dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(name), source: wgpu::ShaderSource::Wgsl(format!("{COMMON}\n{src}").into()) })
}

fn compute(dev: &wgpu::Device, m: &wgpu::ShaderModule, entry: &str) -> wgpu::ComputePipeline {
    dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(entry), layout: None, module: m, entry_point: Some(entry), compilation_options: Default::default(), cache: None })
}

fn additive(dev: &wgpu::Device, m: &wgpu::ShaderModule, name: &str) -> wgpu::RenderPipeline {
    let add = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add };
    dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(name),
        layout: None,
        vertex: wgpu::VertexState { module: m, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: m,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState { format: GHOST_FORMAT, blend: Some(wgpu::BlendState { color: add, alpha: add }), write_mask: wgpu::ColorWrites::ALL })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn bind(dev: &wgpu::Device, layout: &wgpu::BindGroupLayout, entries: &[(u32, Res)]) -> wgpu::BindGroup {
    let e: Vec<wgpu::BindGroupEntry> = entries
        .iter()
        .map(|(b, r)| wgpu::BindGroupEntry {
            binding: *b,
            resource: match r {
                Res::B(b) => b.as_entire_binding(),
                Res::T(t) => wgpu::BindingResource::TextureView(t),
            },
        })
        .collect();
    dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout, entries: &e })
}

fn uniform<T: Pod>(dev: &wgpu::Device, queue: &wgpu::Queue, v: &T) -> wgpu::Buffer {
    filled(dev, queue, bytemuck::bytes_of(v), wgpu::BufferUsages::UNIFORM, "flare uniform")
}

/// A buffer holding `bytes`, written through the queue: never mapped at creation, so that a
/// device in error (out of memory, lost) gives an error in the run's scope, not a panic.
fn filled(dev: &wgpu::Device, queue: &wgpu::Queue, bytes: &[u8], usage: wgpu::BufferUsages, name: &str) -> wgpu::Buffer {
    let size = (bytes.len() as u64).max(16).next_multiple_of(16);
    let buf = dev.create_buffer(&wgpu::BufferDescriptor { label: Some(name), size, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut data = bytes.to_vec();
    data.resize(size as usize, 0);
    queue.write_buffer(&buf, 0, &data);
    buf
}

fn storage(dev: &wgpu::Device, bytes: u64, name: &str) -> wgpu::Buffer {
    dev.create_buffer(&wgpu::BufferDescriptor {
        label: Some(name),
        size: bytes.max(16).next_multiple_of(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn ghost_texture(dev: &wgpu::Device, w: u32, h: u32, name: &str) -> wgpu::Texture {
    dev.create_texture(&wgpu::TextureDescriptor {
        label: Some(name),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: GHOST_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

/// The recording of one computation: the encoder (submitted a source at a time).
struct Rec<'a> {
    dev: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    enc: wgpu::CommandEncoder,
}

impl Rec<'_> {
    fn dispatch<T: Pod>(&mut self, pipe: &wgpu::ComputePipeline, u: Option<&T>, entries: &[(u32, Res)], groups: (u32, u32, u32)) {
        let ub = u.map(|v| uniform(self.dev, self.queue, v));
        let mut all: Vec<(u32, Res)> = Vec::with_capacity(entries.len() + 1);
        if let Some(b) = &ub {
            all.push((0, Res::B(b)));
        }
        for (b, r) in entries {
            all.push((
                *b,
                match r {
                    Res::B(x) => Res::B(x),
                    Res::T(x) => Res::T(x),
                },
            ));
        }
        let bg = bind(self.dev, &pipe.get_bind_group_layout(0), &all);
        let mut pass = self.enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(groups.0, groups.1, groups.2);
    }

    #[allow(clippy::too_many_arguments)]
    fn draw<T: Pod>(&mut self, pipe: &wgpu::RenderPipeline, u: &T, entries: &[(u32, Res)], target: &wgpu::TextureView, clear: bool, vertices: u32, instances: u32) {
        let ub = uniform(self.dev, self.queue, u);
        let mut all: Vec<(u32, Res)> = vec![(0, Res::B(&ub))];
        for (b, r) in entries {
            all.push((
                *b,
                match r {
                    Res::B(x) => Res::B(x),
                    Res::T(x) => Res::T(x),
                },
            ));
        }
        let bg = bind(self.dev, &pipe.get_bind_group_layout(0), &all);
        let load = if clear { wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT) } else { wgpu::LoadOp::Load };
        let mut pass = self.enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: target, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load, store: wgpu::StoreOp::Store } })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.draw(0..vertices, 0..instances);
    }

    fn clear(&mut self, target: &wgpu::TextureView) {
        let _ = self.enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }

    /// Sends what is recorded to the card (a source at a time: no single long submission).
    fn submit(&mut self) {
        let enc = std::mem::replace(&mut self.enc, self.dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("flare") }));
        self.queue.submit(Some(enc.finish()));
    }
}

impl GpuFlare {
    /// `new` inside error scopes: a pipeline the card refuses (one of its limits, a shader its
    /// driver does not take) is an error, and the processor computes the flare, instead of an
    /// error of the device that failed the frame.
    pub fn try_new(dev: &wgpu::Device) -> Result<GpuFlare, String> {
        let internal = dev.push_error_scope(wgpu::ErrorFilter::Internal);
        let valid = dev.push_error_scope(wgpu::ErrorFilter::Validation);
        let g = GpuFlare::new(dev);
        let errors = [valid.pop(), internal.pop()].map(block_on);
        match errors.into_iter().flatten().next() {
            Some(e) => Err(e.to_string()),
            None => Ok(g),
        }
    }

    pub fn new(dev: &wgpu::Device) -> GpuFlare {
        let prep = module(dev, "flare prep", include_str!("shaders/prep.wgsl"));
        let sources = module(dev, "flare sources", include_str!("shaders/sources.wgsl"));
        let patch = module(dev, "flare patch", include_str!("shaders/patch.wgsl"));
        let trace = module(dev, "flare trace", include_str!("shaders/trace.wgsl"));
        let kernel = module(dev, "flare kernel", include_str!("shaders/kernel.wgsl"));
        let conv = module(dev, "flare convolution", include_str!("shaders/conv.wgsl"));
        let fft = module(dev, "flare fft", include_str!("shaders/fft.wgsl"));
        let ghost = module(dev, "flare ghost", include_str!("shaders/ghost.wgsl"));
        let bloom = module(dev, "flare bloom", include_str!("shaders/bloom.wgsl"));
        GpuFlare {
            pipes: Pipes {
                pyramid0: compute(dev, &prep, "pyramid0"),
                halve: compute(dev, &prep, "halve"),
                grids: compute(dev, &prep, "grids"),
                sources: compute(dev, &sources, "main"),
                patch: compute(dev, &patch, "main"),
                clear_bbox: compute(dev, &trace, "clear_bbox"),
                trace: compute(dev, &trace, "trace"),
                bounds: compute(dev, &trace, "bounds"),
                layouts: compute(dev, &trace, "ghost_layouts"),
                kernel: additive(dev, &kernel, "flare kernels"),
                pack: compute(dev, &conv, "pack"),
                conv_mul: compute(dev, &conv, "mul"),
                fft_lines: compute(dev, &fft, "lines"),
                fft_stage: compute(dev, &fft, "stage"),
                ghost: additive(dev, &ghost, "flare ghosts"),
                bloom_mul: compute(dev, &bloom, "mul"),
                composite: compute(dev, &bloom, "composite"),
            },
            otf: None,
            kernel: None,
        }
    }

    /// 2D FFT of a complex grid (nx x ny) in `buf`, in place (`scratch`: same size, for the
    /// lines longer than the workgroup memory holds).
    fn fft2d(&self, r: &mut Rec, buf: &wgpu::Buffer, scratch: Option<&wgpu::Buffer>, nx: u32, ny: u32, dir: f32) -> Result<(), String> {
        for (n, lines, stride, line_stride) in [(nx, ny, 1, nx), (ny, nx, nx, 1)] {
            let log2n = n.trailing_zeros();
            if n <= FFT_SHARED_MAX {
                let u = FftU { n, log2n, stride, line_stride, dir, lines, ..Default::default() };
                r.dispatch(&self.pipes.fft_lines, Some(&u), &[(1, Res::B(buf))], (lines, 1, 1));
                continue;
            }
            let scratch = scratch.ok_or("FFT: scratch grid missing")?;
            let (mut a, mut b) = (buf, scratch);
            for s in 0..log2n {
                let u = FftU { n, log2n, stride, line_stride, dir, stage: s, lines, ..Default::default() };
                let groups = ((n / 2).div_ceil(256), lines.min(65535), lines.div_ceil(65535));
                r.dispatch(&self.pipes.fft_stage, Some(&u), &[(1, Res::B(a)), (2, Res::B(b))], groups);
                std::mem::swap(&mut a, &mut b);
            }
            if log2n % 2 == 1 {
                r.enc.copy_buffer_to_buffer(scratch, 0, buf, 0, buf.size());
            }
        }
        Ok(())
    }

    /// The node's result as tiles (tile-major, `gx` x `gy` slots of half-float rgba), from
    /// the input's tiles (same layout), for an image of w x h; `max_fft`: the bloom grid's
    /// largest side (the quality).
    #[allow(clippy::too_many_arguments)]
    pub fn run(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, cam: &Camera, tiles: &wgpu::Buffer, w: u32, h: u32, max_fft: u32, out: Output) -> Result<wgpu::Buffer, String> {
        let oom = dev.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let valid = dev.push_error_scope(wgpu::ErrorFilter::Validation);
        let res = self.record(dev, queue, cam, tiles, w, h, max_fft, out);
        let errors = [valid.pop(), oom.pop()].map(crate::physical_flare::gpu::block_on);
        if let Some(e) = errors.into_iter().flatten().next() {
            return Err(e.to_string());
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn record(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, cam: &Camera, tiles: &wgpu::Buffer, w: u32, h: u32, max_fft: u32, out: Output) -> Result<wgpu::Buffer, String> {
        let lim = dev.limits();
        let l = Layout::with_max(w, h, max_fft);
        let (gx, gy) = (w.div_ceil(TILE), h.div_ceil(TILE));
        let fl = &cam.post.flare;
        let b = &cam.post.bloom;
        let image_sources = fl.sources.clamp(1, FLARE_MAX_SOURCES);
        let prm = if fl.enabled { flare_params(cam, w, h, image_sources) } else { FlareParams::zeroed() };
        let ghosts = prm.ghost_count;
        let flare_on = fl.enabled && ghosts > 0;
        if flare_on && (w > lim.max_texture_dimension_2d || h > lim.max_texture_dimension_2d) {
            return Err(format!("image of {w} x {h}: larger than the card's textures ({})", lim.max_texture_dimension_2d));
        }
        let grid_bytes = l.grid.0 as u64 * l.grid.1 as u64 * 8;
        // (on DX12 a view reaches 512 MiB: past it a non-NVIDIA card reads nothing)
        let max_buf = crate::storage_view_max(&dev.adapter_info(), lim.max_storage_buffer_binding_size.min(lim.max_buffer_size), u64::MAX);
        if (gx * gy) as u64 * SLOT_BYTES > max_buf || (b.enabled && grid_bytes > max_buf) {
            return Err("image larger than the card's buffers".into());
        }
        let mut r = Rec { dev, queue, enc: dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("flare") }) };
        // one placeholder per missing buffer: a buffer bound twice in a dispatch, read-write
        // and read-only, is refused by wgpu (bloom off and no mask: CPU fallback)
        let no_grid = [storage(dev, 16, "flare no grid a"), storage(dev, 16, "flare no grid b")];
        let no_mask = storage(dev, 16, "flare no mask");
        let dummy_tex = ghost_texture(dev, 1, 1, "flare none");
        let dummy_view = dummy_tex.create_view(&Default::default());
        let target = flare_on.then(|| ghost_texture(dev, w, h, "flare ghosts"));
        let target_view = target.as_ref().map(|t| t.create_view(&Default::default()));

        // ------------------------------------------------------------------ ghosts
        if let Some(tv) = &target_view {
            r.clear(tv);
            let nv = cam.physical.natural_vignetting as u32;
            // Pyramid of the image for the sources (down to a level at most 128 wide).
            let mut levels: Vec<[u32; 4]> = vec![[0, l.low.0, l.low.1, 0]];
            while levels.last().unwrap()[1] > 128 {
                let a = *levels.last().unwrap();
                levels.push([a[0] + a[1] * a[2], a[1].div_ceil(2), a[2].div_ceil(2), 0]);
            }
            let k = levels.len() - 1;
            let last = levels[k];
            let pyr = storage(dev, (last[0] + last[1] * last[2]) as u64 * 16, "flare pyramid");
            let lv_buf = filled(dev, queue, bytemuck::cast_slice(&levels), wgpu::BufferUsages::STORAGE, "flare levels");
            let mut pbytes = bytemuck::bytes_of(&prm).to_vec();
            pbytes.resize(pbytes.len().next_multiple_of(16), 0);
            let params = filled(dev, queue, &pbytes, wgpu::BufferUsages::STORAGE, "flare params");
            let u = PrepU { src_w: w, src_h: h, dst_w: l.low.0, dst_h: l.low.1, scale: l.scale, gx, ..Default::default() };
            r.dispatch(&self.pipes.pyramid0, Some(&u), &[(1, Res::B(tiles)), (2, Res::B(&pyr))], (l.low.0.div_ceil(8), l.low.1.div_ceil(8), 1));
            for i in 1..levels.len() {
                let (a, c) = (levels[i - 1], levels[i]);
                let u = PrepU { src_w: a[1], src_h: a[2], dst_w: c[1], dst_h: c[2], src_off: a[0], dst_off: c[0], ..Default::default() };
                r.dispatch(&self.pipes.halve, Some(&u), &[(2, Res::B(&pyr))], (c[1].div_ceil(8), c[2].div_ceil(8), 1));
            }
            let sources = storage(dev, FLARE_MAX_SOURCES as u64 * 32, "flare sources");
            let u = SourcesU { off: last[0], w: last[1], h: last[2], count: image_sources, texel_px: (l.scale << k) as f32, natural_vignetting: nv, ..Default::default() };
            r.dispatch(&self.pipes.sources, Some(&u), &[(1, Res::B(&params)), (2, Res::B(&pyr)), (3, Res::B(&sources))], (1, 1, 1));
            // Each source's light (its patch); the updated sources copied over once every
            // patch is done.
            let patches = storage(dev, (image_sources as u64 * PATCH_STRIDE + 2 * image_sources as u64) * 16, "flare patches");
            let u = PatchU { first_level: 0, last_level: k as u32, base_scale: l.scale as f32, count: image_sources, natural_vignetting: nv, ..Default::default() };
            r.dispatch(&self.pipes.patch, Some(&u), &[(1, Res::B(&params)), (2, Res::B(&pyr)), (3, Res::B(&lv_buf)), (4, Res::B(&sources)), (5, Res::B(&patches))], (image_sources, 1, 1));
            r.enc.copy_buffer_to_buffer(&patches, image_sources as u64 * PATCH_STRIDE * 16, &sources, 0, image_sources as u64 * 32);

            let per = (FLARE_GRID + 1) * (FLARE_GRID + 1);
            let per_source = ghosts * FLARE_BANDS as u32;
            let vertices = storage(dev, per_source as u64 * per as u64 * 16, "flare vertices");
            let bbox = storage(dev, 64 * 16, "flare bounds");
            let layouts = storage(dev, 64 * 16, "flare layouts");
            let n = FLARE_N;
            let n2 = n * n;
            let grids = storage(dev, 3 * FLARE_BATCH as u64 * n2 as u64 * 8, "flare convolution grids");
            let atlas = ghost_texture(dev, ATLAS_TILE * ATLAS_COLS, ATLAS_TILE * ATLAS_ROWS, "flare atlas");
            let atlas_view = atlas.create_view(&Default::default());
            for s in 0..image_sources {
                let pass = PassU { instances: per_source, first: s * per_source, source: s, image_sources, ..Default::default() };
                // Probe: where each ghost's light enters, into the bounds the trace fits its
                // grids to; then the grids traced.
                r.dispatch(&self.pipes.clear_bbox, None::<&PassU>, &[(4, Res::B(&bbox))], (1, 1, 1));
                let probe = PassU { instances: ghosts, probe: 1, ..pass };
                r.dispatch(&self.pipes.trace, Some(&probe), &[(1, Res::B(&params)), (2, Res::B(&sources)), (3, Res::B(&vertices)), (4, Res::B(&bbox))], ((FLARE_PROBE + 1).pow(2).div_ceil(64), ghosts, 1));
                r.dispatch(&self.pipes.trace, Some(&pass), &[(1, Res::B(&params)), (2, Res::B(&sources)), (3, Res::B(&vertices)), (4, Res::B(&bbox))], (per.div_ceil(64), per_source, 1));
                r.dispatch(&self.pipes.clear_bbox, None::<&PassU>, &[(4, Res::B(&bbox))], (1, 1, 1));
                r.dispatch(&self.pipes.bounds, Some(&pass), &[(1, Res::B(&params)), (3, Res::B(&vertices)), (4, Res::B(&bbox))], (per.div_ceil(64), per_source, 1));
                r.dispatch(&self.pipes.layouts, Some(&pass), &[(1, Res::B(&params)), (2, Res::B(&sources)), (4, Res::B(&bbox)), (5, Res::B(&patches)), (6, Res::B(&layouts))], (1, 1, 1));
                // A batch of ghosts at a time: kernels into the atlas; kernel and light into
                // each ghost's grids; FFT; product; inverse FFT: the ghost of the whole light,
                // drawn onto the ghost image.
                for base in (0..ghosts).step_by(FLARE_BATCH as usize) {
                    let groups = (ghosts - base).min(FLARE_BATCH);
                    let pb = PassU { ghost_base: base, ..pass };
                    r.draw(&self.pipes.kernel, &pb, &[(1, Res::B(&params)), (2, Res::B(&sources)), (3, Res::B(&vertices)), (6, Res::B(&layouts))], &atlas_view, true, FLARE_GRID * FLARE_GRID * 6, per_source);
                    r.dispatch(&self.pipes.pack, Some(&pb), &[(1, Res::B(&params)), (2, Res::B(&sources)), (5, Res::B(&patches)), (6, Res::B(&layouts)), (7, Res::B(&grids)), (8, Res::T(&atlas_view))], (n / 8, n / 8, groups));
                    let section = FLARE_BATCH * n2;
                    for (sec, dir) in [(0, -1.0), (1, -1.0), (2, -1.0)] {
                        self.fft_batch(&mut r, &grids, sec * section, groups, dir);
                    }
                    r.dispatch(&self.pipes.conv_mul, Some(&pb), &[(1, Res::B(&params)), (6, Res::B(&layouts)), (7, Res::B(&grids))], (n / 8, n / 8, groups));
                    for sec in [0, 2] {
                        self.fft_batch(&mut r, &grids, sec * section, groups, 1.0);
                    }
                    r.draw(&self.pipes.ghost, &pb, &[(1, Res::B(&params)), (6, Res::B(&layouts)), (7, Res::B(&grids))], tv, false, 6, groups);
                }
                r.submit();
            }
        }

        // ------------------------------------------------------------------- bloom
        let ghost_view = target_view.as_ref().unwrap_or(&dummy_view);
        let mut spread = [0.0f32; 3];
        let (grid_a, grid_b) = if b.enabled {
            let ph = &cam.physical;
            let blades = if ph.blades >= 3 { ph.blades } else { 0 };
            let key: Vec<u32> = [l.grid.0 as f32, l.grid.1 as f32, l.low.0 as f32, cam.horizontal_aperture, cam.f_stop, blades as f32, ph.blade_rotation, b.diffraction_scale, b.scatter, b.streaks as f32, b.streak_angle, b.streak_length, b.streak_intensity]
                .iter()
                .map(|v| v.to_bits())
                .collect();
            if self.kernel.as_ref().is_none_or(|k| k.0 != key) {
                let shape = (blades, ph.blade_rotation.to_bits());
                if self.otf.as_ref().map(|o| o.0) != Some(shape) {
                    self.otf = Some((shape, Otf::new(blades, ph.blade_rotation)));
                }
                let (k, sp) = bloom_transfer(cam, &l, &self.otf.as_ref().unwrap().1);
                let buf = filled(dev, queue, bytemuck::cast_slice(&k), wgpu::BufferUsages::STORAGE, "flare bloom transfer");
                self.kernel = Some((key, buf, sp));
            }
            let (_, kernel, sp) = self.kernel.as_ref().unwrap();
            spread = *sp;
            let (nx, ny) = l.grid;
            let ga = storage(dev, grid_bytes, "flare bloom grid rg");
            let gb = storage(dev, grid_bytes, "flare bloom grid b");
            let scratch = (nx.max(ny) > FFT_SHARED_MAX).then(|| storage(dev, grid_bytes, "flare bloom fft"));
            let u = PrepU {
                src_w: w,
                src_h: h,
                dst_w: l.low.0,
                dst_h: l.low.1,
                grid_w: nx,
                grid_h: ny,
                scale: l.scale,
                gx,
                threshold: b.threshold.max(0.0),
                knee: b.knee.clamp(0.0, 1.0),
                ghosts: flare_on as u32,
                ..Default::default()
            };
            r.dispatch(&self.pipes.grids, Some(&u), &[(1, Res::B(tiles)), (3, Res::B(&ga)), (4, Res::B(&gb)), (5, Res::T(ghost_view))], (nx.div_ceil(8), ny.div_ceil(8), 1));
            self.fft2d(&mut r, &ga, scratch.as_ref(), nx, ny, -1.0)?;
            self.fft2d(&mut r, &gb, scratch.as_ref(), nx, ny, -1.0)?;
            let u = BloomU { grid_w: nx, grid_h: ny, norm: 1.0 / (nx as f32 * ny as f32), ..Default::default() };
            r.dispatch(&self.pipes.bloom_mul, Some(&u), &[(1, Res::B(&ga)), (2, Res::B(&gb)), (3, Res::B(kernel))], (nx.div_ceil(8), ny.div_ceil(8), 1));
            self.fft2d(&mut r, &ga, scratch.as_ref(), nx, ny, 1.0)?;
            self.fft2d(&mut r, &gb, scratch.as_ref(), nx, ny, 1.0)?;
            r.submit();
            (Some(ga), Some(gb))
        } else {
            (None, None)
        };

        // --------------------------------------------------------------- composite
        let out_tiles = storage(dev, (gx * gy) as u64 * SLOT_BYTES, "flare result");
        let u = BloomU {
            w,
            h,
            low_w: l.low.0,
            low_h: l.low.1,
            grid_w: l.grid.0,
            grid_h: l.grid.1,
            gx,
            view: out.view,
            bloom_k: b.intensity.max(0.0),
            threshold: b.threshold.max(0.0),
            knee: b.knee.clamp(0.0, 1.0),
            spread,
            mix: out.mix.clamp(0.0, 1.0),
            flags: b.enabled as u32 | (flare_on as u32) << 1 | (out.mask.is_some() as u32) << 2 | (out.mask_invert as u32) << 3,
            ..Default::default()
        };
        let ga = grid_a.as_ref().unwrap_or(&no_grid[0]);
        let gb = grid_b.as_ref().unwrap_or(&no_grid[1]);
        let mask = out.mask.unwrap_or(&no_mask);
        r.dispatch(&self.pipes.composite, Some(&u), &[(1, Res::B(ga)), (2, Res::B(gb)), (4, Res::B(tiles)), (5, Res::B(&out_tiles)), (6, Res::T(ghost_view)), (7, Res::B(mask))], (gx * TILE / 16, gy * TILE / 16, 1));
        r.submit();
        Ok(out_tiles)
    }

    /// Forward or inverse FFT of `count` grids of FLARE_N x FLARE_N from `offset` (vec2s).
    fn fft_batch(&self, r: &mut Rec, grids: &wgpu::Buffer, offset: u32, count: u32, dir: f32) {
        let n = FLARE_N;
        for (stride, line_stride) in [(1, n), (n, 1)] {
            let u = FftU { n, log2n: n.trailing_zeros(), stride, line_stride, dir, batch_stride: n * n, offset, lines: n, ..Default::default() };
            r.dispatch(&self.pipes.fft_lines, Some(&u), &[(1, Res::B(grids))], (n, count, 1));
        }
    }
}

/// Waits for a wgpu future (an error scope's result), the card being polled meanwhile.
pub(crate) fn block_on<F: std::future::Future>(fut: F) -> F::Output {
    use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};
    fn noop(_: *const ()) {}
    fn clone(p: *const ()) -> RawWaker {
        RawWaker::new(p, &VT)
    }
    static VT: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
    let waker = unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VT)) };
    let mut cx = Context::from_waker(&waker);
    let mut fut = std::pin::pin!(fut);
    loop {
        if let Poll::Ready(v) = fut.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

#[cfg(test)]
mod tests {
    /// Every pass's shader.
    const SHADERS: [(&str, &str); 9] = [
        ("prep", include_str!("shaders/prep.wgsl")),
        ("sources", include_str!("shaders/sources.wgsl")),
        ("patch", include_str!("shaders/patch.wgsl")),
        ("trace", include_str!("shaders/trace.wgsl")),
        ("kernel", include_str!("shaders/kernel.wgsl")),
        ("conv", include_str!("shaders/conv.wgsl")),
        ("fft", include_str!("shaders/fft.wgsl")),
        ("ghost", include_str!("shaders/ghost.wgsl")),
        ("bloom", include_str!("shaders/bloom.wgsl")),
    ];

    /// Every pass's shader parses and validates (no card needed).
    #[test]
    fn shaders_validate() {
        for (name, src) in SHADERS {
            let full = format!("{}\n{src}", super::COMMON);
            let m = naga::front::wgsl::parse_str(&full).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&full)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&m)
                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&full)));
        }
    }

    /// Every pass's workgroup memory fits the 32 KiB that DirectX 12 and Metal give: the source
    /// patches took 32,792 bytes, and the card refused the whole flare there.
    #[test]
    fn workgroup_memory_fits_directx_and_metal() {
        for (name, src) in SHADERS {
            let full = format!("{}\n{src}", super::COMMON);
            let m = naga::front::wgsl::parse_str(&full).unwrap();
            let mut lay = naga::proc::Layouter::default();
            lay.update(m.to_ctx()).unwrap();
            let total: u32 = m.global_variables.iter().filter(|(_, g)| g.space == naga::AddressSpace::WorkGroup).map(|(_, g)| lay[g.ty].size).sum();
            assert!(total <= 32768, "{name}: {total} bytes of workgroup memory");
        }
    }
}
