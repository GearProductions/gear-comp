//! wgpu resources of the viewer (display pipeline, OCIO LUT) and egui callback.

use eframe::egui_wgpu::{CallbackResources, CallbackTrait, ScreenDescriptor};
use std::sync::Arc;

pub const TABLE_MAX: usize = 4 + 2 * 65536;
pub const LUT_SIZE: u32 = 65;

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Params {
    pub img_w: u32,
    pub img_h: u32,
    pub level: u32,
    pub channel: u32,
    pub view_x: f32,
    pub view_y: f32,
    pub scale: f32,
    pub exposure: f32,
    pub vp_x: f32,
    pub vp_y: f32,
    pub vp_w: f32,
    pub vp_h: f32,
    pub display_mode: u32, // 0 linear, 1 sRGB, 2 OCIO LUT
    pub lut_size: u32,
    pub shaper_lo: f32,
    pub shaper_hi: f32,
    /// Background around the image, display values; bg[3] = 0: checkerboard.
    pub bg: [f32; 4],
    /// Display gamma, after the display transform (1: none).
    pub gamma: f32,
    /// 0 none, 1 zebras (scene values out of 0-1), 2 false colour.
    pub overlay: u32,
    /// A/B compare: 0 off, 1 wipe, 2 side by side, 3 difference, 4 blend; stereo: 5 anaglyph,
    /// 6 the other view beside the current one; 7 the clone onion skin (A over itself, shifted
    /// by wipe.xy viewport pixels, `blend` seen through).
    pub compare: u32,
    /// Difference mode: |A - B| multiplied by this.
    pub diff_gain: f32,
    /// Wipe line: a point (viewport pixels) and its unit normal; B where the normal points.
    pub wipe: [f32; 4],
    /// B image size at `b_level` (0: no B, shown as background).
    pub b_img_w: u32,
    pub b_img_h: u32,
    pub b_level: u32,
    /// Blend mode: share of B (0 = A, 1 = B).
    pub blend: f32,
    /// Matte overlay (viewer2d.rs): colour (rgb) and opacity (a).
    pub matte_color: [f32; 4],
    /// Matte overlay: the channel shown plus one (1 R, 2 G, 3 B, 4 A), 0: off.
    pub matte: u32,
    /// Pixel aspect the image is shown with: its pixels this many times as wide (0 or 1: square).
    pub par: f32,
    pub _p0: u32,
    pub _p1: u32,
}

/// Scope counting (viewer.wgsl, `ScopeP`): which scope, its grid, the region of the viewer level
/// read (x0..x1, y0..y1, every `step` pixels) and the number of cells.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ScopeParams {
    pub mode: u32,
    pub cols: u32,
    pub rows: u32,
    pub vs: u32,
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
    pub step: u32,
    pub n: u32,
    pub _p: [u32; 2],
}

/// Scope drawing (scope_draw.wgsl, `DrawP`): the plot rectangle in framebuffer pixels.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DrawParams {
    pub mode: u32,
    pub cols: u32,
    pub rows: u32,
    pub vs: u32,
    pub n: u32,
    pub _p: [u32; 3],
    pub rect: [f32; 4],
}

/// Cells of a scope (waveform, RGB parade, vectorscope); its peaks are stored right after them.
pub fn scope_cells(mode: u32) -> u32 {
    use crate::scopes::{COLS, ROWS, VS};
    match mode {
        2 => (VS * VS) as u32,
        1 | 3 => (3 * COLS * ROWS) as u32,
        _ => (COLS * ROWS) as u32,
    }
}

/// Samples the scopes read at most: past that, one pixel every `step` in both directions.
const SCOPE_SAMPLES: f64 = 600_000.0;

/// The scope counting of the displayed tiles (A's table, level pixels): the region they cover in
/// the image, and the step that keeps it under `SCOPE_SAMPLES`. None: nothing displayed.
pub fn scope_params(mode: u32, table: &[u32], img_w: u32, img_h: u32) -> Option<ScopeParams> {
    use crate::scopes::{COLS, ROWS, VS};
    let &[tx0, ty0, nx, ny] = table.get(..4)? else { return None };
    let t = adam_core::TILE;
    let (x0, y0) = (tx0 * t, ty0 * t);
    let (x1, y1) = (((tx0 + nx) * t).min(img_w), ((ty0 + ny) * t).min(img_h));
    if nx == 0 || ny == 0 || x1 <= x0 || y1 <= y0 {
        return None;
    }
    let px = (x1 - x0) as f64 * (y1 - y0) as f64;
    let step = ((px / SCOPE_SAMPLES).sqrt().ceil() as u32).max(1);
    Some(ScopeParams { mode, cols: COLS as u32, rows: ROWS as u32, vs: VS as u32, x0, y0, x1, y1, step, n: scope_cells(mode), _p: [0; 2] })
}

pub struct GpuResources {
    pub pipeline: wgpu::RenderPipeline,
    pub bind_group: wgpu::BindGroup,
    pub uniform: wgpu::Buffer,
    pub table: wgpu::Buffer,
    pub lut: wgpu::Texture,
    scope_uniform: wgpu::Buffer,
    scope_counts: wgpu::Buffer,
    scope_bind_group: wgpu::BindGroup,
    scope_accum: wgpu::ComputePipeline,
    scope_peak: wgpu::ComputePipeline,
    draw_uniform: wgpu::Buffer,
    draw_bind_group: wgpu::BindGroup,
    draw_pipeline: wgpu::RenderPipeline,
    /// The scope the counts hold this frame (None: none counted).
    scope_counted: Option<u32>,
    /// What `bind_group` is made of, to make it again over the engine's pool buffers when some
    /// are lent or taken back (`Engine::lend_pool`), and the pool's generation it binds.
    bgl: wgpu::BindGroupLayout,
    lut_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    pool_generation: u64,
    /// The other displays (`ViewerCallback::slot` 1 and above), made when first drawn.
    extra: Vec<Option<ExtraSlot>>,
}

/// The viewer's bind group: its parameters, tile table, LUT, then the engine's pool buffers.
fn viewer_bind_group(device: &wgpu::Device, bgl: &wgpu::BindGroupLayout, uniform: &wgpu::Buffer, table: &wgpu::Buffer, lut_view: &wgpu::TextureView, sampler: &wgpu::Sampler, pools: &[wgpu::Buffer]) -> wgpu::BindGroup {
    let mut e = vec![
        wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 1, resource: table.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(lut_view) },
        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(sampler) },
    ];
    for (i, p) in pools.iter().enumerate() {
        e.push(wgpu::BindGroupEntry { binding: 4 + i as u32, resource: p.as_entire_binding() });
    }
    device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("viewer bg"), layout: bgl, entries: &e })
}

impl GpuResources {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat, pools: &[wgpu::Buffer], slots_per: u32) -> Self {
        let src = shader_source(slots_per);
        let shader =
            device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("adam viewer"), source: wgpu::ShaderSource::Wgsl(src.into()) });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("viewer params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // A's tile table, then B's (compare) at TABLE_MAX: one storage binding for both
        let table = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("viewer tile table"),
            size: (2 * TABLE_MAX * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lut = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ocio lut3d"),
            size: wgpu::Extent3d { width: LUT_SIZE, height: LUT_SIZE, depth_or_array_layers: LUT_SIZE },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let lut_view = lut.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("lut sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        // the scopes' counting reads the same tiles from a compute pass
        let stages = wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE;
        let buf = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: stages,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let mut layout_entries = vec![
            buf(0, wgpu::BufferBindingType::Uniform),
            buf(1, wgpu::BufferBindingType::Storage { read_only: true }),
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: stages,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D3,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: stages,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ];
        for i in 0..pools.len() as u32 {
            layout_entries.push(buf(4 + i, wgpu::BufferBindingType::Storage { read_only: true }));
        }
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("viewer bgl"), entries: &layout_entries });
        let bind_group = viewer_bind_group(device, &bgl, &uniform, &table, &lut_view, &sampler, pools);
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("viewer layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("viewer pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs_main"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: target_format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });
        // scopes: counts made by the viewer shader's compute entries, drawn by scope_draw.wgsl
        let scope_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scope params"),
            size: std::mem::size_of::<ScopeParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cells = (0..4).map(scope_cells).max().unwrap_or(0) + 3;
        let scope_counts = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scope counts"),
            size: cells as u64 * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let scope_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scope bgl"),
            entries: &[
                entry(0, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Uniform),
                entry(1, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let scope_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scope bg"),
            layout: &scope_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: scope_uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: scope_counts.as_entire_binding() },
            ],
        });
        let compute_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scope count layout"),
            bind_group_layouts: &[Some(&bgl), Some(&scope_bgl)],
            immediate_size: 0,
        });
        let compute = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&compute_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let (scope_accum, scope_peak) = (compute("scope_accum"), compute("scope_peak"));
        let draw_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("adam scope draw"),
            source: wgpu::ShaderSource::Wgsl(include_str!("scope_draw.wgsl").into()),
        });
        let draw_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scope draw params"),
            size: std::mem::size_of::<DrawParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let draw_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scope draw bgl"),
            entries: &[
                entry(0, wgpu::ShaderStages::FRAGMENT, wgpu::BufferBindingType::Uniform),
                entry(1, wgpu::ShaderStages::FRAGMENT, wgpu::BufferBindingType::Storage { read_only: true }),
            ],
        });
        let draw_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scope draw bg"),
            layout: &draw_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: draw_uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: scope_counts.as_entire_binding() },
            ],
        });
        let draw_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scope draw layout"),
            bind_group_layouts: &[Some(&draw_bgl)],
            immediate_size: 0,
        });
        let draw_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("scope draw pipeline"),
            layout: Some(&draw_layout),
            vertex: wgpu::VertexState { module: &draw_shader, entry_point: Some("vs_main"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &draw_shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: target_format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self {
            pipeline,
            bind_group,
            uniform,
            table,
            lut,
            scope_uniform,
            scope_counts,
            scope_bind_group,
            scope_accum,
            scope_peak,
            draw_uniform,
            draw_bind_group,
            draw_pipeline,
            scope_counted: None,
            bgl,
            lut_view,
            sampler,
            pool_generation: 0,
            extra: Vec::new(),
        }
    }
}

/// The viewer shader with its constants filled in.
pub fn shader_source(slots_per: u32) -> String {
    include_str!("viewer.wgsl")
        .replace("__SLOTS_PER__", &slots_per.to_string())
        .replace("__TABLE_B__", &TABLE_MAX.to_string())
        .replace("__FALSE_COLOUR__", &crate::review::false_colour_wgsl())
}

/// Tile table of the shader: first tile (tx0, ty0), grid size (nx, ny), then two slots per
/// tile (rgba, and the second half of a float tile), NONE where nothing was computed.
pub fn tile_table(tiles: &[adam_core::TileCoord], slots: &[adam_engine::TileRef]) -> Vec<u32> {
    let mut table = vec![0u32; 4];
    if let (Some(first), Some(last)) = (tiles.first(), tiles.last()) {
        let nx = last.tx - first.tx + 1;
        let ny = last.ty - first.ty + 1;
        table[0] = first.tx;
        table[1] = first.ty;
        table[2] = nx;
        table[3] = ny;
        table.resize(4 + 2 * (nx * ny) as usize, adam_engine::NONE);
        for (t, s) in tiles.iter().zip(slots) {
            let e = 4 + 2 * ((t.ty - first.ty) * nx + (t.tx - first.tx)) as usize;
            table[e] = s[0];
            table[e + 1] = s[1];
        }
    }
    table
}

pub struct ViewerCallback {
    pub params: Params,
    pub table: Vec<u32>,
    /// B's tile table (A/B compare), written after A's.
    pub table_b: Option<Vec<u32>>,
    /// LUT to upload this frame (packed half RGBA, LUT_SIZE³).
    pub lut_upload: Option<Arc<Vec<u16>>>,
    /// The scope to count from the displayed tiles this frame (the Scopes panel is shown).
    pub scope: Option<u32>,
    /// The engine's pool buffers and their generation: bound again when it changed.
    pub pools: (u64, Vec<wgpu::Buffer>),
    /// Which display draws: 0 the main viewer, others a viewer of their own (another viewer
    /// panel, the broadcast monitor), each with its own parameters and tile table so that
    /// several images are drawn in the same frame.
    pub slot: usize,
}

/// A display of its own besides the main viewer's (`ViewerCallback::slot`): its parameters, tile
/// table and bind group (over the same LUT and pool).
struct ExtraSlot {
    uniform: wgpu::Buffer,
    table: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    pool_generation: u64,
}

impl CallbackTrait for ViewerCallback {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen: &ScreenDescriptor,
        encoder: &mut wgpu::CommandEncoder,
        resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(r) = resources.get_mut::<GpuResources>() {
            if self.slot > 0 {
                r.prepare_extra(_device, queue, self);
                return Vec::new();
            }
            // pool buffers lent or taken back since: the tiles are read from the new ones
            if r.pool_generation != self.pools.0 {
                r.bind_group = viewer_bind_group(_device, &r.bgl, &r.uniform, &r.table, &r.lut_view, &r.sampler, &self.pools.1);
                r.pool_generation = self.pools.0;
            }
            queue.write_buffer(&r.uniform, 0, bytemuck::bytes_of(&self.params));
            let n = self.table.len().min(TABLE_MAX);
            queue.write_buffer(&r.table, 0, bytemuck::cast_slice(&self.table[..n]));
            if let Some(tb) = &self.table_b {
                let n = tb.len().min(TABLE_MAX);
                queue.write_buffer(&r.table, (TABLE_MAX * 4) as u64, bytemuck::cast_slice(&tb[..n]));
            }
            if let Some(lut) = &self.lut_upload {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo { texture: &r.lut, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                    bytemuck::cast_slice(lut),
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(LUT_SIZE * 8), rows_per_image: Some(LUT_SIZE) },
                    wgpu::Extent3d { width: LUT_SIZE, height: LUT_SIZE, depth_or_array_layers: LUT_SIZE },
                );
            }
            // scopes: counted on the card from the tiles just displayed (no copy back), so they
            // follow playback; the compute pass runs before the frame's render pass
            r.scope_counted = None;
            if let Some(mode) = self.scope {
                encoder.clear_buffer(&r.scope_counts, 0, None);
                if let Some(sp) = scope_params(mode, &self.table, self.params.img_w, self.params.img_h) {
                    queue.write_buffer(&r.scope_uniform, 0, bytemuck::bytes_of(&sp));
                    let gx = (sp.x1 - sp.x0).div_ceil(sp.step).div_ceil(16);
                    let gy = (sp.y1 - sp.y0).div_ceil(sp.step).div_ceil(16);
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("scope count"), timestamp_writes: None });
                    pass.set_bind_group(0, &r.bind_group, &[]);
                    pass.set_bind_group(1, &r.scope_bind_group, &[]);
                    pass.set_pipeline(&r.scope_accum);
                    pass.dispatch_workgroups(gx, gy, 1);
                    pass.set_pipeline(&r.scope_peak);
                    pass.dispatch_workgroups(sp.n.div_ceil(256), 1, 1);
                }
                r.scope_counted = Some(mode);
            }
        }
        Vec::new()
    }

    fn paint(&self, _info: eframe::egui::PaintCallbackInfo, pass: &mut wgpu::RenderPass<'static>, resources: &CallbackResources) {
        let Some(r) = resources.get::<GpuResources>() else {
            return;
        };
        let bind_group = match self.slot {
            0 => &r.bind_group,
            k => match r.extra.get(k - 1).and_then(Option::as_ref) {
                Some(x) => &x.bind_group,
                None => return,
            },
        };
        pass.set_pipeline(&r.pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

impl GpuResources {
    /// A display of its own (`ViewerCallback::slot` ≥ 1): its buffers made the first time, its
    /// bind group made again over the pool when that changed, its parameters and tiles written.
    fn prepare_extra(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, cb: &ViewerCallback) {
        let k = cb.slot - 1;
        if self.extra.len() <= k {
            self.extra.resize_with(k + 1, || None);
        }
        if self.extra[k].is_none() {
            let uniform = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("viewer params (other display)"),
                size: std::mem::size_of::<Params>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let table = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("viewer tile table (other display)"),
                size: (2 * TABLE_MAX * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = viewer_bind_group(device, &self.bgl, &uniform, &table, &self.lut_view, &self.sampler, &cb.pools.1);
            self.extra[k] = Some(ExtraSlot { uniform, table, bind_group, pool_generation: cb.pools.0 });
        }
        let (bgl, lut_view, sampler) = (&self.bgl, &self.lut_view, &self.sampler);
        let Some(x) = self.extra[k].as_mut() else { return };
        if x.pool_generation != cb.pools.0 {
            x.bind_group = viewer_bind_group(device, bgl, &x.uniform, &x.table, lut_view, sampler, &cb.pools.1);
            x.pool_generation = cb.pools.0;
        }
        queue.write_buffer(&x.uniform, 0, bytemuck::bytes_of(&cb.params));
        let n = cb.table.len().min(TABLE_MAX);
        queue.write_buffer(&x.table, 0, bytemuck::cast_slice(&cb.table[..n]));
        if let Some(tb) = &cb.table_b {
            let n = tb.len().min(TABLE_MAX);
            queue.write_buffer(&x.table, (TABLE_MAX * 4) as u64, bytemuck::cast_slice(&tb[..n]));
        }
    }
}

/// The Scopes panel's plot, drawn from the counts the viewer callback made this frame.
pub struct ScopeCallback {
    pub mode: u32,
    /// The plot in framebuffer pixels: x, y, width, height.
    pub rect: [f32; 4],
}

impl CallbackTrait for ScopeCallback {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen: &ScreenDescriptor,
        _encoder: &mut wgpu::CommandEncoder,
        resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        use crate::scopes::{COLS, ROWS, VS};
        if let Some(r) = resources.get::<GpuResources>() {
            let d = DrawParams { mode: self.mode, cols: COLS as u32, rows: ROWS as u32, vs: VS as u32, n: scope_cells(self.mode), _p: [0; 3], rect: self.rect };
            queue.write_buffer(&r.draw_uniform, 0, bytemuck::bytes_of(&d));
        }
        Vec::new()
    }

    fn paint(&self, _info: eframe::egui::PaintCallbackInfo, pass: &mut wgpu::RenderPass<'static>, resources: &CallbackResources) {
        let Some(r) = resources.get::<GpuResources>() else {
            return;
        };
        // counted for another scope (the choice just changed): nothing until the next frame
        if r.scope_counted != Some(self.mode) {
            return;
        }
        pass.set_pipeline(&r.draw_pipeline);
        pass.set_bind_group(0, &r.draw_bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Offsets and size of the WGSL `Params` (uniform layout: u32 / f32 align 4, vec4 align 16,
    /// the struct rounded up to 16), read from the shader source.
    fn wgsl_layout(src: &str) -> (Vec<(String, usize)>, usize) {
        let body = src.split("struct Params {").nth(1).unwrap().split("};").next().unwrap();
        let mut fields = Vec::new();
        let mut off = 0usize;
        for line in body.lines().map(|l| l.trim()).filter(|l| !l.is_empty() && !l.starts_with("//")) {
            let (name, ty) = line.trim_end_matches(',').split_once(':').unwrap();
            let (size, align) = match ty.trim() {
                "u32" | "f32" => (4, 4),
                "vec4<f32>" => (16, 16),
                t => panic!("type {t} not handled"),
            };
            off = off.next_multiple_of(align);
            fields.push((name.trim().to_string(), off));
            off += size;
        }
        (fields, off.next_multiple_of(16))
    }

    #[test]
    fn params_match_the_shader() {
        let src = shader_source(4);
        assert!(!src.contains("__"), "placeholder left in the shader");
        let (fields, size) = wgsl_layout(&src);
        assert_eq!(size, std::mem::size_of::<Params>());
        assert_eq!(size % 16, 0);
        let rust: &[(&str, usize)] = &[
            ("img_w", std::mem::offset_of!(Params, img_w)),
            ("level", std::mem::offset_of!(Params, level)),
            ("exposure", std::mem::offset_of!(Params, exposure)),
            ("display_mode", std::mem::offset_of!(Params, display_mode)),
            ("shaper_hi", std::mem::offset_of!(Params, shaper_hi)),
            ("bg", std::mem::offset_of!(Params, bg)),
            ("gamma", std::mem::offset_of!(Params, gamma)),
            ("overlay", std::mem::offset_of!(Params, overlay)),
            ("compare", std::mem::offset_of!(Params, compare)),
            ("diff_gain", std::mem::offset_of!(Params, diff_gain)),
            ("wipe", std::mem::offset_of!(Params, wipe)),
            ("b_img_w", std::mem::offset_of!(Params, b_img_w)),
            ("b_img_h", std::mem::offset_of!(Params, b_img_h)),
            ("b_level", std::mem::offset_of!(Params, b_level)),
            ("blend", std::mem::offset_of!(Params, blend)),
            ("matte_color", std::mem::offset_of!(Params, matte_color)),
            ("matte", std::mem::offset_of!(Params, matte)),
            ("par", std::mem::offset_of!(Params, par)),
        ];
        for (name, off) in rust {
            let w = fields.iter().find(|f| f.0 == *name).unwrap_or_else(|| panic!("{name} missing from the WGSL Params"));
            assert_eq!(w.1, *off, "offset of {name}");
        }
        assert_eq!(fields.len(), 31);
    }

    /// The scope uniforms against their WGSL structs (all u32, the rect a vec4).
    #[test]
    fn scope_params_match_the_shaders() {
        let count = |src: &str, name: &str| {
            src.split(&format!("struct {name} {{")).nth(1).unwrap().split("};").next().unwrap().lines().filter(|l| l.contains(':') && !l.trim().starts_with("//")).count()
        };
        assert_eq!(count(&shader_source(4), "ScopeP") * 4, std::mem::size_of::<ScopeParams>());
        let draw = include_str!("scope_draw.wgsl");
        assert_eq!((count(draw, "DrawP") - 1) * 4 + 16, std::mem::size_of::<DrawParams>());
        assert_eq!(std::mem::offset_of!(DrawParams, rect), 32);
        // the region of the displayed tiles, cut at the image; a step past SCOPE_SAMPLES
        let t = adam_core::TILE;
        let sp = scope_params(1, &[1, 0, 2, 1], 3 * t - 10, 100).unwrap();
        assert_eq!((sp.x0, sp.x1, sp.y0, sp.y1, sp.step, sp.n), (t, 3 * t - 10, 0, 100, 1, scope_cells(1)));
        let big = scope_params(0, &[0, 0, 16, 9], 4096, 2160).unwrap();
        assert_eq!(big.step, 4);
        assert!(scope_params(0, &[0, 0, 0, 0], 100, 100).is_none());
    }

    #[test]
    fn tile_table_layout() {
        use adam_core::TileCoord;
        let tiles = [TileCoord { tx: 2, ty: 1 }, TileCoord { tx: 3, ty: 1 }, TileCoord { tx: 2, ty: 2 }, TileCoord { tx: 3, ty: 2 }];
        let slots = [[10, adam_engine::NONE], [11, 12], [13, adam_engine::NONE], [14, adam_engine::NONE]];
        let t = tile_table(&tiles, &slots);
        assert_eq!(&t[..4], &[2, 1, 2, 2]);
        assert_eq!(t.len(), 4 + 2 * 4);
        assert_eq!(&t[4..8], &[10, adam_engine::NONE, 11, 12]);
        assert_eq!(tile_table(&[], &[]), vec![0, 0, 0, 0]);
        // B's table starts right after A's largest one
        assert!(t.len() <= TABLE_MAX);
    }
}
