//! The network on the graphics card: one dispatch per layer (`net.wgsl`), every buffer made once
//! for a tile size, the whole pass recorded once and replayed on each tile.

use crate::{Inputs, Net};
use std::future::Future;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    u: [u32; 16],
    f: [f32; 4],
    wb: [f32; 4],
    pat: [[u32; 4]; 9],
    _pad: [u32; 4],
}
const STRIDE: u64 = 256;
const _: () = assert!(std::mem::size_of::<Params>() == STRIDE as usize);

const UP: u32 = 1;
const GATED: u32 = 2;
const RELU: u32 = 4;
const RESIDUAL: u32 = 8;
const SKIP: u32 = 16;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kernel {
    Conv,
    Dw,
    Ln,
    Noise,
    Pack,
    Shuffle,
}

struct Step {
    kernel: Kernel,
    a: usize,
    b: Option<usize>,
    out: usize,
    params: Params,
    groups: [u32; 2],
}

/// The network's pipelines and buffers on one device, for tiles of one size.
pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    side: usize,
    mosaic: wgpu::Buffer,
    result: wgpu::Buffer,
    readback: wgpu::Buffer,
    pipelines: Vec<(Kernel, wgpu::ComputePipeline)>,
    groups: Vec<(Kernel, wgpu::BindGroup, u32, [u32; 2])>,
}

/// Waits for a future of the device (error scopes): the device is polled until it is ready.
fn wait<F: Future>(device: &wgpu::Device, f: F) -> F::Output {
    let mut f = std::pin::pin!(f);
    let waker = std::task::Waker::noop();
    let mut cx = std::task::Context::from_waker(waker);
    loop {
        if let std::task::Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    }
}

impl Gpu {
    /// The network's buffers and pipelines on `device`, for tiles of `side` photosites (a
    /// multiple of 6, and of 4 once packed); None when the card refuses them (memory, limits). About 0.75 GB at the
    /// app's tile size for the X-Trans network, 1.5 GB for the Bayer one.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, net: &Net, side: usize, inputs: Inputs) -> Option<Gpu> {
        assert!(side.is_multiple_of(6) && (side / net.pack).is_multiple_of(4), "tile side");
        // the refinement as trained for nights 3 and 4: one middle convolution
        if net.refine_depth != 1 {
            return None;
        }
        // the biggest buffer: the refinement's, the tail's, or a block's doubled channels at the
        // first level
        let l1 = side / net.pack;
        let biggest = ((net.refine.max(3 * net.pack * net.pack) * side * side).max(2 * net.widths[0] * l1 * l1) * 4) as u64;
        if biggest > device.limits().max_storage_buffer_binding_size as u64 {
            return None;
        }
        let oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let invalid = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let made = Self::make(device, queue, net, side, inputs);
        let invalid = wait(device, invalid.pop());
        let oom = wait(device, oom.pop());
        if invalid.is_some() || oom.is_some() {
            return None;
        }
        Some(made)
    }

    /// [`Gpu::new`] on the biggest of [`crate::SIDES`] the card takes.
    pub fn fitting(device: &wgpu::Device, queue: &wgpu::Queue, net: &Net, inputs: Inputs) -> Option<Gpu> {
        crate::SIDES.iter().find_map(|&side| Gpu::new(device, queue, net, side, inputs))
    }

    /// The side of the tiles this pass runs (margins included).
    pub fn side(&self) -> usize {
        self.side
    }

    fn make(device: &wgpu::Device, queue: &wgpu::Queue, net: &Net, side: usize, inputs: Inputs) -> Gpu {
        let k = net.pack;
        let [c1, c2, c3] = net.widths;
        let (l1, l2, l3) = (side / k, side / k / 2, side / k / 4);
        let full = side * side;
        // the buffers, by index; their sizes in floats
        let mut sizes: Vec<usize> = Vec::new();
        let mut buf = |n: usize| {
            sizes.push(n.max(1));
            sizes.len() - 1
        };
        let weights = buf(net.weights.len());
        let mos = buf(full);
        let sig = buf(full);
        let pk = buf((5 * k * k + 1) * l1 * l1);
        let lvl = |buf: &mut dyn FnMut(usize) -> usize, c: usize, s: usize| -> [usize; 5] { [buf(c * s * s), buf(c * s * s), buf(c * s * s), buf(2 * c * s * s), buf(2 * c * s * s)] };
        // per level: the encoder's output (kept for the skip), then temporaries T, N, Y, Y2
        let e1 = lvl(&mut buf, c1, l1);
        let e2 = lvl(&mut buf, c2, l2);
        let e3 = lvl(&mut buf, c3, l3);
        let d2 = buf(c2 * l2 * l2);
        let d1 = buf(c1 * l1 * l1);
        let r0 = buf(5 * full);
        let ra = buf(net.refine * full);
        let rb = buf(net.refine * full);
        let out = buf(3 * full);
        let dummy = buf(4);
        let mut steps: Vec<Step> = Vec::new();
        let base = |kernel, a, b, out| Step { kernel, a, b, out, params: Params { u: [0; 16], f: [inputs.a, inputs.b, inputs.strength, inputs.grain], wb: [inputs.wb[0], inputs.wb[1], inputs.wb[2], 0.0], pat: std::array::from_fn(|i| std::array::from_fn(|j| net.pattern[i * 4 + j] as u32)), _pad: [0; 4] }, groups: [0, 1] };
        let per = |n: usize| n.div_ceil(64) as u32;
        // u: cin, cout, h, w, ih, iw, k, stride, pad, flags, w_off, b_off, s_off, side, pack
        #[allow(clippy::too_many_arguments)]
        let conv = |steps: &mut Vec<Step>, name: &str, a: usize, b: Option<usize>, out: usize, cin: usize, (ih, iw): (usize, usize), kk: usize, stride: usize, pad: usize, flags: u32, scale: Option<&str>| {
            let (wo, _) = net.tensor(&format!("{name}.weight"));
            let (bo, cout) = net.tensor(&format!("{name}.bias"));
            let (lh, lw) = if flags & UP != 0 { (2 * ih, 2 * iw) } else { (ih, iw) };
            let (h, w) = ((lh + 2 * pad - kk) / stride + 1, (lw + 2 * pad - kk) / stride + 1);
            let so = scale.map_or(0, |s| net.tensor(s).0);
            let mut s = base(Kernel::Conv, a, b, out);
            s.params.u = [cin as u32, cout as u32, h as u32, w as u32, ih as u32, iw as u32, kk as u32, stride as u32, pad as u32, flags, wo as u32, bo as u32, so as u32, side as u32, k as u32, 0];
            s.groups = [per(h * w), cout.div_ceil(4) as u32];
            steps.push(s);
        };
        let block = |steps: &mut Vec<Step>, name: &str, x: usize, [t, nn, y, y2]: [usize; 4], c: usize, s: usize| {
            let n = s * s;
            let ln = |steps: &mut Vec<Step>, nm: &str, a: usize, o: usize| {
                let mut st = base(Kernel::Ln, a, None, o);
                st.params.u = [c as u32, c as u32, s as u32, s as u32, 0, 0, 0, 0, 0, 0, net.tensor(&format!("{name}.{nm}.w")).0 as u32, net.tensor(&format!("{name}.{nm}.b")).0 as u32, 0, side as u32, k as u32, 0];
                st.groups = [per(n), 1];
                steps.push(st);
            };
            ln(steps, "n1", x, nn);
            conv(steps, &format!("{name}.p1"), nn, None, y, c, (s, s), 1, 1, 0, 0, None);
            let mut st = base(Kernel::Dw, y, None, y2);
            st.params.u = [2 * c as u32, 2 * c as u32, s as u32, s as u32, 0, 0, 3, 1, 1, 0, net.tensor(&format!("{name}.dw.weight")).0 as u32, net.tensor(&format!("{name}.dw.bias")).0 as u32, 0, side as u32, k as u32, 0];
            st.groups = [per(n), 2 * c as u32];
            steps.push(st);
            conv(steps, &format!("{name}.p2"), y2, Some(x), t, c, (s, s), 1, 1, 0, GATED | RESIDUAL, Some(&format!("{name}.beta")));
            ln(steps, "n2", t, nn);
            conv(steps, &format!("{name}.f1"), nn, None, y, c, (s, s), 1, 1, 0, 0, None);
            conv(steps, &format!("{name}.f2"), y, Some(t), x, c, (s, s), 1, 1, 0, GATED | RESIDUAL, Some(&format!("{name}.gamma")));
        };
        let blocks = |steps: &mut Vec<Step>, name: &str, n: usize, x: usize, tmp: [usize; 4], c: usize, s: usize| {
            for i in 0..n {
                block(steps, &format!("{name}.{i}"), x, tmp, c, s);
            }
        };
        let tmp = |l: [usize; 5]| [l[1], l[2], l[3], l[4]];
        // the input
        let mut st = base(Kernel::Noise, mos, None, sig);
        st.params.u[13] = side as u32;
        st.params.u[14] = k as u32;
        st.groups = [per(full), 1];
        steps.push(st);
        let mut st = base(Kernel::Pack, mos, None, pk);
        st.params.u[13] = side as u32;
        st.params.u[14] = k as u32;
        st.groups = [per(full), 1];
        steps.push(st);
        // the U-Net
        conv(&mut steps, "head", pk, None, e1[0], 5 * k * k + 1, (l1, l1), 3, 1, 1, 0, None);
        blocks(&mut steps, "e1", net.enc[0], e1[0], tmp(e1), c1, l1);
        conv(&mut steps, "d1", e1[0], None, e2[0], c1, (l1, l1), 2, 2, 0, 0, None);
        blocks(&mut steps, "e2", net.enc[1], e2[0], tmp(e2), c2, l2);
        conv(&mut steps, "d2", e2[0], None, e3[0], c2, (l2, l2), 2, 2, 0, 0, None);
        blocks(&mut steps, "mid", net.mid, e3[0], tmp(e3), c3, l3);
        conv(&mut steps, "u2", e3[0], Some(e2[0]), d2, c3, (l3, l3), 3, 1, 1, UP | SKIP, None);
        blocks(&mut steps, "x2", net.enc[1], d2, tmp(e2), c2, l2);
        conv(&mut steps, "u1", d2, Some(e1[0]), d1, c2, (l2, l2), 3, 1, 1, UP | SKIP, None);
        blocks(&mut steps, "x1", net.enc[0], d1, tmp(e1), c1, l1);
        // the tail into e1's Y (3 k^2 <= 2 c1 channels), then full resolution
        assert!(3 * k * k <= 2 * c1);
        conv(&mut steps, "tail", d1, None, e1[3], c1, (l1, l1), 3, 1, 1, 0, None);
        let mut st = base(Kernel::Shuffle, e1[3], Some(sig), r0);
        st.params.u[13] = side as u32;
        st.params.u[14] = k as u32;
        st.groups = [per(full), 1];
        steps.push(st);
        conv(&mut steps, "r1", r0, None, ra, 5, (side, side), 3, 1, 1, RELU, None);
        conv(&mut steps, "r2", ra, None, rb, net.refine, (side, side), 3, 1, 1, RELU, None);
        conv(&mut steps, "r3", rb, Some(r0), out, net.refine, (side, side), 3, 1, 1, SKIP, None);

        // the buffers
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let bufs: Vec<wgpu::Buffer> = sizes.iter().enumerate().map(|(i, &n)| device.create_buffer(&wgpu::BufferDescriptor { label: Some(&format!("gear-learnt {i}")), size: (n * 4) as u64, usage, mapped_at_creation: false })).collect();
        queue.write_buffer(&bufs[weights], 0, bytemuck::cast_slice(&net.weights));
        let params: Vec<Params> = steps.iter().map(|s| s.params).collect();
        let pbuf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("gear-learnt params"), size: STRIDE * params.len() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        queue.write_buffer(&pbuf, 0, bytemuck::cast_slice(&params));
        let storage = |b: u32, ro: bool| wgpu::BindGroupLayoutEntry { binding: b, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: ro }, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gear-learnt"),
            entries: &[
                storage(0, true),
                storage(1, true),
                storage(2, true),
                storage(3, false),
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(STRIDE) }, count: None },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("gear-learnt"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("gear-learnt"), source: wgpu::ShaderSource::Wgsl(include_str!("net.wgsl").into()) });
        let pipelines: Vec<(Kernel, wgpu::ComputePipeline)> = [(Kernel::Conv, "conv"), (Kernel::Dw, "dw"), (Kernel::Ln, "ln"), (Kernel::Noise, "noise"), (Kernel::Pack, "pack"), (Kernel::Shuffle, "shuffle")]
            .into_iter()
            .map(|(kd, entry)| (kd, device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(entry), layout: Some(&pl), module: &module, entry_point: Some(entry), compilation_options: Default::default(), cache: None })))
            .collect();
        let groups = steps
            .iter()
            .enumerate()
            .map(|(i, s)| {
                assert!(s.a != s.out && s.b != Some(s.out), "a layer reads what it writes");
                let entry = |b: u32, i: usize| wgpu::BindGroupEntry { binding: b, resource: bufs[i].as_entire_binding() };
                let g = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &layout,
                    entries: &[
                        entry(0, weights),
                        entry(1, s.a),
                        entry(2, s.b.unwrap_or(dummy)),
                        entry(3, s.out),
                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &pbuf, offset: 0, size: wgpu::BufferSize::new(STRIDE) }) },
                    ],
                });
                (s.kernel, g, (i as u64 * STRIDE) as u32, s.groups)
            })
            .collect();
        let readback = device.create_buffer(&wgpu::BufferDescriptor { label: Some("gear-learnt readback"), size: (3 * full * 4) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let (mosaic, result) = (bufs[mos].clone(), bufs[out].clone());
        Gpu { device: device.clone(), queue: queue.clone(), side, mosaic, result, readback, pipelines, groups }
    }

    /// One tile through the network (`side × side`, its (0, 0) on the network's pattern): 3
    /// planes, balanced, square-root domain. None when the card fails.
    pub fn tile(&self, mosaic: &[f32]) -> Option<Vec<f32>> {
        assert_eq!(mosaic.len(), self.side * self.side, "tile");
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        self.queue.write_buffer(&self.mosaic, 0, bytemuck::cast_slice(mosaic));
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("gear-learnt") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("gear-learnt"), timestamp_writes: None });
            for (kd, g, off, n) in &self.groups {
                let pipe = &self.pipelines.iter().find(|(k, _)| k == kd).unwrap().1;
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, g, &[*off]);
                pass.dispatch_workgroups(n[0], n[1], 1);
            }
        }
        let bytes = (3 * self.side * self.side * 4) as u64;
        enc.copy_buffer_to_buffer(&self.result, 0, &self.readback, 0, bytes);
        self.queue.submit([enc.finish()]);
        let state = Arc::new(AtomicU8::new(0));
        let s = state.clone();
        self.readback.slice(..).map_async(wgpu::MapMode::Read, move |r| s.store(if r.is_ok() { 1 } else { 2 }, Ordering::Release));
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let failed = wait(&self.device, scope.pop()).is_some();
        if state.load(Ordering::Acquire) != 1 || failed {
            if state.load(Ordering::Acquire) == 1 {
                self.readback.unmap();
            }
            return None;
        }
        let out = {
            let view = self.readback.slice(..).get_mapped_range().ok()?;
            bytemuck::cast_slice::<u8, f32>(&view).to_vec()
        };
        self.readback.unmap();
        Some(out)
    }
}
