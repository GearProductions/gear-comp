//! Instances of a plug-in and their render, in the host process (`gear-comp-ofx-host --serve`).
//!
//! A plug-in is loaded (Load, Describe) once, described once per context an instance needs
//! (DescribeInContext), then each instance is made from that context's descriptor
//! (CreateInstance) and rendered frame by frame: parameter values set (InstanceChanged for the
//! ones the application changed), clip preferences, region of definition, regions of interest,
//! IsIdentity, then BeginSequenceRender, Render and EndSequenceRender on the whole frame.
//!
//! Images are 32-bit float, RGBA (or alpha for a clip that asks for it), premultiplied, rows
//! bottom to top (OpenFX's origin is the bottom left), every clip in the node's format at the
//! render scale. Their pixels are those of the application's working space (scene-linear
//! ACEScg in Gear Comp), as they are: no colour conversion on the way.

use crate::ffi::*;
use crate::host::{action, action_io, ok, Anim, Clip, Effect, ImageBuf, PVal, Param};
use crate::props::{PropSet, Values};
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::sync::{Mutex, MutexGuard};

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// One plug-in of the loaded binary: its entry point, its descriptors once described.
pub struct PluginRt {
    pub entry: OfxPluginEntryPoint,
    pub id: String,
    file_path: String,
    loaded: bool,
    base: Option<Box<Effect>>,
    contexts: HashMap<String, Box<Effect>>,
}

impl PluginRt {
    pub fn new(entry: OfxPluginEntryPoint, id: &str, file_path: &str) -> PluginRt {
        PluginRt { entry, id: id.to_string(), file_path: file_path.to_string(), loaded: false, base: None, contexts: HashMap::new() }
    }

    /// The descriptor of context `ctx` (full name), the plug-in loaded and described first.
    ///
    /// # Safety
    /// Runs the plug-in's code.
    pub unsafe fn context(&mut self, ctx: &str) -> Result<&Effect, String> {
        if !self.loaded {
            ok("Load", action(self.entry, kOfxActionLoad, std::ptr::null(), None))?;
            self.loaded = true;
        }
        if self.base.is_none() {
            let base = Effect::new(crate::host::descriptor_props(&self.file_path));
            ok("Describe", action(self.entry, kOfxActionDescribe, base.handle(), None))?;
            self.base = Some(base);
        }
        if !self.contexts.contains_key(ctx) {
            let supported = self.base.as_ref().map(|b| b.props.get_strs(kOfxImageEffectPropSupportedContexts)).unwrap_or_default();
            if !supported.iter().any(|s| s == ctx) {
                return Err(format!("the plug-in has no {} context", crate::host::short(ctx, "OfxImageEffectContext")));
            }
            let d = Effect::new(self.base.as_ref().map(|b| b.props.duplicate()).unwrap_or_default());
            let args = PropSet::new();
            args.define_str(kOfxImageEffectPropContext, &[ctx]);
            ok("DescribeInContext", action(self.entry, kOfxImageEffectActionDescribeInContext, d.handle(), Some(&args)))?;
            self.contexts.insert(ctx.to_string(), d);
        }
        Ok(&self.contexts[ctx])
    }
}

/// The project an instance is made in.
#[derive(Clone, Copy, Debug)]
pub struct Setup {
    /// The node's format at full resolution (canonical coordinates, pixel aspect 1).
    pub project: (f64, f64),
    pub fps: f64,
    /// The first and last frames.
    pub range: (f64, f64),
}

/// A frame to render.
pub struct Frame {
    pub time: f64,
    /// 1 at full resolution, 1/2, 1/4… for the reduced levels.
    pub scale: f64,
    /// The node's format at full resolution.
    pub full: (u32, u32),
    /// The images' size at this scale.
    pub size: (u32, u32),
    /// Per input clip (the instance's `inputs`): its RGBA image (`size`), None when not
    /// connected.
    pub inputs: Vec<Option<*mut f32>>,
    /// The RGBA output (`size`).
    pub output: *mut f32,
}

/// What a render did.
#[derive(Debug, Default)]
pub struct Rendered {
    /// The input clip the output is a copy of (IsIdentity), if any.
    pub identity: Option<String>,
    /// The plug-in's messages during the frame.
    pub messages: Vec<String>,
}

/// A parameter value from the application.
#[derive(Clone, Debug)]
pub struct ParamSet {
    pub name: String,
    pub value: PVal,
    pub anim: Option<Anim>,
}

/// An instance of a plug-in.
pub struct Instance {
    entry: OfxPluginEntryPoint,
    pub effect: Box<Effect>,
    /// Its context (full name).
    pub context: String,
    /// Its input clips, in the order the plug-in defined them (the node's inputs).
    pub inputs: Vec<String>,
    setup: Setup,
    /// Clip preferences to ask again (created, a parameter or a connection changed).
    prefs_due: bool,
    connected: Vec<bool>,
}

/// The components a clip is given in by default: RGBA unless it accepts alpha only.
fn default_components(clip: &Clip) -> &'static str {
    let s = clip.props.get_strs(kOfxImageEffectPropSupportedComponents);
    if s.is_empty() || s.iter().any(|c| c == kOfxImageComponentRGBA) || !s.iter().any(|c| c == kOfxImageComponentAlpha) {
        kOfxImageComponentRGBA
    } else {
        kOfxImageComponentAlpha
    }
}

fn rect_of(v: Option<Values>, default: OfxRectD) -> OfxRectD {
    match v {
        Some(Values::Double(d)) if d.len() >= 4 => OfxRectD { x1: d[0], y1: d[1], x2: d[2], y2: d[3] },
        Some(Values::Int(d)) if d.len() >= 4 => OfxRectD { x1: d[0] as f64, y1: d[1] as f64, x2: d[2] as f64, y2: d[3] as f64 },
        _ => default,
    }
}

impl Instance {
    /// Makes an instance in context `ctx` (full name) and runs CreateInstance.
    ///
    /// # Safety
    /// Runs the plug-in's code.
    pub unsafe fn create(plugin: &mut PluginRt, ctx: &str, setup: Setup) -> Result<Instance, String> {
        let entry = plugin.entry;
        let d = plugin.context(ctx)?;
        let props = d.props.duplicate();
        props.define_str(kOfxPropType, &[kOfxTypeImageEffectInstance]);
        props.define_str(kOfxImageEffectPropContext, &[ctx]);
        props.define_ptr(kOfxPropInstanceData, &[0]);
        props.define_double(kOfxImageEffectPropProjectSize, &[setup.project.0, setup.project.1]);
        props.define_double(kOfxImageEffectPropProjectOffset, &[0.0, 0.0]);
        props.define_double(kOfxImageEffectPropProjectExtent, &[setup.project.0, setup.project.1]);
        props.define_double(kOfxImageEffectPropProjectPixelAspectRatio, &[1.0]);
        props.define_double(kOfxImageEffectInstancePropEffectDuration, &[(setup.range.1 - setup.range.0 + 1.0).max(1.0)]);
        props.define_double(kOfxImageEffectPropFrameRate, &[setup.fps]);
        props.define_int(kOfxPropIsInteractive, &[1]);
        let effect = Effect::new(props);
        // clips: the context descriptor's, with their instance properties
        let mut inputs = Vec::new();
        {
            let src = lock(&d.clips);
            let mut dst = lock(&effect.clips);
            for c in src.iter() {
                let p = c.props.duplicate();
                p.define_int(kOfxImageClipPropConnected, &[(c.name == kOfxImageEffectOutputClipName) as i32]);
                p.define_str(kOfxImageClipPropUnmappedComponents, &[kOfxImageComponentRGBA]);
                p.define_str(kOfxImageClipPropUnmappedPixelDepth, &[kOfxBitDepthFloat]);
                p.define_str(kOfxImageEffectPropComponents, &[default_components(c)]);
                p.define_str(kOfxImageEffectPropPixelDepth, &[kOfxBitDepthFloat]);
                p.define_str(kOfxImageEffectPropPreMultiplication, &[kOfxImagePreMultiplied]);
                p.define_double(kOfxImagePropPixelAspectRatio, &[1.0]);
                p.define_double(kOfxImageEffectPropFrameRate, &[setup.fps]);
                p.define_double(kOfxImageEffectPropUnmappedFrameRate, &[setup.fps]);
                p.define_double(kOfxImageEffectPropFrameRange, &[setup.range.0, setup.range.1]);
                p.define_double(kOfxImageEffectPropUnmappedFrameRange, &[setup.range.0, setup.range.1]);
                p.define_str(kOfxImageClipPropFieldOrder, &[kOfxImageFieldNone]);
                p.define_int(kOfxImageClipPropContinuousSamples, &[0]);
                let clip = Clip::new(&c.name, p);
                lock(&clip.rt).components = default_components(c).to_string();
                if c.name != kOfxImageEffectOutputClipName {
                    inputs.push(c.name.clone());
                }
                dst.push(clip);
            }
        }
        // parameters: the descriptor's, at their defaults
        {
            let src = lock(&d.params.params);
            let mut dst = lock(&effect.params.params);
            for p in src.iter() {
                let props = p.props.duplicate();
                props.define_str(kOfxPropType, &[kOfxTypeParameterInstance]);
                dst.push(Param::new(&p.name, &p.kind, props));
            }
        }
        for (k, v) in d.params.props.all() {
            effect.params.props.define(&k, v);
        }
        lock(&effect.rt).range = setup.range;
        ok("CreateInstance", action(entry, kOfxActionCreateInstance, effect.handle(), None))?;
        let n = inputs.len();
        Ok(Instance { entry, effect, context: ctx.to_string(), inputs, setup, prefs_due: true, connected: vec![false; n] })
    }

    fn handle(&self) -> *const c_void {
        self.effect.handle()
    }

    /// InstanceChanged for each of `changes` ((type, name)), between Begin and End.
    unsafe fn instance_changed(&self, changes: &[(&str, String)], time: f64, scale: f64) {
        if changes.is_empty() {
            return;
        }
        let args = PropSet::new();
        args.define_str(kOfxPropChangeReason, &[kOfxChangeUserEdited]);
        let _ = action(self.entry, kOfxActionBeginInstanceChanged, self.handle(), Some(&args));
        for (kind, name) in changes {
            let a = PropSet::new();
            a.define_str(kOfxPropType, &[kind]);
            a.define_str(kOfxPropName, &[name]);
            a.define_str(kOfxPropChangeReason, &[kOfxChangeUserEdited]);
            a.define_double(kOfxPropTime, &[time]);
            a.define_double(kOfxImageEffectPropRenderScale, &[scale, scale]);
            let s = action(self.entry, kOfxActionInstanceChanged, self.handle(), Some(&a));
            if !matches!(s, kOfxStatOK | kOfxStatReplyDefault) {
                eprintln!("InstanceChanged {name}: {}", status_name(s));
            }
        }
        let _ = action(self.entry, kOfxActionEndInstanceChanged, self.handle(), Some(&args));
    }

    /// Sets the parameter values the application sent. A value different from the one it sent
    /// before replaces the parameter's (InstanceChanged then tells the plug-in); the same value
    /// leaves what the plug-in may have set meanwhile. Unknown names are ignored.
    ///
    /// # Safety
    /// Runs the plug-in's code (InstanceChanged).
    pub unsafe fn set_params(&mut self, values: &[ParamSet], time: f64, scale: f64) {
        let mut changed = Vec::new();
        for v in values {
            let Some(p) = self.effect.param(&v.name) else { continue };
            let p = &*p;
            let Some((dim, _)) = crate::host::param_shape(&p.kind) else { continue };
            let value = match (&v.value, crate::host::value_kind(&p.kind)) {
                (PVal::Num(n), Some(1 | 2)) => {
                    let mut n = n.clone();
                    n.resize(dim, n.last().copied().unwrap_or(0.0));
                    PVal::Num(n)
                }
                (PVal::Str(s), Some(3)) => PVal::Str(s.clone()),
                _ => continue,
            };
            let mut pv = lock(&p.val);
            if pv.sent.as_ref() != Some(&value) {
                if pv.sent.is_some() {
                    changed.push((kOfxTypeParameter, v.name.clone()));
                }
                pv.cur = value.clone();
                pv.sent = Some(value);
            }
            pv.anim = v.anim.clone();
        }
        if !changed.is_empty() {
            self.instance_changed(&changed, time, scale);
            self.prefs_due = true;
        }
    }

    /// GetClipPreferences: the components each clip is given in. Only float images are made:
    /// a plug-in asking for another depth fails.
    unsafe fn clip_preferences(&mut self) -> Result<(), String> {
        let out = PropSet::new();
        let clips: Vec<*const Clip> = lock(&self.effect.clips).iter().map(|c| &**c as *const Clip).collect();
        for &c in &clips {
            let c = &*c;
            out.define_str(&format!("{kOfxImageClipPropComponentsPrefix}{}", c.name), &[default_components(c)]);
            out.define_str(&format!("{kOfxImageClipPropDepthPrefix}{}", c.name), &[kOfxBitDepthFloat]);
            out.define_double(&format!("{kOfxImageClipPropPARPrefix}{}", c.name), &[1.0]);
        }
        out.define_double(kOfxImageEffectPropFrameRate, &[self.setup.fps]);
        out.define_str(kOfxImageClipPropFieldOrder, &[kOfxImageFieldNone]);
        out.define_str(kOfxImageEffectPropPreMultiplication, &[kOfxImagePreMultiplied]);
        out.define_int(kOfxImageClipPropContinuousSamples, &[0]);
        out.define_int(kOfxImageEffectFrameVarying, &[0]);
        ok("GetClipPreferences", action_io(self.entry, kOfxImageEffectActionGetClipPreferences, self.handle(), None, Some(&out)))?;
        for &c in &clips {
            let c = &*c;
            let depth = out.get_str(&format!("{kOfxImageClipPropDepthPrefix}{}", c.name)).unwrap_or_default();
            if !depth.is_empty() && depth != kOfxBitDepthFloat && depth != kOfxBitDepthNone {
                return Err(format!(
                    "clip {} asks for {} images: Gear Comp gives 32-bit float images only",
                    c.name,
                    crate::host::short(&depth, "OfxBitDepth")
                ));
            }
            let comp = out.get_str(&format!("{kOfxImageClipPropComponentsPrefix}{}", c.name)).unwrap_or_default();
            let comp = if comp == kOfxImageComponentAlpha { kOfxImageComponentAlpha } else { kOfxImageComponentRGBA };
            c.props.define_str(kOfxImageEffectPropComponents, &[comp]);
            lock(&c.rt).components = comp.to_string();
        }
        self.prefs_due = false;
        Ok(())
    }

    /// Renders frame `f` into `f.output`.
    ///
    /// # Safety
    /// Runs the plug-in's code; the frame's pointers must be valid for `f.size` RGBA floats.
    pub unsafe fn render(&mut self, f: &Frame) -> Result<Rendered, String> {
        let (lw, lh) = f.size;
        let n_px = lw as usize * lh as usize;
        let full = OfxRectD { x1: 0.0, y1: 0.0, x2: f.full.0 as f64, y2: f.full.1 as f64 };
        {
            let mut rt = lock(&self.effect.rt);
            rt.time = f.time;
            rt.scale = f.scale;
            rt.messages.clear();
        }
        // connections: InstanceChanged for those that changed
        let mut changes = Vec::new();
        for (i, name) in self.inputs.iter().enumerate() {
            let on = f.inputs.get(i).copied().flatten().is_some();
            if self.connected[i] != on {
                self.connected[i] = on;
                if let Some(c) = self.effect.clip(name) {
                    (*c).props.define_int(kOfxImageClipPropConnected, &[on as i32]);
                }
                changes.push((kOfxTypeClip, name.clone()));
            }
        }
        if !changes.is_empty() {
            self.instance_changed(&changes, f.time, f.scale);
            self.prefs_due = true;
        }
        if self.prefs_due {
            self.clip_preferences()?;
        }
        // the clips' images: alpha clips get their own buffer (the RGBA input's alpha)
        let mut alpha_bufs: Vec<Vec<f32>> = Vec::new();
        for (i, name) in self.inputs.iter().enumerate() {
            let Some(c) = self.effect.clip(name) else { continue };
            let c = &*c;
            let mut rt = lock(&c.rt);
            rt.connected = self.connected[i];
            rt.time = f.time;
            rt.scale = f.scale;
            rt.rod = if rt.connected { full } else { OfxRectD::default() };
            rt.image = match f.inputs.get(i).copied().flatten() {
                Some(rgba) if rt.components == kOfxImageComponentAlpha => {
                    let src = std::slice::from_raw_parts(rgba, n_px * 4);
                    let mut a: Vec<f32> = Vec::with_capacity(n_px);
                    a.extend(src.as_chunks::<4>().0.iter().map(|p| p[3]));
                    let ptr = a.as_mut_ptr();
                    alpha_bufs.push(a);
                    Some(ImageBuf { data: ptr, width: lw, height: lh, comps: 1 })
                }
                Some(rgba) => Some(ImageBuf { data: rgba, width: lw, height: lh, comps: 4 }),
                None => None,
            };
        }
        let out_clip = self.effect.clip(kOfxImageEffectOutputClipName).ok_or("the plug-in defined no Output clip")?;
        let out_clip = &*out_clip;
        let out_alpha = lock(&out_clip.rt).components == kOfxImageComponentAlpha;
        let mut out_alpha_buf: Vec<f32> = if out_alpha { vec![0.0; n_px] } else { Vec::new() };
        {
            let mut rt = lock(&out_clip.rt);
            rt.connected = true;
            rt.time = f.time;
            rt.scale = f.scale;
            rt.rod = full;
            rt.image = Some(if out_alpha {
                ImageBuf { data: out_alpha_buf.as_mut_ptr(), width: lw, height: lh, comps: 1 }
            } else {
                ImageBuf { data: f.output, width: lw, height: lh, comps: 4 }
            });
        }
        let r = self.render_actions(f, full);
        // the clips' images end with the frame
        for c in lock(&self.effect.clips).iter() {
            lock(&c.rt).image = None;
        }
        let left = crate::host::drop_unreleased_images();
        if left > 0 {
            eprintln!("{} image(s) not released by the plug-in", left);
        }
        drop(alpha_bufs);
        let mut done = r?;
        if out_alpha && done.identity.is_none() {
            let out = std::slice::from_raw_parts_mut(f.output, n_px * 4);
            for (o, a) in out.as_chunks_mut::<4>().0.iter_mut().zip(&out_alpha_buf) {
                o.copy_from_slice(&[*a, *a, *a, *a]);
            }
        }
        done.messages = std::mem::take(&mut lock(&self.effect.rt).messages);
        Ok(done)
    }

    unsafe fn render_actions(&mut self, f: &Frame, full: OfxRectD) -> Result<Rendered, String> {
        let (lw, lh) = f.size;
        let s = f.scale;
        // region of definition
        let rod = {
            let a = PropSet::new();
            a.define_double(kOfxPropTime, &[f.time]);
            a.define_double(kOfxImageEffectPropRenderScale, &[s, s]);
            let o = PropSet::new();
            o.define_double(kOfxImageEffectPropRegionOfDefinition, &[full.x1, full.y1, full.x2, full.y2]);
            let st = action_io(self.entry, kOfxImageEffectActionGetRegionOfDefinition, self.handle(), Some(&a), Some(&o));
            match st {
                kOfxStatOK => rect_of(o.get(kOfxImageEffectPropRegionOfDefinition), full),
                kOfxStatReplyDefault => full,
                st => return ok("GetRegionOfDefinition", st).map(|_| Rendered::default()),
            }
        };
        // the render window: the region of definition in pixels, within the frame
        let win = [
            ((rod.x1 * s).floor() as i64).clamp(0, lw as i64) as i32,
            ((rod.y1 * s).floor() as i64).clamp(0, lh as i64) as i32,
            ((rod.x2 * s).ceil() as i64).clamp(0, lw as i64) as i32,
            ((rod.y2 * s).ceil() as i64).clamp(0, lh as i64) as i32,
        ];
        let n_px = lw as usize * lh as usize;
        let out = std::slice::from_raw_parts_mut(f.output, n_px * 4);
        if win[0] >= win[2] || win[1] >= win[3] {
            out.fill(0.0);
            return Ok(Rendered::default());
        }
        // regions of interest: asked as the specification wants, the whole inputs given anyway
        {
            let a = PropSet::new();
            a.define_double(kOfxPropTime, &[f.time]);
            a.define_double(kOfxImageEffectPropRenderScale, &[s, s]);
            a.define_double(kOfxImageEffectPropRegionOfInterest, &[rod.x1, rod.y1, rod.x2, rod.y2]);
            let o = PropSet::new();
            for name in &self.inputs {
                o.define_double(&format!("{kOfxImageClipPropRoIPrefix}{name}"), &[rod.x1, rod.y1, rod.x2, rod.y2]);
            }
            let st = action_io(self.entry, kOfxImageEffectActionGetRegionsOfInterest, self.handle(), Some(&a), Some(&o));
            if !matches!(st, kOfxStatOK | kOfxStatReplyDefault) {
                ok("GetRegionsOfInterest", st)?;
            }
        }
        // identity: the output is one of the inputs
        {
            let a = PropSet::new();
            a.define_double(kOfxPropTime, &[f.time]);
            a.define_str(kOfxImageEffectPropFieldToRender, &[kOfxImageFieldNone]);
            a.define_int(kOfxImageEffectPropRenderWindow, &win);
            a.define_double(kOfxImageEffectPropRenderScale, &[s, s]);
            let o = PropSet::new();
            o.define_str(kOfxPropName, &[""]);
            o.define_double(kOfxPropTime, &[f.time]);
            let st = action_io(self.entry, kOfxImageEffectActionIsIdentity, self.handle(), Some(&a), Some(&o));
            if st == kOfxStatOK {
                let name = o.get_str(kOfxPropName).unwrap_or_default();
                let at = match o.get(kOfxPropTime) {
                    Some(Values::Double(d)) => d.first().copied().unwrap_or(f.time),
                    _ => f.time,
                };
                if let Some(i) = self.inputs.iter().position(|n| *n == name) {
                    if (at - f.time).abs() < 1e-3 {
                        match f.inputs.get(i).copied().flatten() {
                            Some(src) => out.copy_from_slice(std::slice::from_raw_parts(src, n_px * 4)),
                            None => out.fill(0.0),
                        }
                        return Ok(Rendered { identity: Some(name), messages: Vec::new() });
                    }
                }
            } else if st != kOfxStatReplyDefault {
                ok("IsIdentity", st)?;
            }
        }
        // what the window leaves out is transparent black
        if win != [0, 0, lw as i32, lh as i32] {
            out.fill(0.0);
        }
        let seq = PropSet::new();
        seq.define_double(kOfxImageEffectPropFrameRange, &[f.time, f.time]);
        seq.define_double(kOfxImageEffectPropFrameStep, &[1.0]);
        seq.define_int(kOfxPropIsInteractive, &[1]);
        seq.define_double(kOfxImageEffectPropRenderScale, &[s, s]);
        seq.define_int(kOfxImageEffectPropSequentialRenderStatus, &[0]);
        seq.define_int(kOfxImageEffectPropInteractiveRenderStatus, &[1]);
        seq.define_int(kOfxImageEffectPropRenderQualityDraft, &[0]);
        let st = action(self.entry, kOfxImageEffectActionBeginSequenceRender, self.handle(), Some(&seq));
        if !matches!(st, kOfxStatOK | kOfxStatReplyDefault) {
            ok("BeginSequenceRender", st)?;
        }
        let st = self.render_bands(f.time, s, win);
        let _ = action(self.entry, kOfxImageEffectActionEndSequenceRender, self.handle(), Some(&seq));
        if st != kOfxStatOK {
            let why = lock(&self.effect.rt).persistent.clone().map(|(k, t)| format!(": {k}: {t}")).unwrap_or_default();
            return Err(format!("Render failed ({}){why}", status_name(st)));
        }
        Ok(Rendered::default())
    }

    /// The Render action over window `win`. A plug-in that asks the host to thread its frames
    /// (`OfxImageEffectPluginPropHostFrameThreading`) and whose renders may run together on one
    /// instance (`OfxImageEffectRenderFullySafe`) gets the window in bands of rows, rendered at
    /// the same time on all cores; any other, the whole window at once (it threads itself with
    /// the multi-thread suite, or not at all). The first failing band's status.
    unsafe fn render_bands(&self, time: f64, s: f64, win: [i32; 4]) -> OfxStatus {
        let args = |w: [i32; 4]| {
            let a = PropSet::new();
            a.define_double(kOfxPropTime, &[time]);
            a.define_str(kOfxImageEffectPropFieldToRender, &[kOfxImageFieldNone]);
            a.define_int(kOfxImageEffectPropRenderWindow, &w);
            a.define_double(kOfxImageEffectPropRenderScale, &[s, s]);
            a.define_int(kOfxImageEffectPropSequentialRenderStatus, &[0]);
            a.define_int(kOfxImageEffectPropInteractiveRenderStatus, &[1]);
            a.define_int(kOfxImageEffectPropRenderQualityDraft, &[0]);
            a
        };
        let p = &self.effect.props;
        let host_threads = p.get_int(kOfxImageEffectPluginPropHostFrameThreading).unwrap_or(0) != 0;
        let fully_safe = p.get_str(kOfxImageEffectPluginRenderThreadSafety).as_deref() == Some(kOfxImageEffectRenderFullySafe);
        let rows = (win[3] - win[1]).max(0) as u32;
        let bands = if host_threads && fully_safe { crate::host::cpus().min(rows / 16).max(1) } else { 1 };
        if bands <= 1 {
            return action(self.entry, kOfxImageEffectActionRender, self.handle(), Some(&args(win)));
        }
        let (entry, handle) = (self.entry, self.handle() as usize);
        std::thread::scope(|sc| {
            let mut runs = Vec::new();
            for b in 0..bands {
                let y1 = win[1] + (rows * b / bands) as i32;
                let y2 = win[1] + (rows * (b + 1) / bands) as i32;
                let a = args([win[0], y1, win[2], y2]);
                runs.push(sc.spawn(move || {
                    // a thread of the host's: the plug-in's own multiThread runs inline in it
                    crate::host::mark_spawned(b);
                    // SAFETY: the plug-in said its renders may run together on one instance
                    unsafe { action(entry, kOfxImageEffectActionRender, handle as *const c_void, Some(&a)) }
                }));
            }
            runs.into_iter().map(|r| r.join().unwrap_or(kOfxStatFailed)).find(|st| *st != kOfxStatOK).unwrap_or(kOfxStatOK)
        })
    }

    /// DestroyInstance.
    ///
    /// # Safety
    /// Runs the plug-in's code.
    pub unsafe fn destroy(self) {
        let s = action(self.entry, kOfxActionDestroyInstance, self.handle(), None);
        if !matches!(s, kOfxStatOK | kOfxStatReplyDefault) {
            eprintln!("DestroyInstance: {}", status_name(s));
        }
        crate::host::drop_unreleased_images();
    }

    /// The current value of parameter `name` (tests, the plug-in's own changes).
    pub fn value(&self, name: &str) -> Option<PVal> {
        // SAFETY: the parameter belongs to this instance, alive as long as it
        self.effect.param(name).map(|p| unsafe { (*p).value_at(None) })
    }
}

/// A parameter value from the protocol's.
pub fn pval_of(v: &crate::proto::ParamValue) -> PVal {
    match v {
        crate::proto::ParamValue::Bool(b) => PVal::Num(vec![*b as i32 as f64]),
        crate::proto::ParamValue::Number(n) => PVal::Num(n.clone()),
        crate::proto::ParamValue::Text(s) => PVal::Str(CString::new(s.replace('\0', "")).unwrap_or_default()),
    }
}
