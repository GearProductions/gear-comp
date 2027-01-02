//! The host side of the API: the objects a plug-in sees (effect descriptors and instances,
//! their clips and parameters, the images it fetches), the suites it calls, and the describe
//! pass. Instances and rendering are driven by `instance.rs`.
//!
//! This code loads plug-in binaries into the current process: only `gear-comp-ofx-host` runs it,
//! never the application (a plug-in that crashes takes down its host process alone).

use crate::desc::{ClipDesc, GpuFlags, ParamDesc, PluginDesc};
use crate::ffi::*;
use crate::props::{PropSet, Values, PROPERTY_SUITE};
use std::cell::Cell;
use std::ffi::{c_char, c_double, c_int, c_uint, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};

/// The host's name for plug-ins (`OfxPropName`): Gear Comp's own, never another host's.
pub const HOST_NAME: &str = "fr.gearproductions.gearcomp";
pub const HOST_LABEL: &str = "Gear Comp";

/// The contexts Gear Comp hosts, in the order of preference of the one clips and parameters
/// are read from.
pub const HOSTED_CONTEXTS: [&str; 3] = [kOfxImageEffectContextFilter, kOfxImageEffectContextGeneral, kOfxImageEffectContextGenerator];

pub(crate) fn short(s: &str, prefix: &str) -> String {
    s.strip_prefix(prefix).unwrap_or(s).to_string()
}

pub(crate) unsafe fn cstr<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        None
    } else {
        CStr::from_ptr(p).to_str().ok()
    }
}

// ------------------------------------------------------------------------------- objects --

const CLIP_MAGIC: u64 = 0x4f46_5843_4c49_5000;
const PARAM_MAGIC: u64 = 0x4f46_5850_4152_4d00;
const PARAMSET_MAGIC: u64 = 0x4f46_5850_5345_5400;
const EFFECT_MAGIC: u64 = 0x4f46_5845_4646_5400;

/// Checks a handle's magic: the object behind it, or None.
unsafe fn object<'a, T>(h: *mut c_void, magic: u64, magic_of: impl Fn(&T) -> u64) -> Option<&'a T> {
    if h.is_null() || (h as usize) % std::mem::align_of::<T>() != 0 {
        return None;
    }
    let o = &*(h as *const T);
    (magic_of(o) == magic).then_some(o)
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// The pixels a clip gives during a render: RGBA or alpha 32-bit floats, rows bottom to top,
/// `row_bytes` apart, `width` × `height` pixels at the render scale, from (0, 0).
#[derive(Clone, Copy, Debug)]
pub struct ImageBuf {
    pub data: *mut f32,
    pub width: u32,
    pub height: u32,
    /// 4 (RGBA) or 1 (alpha).
    pub comps: u32,
}

impl ImageBuf {
    pub fn row_bytes(&self) -> isize {
        (self.width * self.comps * 4) as isize
    }
}

/// A clip's state during a render (instances only).
#[derive(Default)]
pub struct ClipRt {
    pub connected: bool,
    /// The image given at `time` (None: not connected, or the output outside a render).
    pub image: Option<ImageBuf>,
    pub time: f64,
    /// The render scale of the image.
    pub scale: f64,
    /// Its region of definition, canonical coordinates.
    pub rod: OfxRectD,
    /// The components it is given in (`kOfxImageComponentRGBA` or `…Alpha`).
    pub components: String,
}

pub struct Clip {
    magic: u64,
    pub name: String,
    pub props: Box<PropSet>,
    pub rt: Mutex<ClipRt>,
}

impl Clip {
    pub fn new(name: &str, props: Box<PropSet>) -> Box<Clip> {
        Box::new(Clip { magic: CLIP_MAGIC, name: name.to_string(), props, rt: Mutex::new(ClipRt::default()) })
    }

    pub fn handle(&self) -> OfxImageClipHandle {
        self as *const Clip as OfxImageClipHandle
    }
}

/// A parameter's value: numbers (doubles, or whole numbers stored as doubles) or a string.
#[derive(Clone, Debug, PartialEq)]
pub enum PVal {
    Num(Vec<f64>),
    Str(CString),
}

/// Values of a parameter sampled on whole frames (its animation, from the application): the
/// value at another time than the render's (`paramGetValueAtTime`), and its keys.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Anim {
    /// The frame of `samples[0]`.
    pub first: f64,
    pub samples: Vec<Vec<f64>>,
    /// The frames of its keys, sorted.
    pub keys: Vec<f64>,
}

impl Anim {
    /// The value at `t`: linear between whole frames, held outside.
    pub fn at(&self, t: f64) -> Option<Vec<f64>> {
        let last = self.samples.len().checked_sub(1)?;
        let x = (t - self.first).clamp(0.0, last as f64);
        let (i, f) = (x.floor() as usize, x - x.floor());
        let a = &self.samples[i];
        let b = &self.samples[(i + 1).min(last)];
        Some(a.iter().zip(b).map(|(a, b)| a + (b - a) * f).collect())
    }
}

/// A parameter's value at run time (instances only).
#[derive(Clone, Debug)]
pub struct ParamVal {
    pub cur: PVal,
    pub anim: Option<Anim>,
    /// The value the application sent last: a new one replaces what the plug-in may have set
    /// meanwhile, the same one does not.
    pub sent: Option<PVal>,
}

pub struct Param {
    magic: u64,
    pub name: String,
    pub kind: String,
    pub props: Box<PropSet>,
    pub val: Mutex<ParamVal>,
}

impl Param {
    pub fn new(name: &str, kind: &str, props: Box<PropSet>) -> Box<Param> {
        let cur = default_value(kind, &props);
        Box::new(Param {
            magic: PARAM_MAGIC,
            name: name.to_string(),
            kind: kind.to_string(),
            props,
            val: Mutex::new(ParamVal { cur, anim: None, sent: None }),
        })
    }

    pub fn handle(&self) -> OfxParamHandle {
        self as *const Param as OfxParamHandle
    }

    /// The value at time `t` (the current one without animation).
    pub fn value_at(&self, t: Option<f64>) -> PVal {
        let v = lock(&self.val);
        match (&v.cur, t.and_then(|t| v.anim.as_ref().and_then(|a| a.at(t)))) {
            (PVal::Num(_), Some(n)) => PVal::Num(n),
            (c, _) => c.clone(),
        }
    }
}

/// A parameter's default value as its descriptor says (`OfxParamPropDefault`).
pub fn default_value(kind: &str, props: &PropSet) -> PVal {
    let dim = param_shape(kind).map(|s| s.0).unwrap_or(0);
    match props.get(kOfxParamPropDefault) {
        Some(Values::String(s)) => PVal::Str(s.first().cloned().unwrap_or_default()),
        Some(Values::Double(d)) => PVal::Num(pad(&d, dim)),
        Some(Values::Int(i)) => PVal::Num(pad(&i.iter().map(|&x| x as f64).collect::<Vec<_>>(), dim)),
        _ if matches!(value_kind(kind), Some(3)) => PVal::Str(CString::default()),
        _ => PVal::Num(vec![0.0; dim]),
    }
}

fn pad(v: &[f64], dim: usize) -> Vec<f64> {
    let mut v = v.to_vec();
    v.resize(dim, 0.0);
    v
}

pub struct ParamSet {
    magic: u64,
    pub props: Box<PropSet>,
    pub params: Mutex<Vec<Box<Param>>>,
}

/// An effect's state during a render (instances only).
#[derive(Default)]
pub struct EffectRt {
    pub time: f64,
    pub scale: f64,
    /// The frame range (`kOfxImageEffectPropFrameRange`).
    pub range: (f64, f64),
    /// Messages the plug-in posted (cleared by the caller).
    pub messages: Vec<String>,
    /// Its persistent message: (type, text).
    pub persistent: Option<(String, String)>,
}

/// An effect: a descriptor (Describe, DescribeInContext) or an instance.
pub struct Effect {
    magic: u64,
    pub props: Box<PropSet>,
    pub params: Box<ParamSet>,
    pub clips: Mutex<Vec<Box<Clip>>>,
    pub rt: Mutex<EffectRt>,
}

impl Effect {
    pub(crate) fn new(props: Box<PropSet>) -> Box<Effect> {
        let pset = PropSet::new();
        Box::new(Effect {
            magic: EFFECT_MAGIC,
            props,
            params: Box::new(ParamSet { magic: PARAMSET_MAGIC, props: pset, params: Mutex::new(Vec::new()) }),
            clips: Mutex::new(Vec::new()),
            rt: Mutex::new(EffectRt { scale: 1.0, ..Default::default() }),
        })
    }

    pub fn handle(&self) -> OfxImageEffectHandle {
        self as *const Effect as OfxImageEffectHandle
    }

    pub fn clip(&self, name: &str) -> Option<*const Clip> {
        lock(&self.clips).iter().find(|c| c.name == name).map(|c| &**c as *const Clip)
    }

    pub fn param(&self, name: &str) -> Option<*const Param> {
        lock(&self.params.params).iter().find(|p| p.name == name).map(|p| &**p as *const Param)
    }
}

/// The properties of a new effect descriptor, at the specification's defaults.
pub(crate) fn descriptor_props(file_path: &str) -> Box<PropSet> {
    let p = PropSet::new();
    p.define_str(kOfxPropType, &[kOfxTypeImageEffect]);
    p.define_str(kOfxPropLabel, &[""]);
    p.define_str(kOfxPropShortLabel, &[""]);
    p.define_str(kOfxPropLongLabel, &[""]);
    p.define_int(kOfxPropVersion, &[]);
    p.define_str(kOfxPropVersionLabel, &[""]);
    p.define_str(kOfxPropPluginDescription, &[""]);
    p.define_str(kOfxImageEffectPropSupportedContexts, &[]);
    p.define_str(kOfxImageEffectPluginPropGrouping, &[""]);
    p.define_int(kOfxImageEffectPluginPropSingleInstance, &[0]);
    p.define_str(kOfxImageEffectPluginRenderThreadSafety, &[kOfxImageEffectRenderInstanceSafe]);
    p.define_int(kOfxImageEffectPluginPropHostFrameThreading, &[1]);
    p.define_ptr(kOfxImageEffectPluginPropOverlayInteractV1, &[0]);
    p.define_int(kOfxImageEffectPropSupportsMultiResolution, &[1]);
    p.define_int(kOfxImageEffectPropSupportsTiles, &[1]);
    p.define_int(kOfxImageEffectPropTemporalClipAccess, &[0]);
    p.define_str(kOfxImageEffectPropSupportedPixelDepths, &[]);
    p.define_int(kOfxImageEffectPluginPropFieldRenderTwiceAlways, &[1]);
    p.define_int(kOfxImageEffectPropSupportsMultipleClipDepths, &[0]);
    p.define_int(kOfxImageEffectPropSupportsMultipleClipPARs, &[0]);
    p.define_str(kOfxPluginPropFilePath, &[file_path]);
    p
}

pub(crate) fn clip_props(name: &str) -> Box<PropSet> {
    let p = PropSet::new();
    p.define_str(kOfxPropType, &[kOfxTypeClip]);
    p.define_str(kOfxPropName, &[name]);
    p.define_str(kOfxPropLabel, &[name]);
    p.define_str(kOfxPropShortLabel, &[name]);
    p.define_str(kOfxPropLongLabel, &[name]);
    p.define_str(kOfxImageEffectPropSupportedComponents, &[]);
    p.define_int(kOfxImageEffectPropTemporalClipAccess, &[0]);
    p.define_int(kOfxImageClipPropOptional, &[0]);
    p.define_int(kOfxImageClipPropIsMask, &[0]);
    p.define_str(kOfxImageClipPropFieldExtraction, &[kOfxImageFieldDoubled]);
    p.define_int(kOfxImageEffectPropSupportsTiles, &[1]);
    p
}

/// The number of values of a parameter type (0: not a valued parameter), and whether they are
/// doubles.
pub(crate) fn param_shape(kind: &str) -> Option<(usize, &'static str)> {
    Some(match kind {
        kOfxParamTypeDouble => (1, "double"),
        kOfxParamTypeDouble2D => (2, "double"),
        kOfxParamTypeDouble3D | kOfxParamTypeRGB => (3, "double"),
        kOfxParamTypeRGBA => (4, "double"),
        kOfxParamTypeInteger => (1, "int"),
        kOfxParamTypeInteger2D => (2, "int"),
        kOfxParamTypeInteger3D => (3, "int"),
        kOfxParamTypeBoolean => (1, "bool"),
        kOfxParamTypeChoice => (1, "choice"),
        kOfxParamTypeStrChoice => (1, "strchoice"),
        kOfxParamTypeString => (1, "string"),
        kOfxParamTypeCustom => (1, "custom"),
        kOfxParamTypeBytes => (1, "bytes"),
        kOfxParamTypeParametric => (1, "parametric"),
        kOfxParamTypeGroup => (0, "group"),
        kOfxParamTypePage => (0, "page"),
        kOfxParamTypePushButton => (0, "button"),
        _ => return None,
    })
}

/// The properties of a new parameter of type `kind`, at the specification's defaults.
fn param_props(kind: &str, name: &str) -> Option<Box<PropSet>> {
    let (dim, family) = param_shape(kind)?;
    let p = PropSet::new();
    p.define_str(kOfxPropType, &[kOfxTypeParameter]);
    p.define_str(kOfxPropName, &[name]);
    p.define_str(kOfxPropLabel, &[name]);
    p.define_str(kOfxPropShortLabel, &[name]);
    p.define_str(kOfxPropLongLabel, &[name]);
    p.define_str(kOfxParamPropType, &[kind]);
    p.define_int(kOfxParamPropSecret, &[0]);
    p.define_str(kOfxParamPropHint, &[""]);
    p.define_str(kOfxParamPropScriptName, &[name]);
    p.define_str(kOfxParamPropParent, &[""]);
    p.define_int(kOfxParamPropEnabled, &[1]);
    p.define_ptr(kOfxParamPropDataPtr, &[0]);
    p.define_str(kOfxPropIcon, &["", ""]);
    if dim > 0 {
        let animates = matches!(family, "double" | "int");
        p.define_int(kOfxParamPropAnimates, &[animates as i32]);
        p.define_int(kOfxParamPropIsAnimating, &[0]);
        p.define_int(kOfxParamPropIsAutoKeying, &[0]);
        p.define_int(kOfxParamPropPersistant, &[1]);
        p.define_int(kOfxParamPropEvaluateOnChange, &[1]);
        p.define_int(kOfxParamPropPluginMayWrite, &[0]);
        p.define_str(kOfxParamPropCacheInvalidation, &[kOfxParamInvalidateValueChange]);
        p.define_int(kOfxParamPropCanUndo, &[1]);
    }
    match family {
        "double" => {
            p.define_double(kOfxParamPropDefault, &vec![0.0; dim]);
            p.define_double(kOfxParamPropMin, &vec![-f64::MAX; dim]);
            p.define_double(kOfxParamPropMax, &vec![f64::MAX; dim]);
            p.define_double(kOfxParamPropDisplayMin, &vec![-f64::MAX; dim]);
            p.define_double(kOfxParamPropDisplayMax, &vec![f64::MAX; dim]);
            p.define_double(kOfxParamPropIncrement, &[1.0]);
            p.define_int(kOfxParamPropDigits, &[2]);
            if dim == 1 || kind == kOfxParamTypeDouble2D || kind == kOfxParamTypeDouble3D {
                p.define_str(kOfxParamPropDoubleType, &[kOfxParamDoubleTypePlain]);
            }
            let labels: &[&str] = match kind {
                kOfxParamTypeRGBA => &["r", "g", "b", "a"],
                kOfxParamTypeRGB => &["r", "g", "b"],
                kOfxParamTypeDouble2D => &["x", "y"],
                kOfxParamTypeDouble3D => &["x", "y", "z"],
                _ => &[],
            };
            if !labels.is_empty() {
                p.define_str(kOfxParamPropDimensionLabel, labels);
            }
        }
        "int" => {
            p.define_int(kOfxParamPropDefault, &vec![0; dim]);
            p.define_int(kOfxParamPropMin, &vec![i32::MIN; dim]);
            p.define_int(kOfxParamPropMax, &vec![i32::MAX; dim]);
            p.define_int(kOfxParamPropDisplayMin, &vec![i32::MIN; dim]);
            p.define_int(kOfxParamPropDisplayMax, &vec![i32::MAX; dim]);
        }
        "bool" => p.define_int(kOfxParamPropDefault, &[0]),
        "choice" => {
            p.define_int(kOfxParamPropDefault, &[0]);
            p.define_str(kOfxParamPropChoiceOption, &[]);
            p.define_int(kOfxParamPropChoiceOrder, &[]);
        }
        "strchoice" => {
            p.define_str(kOfxParamPropDefault, &[""]);
            p.define_str(kOfxParamPropChoiceOption, &[]);
        }
        "string" => {
            p.define_str(kOfxParamPropDefault, &[""]);
            p.define_str(kOfxParamPropStringMode, &[kOfxParamStringIsSingleLine]);
        }
        "custom" => p.define_str(kOfxParamPropDefault, &[""]),
        "group" => p.define_int(kOfxParamPropGroupOpen, &[1]),
        "page" => p.define_str(kOfxParamPropPageChild, &[]),
        _ => {}
    }
    Some(p)
}

// ----------------------------------------------------------------- image effect suite --

/// How the variadic value functions pass a parameter's values: 1 doubles, 2 ints, 3 a string;
/// None for a parameter without a value (group, page, button) or one the host does not hold
/// (bytes, parametric).
pub(crate) fn value_kind(kind: &str) -> Option<u8> {
    match param_shape(kind)?.1 {
        "double" => Some(1),
        "int" | "bool" | "choice" => Some(2),
        "string" | "strchoice" | "custom" => Some(3),
        _ => None,
    }
}

pub(crate) unsafe fn effect<'a>(h: OfxImageEffectHandle) -> Option<&'a Effect> {
    object::<Effect>(h, EFFECT_MAGIC, |e| e.magic)
}

unsafe extern "C" fn ie_get_property_set(h: OfxImageEffectHandle, out: *mut OfxPropertySetHandle) -> OfxStatus {
    match effect(h) {
        Some(e) if !out.is_null() => {
            *out = e.props.handle();
            kOfxStatOK
        }
        Some(_) => kOfxStatErrValue,
        None => kOfxStatErrBadHandle,
    }
}

unsafe extern "C" fn ie_get_param_set(h: OfxImageEffectHandle, out: *mut OfxParamSetHandle) -> OfxStatus {
    match effect(h) {
        Some(e) if !out.is_null() => {
            *out = &*e.params as *const ParamSet as OfxParamSetHandle;
            kOfxStatOK
        }
        Some(_) => kOfxStatErrValue,
        None => kOfxStatErrBadHandle,
    }
}

unsafe extern "C" fn ie_clip_define(h: OfxImageEffectHandle, name: *const c_char, out: *mut OfxPropertySetHandle) -> OfxStatus {
    let Some(e) = effect(h) else { return kOfxStatErrBadHandle };
    let Some(name) = cstr(name) else { return kOfxStatErrValue };
    let mut clips = e.clips.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(c) = clips.iter().find(|c| c.name == name) {
        // defined twice: the same clip (some plug-ins describe a clip again per context)
        if !out.is_null() {
            *out = c.props.handle();
        }
        return kOfxStatOK;
    }
    let clip = Clip::new(name, clip_props(name));
    if !out.is_null() {
        *out = clip.props.handle();
    }
    clips.push(clip);
    kOfxStatOK
}

unsafe extern "C" fn ie_clip_get_handle(
    h: OfxImageEffectHandle,
    name: *const c_char,
    clip: *mut OfxImageClipHandle,
    props: *mut OfxPropertySetHandle,
) -> OfxStatus {
    let Some(e) = effect(h) else { return kOfxStatErrBadHandle };
    let Some(name) = cstr(name) else { return kOfxStatErrValue };
    let clips = e.clips.lock().unwrap_or_else(|p| p.into_inner());
    let Some(c) = clips.iter().find(|c| c.name == name) else { return kOfxStatErrUnknown };
    if !clip.is_null() {
        *clip = &**c as *const Clip as OfxImageClipHandle;
    }
    if !props.is_null() {
        *props = c.props.handle();
    }
    kOfxStatOK
}

unsafe extern "C" fn ie_clip_get_property_set(clip: OfxImageClipHandle, out: *mut OfxPropertySetHandle) -> OfxStatus {
    match object::<Clip>(clip, CLIP_MAGIC, |c| c.magic) {
        Some(c) if !out.is_null() => {
            *out = c.props.handle();
            kOfxStatOK
        }
        Some(_) => kOfxStatErrValue,
        None => kOfxStatErrBadHandle,
    }
}

/// Images handed out by `clipGetImage` and not released yet (their property sets, boxed: their
/// address is the handle the plug-in holds).
#[allow(clippy::vec_box)]
static IMAGES: Mutex<Vec<Box<PropSet>>> = Mutex::new(Vec::new());
static IMAGE_SERIAL: AtomicU64 = AtomicU64::new(1);

/// The number of images handed out and not released (tests, logs).
pub fn images_out() -> usize {
    lock(&IMAGES).len()
}

/// Forgets the images a plug-in did not release (after an instance is destroyed).
pub fn drop_unreleased_images() -> usize {
    let mut v = lock(&IMAGES);
    let n = v.len();
    v.clear();
    n
}

unsafe extern "C" fn ie_clip_get_image(
    clip: OfxImageClipHandle,
    time: OfxTime,
    _region: *const OfxRectD,
    out: *mut OfxPropertySetHandle,
) -> OfxStatus {
    let Some(c) = object::<Clip>(clip, CLIP_MAGIC, |c| c.magic) else { return kOfxStatErrBadHandle };
    if out.is_null() {
        return kOfxStatErrValue;
    }
    let rt = lock(&c.rt);
    let Some(img) = rt.image else { return kOfxStatFailed };
    // no temporal access: the frame being rendered only
    if (time - rt.time).abs() > 1e-3 {
        return kOfxStatFailed;
    }
    let p = PropSet::new();
    p.define_str(kOfxPropType, &[kOfxTypeImage]);
    p.define_str(kOfxImageEffectPropPixelDepth, &[kOfxBitDepthFloat]);
    p.define_str(kOfxImageEffectPropComponents, &[if img.comps == 1 { kOfxImageComponentAlpha } else { kOfxImageComponentRGBA }]);
    p.define_str(kOfxImageEffectPropPreMultiplication, &[if img.comps == 1 { kOfxImageOpaque } else { kOfxImagePreMultiplied }]);
    let scale = rt.scale;
    p.define_double(kOfxImageEffectPropRenderScale, &[scale, scale]);
    p.define_double(kOfxImagePropPixelAspectRatio, &[1.0]);
    p.define_ptr(kOfxImagePropData, &[img.data as usize]);
    let b = [0, 0, img.width as i32, img.height as i32];
    p.define_int(kOfxImagePropBounds, &b);
    p.define_int(kOfxImagePropRegionOfDefinition, &b);
    p.define_int(kOfxImagePropRowBytes, &[img.row_bytes() as i32]);
    p.define_str(kOfxImagePropField, &[kOfxImageFieldNone]);
    let id = format!("{}:{}:{}", c.name, time, IMAGE_SERIAL.fetch_add(1, Ordering::Relaxed));
    p.define_str(kOfxImagePropUniqueIdentifier, &[&id]);
    *out = p.handle();
    lock(&IMAGES).push(p);
    kOfxStatOK
}

unsafe extern "C" fn ie_clip_release_image(h: OfxPropertySetHandle) -> OfxStatus {
    let mut v = lock(&IMAGES);
    match v.iter().position(|p| p.handle() == h) {
        Some(i) => {
            v.swap_remove(i);
            kOfxStatOK
        }
        None => kOfxStatErrBadHandle,
    }
}

unsafe extern "C" fn ie_clip_get_rod(clip: OfxImageClipHandle, _: OfxTime, out: *mut OfxRectD) -> OfxStatus {
    let Some(c) = object::<Clip>(clip, CLIP_MAGIC, |c| c.magic) else { return kOfxStatErrBadHandle };
    if out.is_null() {
        return kOfxStatErrValue;
    }
    *out = lock(&c.rt).rod;
    kOfxStatOK
}

unsafe extern "C" fn ie_abort(_: OfxImageEffectHandle) -> c_int {
    0
}

const MEMORY_MAGIC: u64 = 0x4f46_584d_454d_4f00;

/// A block of `imageMemoryAlloc`.
struct ImageMemory {
    magic: u64,
    data: Vec<u8>,
    locks: AtomicUsize,
}

unsafe extern "C" fn ie_mem_alloc(_: OfxImageEffectHandle, n: usize, out: *mut OfxImageMemoryHandle) -> OfxStatus {
    if out.is_null() {
        return kOfxStatErrValue;
    }
    let mut data = Vec::new();
    if data.try_reserve_exact(n).is_err() {
        *out = std::ptr::null_mut();
        return kOfxStatErrMemory;
    }
    data.resize(n, 0);
    *out = Box::into_raw(Box::new(ImageMemory { magic: MEMORY_MAGIC, data, locks: AtomicUsize::new(0) })) as OfxImageMemoryHandle;
    kOfxStatOK
}

unsafe extern "C" fn ie_mem_free(h: OfxImageMemoryHandle) -> OfxStatus {
    if object::<ImageMemory>(h, MEMORY_MAGIC, |m| m.magic).is_none() {
        return kOfxStatErrBadHandle;
    }
    let mut b = Box::from_raw(h as *mut ImageMemory);
    b.magic = 0;
    kOfxStatOK
}

unsafe extern "C" fn ie_mem_lock(h: OfxImageMemoryHandle, out: *mut *mut c_void) -> OfxStatus {
    let Some(m) = object::<ImageMemory>(h, MEMORY_MAGIC, |m| m.magic) else { return kOfxStatErrBadHandle };
    if out.is_null() {
        return kOfxStatErrValue;
    }
    m.locks.fetch_add(1, Ordering::Relaxed);
    // the block never moves: locking only hands out its address
    *out = m.data.as_ptr() as *mut c_void;
    kOfxStatOK
}

unsafe extern "C" fn ie_mem_unlock(h: OfxImageMemoryHandle) -> OfxStatus {
    let Some(m) = object::<ImageMemory>(h, MEMORY_MAGIC, |m| m.magic) else { return kOfxStatErrBadHandle };
    if m.locks.load(Ordering::Relaxed) > 0 {
        m.locks.fetch_sub(1, Ordering::Relaxed);
    }
    kOfxStatOK
}

static IMAGE_EFFECT_SUITE: OfxImageEffectSuiteV1 = OfxImageEffectSuiteV1 {
    get_property_set: ie_get_property_set,
    get_param_set: ie_get_param_set,
    clip_define: ie_clip_define,
    clip_get_handle: ie_clip_get_handle,
    clip_get_property_set: ie_clip_get_property_set,
    clip_get_image: ie_clip_get_image,
    clip_release_image: ie_clip_release_image,
    clip_get_region_of_definition: ie_clip_get_rod,
    abort: ie_abort,
    image_memory_alloc: ie_mem_alloc,
    image_memory_free: ie_mem_free,
    image_memory_lock: ie_mem_lock,
    image_memory_unlock: ie_mem_unlock,
};

// -------------------------------------------------------------------- parameter suite --

unsafe fn param_set<'a>(h: OfxParamSetHandle) -> Option<&'a ParamSet> {
    object::<ParamSet>(h, PARAMSET_MAGIC, |s| s.magic)
}

unsafe extern "C" fn pa_define(set: OfxParamSetHandle, kind: *const c_char, name: *const c_char, out: *mut OfxPropertySetHandle) -> OfxStatus {
    let Some(s) = param_set(set) else { return kOfxStatErrBadHandle };
    let (Some(kind), Some(name)) = (cstr(kind), cstr(name)) else { return kOfxStatErrValue };
    let Some(props) = param_props(kind, name) else {
        eprintln!("parameter {name}: type {kind} unknown to the host");
        return kOfxStatErrUnknown;
    };
    let mut params = s.params.lock().unwrap_or_else(|p| p.into_inner());
    if params.iter().any(|p| p.name == name) {
        return kOfxStatErrExists;
    }
    let p = Param::new(name, kind, props);
    if !out.is_null() {
        *out = p.props.handle();
    }
    params.push(p);
    kOfxStatOK
}

unsafe extern "C" fn pa_get_handle(
    set: OfxParamSetHandle,
    name: *const c_char,
    param: *mut OfxParamHandle,
    props: *mut OfxPropertySetHandle,
) -> OfxStatus {
    let Some(s) = param_set(set) else { return kOfxStatErrBadHandle };
    let Some(name) = cstr(name) else { return kOfxStatErrValue };
    let params = s.params.lock().unwrap_or_else(|p| p.into_inner());
    let Some(p) = params.iter().find(|p| p.name == name) else { return kOfxStatErrUnknown };
    if !param.is_null() {
        *param = &**p as *const Param as OfxParamHandle;
    }
    if !props.is_null() {
        *props = p.props.handle();
    }
    kOfxStatOK
}

unsafe extern "C" fn pa_set_get_property_set(set: OfxParamSetHandle, out: *mut OfxPropertySetHandle) -> OfxStatus {
    match param_set(set) {
        Some(s) if !out.is_null() => {
            *out = s.props.handle();
            kOfxStatOK
        }
        Some(_) => kOfxStatErrValue,
        None => kOfxStatErrBadHandle,
    }
}

unsafe extern "C" fn pa_get_property_set(param: OfxParamHandle, out: *mut OfxPropertySetHandle) -> OfxStatus {
    match object::<Param>(param, PARAM_MAGIC, |p| p.magic) {
        Some(p) if !out.is_null() => {
            *out = p.props.handle();
            kOfxStatOK
        }
        Some(_) => kOfxStatErrValue,
        None => kOfxStatErrBadHandle,
    }
}

// ------------------------------------------------- parameter values (through shim.c) --

// the C side of the variadic suite functions (shim.c)
extern "C" {
    fn adam_ofx_shim_init(
        shape: unsafe extern "C" fn(OfxParamHandle, *mut c_int, *mut c_int) -> OfxStatus,
        get: unsafe extern "C" fn(OfxParamHandle, c_int, c_double, c_double, *mut *mut c_void, c_int) -> OfxStatus,
        set: unsafe extern "C" fn(OfxParamHandle, c_int, c_double, *const c_double, *const c_int, *const c_char, c_int) -> OfxStatus,
        message: unsafe extern "C" fn(*mut c_void, c_int, *const c_char, *const c_char, *const c_char) -> OfxStatus,
    );
    fn adam_ofx_shim_param_get_value(h: OfxParamHandle, ...) -> OfxStatus;
    fn adam_ofx_shim_param_get_value_at_time(h: OfxParamHandle, t: OfxTime, ...) -> OfxStatus;
    fn adam_ofx_shim_param_get_derivative(h: OfxParamHandle, t: OfxTime, ...) -> OfxStatus;
    fn adam_ofx_shim_param_get_integral(h: OfxParamHandle, t1: OfxTime, t2: OfxTime, ...) -> OfxStatus;
    fn adam_ofx_shim_param_set_value(h: OfxParamHandle, ...) -> OfxStatus;
    fn adam_ofx_shim_param_set_value_at_time(h: OfxParamHandle, t: OfxTime, ...) -> OfxStatus;
    fn adam_ofx_shim_message(h: *mut c_void, kind: *const c_char, id: *const c_char, format: *const c_char, ...) -> OfxStatus;
    fn adam_ofx_shim_set_persistent_message(h: *mut c_void, kind: *const c_char, id: *const c_char, format: *const c_char, ...) -> OfxStatus;
}

unsafe fn param<'a>(h: OfxParamHandle) -> Option<&'a Param> {
    object::<Param>(h, PARAM_MAGIC, |p| p.magic)
}

unsafe extern "C" fn pv_shape(h: OfxParamHandle, kind: *mut c_int, count: *mut c_int) -> OfxStatus {
    let Some(p) = param(h) else { return kOfxStatErrBadHandle };
    let (Some(k), Some((dim, _))) = (value_kind(&p.kind), param_shape(&p.kind)) else { return kOfxStatErrUnsupported };
    if !kind.is_null() {
        *kind = k as c_int;
    }
    if !count.is_null() {
        *count = dim as c_int;
    }
    kOfxStatOK
}

/// The numbers of a parameter at `t`, or its derivative there (central difference over one
/// frame), or its integral from t1 to t2 (trapezoids of a quarter frame).
fn numbers(p: &Param, mode: c_int, t1: f64, t2: f64) -> Option<Vec<f64>> {
    let at = |t: f64| match p.value_at(Some(t)) {
        PVal::Num(n) => Some(n),
        PVal::Str(_) => None,
    };
    match mode {
        0 => match p.value_at(None) {
            PVal::Num(n) => Some(n),
            PVal::Str(_) => None,
        },
        1 => at(t1),
        2 => {
            let (a, b) = (at(t1 - 0.5)?, at(t1 + 0.5)?);
            Some(a.iter().zip(&b).map(|(a, b)| b - a).collect())
        }
        _ => {
            let steps = (((t2 - t1).abs() * 4.0).ceil() as usize).clamp(1, 100_000);
            let dt = (t2 - t1) / steps as f64;
            let mut sum = vec![0.0; at(t1)?.len()];
            for k in 0..steps {
                let (a, b) = (at(t1 + dt * k as f64)?, at(t1 + dt * (k + 1) as f64)?);
                for (s, (a, b)) in sum.iter_mut().zip(a.iter().zip(&b)) {
                    *s += (a + b) * 0.5 * dt;
                }
            }
            Some(sum)
        }
    }
}

unsafe extern "C" fn pv_get(h: OfxParamHandle, mode: c_int, t1: c_double, t2: c_double, out: *mut *mut c_void, count: c_int) -> OfxStatus {
    let Some(p) = param(h) else { return kOfxStatErrBadHandle };
    let Some(kind) = value_kind(&p.kind) else { return kOfxStatErrUnsupported };
    let outs = std::slice::from_raw_parts(out, count.max(0) as usize);
    if outs.iter().any(|o| o.is_null()) {
        return kOfxStatErrValue;
    }
    if kind == 3 {
        let Some(&o) = outs.first() else { return kOfxStatErrValue };
        let v = lock(&p.val);
        let PVal::Str(s) = &v.cur else { return kOfxStatErrValue };
        // the string stays valid until the value changes, as the specification asks
        *(o as *mut *const c_char) = s.as_ptr();
        return kOfxStatOK;
    }
    let Some(n) = numbers(p, mode, t1, t2) else { return kOfxStatErrValue };
    for (k, &o) in outs.iter().enumerate() {
        let x = n.get(k).copied().unwrap_or(0.0);
        if kind == 1 {
            *(o as *mut c_double) = x;
        } else {
            *(o as *mut c_int) = x.round() as c_int;
        }
    }
    kOfxStatOK
}

unsafe extern "C" fn pv_set(
    h: OfxParamHandle,
    _at_time: c_int,
    _t: c_double,
    d: *const c_double,
    i: *const c_int,
    s: *const c_char,
    count: c_int,
) -> OfxStatus {
    let Some(p) = param(h) else { return kOfxStatErrBadHandle };
    let Some(kind) = value_kind(&p.kind) else { return kOfxStatErrUnsupported };
    let n = count.max(0) as usize;
    let fresh = match kind {
        1 => PVal::Num(std::slice::from_raw_parts(d, n).to_vec()),
        2 => PVal::Num(std::slice::from_raw_parts(i, n).iter().map(|&x| x as f64).collect()),
        _ => PVal::Str(if s.is_null() { CString::default() } else { CStr::from_ptr(s).to_owned() }),
    };
    // a key set by the plug-in (paramSetValueAtTime) changes the value as a whole: Gear Comp's
    // keys are the application's, the plug-in does not add any
    let mut v = lock(&p.val);
    v.cur = fresh;
    v.anim = None;
    kOfxStatOK
}

unsafe extern "C" fn pa_num_keys(h: OfxParamHandle, out: *mut c_uint) -> OfxStatus {
    let Some(p) = param(h) else { return kOfxStatErrBadHandle };
    if out.is_null() {
        return kOfxStatErrValue;
    }
    *out = lock(&p.val).anim.as_ref().map(|a| a.keys.len()).unwrap_or(0) as c_uint;
    kOfxStatOK
}

unsafe extern "C" fn pa_key_time(h: OfxParamHandle, nth: c_uint, out: *mut OfxTime) -> OfxStatus {
    let Some(p) = param(h) else { return kOfxStatErrBadHandle };
    if out.is_null() {
        return kOfxStatErrValue;
    }
    match lock(&p.val).anim.as_ref().and_then(|a| a.keys.get(nth as usize).copied()) {
        Some(t) => {
            *out = t;
            kOfxStatOK
        }
        None => kOfxStatErrBadIndex,
    }
}

unsafe extern "C" fn pa_key_index(h: OfxParamHandle, t: OfxTime, direction: c_int, out: *mut c_int) -> OfxStatus {
    let Some(p) = param(h) else { return kOfxStatErrBadHandle };
    if out.is_null() {
        return kOfxStatErrValue;
    }
    let v = lock(&p.val);
    let keys: &[f64] = v.anim.as_ref().map(|a| a.keys.as_slice()).unwrap_or(&[]);
    let found = match direction {
        0 => keys.iter().position(|k| (k - t).abs() < 1e-6),
        d if d < 0 => keys.iter().rposition(|k| *k < t - 1e-6),
        _ => keys.iter().position(|k| *k > t + 1e-6),
    };
    match found {
        Some(i) => {
            *out = i as c_int;
            kOfxStatOK
        }
        None => {
            *out = -1;
            kOfxStatFailed
        }
    }
}

/// Keys belong to the application (its animation): a plug-in deleting one is refused.
unsafe extern "C" fn pa_delete_key(_: OfxParamHandle, _: OfxTime) -> OfxStatus {
    kOfxStatErrUnsupported
}

unsafe extern "C" fn pa_delete_all_keys(h: OfxParamHandle) -> OfxStatus {
    match param(h) {
        // the value stays the current one, without animation
        Some(p) => {
            lock(&p.val).anim = None;
            kOfxStatOK
        }
        None => kOfxStatErrBadHandle,
    }
}

unsafe extern "C" fn pa_copy(to: OfxParamHandle, from: OfxParamHandle, _: OfxTime, _: *const OfxRangeD) -> OfxStatus {
    let (Some(to), Some(from)) = (param(to), param(from)) else { return kOfxStatErrBadHandle };
    if to.kind != from.kind {
        return kOfxStatErrValue;
    }
    if std::ptr::eq(to, from) {
        return kOfxStatOK;
    }
    let v = lock(&from.val).clone();
    let mut t = lock(&to.val);
    t.cur = v.cur;
    t.anim = v.anim;
    kOfxStatOK
}
unsafe extern "C" fn pa_edit_begin(_: OfxParamSetHandle, _: *const c_char) -> OfxStatus {
    kOfxStatOK
}
unsafe extern "C" fn pa_edit_end(_: OfxParamSetHandle) -> OfxStatus {
    kOfxStatOK
}

static PARAMETER_SUITE: OfxParameterSuiteV1 = OfxParameterSuiteV1 {
    param_define: pa_define,
    param_get_handle: pa_get_handle,
    param_set_get_property_set: pa_set_get_property_set,
    param_get_property_set: pa_get_property_set,
    param_get_value: adam_ofx_shim_param_get_value,
    param_get_value_at_time: adam_ofx_shim_param_get_value_at_time,
    param_get_derivative: adam_ofx_shim_param_get_derivative,
    param_get_integral: adam_ofx_shim_param_get_integral,
    param_set_value: adam_ofx_shim_param_set_value,
    param_set_value_at_time: adam_ofx_shim_param_set_value_at_time,
    param_get_num_keys: pa_num_keys,
    param_get_key_time: pa_key_time,
    param_get_key_index: pa_key_index,
    param_delete_key: pa_delete_key,
    param_delete_all_keys: pa_delete_all_keys,
    param_copy: pa_copy,
    param_edit_begin: pa_edit_begin,
    param_edit_end: pa_edit_end,
};

// ----------------------------------------------------------------------- memory suite --

/// Bytes before each block: its size, so that free knows the layout.
const MEM_HEADER: usize = 16;

unsafe extern "C" fn mem_alloc(_: *mut c_void, n: usize, out: *mut *mut c_void) -> OfxStatus {
    if out.is_null() {
        return kOfxStatErrValue;
    }
    let Ok(layout) = std::alloc::Layout::from_size_align(n.saturating_add(MEM_HEADER), MEM_HEADER) else { return kOfxStatErrMemory };
    let p = std::alloc::alloc(layout);
    if p.is_null() {
        *out = std::ptr::null_mut();
        return kOfxStatErrMemory;
    }
    (p as *mut usize).write(n);
    *out = p.add(MEM_HEADER) as *mut c_void;
    kOfxStatOK
}

unsafe extern "C" fn mem_free(data: *mut c_void) -> OfxStatus {
    if data.is_null() {
        return kOfxStatOK;
    }
    let p = (data as *mut u8).sub(MEM_HEADER);
    let n = (p as *const usize).read();
    std::alloc::dealloc(p, std::alloc::Layout::from_size_align_unchecked(n + MEM_HEADER, MEM_HEADER));
    kOfxStatOK
}

static MEMORY_SUITE: OfxMemorySuiteV1 = OfxMemorySuiteV1 { memory_alloc: mem_alloc, memory_free: mem_free };

// ------------------------------------------------------------------ multi-thread suite --

thread_local! {
    /// (index, spawned by multiThread) of the current thread.
    static THREAD: Cell<(u32, bool)> = const { Cell::new((0, false)) };
}

/// Marks the current thread as one of the host's render threads, index `i` (its plug-in's
/// `multiThread` calls then run inline).
pub(crate) fn mark_spawned(i: u32) {
    THREAD.with(|t| t.set((i, true)));
}

/// The machine's logical processors (`GEAR_COMP_OFX_THREADS` caps it, for tests and measurements).
pub fn cpus() -> u32 {
    let n = std::thread::available_parallelism().map(|n| n.get() as u32).unwrap_or(1);
    match std::env::var("GEAR_COMP_OFX_THREADS").ok().and_then(|v| v.parse::<u32>().ok()) {
        Some(m) if m > 0 => n.min(m),
        _ => n,
    }
}

/// `multiThread`: `f(i, n, arg)` for every i of 0..n, on min(n, processors) threads of their
/// own, each taking the next index until none is left; returns once all have run. Called from
/// a thread `multiThread` spawned (the specification forbids it, some plug-ins do it), the
/// indices run in turn on that thread.
unsafe extern "C" fn mt_multi_thread(f: Option<OfxThreadFunctionV1>, n: c_uint, arg: *mut c_void) -> OfxStatus {
    let Some(f) = f else { return kOfxStatErrValue };
    let n = if n == 0 { cpus() } else { n };
    let nested = THREAD.with(|t| t.get().1);
    if n == 1 || nested {
        let before = THREAD.with(|t| t.get());
        for i in 0..n {
            THREAD.with(|t| t.set((i, nested)));
            f(i, n, arg);
        }
        THREAD.with(|t| t.set(before));
        return kOfxStatOK;
    }
    let arg = arg as usize;
    let next = AtomicUsize::new(0);
    let workers = n.min(cpus()).max(1);
    let spawned = std::thread::scope(|s| {
        let mut ok = true;
        for _ in 0..workers {
            let next = &next;
            let r = std::thread::Builder::new().spawn_scoped(s, move || loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n as usize {
                    break;
                }
                THREAD.with(|t| t.set((i as u32, true)));
                // SAFETY: the plug-in's function, called as the specification says
                unsafe { f(i as u32, n, arg as *mut c_void) };
            });
            ok &= r.is_ok();
        }
        ok
    });
    // a thread that could not start: what it would have run runs here
    if !spawned {
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n as usize {
                break;
            }
            f(i as u32, n, arg as *mut c_void);
        }
    }
    kOfxStatOK
}

unsafe extern "C" fn mt_num_cpus(out: *mut c_uint) -> OfxStatus {
    if out.is_null() {
        return kOfxStatErrValue;
    }
    *out = cpus();
    kOfxStatOK
}

unsafe extern "C" fn mt_index(out: *mut c_uint) -> OfxStatus {
    if out.is_null() {
        return kOfxStatErrValue;
    }
    *out = THREAD.with(|t| t.get().0);
    kOfxStatOK
}

unsafe extern "C" fn mt_is_spawned() -> c_int {
    THREAD.with(|t| t.get().1) as c_int
}

/// A recursive mutex: the thread that holds it may lock it again.
struct RecMutex {
    state: Mutex<(Option<std::thread::ThreadId>, u32)>,
    free: Condvar,
}

impl RecMutex {
    fn lock(&self, wait: bool) -> bool {
        let me = std::thread::current().id();
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            match st.0 {
                None => {
                    *st = (Some(me), 1);
                    return true;
                }
                Some(o) if o == me => {
                    st.1 += 1;
                    return true;
                }
                Some(_) if !wait => return false,
                Some(_) => st = self.free.wait(st).unwrap_or_else(|p| p.into_inner()),
            }
        }
    }

    fn unlock(&self) -> bool {
        let me = std::thread::current().id();
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if st.0 != Some(me) {
            return false;
        }
        st.1 -= 1;
        if st.1 == 0 {
            st.0 = None;
            self.free.notify_one();
        }
        true
    }
}

unsafe extern "C" fn mt_mutex_create(out: *mut OfxMutexHandle, lock_count: c_int) -> OfxStatus {
    if out.is_null() {
        return kOfxStatErrValue;
    }
    let m = Box::new(RecMutex { state: Mutex::new((None, 0)), free: Condvar::new() });
    for _ in 0..lock_count.max(0) {
        m.lock(true);
    }
    *out = Box::into_raw(m) as OfxMutexHandle;
    kOfxStatOK
}

unsafe extern "C" fn mt_mutex_destroy(m: OfxMutexHandle) -> OfxStatus {
    if m.is_null() {
        return kOfxStatErrBadHandle;
    }
    drop(Box::from_raw(m as *mut RecMutex));
    kOfxStatOK
}

unsafe extern "C" fn mt_mutex_lock(m: OfxMutexHandle) -> OfxStatus {
    if m.is_null() {
        return kOfxStatErrBadHandle;
    }
    (*(m as *const RecMutex)).lock(true);
    kOfxStatOK
}

unsafe extern "C" fn mt_mutex_unlock(m: OfxMutexHandle) -> OfxStatus {
    if m.is_null() {
        return kOfxStatErrBadHandle;
    }
    if (*(m as *const RecMutex)).unlock() {
        kOfxStatOK
    } else {
        kOfxStatFailed
    }
}

unsafe extern "C" fn mt_mutex_try_lock(m: OfxMutexHandle) -> OfxStatus {
    if m.is_null() {
        return kOfxStatErrBadHandle;
    }
    if (*(m as *const RecMutex)).lock(false) {
        kOfxStatOK
    } else {
        kOfxStatFailed
    }
}

static MULTI_THREAD_SUITE: OfxMultiThreadSuiteV1 = OfxMultiThreadSuiteV1 {
    multi_thread: mt_multi_thread,
    multi_thread_num_cpus: mt_num_cpus,
    multi_thread_index: mt_index,
    multi_thread_is_spawned_thread: mt_is_spawned,
    mutex_create: mt_mutex_create,
    mutex_destroy: mt_mutex_destroy,
    mutex_lock: mt_mutex_lock,
    mutex_unlock: mt_mutex_unlock,
    mutex_try_lock: mt_mutex_try_lock,
};

// ---------------------------------------------------------------------- message suite --

/// Messages of the plug-ins (formatted by shim.c) go to the host's standard error (the scan
/// keeps them with a failure) and, for an instance's, to that instance (shown on its node).
unsafe extern "C" fn msg_message(h: *mut c_void, persistent: c_int, kind: *const c_char, id: *const c_char, text: *const c_char) -> OfxStatus {
    let kind = cstr(kind).unwrap_or("");
    let text = if text.is_null() { String::new() } else { CStr::from_ptr(text).to_string_lossy().into_owned() };
    let short_kind = short(kind, "OfxMessage");
    eprintln!("plug-in message [{short_kind}] {}: {text}", cstr(id).unwrap_or(""));
    if let Some(e) = effect(h as OfxImageEffectHandle) {
        let mut rt = lock(&e.rt);
        if persistent != 0 {
            rt.persistent = Some((short_kind.clone(), text.clone()));
        }
        if kind != kOfxMessageLog {
            rt.messages.push(format!("{short_kind}: {text}"));
        }
    } else if persistent != 0 {
        return kOfxStatErrBadHandle;
    }
    if kind == kOfxMessageQuestion {
        kOfxStatReplyDefault
    } else {
        kOfxStatOK
    }
}

unsafe extern "C" fn msg_clear(h: *mut c_void) -> OfxStatus {
    match effect(h as OfxImageEffectHandle) {
        Some(e) => {
            lock(&e.rt).persistent = None;
            kOfxStatOK
        }
        None => kOfxStatErrBadHandle,
    }
}

static MESSAGE_SUITE_V1: OfxMessageSuiteV1 = OfxMessageSuiteV1 { message: adam_ofx_shim_message };
static MESSAGE_SUITE_V2: OfxMessageSuiteV2 = OfxMessageSuiteV2 {
    message: adam_ofx_shim_message,
    set_persistent_message: adam_ofx_shim_set_persistent_message,
    clear_persistent_message: msg_clear,
};

// ------------------------------------------------------------ progress, time line --

// no progress bar: the render is one step of the application's frame
unsafe extern "C" fn pr_start1(_: *mut c_void, _: *const c_char) -> OfxStatus {
    kOfxStatOK
}
unsafe extern "C" fn pr_start2(_: *mut c_void, _: *const c_char, _: *const c_char) -> OfxStatus {
    kOfxStatOK
}
unsafe extern "C" fn pr_update(_: *mut c_void, _: c_double) -> OfxStatus {
    kOfxStatOK
}
unsafe extern "C" fn pr_end(_: *mut c_void) -> OfxStatus {
    kOfxStatOK
}

static PROGRESS_SUITE_V1: OfxProgressSuiteV1 = OfxProgressSuiteV1 { progress_start: pr_start1, progress_update: pr_update, progress_end: pr_end };
static PROGRESS_SUITE_V2: OfxProgressSuiteV2 = OfxProgressSuiteV2 { progress_start: pr_start2, progress_update: pr_update, progress_end: pr_end };

unsafe extern "C" fn tl_get_time(h: *mut c_void, out: *mut c_double) -> OfxStatus {
    let Some(e) = effect(h as OfxImageEffectHandle) else { return kOfxStatErrBadHandle };
    if out.is_null() {
        return kOfxStatErrValue;
    }
    *out = lock(&e.rt).time;
    kOfxStatOK
}
// the application's time line is not moved by plug-ins
unsafe extern "C" fn tl_goto_time(_: *mut c_void, _: c_double) -> OfxStatus {
    kOfxStatErrUnsupported
}
unsafe extern "C" fn tl_bounds(h: *mut c_void, first: *mut c_double, last: *mut c_double) -> OfxStatus {
    let Some(e) = effect(h as OfxImageEffectHandle) else { return kOfxStatErrBadHandle };
    if first.is_null() || last.is_null() {
        return kOfxStatErrValue;
    }
    let r = lock(&e.rt).range;
    (*first, *last) = r;
    kOfxStatOK
}

static TIME_LINE_SUITE: OfxTimeLineSuiteV1 = OfxTimeLineSuiteV1 { get_time: tl_get_time, goto_time: tl_goto_time, get_time_bounds: tl_bounds };

// ------------------------------------------------------------------------------- host --

unsafe extern "C" fn fetch_suite(_host: OfxPropertySetHandle, name: *const c_char, version: c_int) -> *const c_void {
    let Some(name) = cstr(name) else { return std::ptr::null() };
    match (name, version) {
        (kOfxPropertySuite, 1) => &PROPERTY_SUITE as *const _ as *const c_void,
        (kOfxImageEffectSuite, 1) => &IMAGE_EFFECT_SUITE as *const _ as *const c_void,
        (kOfxParameterSuite, 1) => &PARAMETER_SUITE as *const _ as *const c_void,
        (kOfxMemorySuite, 1) => &MEMORY_SUITE as *const _ as *const c_void,
        (kOfxMultiThreadSuite, 1) => &MULTI_THREAD_SUITE as *const _ as *const c_void,
        (kOfxMessageSuite, 1) => &MESSAGE_SUITE_V1 as *const _ as *const c_void,
        (kOfxMessageSuite, 2) => &MESSAGE_SUITE_V2 as *const _ as *const c_void,
        (kOfxProgressSuite, 1) => &PROGRESS_SUITE_V1 as *const _ as *const c_void,
        (kOfxProgressSuite, 2) => &PROGRESS_SUITE_V2 as *const _ as *const c_void,
        (kOfxTimeLineSuite, 1) => &TIME_LINE_SUITE as *const _ as *const c_void,
        _ => std::ptr::null(),
    }
}

/// The version numbers of a version text: "0.3.0-beta.6" → [0, 3, 0].
fn version_numbers(v: &str) -> Vec<i32> {
    v.split(['-', '+']).next().unwrap_or("").split('.').map(|n| n.parse().unwrap_or(0)).collect()
}

/// The host's property set: Gear Comp, what it supports. Images are 32-bit float RGBA or alpha,
/// whole frames (no tiles), every clip of a node in the same format (no multi-resolution),
/// the frame being rendered only (no temporal access), no overlay, no GPU render.
fn host_props() -> Box<PropSet> {
    let p = PropSet::new();
    let version = env!("CARGO_PKG_VERSION");
    p.define_str(kOfxPropType, &[kOfxTypeImageEffectHost]);
    p.define_str(kOfxPropName, &[HOST_NAME]);
    p.define_str(kOfxPropLabel, &[HOST_LABEL]);
    p.define_int(kOfxPropVersion, &version_numbers(version));
    p.define_str(kOfxPropVersionLabel, &[version]);
    p.define_int(kOfxPropAPIVersion, &[1, 4]);
    p.define_ptr(kOfxPropHostOSHandle, &[0]);
    p.define_int(kOfxImageEffectHostPropIsBackground, &[0]);
    p.define_str(kOfxImageEffectHostPropNativeOrigin, &[kOfxHostNativeOriginBottomLeft]);
    p.define_int(kOfxImageEffectPropSupportsOverlays, &[0]);
    p.define_int(kOfxImageEffectPropSupportsMultiResolution, &[0]);
    p.define_int(kOfxImageEffectPropSupportsTiles, &[0]);
    p.define_int(kOfxImageEffectPropTemporalClipAccess, &[0]);
    p.define_str(kOfxImageEffectPropSupportedComponents, &[kOfxImageComponentRGBA, kOfxImageComponentAlpha]);
    p.define_str(kOfxImageEffectPropSupportedContexts, &HOSTED_CONTEXTS);
    p.define_str(kOfxImageEffectPropSupportedPixelDepths, &[kOfxBitDepthFloat]);
    p.define_int(kOfxImageEffectPropSupportsMultipleClipDepths, &[0]);
    p.define_int(kOfxImageEffectPropSupportsMultipleClipPARs, &[0]);
    p.define_int(kOfxImageEffectPropSetableFrameRate, &[0]);
    p.define_int(kOfxImageEffectPropSetableFielding, &[0]);
    p.define_int(kOfxImageEffectInstancePropSequentialRender, &[0]);
    p.define_str(kOfxImageEffectPropOpenGLRenderSupported, &["false"]);
    p.define_str(kOfxImageEffectPropCudaRenderSupported, &["false"]);
    p.define_str(kOfxImageEffectPropMetalRenderSupported, &["false"]);
    p.define_str(kOfxImageEffectPropOpenCLRenderSupported, &["false"]);
    p.define_str(kOfxImageEffectPropCPURenderSupported, &["true"]);
    p.define_int(kOfxParamHostPropSupportsCustomInteract, &[0]);
    p.define_int(kOfxParamHostPropSupportsStringAnimation, &[0]);
    p.define_int(kOfxParamHostPropSupportsChoiceAnimation, &[0]);
    p.define_int(kOfxParamHostPropSupportsStrChoiceAnimation, &[0]);
    p.define_int(kOfxParamHostPropSupportsBooleanAnimation, &[0]);
    p.define_int(kOfxParamHostPropSupportsCustomAnimation, &[0]);
    p.define_int(kOfxParamHostPropSupportsParametricAnimation, &[0]);
    p.define_int(kOfxParamHostPropMaxParameters, &[-1]);
    p.define_int(kOfxParamHostPropMaxPages, &[0]);
    p.define_int(kOfxParamHostPropPageRowColumnCount, &[0, 0]);
    p
}

/// The host given to plug-ins. It lives as long as the process (plug-ins keep its address).
pub struct Host {
    _props: Box<PropSet>,
    ofx: Box<OfxHost>,
}

impl Host {
    pub fn new() -> &'static Host {
        // SAFETY: Rust functions with the signatures shim.c declares
        unsafe { adam_ofx_shim_init(pv_shape, pv_get, pv_set, msg_message) };
        let props = host_props();
        let ofx = Box::new(OfxHost { host: props.handle(), fetch_suite });
        Box::leak(Box::new(Host { _props: props, ofx }))
    }

    pub fn ofx(&self) -> *mut OfxHost {
        &*self.ofx as *const OfxHost as *mut OfxHost
    }
}

// ----------------------------------------------------------------------- the describe pass --

/// The `.ofx.bundle` folder a binary is in (`X.ofx.bundle/Contents/<arch>/X.ofx`), if any.
pub fn bundle_of(binary: &Path) -> Option<PathBuf> {
    let b = binary.parent()?.parent()?.parent()?;
    b.file_name()?.to_str()?.to_lowercase().ends_with(".ofx.bundle").then(|| b.to_path_buf())
}

/// The plug-in binary, loaded (its dependencies looked for beside it on Windows).
pub fn load_library(path: &Path) -> Result<libloading::Library, String> {
    let path = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    #[cfg(windows)]
    let lib = unsafe {
        libloading::os::windows::Library::load_with_flags(&path, libloading::os::windows::LOAD_WITH_ALTERED_SEARCH_PATH)
            .map(libloading::Library::from)
    };
    #[cfg(not(windows))]
    let lib = unsafe { libloading::Library::new(&path) };
    lib.map_err(|e| format!("cannot load {}: {e}", path.display()))
}

/// What became of one plug-in of a binary.
pub enum Outcome {
    Described(Box<PluginDesc>),
    Failed { index: usize, id: String, reason: String },
}

/// Calls an action of a plug-in.
pub(crate) unsafe fn action(entry: OfxPluginEntryPoint, name: &str, handle: *const c_void, in_args: Option<&PropSet>) -> OfxStatus {
    action_io(entry, name, handle, in_args, None)
}

/// Calls an action of a plug-in, with its out arguments.
pub(crate) unsafe fn action_io(
    entry: OfxPluginEntryPoint,
    name: &str,
    handle: *const c_void,
    in_args: Option<&PropSet>,
    out_args: Option<&PropSet>,
) -> OfxStatus {
    let name = CString::new(name).unwrap_or_default();
    entry(
        name.as_ptr(),
        handle,
        in_args.map(|p| p.handle()).unwrap_or(std::ptr::null_mut()),
        out_args.map(|p| p.handle()).unwrap_or(std::ptr::null_mut()),
    )
}

/// An action's status as success (OK, or "do the default") or the reason it failed.
pub(crate) fn ok(what: &str, s: OfxStatus) -> Result<(), String> {
    match s {
        kOfxStatOK | kOfxStatReplyDefault => Ok(()),
        kOfxStatErrMissingHostFeature => Err(format!("{what}: the plug-in needs a host feature Gear Comp does not offer ({})", status_name(s))),
        kOfxStatUnlicensed => Err(format!("{what}: the plug-in is not licensed on this computer ({})", status_name(s))),
        s => Err(format!("{what} failed ({})", status_name(s))),
    }
}

/// Loads `binary` and describes its plug-ins (all of them, or only plug-in `only`). Err: the
/// binary itself cannot be used (not loadable, not a plug-in binary, its host setup refused).
///
/// # Safety
/// Runs the plug-ins' code in this process: call it from `gear-comp-ofx-host` only.
pub unsafe fn describe_binary(binary: &Path, only: Option<usize>) -> Result<Vec<Outcome>, String> {
    let lib = load_library(binary)?;
    // the binary stays loaded until the process ends (plug-ins keep pointers into it, and some
    // misbehave when unloaded)
    let lib: &'static libloading::Library = Box::leak(Box::new(lib));
    let count: libloading::Symbol<OfxGetNumberOfPluginsFn> =
        lib.get(SYM_GET_NUMBER_OF_PLUGINS).map_err(|_| "not an OFX plug-in binary (no OfxGetNumberOfPlugins)".to_string())?;
    let get: libloading::Symbol<OfxGetPluginFn> = lib.get(SYM_GET_PLUGIN).map_err(|_| "not an OFX plug-in binary (no OfxGetPlugin)".to_string())?;
    let host = Host::new();
    if let Ok(set_host) = lib.get::<OfxSetHostFn>(SYM_SET_HOST) {
        let s = set_host(host.ofx());
        if s != kOfxStatOK {
            return Err(format!("OfxSetHost refused Gear Comp ({})", status_name(s)));
        }
    }
    let n = count();
    if n < 0 {
        return Err(format!("OfxGetNumberOfPlugins returned {n}"));
    }
    let bundle = bundle_of(binary).map(|b| b.display().to_string()).unwrap_or_default();
    let file_path = if bundle.is_empty() { binary.parent().map(|p| p.display().to_string()).unwrap_or_default() } else { bundle.clone() };
    let mut out = Vec::new();
    for i in 0..n as usize {
        if only.is_some_and(|o| o != i) {
            continue;
        }
        let plugin = get(i as c_int);
        if plugin.is_null() {
            out.push(Outcome::Failed { index: i, id: String::new(), reason: "OfxGetPlugin returned nothing".into() });
            continue;
        }
        let plugin = &*plugin;
        let id = cstr(plugin.plugin_identifier).unwrap_or("").to_string();
        let api = cstr(plugin.plugin_api).unwrap_or("");
        if api != kOfxImageEffectPluginApi {
            out.push(Outcome::Failed { index: i, id, reason: format!("API {api} is not an image effect") });
            continue;
        }
        if plugin.api_version != kOfxImageEffectPluginApiVersion {
            out.push(Outcome::Failed {
                index: i,
                id,
                reason: format!("image effect API version {} (Gear Comp hosts version 1)", plugin.api_version),
            });
            continue;
        }
        let Some(entry) = plugin.main_entry else {
            out.push(Outcome::Failed { index: i, id, reason: "no main entry point".into() });
            continue;
        };
        if let Some(set_host) = plugin.set_host {
            set_host(host.ofx());
        }
        let mut desc = PluginDesc {
            id: id.clone(),
            version_major: plugin.plugin_version_major,
            version_minor: plugin.plugin_version_minor,
            index: i,
            bundle_path: bundle.clone(),
            binary_path: binary.display().to_string(),
            ..Default::default()
        };
        match describe_one(entry, &file_path, &mut desc) {
            Ok(()) => out.push(Outcome::Described(Box::new(desc))),
            Err(reason) => out.push(Outcome::Failed { index: i, id, reason }),
        }
    }
    Ok(out)
}

/// Load, Describe, DescribeInContext for each hosted context, Unload.
pub(crate) unsafe fn describe_one(entry: OfxPluginEntryPoint, file_path: &str, desc: &mut PluginDesc) -> Result<(), String> {
    ok("Load", action(entry, kOfxActionLoad, std::ptr::null(), None))?;
    let r = describe_loaded(entry, file_path, desc);
    let unload = action(entry, kOfxActionUnload, std::ptr::null(), None);
    r?;
    if unload != kOfxStatOK && unload != kOfxStatReplyDefault {
        eprintln!("{}: Unload returned {}", desc.id, status_name(unload));
    }
    Ok(())
}

unsafe fn describe_loaded(entry: OfxPluginEntryPoint, file_path: &str, desc: &mut PluginDesc) -> Result<(), String> {
    let base = Effect::new(descriptor_props(file_path));
    ok("Describe", action(entry, kOfxActionDescribe, base.handle(), None))?;
    let p = &base.props;
    desc.label = [kOfxPropLabel, kOfxPropLongLabel, kOfxPropShortLabel]
        .iter()
        .filter_map(|k| p.get_str(k))
        .find(|s| !s.trim().is_empty())
        .unwrap_or_else(|| desc.id.clone());
    desc.grouping = p.get_str(kOfxImageEffectPluginPropGrouping).unwrap_or_default();
    desc.description = p.get_str(kOfxPropPluginDescription).unwrap_or_default();
    desc.supports_tiles = p.get_int(kOfxImageEffectPropSupportsTiles).unwrap_or(1) != 0;
    desc.thread_safety = short(&p.get_str(kOfxImageEffectPluginRenderThreadSafety).unwrap_or_default(), "OfxImageEffectRender");
    desc.host_frame_threading = p.get_int(kOfxImageEffectPluginPropHostFrameThreading).unwrap_or(1) != 0;
    desc.pixel_depths = p.get_strs(kOfxImageEffectPropSupportedPixelDepths).iter().map(|d| short(d, "OfxBitDepth")).collect();
    desc.gpu_render_flags = GpuFlags {
        opengl: p.get_str(kOfxImageEffectPropOpenGLRenderSupported).unwrap_or_default(),
        cuda: p.get_str(kOfxImageEffectPropCudaRenderSupported).unwrap_or_default(),
        metal: p.get_str(kOfxImageEffectPropMetalRenderSupported).unwrap_or_default(),
        opencl: p.get_str(kOfxImageEffectPropOpenCLRenderSupported).unwrap_or_default(),
    };
    let supported = p.get_strs(kOfxImageEffectPropSupportedContexts);
    let mut errors = Vec::new();
    for ctx in HOSTED_CONTEXTS {
        if !supported.iter().any(|s| s == ctx) {
            continue;
        }
        // each context is described on a fresh copy of the descriptor
        let d = Effect::new(base.props.duplicate());
        let args = PropSet::new();
        args.define_str(kOfxImageEffectPropContext, &[ctx]);
        let s = action(entry, kOfxImageEffectActionDescribeInContext, d.handle(), Some(&args));
        let name = short(ctx, "OfxImageEffectContext");
        if let Err(e) = ok(&format!("DescribeInContext {name}"), s) {
            errors.push(e);
            continue;
        }
        if desc.contexts.is_empty() {
            desc.context = name.clone();
            read_clips_and_params(&d, desc);
        }
        desc.contexts.push(name);
    }
    if desc.contexts.is_empty() {
        return Err(if errors.is_empty() {
            format!(
                "no context Gear Comp hosts (it supports {})",
                supported.iter().map(|s| short(s, "OfxImageEffectContext")).collect::<Vec<_>>().join(", ")
            )
        } else {
            errors.join("; ")
        });
    }
    Ok(())
}

/// A property as JSON: one value as itself, several as a list; None when absent or empty.
fn json_of(v: Option<Values>, boolean: bool) -> serde_json::Value {
    let Some(v) = v.filter(|v| !v.is_empty()) else { return serde_json::Value::Null };
    if boolean {
        if let Values::Int(i) = &v {
            return serde_json::Value::Bool(i[0] != 0);
        }
    }
    let j = v.to_json();
    match j {
        serde_json::Value::Array(mut a) if a.len() == 1 => a.remove(0),
        j => j,
    }
}

fn read_clips_and_params(d: &Effect, desc: &mut PluginDesc) {
    let clips = d.clips.lock().unwrap_or_else(|p| p.into_inner());
    desc.clips = clips
        .iter()
        .map(|c| ClipDesc {
            name: c.name.clone(),
            optional: c.props.get_int(kOfxImageClipPropOptional).unwrap_or(0) != 0,
            is_mask: c.props.get_int(kOfxImageClipPropIsMask).unwrap_or(0) != 0,
            components: c.props.get_strs(kOfxImageEffectPropSupportedComponents).iter().map(|s| short(s, "OfxImageComponent")).collect(),
        })
        .collect();
    let params = d.params.params.lock().unwrap_or_else(|p| p.into_inner());
    // the page that lists each parameter
    let mut page_of = std::collections::HashMap::new();
    for p in params.iter().filter(|p| p.kind == kOfxParamTypePage) {
        for child in p.props.get_strs(kOfxParamPropPageChild) {
            page_of.entry(child).or_insert_with(|| p.name.clone());
        }
    }
    desc.params = params
        .iter()
        .map(|p| {
            let pr = &p.props;
            let valued = param_shape(&p.kind).is_some_and(|(dim, _)| dim > 0);
            let boolean = p.kind == kOfxParamTypeBoolean;
            let number = |k: &str| if valued && !boolean { json_of(pr.get(k), false) } else { serde_json::Value::Null };
            ParamDesc {
                name: p.name.clone(),
                kind: short(&p.kind, "OfxParamType"),
                label: [kOfxPropLabel, kOfxPropLongLabel, kOfxPropShortLabel]
                    .iter()
                    .filter_map(|k| pr.get_str(k))
                    .find(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| p.name.clone()),
                hint: pr.get_str(kOfxParamPropHint).unwrap_or_default(),
                default: if valued { json_of(pr.get(kOfxParamPropDefault), boolean) } else { serde_json::Value::Null },
                min: number(kOfxParamPropMin),
                max: number(kOfxParamPropMax),
                display_min: number(kOfxParamPropDisplayMin),
                display_max: number(kOfxParamPropDisplayMax),
                options: pr.get_strs(kOfxParamPropChoiceOption),
                parent: pr.get_str(kOfxParamPropParent).unwrap_or_default(),
                page: page_of.get(&p.name).cloned().unwrap_or_default(),
                animates: valued && pr.get_int(kOfxParamPropAnimates).unwrap_or(0) != 0,
                secret: pr.get_int(kOfxParamPropSecret).unwrap_or(0) != 0,
            }
        })
        .collect();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_from_text() {
        assert_eq!(version_numbers("0.3.0-beta.6"), vec![0, 3, 0]);
        assert_eq!(version_numbers("1.2"), vec![1, 2]);
    }

    #[test]
    fn bundle_of_binary() {
        let b = Path::new("/x/Plugins/Blur.ofx.bundle/Contents/Linux-x86-64/Blur.ofx");
        assert_eq!(bundle_of(b), Some(PathBuf::from("/x/Plugins/Blur.ofx.bundle")));
        assert_eq!(bundle_of(Path::new("/x/Blur.ofx")), None);
    }

    /// The suites the host offers, and none it does not.
    #[test]
    fn fetch_suite_known_only() {
        let host = Host::new();
        unsafe {
            let h = (*host.ofx()).host;
            let f = (*host.ofx()).fetch_suite;
            for (name, v) in [
                ("OfxPropertySuite", 1),
                ("OfxImageEffectSuite", 1),
                ("OfxParameterSuite", 1),
                ("OfxMemorySuite", 1),
                ("OfxMultiThreadSuite", 1),
                ("OfxMessageSuite", 1),
                ("OfxMessageSuite", 2),
                ("OfxProgressSuite", 1),
                ("OfxProgressSuite", 2),
                ("OfxTimeLineSuite", 1),
            ] {
                let n = CString::new(name).unwrap();
                assert!(!f(h, n.as_ptr(), v).is_null(), "{name}");
            }
            let n = CString::new("OfxInteractSuite").unwrap();
            assert!(f(h, n.as_ptr(), 1).is_null());
            let n = CString::new("OfxPropertySuite").unwrap();
            assert!(f(h, n.as_ptr(), 2).is_null());
            let ps = PropSet::from_handle(h).unwrap();
            assert_eq!(ps.get_str(kOfxPropName).as_deref(), Some(HOST_NAME));
        }
    }

    #[test]
    fn memory_and_mutex() {
        unsafe {
            let mut p = std::ptr::null_mut();
            assert_eq!(mem_alloc(std::ptr::null_mut(), 100, &mut p), kOfxStatOK);
            std::ptr::write_bytes(p as *mut u8, 7, 100);
            assert_eq!(mem_free(p), kOfxStatOK);
            let mut m = std::ptr::null_mut();
            assert_eq!(mt_mutex_create(&mut m, 0), kOfxStatOK);
            assert_eq!(mt_mutex_lock(m), kOfxStatOK);
            assert_eq!(mt_mutex_try_lock(m), kOfxStatOK);
            assert_eq!(mt_mutex_unlock(m), kOfxStatOK);
            assert_eq!(mt_mutex_unlock(m), kOfxStatOK);
            assert_eq!(mt_mutex_unlock(m), kOfxStatFailed);
            assert_eq!(mt_mutex_destroy(m), kOfxStatOK);
        }
    }

    /// multiThread runs every index once, on several threads, and its threads know their index.
    #[test]
    fn multi_thread_runs_every_index() {
        use std::sync::atomic::AtomicU32;
        struct Seen {
            hits: Vec<AtomicU32>,
            spawned: AtomicU32,
            threads: Mutex<std::collections::HashSet<std::thread::ThreadId>>,
        }
        unsafe extern "C" fn work(i: c_uint, n: c_uint, arg: *mut c_void) {
            let s = &*(arg as *const Seen);
            assert_eq!(n as usize, s.hits.len());
            s.hits[i as usize].fetch_add(1, Ordering::Relaxed);
            let mut idx = 0;
            mt_index(&mut idx);
            assert_eq!(idx, i);
            s.spawned.fetch_add(mt_is_spawned() as u32, Ordering::Relaxed);
            s.threads.lock().unwrap().insert(std::thread::current().id());
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let n = 64u32;
        let seen = Seen { hits: (0..n).map(|_| AtomicU32::new(0)).collect(), spawned: AtomicU32::new(0), threads: Mutex::new(Default::default()) };
        unsafe { assert_eq!(mt_multi_thread(Some(work), n, &seen as *const Seen as *mut c_void), kOfxStatOK) };
        assert!(seen.hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
        assert_eq!(seen.spawned.load(Ordering::Relaxed), n);
        let threads = seen.threads.lock().unwrap().len();
        assert!(threads > 1 || cpus() == 1, "{threads} thread(s)");
        assert!(threads <= cpus() as usize);
        assert_eq!(unsafe { mt_is_spawned() }, 0);
    }

    /// A parameter's value at a time between two samples of its animation.
    #[test]
    fn animation_samples() {
        let a = Anim { first: 10.0, samples: vec![vec![0.0], vec![2.0], vec![4.0]], keys: vec![10.0, 12.0] };
        assert_eq!(a.at(9.0), Some(vec![0.0]));
        assert_eq!(a.at(10.5), Some(vec![1.0]));
        assert_eq!(a.at(12.0), Some(vec![4.0]));
        assert_eq!(a.at(20.0), Some(vec![4.0]));
    }
}
