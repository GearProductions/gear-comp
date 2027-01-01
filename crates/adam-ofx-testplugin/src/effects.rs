//! Test plug-ins that render, for the end-to-end tests of adam-ofx (pixels, parameter values
//! through the variadic suite functions, messages, crashes and hangs during a render).
//!
//! - `fr.gearproductions.test.GainOffset` (Filter): out = src × gain + offset (RGBA), when `on`;
//!   rows split with the multi-thread suite. Its `behaviour` choice makes a render crash, hang,
//!   fail with a persistent message, report every parameter's value in a message, or take two
//!   seconds.
//!   InstanceChanged on `gain` above 100 writes "big" into its `label` string.
//! - `fr.gearproductions.test.Blend` (General): out = Source × (1 − k) + Other × k, with
//!   k = mix × the optional alpha `Mask` (1 without it). Fully thread safe, threaded by the host
//!   (bands of rows rendered together).

use crate::{is, OfxHost, HOST, MISSING_HOST_FEATURE, OK, REPLY_DEFAULT};
use std::ffi::{c_char, c_double, c_int, c_uint, c_void, CStr};
use std::sync::atomic::Ordering;

type Status = c_int;
type Handle = *mut c_void;
const FAILED: Status = 1;

macro_rules! c {
    ($s:expr) => {
        concat!($s, "\0").as_ptr() as *const c_char
    };
}

#[repr(C)]
struct PropertySuite {
    set_pointer: unsafe extern "C" fn(Handle, *const c_char, c_int, *mut c_void) -> Status,
    set_string: unsafe extern "C" fn(Handle, *const c_char, c_int, *const c_char) -> Status,
    set_double: unsafe extern "C" fn(Handle, *const c_char, c_int, c_double) -> Status,
    set_int: unsafe extern "C" fn(Handle, *const c_char, c_int, c_int) -> Status,
    set_pointer_n: unsafe extern "C" fn(Handle, *const c_char, c_int, *const *mut c_void) -> Status,
    set_string_n: unsafe extern "C" fn(Handle, *const c_char, c_int, *const *const c_char) -> Status,
    set_double_n: unsafe extern "C" fn(Handle, *const c_char, c_int, *const c_double) -> Status,
    set_int_n: unsafe extern "C" fn(Handle, *const c_char, c_int, *const c_int) -> Status,
    get_pointer: unsafe extern "C" fn(Handle, *const c_char, c_int, *mut *mut c_void) -> Status,
    get_string: unsafe extern "C" fn(Handle, *const c_char, c_int, *mut *mut c_char) -> Status,
    get_double: unsafe extern "C" fn(Handle, *const c_char, c_int, *mut c_double) -> Status,
    get_int: unsafe extern "C" fn(Handle, *const c_char, c_int, *mut c_int) -> Status,
    get_pointer_n: unsafe extern "C" fn(Handle, *const c_char, c_int, *mut *mut c_void) -> Status,
    get_string_n: unsafe extern "C" fn(Handle, *const c_char, c_int, *mut *mut c_char) -> Status,
    get_double_n: unsafe extern "C" fn(Handle, *const c_char, c_int, *mut c_double) -> Status,
    get_int_n: unsafe extern "C" fn(Handle, *const c_char, c_int, *mut c_int) -> Status,
    reset: unsafe extern "C" fn(Handle, *const c_char) -> Status,
    get_dimension: unsafe extern "C" fn(Handle, *const c_char, *mut c_int) -> Status,
}

#[repr(C)]
struct RectD {
    x1: c_double,
    y1: c_double,
    x2: c_double,
    y2: c_double,
}

#[repr(C)]
struct ImageEffectSuite {
    get_property_set: unsafe extern "C" fn(Handle, *mut Handle) -> Status,
    get_param_set: unsafe extern "C" fn(Handle, *mut Handle) -> Status,
    clip_define: unsafe extern "C" fn(Handle, *const c_char, *mut Handle) -> Status,
    clip_get_handle: unsafe extern "C" fn(Handle, *const c_char, *mut Handle, *mut Handle) -> Status,
    clip_get_property_set: unsafe extern "C" fn(Handle, *mut Handle) -> Status,
    clip_get_image: unsafe extern "C" fn(Handle, c_double, *const RectD, *mut Handle) -> Status,
    clip_release_image: unsafe extern "C" fn(Handle) -> Status,
    clip_get_region_of_definition: unsafe extern "C" fn(Handle, c_double, *mut RectD) -> Status,
    abort: unsafe extern "C" fn(Handle) -> c_int,
    image_memory_alloc: unsafe extern "C" fn(Handle, usize, *mut Handle) -> Status,
    image_memory_free: unsafe extern "C" fn(Handle) -> Status,
    image_memory_lock: unsafe extern "C" fn(Handle, *mut *mut c_void) -> Status,
    image_memory_unlock: unsafe extern "C" fn(Handle) -> Status,
}

#[repr(C)]
struct ParameterSuite {
    param_define: unsafe extern "C" fn(Handle, *const c_char, *const c_char, *mut Handle) -> Status,
    param_get_handle: unsafe extern "C" fn(Handle, *const c_char, *mut Handle, *mut Handle) -> Status,
    param_set_get_property_set: unsafe extern "C" fn(Handle, *mut Handle) -> Status,
    param_get_property_set: unsafe extern "C" fn(Handle, *mut Handle) -> Status,
    param_get_value: unsafe extern "C" fn(Handle, ...) -> Status,
    param_get_value_at_time: unsafe extern "C" fn(Handle, c_double, ...) -> Status,
    param_get_derivative: unsafe extern "C" fn(Handle, c_double, ...) -> Status,
    param_get_integral: unsafe extern "C" fn(Handle, c_double, c_double, ...) -> Status,
    param_set_value: unsafe extern "C" fn(Handle, ...) -> Status,
    param_set_value_at_time: unsafe extern "C" fn(Handle, c_double, ...) -> Status,
    param_get_num_keys: unsafe extern "C" fn(Handle, *mut c_uint) -> Status,
    param_get_key_time: unsafe extern "C" fn(Handle, c_uint, *mut c_double) -> Status,
    param_get_key_index: unsafe extern "C" fn(Handle, c_double, c_int, *mut c_int) -> Status,
    param_delete_key: unsafe extern "C" fn(Handle, c_double) -> Status,
    param_delete_all_keys: unsafe extern "C" fn(Handle) -> Status,
    param_copy: unsafe extern "C" fn(Handle, Handle, c_double, *const c_void) -> Status,
    param_edit_begin: unsafe extern "C" fn(Handle, *const c_char) -> Status,
    param_edit_end: unsafe extern "C" fn(Handle) -> Status,
}

type ThreadFn = unsafe extern "C" fn(c_uint, c_uint, *mut c_void);

#[repr(C)]
struct MultiThreadSuite {
    multi_thread: unsafe extern "C" fn(Option<ThreadFn>, c_uint, *mut c_void) -> Status,
    num_cpus: unsafe extern "C" fn(*mut c_uint) -> Status,
    index: unsafe extern "C" fn(*mut c_uint) -> Status,
    is_spawned: unsafe extern "C" fn() -> c_int,
    // the mutex functions are not used here
}

#[repr(C)]
struct MessageSuiteV2 {
    message: unsafe extern "C" fn(Handle, *const c_char, *const c_char, *const c_char, ...) -> Status,
    set_persistent_message: unsafe extern "C" fn(Handle, *const c_char, *const c_char, *const c_char, ...) -> Status,
    clear_persistent_message: unsafe extern "C" fn(Handle) -> Status,
}

struct Suites {
    ps: &'static PropertySuite,
    ie: &'static ImageEffectSuite,
    pa: &'static ParameterSuite,
    mt: &'static MultiThreadSuite,
    msg: &'static MessageSuiteV2,
    host: Handle,
}

unsafe fn suites() -> Option<Suites> {
    let h: *mut OfxHost = HOST.load(Ordering::SeqCst);
    if h.is_null() {
        return None;
    }
    let f = |name: *const c_char, v: c_int| ((*h).fetch_suite)((*h).host, name, v);
    Some(Suites {
        ps: (f(c!("OfxPropertySuite"), 1) as *const PropertySuite).as_ref()?,
        ie: (f(c!("OfxImageEffectSuite"), 1) as *const ImageEffectSuite).as_ref()?,
        pa: (f(c!("OfxParameterSuite"), 1) as *const ParameterSuite).as_ref()?,
        mt: (f(c!("OfxMultiThreadSuite"), 1) as *const MultiThreadSuite).as_ref()?,
        msg: (f(c!("OfxMessageSuite"), 2) as *const MessageSuiteV2).as_ref()?,
        host: (*h).host,
    })
}

unsafe fn define(s: &Suites, params: Handle, kind: *const c_char, name: *const c_char, label: *const c_char) -> Handle {
    let mut p: Handle = std::ptr::null_mut();
    (s.pa.param_define)(params, kind, name, &mut p);
    (s.ps.set_string)(p, c!("OfxPropLabel"), 0, label);
    p
}

unsafe fn describe_common(s: &Suites, effect: Handle, label: *const c_char, contexts: &[*const c_char]) -> Status {
    let mut props: Handle = std::ptr::null_mut();
    if (s.ie.get_property_set)(effect, &mut props) != OK {
        return FAILED;
    }
    (s.ps.set_string)(props, c!("OfxPropLabel"), 0, label);
    (s.ps.set_string)(props, c!("OfxImageEffectPluginPropGrouping"), 0, c!("Gear Test/Render"));
    (s.ps.set_string_n)(props, c!("OfxImageEffectPropSupportedContexts"), contexts.len() as c_int, contexts.as_ptr());
    (s.ps.set_string)(props, c!("OfxImageEffectPropSupportedPixelDepths"), 0, c!("OfxBitDepthFloat"));
    (s.ps.set_int)(props, c!("OfxImageEffectPropSupportsTiles"), 0, 0);
    (s.ps.set_int)(props, c!("OfxImageEffectPropSupportsMultiResolution"), 0, 0);
    (s.ps.set_string)(props, c!("OfxImageEffectPluginRenderThreadSafety"), 0, c!("OfxImageEffectRenderInstanceSafe"));
    OK
}

/// A fetched image: its pixels and layout.
struct Img {
    handle: Handle,
    data: *mut f32,
    bounds: [c_int; 4],
    row_bytes: c_int,
    comps: usize,
}

impl Img {
    unsafe fn px(&self, x: c_int, y: c_int) -> *mut f32 {
        (self.data as *mut u8).offset((y - self.bounds[1]) as isize * self.row_bytes as isize).add((x - self.bounds[0]) as usize * self.comps * 4)
            as *mut f32
    }
}

unsafe fn image(s: &Suites, effect: Handle, clip: *const c_char, time: f64) -> Option<Img> {
    let mut ch: Handle = std::ptr::null_mut();
    if (s.ie.clip_get_handle)(effect, clip, &mut ch, std::ptr::null_mut()) != OK {
        return None;
    }
    let mut ih: Handle = std::ptr::null_mut();
    if (s.ie.clip_get_image)(ch, time, std::ptr::null(), &mut ih) != OK {
        return None;
    }
    let mut data: *mut c_void = std::ptr::null_mut();
    (s.ps.get_pointer)(ih, c!("OfxImagePropData"), 0, &mut data);
    let mut b = [0 as c_int; 4];
    (s.ps.get_int_n)(ih, c!("OfxImagePropBounds"), 4, b.as_mut_ptr());
    let mut rb: c_int = 0;
    (s.ps.get_int)(ih, c!("OfxImagePropRowBytes"), 0, &mut rb);
    let mut comp: *mut c_char = std::ptr::null_mut();
    (s.ps.get_string)(ih, c!("OfxImageEffectPropComponents"), 0, &mut comp);
    let comps = if !comp.is_null() && CStr::from_ptr(comp).to_bytes() == b"OfxImageComponentAlpha" { 1 } else { 4 };
    Some(Img { handle: ih, data: data as *mut f32, bounds: b, row_bytes: rb, comps })
}

unsafe fn param(s: &Suites, effect: Handle, name: *const c_char) -> Handle {
    let mut ps: Handle = std::ptr::null_mut();
    (s.ie.get_param_set)(effect, &mut ps);
    let mut h: Handle = std::ptr::null_mut();
    (s.pa.param_get_handle)(ps, name, &mut h, std::ptr::null_mut());
    h
}

unsafe fn get_double(s: &Suites, effect: Handle, name: *const c_char, t: f64) -> f64 {
    let mut v: c_double = 0.0;
    (s.pa.param_get_value_at_time)(param(s, effect, name), t, &mut v as *mut c_double);
    v
}

unsafe fn get_int(s: &Suites, effect: Handle, name: *const c_char, t: f64) -> c_int {
    let mut v: c_int = 0;
    (s.pa.param_get_value_at_time)(param(s, effect, name), t, &mut v as *mut c_int);
    v
}

/// The render window and time of a Render action.
unsafe fn render_args(s: &Suites, in_args: Handle) -> (f64, [c_int; 4]) {
    let mut t: c_double = 0.0;
    (s.ps.get_double)(in_args, c!("OfxPropTime"), 0, &mut t);
    let mut w = [0 as c_int; 4];
    (s.ps.get_int_n)(in_args, c!("OfxImageEffectPropRenderWindow"), 4, w.as_mut_ptr());
    (t, w)
}

/// What the row workers share.
struct Rows {
    src: *const Img,
    dst: *const Img,
    window: [c_int; 4],
    gain: f32,
    offset: [f32; 4],
}

unsafe extern "C" fn gain_rows(i: c_uint, n: c_uint, arg: *mut c_void) {
    let r = &*(arg as *const Rows);
    let (src, dst) = (&*r.src, &*r.dst);
    let [x1, y1, x2, y2] = r.window;
    let rows = (y2 - y1) as u32;
    let (a, b) = (y1 + (rows * i / n) as c_int, y1 + (rows * (i + 1) / n) as c_int);
    for y in a..b {
        for x in x1..x2 {
            let s = src.px(x, y);
            let d = dst.px(x, y);
            for c in 0..4 {
                *d.add(c) = *s.add(c) * r.gain + r.offset[c];
            }
        }
    }
}

pub unsafe extern "C" fn gain_offset_main(action: *const c_char, handle: *const c_void, in_args: Handle, _out: Handle) -> Status {
    let Some(s) = suites() else { return MISSING_HOST_FEATURE };
    let effect = handle as Handle;
    if is(action, "OfxActionLoad") || is(action, "OfxActionUnload") || is(action, "OfxActionCreateInstance") || is(action, "OfxActionDestroyInstance")
    {
        return OK;
    }
    if is(action, "OfxActionDescribe") {
        return describe_common(&s, effect, c!("Gain Offset"), &[c!("OfxImageEffectContextFilter")]);
    }
    if is(action, "OfxImageEffectActionDescribeInContext") {
        let mut clip: Handle = std::ptr::null_mut();
        (s.ie.clip_define)(effect, c!("Output"), &mut clip);
        (s.ps.set_string)(clip, c!("OfxImageEffectPropSupportedComponents"), 0, c!("OfxImageComponentRGBA"));
        (s.ie.clip_define)(effect, c!("Source"), &mut clip);
        (s.ps.set_string)(clip, c!("OfxImageEffectPropSupportedComponents"), 0, c!("OfxImageComponentRGBA"));
        let mut params: Handle = std::ptr::null_mut();
        (s.ie.get_param_set)(effect, &mut params);
        let p = define(&s, params, c!("OfxParamTypeDouble"), c!("gain"), c!("Gain"));
        (s.ps.set_double)(p, c!("OfxParamPropDefault"), 0, 1.0);
        (s.ps.set_double)(p, c!("OfxParamPropDisplayMin"), 0, 0.0);
        (s.ps.set_double)(p, c!("OfxParamPropDisplayMax"), 0, 4.0);
        let p = define(&s, params, c!("OfxParamTypeRGBA"), c!("offset"), c!("Offset"));
        (s.ps.set_double_n)(p, c!("OfxParamPropDefault"), 4, [0.0, 0.0, 0.0, 0.0].as_ptr());
        let p = define(&s, params, c!("OfxParamTypeBoolean"), c!("on"), c!("On"));
        (s.ps.set_int)(p, c!("OfxParamPropDefault"), 0, 1);
        let p = define(&s, params, c!("OfxParamTypeInteger"), c!("count"), c!("Count"));
        (s.ps.set_int)(p, c!("OfxParamPropDefault"), 0, 3);
        (s.ps.set_int)(p, c!("OfxParamPropMin"), 0, 0);
        (s.ps.set_int)(p, c!("OfxParamPropMax"), 0, 10);
        let p = define(&s, params, c!("OfxParamTypeDouble2D"), c!("pos"), c!("Position"));
        (s.ps.set_double_n)(p, c!("OfxParamPropDefault"), 2, [0.5, 0.25].as_ptr());
        let p = define(&s, params, c!("OfxParamTypeInteger2D"), c!("ipos"), c!("Pixel"));
        (s.ps.set_int_n)(p, c!("OfxParamPropDefault"), 2, [4, 5].as_ptr());
        let p = define(&s, params, c!("OfxParamTypeRGB"), c!("rgb"), c!("Colour"));
        (s.ps.set_double_n)(p, c!("OfxParamPropDefault"), 3, [0.1, 0.2, 0.3].as_ptr());
        let p = define(&s, params, c!("OfxParamTypeString"), c!("label"), c!("Label"));
        (s.ps.set_string)(p, c!("OfxParamPropDefault"), 0, c!("plain"));
        let p = define(&s, params, c!("OfxParamTypeChoice"), c!("behaviour"), c!("Behaviour"));
        for (i, o) in [c!("Normal"), c!("Crash"), c!("Hang"), c!("Fail"), c!("Report"), c!("Slow")].iter().enumerate() {
            (s.ps.set_string)(p, c!("OfxParamPropChoiceOption"), i as c_int, *o);
        }
        return OK;
    }
    if is(action, "OfxActionInstanceChanged") {
        // a gain above 100 is "big": the plug-in writes its label
        let mut name: *mut c_char = std::ptr::null_mut();
        (s.ps.get_string)(in_args, c!("OfxPropName"), 0, &mut name);
        if !name.is_null() && CStr::from_ptr(name).to_bytes() == b"gain" {
            let mut g: c_double = 0.0;
            (s.pa.param_get_value)(param(&s, effect, c!("gain")), &mut g as *mut c_double);
            if g > 100.0 {
                (s.pa.param_set_value)(param(&s, effect, c!("label")), c!("big"));
            }
        }
        return OK;
    }
    if is(action, "OfxImageEffectActionRender") {
        let (t, window) = render_args(&s, in_args);
        match get_int(&s, effect, c!("behaviour"), t) {
            1 => {
                let p: *mut u32 = std::ptr::null_mut::<u32>().wrapping_add(std::hint::black_box(0));
                std::ptr::write_volatile(std::hint::black_box(p), 0xdead);
                std::process::abort();
            }
            // slow: two seconds, then the usual image
            5 => std::thread::sleep(std::time::Duration::from_secs(2)),
            2 => loop {
                std::thread::sleep(std::time::Duration::from_secs(3600));
            },
            3 => {
                (s.msg.set_persistent_message)(effect, c!("OfxMessageError"), c!(""), c!("refused: %s %d"), c!("code"), 42 as c_int);
                return FAILED;
            }
            4 => {
                let mut o = [0.0 as c_double; 4];
                let oh = param(&s, effect, c!("offset"));
                (s.pa.param_get_value_at_time)(
                    oh,
                    t,
                    &mut o[0] as *mut c_double,
                    &mut o[1] as *mut c_double,
                    &mut o[2] as *mut c_double,
                    &mut o[3] as *mut c_double,
                );
                let mut pos = [0.0 as c_double; 2];
                (s.pa.param_get_value_at_time)(param(&s, effect, c!("pos")), t, &mut pos[0] as *mut c_double, &mut pos[1] as *mut c_double);
                let mut ipos = [0 as c_int; 2];
                (s.pa.param_get_value_at_time)(param(&s, effect, c!("ipos")), t, &mut ipos[0] as *mut c_int, &mut ipos[1] as *mut c_int);
                let mut rgb = [0.0 as c_double; 3];
                (s.pa.param_get_value_at_time)(
                    param(&s, effect, c!("rgb")),
                    t,
                    &mut rgb[0] as *mut c_double,
                    &mut rgb[1] as *mut c_double,
                    &mut rgb[2] as *mut c_double,
                );
                let mut label: *const c_char = std::ptr::null();
                (s.pa.param_get_value)(param(&s, effect, c!("label")), &mut label as *mut *const c_char);
                let mut keys: c_uint = 0;
                (s.pa.param_get_num_keys)(param(&s, effect, c!("gain")), &mut keys);
                let mut deriv: c_double = 0.0;
                (s.pa.param_get_derivative)(param(&s, effect, c!("gain")), t, &mut deriv as *mut c_double);
                (s.msg.message)(
                    effect,
                    c!("OfxMessageMessage"),
                    c!("report"),
                    c!("gain=%g offset=%g,%g,%g,%g on=%d count=%d pos=%g,%g ipos=%d,%d rgb=%g,%g,%g label=%s keys=%u deriv=%g"),
                    get_double(&s, effect, c!("gain"), t),
                    o[0],
                    o[1],
                    o[2],
                    o[3],
                    get_int(&s, effect, c!("on"), t),
                    get_int(&s, effect, c!("count"), t),
                    pos[0],
                    pos[1],
                    ipos[0],
                    ipos[1],
                    rgb[0],
                    rgb[1],
                    rgb[2],
                    if label.is_null() { c!("") } else { label },
                    keys,
                    deriv,
                );
            }
            _ => {}
        }
        let gain = get_double(&s, effect, c!("gain"), t) as f32;
        let mut o = [0.0 as c_double; 4];
        (s.pa.param_get_value_at_time)(
            param(&s, effect, c!("offset")),
            t,
            &mut o[0] as *mut c_double,
            &mut o[1] as *mut c_double,
            &mut o[2] as *mut c_double,
            &mut o[3] as *mut c_double,
        );
        let on = get_int(&s, effect, c!("on"), t) != 0;
        let (Some(src), Some(dst)) = (image(&s, effect, c!("Source"), t), image(&s, effect, c!("Output"), t)) else { return FAILED };
        let rows = Rows {
            src: &src,
            dst: &dst,
            window,
            gain: if on { gain } else { 1.0 },
            offset: if on { [o[0] as f32, o[1] as f32, o[2] as f32, o[3] as f32] } else { [0.0; 4] },
        };
        let mut cpus: c_uint = 1;
        (s.mt.num_cpus)(&mut cpus);
        let st = (s.mt.multi_thread)(Some(gain_rows), cpus.max(1) * 2, &rows as *const Rows as *mut c_void);
        (s.ie.clip_release_image)(src.handle);
        (s.ie.clip_release_image)(dst.handle);
        return st;
    }
    REPLY_DEFAULT
}

pub unsafe extern "C" fn blend_main(action: *const c_char, handle: *const c_void, in_args: Handle, _out: Handle) -> Status {
    let Some(s) = suites() else { return MISSING_HOST_FEATURE };
    let effect = handle as Handle;
    if is(action, "OfxActionLoad") || is(action, "OfxActionUnload") || is(action, "OfxActionCreateInstance") || is(action, "OfxActionDestroyInstance")
    {
        return OK;
    }
    if is(action, "OfxActionDescribe") {
        if describe_common(&s, effect, c!("Blend"), &[c!("OfxImageEffectContextGeneral")]) != OK {
            return FAILED;
        }
        // its renders may run together: the host renders its frames in bands, on all cores
        let mut props: Handle = std::ptr::null_mut();
        (s.ie.get_property_set)(effect, &mut props);
        (s.ps.set_string)(props, c!("OfxImageEffectPluginRenderThreadSafety"), 0, c!("OfxImageEffectRenderFullySafe"));
        (s.ps.set_int)(props, c!("OfxImageEffectPluginPropHostFrameThreading"), 0, 1);
        return OK;
    }
    if is(action, "OfxImageEffectActionDescribeInContext") {
        let mut clip: Handle = std::ptr::null_mut();
        (s.ie.clip_define)(effect, c!("Output"), &mut clip);
        (s.ps.set_string)(clip, c!("OfxImageEffectPropSupportedComponents"), 0, c!("OfxImageComponentRGBA"));
        (s.ie.clip_define)(effect, c!("Source"), &mut clip);
        (s.ps.set_string)(clip, c!("OfxImageEffectPropSupportedComponents"), 0, c!("OfxImageComponentRGBA"));
        (s.ie.clip_define)(effect, c!("Other"), &mut clip);
        (s.ps.set_string)(clip, c!("OfxImageEffectPropSupportedComponents"), 0, c!("OfxImageComponentRGBA"));
        (s.ps.set_int)(clip, c!("OfxImageClipPropOptional"), 0, 1);
        (s.ie.clip_define)(effect, c!("Mask"), &mut clip);
        (s.ps.set_string)(clip, c!("OfxImageEffectPropSupportedComponents"), 0, c!("OfxImageComponentAlpha"));
        (s.ps.set_int)(clip, c!("OfxImageClipPropOptional"), 0, 1);
        (s.ps.set_int)(clip, c!("OfxImageClipPropIsMask"), 0, 1);
        let mut params: Handle = std::ptr::null_mut();
        (s.ie.get_param_set)(effect, &mut params);
        let p = define(&s, params, c!("OfxParamTypeDouble"), c!("mix"), c!("Mix"));
        (s.ps.set_double)(p, c!("OfxParamPropDefault"), 0, 0.5);
        return OK;
    }
    if is(action, "OfxImageEffectActionRender") {
        let (t, [x1, y1, x2, y2]) = render_args(&s, in_args);
        let mix = get_double(&s, effect, c!("mix"), t) as f32;
        let (Some(src), Some(dst)) = (image(&s, effect, c!("Source"), t), image(&s, effect, c!("Output"), t)) else { return FAILED };
        let other = image(&s, effect, c!("Other"), t);
        let mask = image(&s, effect, c!("Mask"), t);
        if mask.as_ref().is_some_and(|m| m.comps != 1) {
            return FAILED;
        }
        for y in y1..y2 {
            for x in x1..x2 {
                let k = mix * mask.as_ref().map(|m| *m.px(x, y)).unwrap_or(1.0);
                let (sp, dp) = (src.px(x, y), dst.px(x, y));
                for c in 0..4 {
                    let o = other.as_ref().map(|i| *i.px(x, y).add(c)).unwrap_or(0.0);
                    *dp.add(c) = *sp.add(c) * (1.0 - k) + o * k;
                }
            }
        }
        for i in [Some(&src), Some(&dst), other.as_ref(), mask.as_ref()].into_iter().flatten() {
            (s.ie.clip_release_image)(i.handle);
        }
        return OK;
    }
    let _ = s.host;
    REPLY_DEFAULT
}
