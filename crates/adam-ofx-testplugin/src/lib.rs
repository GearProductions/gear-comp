//! Test OpenFX plug-ins (adam-ofx's tests): written from the plug-in's side of the public OpenFX
//! specification (BSD-3-Clause), with its own declarations of the few structures it needs.
//!
//! - 0: `fr.gearproductions.test.Gain`, a filter (Filter and General contexts) with a `gain`
//!   double (default 1, 0 to 10), an RGBA `tint`, a `mode` choice and an `invert` boolean.
//! - 1: `fr.gearproductions.test.Crash`, which crashes the process in its Describe action.
//! - 2: `fr.gearproductions.test.GainOffset` and 3: `fr.gearproductions.test.Blend`, which
//!   render (see `effects`).

#![allow(clippy::missing_safety_doc, dead_code)]

mod effects;

use std::ffi::{c_char, c_double, c_int, c_uint, c_void, CStr};
use std::sync::atomic::{AtomicPtr, Ordering};

type Status = c_int;
type Handle = *mut c_void;
const OK: Status = 0;
const FAILED: Status = 1;
const REPLY_DEFAULT: Status = 14;
const MISSING_HOST_FEATURE: Status = 4;

#[repr(C)]
struct OfxHost {
    host: Handle,
    fetch_suite: unsafe extern "C" fn(Handle, *const c_char, c_int) -> *const c_void,
}

#[repr(C)]
struct OfxPlugin {
    plugin_api: *const c_char,
    api_version: c_int,
    plugin_identifier: *const c_char,
    plugin_version_major: c_uint,
    plugin_version_minor: c_uint,
    set_host: Option<unsafe extern "C" fn(*mut OfxHost)>,
    main_entry: Option<unsafe extern "C" fn(*const c_char, *const c_void, Handle, Handle) -> Status>,
}

struct Plugin(OfxPlugin);
// SAFETY: only static strings and functions
unsafe impl Sync for Plugin {}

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
struct ImageEffectSuite {
    get_property_set: unsafe extern "C" fn(Handle, *mut Handle) -> Status,
    get_param_set: unsafe extern "C" fn(Handle, *mut Handle) -> Status,
    clip_define: unsafe extern "C" fn(Handle, *const c_char, *mut Handle) -> Status,
    // the rest is not used here
}

#[repr(C)]
struct ParameterSuite {
    param_define: unsafe extern "C" fn(Handle, *const c_char, *const c_char, *mut Handle) -> Status,
    // the rest is not used here
}

static HOST: AtomicPtr<OfxHost> = AtomicPtr::new(std::ptr::null_mut());

macro_rules! c {
    ($s:expr) => {
        concat!($s, "\0").as_ptr() as *const c_char
    };
}

unsafe extern "C" fn set_host(h: *mut OfxHost) {
    HOST.store(h, Ordering::SeqCst);
}

unsafe fn suite<T>(name: *const c_char) -> Option<&'static T> {
    let h = HOST.load(Ordering::SeqCst);
    if h.is_null() {
        return None;
    }
    let p = ((*h).fetch_suite)((*h).host, name, 1) as *const T;
    p.as_ref()
}

unsafe fn is(action: *const c_char, name: &str) -> bool {
    !action.is_null() && CStr::from_ptr(action).to_bytes() == name.as_bytes()
}

/// The Gain filter.
unsafe extern "C" fn gain_main(action: *const c_char, handle: *const c_void, in_args: Handle, _out: Handle) -> Status {
    let (Some(ps), Some(ie), Some(pa)) = (
        suite::<PropertySuite>(c!("OfxPropertySuite")),
        suite::<ImageEffectSuite>(c!("OfxImageEffectSuite")),
        suite::<ParameterSuite>(c!("OfxParameterSuite")),
    ) else {
        return MISSING_HOST_FEATURE;
    };
    let effect = handle as Handle;
    if is(action, "OfxActionLoad") || is(action, "OfxActionUnload") {
        return OK;
    }
    if is(action, "OfxActionDescribe") {
        let mut props: Handle = std::ptr::null_mut();
        if (ie.get_property_set)(effect, &mut props) != OK {
            return FAILED;
        }
        // the host says who it is: Gear Comp's own name, which the test checks this way
        let host = HOST.load(Ordering::SeqCst);
        let mut name: *mut c_char = std::ptr::null_mut();
        if (ps.get_string)((*host).host, c!("OfxPropName"), 0, &mut name) != OK || CStr::from_ptr(name).to_bytes() != b"fr.gearproductions.gearcomp" {
            return FAILED;
        }
        (ps.set_string)(props, c!("OfxPropLabel"), 0, c!("Gain"));
        (ps.set_string)(props, c!("OfxImageEffectPluginPropGrouping"), 0, c!("Gear Test/Colour"));
        (ps.set_string)(props, c!("OfxPropPluginDescription"), 0, c!("Multiplies the image by a gain."));
        let contexts = [c!("OfxImageEffectContextFilter"), c!("OfxImageEffectContextGeneral")];
        (ps.set_string_n)(props, c!("OfxImageEffectPropSupportedContexts"), 2, contexts.as_ptr());
        (ps.set_string)(props, c!("OfxImageEffectPropSupportedPixelDepths"), 0, c!("OfxBitDepthFloat"));
        (ps.set_int)(props, c!("OfxImageEffectPropSupportsTiles"), 0, 1);
        (ps.set_string)(props, c!("OfxImageEffectPluginRenderThreadSafety"), 0, c!("OfxImageEffectRenderFullySafe"));
        (ps.set_string)(props, c!("OfxImageEffectPropOpenGLRenderSupported"), 0, c!("false"));
        return OK;
    }
    if is(action, "OfxImageEffectActionDescribeInContext") {
        let mut ctx: *mut c_char = std::ptr::null_mut();
        if (ps.get_string)(in_args, c!("OfxImageEffectPropContext"), 0, &mut ctx) != OK || ctx.is_null() {
            return FAILED;
        }
        let general = CStr::from_ptr(ctx).to_bytes() == b"OfxImageEffectContextGeneral";
        let mut clip: Handle = std::ptr::null_mut();
        (ie.clip_define)(effect, c!("Output"), &mut clip);
        (ps.set_string)(clip, c!("OfxImageEffectPropSupportedComponents"), 0, c!("OfxImageComponentRGBA"));
        (ie.clip_define)(effect, c!("Source"), &mut clip);
        (ps.set_string)(clip, c!("OfxImageEffectPropSupportedComponents"), 0, c!("OfxImageComponentRGBA"));
        (ps.set_string)(clip, c!("OfxImageEffectPropSupportedComponents"), 1, c!("OfxImageComponentAlpha"));
        if general {
            (ie.clip_define)(effect, c!("Mask"), &mut clip);
            (ps.set_string)(clip, c!("OfxImageEffectPropSupportedComponents"), 0, c!("OfxImageComponentAlpha"));
            (ps.set_int)(clip, c!("OfxImageClipPropOptional"), 0, 1);
            (ps.set_int)(clip, c!("OfxImageClipPropIsMask"), 0, 1);
        }
        let mut params: Handle = std::ptr::null_mut();
        if (ie.get_param_set)(effect, &mut params) != OK {
            return FAILED;
        }
        let mut p: Handle = std::ptr::null_mut();
        if (pa.param_define)(params, c!("OfxParamTypeDouble"), c!("gain"), &mut p) != OK {
            return FAILED;
        }
        (ps.set_string)(p, c!("OfxPropLabel"), 0, c!("Gain"));
        (ps.set_string)(p, c!("OfxParamPropHint"), 0, c!("Multiplies every channel."));
        (ps.set_double)(p, c!("OfxParamPropDefault"), 0, 1.0);
        (ps.set_double)(p, c!("OfxParamPropMin"), 0, 0.0);
        (ps.set_double)(p, c!("OfxParamPropMax"), 0, 10.0);
        (ps.set_double)(p, c!("OfxParamPropDisplayMin"), 0, 0.0);
        (ps.set_double)(p, c!("OfxParamPropDisplayMax"), 0, 4.0);
        (ps.set_string)(p, c!("OfxParamPropParent"), 0, c!("controls"));
        (pa.param_define)(params, c!("OfxParamTypeRGBA"), c!("tint"), &mut p);
        (ps.set_string)(p, c!("OfxPropLabel"), 0, c!("Tint"));
        (ps.set_double_n)(p, c!("OfxParamPropDefault"), 4, [1.0, 0.5, 0.25, 1.0].as_ptr());
        (pa.param_define)(params, c!("OfxParamTypeChoice"), c!("mode"), &mut p);
        (ps.set_string)(p, c!("OfxPropLabel"), 0, c!("Mode"));
        (ps.set_string)(p, c!("OfxParamPropChoiceOption"), 0, c!("Multiply"));
        (ps.set_string)(p, c!("OfxParamPropChoiceOption"), 1, c!("Divide"));
        (ps.set_int)(p, c!("OfxParamPropDefault"), 0, 1);
        (pa.param_define)(params, c!("OfxParamTypeBoolean"), c!("invert"), &mut p);
        (ps.set_string)(p, c!("OfxPropLabel"), 0, c!("Invert"));
        (ps.set_int)(p, c!("OfxParamPropDefault"), 0, 1);
        (pa.param_define)(params, c!("OfxParamTypeGroup"), c!("controls"), &mut p);
        (pa.param_define)(params, c!("OfxParamTypePage"), c!("Main"), &mut p);
        let children = [c!("gain"), c!("tint"), c!("mode"), c!("invert")];
        (ps.set_string_n)(p, c!("OfxParamPropPageChild"), 4, children.as_ptr());
        // a second definition of a parameter is refused
        if (pa.param_define)(params, c!("OfxParamTypeDouble"), c!("gain"), &mut p) == OK {
            return FAILED;
        }
        return OK;
    }
    REPLY_DEFAULT
}

/// Crashes in Describe: a write through a null pointer.
unsafe extern "C" fn crash_main(action: *const c_char, _handle: *const c_void, _in: Handle, _out: Handle) -> Status {
    if is(action, "OfxActionDescribe") {
        let p: *mut u32 = std::ptr::null_mut::<u32>().wrapping_add(std::hint::black_box(0));
        std::ptr::write_volatile(std::hint::black_box(p), 0xdead);
        std::process::abort();
    }
    if is(action, "OfxActionLoad") || is(action, "OfxActionUnload") {
        return OK;
    }
    REPLY_DEFAULT
}

static GAIN: Plugin = Plugin(OfxPlugin {
    plugin_api: c!("OfxImageEffectPluginAPI"),
    api_version: 1,
    plugin_identifier: c!("fr.gearproductions.test.Gain"),
    plugin_version_major: 1,
    plugin_version_minor: 2,
    set_host: Some(set_host),
    main_entry: Some(gain_main),
});

static CRASH: Plugin = Plugin(OfxPlugin {
    plugin_api: c!("OfxImageEffectPluginAPI"),
    api_version: 1,
    plugin_identifier: c!("fr.gearproductions.test.Crash"),
    plugin_version_major: 0,
    plugin_version_minor: 1,
    set_host: Some(set_host),
    main_entry: Some(crash_main),
});

static GAIN_OFFSET: Plugin = Plugin(OfxPlugin {
    plugin_api: c!("OfxImageEffectPluginAPI"),
    api_version: 1,
    plugin_identifier: c!("fr.gearproductions.test.GainOffset"),
    plugin_version_major: 1,
    plugin_version_minor: 0,
    set_host: Some(set_host),
    main_entry: Some(effects::gain_offset_main),
});

static BLEND: Plugin = Plugin(OfxPlugin {
    plugin_api: c!("OfxImageEffectPluginAPI"),
    api_version: 1,
    plugin_identifier: c!("fr.gearproductions.test.Blend"),
    plugin_version_major: 1,
    plugin_version_minor: 0,
    set_host: Some(set_host),
    main_entry: Some(effects::blend_main),
});

#[no_mangle]
pub extern "C" fn OfxGetNumberOfPlugins() -> c_int {
    4
}

#[no_mangle]
pub extern "C" fn OfxGetPlugin(nth: c_int) -> *const c_void {
    match nth {
        0 => &GAIN.0 as *const OfxPlugin as *const c_void,
        1 => &CRASH.0 as *const OfxPlugin as *const c_void,
        2 => &GAIN_OFFSET.0 as *const OfxPlugin as *const c_void,
        3 => &BLEND.0 as *const OfxPlugin as *const c_void,
        _ => std::ptr::null(),
    }
}
