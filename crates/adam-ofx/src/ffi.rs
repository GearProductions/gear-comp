//! The OpenFX C API, as Rust types and constants.
//!
//! The structure layouts, status codes, action and property names below follow the public
//! OpenFX specification (ofxCore.h, ofxProperty.h, ofxImageEffect.h, ofxParam.h, ofxMemory.h,
//! ofxMultiThread.h, ofxMessage.h, ofxProgress.h, ofxTimeLine.h, ofxGPURender.h; OpenFX 1.4 /
//! 1.5, BSD-3-Clause). They are written here from the specification, not copied from its
//! headers, and were checked against the headers of the reference repository (each name's
//! string, each suite's field order and signature). Only what a host needs to load, describe
//! and render an image effect is declared.
//!
//! The parameter suite's value functions and the message suite are C variadic: their pointer
//! types say so (`...`), and the host's own versions are written in C (`shim.c`), which reads
//! the variadic arguments and hands them to Rust.

#![allow(non_camel_case_types, non_upper_case_globals, dead_code)]

use std::ffi::{c_char, c_double, c_int, c_uint, c_void};

// ------------------------------------------------------------------------------------ handles --

/// Opaque handles: pointers the host hands out and gets back.
pub type OfxPropertySetHandle = *mut c_void;
pub type OfxImageEffectHandle = *mut c_void;
pub type OfxParamSetHandle = *mut c_void;
pub type OfxParamHandle = *mut c_void;
pub type OfxImageClipHandle = *mut c_void;
pub type OfxImageMemoryHandle = *mut c_void;
pub type OfxMutexHandle = *mut c_void;
pub type OfxStatus = c_int;
pub type OfxTime = c_double;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct OfxRectD {
    pub x1: c_double,
    pub y1: c_double,
    pub x2: c_double,
    pub y2: c_double,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct OfxRangeD {
    pub min: c_double,
    pub max: c_double,
}

// ------------------------------------------------------------------------------- ofxCore.h --

/// `OfxPluginEntryPoint`: (action, handle, inArgs, outArgs).
pub type OfxPluginEntryPoint =
    unsafe extern "C" fn(action: *const c_char, handle: *const c_void, in_args: OfxPropertySetHandle, out_args: OfxPropertySetHandle) -> OfxStatus;

/// `OfxHost`: the host's property set and its suite lookup.
#[repr(C)]
pub struct OfxHost {
    pub host: OfxPropertySetHandle,
    pub fetch_suite: unsafe extern "C" fn(host: OfxPropertySetHandle, suite_name: *const c_char, suite_version: c_int) -> *const c_void,
}

/// `OfxPlugin`: what `OfxGetPlugin(i)` returns.
#[repr(C)]
pub struct OfxPlugin {
    pub plugin_api: *const c_char,
    pub api_version: c_int,
    pub plugin_identifier: *const c_char,
    pub plugin_version_major: c_uint,
    pub plugin_version_minor: c_uint,
    pub set_host: Option<unsafe extern "C" fn(host: *mut OfxHost)>,
    pub main_entry: Option<OfxPluginEntryPoint>,
}

/// The binary's exports.
pub type OfxGetNumberOfPluginsFn = unsafe extern "C" fn() -> c_int;
pub type OfxGetPluginFn = unsafe extern "C" fn(nth: c_int) -> *mut OfxPlugin;
/// OpenFX 1.4 bootstrapper: called once, before any `OfxGetPlugin`, when exported.
pub type OfxSetHostFn = unsafe extern "C" fn(host: *const OfxHost) -> OfxStatus;

pub const SYM_GET_NUMBER_OF_PLUGINS: &[u8] = b"OfxGetNumberOfPlugins\0";
pub const SYM_GET_PLUGIN: &[u8] = b"OfxGetPlugin\0";
pub const SYM_SET_HOST: &[u8] = b"OfxSetHost\0";

// status codes
pub const kOfxStatOK: OfxStatus = 0;
pub const kOfxStatFailed: OfxStatus = 1;
pub const kOfxStatErrFatal: OfxStatus = 2;
pub const kOfxStatErrUnknown: OfxStatus = 3;
pub const kOfxStatErrMissingHostFeature: OfxStatus = 4;
pub const kOfxStatErrUnsupported: OfxStatus = 5;
pub const kOfxStatErrExists: OfxStatus = 6;
pub const kOfxStatErrFormat: OfxStatus = 7;
pub const kOfxStatErrMemory: OfxStatus = 8;
pub const kOfxStatErrBadHandle: OfxStatus = 9;
pub const kOfxStatErrBadIndex: OfxStatus = 10;
pub const kOfxStatErrValue: OfxStatus = 11;
pub const kOfxStatReplyYes: OfxStatus = 12;
pub const kOfxStatReplyNo: OfxStatus = 13;
pub const kOfxStatReplyDefault: OfxStatus = 14;
pub const kOfxStatUnlicensed: OfxStatus = 15;

/// The name of a status code (messages).
pub fn status_name(s: OfxStatus) -> String {
    match s {
        kOfxStatOK => "kOfxStatOK".into(),
        kOfxStatFailed => "kOfxStatFailed".into(),
        kOfxStatErrFatal => "kOfxStatErrFatal".into(),
        kOfxStatErrUnknown => "kOfxStatErrUnknown".into(),
        kOfxStatErrMissingHostFeature => "kOfxStatErrMissingHostFeature".into(),
        kOfxStatErrUnsupported => "kOfxStatErrUnsupported".into(),
        kOfxStatErrExists => "kOfxStatErrExists".into(),
        kOfxStatErrFormat => "kOfxStatErrFormat".into(),
        kOfxStatErrMemory => "kOfxStatErrMemory".into(),
        kOfxStatErrBadHandle => "kOfxStatErrBadHandle".into(),
        kOfxStatErrBadIndex => "kOfxStatErrBadIndex".into(),
        kOfxStatErrValue => "kOfxStatErrValue".into(),
        kOfxStatReplyYes => "kOfxStatReplyYes".into(),
        kOfxStatReplyNo => "kOfxStatReplyNo".into(),
        kOfxStatReplyDefault => "kOfxStatReplyDefault".into(),
        kOfxStatUnlicensed => "kOfxStatUnlicensed".into(),
        s => format!("status {s}"),
    }
}

// actions
pub const kOfxActionLoad: &str = "OfxActionLoad";
pub const kOfxActionDescribe: &str = "OfxActionDescribe";
pub const kOfxActionUnload: &str = "OfxActionUnload";
pub const kOfxActionPurgeCaches: &str = "OfxActionPurgeCaches";
pub const kOfxActionSyncPrivateData: &str = "OfxActionSyncPrivateData";
pub const kOfxActionCreateInstance: &str = "OfxActionCreateInstance";
pub const kOfxActionDestroyInstance: &str = "OfxActionDestroyInstance";
pub const kOfxActionInstanceChanged: &str = "OfxActionInstanceChanged";
pub const kOfxActionBeginInstanceChanged: &str = "OfxActionBeginInstanceChanged";
pub const kOfxActionEndInstanceChanged: &str = "OfxActionEndInstanceChanged";
pub const kOfxActionBeginInstanceEdit: &str = "OfxActionBeginInstanceEdit";
pub const kOfxActionEndInstanceEdit: &str = "OfxActionEndInstanceEdit";
pub const kOfxImageEffectActionDescribeInContext: &str = "OfxImageEffectActionDescribeInContext";
pub const kOfxImageEffectActionGetRegionOfDefinition: &str = "OfxImageEffectActionGetRegionOfDefinition";
pub const kOfxImageEffectActionGetRegionsOfInterest: &str = "OfxImageEffectActionGetRegionsOfInterest";
pub const kOfxImageEffectActionGetClipPreferences: &str = "OfxImageEffectActionGetClipPreferences";
pub const kOfxImageEffectActionIsIdentity: &str = "OfxImageEffectActionIsIdentity";
pub const kOfxImageEffectActionRender: &str = "OfxImageEffectActionRender";
pub const kOfxImageEffectActionBeginSequenceRender: &str = "OfxImageEffectActionBeginSequenceRender";
pub const kOfxImageEffectActionEndSequenceRender: &str = "OfxImageEffectActionEndSequenceRender";
pub const kOfxImageEffectActionGetTimeDomain: &str = "OfxImageEffectActionGetTimeDomain";
pub const kOfxImageEffectActionGetFramesNeeded: &str = "OfxImageEffectActionGetFramesNeeded";

/// The API an image effect plug-in declares, and its version.
pub const kOfxImageEffectPluginApi: &str = "OfxImageEffectPluginAPI";
pub const kOfxImageEffectPluginApiVersion: c_int = 1;

// ------------------------------------------------------------------------ property names --

pub const kOfxPropType: &str = "OfxPropType";
pub const kOfxPropName: &str = "OfxPropName";
pub const kOfxPropLabel: &str = "OfxPropLabel";
pub const kOfxPropShortLabel: &str = "OfxPropShortLabel";
pub const kOfxPropLongLabel: &str = "OfxPropLongLabel";
pub const kOfxPropVersion: &str = "OfxPropVersion";
pub const kOfxPropVersionLabel: &str = "OfxPropVersionLabel";
pub const kOfxPropAPIVersion: &str = "OfxPropAPIVersion";
pub const kOfxPropPluginDescription: &str = "OfxPropPluginDescription";
pub const kOfxPropIcon: &str = "OfxPropIcon";
pub const kOfxPropHostOSHandle: &str = "OfxPropHostOSHandle";
pub const kOfxPropInstanceData: &str = "OfxPropInstanceData";
pub const kOfxPropIsInteractive: &str = "OfxPropIsInteractive";
pub const kOfxPropTime: &str = "OfxPropTime";
pub const kOfxPluginPropFilePath: &str = "OfxPluginPropFilePath";
pub const kOfxPropChangeReason: &str = "OfxPropChangeReason";
pub const kOfxChangeUserEdited: &str = "OfxChangeUserEdited";
pub const kOfxChangePluginEdited: &str = "OfxChangePluginEdited";
pub const kOfxChangeTime: &str = "OfxChangeTime";

pub const kOfxTypeImageEffectHost: &str = "OfxTypeImageEffectHost";
pub const kOfxTypeImageEffect: &str = "OfxTypeImageEffect";
pub const kOfxTypeImageEffectInstance: &str = "OfxTypeImageEffectInstance";
pub const kOfxTypeParameter: &str = "OfxTypeParameter";
pub const kOfxTypeParameterInstance: &str = "OfxTypeParameterInstance";
pub const kOfxTypeClip: &str = "OfxTypeClip";
pub const kOfxTypeImage: &str = "OfxTypeImage";

// image effect host
pub const kOfxImageEffectHostPropIsBackground: &str = "OfxImageEffectHostPropIsBackground";
pub const kOfxImageEffectHostPropNativeOrigin: &str = "OfxImageEffectHostPropNativeOrigin";
/// (the specification's string itself begins with "k", unlike the other names)
pub const kOfxHostNativeOriginBottomLeft: &str = "kOfxImageEffectHostPropNativeOriginBottomLeft";
pub const kOfxImageEffectPropSupportsOverlays: &str = "OfxImageEffectPropSupportsOverlays";
pub const kOfxImageEffectPropSupportsMultiResolution: &str = "OfxImageEffectPropSupportsMultiResolution";
pub const kOfxImageEffectPropSupportsTiles: &str = "OfxImageEffectPropSupportsTiles";
pub const kOfxImageEffectPropTemporalClipAccess: &str = "OfxImageEffectPropTemporalClipAccess";
pub const kOfxImageEffectPropSupportedComponents: &str = "OfxImageEffectPropSupportedComponents";
pub const kOfxImageEffectPropSupportedContexts: &str = "OfxImageEffectPropSupportedContexts";
pub const kOfxImageEffectPropSupportedPixelDepths: &str = "OfxImageEffectPropSupportedPixelDepths";
/// (the specification's string has no "Supports")
pub const kOfxImageEffectPropSupportsMultipleClipDepths: &str = "OfxImageEffectPropMultipleClipDepths";
pub const kOfxImageEffectPropSupportsMultipleClipPARs: &str = "OfxImageEffectPropSupportsMultipleClipPARs";
pub const kOfxImageEffectPropSetableFrameRate: &str = "OfxImageEffectPropSetableFrameRate";
pub const kOfxImageEffectPropSetableFielding: &str = "OfxImageEffectPropSetableFielding";
pub const kOfxImageEffectInstancePropSequentialRender: &str = "OfxImageEffectInstancePropSequentialRender";
pub const kOfxImageEffectPropContext: &str = "OfxImageEffectPropContext";
pub const kOfxImageEffectPropOpenGLRenderSupported: &str = "OfxImageEffectPropOpenGLRenderSupported";
pub const kOfxImageEffectPropCudaRenderSupported: &str = "OfxImageEffectPropCudaRenderSupported";
pub const kOfxImageEffectPropMetalRenderSupported: &str = "OfxImageEffectPropMetalRenderSupported";
pub const kOfxImageEffectPropOpenCLRenderSupported: &str = "OfxImageEffectPropOpenCLRenderSupported";
pub const kOfxImageEffectPropRenderQualityDraft: &str = "OfxImageEffectPropRenderQualityDraft";
pub const kOfxImageEffectPropCPURenderSupported: &str = "OfxImageEffectPropCPURenderSupported";
pub const kOfxImageEffectPropOpenGLEnabled: &str = "OfxImageEffectPropOpenGLEnabled";
pub const kOfxImageEffectPropSequentialRenderStatus: &str = "OfxImageEffectPropSequentialRenderStatus";
pub const kOfxImageEffectPropInteractiveRenderStatus: &str = "OfxImageEffectPropInteractiveRenderStatus";
pub const kOfxImageEffectPropPluginHandle: &str = "OfxImageEffectPropPluginHandle";
pub const kOfxImageEffectPropPixelDepth: &str = "OfxImageEffectPropPixelDepth";
pub const kOfxImageEffectPropComponents: &str = "OfxImageEffectPropComponents";
pub const kOfxImageEffectPropPreMultiplication: &str = "OfxImageEffectPropPreMultiplication";
pub const kOfxImageOpaque: &str = "OfxImageOpaque";
pub const kOfxImagePreMultiplied: &str = "OfxImageAlphaPremultiplied";
pub const kOfxImageUnPreMultiplied: &str = "OfxImageAlphaUnPremultiplied";
pub const kOfxImageEffectPropFrameRate: &str = "OfxImageEffectPropFrameRate";
pub const kOfxImageEffectPropUnmappedFrameRate: &str = "OfxImageEffectPropUnmappedFrameRate";
pub const kOfxImageEffectPropFrameStep: &str = "OfxImageEffectPropFrameStep";
pub const kOfxImageEffectPropFrameRange: &str = "OfxImageEffectPropFrameRange";
pub const kOfxImageEffectPropUnmappedFrameRange: &str = "OfxImageEffectPropUnmappedFrameRange";
pub const kOfxImageEffectFrameVarying: &str = "OfxImageEffectFrameVarying";
pub const kOfxImageEffectPropRenderScale: &str = "OfxImageEffectPropRenderScale";
pub const kOfxImageEffectPropProjectExtent: &str = "OfxImageEffectPropProjectExtent";
pub const kOfxImageEffectPropProjectSize: &str = "OfxImageEffectPropProjectSize";
pub const kOfxImageEffectPropProjectOffset: &str = "OfxImageEffectPropProjectOffset";
/// (the specification's string has no "Project")
pub const kOfxImageEffectPropProjectPixelAspectRatio: &str = "OfxImageEffectPropPixelAspectRatio";
pub const kOfxImageEffectInstancePropEffectDuration: &str = "OfxImageEffectInstancePropEffectDuration";
pub const kOfxImageEffectPropFieldToRender: &str = "OfxImageEffectPropFieldToRender";
pub const kOfxImageEffectPropRegionOfDefinition: &str = "OfxImageEffectPropRegionOfDefinition";
pub const kOfxImageEffectPropRegionOfInterest: &str = "OfxImageEffectPropRegionOfInterest";
pub const kOfxImageEffectPropRenderWindow: &str = "OfxImageEffectPropRenderWindow";
pub const kOfxParamHostPropSupportsCustomInteract: &str = "OfxParamHostPropSupportsCustomInteract";
pub const kOfxParamHostPropSupportsStringAnimation: &str = "OfxParamHostPropSupportsStringAnimation";
pub const kOfxParamHostPropSupportsChoiceAnimation: &str = "OfxParamHostPropSupportsChoiceAnimation";
pub const kOfxParamHostPropSupportsStrChoiceAnimation: &str = "OfxParamHostPropSupportsStrChoiceAnimation";
pub const kOfxParamHostPropSupportsBooleanAnimation: &str = "OfxParamHostPropSupportsBooleanAnimation";
pub const kOfxParamHostPropSupportsCustomAnimation: &str = "OfxParamHostPropSupportsCustomAnimation";
pub const kOfxParamHostPropSupportsParametricAnimation: &str = "OfxParamHostPropSupportsParametricAnimation";
pub const kOfxParamHostPropMaxParameters: &str = "OfxParamHostPropMaxParameters";
pub const kOfxParamHostPropMaxPages: &str = "OfxParamHostPropMaxPages";
pub const kOfxParamHostPropPageRowColumnCount: &str = "OfxParamHostPropPageRowColumnCount";

// image effect descriptor
pub const kOfxImageEffectPluginPropGrouping: &str = "OfxImageEffectPluginPropGrouping";
pub const kOfxImageEffectPluginPropSingleInstance: &str = "OfxImageEffectPluginPropSingleInstance";
pub const kOfxImageEffectPluginRenderThreadSafety: &str = "OfxImageEffectPluginRenderThreadSafety";
pub const kOfxImageEffectPluginPropHostFrameThreading: &str = "OfxImageEffectPluginPropHostFrameThreading";
pub const kOfxImageEffectPluginPropFieldRenderTwiceAlways: &str = "OfxImageEffectPluginPropFieldRenderTwiceAlways";
pub const kOfxImageEffectPluginPropOverlayInteractV1: &str = "OfxImageEffectPluginPropOverlayInteractV1";
pub const kOfxImageEffectRenderUnsafe: &str = "OfxImageEffectRenderUnsafe";
pub const kOfxImageEffectRenderInstanceSafe: &str = "OfxImageEffectRenderInstanceSafe";
pub const kOfxImageEffectRenderFullySafe: &str = "OfxImageEffectRenderFullySafe";

// contexts
pub const kOfxImageEffectContextGenerator: &str = "OfxImageEffectContextGenerator";
pub const kOfxImageEffectContextFilter: &str = "OfxImageEffectContextFilter";
pub const kOfxImageEffectContextTransition: &str = "OfxImageEffectContextTransition";
pub const kOfxImageEffectContextPaint: &str = "OfxImageEffectContextPaint";
pub const kOfxImageEffectContextGeneral: &str = "OfxImageEffectContextGeneral";
pub const kOfxImageEffectContextRetimer: &str = "OfxImageEffectContextRetimer";

// clips
pub const kOfxImageEffectOutputClipName: &str = "Output";
pub const kOfxImageEffectSimpleSourceClipName: &str = "Source";
pub const kOfxImageClipPropOptional: &str = "OfxImageClipPropOptional";
pub const kOfxImageClipPropIsMask: &str = "OfxImageClipPropIsMask";
pub const kOfxImageClipPropFieldExtraction: &str = "OfxImageClipPropFieldExtraction";
pub const kOfxImageClipPropConnected: &str = "OfxImageClipPropConnected";
pub const kOfxImageClipPropUnmappedPixelDepth: &str = "OfxImageClipPropUnmappedPixelDepth";
pub const kOfxImageClipPropUnmappedComponents: &str = "OfxImageClipPropUnmappedComponents";
pub const kOfxImageClipPropContinuousSamples: &str = "OfxImageClipPropContinuousSamples";
pub const kOfxImageClipPropFieldOrder: &str = "OfxImageClipPropFieldOrder";
/// GetClipPreferences' and GetRegionsOfInterest's per-clip properties: these prefixes, then the
/// clip's name.
pub const kOfxImageClipPropComponentsPrefix: &str = "OfxImageClipPropComponents_";
pub const kOfxImageClipPropDepthPrefix: &str = "OfxImageClipPropDepth_";
pub const kOfxImageClipPropPARPrefix: &str = "OfxImageClipPropPAR_";
pub const kOfxImageClipPropRoIPrefix: &str = "OfxImageClipPropRoI_";

// images
pub const kOfxImagePropData: &str = "OfxImagePropData";
pub const kOfxImagePropBounds: &str = "OfxImagePropBounds";
pub const kOfxImagePropRegionOfDefinition: &str = "OfxImagePropRegionOfDefinition";
pub const kOfxImagePropRowBytes: &str = "OfxImagePropRowBytes";
pub const kOfxImagePropField: &str = "OfxImagePropField";
pub const kOfxImagePropPixelAspectRatio: &str = "OfxImagePropPixelAspectRatio";
pub const kOfxImagePropUniqueIdentifier: &str = "OfxImagePropUniqueIdentifier";

// fields (the specification's strings have no "Image")
pub const kOfxImageFieldNone: &str = "OfxFieldNone";
pub const kOfxImageFieldDoubled: &str = "OfxFieldDoubled";

// pixel components and depths
pub const kOfxImageComponentNone: &str = "OfxImageComponentNone";
pub const kOfxImageComponentRGBA: &str = "OfxImageComponentRGBA";
pub const kOfxImageComponentRGB: &str = "OfxImageComponentRGB";
pub const kOfxImageComponentAlpha: &str = "OfxImageComponentAlpha";
pub const kOfxBitDepthNone: &str = "OfxBitDepthNone";
pub const kOfxBitDepthByte: &str = "OfxBitDepthByte";
pub const kOfxBitDepthShort: &str = "OfxBitDepthShort";
pub const kOfxBitDepthHalf: &str = "OfxBitDepthHalf";
pub const kOfxBitDepthFloat: &str = "OfxBitDepthFloat";

// ------------------------------------------------------------------------------ ofxParam.h --

pub const kOfxParamTypeInteger: &str = "OfxParamTypeInteger";
pub const kOfxParamTypeDouble: &str = "OfxParamTypeDouble";
pub const kOfxParamTypeBoolean: &str = "OfxParamTypeBoolean";
pub const kOfxParamTypeChoice: &str = "OfxParamTypeChoice";
pub const kOfxParamTypeStrChoice: &str = "OfxParamTypeStrChoice";
pub const kOfxParamTypeRGBA: &str = "OfxParamTypeRGBA";
pub const kOfxParamTypeRGB: &str = "OfxParamTypeRGB";
pub const kOfxParamTypeDouble2D: &str = "OfxParamTypeDouble2D";
pub const kOfxParamTypeInteger2D: &str = "OfxParamTypeInteger2D";
pub const kOfxParamTypeDouble3D: &str = "OfxParamTypeDouble3D";
pub const kOfxParamTypeInteger3D: &str = "OfxParamTypeInteger3D";
pub const kOfxParamTypeString: &str = "OfxParamTypeString";
pub const kOfxParamTypeCustom: &str = "OfxParamTypeCustom";
pub const kOfxParamTypeBytes: &str = "OfxParamTypeBytes";
pub const kOfxParamTypeGroup: &str = "OfxParamTypeGroup";
pub const kOfxParamTypePage: &str = "OfxParamTypePage";
pub const kOfxParamTypePushButton: &str = "OfxParamTypePushButton";
pub const kOfxParamTypeParametric: &str = "OfxParamTypeParametric";

pub const kOfxParamPropType: &str = "OfxParamPropType";
pub const kOfxParamPropDefault: &str = "OfxParamPropDefault";
pub const kOfxParamPropMin: &str = "OfxParamPropMin";
pub const kOfxParamPropMax: &str = "OfxParamPropMax";
pub const kOfxParamPropDisplayMin: &str = "OfxParamPropDisplayMin";
pub const kOfxParamPropDisplayMax: &str = "OfxParamPropDisplayMax";
pub const kOfxParamPropHint: &str = "OfxParamPropHint";
pub const kOfxParamPropParent: &str = "OfxParamPropParent";
pub const kOfxParamPropScriptName: &str = "OfxParamPropScriptName";
pub const kOfxParamPropChoiceOption: &str = "OfxParamPropChoiceOption";
pub const kOfxParamPropChoiceOrder: &str = "OfxParamPropChoiceOrder";
pub const kOfxParamPropAnimates: &str = "OfxParamPropAnimates";
pub const kOfxParamPropIsAnimating: &str = "OfxParamPropIsAnimating";
pub const kOfxParamPropIsAutoKeying: &str = "OfxParamPropIsAutoKeying";
pub const kOfxParamPropPersistant: &str = "OfxParamPropPersistant";
pub const kOfxParamPropEvaluateOnChange: &str = "OfxParamPropEvaluateOnChange";
pub const kOfxParamPropPluginMayWrite: &str = "OfxParamPropPluginMayWrite";
pub const kOfxParamPropCacheInvalidation: &str = "OfxParamPropCacheInvalidation";
pub const kOfxParamPropCanUndo: &str = "OfxParamPropCanUndo";
pub const kOfxParamPropSecret: &str = "OfxParamPropSecret";
pub const kOfxParamPropEnabled: &str = "OfxParamPropEnabled";
pub const kOfxParamPropDataPtr: &str = "OfxParamPropDataPtr";
pub const kOfxParamPropIncrement: &str = "OfxParamPropIncrement";
pub const kOfxParamPropDigits: &str = "OfxParamPropDigits";
pub const kOfxParamPropDoubleType: &str = "OfxParamPropDoubleType";
pub const kOfxParamPropDimensionLabel: &str = "OfxParamPropDimensionLabel";
pub const kOfxParamPropStringMode: &str = "OfxParamPropStringMode";
pub const kOfxParamPropPageChild: &str = "OfxParamPropPageChild";
pub const kOfxParamPropGroupOpen: &str = "OfxParamPropGroupOpen";
pub const kOfxParamDoubleTypePlain: &str = "OfxParamDoubleTypePlain";
pub const kOfxParamStringIsSingleLine: &str = "OfxParamStringIsSingleLine";
pub const kOfxParamInvalidateValueChange: &str = "OfxParamInvalidateValueChange";
pub const kOfxParamPropDefaultCoordinateSystem: &str = "OfxParamPropDefaultCoordinateSystem";
pub const kOfxParamCoordinatesCanonical: &str = "OfxParamCoordinatesCanonical";
pub const kOfxParamCoordinatesNormalised: &str = "OfxParamCoordinatesNormalised";

// ------------------------------------------------------------------------------- suites --

pub const kOfxPropertySuite: &str = "OfxPropertySuite";
pub const kOfxImageEffectSuite: &str = "OfxImageEffectSuite";
pub const kOfxParameterSuite: &str = "OfxParameterSuite";
pub const kOfxMemorySuite: &str = "OfxMemorySuite";
pub const kOfxMultiThreadSuite: &str = "OfxMultiThreadSuite";
pub const kOfxMessageSuite: &str = "OfxMessageSuite";
pub const kOfxProgressSuite: &str = "OfxProgressSuite";
pub const kOfxTimeLineSuite: &str = "OfxTimeLineSuite";

pub const kOfxMessageFatal: &str = "OfxMessageFatal";
pub const kOfxMessageError: &str = "OfxMessageError";
pub const kOfxMessageWarning: &str = "OfxMessageWarning";
pub const kOfxMessageMessage: &str = "OfxMessageMessage";
pub const kOfxMessageLog: &str = "OfxMessageLog";
pub const kOfxMessageQuestion: &str = "OfxMessageQuestion";

type P = OfxPropertySetHandle;
type S = *const c_char;

/// `OfxPropertySuiteV1`, in the specification's order.
#[repr(C)]
pub struct OfxPropertySuiteV1 {
    pub prop_set_pointer: unsafe extern "C" fn(P, S, c_int, *mut c_void) -> OfxStatus,
    pub prop_set_string: unsafe extern "C" fn(P, S, c_int, S) -> OfxStatus,
    pub prop_set_double: unsafe extern "C" fn(P, S, c_int, c_double) -> OfxStatus,
    pub prop_set_int: unsafe extern "C" fn(P, S, c_int, c_int) -> OfxStatus,
    pub prop_set_pointer_n: unsafe extern "C" fn(P, S, c_int, *const *mut c_void) -> OfxStatus,
    pub prop_set_string_n: unsafe extern "C" fn(P, S, c_int, *const S) -> OfxStatus,
    pub prop_set_double_n: unsafe extern "C" fn(P, S, c_int, *const c_double) -> OfxStatus,
    pub prop_set_int_n: unsafe extern "C" fn(P, S, c_int, *const c_int) -> OfxStatus,
    pub prop_get_pointer: unsafe extern "C" fn(P, S, c_int, *mut *mut c_void) -> OfxStatus,
    pub prop_get_string: unsafe extern "C" fn(P, S, c_int, *mut *mut c_char) -> OfxStatus,
    pub prop_get_double: unsafe extern "C" fn(P, S, c_int, *mut c_double) -> OfxStatus,
    pub prop_get_int: unsafe extern "C" fn(P, S, c_int, *mut c_int) -> OfxStatus,
    pub prop_get_pointer_n: unsafe extern "C" fn(P, S, c_int, *mut *mut c_void) -> OfxStatus,
    pub prop_get_string_n: unsafe extern "C" fn(P, S, c_int, *mut *mut c_char) -> OfxStatus,
    pub prop_get_double_n: unsafe extern "C" fn(P, S, c_int, *mut c_double) -> OfxStatus,
    pub prop_get_int_n: unsafe extern "C" fn(P, S, c_int, *mut c_int) -> OfxStatus,
    pub prop_reset: unsafe extern "C" fn(P, S) -> OfxStatus,
    pub prop_get_dimension: unsafe extern "C" fn(P, S, *mut c_int) -> OfxStatus,
}

/// `OfxImageEffectSuiteV1`, in the specification's order.
#[repr(C)]
pub struct OfxImageEffectSuiteV1 {
    pub get_property_set: unsafe extern "C" fn(OfxImageEffectHandle, *mut P) -> OfxStatus,
    pub get_param_set: unsafe extern "C" fn(OfxImageEffectHandle, *mut OfxParamSetHandle) -> OfxStatus,
    pub clip_define: unsafe extern "C" fn(OfxImageEffectHandle, S, *mut P) -> OfxStatus,
    pub clip_get_handle: unsafe extern "C" fn(OfxImageEffectHandle, S, *mut OfxImageClipHandle, *mut P) -> OfxStatus,
    pub clip_get_property_set: unsafe extern "C" fn(OfxImageClipHandle, *mut P) -> OfxStatus,
    pub clip_get_image: unsafe extern "C" fn(OfxImageClipHandle, OfxTime, *const OfxRectD, *mut P) -> OfxStatus,
    pub clip_release_image: unsafe extern "C" fn(P) -> OfxStatus,
    pub clip_get_region_of_definition: unsafe extern "C" fn(OfxImageClipHandle, OfxTime, *mut OfxRectD) -> OfxStatus,
    pub abort: unsafe extern "C" fn(OfxImageEffectHandle) -> c_int,
    pub image_memory_alloc: unsafe extern "C" fn(OfxImageEffectHandle, usize, *mut OfxImageMemoryHandle) -> OfxStatus,
    pub image_memory_free: unsafe extern "C" fn(OfxImageMemoryHandle) -> OfxStatus,
    pub image_memory_lock: unsafe extern "C" fn(OfxImageMemoryHandle, *mut *mut c_void) -> OfxStatus,
    pub image_memory_unlock: unsafe extern "C" fn(OfxImageMemoryHandle) -> OfxStatus,
}

/// `OfxParameterSuiteV1`, in the specification's order. The value functions are C variadic
/// (`paramGetValue(handle, ...)`): pointers to the values to fill for the getters, the values
/// themselves for the setters (doubles, ints or a string, by the parameter's type).
#[repr(C)]
pub struct OfxParameterSuiteV1 {
    pub param_define: unsafe extern "C" fn(OfxParamSetHandle, S, S, *mut P) -> OfxStatus,
    pub param_get_handle: unsafe extern "C" fn(OfxParamSetHandle, S, *mut OfxParamHandle, *mut P) -> OfxStatus,
    pub param_set_get_property_set: unsafe extern "C" fn(OfxParamSetHandle, *mut P) -> OfxStatus,
    pub param_get_property_set: unsafe extern "C" fn(OfxParamHandle, *mut P) -> OfxStatus,
    pub param_get_value: unsafe extern "C" fn(OfxParamHandle, ...) -> OfxStatus,
    pub param_get_value_at_time: unsafe extern "C" fn(OfxParamHandle, OfxTime, ...) -> OfxStatus,
    pub param_get_derivative: unsafe extern "C" fn(OfxParamHandle, OfxTime, ...) -> OfxStatus,
    pub param_get_integral: unsafe extern "C" fn(OfxParamHandle, OfxTime, OfxTime, ...) -> OfxStatus,
    pub param_set_value: unsafe extern "C" fn(OfxParamHandle, ...) -> OfxStatus,
    pub param_set_value_at_time: unsafe extern "C" fn(OfxParamHandle, OfxTime, ...) -> OfxStatus,
    pub param_get_num_keys: unsafe extern "C" fn(OfxParamHandle, *mut c_uint) -> OfxStatus,
    pub param_get_key_time: unsafe extern "C" fn(OfxParamHandle, c_uint, *mut OfxTime) -> OfxStatus,
    pub param_get_key_index: unsafe extern "C" fn(OfxParamHandle, OfxTime, c_int, *mut c_int) -> OfxStatus,
    pub param_delete_key: unsafe extern "C" fn(OfxParamHandle, OfxTime) -> OfxStatus,
    pub param_delete_all_keys: unsafe extern "C" fn(OfxParamHandle) -> OfxStatus,
    pub param_copy: unsafe extern "C" fn(OfxParamHandle, OfxParamHandle, OfxTime, *const OfxRangeD) -> OfxStatus,
    pub param_edit_begin: unsafe extern "C" fn(OfxParamSetHandle, S) -> OfxStatus,
    pub param_edit_end: unsafe extern "C" fn(OfxParamSetHandle) -> OfxStatus,
}

/// `OfxMemorySuiteV1`.
#[repr(C)]
pub struct OfxMemorySuiteV1 {
    pub memory_alloc: unsafe extern "C" fn(*mut c_void, usize, *mut *mut c_void) -> OfxStatus,
    pub memory_free: unsafe extern "C" fn(*mut c_void) -> OfxStatus,
}

/// `OfxThreadFunctionV1`: (thread index, thread count, custom argument).
pub type OfxThreadFunctionV1 = unsafe extern "C" fn(c_uint, c_uint, *mut c_void);

/// `OfxMultiThreadSuiteV1`, in the specification's order.
#[repr(C)]
pub struct OfxMultiThreadSuiteV1 {
    pub multi_thread: unsafe extern "C" fn(Option<OfxThreadFunctionV1>, c_uint, *mut c_void) -> OfxStatus,
    pub multi_thread_num_cpus: unsafe extern "C" fn(*mut c_uint) -> OfxStatus,
    pub multi_thread_index: unsafe extern "C" fn(*mut c_uint) -> OfxStatus,
    pub multi_thread_is_spawned_thread: unsafe extern "C" fn() -> c_int,
    pub mutex_create: unsafe extern "C" fn(*mut OfxMutexHandle, c_int) -> OfxStatus,
    pub mutex_destroy: unsafe extern "C" fn(OfxMutexHandle) -> OfxStatus,
    pub mutex_lock: unsafe extern "C" fn(OfxMutexHandle) -> OfxStatus,
    pub mutex_unlock: unsafe extern "C" fn(OfxMutexHandle) -> OfxStatus,
    pub mutex_try_lock: unsafe extern "C" fn(OfxMutexHandle) -> OfxStatus,
}

/// `OfxMessageSuiteV1`: `message(handle, type, id, format, ...)`, a printf format and its
/// arguments (C variadic).
#[repr(C)]
pub struct OfxMessageSuiteV1 {
    pub message: unsafe extern "C" fn(*mut c_void, S, S, S, ...) -> OfxStatus,
}

/// `OfxMessageSuiteV2`: V1, plus persistent messages.
#[repr(C)]
pub struct OfxMessageSuiteV2 {
    pub message: unsafe extern "C" fn(*mut c_void, S, S, S, ...) -> OfxStatus,
    pub set_persistent_message: unsafe extern "C" fn(*mut c_void, S, S, S, ...) -> OfxStatus,
    pub clear_persistent_message: unsafe extern "C" fn(*mut c_void) -> OfxStatus,
}

/// `OfxProgressSuiteV1`.
#[repr(C)]
pub struct OfxProgressSuiteV1 {
    pub progress_start: unsafe extern "C" fn(*mut c_void, S) -> OfxStatus,
    pub progress_update: unsafe extern "C" fn(*mut c_void, c_double) -> OfxStatus,
    pub progress_end: unsafe extern "C" fn(*mut c_void) -> OfxStatus,
}

/// `OfxProgressSuiteV2`: a message identifier added to the start.
#[repr(C)]
pub struct OfxProgressSuiteV2 {
    pub progress_start: unsafe extern "C" fn(*mut c_void, S, S) -> OfxStatus,
    pub progress_update: unsafe extern "C" fn(*mut c_void, c_double) -> OfxStatus,
    pub progress_end: unsafe extern "C" fn(*mut c_void) -> OfxStatus,
}

/// `OfxTimeLineSuiteV1`.
#[repr(C)]
pub struct OfxTimeLineSuiteV1 {
    pub get_time: unsafe extern "C" fn(*mut c_void, *mut c_double) -> OfxStatus,
    pub goto_time: unsafe extern "C" fn(*mut c_void, c_double) -> OfxStatus,
    pub get_time_bounds: unsafe extern "C" fn(*mut c_void, *mut c_double, *mut c_double) -> OfxStatus,
}
