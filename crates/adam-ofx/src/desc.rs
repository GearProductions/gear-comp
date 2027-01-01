//! What the describe pass finds out about a plug-in: the record `gear-comp-ofx-host --describe`
//! prints as JSON, the scan caches and the application lists in its menus.

use serde::{Deserialize, Serialize};

/// One image effect plug-in of a binary.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PluginDesc {
    /// Its identifier (`pluginIdentifier`), e.g. `com.example.blur`.
    pub id: String,
    pub version_major: u32,
    pub version_minor: u32,
    /// Its position in the binary (`OfxGetPlugin(index)`).
    pub index: usize,
    /// `OfxPropLabel` (the identifier when the plug-in gives none).
    pub label: String,
    /// `OfxImageEffectPluginPropGrouping`: the menu path, `/` separated (may be empty).
    pub grouping: String,
    /// `OfxPropPluginDescription`.
    pub description: String,
    /// The contexts it supports that Gear Comp hosts (Filter, General, Generator), each
    /// described; short names, without the `OfxImageEffectContext` prefix.
    pub contexts: Vec<String>,
    /// The context `clips` and `params` were described in: Filter first, then General, then
    /// Generator.
    pub context: String,
    pub clips: Vec<ClipDesc>,
    pub params: Vec<ParamDesc>,
    /// `OfxImageEffectPropSupportsTiles`.
    pub supports_tiles: bool,
    /// `OfxImageEffectPluginRenderThreadSafety`: Unsafe, InstanceSafe or FullySafe.
    pub thread_safety: String,
    /// `OfxImageEffectPluginPropHostFrameThreading`.
    pub host_frame_threading: bool,
    /// The bit depths it renders (`OfxImageEffectPropSupportedPixelDepths`, short names).
    pub pixel_depths: Vec<String>,
    pub gpu_render_flags: GpuFlags,
    /// The `.ofx.bundle` folder (empty for a binary outside a bundle).
    pub bundle_path: String,
    /// The `.ofx` binary.
    pub binary_path: String,
}

/// What GPU rendering a plug-in offers: each "false", "true" or "needed" as the plug-in says;
/// empty when it says nothing.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuFlags {
    pub opengl: String,
    pub cuda: String,
    pub metal: String,
    pub opencl: String,
}

/// One clip (image input or the output).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ClipDesc {
    pub name: String,
    pub optional: bool,
    pub is_mask: bool,
    /// The components it accepts (RGBA, RGB, Alpha), short names.
    pub components: Vec<String>,
}

/// One parameter.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ParamDesc {
    pub name: String,
    /// Its type without the `OfxParamType` prefix: Double, Integer, Boolean, Choice, RGBA…
    pub kind: String,
    pub label: String,
    pub hint: String,
    /// `OfxParamPropDefault`: a number, a list of numbers (2D, 3D, colours), a string or a
    /// boolean; null when it has none (groups, pages, buttons).
    pub default: serde_json::Value,
    /// `OfxParamPropMin` / `OfxParamPropMax` (and display range), same shape as `default`.
    pub min: serde_json::Value,
    pub max: serde_json::Value,
    pub display_min: serde_json::Value,
    pub display_max: serde_json::Value,
    /// A choice's options.
    pub options: Vec<String>,
    /// The group it is in (`OfxParamPropParent`).
    pub parent: String,
    /// The page that lists it (`OfxParamPropPageChild` of a page parameter).
    pub page: String,
    pub animates: bool,
    pub secret: bool,
}

impl PluginDesc {
    /// The menu path of its grouping, cleaned (empty parts dropped).
    pub fn group_path(&self) -> Vec<String> {
        self.grouping.split('/').map(str::trim).filter(|s| !s.is_empty()).map(String::from).collect()
    }

    /// "id v1.2", for hover texts and logs.
    pub fn id_version(&self) -> String {
        format!("{} v{}.{}", self.id, self.version_major, self.version_minor)
    }
}
