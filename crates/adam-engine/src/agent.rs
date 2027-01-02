//! Agent tools: what an assistant (a language model) may do in a scene, as typed calls with
//! JSON arguments and JSON results. The model never runs code: it asks for these, Gear Comp does
//! them and measures. Images are never returned, only numbers (statistics, pixel values).
//!
//! Node types come from the interface's catalog (`Catalog`), so the agent creates exactly
//! what a user would from the Node menu.

use crate::*;
use serde_json::{json, Value};

/// Node types the agent may create: (catalog name, its default kind).
pub type Catalog = Vec<(&'static str, NodeKind)>;

/// Graph size of a node, for the layout (as drawn without thumbnail).
use crate::{NODE_H, NODE_W};
/// Room left between a tree and its copy.
const TREE_GAP: f32 = 360.0;

/// The tools offered to the model: name, description, JSON schema of the arguments.
pub fn tool_specs() -> Vec<(&'static str, &'static str, Value)> {
    let id = json!({"type": "integer", "description": "node id"});
    vec![
        ("scene_overview", "List every node of the scene: id, name, type, position, inputs (ids), disabled, label (the free text under the node, when set); plus the current frame, the viewed node, the viewers (each one's inputs 1-9 as node ids, its active input, and which viewer is current), the nodes whose output is buffered in memory, the shot's frame range and the in/out points (null = whole shot).", json!({"type": "object", "properties": {}})),
        ("node_details", "Full settings of a node as JSON (\"kind\" holds the typed settings, paths usable with set_params), its input names and sources, its layers, its image size, its frame range (\"frame_range\", null without a sequence or clip upstream), the files it and the nodes upstream of it read (\"files_read\": node, file) and a Write's \"file_written\", its label, its animated paths and its expressions (\"expressions\": path → expression, name, error), and its issues (\"issues\": severity error / warning and text: a missing file or frame, code that does not compile, a failing expression, an unknown node type; the node's badge in the graph), and a Bokeh's \"camera_lens\" (the lens of the Camera on its camera input at this frame, and the focal length, f-stop and focal plane it renders with). \"help\" explains what is not named in the value: the numbered \"params\" (e.g. a Merge's mode, by name, with all the modes), an Expression's language (syntax, functions, reading other layers as layer.channel).", json!({"type": "object", "properties": {"id": id}, "required": ["id"]})),
        ("node_types", "Node types that create_node accepts.", json!({"type": "object", "properties": {}})),
        (
            "find_nodes",
            "Find nodes whose name contains `name` (any case) and/or of type `type`; with `upstream_of`, only among that node and what feeds it; with `downstream_of`, only among what it feeds.",
            json!({"type": "object", "properties": {"name": {"type": "string"}, "type": {"type": "string"}, "upstream_of": {"type": "integer"}, "downstream_of": {"type": "integer"}}}),
        ),
        (
            "insert_node",
            "Create a node right after node `after`: it takes `after` as its main input and everything `after` fed now comes from it (with `only_into`, just that one consumer). Optional extra inputs (e.g. a mask) by slot, settings changes as in set_params, and name.",
            json!({"type": "object", "properties": {"type": {"type": "string"}, "after": {"type": "integer"}, "only_into": {"type": "integer"}, "name": {"type": "string"}, "inputs": {"type": "array", "items": {"type": ["integer", "null"]}}, "changes": {"type": "array", "items": {"type": "object"}}}, "required": ["type", "after"]}),
        ),
        (
            "create_node",
            "Create a node of a type from node_types. inputs: source node ids by input slot (null to leave one empty). Without a position it is placed under its first input, clear of other nodes. A Read starts without a file: set its /kind/Read/path with set_params (#### for the frame number of a sequence).",
            json!({"type": "object", "properties": {"type": {"type": "string"}, "name": {"type": "string"}, "inputs": {"type": "array", "items": {"type": ["integer", "null"]}}, "position": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}}, "required": ["type"]}),
        ),
        (
            "set_params",
            "Change settings of a node. Each change: a JSON pointer into node_details' value (e.g. \"/kind/ColorOp/exposure\" or \"/params/0\") and the new value (number, string, bool, array or object).",
            json!({"type": "object", "properties": {"id": id, "changes": {"type": "array", "items": {"type": "object", "properties": {"path": {"type": "string"}, "value": {}}, "required": ["path", "value"]}}}, "required": ["id", "changes"]}),
        ),
        (
            "set_key",
            "Set an animation key on a numeric setting (JSON pointer as in set_params) at a frame. `interp`: shape of the segment leaving this key, as in the curve editor: bezier (smooth, the default), linear, constant (value held until the next key), ease (zero slope at both ends), catmull_rom (smooth through the keys, its slope on a key from the key before to the key after).",
            json!({"type": "object", "properties": {"id": id, "path": {"type": "string"}, "frame": {"type": "number"}, "value": {"type": "number"}, "interp": {"type": "string", "enum": ["bezier", "linear", "constant", "ease", "catmull_rom"]}}, "required": ["id", "path", "frame", "value"]}),
        ),
        (
            "move_keys",
            "Move animation keys in time, as the Dope Sheet does: the keys of node `id` (only setting `path` when given, a JSON pointer as in set_params) between frames `from` and `to` (both included; all when left out) go to pivot + (frame − pivot) × `scale` + `offset`, rounded to whole frames. `scale` defaults to 1 and `pivot` to the first key moved. A key left in place where a moved key lands is replaced by it. Returns how many keys moved.",
            json!({"type": "object", "properties": {"id": id, "path": {"type": "string"}, "from": {"type": "number"}, "to": {"type": "number"}, "offset": {"type": "number"}, "scale": {"type": "number"}, "pivot": {"type": "number"}}, "required": ["id"]}),
        ),
        ("delete_key", "Delete the animation key of a setting at one frame (the other keys stay; with no key left the setting keeps its current value).", json!({"type": "object", "properties": {"id": id, "path": {"type": "string"}, "frame": {"type": "number"}}, "required": ["id", "path", "frame"]})),
        ("remove_animation", "Remove the animation of a setting, keys and expression (it keeps its current value).", json!({"type": "object", "properties": {"id": id, "path": {"type": "string"}}, "required": ["id", "path"]})),
        (
            "set_expression",
            "Link a numeric setting to an expression computed on every frame: \"Transform1.translate.x * 2\", \"frame / 24\", \"sin(time * 2 * pi) * 0.1 + curve\". It reads frame, fps, time (= frame / fps), curve (the setting's own keys, or without keys its value when the expression was set), pi, e, and other settings by node name and path: NodeName.field, array elements as [i] or .x .y .z .w / .r .g .b .a, numbered settings as params[i]; a path without node name is a setting of this node. Same operators and functions as the Expression node (C syntax, GLSL functions: sin, abs, clamp, mix, smoothstep, min, max…). `path`: the setting, as a JSON pointer as in set_params (\"/kind/Transform/translate/0\") or by name (\"translate.x\"). An empty expression removes it (the setting keeps its value, its keys stay). Refused, with the reason, when it does not compile or reads itself through other expressions (cycle). Returns the setting's name for other expressions and the value it gives now. node_details lists a node's expressions.",
            json!({"type": "object", "properties": {"id": id, "path": {"type": "string"}, "expression": {"type": "string"}}, "required": ["id", "path", "expression"]}),
        ),
        (
            "copy_setting",
            "Copy one numeric setting onto another, as dragging a setting onto another in the Properties panel does. `what`: value (the value it has now; the target's expression goes, its keys stay with a key at the current frame), animation (its keys and expression; a setting without animation gives its value and the target's animation goes) or link (the target gets the expression \"Node.setting\" reading the source on every frame; refused, with the reason, when it would close a cycle). Paths as in set_params (JSON pointer) or by name as in set_expression; `from` and `to` may be the same node.",
            json!({"type": "object", "properties": {"from": {"type": "integer", "description": "source node id"}, "from_path": {"type": "string"}, "to": {"type": "integer", "description": "target node id"}, "to_path": {"type": "string"}, "what": {"type": "string", "enum": ["value", "animation", "link"]}}, "required": ["from", "from_path", "to", "to_path", "what"]}),
        ),
        ("connect", "Connect node `from` to input slot `input` of node `to` (slot numbers as listed by node_details).", json!({"type": "object", "properties": {"from": {"type": "integer"}, "to": {"type": "integer"}, "input": {"type": "integer"}}, "required": ["from", "to", "input"]})),
        ("disconnect", "Empty input slot `input` of node `to`.", json!({"type": "object", "properties": {"to": {"type": "integer"}, "input": {"type": "integer"}}, "required": ["to", "input"]})),
        (
            "file_paths",
            "Move or edit the file paths of Read and Write nodes (`ids`; default: every Read and Write of the scene for “replace”, required otherwise). `action`: “version_up”, “version_down”, “version_latest” (the v001-style version of the path, folder and file name together: a Read goes to the next / previous / highest version that exists on disk, a Write up or down by one whether it exists or not, and to the highest on disk for latest), “camera_next”, “camera_previous” (the cam01 / camA token of the path, to the next or previous camera that exists on disk), or “replace” (each `find` in the paths replaced by `replace`, letters compared without case unless `match_case`; with `preview`: true nothing changes, the changes are only listed). A Read opens its new file in its mode (still image or sequence). Returns the nodes changed (id, name, old and new path) and why the others did not move.",
            json!({"type": "object", "properties": {"action": {"type": "string", "enum": ["version_up", "version_down", "version_latest", "camera_next", "camera_previous", "replace"]}, "ids": {"type": "array", "items": {"type": "integer"}}, "find": {"type": "string"}, "replace": {"type": "string"}, "match_case": {"type": "boolean"}, "preview": {"type": "boolean"}}, "required": ["action"]}),
        ),
        ("set_disabled", "Put a node aside (disabled: the image passes through it unchanged) or bring it back.", json!({"type": "object", "properties": {"id": id, "disabled": {"type": "boolean"}}, "required": ["id", "disabled"]})),
        ("delete_node", "Delete a node; its main input is reconnected to what it fed. Prefer set_disabled when unsure.", json!({"type": "object", "properties": {"id": id}, "required": ["id"]})),
        ("rename_node", "Rename a node; with `label`, also sets the free text shown under it in the graph (an empty label removes it).", json!({"type": "object", "properties": {"id": id, "name": {"type": "string"}, "label": {"type": "string"}}, "required": ["id", "name"]})),
        (
            "layout_nodes",
            "Node Graph layout commands, as the keys do. `action`: \"auto_place\" (L: `ids`, or every node without ids, placed under the source of their main input, siblings side by side, nodes without input left in place), \"splay\" (U: the other `ids`, in order, feed the inputs of the last one, main input first (a Merge: B then A), replacing what they had; `first`: the first id takes them, as Shift+U), \"splay_to_a\" (Alt+U: onto the A input of the last id, each further node through a new Merge inserted under it; `first` as above), \"connect_backward_a\" (Alt+Shift+Y: the last id feeds the A input of the others, their main input when they have no A), \"swap_inputs\" (Shift+X: A and B of each id swapped), \"move_up\" / \"move_down\" (Ctrl+Up / Ctrl+Down: the first id changes places with the node above / below it in its branch), \"branch\" (Alt+B: copies of `ids` as a new branch to their right, reading the same inputs). Returns what was connected, made or moved.",
            json!({"type": "object", "properties": {"action": {"type": "string", "enum": ["auto_place", "splay", "splay_to_a", "connect_backward_a", "swap_inputs", "move_up", "move_down", "branch"]}, "ids": {"type": "array", "items": {"type": "integer"}}, "first": {"type": "boolean"}}, "required": ["action"]}),
        ),
        ("move_nodes", "Move nodes in the graph by (dx, dy).", json!({"type": "object", "properties": {"ids": {"type": "array", "items": {"type": "integer"}}, "dx": {"type": "number"}, "dy": {"type": "number"}}, "required": ["ids", "dx", "dy"]})),
        (
            "duplicate_tree",
            "Duplicate the tree ending at node `id` (it and everything upstream; with share_sources the copy reuses the same Read nodes). The copy is laid to the right of the whole graph with room to read it. Returns the old → new ids and the copy's output.",
            json!({"type": "object", "properties": {"id": id, "share_sources": {"type": "boolean"}}, "required": ["id"]}),
        ),
        ("recompose", "Build a new recomposition tree from a Read node (its render passes summed back per lobe), laid out clear of the graph. Returns its output node (a Merge “alpha of A”: the summed passes' colour from B, the beauty's alpha from A, since the passes carry no alpha) and what each part is. A render that also wrote its beauty before denoising (beauty_noisy) keeps its denoised beauty: rgba + (the sum − the untouched sum, the group denoise_ref), chosen by the Switch keep_denoise (1; 0: the plain sum).", json!({"type": "object", "properties": {"read": {"type": "integer"}}, "required": ["read"]})),
        (
            "camera_from_exr",
            "Make a Camera from a 3D render's EXR metadata, for a render that came without its scene: the camera each frame's header carries (worldToCamera, worldToNDC, and when written the focal length, film back, f-stop, focus distance and clipping planes), one sample per frame, read header by header (no pixel decoded). From Read `read_id` (its sequence, frame range and frame offset) or from `path` (one EXR, or a sequence pattern such as render.####.exr). Fills Camera `camera_id`, else creates a Camera beside the Read. The focal length comes from the metadata, else from the projection (worldToNDC) with the film back a frame gives, else with 24.576 mm assumed; an f-stop or focus distance not written is 0 (unknown). Frames without a camera are skipped and counted; none at all is an error. Returns the camera's id and name, whether it was created, the frames, where each value came from (\"sources\": source → frames) and a one-line \"summary\".",
            json!({"type": "object", "properties": {"read_id": {"type": "integer", "description": "Read node id"}, "path": {"type": "string"}, "camera_id": {"type": "integer", "description": "Camera node id"}}}),
        ),
        (
            "view_node",
            "Show a node in the viewer. `viewer` (1 to the scene's count, see scene_overview): that viewer becomes the current one first; `input` (1-9): the viewer input it goes to, which becomes the active one (default: the active input).",
            json!({"type": "object", "properties": {"id": id, "viewer": {"type": "integer", "minimum": 1, "maximum": crate::MAX_VIEWERS}, "input": {"type": "integer", "minimum": 1, "maximum": crate::VIEWER_INPUTS}}, "required": ["id"]}),
        ),
        ("set_frame", "Go to a frame.", json!({"type": "object", "properties": {"frame": {"type": "integer"}}, "required": ["frame"]})),
        (
            "set_views",
            "The scene's views (stereo: [\"left\", \"right\"]; [] for none) and/or the view shown. Reads pick their file with %V / %v in their path; Writes write one file per view. Returns the views and the view shown.",
            json!({"type": "object", "properties": {"views": {"type": "array", "items": {"type": "string"}}, "view": {"type": "string"}}}),
        ),
        (
            "playback",
            "Play the shot in the viewer like the Space / L / J keys: `action` = \"play\", \"reverse\", \"stop\" or \"status\". Returns whether it plays, the current frame, the frame rate actually displayed (average over the last second, 0 when stopped) and the shot's fps; call \"status\" again after a few seconds to read the playback speed. Only in Gear Comp's window.",
            json!({"type": "object", "properties": {"action": {"type": "string", "enum": ["play", "reverse", "stop", "status"]}}, "required": ["action"]}),
        ),
        (
            "set_in_out",
            "Set the playback range, as the I and O keys do: `in` and/or `out` (frames; one alone keeps the other end), or `clear: true` to play the whole shot again; `clear_in` / `clear_out` (as Alt+I / Alt+O) put back only the start or only the end of the shot. Returns the range in force and the shot's full range.",
            json!({"type": "object", "properties": {"in": {"type": "integer"}, "out": {"type": "integer"}, "clear": {"type": "boolean"}, "clear_in": {"type": "boolean"}, "clear_out": {"type": "boolean"}}}),
        ),
        (
            "image_stats",
            "Measure a node's image (layer rgba by default) over the whole image or a rectangle [x0, y0, x1, y1] in full-resolution pixels (y down): per channel mean, min, max, 1st/50th/99th percentiles; luminance, saturation and hue (degrees) means; clipped and broken (NaN/inf) pixel shares. Values are scene-linear (ACEScg).",
            json!({"type": "object", "properties": {"id": id, "layer": {"type": "string"}, "rect": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}}, "required": ["id"]}),
        ),
        (
            "compare_images",
            "Compare two nodes' images (same rectangle option): mean per channel of each, their ratio (b / a), luminance ratio, saturation and hue differences, mean absolute difference.",
            json!({"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}, "rect": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}}, "required": ["a", "b"]}),
        ),
        ("pick_pixel", "Pixel value (4 channels) of a node's layer at (x, y), full-resolution pixels, y down.", json!({"type": "object", "properties": {"id": id, "layer": {"type": "string"}, "x": {"type": "integer"}, "y": {"type": "integer"}}, "required": ["id", "x", "y"]})),
        (
            "measure_analyze",
            "Analyse a Measure node over frames `first` to `last` (both included): at each frame its point or region of its input is read at full resolution and reduced by its statistic (average, minimum, maximum per channel, or luminance average), and the result is keyed on its `value` (r, g, b, a), which any setting's expression reads as Measure1.value.g or Measure1.value[1]. Without `first` / `last`: the in / out points, else the frame range upstream, else the current frame (one given alone: from or to it). The value is a snapshot: analyse again after the image upstream, the point, the region or the statistic changes. The current frame stays. Returns each frame's value (or why it has none: outside the image), how many frames got one, and the name expressions read.",
            json!({"type": "object", "properties": {"id": {"type": "integer", "description": "Measure node id"}, "first": {"type": "integer"}, "last": {"type": "integer"}}, "required": ["id"]}),
        ),
        (
            "highlight_nodes",
            "Show the user nodes: an orange frame around them in the node graph, which centers on them, and a bubble with `text` (what they are, what to do). With `param` (a JSON pointer as in set_params, or the setting's visible name), the first node is selected and that setting is framed in its panel (numeric settings). With `ui`, an element of the interface is framed too (see highlight_ui). Display only: nothing changes in the scene. Replaces any highlight or tour in progress.",
            json!({"type": "object", "properties": {"ids": {"type": "array", "items": {"type": "integer"}}, "text": {"type": "string"}, "param": {"type": "string"}, "ui": {"type": "string"}}}),
        ),
        (
            "start_tour",
            "Guided tour to explain how to do something: steps shown one at a time, the user clicks Next / Previous. Each step frames its nodes (ids, optional), a setting (param, optional) and / or an element of the interface (ui, optional: a menu, menu entry, button, check box, tab, window or label, see highlight_ui) with its text. Display only.",
            json!({"type": "object", "properties": {"title": {"type": "string"}, "steps": {"type": "array", "items": {"type": "object", "properties": {"ids": {"type": "array", "items": {"type": "integer"}}, "text": {"type": "string"}, "param": {"type": "string"}, "ui": {"type": "string"}}, "required": ["text"]}}}, "required": ["steps"]}),
        ),
        (
            "selected_nodes",
            "The nodes the user has selected in the node graph right now (id, name, type) and the active one (shown in the Properties panel). Use it when the user says “this node”, “these nodes”, “the selection”, “what I selected”. scene_overview also returns “selected” and “active”. Only in Gear Comp's window.",
            json!({"type": "object", "properties": {}}),
        ),
        (
            "select_nodes",
            "Select nodes in the node graph, as a click would: the first one becomes the active node, whose settings the Properties panel shows, and the graph is centred on it. To show the user where a node and its settings are, or before a click_ui on its panel. Only in Gear Comp's window.",
            json!({"type": "object", "properties": {"ids": {"type": "array", "items": {"type": "integer"}}}, "required": ["ids"]}),
        ),
        (
            "highlight_ui",
            "Show the user an element of Gear Comp's interface: an orange frame around it, on top of everything, and a bubble with `text`. `ui` names it by its visible text, in English as in this tool list or as shown on screen: a menu (\"Assistant\"), a menu entry as a path (\"Assistant > Connection…\": while the menu is closed its menu pulses, to be opened first), a button (\"Run\"), a check box, a tab (\"Properties\"), a window title or a setting's label. list_ui gives what is on screen now. Display only. Replaces any highlight or tour in progress.",
            json!({"type": "object", "properties": {"ui": {"type": "string"}, "text": {"type": "string"}}, "required": ["ui"]}),
        ),
        ("list_ui", "The elements of the interface on screen now (visible texts of menus, buttons, check boxes, tabs, windows, labels), to name one in highlight_ui, click_ui or a tour step's “ui” (marked “user only” or “runs Python” when click_ui refuses it); and what became of the last click_ui. Also the add-ons' `panels` open and their programs' `addons` sessions (see panel). Only in Gear Comp's window.", json!({"type": "object", "properties": {}})),
        (
            "click_ui",
            "Click an element of Gear Comp's interface for the user, as they would with the mouse (they see an orange ring where it clicks): `ui` names it as in highlight_ui; a path clicks along it (\"Assistant > Connection…\" opens the menu, then clicks the entry). Use it when the user asks you to do it in the interface, or to open a menu, window or tab; prefer the scene tools to change nodes. It acts: buttons do what they do (save…), except those that start a render (refused: use the render tool), those list_ui marks “user only” (always refused: what decides the rights of agents or of third-party code on this computer, such as the Assistant menu's two boxes, all of the Add-ons window; ask the user to click them) and those it marks “runs Python” (refused until the user ticks Assistant > Let agents run Python scripts). A click that would land on one of those drawn over the element named is refused too. The outcome shows in list_ui “last_click”. Only in Gear Comp's window.",
            json!({"type": "object", "properties": {"ui": {"type": "string"}}, "required": ["ui"]}),
        ),
        ("clear_highlights", "Remove the highlights and stop the guided tour.", json!({"type": "object", "properties": {}})),
        (
            "viewer_settings",
            "Read or change how the viewer shows the image (display only: the scene and the exports are unchanged). With no argument, returns the current settings. `exposure` (stops) and `gamma` (display gamma, after the display transform); `overlay`: none, zebra (stripes where scene values go above 1 or below 0) or false_colour (luminance in stops from 18 % grey); `compare`: the active viewer input (A) against `b_input` (1 to 9): off, wipe, side_by_side, difference (|A − B| × `difference_gain`) or blend (`blend` = share of B, 0-1); the wipe line through `wipe_position` ([x, y], 0-1 of the viewer) at `wipe_angle` (degrees, 0 = vertical, B on the right); `guide`: a composition guide or safe area by its name in the viewer bar menu (\"no guide\", \"rule of thirds\", \"safe areas (93 % / 90 %)\", \"safe areas 4:3 (90 % / 80 %)\"…); `mask`: none, 2.39:1, 1.85:1, 16:9 or 4:3, with `mask_darkness` (0-1); `matte` (on / off, as M): the `matte_channel` (r, g, b or a) shown as a tint of `matte_color` ([r, g, b]) at `matte_opacity` (0-1); `input_process`: the name of a node the viewed image goes through before display (\"\" for none), `input_process_on` (as Alt+P); `pixel_aspect` (0: the file's, else a pixel's width over its height) and `ignore_pixel_aspect` (as Ctrl+Shift+P: the pixels shown square); `overlays` (handles and guides shown, as Q); `skip_frames` (Shift+← / →); `view_3d`: the viewer's 3D view, an object with any of `on` (true: the 3D view, false: back to 2D), `view` (perspective, top, bottom, left, right, front, back: orthographic), `through` (a Camera node id to look through, null: the free view), `lock` (true: moving the view moves that camera), `handles` (translate, rotate, scale, off: the handle on the selected Card, Axis, Light or Camera), `handle_axes` (world, local), `soft_selection` (true: moving or turning an object with its handle pulls the objects within `soft_radius` along, `soft_falloff` smooth or linear), `grid`, `grid_spacing`, `grid_lines`, `near`, `far` (0: automatic), `focal` (mm, free view), `background` (\"viewer\" or [r, g, b]); its state comes back under `view_3d`. Only in Gear Comp's window.",
            json!({"type": "object", "properties": {
                "exposure": {"type": "number"},
                "gamma": {"type": "number"},
                "overlay": {"type": "string", "enum": ["none", "zebra", "false_colour"]},
                "compare": {"type": "string", "enum": ["off", "wipe", "side_by_side", "difference", "blend"]},
                "b_input": {"type": "integer", "minimum": 1, "maximum": 9},
                "wipe_position": {"type": "array", "items": {"type": "number"}},
                "wipe_angle": {"type": "number"},
                "difference_gain": {"type": "number"},
                "blend": {"type": "number"},
                "guide": {"type": "string"},
                "mask": {"type": "string", "enum": ["none", "2.39:1", "1.85:1", "16:9", "4:3"]},
                "mask_darkness": {"type": "number"},
                "matte": {"type": "boolean"},
                "matte_channel": {"type": "string", "enum": ["r", "g", "b", "a"]},
                "matte_color": {"type": "array", "items": {"type": "number"}},
                "matte_opacity": {"type": "number"},
                "input_process": {"type": "string"},
                "input_process_on": {"type": "boolean"},
                "pixel_aspect": {"type": "number"},
                "ignore_pixel_aspect": {"type": "boolean"},
                "overlays": {"type": "boolean"},
                "skip_frames": {"type": "integer", "minimum": 1},
                "view_3d": {"type": "object"}
            }}),
        ),
        (
            "list_scenes",
            "List Gear Comp scenes (.gcomp) the user can open. Includes the current scene, open tabs (\"open\", see \
             scene_tabs), recent scenes and files in a folder (the current scene's folder by default), newest first.",

            json!({"type": "object", "properties": {"folder": {"type": "string"}}}),
        ),
        (
            "open_scene",
            "Open another scene (full path, or a file name in the current scene's folder): in a new tab when the open scene has a file or changes (the user's setting; a scene already open in a tab is shown instead), otherwise in place of the current one, the user asked first whether to save its unsaved changes (they may cancel). The other tools wait until the scene is loaded; check with scene_overview.",

            json!({"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}),
        ),
        (
            "add_note",
            "Leave a lasting note in the node graph (saved with the scene), e.g. to explain a setup: placed to the right of the nodes `near`, or at `position` (graph units). Signed ADM. The user can move, edit or delete it.",
            json!({"type": "object", "properties": {"text": {"type": "string"}, "near": {"type": "array", "items": {"type": "integer"}}, "position": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}}, "required": ["text"]}),
        ),
        (
            "set_project",
            "The scene's project settings, as in the timeline: `fps` (playback rate, frames per second) and the animation range `first` / `last` used when no sequence gives one. Only what is given changes. Returns the settings now.",
            json!({"type": "object", "properties": {"fps": {"type": "number"}, "first": {"type": "integer"}, "last": {"type": "integer"}}}),
        ),
        (
            "link_nodes",
            "Linked clones, as the graph's right-click menu: `duplicate` makes a copy of `id` linked to it (same settings, following its changes; the copy's own changes stay as overrides), placed under it; `clone` makes a clone of `id` under it (the settings shared both ways: a change on either changes both; with `force`: a Read too); `link` links `id` to `master` (same type, not a Read); `unlink` makes `id` independent again, keeping its current settings. Returns the new node for duplicate and clone.",
            json!({"type": "object", "properties": {"action": {"type": "string", "enum": ["duplicate", "clone", "link", "unlink"]}, "id": id, "master": {"type": "integer"}, "force": {"type": "boolean"}}, "required": ["action", "id"]}),
        ),
        (
            "group_nodes",
            "Groups, as Ctrl+G / Ctrl+Alt+G in the graph. `action`: `collapse` puts the nodes `ids` (of one graph level) into a new Group node where they were (each node feeding them from outside becomes an input of the group, what they fed is fed by the group) and returns its id; `expand` gives Group node `id`'s nodes back to the graph it is in; `contents` lists the nodes inside Group node `id` (ids, names, types: work on them with the other tools; its Input and Output nodes stand for its inputs and its image); `expose` shows setting `path` (a JSON pointer as in set_params) of node `node`, inside a group, on the group's panel, named `label`. In scene_overview, a node inside a group has `group`: its Group node's id.",
            json!({"type": "object", "properties": {"action": {"type": "string", "enum": ["collapse", "expand", "contents", "expose"]}, "ids": {"type": "array", "items": {"type": "integer"}}, "id": id, "node": {"type": "integer"}, "path": {"type": "string"}, "label": {"type": "string"}}, "required": ["action"]}),
        ),
        (
            "node_style",
            "How nodes look in the graph, as the user sets it: `color` [r, g, b] 0-255 (C key; null puts back the type's colour), `hide_input` (Alt+H: the input wires hidden except masks, shown when selected), `hide_mask` (Alt+Shift+H: the mask wire hidden, shown when selected), `thumbnail` (the image on the node), `show_file` (Q: a Read's or a Write's file name under it). `bookmark` (Ctrl+Shift+B: the node is listed by J, the graph's list of bookmarked nodes to jump to). Only what is given changes.",
            json!({"type": "object", "properties": {"ids": {"type": "array", "items": {"type": "integer"}}, "color": {"type": ["array", "null"], "items": {"type": "integer"}, "minItems": 3, "maxItems": 3}, "hide_input": {"type": "boolean"}, "hide_mask": {"type": "boolean"}, "thumbnail": {"type": "boolean"}, "show_file": {"type": "boolean"}, "bookmark": {"type": "boolean"}}, "required": ["ids"]}),
        ),
        (
            "add_backdrop",
            "A backdrop (Shift+B): a translucent frame behind the nodes `ids`, titled `title` (default Backdrop), with a margin; moving it in the graph carries along what it contains. `color` [r, g, b] 0-255.",
            json!({"type": "object", "properties": {"ids": {"type": "array", "items": {"type": "integer"}}, "title": {"type": "string"}, "color": {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3}}, "required": ["ids"]}),
        ),
        (
            "save_scene",
            "Save the scene as in the File menu. `save` (the default) writes to the open file, whatever its ending. An untitled \
             scene needs `path`. `save_as` writes to `path` and opens it; a new file ends in .gcomp. `new_version` saves the \
             scene as its next version beside it (shot_v001.gcomp -> shot_v002.gcomp), never over an existing file. Only in \
             Gear Comp's window.",
            json!({"type": "object", "properties": {"mode": {"type": "string", "enum": ["save", "save_as", "new_version"]}, "path": {"type": "string"}}}),
        ),
        (
            "new_scene",
            "A new empty scene, as File > New: in a new tab when the open scene has a file or changes (the user's setting), otherwise in its place; if it would replace a scene with unsaved changes, the user is asked whether to save them first and may cancel. Only in Gear Comp's window.",
            json!({"type": "object", "properties": {}}),
        ),
        (
            "scene_tabs",
            "The scenes open in Gear Comp's window, one tab each: `list` (the default: index, name, file, unsaved changes, which one is shown), `switch` to the scene `scene` (its index or name from the list, its file name or path), `new` (a new tab with an empty scene), `close` the scene `scene` (default: the one shown; with unsaved changes the user is asked whether to save them and may cancel). The other tools act on the scene shown; from outside Gear Comp (--call, MCP) their `scene` argument names another open scene instead. Only in Gear Comp's window.",
            json!({"type": "object", "properties": {"action": {"type": "string", "enum": ["list", "switch", "new", "close"]}, "scene": {"type": ["string", "integer"]}}}),
        ),
        (
            "history",
            "The user's undo history, as Ctrl+Z / Ctrl+Shift+Z: `undo` or `redo` `steps` steps (default 1); `status` only tells how many steps each way. Every change, the user's and the agents', is a step. Only in Gear Comp's window.",
            json!({"type": "object", "properties": {"action": {"type": "string", "enum": ["undo", "redo", "status"]}, "steps": {"type": "integer"}}, "required": ["action"]}),
        ),
        (
            "render",
            "Render Write nodes, as the Render menu: `start` renders the Write `id` in the window (the interface waits; Esc cancels) or, with `background`, in its own process (the interface stays free; `id` omitted renders every Write); `status` tells whether a render runs in the window and lists the background renders (state, frames, output); `cancel` stops the background render `job` (from status). An agent's `start` replaces no existing file: if a Write's output files exist (a Write with Skip existing is never refused), it is refused, naming the Write, its folder and the number of files; ask the user to start the render themselves (Render menu, F7) or point the Write to a new name. Only in Gear Comp's window.",
            json!({"type": "object", "properties": {"action": {"type": "string", "enum": ["start", "status", "cancel"]}, "id": id, "background": {"type": "boolean"}, "job": {"type": "integer"}}, "required": ["action"]}),
        ),
        // ---- render queue on shared storage (farm_queue.rs, docs/render-queue.md) ----
        (
            "farm_submit",
            "Send the saved scene to a render queue: a folder on shared storage that render machines watch (`gear-comp --worker <folder>` runs on each). Writes one job file in `queue`/todo/; a worker with a free graphics card takes it, renders it and keeps its status up to date (farm_status). The scene's file is rendered as saved, so save it first (save_scene); its path is written as it is, a drive letter turned into its network path when Settings > Paths maps it: a scene on a mapped drive needs a network path (//server/share/…), since the render machine may not have the drive. `outputs`: Write node names (default: every enabled Write); `frames`: a frame list as gear-comp takes it (1001-1100, 1001-1100x2, 1001,1005; default: each Write's own range); `device`: \"auto\" (the first card with `min_free_mb` free, default the render's tile pool, 8000 MB) or a card index from the workers' list; `args`: extra gear-comp flags, only --views, --step, --chunk, --strict, --no-strict, --skip-existing, --frame-timeout, --ocio and --pool (flags that run code or reach another machine are refused). Returns the job's id.",
            json!({"type": "object", "properties": {
                "queue": {"type": "string", "description": "the queue's folder (a network path)"},
                "outputs": {"type": "array", "items": {"type": "string"}},
                "frames": {"type": "string"},
                "device": {"type": ["string", "integer"]},
                "min_free_mb": {"type": "integer", "minimum": 0},
                "args": {"type": "array", "items": {"type": "string"}}
            }, "required": ["queue"]}),
        ),
        (
            "farm_status",
            "A render queue's jobs and workers (see farm_submit): with `id`, that job (folder todo / running / done / failed, the machine running it, the job and its status: state queued / running / done / failed / cancelled, frames_done, frames_total, current_frame, outputs written, error); without, every job of the queue. `workers`: each render machine's cards (index, name, total and free memory in MB, the job on it) and the seconds since it last wrote (more than a minute: it is probably stopped).",
            json!({"type": "object", "properties": {"queue": {"type": "string"}, "id": {"type": "string"}}, "required": ["queue"]}),
        ),
        // ---- Kernel node (kernel.rs): user WGSL on the GPU ----
        (
            "kernel_check",
            "Check a Kernel node's WGSL code without the GPU and without changing the scene (about a millisecond): ok, the image inputs, settings and probes its annotations declare (// @input A, B; // @param name: f32 = 0.5 [0, 1]; // @probe name = C at (x, y)), whether it reads G.frame, errors [{line, col, message, snippet}] with the lines of `source` (snippet: the line and a caret under the place), and warnings in the same form for code that runs but probably not as meant (an input read at a position that does not depend on p: use a probe). The whole kernel language (fn kernel(p: vec2<i32>) -> vec4<f32>, A(p), P.name, G.x…) is in node_details' help of a Kernel node.",
            json!({"type": "object", "properties": {"source": {"type": "string", "description": "the kernel's WGSL code"}}, "required": ["source"]}),
        ),
        (
            "kernel_test",
            "Compile a Kernel's code on the graphics card and run it once, without changing the scene or its undo history: on synthetic images (\"ramp\": u, v, 1 − u; \"noise\"; \"checker\": 32-pixel squares of 0.1 / 0.9; \"solid:r,g,b,a\") of `size` (default [256, 256]), or on nodes of the scene (ids; the result then has the first one's size, measured at a level at most 1024 wide). `inputs` lists A, B, C, D in order (default: A ramp, B noise, C checker, D solid:0.18,0.18,0.18,1). Returns ok, errors as kernel_check (and the graphics driver's), the result's statistics (per channel mean, min, max, percentiles; nan and inf counts), compile and run times, and with `compare` (a node id) its difference to that node (mean and max absolute difference per channel). `values`: settings by name (a number or a list), their defaults otherwise; `frame`: the frame (G.frame).",
            json!({"type": "object", "properties": {
                "source": {"type": "string"},
                "values": {"type": "object", "additionalProperties": {"type": ["number", "array"]}},
                "inputs": {"type": "array", "items": {"type": ["integer", "string"]}},
                "size": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                "frame": {"type": "integer"},
                "compare": {"type": "integer"}
            }, "required": ["source"]}),
        ),
        // ---- Add-on Task node (workflow/): an add-on's task run over a clip ----
        (
            "run_workflow",
            "Start the run of an Add-on Task node: its input frames over its range are exported, handed to the add-on whose task it runs, and the result frames come back into the cache; the node then serves them instead of passing its input through. Returns at once (the window serves the run); follow it with workflow_status. Refused when the node has no task, when an input it needs is not connected, or when its add-on is not installed. A run already going on for this node is replaced.",
            json!({"type": "object", "properties": {"id": id}, "required": ["id"]}),
        ),
        (
            "workflow_status",
            "Add-on Task runs: with `id`, that node's run (under way, or the last one finished: state, progress 0..1, label, eta_s, error) and whether its result is on disk; without, every run under way and the session's log.",
            json!({"type": "object", "properties": {"id": {"type": "integer"}}}),
        ),
        (
            "collect_workflow_result",
            "Copy an Add-on Task node's result (its frames and job.json) out of the cache into a folder beside the saved scene, task_results/<node>_<key>/, and add a Read of that copy beside the node, at the node's range. The Read names the folder relative to the scene, so the scene opens the frames offline, with the cache emptied, and after the project folder moves or is copied elsewhere. Each variant gets its own folder (another setting or seed, or another run of a seed left at -1): collecting it leaves the ones collected before untouched, and collecting the same result again changes nothing. Refused when the result is not in the cache (run_workflow first) or the scene was never saved (save_scene first). Returns {read: the Read's id, folder, path: the Read's path, frames}.",
            json!({"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}),
        ),
        // ---- Matte node (matte_track.rs): objects picked by clicks, followed by the model ----
        (
            "matte_add_object",
            "Add an object to a Matte node (the node's matte is the union of its objects', each followed by the model on its own). Returns its id, for matte_click and matte_track. matte_click makes the first object itself when the node has none.",
            json!({"type": "object", "properties": {"id": id}, "required": ["id"]}),
        ),
        (
            "matte_click",
            "Click on a Matte node's object at frame `frame`, as in the viewer: `x`, `y` in full-resolution pixels of the node's input, y DOWN (0 at the top, as pick_pixel and image_stats; the node stores y up), `positive` true (default: this is the object) or false (this is not it, e.g. a part to leave out). `object`: an object id (matte_add_object); default the node's last object, made when the node has none. The frame becomes a key frame of the object. In Gear Comp's window its matte is computed at once (follow it with matte_status); without a window matte_track computes it. Returns the object and its clicks on that frame (y down).",
            json!({"type": "object", "properties": {"id": id, "object": {"type": "integer"}, "frame": {"type": "integer"}, "x": {"type": "number"}, "y": {"type": "number"}, "positive": {"type": "boolean"}}, "required": ["id", "frame", "x", "y"]}),
        ),
        (
            "matte_clear",
            "Remove clicks of a Matte node, with the mattes that came from them: `object` and `frame`: that object's clicks on that frame; `frame` alone: every object's clicks on that frame; `object` alone: the object, its clicks and its mattes; neither: every object, click and matte.",
            json!({"type": "object", "properties": {"id": id, "object": {"type": "integer"}, "frame": {"type": "integer"}}, "required": ["id"]}),
        ),
        (
            "matte_track",
            "Follow a Matte node's objects through the shot with the segmentation model on this computer, as the panel's Track buttons: `direction` forward (from the frame after `from` to `last`), backward (from the frame before `from` to `first`), all (the default: the whole shot, from the first key frame forward, then backward) or keys (only the clicked frames). Key frames whose clicks the model does not have yet are computed first. `object`: only that object (default: every object with clicks); `from`: default the current frame; `first` / `last`: the shot (default: the frames of what the node reads). Each frame's matte goes to the object's .gcmatte file beside the scene (in the data folder for a scene never saved), which the node and the renders read. Without a window it blocks until the run ends and returns the key frames computed, frames_followed, the frames, the files, the doubtful frames (where the model is unsure: check them first) and the seconds. In Gear Comp's window it returns at once (the window runs it, the viewer showing each frame); follow it with matte_status. The model sees the frames through the viewer's view as the window does: without a window, the OCIO config's default display and view when it is an ACES view (else plain sRGB), so a viewer set to another view in the window can give slightly different mattes. Refused when the model is not installed (it is never downloaded here).",
            json!({"type": "object", "properties": {"id": id, "object": {"type": "integer"}, "direction": {"type": "string", "enum": ["forward", "backward", "all", "keys"]}, "from": {"type": "integer"}, "first": {"type": "integer"}, "last": {"type": "integer"}}, "required": ["id"]}),
        ),
        (
            "matte_status",
            "The Matte tracking: in Gear Comp's window whether a run goes on (node, frames done, progress 0..1) and the panel's last message (error true when it failed); without a window nothing runs between calls, and `last` is the report of the last matte_track.",
            json!({"type": "object", "properties": {}}),
        ),
        // Python scripting (script_host, python_api)
        (
            "run_python",
            "Run Python code in Gear Comp's script host (Python 3, the `gear_comp` package imported, numpy when Gear Comp's Python has it) and return {ok, stdout, stderr, value (the last expression's value, as JSON when it can be), repr, error, traceback (the lines of your code only), line}. The code shares one namespace with the Script Editor's runs (variables stay from one run to the next). It calls Gear Comp's tools as gear_comp.tools.<tool>(…) or through gear_comp.Scene() / Node objects: read scripting_reference first. Refused unless the user ticked Assistant > Let agents run Python scripts (off by default; only the user can tick it), because the code runs with the user's rights on this computer. The scene changes it makes are one undo step. `timeout_s`: default 60, at most 900; past it the script host is stopped and its variables are lost. Only in Gear Comp's window, or gear-comp --agent with --allow-python.",
            json!({"type": "object", "properties": {"code": {"type": "string"}, "timeout_s": {"type": "number"}}, "required": ["code"]}),
        ),
        (
            "script_editor",
            "Read or write the code in the Script Editor (Scripts > Script Editor), for the user to read, change and run themselves. Without `code`: returns the editor's code, its file (null: unsaved), lines, error_line (the line its last run failed at), running, and `output`, the last lines of the editor's output ({kind: code | stdout | stderr | value | error | info | warn, text}), to see what the user's run printed or why it failed, and `history`, the last scripts run from the editor, newest first ({code, file}; the user browses them with Ctrl+[ / Ctrl+]). With `code`: puts it in the editor and shows the editor, never runs it. `mode`: replace (default: the code becomes an unsaved script; the user's previous code stays one click away, “Restore previous code”) or append (added at the end, the file kept). Use it when the user asks for a script to try or keep; to run code yourself use run_python. Does not change the scene. Only in Gear Comp's window.",
            json!({"type": "object", "properties": {"code": {"type": "string"}, "mode": {"type": "string", "enum": ["replace", "append"]}}}),
        ),
        (
            "scripting_reference",
            "The Python scripting reference: calling the tools from Python (gear_comp.tools.<tool>, gear_comp.Scene / Node), pixels as numpy arrays (gear_comp.pixels, gear_comp.show), Scripts menu entries, panels and events (gear_comp.menu, gear_comp.panel, gear_comp.on), startup scripts and render-farm hooks. `topic`: overview (default), scene, pixels, ui, host, tools (every tool as a Python signature) or all. Read-only.",
            json!({"type": "object", "properties": {"topic": {"type": "string"}}}),
        ),
        // --- add-ons (addon_commands.rs; the schemas are the shared crate's)
        (
            "addon_commands",
            "The commands the installed add-ons offer (start a server, free the graphics card, step to the next cut…): {addons: [{id, name, commands: [{name, summary, schema (its arguments), changes (true: it writes files or changes the scene)}]}]}. Nothing is started by asking. An add-on whose commands cannot be read has an “error”.",
            json!({"type": "object", "properties": {}, "additionalProperties": false}),
        ),
        (
            "addon_command",
            "Run a command of an add-on (addon_commands lists them) and return its answer, with `session`, how often its program was started (see panel). Its program starts if it was not running, and no panel of it needs to be open; the window stays usable meanwhile. An error starts with its code (bad_argument, unknown_command, timeout…). Not in a batch.",
            json!({"type": "object", "additionalProperties": false, "required": ["addon", "command", "arguments"], "properties": {"addon": {"type": "string"}, "command": {"type": "string"}, "arguments": {"type": "object"}}}),
        ),
        (
            "panel",
            "Open the panel of an add-on in Gear Comp's window, or close it with `open` false (default true): `key` names it, \"<add-on>/<panel>\" (an unknown key is answered with this session's panels). Returns what list_ui says of the add-ons: `panels`, the keys of the panels open now, and `addons`, [{id, session}], how often each add-on's program was started: when it differs from the last time, the program was started again and lost what it held. Only in Gear Comp's window.",
            json!({"type": "object", "properties": {"key": {"type": "string"}, "open": {"type": "boolean"}}, "required": ["key"]}),
        ),
        // --- trying things safely, scripts (agent_robust.rs)
        (
            "checkpoint",
            "Remember the graph as it is now (nodes, settings, connections, animation, like an undo step) to come back to it with revert: try a change, measure it, revert if it is worse. Kept in memory for this session only, not in the scene file: the last 50 (the oldest are dropped). Returns its id, label and node count.",
            json!({"type": "object", "properties": {"label": {"type": "string"}}}),
        ),
        (
            "revert",
            "Put the graph back exactly as it was at a checkpoint (id from checkpoint or list_checkpoints): nodes, settings, connections, animation. The current frame stays and the Reads open their files again. The checkpoint is kept (revert to it again later). In Gear Comp's window it is one undo step. Refused for a checkpoint of another scene.",
            json!({"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}),
        ),
        ("list_checkpoints", "The checkpoints kept, oldest first: id, label, node count, frame, scene, seconds since, and whether it belongs to the open scene.", json!({"type": "object", "properties": {}})),
        (
            "batch",
            "Run several tools in one call, in order: `calls` = [{\"tool\": name, \"args\": {…}}] (at most 1000), each one exactly as if called alone (same checks and permissions; the window-only tools work in Gear Comp's window). With stop_on_error (default true) the batch stops at the first failure; the calls before it stay done (take a checkpoint first to undo them all with revert). Returns `results`: one {ok: true, result} or {ok: false, error} per call run, in order, `ran`, `failed`, and `stopped_at` (index of the failed call) when it stopped. In Gear Comp's window the whole batch is one undo step. Use it for many small edits (a hundred set_params: one round trip). A batch cannot contain another batch.",
            json!({"type": "object", "properties": {"calls": {"type": "array", "items": {"type": "object", "properties": {"tool": {"type": "string"}, "args": {"type": "object"}}, "required": ["tool"]}}, "stop_on_error": {"type": "boolean"}}, "required": ["calls"]}),
        ),
        (
            "export_pixels",
            "Write a node's pixels to a NumPy .npy file for a script to analyse (numpy.load): float32, shape (height, width, channels), C order, top image row first, scene-linear ACEScg values. `layer`: rgba (default, 4 channels) or a layer name from node_details (its channels, 1 to 4); `rect`: [x0, y0, x1, y1] in full-resolution pixels, y down, x1 and y1 excluded, as in image_stats (default: the whole image); `level`: 0 full resolution (default), 1 half, 2 quarter… (the rect is still in full-resolution pixels); `frame`: computed at that frame (the current frame stays); `path`: the file to write, ending in .npy (default: a new file in exchange/ of Gear Comp's cache folder); an existing file is refused unless `overwrite`: true, and is then replaced whole (written next to it, then renamed). Refused above 8192 × 8192 × 4 values unless `force`: true. Returns path, width, height, channels, dtype (\"float32\"), shape, channel_names, the rect read (full-resolution pixels) and the frame.",
            json!({"type": "object", "properties": {"id": id, "frame": {"type": "integer"}, "rect": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}, "layer": {"type": "string"}, "level": {"type": "integer", "minimum": 0}, "path": {"type": "string"}, "overwrite": {"type": "boolean"}, "force": {"type": "boolean"}}, "required": ["id"]}),
        ),
        (
            "import_pixels",
            "Bring an image from a NumPy .npy file (numpy.save) into the scene as a new Read node: float32 or float16, shape (height, width), (height, width, 1), (height, width, 3) or (height, width, 4), C order, top image row first, scene-linear ACEScg values. At most 8192 × 8192 pixels (2^26). One channel gives r = g = b = a (a matte for a mask input); three get an alpha of 1. The pixels are written to an EXR in exchange/ of Gear Comp's cache folder (half from float16, float from float32), which the Read opens. `name`: the node's name (default Import); `x`, `y`: its place in the graph (default: right of the graph). Returns the node's id and name, width, height, channels and the EXR's path.",
            json!({"type": "object", "properties": {"path": {"type": "string"}, "name": {"type": "string"}, "x": {"type": "number"}, "y": {"type": "number"}}, "required": ["path"]}),
        ),
    ]
}

pub(crate) fn arg_id(a: &Value, k: &str) -> Result<usize, String> {
    a.get(k).and_then(Value::as_u64).map(|v| v as usize).ok_or_else(|| format!("missing argument “{k}”"))
}

/// One entry of a tool's `inputs` (create_node, insert_node): null leaves the input empty; an id
/// that is no node is refused (it was dropped silently, and the node made unconnected while the
/// caller thought it fed from that node). So is anything else that is not an id ("3", 3.5, -1, 3.0
/// as some clients send whole numbers): taken for null, it left the input empty without a word.
fn input_arg(g: &Graph, v: &Value, k: usize) -> Result<Option<usize>, String> {
    match v.as_u64() {
        Some(x) if g.get(x as usize).is_some() => Ok(Some(x as usize)),
        Some(x) => Err(format!("no node with id {x} (input {k})")),
        None if v.is_null() => Ok(None),
        None => Err(format!("input {k}: {v} is not a node id (a whole number such as 3, or null for no input)")),
    }
}

/// insert_node's `only_into`, None when it is not given (every node fed by `after` reads the new
/// node). A value that is not a node id ("3", 3.0) is refused: taken as not given, it put the new
/// node before every consumer instead of the one asked.
fn only_into_arg(a: &Value) -> Result<Option<usize>, String> {
    match a.get("only_into") {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_u64().map(|x| Some(x as usize)).ok_or_else(|| format!("“only_into”: {v} is not a node id (a whole number such as 3)")),
    }
}

pub fn node_type(n: &Node) -> String {
    match &n.kind {
        NodeKind::ColorOp(c) => format!("{:?}", c.op),
        k => k.label().to_string(),
    }
}

/// For a node about to be inserted: its first input, other than `main` (fed by the node it is
/// inserted after), that reads one of `consumers`, the nodes about to read the new node instead:
/// (input, its node, the consumer). Wired as asked, the new node read itself through it: a loop,
/// which `connect` refuses and on which the walks up the inputs never end.
fn insert_loop(g: &Graph, inputs: &[Option<usize>], main: usize, consumers: &[(usize, usize)]) -> Option<(usize, usize, usize)> {
    inputs.iter().enumerate().filter(|(k, _)| *k != main).find_map(|(k, s)| {
        let s = (*s)?;
        consumers.iter().find(|(c, _)| g.depends_on(s, *c)).map(|(c, _)| (k, s, *c))
    })
}

/// A node's height in the graph as it is drawn with thumbnails on (the view's default): a node
/// placed under it by its plain height landed on its thumbnail.
fn body_h(n: &crate::Node) -> f32 {
    if n.thumb && !matches!(n.kind, NodeKind::Dot) { 104.0 } else { NODE_H }
}

/// Bounding box of nodes in the graph (x0, y0, x1, y1).
fn bbox(g: &Graph, ids: impl Iterator<Item = usize>) -> Option<[f32; 4]> {
    let mut b: Option<[f32; 4]> = None;
    for i in ids {
        let Some(n) = g.get(i) else { continue };
        let r = [n.pos[0], n.pos[1], n.pos[0] + NODE_W, n.pos[1] + body_h(n)];
        b = Some(match b {
            None => r,
            Some(o) => [o[0].min(r[0]), o[1].min(r[1]), o[2].max(r[2]), o[3].max(r[3])],
        });
    }
    b
}

/// A free place near `want` (moved down until it overlaps no node).
fn free_place(g: &Graph, want: [f32; 2]) -> [f32; 2] {
    let mut p = want;
    for _ in 0..200 {
        // a node at p (its plain height) and each node as drawn, 20 apart
        let hit = g.ids().filter_map(|i| g.get(i)).any(|n| (n.pos[0] - p[0]).abs() < NODE_W + 20.0 && p[1] < n.pos[1] + body_h(n) + 20.0 && n.pos[1] < p[1] + NODE_H + 20.0);
        if !hit {
            break;
        }
        p[1] += NODE_H + 30.0;
    }
    p
}

/// The node and everything it feeds, directly or not.
pub fn downstream(g: &Graph, id: usize) -> Vec<usize> {
    let mut seen = std::collections::BTreeSet::new();
    let mut stack = vec![id];
    while let Some(n) = stack.pop() {
        if !seen.insert(n) {
            continue;
        }
        stack.extend(g.ids().filter(|&i| g.get(i).is_some_and(|x| x.inputs.contains(&Some(n)))));
    }
    seen.into_iter().collect()
}

/// The node and everything upstream of it.
pub fn upstream(g: &Graph, id: usize) -> Vec<usize> {
    let mut seen = std::collections::BTreeSet::new();
    let mut stack = vec![id];
    while let Some(n) = stack.pop() {
        if !seen.insert(n) {
            continue;
        }
        if let Some(node) = g.get(n) {
            stack.extend(node.inputs.iter().flatten().copied());
        }
    }
    seen.into_iter().collect()
}

/// Statistics of the pixels of a layer: read at a level where the image is at most ~1024
/// wide (enough for means and percentiles, fast).
/// Meshes still being read for node `id` (a ReadGeo upstream): waits for them (at most 5 min),
/// so a measure sees the meshes and not the empty image of a read in progress (the window
/// redraws until they arrive; a tool measures once).
pub(crate) fn wait_meshes(e: &mut Engine, id: usize, layer: &str) {
    let t0 = std::time::Instant::now();
    let probe = [TileCoord { tx: 0, ty: 0 }];
    loop {
        // an evaluation starts the reads and collects those that are done
        e.begin_frame();
        let _ = e.eval(id, layer, 6, &probe);
        e.end_frame();
        if !e.readgeo_busy() || t0.elapsed().as_secs() > 300 {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
}

fn layer_stats(e: &mut Engine, id: usize, layer: &str, rect: Option<[f32; 4]>) -> Result<(Vec<[f32; 4]>, [u32; 4]), String> {
    wait_meshes(e, id, layer);
    let (w, h) = e.graph.size(id, &e.sources);
    if w <= 1 && h <= 1 {
        return Err("empty image (nothing connected?)".into());
    }
    let mut level = 0;
    while (w >> level) > 1024 && level < 6 {
        level += 1;
    }
    let (lw, lh) = level_size(w, h, level);
    let s = (1u32 << level) as f32;
    let r = rect.unwrap_or([0.0, 0.0, w as f32, h as f32]);
    let x0 = ((r[0] / s).floor().max(0.0) as u32).min(lw);
    let y0 = ((r[1] / s).floor().max(0.0) as u32).min(lh);
    let x1 = ((r[2] / s).ceil().max(0.0) as u32).min(lw).max(x0 + 1).min(lw);
    let y1 = ((r[3] / s).ceil().max(0.0) as u32).min(lh).max(y0 + 1).min(lh);
    if x1 <= x0 || y1 <= y0 {
        return Err("rectangle outside the image".into());
    }
    let t = TILE;
    let tiles: Vec<TileCoord> = (y0 / t..=(y1 - 1) / t).flat_map(|ty| (x0 / t..=(x1 - 1) / t).map(move |tx| TileCoord { tx, ty })).collect();
    let float = e.layer_is_float(id, layer);
    e.begin_frame();
    let refs = e.eval(id, layer, level, &tiles);
    e.end_frame();
    let mut px = Vec::with_capacity(((x1 - x0) * (y1 - y0)) as usize);
    for (tc, rf) in tiles.iter().zip(refs) {
        if rf[0] == NONE {
            // empty tile: black
            for y in (tc.ty * t).max(y0)..((tc.ty + 1) * t).min(y1) {
                for _ in (tc.tx * t).max(x0)..((tc.tx + 1) * t).min(x1) {
                    let _ = y;
                    px.push([0.0; 4]);
                }
            }
            continue;
        }
        let words = e.read_tile(rf);
        let n = SLOT_U32 as usize;
        let (d0, d1) = (&words[..n], words.get(n..2 * n));
        for y in (tc.ty * t).max(y0)..((tc.ty + 1) * t).min(y1) {
            for x in (tc.tx * t).max(x0)..((tc.tx + 1) * t).min(x1) {
                px.push(crate::vectorblur::vb_raw(float && d1.is_some(), d0, d1, ((y - tc.ty * t) * t + (x - tc.tx * t)) as usize));
            }
        }
    }
    Ok((px, [x0, y0, x1, y1]))
}

/// Luminance (ACEScg), saturation (max − min over max) and hue (degrees) of an RGB value.
fn lsh(c: [f32; 4]) -> (f32, f32, f32) {
    let l = 0.272229 * c[0] + 0.674082 * c[1] + 0.0536895 * c[2];
    let mx = c[0].max(c[1]).max(c[2]);
    let mn = c[0].min(c[1]).min(c[2]);
    let sat = if mx > 1e-6 { (mx - mn) / mx } else { 0.0 };
    let d = mx - mn;
    let hue = if d <= 1e-9 {
        0.0
    } else if mx == c[0] {
        60.0 * (((c[1] - c[2]) / d).rem_euclid(6.0))
    } else if mx == c[1] {
        60.0 * ((c[2] - c[0]) / d + 2.0)
    } else {
        60.0 * ((c[0] - c[1]) / d + 4.0)
    };
    (l, sat, hue)
}

fn summarize(px: &[[f32; 4]]) -> Value {
    let n = px.len().max(1) as f64;
    let mut ch = Vec::new();
    for k in 0..4 {
        let mut v: Vec<f32> = px.iter().map(|p| p[k]).filter(|x| x.is_finite()).collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let q = |f: f64| v.get(((v.len() as f64 - 1.0) * f).round().max(0.0) as usize).copied().unwrap_or(0.0);
        let mean = v.iter().map(|x| *x as f64).sum::<f64>() / v.len().max(1) as f64;
        ch.push(json!({"mean": mean, "min": q(0.0), "p1": q(0.01), "p50": q(0.5), "p99": q(0.99), "max": q(1.0)}));
    }
    let (mut ls, mut ss, mut hx, mut hy, mut clip, mut bad) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize, 0usize);
    for p in px {
        if !p.iter().all(|x| x.is_finite()) {
            bad += 1;
            continue;
        }
        let (l, s, h) = lsh(*p);
        ls += l as f64;
        ss += s as f64;
        // hue averaged on the circle, weighted by saturation
        hx += (s * h.to_radians().cos()) as f64;
        hy += (s * h.to_radians().sin()) as f64;
        if p[0].max(p[1]).max(p[2]) >= 1.0 {
            clip += 1;
        }
    }
    json!({
        "pixels_measured": px.len(),
        "r": ch[0], "g": ch[1], "b": ch[2], "a": ch[3],
        "luminance_mean": ls / n,
        "saturation_mean": ss / n,
        "hue_mean_degrees": hy.atan2(hx).to_degrees().rem_euclid(360.0),
        "share_above_1": clip as f64 / n,
        "share_broken": bad as f64 / n,
    })
}

fn rect_arg(a: &Value) -> Option<[f32; 4]> {
    let r = a.get("rect")?.as_array()?;
    if r.len() != 4 {
        return None;
    }
    let v: Vec<f32> = r.iter().filter_map(|x| x.as_f64().map(|f| f as f32)).collect();
    (v.len() == 4).then(|| [v[0], v[1], v[2], v[3]])
}

/// Runs one tool. The scene is changed in place (the caller keeps the undo history).
/// What node_details' value does not name: the numbered settings of the nodes that have them
/// (with a Merge's mode by name and the list of modes), an Expression's language.
fn help(n: &Node) -> Option<Value> {
    match &n.kind {
        NodeKind::Merge => Some(json!({
            "inputs": "A (slot 0) over B (slot 1), mask (slot 2)",
            "params": {"/params/0": "mode (number, or its name in set_params)", "/params/1": "mix (0 to 1)", "/params/2": "invert mask (0 or 1)"},
            "mode": merge_op_name(n.params[0]).unwrap_or("?"),
            "modes": MERGE_OPS.iter().map(|o| (o.1.to_string(), json!(o.0))).collect::<serde_json::Map<_, _>>(),
            "notes": {"over": "A + B × (1 − A alpha)", "plus": "A + B, alpha included", "alpha of A": "B's colour with A's alpha", "copy": "A", "multiply": "A × B"},
        })),
        NodeKind::Measure(_) => Some(json!({
            "inputs": "the image to measure (slot 0); passed through unchanged",
            "what": "One value per frame read from the image, for expressions: Measure1.value.r / .g / .b / .a (or value[0] to value[3]). The value is a snapshot keyed per frame by an analysis (measure_analyze, or Analyze in its panel), not computed live: analyse again after the image upstream, the point, the region or the statistic changes (its panel says when the current frame is out of date).",
            "settings": {
                "/kind/Measure/mode": "point (the pixel the point lies in) or region (the pixels whose centre lies in the rectangle)",
                "/kind/Measure/statistic": "average, minimum or maximum of each channel, or luminance (average ACEScg luminance in r, g and b, average alpha in a); full resolution, values that are not numbers left out",
                "/kind/Measure/point": "x, y in full-resolution pixels, y up, origin bottom left; keyable, an expression can make it follow a Tracker",
                "/kind/Measure/area": "the region: x, y, r, t (left, bottom, right, top), full-resolution pixels, y up; keyable",
                "/kind/Measure/value": "the result (r, g, b, a) at this frame, keyed on every analysed frame (linear between them)",
                "/kind/Measure/analysed": "frame → fingerprint of what was measured there (to tell an out-of-date value)",
            },
        })),
        NodeKind::ZMerge(_) => Some(json!({
            "inputs": "A (slot 0) and B (slot 1), each with a depth layer; mask (slot 2)",
            "what": "Per pixel the nearer of A and B goes over the other (premultiplied over); where neither has a depth, A over B. The output keeps B's layers, and its depth layer (named as /kind/ZMerge/depth_b) holds the nearer depth.",
            "settings": {
                "/kind/ZMerge/depth_a": "A's depth layer (its first channel), e.g. depth or Z",
                "/kind/ZMerge/depth_b": "B's depth layer (its first channel)",
                "/kind/ZMerge/depth_style": "real (distance) or inverse (1/z)",
                "/kind/ZMerge/zero_is_far": "true: a depth of 0 or below (a render's sky) is infinitely far; not a number, infinities and a missing layer always are",
                "/kind/ZMerge/softness": "distance (scene units) over which the two orders are mixed where the depths are close, half and half at equal depth; 0: hard",
                "/kind/ZMerge/mix": "0 to 1, the result mixed with B",
                "/kind/ZMerge/mask_invert": "invert the mask",
            },
        })),
        NodeKind::Grade => {
            let names = ["blackpoint", "whitepoint", "lift", "gain", "multiply", "offset", "gamma", "mix", "invert mask"];
            let params: serde_json::Map<String, Value> = names.iter().enumerate().map(|(k, s)| (format!("/params/{k}"), json!(s))).collect();
            Some(json!({"params": params}))
        }
        NodeKind::Blur => Some(json!({"params": {"/params/0": "size (pixels)"}})),
        NodeKind::Expression(_) => Some(json!({"language": crate::expr::HELP, "program": "/kind/Expression/program"})),
        NodeKind::Kernel(kp) => Some(json!({
            "language": crate::kernel::HELP,
            "source": "/kind/Kernel/source: the WGSL code; changing it updates the inputs and settings it declares",
            "values": "/kind/Kernel/values/<name>: a setting's numbers (a list; a number for a one-number setting), animatable per element (/kind/Kernel/values/<name>/0)",
            "other": {"/kind/Kernel/mix": "0 to 1, the result mixed with A", "/kind/Kernel/mask_invert": "invert the mask", "/kind/Kernel/width, /kind/Kernel/height": "format without input A (0: the format of what it is merged with, else the project's)", "/kind/Kernel/file": "the linked .wgsl file, read again when it changes (the scene keeps a copy); only the user links one, in the panel (Link to a file…): set_params refuses to change it"},
            "declared": kernel_declared(&kp.source),
            "tools": "kernel_check {source}: errors without the GPU; kernel_test {source, values, inputs, size, compare}: run once on test images, statistics, without changing the scene; gear-comp --check-kernel FILE.wgsl [--json] on the command line",
            "templates": crate::kernel::TEMPLATES.iter().map(|t| t.0).collect::<Vec<_>>(),
        })),
        NodeKind::Matte(_) => Some(json!({
            "inputs": "image (slot 0)",
            "what": "The matte of objects picked by clicks and followed through the shot by a segmentation model on this computer; each object's mattes are kept in a .gcmatte file beside the scene (its \"file\"), which the node reads, so a render needs no model.",
            "objects": "/kind/Matte/objects: each with its id, its clicks per key frame (\"keys\": frame → [x, y UP, 1 the object or 0 not it], full-resolution pixels), its file, its edge settings (choke, softness, edges, reach), the model's confidence per followed frame",
            "settings": {"/kind/Matte/model": "base_plus (finer) or small (faster)", "/kind/Matte/output": "0 Alpha, 1 Premultiplied, 2 Matte only", "/kind/Matte/invert": "invert the matte"},
            "tools": "matte_add_object {id}; matte_click {id, object, frame, x, y (down), positive}; matte_track {id, direction: forward | backward | all | keys}, followed with matte_status in the window; matte_clear {id, object, frame}",
        })),
        NodeKind::Workflow(_) => Some(json!({
            "what": "Runs a task of an add-on over the clips at its inputs (on a machine of the studio's or on this one, as the add-on offers), then serves the frames that come back; until a run, the first input passes through.",
            "task": "/kind/Workflow/task: {\"addon\": id, \"task\": id}, among node_details' \"workflow\" → \"offered\" (listed while the node has no task); the task decides the node's inputs and settings; refused while the add-on is starting: ask again in a moment",
            "settings": "node_details' \"workflow\" → \"params\" lists the settings with their paths, one value each for the whole run (not animatable); a seed at -1 draws a new one at every run; a setting marked hidden keeps its default until the node adds it (the + of the panel's settings, or the whole /kind/Workflow/task/settings)",
            "target": "/kind/Workflow/task/target: where the task runs, one of the add-on's targets (empty: its default)",
            "range": "/kind/Workflow/range: \"Auto\" (the scene's in / out, else the input's frames) or {\"Custom\": {\"first\": 1001, \"last\": 1100}}",
            "tools": "run_workflow {id} starts the run; workflow_status {id} follows it (state, progress, error); the result is keyed by the task, the settings, the range and the clips that went in, so a change calls for a new run (the previous result stays until it finishes); collect_workflow_result {id} copies the result beside the saved scene and reads it from there (offline, and after the project moves)",
        })),
        NodeKind::Ocio(p) => {
            let mut h = ocio_spaces_help();
            h["inputs"] = json!("image (slot 0), mask (slot 1)");
            h["modes"] = json!({
                "ColorSpace": "/kind/Ocio/src → /kind/Ocio/dst (colour space names below; the graph is scene-linear ACEScg)",
                "File": "/kind/Ocio/file: LUT or CDL file path (.cube .3dl .csp .clf .spi1d .spi3d .cc .ccc .cdl…), /kind/Ocio/cccid, /kind/Ocio/interp (Default, Nearest, Linear, Tetrahedral)",
                "Cdl": "/kind/Ocio/slope, /offset, /power (arrays of 3), /saturation; no clamping",
                "Display": "/kind/Ocio/src → /kind/Ocio/display + /kind/Ocio/view (baked into a 3D LUT)",
            });
            h["other"] = json!({"/kind/Ocio/mode": "ColorSpace, File, Cdl or Display", "/kind/Ocio/inverse": "inverse transform", "/kind/Ocio/unpremult": "divide by alpha around the transform (default true)", "/kind/Ocio/mix": "0 to 1"});
            h["status"] = match crate::ocio_node::status(p) {
                Ok(d) => json!(format!("ok, on the GPU: {d}")),
                Err(e) => json!(format!("image passed through: {e}")),
            };
            Some(h)
        }
        NodeKind::Write { .. } => {
            let mut h = ocio_spaces_help();
            h["out_space"] = json!("/kind/Write/out_space: an OCIO colour space (names below) the scene-linear image is converted into exactly at render time, instead of the display / view; empty: display / view");
            h["range"] = json!("/kind/Write/range: 0 auto (like the upstream Read), 1 sequence (the in / out points), 2 still frame, 3 the Write's own range /kind/Write/custom_first to /kind/Write/custom_last (the farm uses it without --frames)");
            h["skip_existing"] = json!("/kind/Write/skip_existing: true leaves the frames whose file is already on disk (resume a stopped render)");
            h["keep_source"] = json!("/kind/Write/keep_source: true gives the Write a \"source\" input (slot 1: a Read of the original file, directly or through Dots / Switches) and a \"mask\" input (slot 2, its channel as any mask's); where the mask is exactly 0 the source file's integer samples are written unchanged, bit for bit, elsewhere the computed image. PNG 8 / 16 and TIFF 16 outputs only, the source of the same size, bit depth and RGBA channels (else the render fails, saying why); give the Write the encoding the Read decodes (sRGB (texture) for an sRGB plate)");
            Some(h)
        }
        NodeKind::RotoPaint { .. } => Some(json!({
            "strokes": "/kind/RotoPaint/strokes/<i>: tool (Paint, Clone, Reveal, Dodge, Burn, Blur, Sharpen, Smear), stroke (points, radius, hardness, opacity, flow), color, offset (Clone source shift), effect (Dodge / Burn: stops, default 1; Blur / Sharpen: blur radius in pixels, default 6; Smear: how far behind it picks the image up, in pixels, default the brush radius; 0 or absent: the default)",
            "lifetime": "/kind/RotoPaint/strokes/<i>/lifetime: the frames the stroke shows on: \"All\" (default, left out of the value), {\"Single\": frame} or {\"Range\": [first, last]} (both included)",
        })),
        NodeKind::Roto { .. } => Some(json!({
            "shapes": "/kind/Roto/shapes/<i>: points (p, tin, tout, feather, tension), closed, feather (px), opacity, subtract, visible, bspline (true: the points are B-spline control points, the curve pulled towards each by its tension, -8 to 8, 0 default; tangents unused). An ellipse or rectangle is a closed Bezier shape (an ellipse: 4 points with tangents 0.5523 of the radius)",
            "lifetime": "/kind/Roto/shapes/<i>/lifetime: the frames the shape shows on: \"All\" (default, left out of the value), {\"Single\": frame} or {\"Range\": [first, last]} (both included)",
        })),
        NodeKind::Mask(_) => Some(json!({
            "shapes": "/kind/Mask/shapes/<i>: pen shapes (points, closed, feather (px), opacity, subtract, visible), applied after the wand clicks (ops) and before the brush strokes",
            "lifetime": "/kind/Mask/shapes/<i>/lifetime: the frames the shape shows on: \"All\" (default, left out of the value), {\"Single\": frame} or {\"Range\": [first, last]} (both included)",
        })),
        _ => None,
    }
}

/// The names of the settings of node type `variant` as its value writes them (the fields of its
/// settings, those left out of a node's value at their default included), read from how the type
/// is read back. None for a type whose settings are not a set of fields, or no such type.
pub fn kind_field_names(variant: &str) -> Option<&'static [&'static str]> {
    use serde::de::{self, value::Error, DeserializeSeed, EnumAccess, IntoDeserializer, VariantAccess, Visitor};
    use std::cell::Cell;
    type Found<'a> = &'a Cell<Option<&'static [&'static str]>>;
    fn stop() -> Error {
        de::Error::custom("fields read")
    }
    // the node type, then its variant: the fields its struct variant or its settings struct asks for
    struct Kind<'a>(&'a str, Found<'a>);
    struct Fields<'a>(Found<'a>);
    impl<'de> de::Deserializer<'de> for Kind<'_> {
        type Error = Error;
        fn deserialize_enum<V: Visitor<'de>>(self, _: &'static str, _: &'static [&'static str], v: V) -> Result<V::Value, Error> {
            v.visit_enum(self)
        }
        fn deserialize_any<V: Visitor<'de>>(self, _: V) -> Result<V::Value, Error> {
            Err(stop())
        }
        serde::forward_to_deserialize_any! { bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string bytes byte_buf option unit unit_struct newtype_struct seq tuple tuple_struct map struct identifier ignored_any }
    }
    impl<'de, 'a> EnumAccess<'de> for Kind<'a> {
        type Error = Error;
        type Variant = Fields<'a>;
        fn variant_seed<S: DeserializeSeed<'de>>(self, seed: S) -> Result<(S::Value, Fields<'a>), Error> {
            let name: de::value::StrDeserializer<'_, Error> = self.0.into_deserializer();
            Ok((seed.deserialize(name)?, Fields(self.1)))
        }
    }
    impl<'de> VariantAccess<'de> for Fields<'_> {
        type Error = Error;
        fn unit_variant(self) -> Result<(), Error> {
            Err(stop())
        }
        fn newtype_variant_seed<S: DeserializeSeed<'de>>(self, seed: S) -> Result<S::Value, Error> {
            seed.deserialize(self)
        }
        fn tuple_variant<V: Visitor<'de>>(self, _: usize, _: V) -> Result<V::Value, Error> {
            Err(stop())
        }
        fn struct_variant<V: Visitor<'de>>(self, fields: &'static [&'static str], _: V) -> Result<V::Value, Error> {
            self.0.set(Some(fields));
            Err(stop())
        }
    }
    impl<'de> de::Deserializer<'de> for Fields<'_> {
        type Error = Error;
        fn deserialize_struct<V: Visitor<'de>>(self, _: &'static str, fields: &'static [&'static str], _: V) -> Result<V::Value, Error> {
            self.0.set(Some(fields));
            Err(stop())
        }
        fn deserialize_any<V: Visitor<'de>>(self, _: V) -> Result<V::Value, Error> {
            Err(stop())
        }
        serde::forward_to_deserialize_any! { bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string bytes byte_buf option unit unit_struct newtype_struct seq tuple tuple_struct map enum identifier ignored_any }
    }
    let found = Cell::new(None);
    let _ = <NodeKind as serde::Deserialize>::deserialize(Kind(variant, &found));
    found.get()
}

/// The OCIO config's colour spaces by family, and its displays with their views.
fn ocio_spaces_help() -> Value {
    let Some(info) = crate::ocio_node::config_path().and_then(|c| adam_ocio::ops::config_info(&c).ok()) else { return json!({"colour spaces": "no OCIO config found"}) };
    let fams: serde_json::Map<String, Value> = info.by_family().into_iter().map(|(f, v)| (f, json!(v.iter().map(|c| c.name.clone()).collect::<Vec<_>>()))).collect();
    let displays: serde_json::Map<String, Value> = info.displays.iter().map(|(d, v)| (d.clone(), json!(v))).collect();
    json!({"colour spaces": fams, "roles": info.roles.iter().map(|(r, c)| format!("{r}: {c}")).collect::<Vec<_>>(), "displays": displays})
}

/// One step of a guide: nodes framed in the graph, the text of their bubble, a setting framed in
/// the panel of the first one (JSON pointer or visible name; empty: none), an element of the
/// interface framed (visible text or menu path "Assistant > Connection…"; empty: none).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GuideStep {
    pub nodes: Vec<usize>,
    pub text: String,
    pub param: String,
    pub ui: String,
}

/// What the assistant shows (highlight_nodes: one step; start_tour: several, one at a time).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Guide {
    pub title: String,
    pub steps: Vec<GuideStep>,
    pub step: usize,
    /// Changes with each new guide or step: the interface frames and selects again.
    pub rev: u64,
}

static GUIDE_REV: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

impl Guide {
    pub fn new(title: String, steps: Vec<GuideStep>) -> Self {
        Guide { title, steps, step: 0, rev: GUIDE_REV.fetch_add(1, std::sync::atomic::Ordering::Relaxed) }
    }

    pub fn current(&self) -> Option<&GuideStep> {
        self.steps.get(self.step)
    }

    /// To step `k` (clamped); a new revision when it changes.
    pub fn go(&mut self, k: usize) {
        let k = k.min(self.steps.len().saturating_sub(1));
        if k != self.step {
            self.step = k;
            self.rev = GUIDE_REV.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Node ids of argument `key` (absent: none); an unknown id is an error.
pub(crate) fn ids_arg(e: &Engine, a: &Value, key: &str) -> Result<Vec<usize>, String> {
    let Some(v) = a.get(key) else { return Ok(Vec::new()) };
    let arr = v.as_array().ok_or_else(|| format!("“{key}” must be a list of node ids"))?;
    arr.iter()
        .map(|x| {
            let i = x.as_u64().ok_or_else(|| format!("“{key}” must be a list of node ids"))? as usize;
            e.graph.get(i).map(|_| i).ok_or_else(|| format!("no node with id {i}"))
        })
        .collect()
}

/// The `file_paths` tool: version and camera moves, search and replace, on Reads and Writes.
fn file_paths(e: &mut Engine, a: &Value) -> Result<Value, String> {
    use crate::versions::{PathMove, Step};
    let action = a.get("action").and_then(Value::as_str).ok_or("missing argument “action”")?;
    let mut ids = ids_arg(e, a, "ids")?;
    let all = ids.is_empty();
    if all {
        if action != "replace" {
            return Err("missing argument “ids” (the Read and Write nodes to move)".into());
        }
        ids = e.graph.ids().collect();
    }
    let name = |e: &Engine, id: usize| e.graph.get(id).map(|n| n.name.clone()).unwrap_or_default();
    let mv = match action {
        "version_up" => PathMove::Version(Step::Up),
        "version_down" => PathMove::Version(Step::Down),
        "version_latest" => PathMove::Version(Step::Latest),
        "camera_next" => PathMove::Camera(true),
        "camera_previous" => PathMove::Camera(false),
        "replace" => {
            let find = a.get("find").and_then(Value::as_str).filter(|f| !f.is_empty()).ok_or("missing argument “find” (the text to look for)")?;
            let with = a.get("replace").and_then(Value::as_str).unwrap_or_default();
            let case = a.get("match_case").and_then(Value::as_bool).unwrap_or(false);
            let changes = e.replace_preview(&ids, find, with, case);
            let preview = a.get("preview").and_then(Value::as_bool).unwrap_or(false);
            let mut out = Vec::new();
            let mut errors = Vec::new();
            for (id, old, new) in changes {
                if !preview {
                    if let Err(err) = e.set_file_path_or_black(id, &new) {
                        errors.push(format!("{}: {err} (path kept, the Read shows black)", name(e, id)));
                    }
                }
                out.push(json!({"id": id, "name": name(e, id), "old": old, "new": new}));
            }
            return Ok(json!({"changed": out, "preview": preview, "errors": errors}));
        }
        other => return Err(format!("unknown action “{other}”")),
    };
    let before: Vec<(usize, String)> = ids.iter().filter_map(|&i| e.file_path_of(i).map(|p| (i, p))).collect();
    if before.is_empty() {
        return Err("none of these nodes is a Read or a Write".into());
    }
    let (moved, missed) = e.move_paths(&ids, mv);
    let changed: Vec<Value> = moved
        .iter()
        .map(|(id, new)| json!({"id": id, "name": name(e, *id), "old": before.iter().find(|b| b.0 == *id).map(|b| b.1.clone()), "new": new}))
        .collect();
    Ok(json!({"changed": changed, "not_moved": missed}))
}

/// A frame number given to a tool, None when it is not given. Refused when it is not a whole number
/// a frame can be: taken with `as`, 4294967396 became frame 100, and 1001.5 was left out while the
/// tool answered ok with the range unchanged.
pub(crate) fn frame_arg(a: &Value, k: &str) -> Result<Option<i32>, String> {
    let v = match a.get(k) {
        None | Some(Value::Null) => return Ok(None),
        Some(v) => v,
    };
    // (1001.0 is frame 1001)
    let whole = v.as_i64().or_else(|| v.as_f64().filter(|f| f.fract() == 0.0 && f.abs() < 1e15).map(|f| f as i64));
    whole.and_then(|f| i32::try_from(f).ok()).map(Some).ok_or_else(|| format!("“{k}” must be a whole frame number (it is {v})"))
}

/// A number given to a tool for a key, as a setting holds it. Refused when it is too large for
/// that (1e39 became infinity: no setting takes it, and the node kept every value it had, its
/// other curves included).
fn key_arg(a: &Value, k: &str) -> Result<f32, String> {
    let x = a.get(k).and_then(Value::as_f64).ok_or_else(|| format!("missing argument “{k}”"))? as f32;
    if !x.is_finite() {
        return Err(format!("“{k}” is too large (it is {})", a[k]));
    }
    Ok(x)
}

fn guide_step(e: &Engine, a: &Value, need_text: bool) -> Result<GuideStep, String> {
    let nodes = ids_arg(e, a, "ids")?;
    let text = a.get("text").and_then(Value::as_str).unwrap_or_default().to_string();
    let ui = a.get("ui").and_then(Value::as_str).unwrap_or_default().trim().to_string();
    if nodes.is_empty() && text.is_empty() && ui.is_empty() {
        return Err("a highlight needs nodes (“ids”), an interface element (“ui”) or a text".into());
    }
    if need_text && text.is_empty() {
        return Err("each step needs a “text”".into());
    }
    Ok(GuideStep { nodes, text, param: a.get("param").and_then(Value::as_str).unwrap_or_default().to_string(), ui })
}

/// The in / out range with its start (`clear_in`) and / or its end (`clear_out`) put back to the
/// shot's (`full`), as Alt+I / Alt+O do: both ends back, the range is the shot's again (None).
pub fn clear_range_end(in_out: Option<(i32, i32)>, full: (i32, i32), clear_in: bool, clear_out: bool) -> Option<(i32, i32)> {
    let (ia, ib) = in_out?;
    let r = (if clear_in { full.0 } else { ia }, if clear_out { full.1 } else { ib });
    (r != full).then_some(r)
}

pub fn call(e: &mut Engine, catalog: &Catalog, name: &str, a: &Value) -> Result<Value, String> {
    // a lost graphics device: every tool refused at once (nothing can be computed, nothing hangs)
    if let Some(why) = e.gpu_lost_reason() {
        return Err(format!("{}. This engine cannot compute any more: Gear Comp must be restarted (the window saves an emergency copy of the scene)", crate::gpu_health::lost_text(&why)));
    }
    let gpu_mark = e.gpu_mark();
    let r = match name {
        "scene_overview" => {
            let nodes: Vec<Value> = e
                .graph
                .ids()
                .filter_map(|i| {
                    let n = e.graph.get(i)?;
                    let mut v = json!({"id": i, "name": n.name, "type": node_type(n), "position": n.pos, "inputs": n.inputs, "disabled": n.disabled});
                    if !n.label.is_empty() {
                        v["label"] = json!(n.label);
                    }
                    if n.bookmark {
                        v["bookmark"] = json!(true);
                    }
                    // a node inside a group: its Group node
                    if let Some(g) = e.graph.parent_group(i) {
                        v["group"] = json!(g);
                    }
                    Some(v)
                })
                .collect();
            let range = e.frame_range().or(e.graph.anim_range);
            let viewers: Vec<Value> = (0..e.graph.viewer_count())
                .filter_map(|k| {
                    let v = e.graph.viewer_inputs(k)?;
                    Some(json!({"viewer": k + 1, "inputs": v.inputs, "active_input": v.active + 1, "current": k == e.graph.current_viewer}))
                })
                .collect();
            let buffered: Vec<usize> = e.graph.ids().filter(|&i| e.graph.is_buffered(i)).collect();
            json!({"frame": e.graph.frame, "viewed": e.graph.viewed(), "viewers": viewers, "buffered": buffered, "range": range, "in_out": e.graph.in_out, "nodes": nodes})
        }
        "node_details" => {
            let id = arg_id(a, "id")?;
            let n = e.graph.get(id).ok_or("no node with this id")?;
            let inputs: Vec<Value> = n.kind.input_names().iter().enumerate().map(|(k, nm)| json!({"slot": k, "name": nm, "from": n.inputs.get(k).copied().flatten()})).collect();
            let value = anim::node_value(n);
            let animated: Vec<&String> = n.anim.keys().collect();
            // expressions: text, name for other expressions, failure
            let expressions: serde_json::Map<String, Value> = n
                .anim
                .iter()
                .filter(|(_, c)| c.has_expr())
                .map(|(p, c)| {
                    let mut x = json!({"expression": c.expr, "name": knob_expr::knob_name(&e.graph, id, p)});
                    if let Some(err) = e.graph.expr_error(id, p) {
                        x["error"] = json!(err);
                    }
                    (p.clone(), x)
                })
                .collect();
            let layers: Vec<String> = e.graph.layers(id, &e.sources).into_iter().map(|l| l.name).collect();
            let mut out = json!({"id": id, "name": n.name, "label": n.label, "type": node_type(n), "disabled": n.disabled, "inputs": inputs, "value": value, "animated": animated, "layers": layers, "size": e.graph.size(id, &e.sources), "issues": e.node_issues(id)});
            if let Some(h) = help(n) {
                out["help"] = h;
            }
            // a Bokeh with a camera on its camera input: that camera's lens at this frame, and the
            // values it renders with (the camera's in real-lens mode, its own where the camera has
            // none)
            if let NodeKind::Bokeh(bp) = &n.kind {
                if let Some(l) = crate::bokeh::camera_lens(&e.graph, id, e.graph.frame) {
                    let used = bp.with_lens(Some(&l));
                    out["camera_lens"] = json!({
                        "camera": l.camera,
                        "camera_name": e.graph.get(l.camera).map(|c| c.name.clone()),
                        "used": bp.real_lens,
                        "focal_length": l.focal_length,
                        "fstop": l.fstop,
                        "focus_distance": l.focus_distance,
                        "rendered": {"focal_length": used.focal_length, "fstop": used.fstop, "focal_plane": used.focal_plane},
                    });
                }
            }
            // a Kernel's diagnostics with their line, column and snippet (scripts read them)
            if let NodeKind::Kernel(kp) = &n.kind {
                out["errors"] = json!(e.kernel_errors(kp));
            }
            if matches!(n.kind, NodeKind::Workflow(_)) {
                out["workflow"] = e.workflow_details(id);
            }
            if !expressions.is_empty() {
                out["expressions"] = Value::Object(expressions);
            }
            // the graph's node info: frame range, and the files it and its upstream read / it writes
            if let Some(info) = e.node_info(id) {
                out["frame_range"] = json!(info.frame_range);
                out["files_read"] = json!(info.reads.iter().map(|(node, file)| json!({"node": node, "file": file})).collect::<Vec<_>>());
                if let Some(w) = info.writes {
                    out["file_written"] = json!(w);
                }
            }
            out
        }
        "node_types" => json!(catalog.iter().map(|(n, _)| *n).collect::<Vec<_>>()),
        "find_nodes" => {
            let name = a.get("name").and_then(Value::as_str).map(str::to_lowercase);
            let ty = a.get("type").and_then(Value::as_str).map(str::to_lowercase);
            let within: Option<std::collections::HashSet<usize>> = match (a.get("upstream_of").and_then(Value::as_u64), a.get("downstream_of").and_then(Value::as_u64)) {
                (Some(u), _) => Some(upstream(&e.graph, u as usize).into_iter().collect()),
                (_, Some(d)) => Some(downstream(&e.graph, d as usize).into_iter().collect()),
                _ => None,
            };
            let found: Vec<Value> = e
                .graph
                .ids()
                .filter(|i| within.as_ref().is_none_or(|w| w.contains(i)))
                .filter_map(|i| {
                    let n = e.graph.get(i)?;
                    let ok = name.as_ref().is_none_or(|s| n.name.to_lowercase().contains(s)) && ty.as_ref().is_none_or(|t| node_type(n).to_lowercase() == *t);
                    ok.then(|| json!({"id": i, "name": n.name, "type": node_type(n), "inputs": n.inputs, "disabled": n.disabled}))
                })
                .collect();
            json!(found)
        }
        "insert_node" => {
            let after = arg_id(a, "after")?;
            let an = e.graph.get(after).ok_or("no “after” node with this id")?;
            let only = only_into_arg(a)?;
            let consumers: Vec<(usize, usize)> = e.graph.ids().filter(|&i| only.is_none_or(|o| o == i)).flat_map(|i| e.graph.get(i).map(|n| n.inputs.iter().enumerate().filter(|(_, s)| **s == Some(after)).map(|(k, _)| (i, k)).collect::<Vec<_>>()).unwrap_or_default()).collect();
            let ty = a.get("type").and_then(Value::as_str).ok_or("missing argument “type”")?;
            let kind = catalog.iter().find(|(n, _)| n.eq_ignore_ascii_case(ty)).map(|(_, k)| k.clone()).ok_or_else(|| format!("unknown type “{ty}” (see node_types)"))?;
            let main = kind.main_input();
            let mut inputs = vec![None; kind.input_names().len()];
            if let Some(list) = a.get("inputs").and_then(Value::as_array) {
                for (k, v) in list.iter().enumerate().take(inputs.len()) {
                    inputs[k] = input_arg(&e.graph, v, k)?;
                }
            }
            if main < inputs.len() {
                inputs[main] = Some(after);
            }
            if let Some((k, s, c)) = insert_loop(&e.graph, &inputs, main, &consumers) {
                return Err(format!("input {k} (node {s}) reads node {c}, which would read the new node: a loop. Leave that input empty, or choose with “only_into” which node reads the new one"));
            }
            // under `after`, the nodes below pushed down to make room
            let pos = [an.pos[0], an.pos[1] + body_h(an) + 40.0];
            let ay = an.pos[1];
            let below: Vec<usize> = downstream(&e.graph, after).into_iter().filter(|&i| i != after).collect();
            for i in &below {
                if let Some(n) = e.graph.get_mut(*i) {
                    if n.pos[1] > ay && (n.pos[0] - pos[0]).abs() < 400.0 {
                        n.pos[1] += NODE_H + 60.0;
                    }
                }
            }
            let base = a.get("name").and_then(Value::as_str).unwrap_or(ty).to_string();
            let id = e.graph.add(&base, kind, inputs, pos);
            for (c, k) in consumers {
                if let Some(n) = e.graph.get_mut(c) {
                    n.inputs[k] = Some(id);
                }
            }
            if let Some(ch) = a.get("changes").filter(|c| c.as_array().is_some_and(|v| !v.is_empty())) {
                // settings refused: nothing done (its consumers fed by the node before again)
                if let Err(err) = call(e, catalog, "set_params", &json!({"id": id, "changes": ch})) {
                    for i in e.graph.ids().collect::<Vec<_>>() {
                        if let Some(n) = e.graph.get_mut(i) {
                            for s in n.inputs.iter_mut() {
                                if *s == Some(id) {
                                    *s = Some(after);
                                }
                            }
                        }
                    }
                    e.graph.remove(id);
                    return Err(format!("{err} — node not created"));
                }
            }
            json!({"id": id, "name": e.graph.get(id).map(|n| n.name.clone())})
        }
        "create_node" => {
            let ty = a.get("type").and_then(Value::as_str).ok_or("missing argument “type”")?;
            let kind = catalog.iter().find(|(n, _)| n.eq_ignore_ascii_case(ty)).map(|(_, k)| k.clone()).ok_or_else(|| format!("unknown type “{ty}” (see node_types)"))?;
            let n_in = kind.input_names().len();
            let mut inputs = vec![None; n_in];
            if let Some(list) = a.get("inputs").and_then(Value::as_array) {
                for (k, v) in list.iter().enumerate().take(n_in) {
                    inputs[k] = input_arg(&e.graph, v, k)?;
                }
            }
            let pos = match a.get("position").and_then(Value::as_array) {
                Some(p) if p.len() == 2 => [p[0].as_f64().unwrap_or(0.0) as f32, p[1].as_f64().unwrap_or(0.0) as f32],
                _ => {
                    let under = inputs.iter().flatten().next().and_then(|&i| e.graph.get(i)).map(|n| [n.pos[0], n.pos[1] + body_h(n) + 50.0]);
                    let start = under.unwrap_or_else(|| bbox(&e.graph, e.graph.ids()).map(|b| [b[2] + TREE_GAP, b[1]]).unwrap_or([0.0, 0.0]));
                    free_place(&e.graph, start)
                }
            };
            let base = a.get("name").and_then(Value::as_str).unwrap_or(ty).to_string();
            let id = e.graph.add(&base, kind, inputs, pos);
            if matches!(e.graph.get(id).map(|n| &n.kind), Some(NodeKind::Read { .. })) {
                // no file yet: black, not the first file of the scene
                crate::scene_edit::attach_reads(e, &[(id, false)]);
            }
            json!({"id": id, "name": e.graph.get(id).map(|n| n.name.clone())})
        }
        "set_params" => {
            let id = arg_id(a, "id")?;
            let changes = a.get("changes").and_then(Value::as_array).ok_or("missing argument “changes”")?;
            let n = e.graph.get_mut(id).ok_or("no node with this id")?;
            let mut v = anim::node_value(n);
            let linked = |v: &Value| v.pointer("/kind/Kernel/file").and_then(Value::as_str).unwrap_or_default().to_string();
            let linked_before = linked(&v);
            let task = |v: &Value| ["addon", "task"].map(|k| v.pointer(&format!("/kind/Workflow/task/{k}")).cloned());
            let task_before = task(&v);
            let file = |v: &Value| v.pointer("/kind/Read/path").and_then(Value::as_str).map(str::to_string);
            let file_before = file(&v);
            for c in changes {
                let path = c.get("path").and_then(Value::as_str).ok_or("each change needs “path”")?;
                let new = c.get("value").cloned().ok_or("each change needs “value”")?;
                // a Merge's mode by name
                let new = match (&n.kind, path, &new) {
                    (NodeKind::Merge, "/params/0", Value::String(s)) => json!(MERGE_OPS.iter().find(|o| o.1.eq_ignore_ascii_case(s)).ok_or_else(|| format!("unknown Merge mode “{s}” (see node_details' help)"))?.0),
                    _ => new,
                };
                if v.pointer(path).is_none() {
                    // a setting at its default is left out of the node's value (a Write's
                    // keep_source, skip_existing…): added, when it is one of the fields of the
                    // node type's own settings (never a key made up, nor one inside a map)
                    let missing = || format!("path not found: {path} (see node_details)");
                    let (variant, key) = path.strip_prefix("/kind/").and_then(|r| r.split_once('/')).filter(|(_, k)| !k.contains('/')).ok_or_else(missing)?;
                    if !kind_field_names(variant).is_some_and(|f| f.contains(&key)) {
                        return Err(missing());
                    }
                    let obj = v.pointer_mut(&format!("/kind/{variant}")).and_then(Value::as_object_mut).ok_or_else(missing)?;
                    obj.insert(key.to_string(), Value::Null);
                }
                let slot = v.pointer_mut(path).ok_or_else(|| format!("path not found: {path} (see node_details)"))?;
                *slot = new;
            }
            // the file a Kernel follows is the user's choice (it is read from disk): never an agent's
            if linked(&v) != linked_before {
                return Err("a Kernel node's linked file (/kind/Kernel/file) is chosen by the user, in the node's panel (Link to a file…); agents cannot set or change it: put the code in /kind/Kernel/source instead".into());
            }
            let new_task = task(&v) != task_before;
            if new_task {
                crate::workflow::describe_task(&mut v, e.workflow_blocking)?;
            }
            let (names, wires) = (n.kind.input_names(), n.inputs.clone());
            if !anim::set_node_value(n, &v) {
                return Err("settings refused (wrong type or value for this node)".into());
            }
            if new_task {
                n.inputs = wires;
                crate::workflow::task_chosen(n, names);
            }
            // a Read opens what it now names, as when the user picks the file
            match file(&v) {
                Some(path) => {
                    let errors = crate::scene_edit::attach_reads(e, &[(id, file_before.as_ref() != Some(&path))]);
                    match errors.into_iter().find(|err| !path.is_empty() && err.contains(&path)) {
                        Some(err) => json!({"ok": true, "not_opened": err}),
                        None => json!({"ok": true}),
                    }
                }
                None => json!({"ok": true}),
            }
        }
        "set_key" => {
            let id = arg_id(a, "id")?;
            let path = a.get("path").and_then(Value::as_str).ok_or("missing argument “path”")?;
            let f = key_arg(a, "frame")?;
            let x = key_arg(a, "value")?;
            let n = e.graph.get_mut(id).ok_or("no node with this id")?;
            if anim::get_path(&anim::node_value(n), path).is_none() {
                return Err(format!("{path} is not a numeric setting of this node"));
            }
            let interp = match a.get("interp").and_then(Value::as_str) {
                None => None,
                Some("bezier") => Some(anim::Interp::Bezier),
                Some("linear") => Some(anim::Interp::Linear),
                Some("constant") => Some(anim::Interp::Constant),
                Some("ease") => Some(anim::Interp::Ease),
                Some("catmull_rom") => Some(anim::Interp::CatmullRom),
                Some(o) => return Err(format!("unknown interp “{o}” (bezier, linear, constant, ease, catmull_rom)")),
            };
            let curve = n.anim.entry(path.to_string()).or_default();
            curve.set_key(f, x);
            if let (Some(i), Some(k)) = (interp, curve.key_at(f)) {
                curve.keys[k].interp = i;
            }
            let fr = e.graph.frame as f32;
            e.graph.apply_anim(fr);
            json!({"ok": true})
        }
        "move_keys" => {
            let id = arg_id(a, "id")?;
            let num = |k: &str| -> Result<Option<f32>, String> {
                match a.get(k) {
                    None | Some(Value::Null) => Ok(None),
                    Some(v) => v.as_f64().map(|x| x as f32).filter(|x| x.is_finite()).map(Some).ok_or_else(|| format!("“{k}” must be a number (it is {v})")),
                }
            };
            let (from, to) = (num("from")?.unwrap_or(f32::MIN), num("to")?.unwrap_or(f32::MAX));
            let (offset, scale) = (num("offset")?.unwrap_or(0.0), num("scale")?.unwrap_or(1.0));
            let path = a.get("path").and_then(Value::as_str);
            let n = e.graph.get_mut(id).ok_or("no node with this id")?;
            if let Some(p) = path.filter(|p| !n.anim.contains_key(*p)) {
                return Err(format!("{p} has no animation (animated: {:?})", n.anim.keys().collect::<Vec<_>>()));
            }
            let first = n.anim.iter().filter(|(p, _)| path.is_none_or(|q| q == p.as_str())).flat_map(|(_, c)| c.keys.iter().map(|k| k.frame)).filter(|f| *f >= from - 0.5 && *f <= to + 0.5).fold(f32::MAX, f32::min);
            let pivot = num("pivot")?.unwrap_or(first);
            let count = e.graph.move_keys(id, path, (from, to), |f| (pivot + (f - pivot) * scale + offset).round());
            let fr = e.graph.frame as f32;
            e.graph.apply_anim(fr);
            json!({"ok": true, "moved": count})
        }
        "delete_key" => {
            let id = arg_id(a, "id")?;
            let path = a.get("path").and_then(Value::as_str).ok_or("missing argument “path”")?;
            let f = a.get("frame").and_then(Value::as_f64).ok_or("missing argument “frame”")? as f32;
            let n = e.graph.get_mut(id).ok_or("no node with this id")?;
            let curve = n.anim.get_mut(path).ok_or_else(|| format!("{path} has no animation"))?;
            if curve.key_at(f).is_none() {
                return Err(format!("no key at frame {f} on {path} (keys: {:?})", curve.keys.iter().map(|k| k.frame).collect::<Vec<_>>()));
            }
            curve.remove_key(f);
            let left = curve.keys.len();
            if left == 0 && !curve.has_expr() {
                n.anim.remove(path);
            }
            let fr = e.graph.frame as f32;
            e.graph.apply_anim(fr);
            json!({"ok": true, "keys_left": left})
        }
        "set_project" => {
            if let Some(fps) = a.get("fps").and_then(Value::as_f64) {
                if !(fps > 0.0 && fps <= 1000.0) {
                    return Err("fps must be between 0 and 1000".into());
                }
                e.graph.fps = fps as f32;
            }
            let (f0, f1) = e.graph.anim_range.unwrap_or((1, 100));
            let first = frame_arg(a, "first")?;
            let last = frame_arg(a, "last")?;
            if first.is_some() || last.is_some() {
                let (a0, a1) = (first.unwrap_or(f0), last.unwrap_or(f1));
                if a1 < a0 {
                    return Err(format!("last ({a1}) before first ({a0})"));
                }
                e.graph.anim_range = Some((a0, a1));
            }
            let fps = if e.graph.fps > 0.0 { e.graph.fps } else { 25.0 };
            let (a0, a1) = e.graph.anim_range.unwrap_or((1, 100));
            json!({"ok": true, "fps": fps, "first": a0, "last": a1, "shot_range": e.frame_range()})
        }
        "link_nodes" => {
            let id = arg_id(a, "id")?;
            e.graph.get(id).ok_or("no node with this id")?;
            match a.get("action").and_then(Value::as_str).unwrap_or("") {
                "duplicate" => {
                    let new = e.graph.duplicate_linked(id, [0.0, 90.0]).ok_or("this node cannot be linked (a Read, or a type without settings to share)")?;
                    e.graph.sync_links();
                    let name = e.graph.get(new).map(|n| n.name.clone()).unwrap_or_default();
                    json!({"ok": true, "id": new, "name": name})
                }
                "link" => {
                    let master = arg_id(a, "master")?;
                    e.graph.link_to(id, master)?;
                    json!({"ok": true})
                }
                "unlink" => {
                    e.graph.unlink(id);
                    json!({"ok": true})
                }
                "clone" => {
                    let force = a.get("force").and_then(Value::as_bool).unwrap_or(false);
                    let kind = &e.graph.get(id).ok_or("no node with this id")?.kind;
                    if !(crate::links::linkable(kind) || force && crate::links::clonable(kind)) {
                        return Err("this node cannot be cloned (a Read without force, or a group)".into());
                    }
                    let made = e.graph.clone_nodes(&[id], [0.0, 90.0], force);
                    let new = *made.first().ok_or("this node cannot be cloned (a Read without force, or a group)")?;
                    let name = e.graph.get(new).map(|n| n.name.clone()).unwrap_or_default();
                    json!({"ok": true, "id": new, "name": name})
                }
                o => return Err(format!("unknown action “{o}” (duplicate, clone, link, unlink)")),
            }
        }
        "node_style" => {
            let ids = ids_arg(e, a, "ids")?;
            if ids.is_empty() {
                return Err("missing argument “ids”".into());
            }
            let color = match a.get("color") {
                None => None,
                Some(Value::Null) => Some(None),
                Some(Value::Array(c)) if c.len() == 3 => Some(Some([0, 1, 2].map(|k| c[k].as_u64().unwrap_or(0).min(255) as u8))),
                Some(_) => return Err("color: [r, g, b] 0-255, or null".into()),
            };
            let hide = a.get("hide_input").and_then(Value::as_bool);
            let hide_mask = a.get("hide_mask").and_then(Value::as_bool);
            let thumb = a.get("thumbnail").and_then(Value::as_bool);
            let show_file = a.get("show_file").and_then(Value::as_bool);
            let bookmark = a.get("bookmark").and_then(Value::as_bool);
            for i in &ids {
                if let Some(n) = e.graph.get_mut(*i) {
                    if let Some(c) = color {
                        n.color = c;
                    }
                    if let Some(h) = hide {
                        n.hide_input = h;
                    }
                    if let Some(h) = hide_mask {
                        n.hide_mask = h;
                    }
                    if let Some(t) = thumb {
                        n.thumb = t;
                    }
                    if let Some(f) = show_file {
                        n.show_file = f;
                    }
                    if let Some(b) = bookmark {
                        n.bookmark = b;
                    }
                }
            }
            json!({"ok": true, "nodes": ids.len()})
        }
        "add_backdrop" => {
            let ids = ids_arg(e, a, "ids")?;
            // the graph's node size (graph_ui: 160 wide, 56 high, 104 with a thumbnail), with
            // the same margins as Shift+B
            let mut r: Option<[f32; 4]> = None;
            for i in &ids {
                if let Some(n) = e.graph.get(*i) {
                    let h = body_h(n);
                    let b = [n.pos[0], n.pos[1], n.pos[0] + 160.0, n.pos[1] + h];
                    r = Some(match r {
                        None => b,
                        Some(o) => [o[0].min(b[0]), o[1].min(b[1]), o[2].max(b[2]), o[3].max(b[3])],
                    });
                }
            }
            let r = r.ok_or("missing argument “ids” (the nodes to frame)")?;
            let title = a.get("title").and_then(Value::as_str).filter(|s| !s.trim().is_empty()).unwrap_or("Backdrop");
            let color = match a.get("color").and_then(Value::as_array) {
                Some(c) if c.len() == 3 => [0, 1, 2].map(|k| c[k].as_u64().unwrap_or(0).min(255) as u8),
                _ => [120, 140, 170],
            };
            e.graph.notes.push(StickyNote {
                pos: [r[0] - 40.0, r[1] - 70.0],
                size: [r[2] - r[0] + 80.0, r[3] - r[1] + 110.0],
                text: title.to_string(),
                color,
                font_size: 22.0,
                backdrop: true,
                group: e.graph.open_group,
                ..Default::default()
            });
            json!({"ok": true, "note": e.graph.notes.len() - 1})
        }
        "remove_animation" => {
            let id = arg_id(a, "id")?;
            let raw = a.get("path").and_then(Value::as_str).ok_or("missing argument “path”")?.trim();
            let n = e.graph.get_mut(id).ok_or("no node with this id")?;
            // (A setting's name, as set_expression takes it: where it is in the node.)
            let path = if raw.starts_with('/') { raw.to_string() } else { knob_expr::pointer_of(&anim::node_value(n), raw)? };
            json!({"removed": n.anim.remove(&path).is_some()})
        }
        "set_expression" => {
            let id = arg_id(a, "id")?;
            let raw = a.get("path").and_then(Value::as_str).ok_or("missing argument “path”")?.trim();
            let src = a.get("expression").and_then(Value::as_str).ok_or("missing argument “expression”")?;
            let n = e.graph.get(id).ok_or("no node with this id")?;
            let path = if raw.starts_with('/') { raw.to_string() } else { knob_expr::pointer_of(&anim::node_value(n), raw)? };
            if !src.trim().is_empty() {
                knob_expr::compile(&e.graph, id, src, &mut Default::default()).map_err(|m| format!("{m} — expression not set"))?;
            }
            let before = n.anim.get(&path).cloned();
            e.graph.set_expression(id, &path, src)?;
            let fr = e.graph.frame as f32;
            e.graph.apply_anim(fr);
            if let Some(err) = e.graph.expr_error(id, &path).cloned() {
                // refused (cycle…): the setting as it was
                if let Some(n) = e.graph.get_mut(id) {
                    match before {
                        Some(c) => n.anim.insert(path.clone(), c),
                        None => n.anim.remove(&path),
                    };
                }
                e.graph.apply_anim(fr);
                return Err(format!("{err} — expression not set"));
            }
            let value = e.graph.get(id).and_then(|n| anim::get_path(&anim::node_value(n), &path));
            json!({"ok": true, "path": path, "name": knob_expr::knob_name(&e.graph, id, &path), "value": value})
        }
        "copy_setting" => {
            let (from, to) = (arg_id(a, "from")?, arg_id(a, "to")?);
            let what = a.get("what").and_then(Value::as_str).unwrap_or("value");
            let mode = knob_copy::CopyMode::parse(what).ok_or_else(|| format!("unknown “what” “{what}” (value, animation, link)"))?;
            let path_of = |id: usize, key: &str| -> Result<String, String> {
                let raw = a.get(key).and_then(Value::as_str).ok_or_else(|| format!("missing argument “{key}”"))?.trim();
                let n = e.graph.get(id).ok_or("no node with this id")?;
                if raw.starts_with('/') {
                    Ok(raw.to_string())
                } else {
                    knob_expr::pointer_of(&anim::node_value(n), raw)
                }
            };
            let (fp, tp) = (path_of(from, "from_path")?, path_of(to, "to_path")?);
            e.graph.copy_setting(from, &fp, to, &tp, mode).map_err(|m| format!("{m} — nothing copied"))?;
            let value = e.graph.get(to).and_then(|n| anim::get_path(&anim::node_value(n), &tp));
            json!({"ok": true, "path": tp, "name": knob_expr::knob_name(&e.graph, to, &tp), "value": value})
        }
        "connect" => {
            let (from, to, slot) = (arg_id(a, "from")?, arg_id(a, "to")?, arg_id(a, "input")?);
            if e.graph.get(from).is_none() {
                return Err("no source node with this id".into());
            }
            if !e.graph.connect(from, to, slot) {
                return Err("cannot connect (loop, or no such input)".into());
            }
            json!({"ok": true})
        }
        "disconnect" => {
            let (to, slot) = (arg_id(a, "to")?, arg_id(a, "input")?);
            let n = e.graph.get_mut(to).ok_or("no node with this id")?;
            let s = n.inputs.get_mut(slot).ok_or("no such input")?;
            *s = None;
            json!({"ok": true})
        }
        "file_paths" => file_paths(e, a)?,
        "set_disabled" => {
            let id = arg_id(a, "id")?;
            let d = a.get("disabled").and_then(Value::as_bool).unwrap_or(true);
            e.graph.get_mut(id).ok_or("no node with this id")?.disabled = d;
            json!({"ok": true})
        }
        "group_nodes" => crate::groups::agent_call(e, a)?,
        "delete_node" => {
            let id = arg_id(a, "id")?;
            if e.graph.get(id).is_none() {
                return Err("no node with this id".into());
            }
            e.graph.remove_healing(id);
            json!({"ok": true})
        }
        "highlight_nodes" => {
            let step = guide_step(e, a, false)?;
            e.guide = Some(Guide::new(String::new(), vec![step]));
            json!({"ok": true, "shown": true})
        }
        "start_tour" => {
            let steps = a.get("steps").and_then(Value::as_array).ok_or("missing argument “steps”")?;
            let steps = steps.iter().map(|s| guide_step(e, s, true)).collect::<Result<Vec<_>, _>>()?;
            if steps.is_empty() {
                return Err("a tour needs at least one step".into());
            }
            let n = steps.len();
            e.guide = Some(Guide::new(a.get("title").and_then(Value::as_str).unwrap_or_default().to_string(), steps));
            json!({"ok": true, "steps": n})
        }
        "highlight_ui" => {
            if a.get("ui").and_then(Value::as_str).is_none_or(|u| u.trim().is_empty()) {
                return Err("missing argument “ui”".into());
            }
            let step = guide_step(e, a, false)?;
            e.guide = Some(Guide::new(String::new(), vec![step]));
            json!({"ok": true, "shown": true})
        }
        "clear_highlights" => {
            e.guide = None;
            json!({"ok": true})
        }
        "save_scene" | "new_scene" | "scene_tabs" | "history" | "render" | "list_scenes" | "open_scene" |
 "list_ui" | "click_ui" | "panel" | "selected_nodes" | "select_nodes" | "playback" | "viewer_settings" | "script_editor" => return Err("only available in Gear Comp's window".into()),
        "run_python" => return Err("run_python: only in Gear Comp's window (the user ticks Assistant > Let agents run Python scripts) or in gear-comp --agent with --allow-python".into()),
        "addon_commands" => crate::addon_commands::list().map_err(|e| crate::addon_commands::told(&e))?,
        "addon_command" if crate::agent_robust::in_batch() => return Err("addon_command: not in a batch, call it on its own".into()),
        "addon_command" => crate::addon_commands::run_here(e, catalog, a).map_err(|e| crate::addon_commands::told(&e))?,
        "scripting_reference" => return crate::python_api::reference(a.get("topic").and_then(Value::as_str)),

        "add_note" => {
            let text = a.get("text").and_then(Value::as_str).filter(|s| !s.trim().is_empty()).ok_or("missing argument “text”")?;
            let near = ids_arg(e, a, "near")?;
            let pos = match a.get("position").and_then(Value::as_array) {
                Some(p) if p.len() == 2 => [p[0].as_f64().unwrap_or(0.0) as f32, p[1].as_f64().unwrap_or(0.0) as f32],
                _ => {
                    // to the right of the nodes (or of the whole graph), level with their top
                    let around: Vec<usize> = if near.is_empty() { e.graph.ids().collect() } else { near.clone() };
                    let (mut x, mut y) = (f32::MIN, f32::MAX);
                    for i in around {
                        if let Some(n) = e.graph.get(i) {
                            x = x.max(n.pos[0] + NODE_W);
                            y = y.min(n.pos[1]);
                        }
                    }
                    if x == f32::MIN { [0.0, 0.0] } else { [x + 60.0, y] }
                }
            };
            let text = format!("{}\n— ADM", text.trim_end());
            let lines: usize = text.lines().map(|l| 1 + l.chars().count() / 34).sum();
            e.graph.notes.push(StickyNote { pos, size: [300.0, 30.0 + 22.0 * lines as f32], text, group: e.graph.open_group, ..Default::default() });
            json!({"ok": true, "note": e.graph.notes.len() - 1, "position": pos})
        }
        "rename_node" => {
            let id = arg_id(a, "id")?;
            let name = a.get("name").and_then(Value::as_str).ok_or("missing argument “name”")?;
            let old = e.graph.get(id).ok_or("no node with this id")?.name.clone();
            let name = e.graph.free_name(id, &old, name);
            let node = e.graph.get_mut(id).ok_or("no node with this id")?;
            if let Some(l) = a.get("label").and_then(Value::as_str) {
                node.label = l.trim().to_string();
            }
            node.name = name.clone();
            // expressions reading its settings follow the new name
            e.graph.rename_in_expressions(&old, &name);
            json!({"ok": true, "name": name})
        }
        "layout_nodes" => {
            use crate::graph_edit;
            let action = a.get("action").and_then(Value::as_str).ok_or("missing argument “action”")?;
            let ids = ids_arg(e, a, "ids")?;
            let first = a.get("first").and_then(Value::as_bool).unwrap_or(false);
            let size = graph_edit::plain_size;
            let need = |n: usize| if ids.len() < n { Err(format!("“{action}” needs at least {n} node id(s) in “ids”")) } else { Ok(()) };
            match action {
                "auto_place" => {
                    let ids: Vec<usize> = if ids.is_empty() { e.graph.ids().collect() } else { ids.clone() };
                    let moved = graph_edit::auto_place(&mut e.graph, &ids, &size);
                    json!({"ok": true, "moved": moved})
                }
                "splay" | "splay_to_a" => {
                    need(2)?;
                    let target = if first { ids[0] } else { ids[ids.len() - 1] };
                    let sources: Vec<usize> = ids.iter().copied().filter(|&i| i != target).collect();
                    let (w, made) = if action == "splay" { (graph_edit::splay(&mut e.graph, target, &sources), Vec::new()) } else { graph_edit::splay_to_a(&mut e.graph, target, &sources, &size) };
                    json!({"ok": true, "target": target, "connected": w.connected, "not_connected": w.left, "merges_made": made})
                }
                "connect_backward_a" => {
                    need(2)?;
                    let src = ids[ids.len() - 1];
                    let w = graph_edit::connect_to_a(&mut e.graph, src, &ids[..ids.len() - 1]);
                    json!({"ok": true, "source": src, "connected": w.connected, "not_connected": w.left})
                }
                "swap_inputs" => {
                    need(1)?;
                    let swapped: Vec<usize> = ids.iter().copied().filter(|&i| graph_edit::swap_ab(&mut e.graph, i)).collect();
                    json!({"ok": !swapped.is_empty(), "swapped": swapped})
                }
                "move_up" | "move_down" => {
                    need(1)?;
                    let r = if action == "move_up" { graph_edit::move_up(&mut e.graph, ids[0], &size) } else { graph_edit::move_down(&mut e.graph, ids[0], &size) };
                    match r {
                        Ok(other) => json!({"ok": true, "swapped_with": other}),
                        Err(why) => {
                            return Err(match why {
                                graph_edit::MoveRefused::Top => "nothing above it on its main input to change places with".to_string(),
                                graph_edit::MoveRefused::Bottom => "nothing below it to change places with".to_string(),
                                graph_edit::MoveRefused::Shared => "the node above also feeds other nodes: they would change too".to_string(),
                                graph_edit::MoveRefused::Branches => "it feeds several nodes (or a side input): no single way down".to_string(),
                            })
                        }
                    }
                }
                "branch" => {
                    need(1)?;
                    let copies = graph_edit::branch_copy(&mut e.graph, &ids, &size).ok_or("nothing to copy")?;
                    if copies.iter().any(|&i| matches!(e.graph.get(i).map(|n| &n.kind), Some(NodeKind::Read { .. }))) {
                        e.resolve_reads();
                    }
                    json!({"ok": true, "copies": copies})
                }
                _ => return Err(format!("unknown action “{action}”")),
            }
        }
        "move_nodes" => {
            let ids: Vec<usize> = a.get("ids").and_then(Value::as_array).map(|v| v.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect()).unwrap_or_default();
            let (dx, dy) = (a.get("dx").and_then(Value::as_f64).unwrap_or(0.0) as f32, a.get("dy").and_then(Value::as_f64).unwrap_or(0.0) as f32);
            for i in &ids {
                if let Some(n) = e.graph.get_mut(*i) {
                    n.pos[0] += dx;
                    n.pos[1] += dy;
                }
            }
            json!({"moved": ids.len()})
        }
        "duplicate_tree" => {
            let id = arg_id(a, "id")?;
            if e.graph.get(id).is_none() {
                return Err("no node with this id".into());
            }
            let share = a.get("share_sources").and_then(Value::as_bool).unwrap_or(false);
            let mut tree = upstream(&e.graph, id);
            if share {
                tree.retain(|&i| !matches!(e.graph.get(i).map(|n| &n.kind), Some(NodeKind::Read { .. })));
            }
            let (copied, new_ids) = duplicate(e, &tree)?;
            let map: Vec<Value> = copied.iter().zip(&new_ids).map(|(o, n)| json!([o, n])).collect();
            let out = copied.iter().position(|&o| o == id).map(|k| new_ids[k]);
            json!({"output": out, "old_to_new": map})
        }
        "recompose" => {
            let read = arg_id(a, "read")?;
            if !matches!(e.graph.get(read).map(|n| &n.kind), Some(NodeKind::Read { .. })) {
                return Err("not a Read".into());
            }
            let before: std::collections::HashSet<usize> = e.graph.ids().collect();
            let layers = e.graph.layers(read, &e.sources);
            let crypto = e.graph.source_of(read).and_then(|s| e.sources.get(s)).map(|s| s.crypto.clone()).unwrap_or_default();
            let (fin, lobes, extras) = e.graph.build_recompose_with(read, &layers, &crypto).ok_or("no passes to recompose in this Read")?;
            let new: Vec<usize> = e.graph.ids().filter(|i| !before.contains(i)).collect();
            // laid out clear of the rest of the graph, on the right
            if let (Some(old), Some(nb)) = (bbox(&e.graph, before.iter().copied()), bbox(&e.graph, new.iter().copied())) {
                let dx = old[2] + TREE_GAP - nb[0];
                let dy = old[1] - nb[1];
                for i in &new {
                    if let Some(n) = e.graph.get_mut(*i) {
                        n.pos[0] += dx;
                        n.pos[1] += dy;
                    }
                }
            }
            json!({
                "output": fin,
                "output_role": "Merge “alpha of A” (mode 6): colour from B (the passes summed), alpha from A (the Read's beauty), since the passes carry no alpha",
                "lobes": lobes,
                "extras": extras,
                "keep_denoise": new.iter().copied().find(|&i| e.graph.get(i).is_some_and(|n| n.name.starts_with("keep_denoise") && matches!(n.kind, NodeKind::Switch(_)))),
                "created": new.len(),
            })
        }
        "camera_from_exr" => {
            let dir = e.scene_dir();
            exr_camera_tool(&mut e.graph, dir.as_deref(), a)?
        }
        "view_node" => {
            let id = arg_id(a, "id")?;
            // an id that is no node viewed nothing and still answered ok
            e.graph.get(id).ok_or("no node with this id")?;
            if let Some(v) = a.get("viewer").filter(|v| !v.is_null()) {
                let k = v.as_u64().filter(|&k| k >= 1).ok_or("“viewer” must be a whole number from 1")? as usize;
                if !e.graph.switch_viewer(k - 1) {
                    return Err(format!("no viewer {k}: the scene has {}", e.graph.viewer_count()));
                }
            }
            let input = match a.get("input").filter(|v| !v.is_null()) {
                Some(v) => v.as_u64().filter(|&k| (1..=crate::VIEWER_INPUTS as u64).contains(&k)).ok_or(format!("“input” must be a whole number from 1 to {}", crate::VIEWER_INPUTS))? as usize - 1,
                None => e.graph.viewer_active,
            };
            if !e.graph.set_viewer(input, Some(id)) {
                return Err(format!("viewer input {} is locked", input + 1));
            }
            e.graph.viewer_active = input;
            json!({"ok": true, "viewer": e.graph.current_viewer + 1, "input": input + 1})
        }
        "set_frame" => {
            let f = match a.get("frame") {
                None => return Err("missing argument “frame”".into()),
                // a frame given but not a whole number in range was reported as missing
                Some(v) => v.as_i64().and_then(|f| i32::try_from(f).ok()).ok_or("“frame” must be a whole number")?,
            };
            e.set_frame(f);
            json!({"frame": f})
        }
        "set_views" => {
            if let Some(list) = a.get("views") {
                let list: Vec<String> = list.as_array().ok_or("“views” must be a list of names")?.iter().filter_map(|v| v.as_str().map(str::to_string)).collect();
                e.graph.set_views(&list);
                if views::view_index(&e.graph.views, &e.graph.view).is_none() {
                    e.graph.view.clear();
                }
                let f = e.graph.frame;
                e.set_frame(f);
            }
            if let Some(v) = a.get("view").and_then(Value::as_str) {
                if views::view_index(&e.graph.views, v).is_none() {
                    return Err(format!("no view named “{v}” (views: {})", e.graph.views.join(", ")));
                }
                e.set_view(v);
            }
            json!({"views": e.graph.views, "view": e.graph.current_view()})
        }
        "set_in_out" => {
            let full = e.frame_range().or(e.graph.anim_range);
            let flag = |k: &str| a.get(k).and_then(Value::as_bool).unwrap_or(false);
            if flag("clear") {
                e.graph.in_out = None;
            } else if flag("clear_in") || flag("clear_out") {
                if let Some(full) = full {
                    e.graph.in_out = clear_range_end(e.graph.in_out, full, flag("clear_in"), flag("clear_out"));
                }
            } else {
                let i = frame_arg(a, "in")?;
                let o = frame_arg(a, "out")?;
                if i.is_none() && o.is_none() {
                    return Err("give “in”, “out” or “clear”".into());
                }
                let cur = e.graph.in_out.or(full).unwrap_or((e.graph.frame, e.graph.frame));
                let (mut ia, mut ib) = (i.unwrap_or(cur.0), o.unwrap_or(cur.1));
                if ia > ib {
                    std::mem::swap(&mut ia, &mut ib);
                }
                e.graph.in_out = Some((ia, ib));
            }
            json!({"in_out": e.graph.in_out, "range": full, "frame": e.graph.frame})
        }
        "image_stats" => {
            let id = arg_id(a, "id")?;
            let layer = a.get("layer").and_then(Value::as_str).unwrap_or(RGBA).to_string();
            e.graph.rehash(&e.sources);
            let (px, _) = layer_stats(e, id, &layer, rect_arg(a))?;
            summarize(&px)
        }
        "compare_images" => {
            let (ia, ib) = (arg_id(a, "a")?, arg_id(a, "b")?);
            e.graph.rehash(&e.sources);
            let rect = rect_arg(a);
            let (pa, _) = layer_stats(e, ia, RGBA, rect)?;
            let (pb, _) = layer_stats(e, ib, RGBA, rect)?;
            let (sa, sb) = (summarize(&pa), summarize(&pb));
            let m = |s: &Value, c: &str| s[c]["mean"].as_f64().unwrap_or(0.0);
            let ratio = |c: &str| m(&sb, c) / m(&sa, c).max(1e-9);
            let mad = if pa.len() == pb.len() { pa.iter().zip(&pb).map(|(x, y)| (0..3).map(|k| (x[k] - y[k]).abs() as f64).sum::<f64>() / 3.0).sum::<f64>() / pa.len().max(1) as f64 } else { f64::NAN };
            let dh = (sb["hue_mean_degrees"].as_f64().unwrap_or(0.0) - sa["hue_mean_degrees"].as_f64().unwrap_or(0.0) + 540.0).rem_euclid(360.0) - 180.0;
            json!({
                "a_mean_rgb": [m(&sa, "r"), m(&sa, "g"), m(&sa, "b")],
                "b_mean_rgb": [m(&sb, "r"), m(&sb, "g"), m(&sb, "b")],
                "ratio_b_over_a_rgb": [ratio("r"), ratio("g"), ratio("b")],
                "luminance_ratio": sb["luminance_mean"].as_f64().unwrap_or(0.0) / sa["luminance_mean"].as_f64().unwrap_or(0.0).max(1e-9),
                "saturation_difference": sb["saturation_mean"].as_f64().unwrap_or(0.0) - sa["saturation_mean"].as_f64().unwrap_or(0.0),
                "hue_difference_degrees": dh,
                "mean_absolute_difference": mad,
            })
        }
        "pick_pixel" => {
            let id = arg_id(a, "id")?;
            let layer = a.get("layer").and_then(Value::as_str).unwrap_or(RGBA).to_string();
            let (x, y) = (a.get("x").and_then(Value::as_i64).unwrap_or(0) as i32, a.get("y").and_then(Value::as_i64).unwrap_or(0) as i32);
            e.graph.rehash(&e.sources);
            wait_meshes(e, id, &layer);
            let (_, _, v) = e.read_pixels(id, &layer, x, y, x + 1, y + 1);
            json!({"value": v.first().copied().unwrap_or([0.0; 4])})
        }
        "measure_analyze" => {
            let id = arg_id(a, "id")?;
            let (first, last) = (frame_arg(a, "first")?, frame_arg(a, "last")?);
            // the range asked; a missing end: the in / out points', else the range upstream's,
            // else the current frame
            let fallback = match (first, last) {
                (Some(_), Some(_)) => None,
                _ => Some(e.graph.in_out.or_else(|| e.frame_range_of(id)).unwrap_or((e.graph.frame, e.graph.frame))),
            };
            let (first, last) = match (first, last, fallback) {
                (Some(f), Some(l), _) => (f, l),
                (Some(f), None, Some(r)) => (f, r.1.max(f)),
                (None, Some(l), Some(r)) => (r.0.min(l), l),
                (_, _, r) => r.unwrap_or((e.graph.frame, e.graph.frame)),
            };
            let frames = crate::measure::analyze(e, id, first, last)?;
            let measured = frames.iter().filter(|(_, r)| r.is_ok()).count();
            let name = e.graph.get(id).map(|n| n.name.clone()).unwrap_or_default();
            json!({
                "id": id,
                "name": name,
                "first": first.min(last),
                "last": first.max(last),
                "frames": frames.iter().map(|(f, r)| match r {
                    Ok(v) => json!({"frame": f, "value": v}),
                    Err(why) => json!({"frame": f, "error": why}),
                }).collect::<Vec<_>>(),
                "measured": measured,
                "without_value": frames.len() - measured,
                "expression_names": (["r", "g", "b", "a"].map(|c| format!("{name}.value.{c}"))),
            })
        }
        // ---- Kernel node tools ----
        "kernel_check" => {
            let source = a.get("source").and_then(Value::as_str).ok_or("missing argument “source” (the kernel's WGSL code)")?;
            match crate::kernel::check(source) {
                Ok(m) => json!({"ok": true, "inputs": m.input_names(), "params": m.params_json(), "probes": m.probes_json(), "uses_frame": m.uses_frame, "errors": [], "warnings": m.warnings}),
                Err(d) => {
                    // what the annotations declare, as far as they read
                    let (m, _) = crate::kernel::parse_annotations(source);
                    json!({"ok": false, "inputs": m.input_names(), "params": m.params_json(), "probes": m.probes_json(), "uses_frame": m.uses_frame, "errors": d, "warnings": []})
                }
            }
        }
        "kernel_test" => kernel_test(e, a)?,
        // ---- render queue on shared storage ----
        "farm_submit" => crate::farm_queue::submit_scene(&e.scene_name, &e.graph, a, "agent")?,
        "farm_status" => crate::farm_queue::status_tool(a)?,
        // ---- Add-on Task node ----
        "run_workflow" => {
            let id = arg_id(a, "id")?;
            e.workflow_run(id)?;
            let s = e.workflow_status(id);
            json!({"ok": true, "key": s.as_ref().map(|s| s.key.clone()), "state": s.map(|s| s.state.name()), "note": "follow it with workflow_status; the node serves the result once the state is done"})
        }
        "workflow_status" => match a.get("id").and_then(Value::as_u64) {
            Some(id) => {
                let id = id as usize;
                e.graph.get(id).ok_or("no node with this id")?;
                json!({"id": id, "status": workflow_status_json(e.workflow_status(id).as_ref()), "ready": e.graph.workflow_ready.get(&id).is_some_and(|s| s.info.is_some())})
            }
            None => {
                let running: Vec<Value> = e
                    .workflow_statuses()
                    .iter()
                    .map(|(id, name, s)| {
                        let mut v = workflow_status_json(Some(s));
                        v["id"] = json!(id);
                        v["name"] = json!(name);
                        v
                    })
                    .collect();
                json!({"running": running, "log": e.workflow_log})
            }
        },
        "collect_workflow_result" => {
            let id = arg_id(a, "id")?;
            let (rid, folder) = e.workflow_collect(id)?;
            let path = match e.graph.get(rid).map(|n| &n.kind) {
                Some(NodeKind::Read { path, .. }) => path.clone(),
                _ => String::new(),
            };
            json!({"read": rid, "folder": folder.to_string_lossy().replace('\\', "/"), "path": path, "frames": crate::workflow::cache::frame_files(&folder).len()})
        }
        // ---- Matte node ----
        "matte_add_object" => crate::matte_track::tool_add_object(e, a)?,
        "matte_click" => crate::matte_track::tool_click(e, a)?,
        "matte_clear" => crate::matte_track::tool_clear(e, a)?,
        "matte_track" => crate::matte_track::tool_track(e, a)?,
        "matte_status" => crate::matte_track::tool_status(e),
        // --- trying things safely, scripts (agent_robust.rs)
        "checkpoint" => crate::agent_robust::checkpoint(e, a)?,
        "revert" => crate::agent_robust::revert(e, a)?,
        "list_checkpoints" => crate::agent_robust::list_checkpoints(e),
        "batch" => crate::agent_robust::batch(a, |n, x| call(e, catalog, n, x))?,
        "export_pixels" => crate::agent_robust::export_pixels(e, a)?,
        "import_pixels" => crate::agent_robust::import_pixels(e, a)?,
        _ => return Err(format!("unknown tool: {name}")),
    };
    // the card failed during a measurement: an error, not the numbers of a black image
    if matches!(name, "image_stats" | "compare_images" | "pick_pixel" | "measure_analyze") {
        if let Some(f) = e.gpu_failure_since(gpu_mark) {
            return Err(f);
        }
    }
    // inside a batch, one rehash at its end
    if !crate::agent_robust::in_batch() {
        e.graph.rehash(&e.sources);
        crate::agent_robust::note_rehash();
    }
    Ok(r)
}

/// What a Kernel's annotations declare (as far as they read), for node_details.
/// A run's state for the tools.
fn workflow_status_json(s: Option<&crate::workflow::WorkflowStatus>) -> Value {
    match s {
        None => Value::Null,
        Some(s) => json!({
            "state": s.state.name(),
            "progress": (s.frac * 1000.0).round() / 1000.0,
            "label": s.label,
            "eta_s": s.eta_s,
            "key": s.key,
            "error": match &s.state { crate::workflow::State::Failed(e) => Some(e.clone()), _ => None },
        }),
    }
}

fn kernel_declared(source: &str) -> Value {
    // uses_frame as kernel_check gives it: from the module when the code compiles
    let m = crate::kernel::check_cached(source).unwrap_or_else(|_| crate::kernel::parse_annotations(source).0);
    json!({"inputs": m.input_names(), "params": m.params_json(), "probes": m.probes_json(), "uses_frame": m.uses_frame, "warnings": m.warnings})
}

/// Default test images of kernel_test's inputs A, B, C, D.
const KERNEL_TEST_INPUTS: [&str; 4] = ["ramp", "noise", "checker", "solid:0.18,0.18,0.18,1"];

/// kernel_test: the kernel run once on test images or scene nodes, in a copy of the graph put
/// back afterwards (the scene and its undo history never see it).
fn kernel_test(e: &mut Engine, a: &Value) -> Result<Value, String> {
    use crate::kernel::{self, KernelParams};
    let source = a.get("source").and_then(Value::as_str).ok_or("missing argument “source” (the kernel's WGSL code)")?;
    let meta = match kernel::check(source) {
        Ok(m) => m,
        Err(d) => return Ok(json!({"ok": false, "stage": "check", "errors": d})),
    };
    let size = match a.get("size") {
        None => [256u32, 256],
        Some(v) => {
            let s: Vec<u64> = v.as_array().map(|x| x.iter().filter_map(Value::as_u64).collect()).unwrap_or_default();
            if s.len() != 2 || s.iter().any(|&x| !(1..=8192).contains(&x)) {
                return Err("“size” must be [width, height], 1 to 8192 pixels each".into());
            }
            [s[0] as u32, s[1] as u32]
        }
    };
    let mut kp = KernelParams::with_source(source);
    if let Some(vals) = a.get("values") {
        let obj = vals.as_object().ok_or("“values” must be an object: {\"name\": number or list}")?;
        for (k, v) in obj {
            let Some(p) = meta.params.iter().find(|p| &p.name == k) else {
                let names: Vec<&str> = meta.params.iter().map(|p| p.name.as_str()).collect();
                return Err(format!("no parameter “{k}” in the code (parameters: {})", if names.is_empty() { "none".into() } else { names.join(", ") }));
            };
            let nums: Vec<f32> = match v {
                Value::Number(x) => vec![x.as_f64().unwrap_or(0.0) as f32],
                Value::Bool(b) => vec![*b as u32 as f32],
                Value::Array(xs) => xs.iter().map(|x| x.as_f64().map(|f| f as f32).ok_or(format!("“{k}”: numbers expected"))).collect::<Result<_, _>>()?,
                _ => return Err(format!("“{k}”: a number or a list of numbers expected")),
            };
            let n = p.ty.components();
            let nums = if nums.len() == 1 && n > 1 { vec![nums[0]; n] } else { nums };
            if nums.len() != n && !(p.ty == kernel::ParamType::Color && nums.len() == 3) {
                return Err(format!("“{k}” is a {} ({n} numbers), {} given", p.ty.name(), nums.len()));
            }
            let mut nums = nums;
            nums.resize(n, 1.0);
            kp.values.insert(k.clone(), nums);
        }
    }
    let specs: Vec<Value> = a.get("inputs").and_then(Value::as_array).cloned().unwrap_or_default();
    if specs.len() > meta.inputs {
        return Err(format!("the code declares {} image input(s) ({}), {} given in “inputs”", meta.inputs, meta.input_names().join(", "), specs.len()));
    }
    let compare = match a.get("compare") {
        Some(v) => Some(v.as_u64().map(|x| x as usize).filter(|&x| e.graph.get(x).is_some()).ok_or("“compare”: no node with this id")?),
        None => None,
    };
    let frame = a.get("frame").and_then(Value::as_i64).map(|f| f as i32);
    let saved = e.graph.clone();
    let saved_frame = e.graph.frame;
    let r = kernel_test_run(e, kp, &meta, &specs, size, frame, compare);
    e.graph = saved;
    if frame.is_some_and(|f| f != saved_frame) {
        e.set_frame(saved_frame);
    }
    e.graph.rehash(&e.sources);
    r
}

fn kernel_test_run(e: &mut Engine, mut kp: crate::kernel::KernelParams, meta: &crate::kernel::Meta, specs: &[Value], size: [u32; 2], frame: Option<i32>, compare: Option<usize>) -> Result<Value, String> {
    use crate::kernel::{self, KernelParams};
    let pos = [-1.0e6, -1.0e6];
    let mut inputs: Vec<Option<usize>> = Vec::new();
    let mut described = Vec::new();
    for (k, letter) in meta.input_names().into_iter().enumerate() {
        let spec = specs.get(k).cloned().unwrap_or_else(|| json!(KERNEL_TEST_INPUTS[k]));
        match &spec {
            Value::Number(x) => {
                let id = x.as_u64().map(|v| v as usize).filter(|&v| e.graph.get(v).is_some()).ok_or_else(|| format!("input {letter}: no node with id {x}"))?;
                described.push(json!({"input": letter, "node": id, "name": e.graph.get(id).map(|n| n.name.clone())}));
                inputs.push(Some(id));
            }
            Value::String(s) => {
                let mut g = KernelParams::with_source(&kernel::synthetic_source(s).map_err(|m| format!("input {letter}: {m}"))?);
                (g.width, g.height) = (size[0], size[1]);
                let id = e.graph.add("kernel_test_input", NodeKind::Kernel(Box::new(g)), vec![None], pos);
                described.push(json!({"input": letter, "image": s}));
                inputs.push(Some(id));
            }
            _ => return Err(format!("input {letter}: a node id or \"ramp\", \"noise\", \"checker\", \"solid:r,g,b,a\"")),
        }
    }
    inputs.push(None);
    (kp.width, kp.height) = (size[0], size[1]);
    let compile_ms = match e.kernel_prepare(&kp.source) {
        Ok(ms) => ms,
        Err(d) => return Ok(json!({"ok": false, "stage": "gpu", "errors": d})),
    };
    let id = e.graph.add("kernel_test", NodeKind::Kernel(Box::new(kp.clone())), inputs, pos);
    if let Some(f) = frame {
        e.set_frame(f);
    }
    e.graph.rehash(&e.sources);
    let (w, h) = e.graph.size(id, &e.sources);
    let mut level = 0;
    while (w >> level) > 1024 && level < 6 {
        level += 1;
    }
    let t0 = std::time::Instant::now();
    let (px, _) = layer_stats(e, id, RGBA, None)?;
    let run_ms = t0.elapsed().as_secs_f64() * 1e3;
    let errors = e.kernel_errors(&kp);
    if !errors.is_empty() {
        return Ok(json!({"ok": false, "stage": "gpu", "errors": errors}));
    }
    let mut stats = summarize(&px);
    let count = |f: fn(f32) -> bool| -> Vec<usize> { (0..4).map(|c| px.iter().filter(|p| f(p[c])).count()).collect() };
    stats["nan_count_rgba"] = json!(count(f32::is_nan));
    stats["inf_count_rgba"] = json!(count(f32::is_infinite));
    let mut out = json!({"ok": true, "size": [w, h], "level": level, "inputs": described, "stats": stats, "compile_ms": compile_ms, "run_ms": run_ms, "warnings": meta.warnings});
    if let Some(c) = compare {
        let (pc, _) = layer_stats(e, c, RGBA, None)?;
        out["compare"] = if pc.len() == px.len() {
            let mut mean = [0.0f64; 4];
            let mut max = [0.0f32; 4];
            for (x, y) in px.iter().zip(&pc) {
                for k in 0..4 {
                    let d = (x[k] - y[k]).abs();
                    if d.is_finite() {
                        mean[k] += d as f64;
                        max[k] = max[k].max(d);
                    }
                }
            }
            let n = px.len().max(1) as f64;
            json!({"node": c, "mean_abs_difference_rgba": mean.map(|m| m / n), "max_abs_difference_rgba": max, "pixels": px.len()})
        } else {
            json!({"node": c, "error": format!("different sizes: the kernel's result is {w}×{h}, node {c} is {:?}", e.graph.size(c, &e.sources))})
        };
    }
    Ok(out)
}

/// Copies `ids` to the right of the whole graph (with room), internal links kept and external
/// inputs still connected. Returns (copied ids in order, their copies).
pub fn duplicate(e: &mut Engine, ids: &[usize]) -> Result<(Vec<usize>, Vec<usize>), String> {
    let text = e.graph.copy_nodes(ids).ok_or("nothing to copy")?;
    let all = bbox(&e.graph, e.graph.ids()).ok_or("empty graph")?;
    let tree = bbox(&e.graph, ids.iter().copied()).ok_or("nothing to copy")?;
    let created = e.graph.paste_nodes(&text, [all[2] + TREE_GAP, tree[1]], None).ok_or("copy failed")?;
    Ok((ids.to_vec(), created))
}

/// Saves a copy of the scene in the `Agent` folder next to it, signed with the agent's
/// initials (ADM), never over an existing file. Returns its path. The copy takes the scene's name
/// without its ending, including the double ending of an image's graph.
pub fn save_agent_copy(g: &Graph, scene: &std::path::Path, label: &str) -> Result<std::path::PathBuf, String> {
    let dir = scene.parent().ok_or("scene without a folder")?.join("Agent");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let stem = adam_core::scene::scene_name(scene).file_stem().unwrap_or_default().to_string_lossy();
    let clean: String = label.chars().map(|c| if c.is_alphanumeric() || c == '-' { c } else { '_' }).collect();
    let mut k = 1;
    let path = loop {
        let p = dir.join(format!("{stem}_ADM_{clean}_{k:02}.{}", adam_core::scene::EXT));
        if adam_core::scene::taken(&p).is_none() {
            break p;
        }
        k += 1;
    };
    g.save(&path).map_err(|e| e.to_string())?;
    Ok(path)
}

/// The `camera_from_exr` tool on a graph (paths relative to the scene resolved from `scene_dir`):
/// no window and no graphics card needed.
pub(crate) fn exr_camera_tool(g: &mut Graph, scene_dir: Option<&std::path::Path>, a: &Value) -> Result<Value, String> {
    let opt_id = |k: &str| a.get(k).filter(|v| !v.is_null()).map(|_| arg_id(a, k)).transpose();
    let (read, target) = (opt_id("read_id")?, opt_id("camera_id")?);
    let path = a.get("path").and_then(Value::as_str).filter(|p| !p.trim().is_empty());
    let base = match target {
        Some(c) => match g.get(c).map(|n| &n.kind) {
            Some(NodeKind::Camera(cp)) => (**cp).clone(),
            _ => return Err(format!("{c} is not a Camera node")),
        },
        None => CameraParams::default(),
    };
    let (file, cam) = match (read, path) {
        (Some(r), None) => {
            let (src, cam) = exr_camera::camera_of_read(g, r, scene_dir, &base)?;
            (src.written, cam)
        }
        (None, Some(p)) => (p.to_string(), exr_camera::camera_from_exr(&paths::resolve(p, scene_dir), None, 0, &base)?),
        (Some(_), Some(_)) => return Err("give “read_id” or “path”, not both".into()),
        (None, None) => return Err("missing argument “read_id” or “path”".into()),
    };
    let (id, created) = match target {
        Some(c) => (c, false),
        None => {
            // on the Read's right, else right of the graph
            let start = read
                .and_then(|r| g.get(r))
                .map(|n| [n.pos[0] + NODE_W + 60.0, n.pos[1]])
                .unwrap_or_else(|| bbox(g, g.ids()).map(|b| [b[2] + TREE_GAP, b[1]]).unwrap_or([0.0, 0.0]));
            let pos = free_place(g, start);
            (g.add("Camera1", NodeKind::Camera(Box::default()), vec![None], pos), true)
        }
    };
    if let Some(NodeKind::Camera(cp)) = g.get_mut(id).map(|n| &mut n.kind) {
        exr_camera::apply(cp, &cam, &file);
    }
    let r = &cam.report;
    Ok(json!({
        "camera": id,
        "camera_name": g.get(id).map(|n| n.name.clone()),
        "created": created,
        "file": file,
        "frames": r.frames,
        "first": r.first,
        "last": r.last,
        "skipped": r.skipped,
        "unreadable": r.unreadable,
        "sources": {"focal_length": r.focal, "film_back": r.film_back, "fstop": r.fstop, "focus_distance": r.focus_distance, "clipping": r.clipping},
        "film_back_mm": [r.film_width, r.film_height],
        "summary": r.summary(),
    }))
}

#[cfg(test)]
mod agent_copy_tests {
    use super::save_agent_copy;

    #[test]
    fn the_copy_is_named_after_the_scene_without_its_ending() {
        let dir = std::env::temp_dir().join(format!("adam_agent_copy_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let g = crate::Graph::default();
        let name = |scene: &str| save_agent_copy(&g, &dir.join(scene), "before_agent").unwrap().file_name().unwrap().to_string_lossy().to_string();
        std::fs::create_dir_all(dir.join("Agent")).unwrap();
        std::fs::write(dir.join("Agent").join("shot_ADM_before_agent_01.adam"), "an earlier copy").unwrap();
        assert_eq!(name("shot.adam"), "shot_ADM_before_agent_02.gcomp");
        // an image's own graph: no ".adam" left in the middle of the name
        assert_eq!(name("coupe.exr.adam.ron"), "coupe.exr_ADM_before_agent_01.gcomp");
        // never over an existing copy
        assert_eq!(name("shot.gcomp"), "shot_ADM_before_agent_03.gcomp");
        assert!(dir.join("Agent").join("shot_ADM_before_agent_01.adam").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod help_tests {
    use super::*;

    /// set_params adds a setting left out of a node's value at its default only when it is a
    /// field of the node type's settings: the fields come from the type itself.
    #[test]
    fn a_node_types_fields_are_known_left_out_or_not() {
        let write = kind_field_names("Write").unwrap();
        for f in ["path", "format", "skip_existing", "keep_source", "custom_first", "out_space"] {
            assert!(write.contains(&f), "{f} in {write:?}");
        }
        assert!(!write.contains(&"skip_exisitng"));
        // a type whose settings are a boxed struct
        let grade = kind_field_names("GradeClassic").unwrap();
        assert!(grade.contains(&"gain") && !grade.contains(&"gian"), "{grade:?}");
        // no fields to add to: a type without settings, an unknown type
        assert_eq!(kind_field_names("Dot"), None);
        assert_eq!(kind_field_names("Merge"), None);
        assert_eq!(kind_field_names("NoSuchNode"), None);
    }

    /// Alt+I / Alt+O: one end of the range back to the shot's, the other kept; both back (or
    /// nothing set): no range of its own.
    #[test]
    fn one_end_of_the_range_is_cleared() {
        let full = (1, 100);
        assert_eq!(clear_range_end(Some((10, 50)), full, true, false), Some((1, 50)));
        assert_eq!(clear_range_end(Some((10, 50)), full, false, true), Some((10, 100)));
        assert_eq!(clear_range_end(Some((10, 100)), full, true, false), None);
        assert_eq!(clear_range_end(Some((1, 50)), full, false, true), None);
        assert_eq!(clear_range_end(Some((10, 50)), full, true, true), None);
        assert_eq!(clear_range_end(None, full, true, false), None);
    }

    #[test]
    fn numbers_a_frame_or_a_key_cannot_be_are_refused() {
        let a = json!({"first": 1001, "last": 1100.0, "in": 4294967396u64, "out": 1001.5, "none": null, "text": "12", "big": 1e39, "neg": -1e39, "value": 0.5});
        assert_eq!(frame_arg(&a, "first"), Ok(Some(1001)));
        assert_eq!(frame_arg(&a, "last"), Ok(Some(1100)));
        assert_eq!(frame_arg(&a, "missing"), Ok(None));
        assert_eq!(frame_arg(&a, "none"), Ok(None));
        // (it was frame 100, and the one after left out)
        for k in ["in", "out", "text", "big"] {
            assert!(frame_arg(&a, k).unwrap_err().contains(k), "{k}");
        }
        assert_eq!(key_arg(&a, "value"), Ok(0.5));
        assert_eq!(key_arg(&a, "first"), Ok(1001.0));
        assert!(key_arg(&a, "big").unwrap_err().contains("too large"));
        assert!(key_arg(&a, "neg").unwrap_err().contains("too large"));
        assert!(key_arg(&a, "missing").unwrap_err().contains("missing argument"));
    }

    /// node_details' help names a Merge's mode and lists them all; an Expression's language
    /// tells how to read another layer.
    #[test]
    fn aide_des_reglages() {
        let mut g = Graph::default();
        let m = g.add("Merge1", NodeKind::Merge, vec![None, None, None], [0.0, 0.0]);
        g.get_mut(m).unwrap().params[0] = 6.0;
        let h = help(g.get(m).unwrap()).unwrap();
        assert_eq!(h["mode"], "alpha of A");
        assert_eq!(h["modes"]["plus"], 1);
        assert_eq!(h["modes"].as_object().unwrap().len(), MERGE_OPS.len());
        let x = g.add("Expression1", NodeKind::Expression(Box::default()), vec![None, None], [0.0, 0.0]);
        assert!(help(g.get(x).unwrap()).unwrap()["language"].as_str().unwrap().contains("layer.channel"));
        // every mode number is a distinct one of the kernel's 31
        let mut v: Vec<u32> = MERGE_OPS.iter().map(|o| o.0).collect();
        v.sort_unstable();
        assert_eq!(v, (0..31).collect::<Vec<_>>());
    }

    #[test]
    fn an_inserted_node_does_not_read_what_it_feeds() {
        // Read1 > Grade1 > Blur1, and Read2 aside
        let mut g = Graph::default();
        let r = g.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let gr = g.add("Grade1", NodeKind::Grade, vec![Some(r)], [0.0, 80.0]);
        let bl = g.add("Blur1", NodeKind::Blur, vec![Some(gr)], [0.0, 160.0]);
        let side = g.add("Read2", NodeKind::read(1, String::new()), vec![], [300.0, 0.0]);
        // a Merge inserted after Read1: Grade1 will read it
        let main = NodeKind::Merge.passthrough_input();
        let other = (0..3).find(|k| *k != main).unwrap();
        let consumers = vec![(gr, 0)];
        let asked = |s: usize| {
            let mut inputs = vec![None; 3];
            inputs[main] = Some(r);
            inputs[other] = Some(s);
            inputs
        };
        // its other input from Blur1 (which reads Grade1), or from Grade1 itself: a loop
        assert_eq!(insert_loop(&g, &asked(bl), main, &consumers), Some((other, bl, gr)));
        assert_eq!(insert_loop(&g, &asked(gr), main, &consumers), Some((other, gr, gr)));
        // from a node aside, or from the node it is inserted after: fine
        assert_eq!(insert_loop(&g, &asked(side), main, &consumers), None);
        assert_eq!(insert_loop(&g, &asked(r), main, &consumers), None);
        // nothing reads the new node: fine too
        assert_eq!(insert_loop(&g, &asked(bl), main, &[]), None);
        // (wired as the tool did it, the Merge reads itself)
        let m = g.add("Merge1", NodeKind::Merge, asked(bl), [0.0, 40.0]);
        g.get_mut(gr).unwrap().inputs[0] = Some(m);
        assert!(g.depends_on(bl, m));
    }

    /// A node id given to create_node / insert_node as text or as a non-whole number is refused,
    /// not taken for "no input" (the node was made unconnected) or "not given" (every consumer).
    #[test]
    fn a_node_id_that_is_not_a_number_is_refused() {
        let mut g = Graph::default();
        let r = g.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let gr = g.add("Grade1", NodeKind::Grade, vec![Some(r)], [0.0, 80.0]);
        assert_eq!(input_arg(&g, &json!(gr), 1), Ok(Some(gr)));
        assert_eq!(input_arg(&g, &Value::Null, 1), Ok(None));
        assert!(input_arg(&g, &json!(9), 1).unwrap_err().contains("no node with id 9"));
        for v in [json!("1"), json!(1.0), json!(1.5), json!(-1), json!(true), json!([1])] {
            assert!(input_arg(&g, &v, 2).unwrap_err().contains("input 2"), "{v}");
        }
        assert_eq!(only_into_arg(&json!({})), Ok(None));
        assert_eq!(only_into_arg(&json!({"only_into": null})), Ok(None));
        assert_eq!(only_into_arg(&json!({"only_into": gr})), Ok(Some(gr)));
        for v in [json!("1"), json!(1.0), json!(-1)] {
            assert!(only_into_arg(&json!({ "only_into": v })).unwrap_err().contains("only_into"), "{v}");
        }
    }

    /// A tour moves step by step (clamped); each move is a new revision, staying put is not.
    #[test]
    fn visite_guidee() {
        let step = |t: &str| GuideStep { nodes: vec![0], text: t.into(), ..Default::default() };
        let mut g = Guide::new("T".into(), vec![step("a"), step("b")]);
        let r0 = g.rev;
        g.go(0);
        assert_eq!(g.rev, r0);
        g.go(5);
        assert_eq!((g.step, g.current().unwrap().text.as_str()), (1, "b"));
        assert_ne!(g.rev, r0);
        assert_ne!(Guide::new(String::new(), vec![step("c")]).rev, g.rev);
    }
}

#[cfg(test)]
mod placement_tests {
    use super::*;

    /// A node placed under one that shows its thumbnail (a Read) clears the thumbnail: placed by
    /// the plain height, it landed on it.
    #[test]
    fn a_node_under_a_thumbnail_clears_it() {
        let mut g = crate::Graph::default();
        let read = g.add("Read1", NodeKind::Grade, vec![], [0.0, 0.0]);
        g.get_mut(read).unwrap().thumb = true;
        assert_eq!(body_h(g.get(read).unwrap()), 104.0);
        // a spot inside the thumbnail is taken; the free one is under the whole node
        let p = free_place(&g, [0.0, 50.0]);
        assert!(p[1] >= 104.0 + 20.0, "{p:?}");
        // without its thumbnail the node is its plain height again
        g.get_mut(read).unwrap().thumb = false;
        assert_eq!(body_h(g.get(read).unwrap()), NODE_H);
        assert_eq!(bbox(&g, [read].into_iter()).unwrap()[3], NODE_H);
    }
}

#[cfg(test)]
mod exr_camera_tests {
    use super::*;

    /// camera_from_exr from a Read: a Camera created beside it, its samples by timeline frame (the
    /// Read's frame offset), the summary; given a Camera, that one is filled; wrong arguments
    /// are refused.
    #[test]
    fn camera_from_a_read() {
        let dir = crate::exr_camera::tests::temp_dir("tool");
        let pattern = crate::exr_camera::tests::write_sequence(&dir);
        let mut g = Graph::default();
        let read = g.add(
            "Read1",
            NodeKind::Read {
                source: 0,
                path: pattern.clone(),
                on_missing: MissingFrame::Hold,
                first: None,
                last: Some(4),
                before: OutOfRange::Hold,
                after: OutOfRange::Hold,
                frame_offset: 1000,
                psd_layers: Default::default(),
                raw: None,
                exr_space: String::new(),
            },
            vec![],
            [0.0, 0.0],
        );
        assert!(crate::exr_camera::read_has_camera(&g, read, None));
        let r = exr_camera_tool(&mut g, None, &json!({"read_id": read})).unwrap();
        assert_eq!(r["created"], json!(true));
        assert_eq!((r["frames"].as_u64(), r["first"].as_i64(), r["last"].as_i64()), (Some(4), Some(1001), Some(1004)));
        assert_eq!(r["sources"]["focal_length"]["metadata"], json!(1));
        assert!(r["summary"].as_str().unwrap().contains("focal length"), "{r}");
        let cam = r["camera"].as_u64().unwrap() as usize;
        let n = g.get(cam).unwrap();
        assert!(n.pos[0] > g.get(read).unwrap().pos[0], "beside the Read");
        let NodeKind::Camera(cp) = &n.kind else { panic!("a Camera") };
        assert!(cp.use_file && cp.file == pattern && cp.samples.len() == 4);
        assert!((cp.at(1004).focal - 35.0).abs() < 0.01);
        // the same Camera again, from the path: filled, not created
        let r = exr_camera_tool(&mut g, None, &json!({"path": pattern, "camera_id": cam})).unwrap();
        assert_eq!((r["created"].clone(), r["camera"].as_u64(), r["skipped"].clone()), (json!(false), Some(cam as u64), json!([5])));
        assert!(exr_camera_tool(&mut g, None, &json!({"read_id": read, "camera_id": read})).unwrap_err().contains("not a Camera"));
        assert!(exr_camera_tool(&mut g, None, &json!({})).unwrap_err().contains("missing"));
        assert!(exr_camera_tool(&mut g, None, &json!({"read_id": read, "path": pattern})).unwrap_err().contains("not both"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The tool is offered to the model, with its arguments.
    #[test]
    fn the_tool_is_offered() {
        let specs = tool_specs();
        let (_, _, schema) = specs.iter().find(|(n, _, _)| *n == "camera_from_exr").expect("offered");
        for k in ["read_id", "path", "camera_id"] {
            assert!(schema["properties"].get(k).is_some(), "{k}");
        }
    }
}
