# Generated from Gear Comp's agent tools (adam_engine::agent::tool_specs) by adam_engine::python_api.
# Do not edit: after a tool change, write it again from the repository root with
#   GEAR_COMP_BLESS=1 cargo test -p adam-engine python_api
"""Gear Comp's agent tools, one function per tool.

Each function runs the tool in Gear Comp (the open window, or the program running the script) and
returns its JSON result as Python values (dict, list, str, int, float, bool, None). A refusal
raises gear_comp.ToolError with Gear Comp's message, which says what to do next. Arguments are the tool's,
required ones by position or keyword, optional ones by keyword; an argument named like a Python
keyword takes a trailing underscore: connect(from_=1, to=2, input=0).
"""

from ._bridge import call as _call


def _args(values):
    # arguments left out (None) are not sent: the tool uses its default
    return {k: v for k, v in values.items() if v is not None}


def scene_overview():
    """List every node of the scene: id, name, type, position, inputs (ids), disabled, label (the free
    text under the node, when set); plus the current frame, the viewed node, the viewers (each one's
    inputs 1-9 as node ids, its active input, and which viewer is current), the nodes whose output
    is buffered in memory, the shot's frame range and the in/out points (null = whole shot).
    """
    return _call("scene_overview", _args({}))


def node_details(id):
    """Full settings of a node as JSON ("kind" holds the typed settings, paths usable with set_params),
    its input names and sources, its layers, its image size, its frame range ("frame_range", null
    without a sequence or clip upstream), the files it and the nodes upstream of it read
    ("files_read": node, file) and a Write's "file_written", its label, its animated paths and its
    expressions ("expressions": path → expression, name, error), and its issues ("issues": severity
    error / warning and text: a missing file or frame, code that does not compile, a failing
    expression, an unknown node type; the node's badge in the graph), and a Bokeh's "camera_lens"
    (the lens of the Camera on its camera input at this frame, and the focal length, f-stop and
    focal plane it renders with). "help" explains what is not named in the value: the numbered
    "params" (e.g. a Merge's mode, by name, with all the modes), an Expression's language (syntax,
    functions, reading other layers as layer.channel).

    Arguments:
        id (integer, required): node id
    """
    return _call("node_details", _args({"id": id}))


def node_types():
    """Node types that create_node accepts.
    """
    return _call("node_types", _args({}))


def find_nodes(*, downstream_of=None, name=None, type=None, upstream_of=None):
    """Find nodes whose name contains `name` (any case) and/or of type `type`; with `upstream_of`, only
    among that node and what feeds it; with `downstream_of`, only among what it feeds.

    Arguments:
        downstream_of (integer)
        name (string)
        type (string)
        upstream_of (integer)
    """
    return _call("find_nodes", _args({"downstream_of": downstream_of, "name": name, "type": type, "upstream_of": upstream_of}))


def insert_node(type, after, *, changes=None, inputs=None, name=None, only_into=None):
    """Create a node right after node `after`: it takes `after` as its main input and everything
    `after` fed now comes from it (with `only_into`, just that one consumer). Optional extra inputs
    (e.g. a mask) by slot, settings changes as in set_params, and name.

    Arguments:
        type (string, required)
        after (integer, required)
        changes (list of object)
        inputs (list of integer or null)
        name (string)
        only_into (integer)
    """
    return _call("insert_node", _args({"type": type, "after": after, "changes": changes, "inputs": inputs, "name": name, "only_into": only_into}))


def create_node(type, *, inputs=None, name=None, position=None):
    """Create a node of a type from node_types. inputs: source node ids by input slot (null to leave
    one empty). Without a position it is placed under its first input, clear of other nodes. A Read
    starts without a file: set its /kind/Read/path with set_params (#### for the frame number of a
    sequence).

    Arguments:
        type (string, required)
        inputs (list of integer or null)
        name (string)
        position (list of number (2 items))
    """
    return _call("create_node", _args({"type": type, "inputs": inputs, "name": name, "position": position}))


def set_params(id, changes):
    """Change settings of a node. Each change: a JSON pointer into node_details' value (e.g.
    "/kind/ColorOp/exposure" or "/params/0") and the new value (number, string, bool, array or
    object).

    Arguments:
        id (integer, required): node id
        changes (list of object, required)
    """
    return _call("set_params", _args({"id": id, "changes": changes}))


def set_key(id, path, frame, value, *, interp=None):
    """Set an animation key on a numeric setting (JSON pointer as in set_params) at a frame. `interp`:
    shape of the segment leaving this key, as in the curve editor: bezier (smooth, the default),
    linear, constant (value held until the next key), ease (zero slope at both ends), catmull_rom
    (smooth through the keys, its slope on a key from the key before to the key after).

    Arguments:
        id (integer, required): node id
        path (string, required)
        frame (number, required)
        value (number, required)
        interp (one of: bezier, linear, constant, ease, catmull_rom)
    """
    return _call("set_key", _args({"id": id, "path": path, "frame": frame, "value": value, "interp": interp}))


def move_keys(id, *, from_=None, offset=None, path=None, pivot=None, scale=None, to=None):
    """Move animation keys in time, as the Dope Sheet does: the keys of node `id` (only setting `path`
    when given, a JSON pointer as in set_params) between frames `from` and `to` (both included; all
    when left out) go to pivot + (frame − pivot) × `scale` + `offset`, rounded to whole frames.
    `scale` defaults to 1 and `pivot` to the first key moved. A key left in place where a moved key
    lands is replaced by it. Returns how many keys moved.

    Arguments:
        id (integer, required): node id
        from_ (number)
        offset (number)
        path (string)
        pivot (number)
        scale (number)
        to (number)
    """
    return _call("move_keys", _args({"id": id, "from": from_, "offset": offset, "path": path, "pivot": pivot, "scale": scale, "to": to}))


def delete_key(id, path, frame):
    """Delete the animation key of a setting at one frame (the other keys stay; with no key left the
    setting keeps its current value).

    Arguments:
        id (integer, required): node id
        path (string, required)
        frame (number, required)
    """
    return _call("delete_key", _args({"id": id, "path": path, "frame": frame}))


def remove_animation(id, path):
    """Remove the animation of a setting, keys and expression (it keeps its current value).

    Arguments:
        id (integer, required): node id
        path (string, required)
    """
    return _call("remove_animation", _args({"id": id, "path": path}))


def set_expression(id, path, expression):
    """Link a numeric setting to an expression computed on every frame: "Transform1.translate.x * 2",
    "frame / 24", "sin(time * 2 * pi) * 0.1 + curve". It reads frame, fps, time (= frame / fps),
    curve (the setting's own keys, or without keys its value when the expression was set), pi, e,
    and other settings by node name and path: NodeName.field, array elements as [i] or .x .y .z .w /
    .r .g .b .a, numbered settings as params[i]; a path without node name is a setting of this node.
    Same operators and functions as the Expression node (C syntax, GLSL functions: sin, abs, clamp,
    mix, smoothstep, min, max…). `path`: the setting, as a JSON pointer as in set_params
    ("/kind/Transform/translate/0") or by name ("translate.x"). An empty expression removes it (the
    setting keeps its value, its keys stay). Refused, with the reason, when it does not compile or
    reads itself through other expressions (cycle). Returns the setting's name for other expressions
    and the value it gives now. node_details lists a node's expressions.

    Arguments:
        id (integer, required): node id
        path (string, required)
        expression (string, required)
    """
    return _call("set_expression", _args({"id": id, "path": path, "expression": expression}))


def copy_setting(from_, from_path, to, to_path, what):
    """Copy one numeric setting onto another, as dragging a setting onto another in the Properties
    panel does. `what`: value (the value it has now; the target's expression goes, its keys stay
    with a key at the current frame), animation (its keys and expression; a setting without
    animation gives its value and the target's animation goes) or link (the target gets the
    expression "Node.setting" reading the source on every frame; refused, with the reason, when it
    would close a cycle). Paths as in set_params (JSON pointer) or by name as in set_expression;
    `from` and `to` may be the same node.

    Arguments:
        from_ (integer, required): source node id
        from_path (string, required)
        to (integer, required): target node id
        to_path (string, required)
        what (one of: value, animation, link, required)
    """
    return _call("copy_setting", _args({"from": from_, "from_path": from_path, "to": to, "to_path": to_path, "what": what}))


def connect(from_, to, input):
    """Connect node `from` to input slot `input` of node `to` (slot numbers as listed by node_details).

    Arguments:
        from_ (integer, required)
        to (integer, required)
        input (integer, required)
    """
    return _call("connect", _args({"from": from_, "to": to, "input": input}))


def disconnect(to, input):
    """Empty input slot `input` of node `to`.

    Arguments:
        to (integer, required)
        input (integer, required)
    """
    return _call("disconnect", _args({"to": to, "input": input}))


def file_paths(action, *, find=None, ids=None, match_case=None, preview=None, replace=None):
    """Move or edit the file paths of Read and Write nodes (`ids`; default: every Read and Write of the
    scene for “replace”, required otherwise). `action`: “version_up”, “version_down”,
    “version_latest” (the v001-style version of the path, folder and file name together: a Read goes
    to the next / previous / highest version that exists on disk, a Write up or down by one whether
    it exists or not, and to the highest on disk for latest), “camera_next”, “camera_previous” (the
    cam01 / camA token of the path, to the next or previous camera that exists on disk), or
    “replace” (each `find` in the paths replaced by `replace`, letters compared without case unless
    `match_case`; with `preview`: true nothing changes, the changes are only listed). A Read opens
    its new file in its mode (still image or sequence). Returns the nodes changed (id, name, old and
    new path) and why the others did not move.

    Arguments:
        action (one of: version_up, version_down, version_latest, camera_next, camera_previous,
        replace, required)
        find (string)
        ids (list of integer)
        match_case (boolean)
        preview (boolean)
        replace (string)
    """
    return _call("file_paths", _args({"action": action, "find": find, "ids": ids, "match_case": match_case, "preview": preview, "replace": replace}))


def set_disabled(id, disabled):
    """Put a node aside (disabled: the image passes through it unchanged) or bring it back.

    Arguments:
        id (integer, required): node id
        disabled (boolean, required)
    """
    return _call("set_disabled", _args({"id": id, "disabled": disabled}))


def delete_node(id):
    """Delete a node; its main input is reconnected to what it fed. Prefer set_disabled when unsure.

    Arguments:
        id (integer, required): node id
    """
    return _call("delete_node", _args({"id": id}))


def rename_node(id, name, *, label=None):
    """Rename a node; with `label`, also sets the free text shown under it in the graph (an empty label
    removes it).

    Arguments:
        id (integer, required): node id
        name (string, required)
        label (string)
    """
    return _call("rename_node", _args({"id": id, "name": name, "label": label}))


def layout_nodes(action, *, first=None, ids=None):
    """Node Graph layout commands, as the keys do. `action`: "auto_place" (L: `ids`, or every node
    without ids, placed under the source of their main input, siblings side by side, nodes without
    input left in place), "splay" (U: the other `ids`, in order, feed the inputs of the last one,
    main input first (a Merge: B then A), replacing what they had; `first`: the first id takes them,
    as Shift+U), "splay_to_a" (Alt+U: onto the A input of the last id, each further node through a
    new Merge inserted under it; `first` as above), "connect_backward_a" (Alt+Shift+Y: the last id
    feeds the A input of the others, their main input when they have no A), "swap_inputs" (Shift+X:
    A and B of each id swapped), "move_up" / "move_down" (Ctrl+Up / Ctrl+Down: the first id changes
    places with the node above / below it in its branch), "branch" (Alt+B: copies of `ids` as a new
    branch to their right, reading the same inputs). Returns what was connected, made or moved.

    Arguments:
        action (one of: auto_place, splay, splay_to_a, connect_backward_a, swap_inputs, move_up,
        move_down, branch, required)
        first (boolean)
        ids (list of integer)
    """
    return _call("layout_nodes", _args({"action": action, "first": first, "ids": ids}))


def move_nodes(ids, dx, dy):
    """Move nodes in the graph by (dx, dy).

    Arguments:
        ids (list of integer, required)
        dx (number, required)
        dy (number, required)
    """
    return _call("move_nodes", _args({"ids": ids, "dx": dx, "dy": dy}))


def duplicate_tree(id, *, share_sources=None):
    """Duplicate the tree ending at node `id` (it and everything upstream; with share_sources the copy
    reuses the same Read nodes). The copy is laid to the right of the whole graph with room to read
    it. Returns the old → new ids and the copy's output.

    Arguments:
        id (integer, required): node id
        share_sources (boolean)
    """
    return _call("duplicate_tree", _args({"id": id, "share_sources": share_sources}))


def recompose(read):
    """Build a new recomposition tree from a Read node (its render passes summed back per lobe), laid
    out clear of the graph. Returns its output node (a Merge “alpha of A”: the summed passes' colour
    from B, the beauty's alpha from A, since the passes carry no alpha) and what each part is. A
    render that also wrote its beauty before denoising (beauty_noisy) keeps its denoised beauty:
    rgba + (the sum − the untouched sum, the group denoise_ref), chosen by the Switch keep_denoise
    (1; 0: the plain sum).

    Arguments:
        read (integer, required)
    """
    return _call("recompose", _args({"read": read}))


def camera_from_exr(*, camera_id=None, path=None, read_id=None):
    """Make a Camera from a 3D render's EXR metadata, for a render that came without its scene: the
    camera each frame's header carries (worldToCamera, worldToNDC, and when written the focal
    length, film back, f-stop, focus distance and clipping planes), one sample per frame, read
    header by header (no pixel decoded). From Read `read_id` (its sequence, frame range and frame
    offset) or from `path` (one EXR, or a sequence pattern such as render.####.exr). Fills Camera
    `camera_id`, else creates a Camera beside the Read. The focal length comes from the metadata,
    else from the projection (worldToNDC) with the film back a frame gives, else with 24.576 mm
    assumed; an f-stop or focus distance not written is 0 (unknown). Frames without a camera are
    skipped and counted; none at all is an error. Returns the camera's id and name, whether it was
    created, the frames, where each value came from ("sources": source → frames) and a one-line
    "summary".

    Arguments:
        camera_id (integer): Camera node id
        path (string)
        read_id (integer): Read node id
    """
    return _call("camera_from_exr", _args({"camera_id": camera_id, "path": path, "read_id": read_id}))


def view_node(id, *, input=None, viewer=None):
    """Show a node in the viewer. `viewer` (1 to the scene's count, see scene_overview): that viewer
    becomes the current one first; `input` (1-9): the viewer input it goes to, which becomes the
    active one (default: the active input).

    Arguments:
        id (integer, required): node id
        input (integer)
        viewer (integer)
    """
    return _call("view_node", _args({"id": id, "input": input, "viewer": viewer}))


def set_frame(frame):
    """Go to a frame.

    Arguments:
        frame (integer, required)
    """
    return _call("set_frame", _args({"frame": frame}))


def set_views(*, view=None, views=None):
    """The scene's views (stereo: ["left", "right"]; [] for none) and/or the view shown. Reads pick
    their file with %V / %v in their path; Writes write one file per view. Returns the views and the
    view shown.

    Arguments:
        view (string)
        views (list of string)
    """
    return _call("set_views", _args({"view": view, "views": views}))


def playback(action):
    """Play the shot in the viewer like the Space / L / J keys: `action` = "play", "reverse", "stop" or
    "status". Returns whether it plays, the current frame, the frame rate actually displayed
    (average over the last second, 0 when stopped) and the shot's fps; call "status" again after a
    few seconds to read the playback speed. Only in Gear Comp's window.

    Arguments:
        action (one of: play, reverse, stop, status, required)
    """
    return _call("playback", _args({"action": action}))


def set_in_out(*, clear=None, clear_in=None, clear_out=None, in_=None, out=None):
    """Set the playback range, as the I and O keys do: `in` and/or `out` (frames; one alone keeps the
    other end), or `clear: true` to play the whole shot again; `clear_in` / `clear_out` (as Alt+I /
    Alt+O) put back only the start or only the end of the shot. Returns the range in force and the
    shot's full range.

    Arguments:
        clear (boolean)
        clear_in (boolean)
        clear_out (boolean)
        in_ (integer)
        out (integer)
    """
    return _call("set_in_out", _args({"clear": clear, "clear_in": clear_in, "clear_out": clear_out, "in": in_, "out": out}))


def image_stats(id, *, layer=None, rect=None):
    """Measure a node's image (layer rgba by default) over the whole image or a rectangle [x0, y0, x1,
    y1] in full-resolution pixels (y down): per channel mean, min, max, 1st/50th/99th percentiles;
    luminance, saturation and hue (degrees) means; clipped and broken (NaN/inf) pixel shares. Values
    are scene-linear (ACEScg).

    Arguments:
        id (integer, required): node id
        layer (string)
        rect (list of number (4 items))
    """
    return _call("image_stats", _args({"id": id, "layer": layer, "rect": rect}))


def compare_images(a, b, *, rect=None):
    """Compare two nodes' images (same rectangle option): mean per channel of each, their ratio (b /
    a), luminance ratio, saturation and hue differences, mean absolute difference.

    Arguments:
        a (integer, required)
        b (integer, required)
        rect (list of number (4 items))
    """
    return _call("compare_images", _args({"a": a, "b": b, "rect": rect}))


def pick_pixel(id, x, y, *, layer=None):
    """Pixel value (4 channels) of a node's layer at (x, y), full-resolution pixels, y down.

    Arguments:
        id (integer, required): node id
        x (integer, required)
        y (integer, required)
        layer (string)
    """
    return _call("pick_pixel", _args({"id": id, "x": x, "y": y, "layer": layer}))


def measure_analyze(id, *, first=None, last=None):
    """Analyse a Measure node over frames `first` to `last` (both included): at each frame its point or
    region of its input is read at full resolution and reduced by its statistic (average, minimum,
    maximum per channel, or luminance average), and the result is keyed on its `value` (r, g, b, a),
    which any setting's expression reads as Measure1.value.g or Measure1.value[1]. Without `first` /
    `last`: the in / out points, else the frame range upstream, else the current frame (one given
    alone: from or to it). The value is a snapshot: analyse again after the image upstream, the
    point, the region or the statistic changes. The current frame stays. Returns each frame's value
    (or why it has none: outside the image), how many frames got one, and the name expressions read.

    Arguments:
        id (integer, required): Measure node id
        first (integer)
        last (integer)
    """
    return _call("measure_analyze", _args({"id": id, "first": first, "last": last}))


def highlight_nodes(*, ids=None, param=None, text=None, ui=None):
    """Show the user nodes: an orange frame around them in the node graph, which centers on them, and a
    bubble with `text` (what they are, what to do). With `param` (a JSON pointer as in set_params,
    or the setting's visible name), the first node is selected and that setting is framed in its
    panel (numeric settings). With `ui`, an element of the interface is framed too (see
    highlight_ui). Display only: nothing changes in the scene. Replaces any highlight or tour in
    progress.

    Arguments:
        ids (list of integer)
        param (string)
        text (string)
        ui (string)
    """
    return _call("highlight_nodes", _args({"ids": ids, "param": param, "text": text, "ui": ui}))


def start_tour(steps, *, title=None):
    """Guided tour to explain how to do something: steps shown one at a time, the user clicks Next /
    Previous. Each step frames its nodes (ids, optional), a setting (param, optional) and / or an
    element of the interface (ui, optional: a menu, menu entry, button, check box, tab, window or
    label, see highlight_ui) with its text. Display only.

    Arguments:
        steps (list of object, required)
        title (string)
    """
    return _call("start_tour", _args({"steps": steps, "title": title}))


def selected_nodes():
    """The nodes the user has selected in the node graph right now (id, name, type) and the active one
    (shown in the Properties panel). Use it when the user says “this node”, “these nodes”, “the
    selection”, “what I selected”. scene_overview also returns “selected” and “active”. Only in Gear
    Comp's window.
    """
    return _call("selected_nodes", _args({}))


def select_nodes(ids):
    """Select nodes in the node graph, as a click would: the first one becomes the active node, whose
    settings the Properties panel shows, and the graph is centred on it. To show the user where a
    node and its settings are, or before a click_ui on its panel. Only in Gear Comp's window.

    Arguments:
        ids (list of integer, required)
    """
    return _call("select_nodes", _args({"ids": ids}))


def highlight_ui(ui, *, text=None):
    """Show the user an element of Gear Comp's interface: an orange frame around it, on top of
    everything, and a bubble with `text`. `ui` names it by its visible text, in English as in this
    tool list or as shown on screen: a menu ("Assistant"), a menu entry as a path ("Assistant >
    Connection…": while the menu is closed its menu pulses, to be opened first), a button ("Run"), a
    check box, a tab ("Properties"), a window title or a setting's label. list_ui gives what is on
    screen now. Display only. Replaces any highlight or tour in progress.

    Arguments:
        ui (string, required)
        text (string)
    """
    return _call("highlight_ui", _args({"ui": ui, "text": text}))


def list_ui():
    """The elements of the interface on screen now (visible texts of menus, buttons, check boxes, tabs,
    windows, labels), to name one in highlight_ui, click_ui or a tour step's “ui” (marked “user
    only” or “runs Python” when click_ui refuses it); and what became of the last click_ui. Also the
    add-ons' `panels` open and their programs' `addons` sessions (see panel). Only in Gear Comp's
    window.
    """
    return _call("list_ui", _args({}))


def click_ui(ui):
    """Click an element of Gear Comp's interface for the user, as they would with the mouse (they see
    an orange ring where it clicks): `ui` names it as in highlight_ui; a path clicks along it
    ("Assistant > Connection…" opens the menu, then clicks the entry). Use it when the user asks you
    to do it in the interface, or to open a menu, window or tab; prefer the scene tools to change
    nodes. It acts: buttons do what they do (save…), except those that start a render (refused: use
    the render tool), those list_ui marks “user only” (always refused: what decides the rights of
    agents or of third-party code on this computer, such as the Assistant menu's two boxes, all of
    the Add-ons window; ask the user to click them) and those it marks “runs Python” (refused until
    the user ticks Assistant > Let agents run Python scripts). A click that would land on one of
    those drawn over the element named is refused too. The outcome shows in list_ui “last_click”.
    Only in Gear Comp's window.

    Arguments:
        ui (string, required)
    """
    return _call("click_ui", _args({"ui": ui}))


def clear_highlights():
    """Remove the highlights and stop the guided tour.
    """
    return _call("clear_highlights", _args({}))


def viewer_settings(*, b_input=None, blend=None, compare=None, difference_gain=None, exposure=None, gamma=None, guide=None, ignore_pixel_aspect=None, input_process=None, input_process_on=None, mask=None, mask_darkness=None, matte=None, matte_channel=None, matte_color=None, matte_opacity=None, overlay=None, overlays=None, pixel_aspect=None, skip_frames=None, view_3d=None, wipe_angle=None, wipe_position=None):
    """Read or change how the viewer shows the image (display only: the scene and the exports are
    unchanged). With no argument, returns the current settings. `exposure` (stops) and `gamma`
    (display gamma, after the display transform); `overlay`: none, zebra (stripes where scene values
    go above 1 or below 0) or false_colour (luminance in stops from 18 % grey); `compare`: the
    active viewer input (A) against `b_input` (1 to 9): off, wipe, side_by_side, difference (|A − B|
    × `difference_gain`) or blend (`blend` = share of B, 0-1); the wipe line through `wipe_position`
    ([x, y], 0-1 of the viewer) at `wipe_angle` (degrees, 0 = vertical, B on the right); `guide`: a
    composition guide or safe area by its name in the viewer bar menu ("no guide", "rule of thirds",
    "safe areas (93 % / 90 %)", "safe areas 4:3 (90 % / 80 %)"…); `mask`: none, 2.39:1, 1.85:1, 16:9
    or 4:3, with `mask_darkness` (0-1); `matte` (on / off, as M): the `matte_channel` (r, g, b or a)
    shown as a tint of `matte_color` ([r, g, b]) at `matte_opacity` (0-1); `input_process`: the name
    of a node the viewed image goes through before display ("" for none), `input_process_on` (as
    Alt+P); `pixel_aspect` (0: the file's, else a pixel's width over its height) and
    `ignore_pixel_aspect` (as Ctrl+Shift+P: the pixels shown square); `overlays` (handles and guides
    shown, as Q); `skip_frames` (Shift+← / →); `view_3d`: the viewer's 3D view, an object with any
    of `on` (true: the 3D view, false: back to 2D), `view` (perspective, top, bottom, left, right,
    front, back: orthographic), `through` (a Camera node id to look through, null: the free view),
    `lock` (true: moving the view moves that camera), `handles` (translate, rotate, scale, off: the
    handle on the selected Card, Axis, Light or Camera), `handle_axes` (world, local),
    `soft_selection` (true: moving or turning an object with its handle pulls the objects within
    `soft_radius` along, `soft_falloff` smooth or linear), `grid`, `grid_spacing`, `grid_lines`,
    `near`, `far` (0: automatic), `focal` (mm, free view), `background` ("viewer" or [r, g, b]); its
    state comes back under `view_3d`. Only in Gear Comp's window.

    Arguments:
        b_input (integer)
        blend (number)
        compare (one of: off, wipe, side_by_side, difference, blend)
        difference_gain (number)
        exposure (number)
        gamma (number)
        guide (string)
        ignore_pixel_aspect (boolean)
        input_process (string)
        input_process_on (boolean)
        mask (one of: none, 2.39:1, 1.85:1, 16:9, 4:3)
        mask_darkness (number)
        matte (boolean)
        matte_channel (one of: r, g, b, a)
        matte_color (list of number)
        matte_opacity (number)
        overlay (one of: none, zebra, false_colour)
        overlays (boolean)
        pixel_aspect (number)
        skip_frames (integer)
        view_3d (object)
        wipe_angle (number)
        wipe_position (list of number)
    """
    return _call("viewer_settings", _args({"b_input": b_input, "blend": blend, "compare": compare, "difference_gain": difference_gain, "exposure": exposure, "gamma": gamma, "guide": guide, "ignore_pixel_aspect": ignore_pixel_aspect, "input_process": input_process, "input_process_on": input_process_on, "mask": mask, "mask_darkness": mask_darkness, "matte": matte, "matte_channel": matte_channel, "matte_color": matte_color, "matte_opacity": matte_opacity, "overlay": overlay, "overlays": overlays, "pixel_aspect": pixel_aspect, "skip_frames": skip_frames, "view_3d": view_3d, "wipe_angle": wipe_angle, "wipe_position": wipe_position}))


def list_scenes(*, folder=None):
    """List Gear Comp scenes (.gcomp) the user can open. Includes the current scene, open tabs ("open",
    see scene_tabs), recent scenes and files in a folder (the current scene's folder by default),
    newest first.

    Arguments:
        folder (string)
    """
    return _call("list_scenes", _args({"folder": folder}))


def open_scene(path):
    """Open another scene (full path, or a file name in the current scene's folder): in a new tab when
    the open scene has a file or changes (the user's setting; a scene already open in a tab is shown
    instead), otherwise in place of the current one, the user asked first whether to save its
    unsaved changes (they may cancel). The other tools wait until the scene is loaded; check with
    scene_overview.

    Arguments:
        path (string, required)
    """
    return _call("open_scene", _args({"path": path}))


def add_note(text, *, near=None, position=None):
    """Leave a lasting note in the node graph (saved with the scene), e.g. to explain a setup: placed
    to the right of the nodes `near`, or at `position` (graph units). Signed ADM. The user can move,
    edit or delete it.

    Arguments:
        text (string, required)
        near (list of integer)
        position (list of number (2 items))
    """
    return _call("add_note", _args({"text": text, "near": near, "position": position}))


def set_project(*, first=None, fps=None, last=None):
    """The scene's project settings, as in the timeline: `fps` (playback rate, frames per second) and
    the animation range `first` / `last` used when no sequence gives one. Only what is given
    changes. Returns the settings now.

    Arguments:
        first (integer)
        fps (number)
        last (integer)
    """
    return _call("set_project", _args({"first": first, "fps": fps, "last": last}))


def link_nodes(action, id, *, force=None, master=None):
    """Linked clones, as the graph's right-click menu: `duplicate` makes a copy of `id` linked to it
    (same settings, following its changes; the copy's own changes stay as overrides), placed under
    it; `clone` makes a clone of `id` under it (the settings shared both ways: a change on either
    changes both; with `force`: a Read too); `link` links `id` to `master` (same type, not a Read);
    `unlink` makes `id` independent again, keeping its current settings. Returns the new node for
    duplicate and clone.

    Arguments:
        action (one of: duplicate, clone, link, unlink, required)
        id (integer, required): node id
        force (boolean)
        master (integer)
    """
    return _call("link_nodes", _args({"action": action, "id": id, "force": force, "master": master}))


def group_nodes(action, *, id=None, ids=None, label=None, node=None, path=None):
    """Groups, as Ctrl+G / Ctrl+Alt+G in the graph. `action`: `collapse` puts the nodes `ids` (of one
    graph level) into a new Group node where they were (each node feeding them from outside becomes
    an input of the group, what they fed is fed by the group) and returns its id; `expand` gives
    Group node `id`'s nodes back to the graph it is in; `contents` lists the nodes inside Group node
    `id` (ids, names, types: work on them with the other tools; its Input and Output nodes stand for
    its inputs and its image); `expose` shows setting `path` (a JSON pointer as in set_params) of
    node `node`, inside a group, on the group's panel, named `label`. In scene_overview, a node
    inside a group has `group`: its Group node's id.

    Arguments:
        action (one of: collapse, expand, contents, expose, required)
        id (integer): node id
        ids (list of integer)
        label (string)
        node (integer)
        path (string)
    """
    return _call("group_nodes", _args({"action": action, "id": id, "ids": ids, "label": label, "node": node, "path": path}))


def node_style(ids, *, bookmark=None, color=None, hide_input=None, hide_mask=None, show_file=None, thumbnail=None):
    """How nodes look in the graph, as the user sets it: `color` [r, g, b] 0-255 (C key; null puts back
    the type's colour), `hide_input` (Alt+H: the input wires hidden except masks, shown when
    selected), `hide_mask` (Alt+Shift+H: the mask wire hidden, shown when selected), `thumbnail`
    (the image on the node), `show_file` (Q: a Read's or a Write's file name under it). `bookmark`
    (Ctrl+Shift+B: the node is listed by J, the graph's list of bookmarked nodes to jump to). Only
    what is given changes.

    Arguments:
        ids (list of integer, required)
        bookmark (boolean)
        color (array or null)
        hide_input (boolean)
        hide_mask (boolean)
        show_file (boolean)
        thumbnail (boolean)
    """
    return _call("node_style", _args({"ids": ids, "bookmark": bookmark, "color": color, "hide_input": hide_input, "hide_mask": hide_mask, "show_file": show_file, "thumbnail": thumbnail}))


def add_backdrop(ids, *, color=None, title=None):
    """A backdrop (Shift+B): a translucent frame behind the nodes `ids`, titled `title` (default
    Backdrop), with a margin; moving it in the graph carries along what it contains. `color` [r, g,
    b] 0-255.

    Arguments:
        ids (list of integer, required)
        color (list of integer (3 items))
        title (string)
    """
    return _call("add_backdrop", _args({"ids": ids, "color": color, "title": title}))


def save_scene(*, mode=None, path=None):
    """Save the scene as in the File menu. `save` (the default) writes to the open file, whatever its
    ending. An untitled scene needs `path`. `save_as` writes to `path` and opens it; a new file ends
    in .gcomp. `new_version` saves the scene as its next version beside it (shot_v001.gcomp ->
    shot_v002.gcomp), never over an existing file. Only in Gear Comp's window.

    Arguments:
        mode (one of: save, save_as, new_version)
        path (string)
    """
    return _call("save_scene", _args({"mode": mode, "path": path}))


def new_scene():
    """A new empty scene, as File > New: in a new tab when the open scene has a file or changes (the
    user's setting), otherwise in its place; if it would replace a scene with unsaved changes, the
    user is asked whether to save them first and may cancel. Only in Gear Comp's window.
    """
    return _call("new_scene", _args({}))


def scene_tabs(*, action=None, scene=None):
    """The scenes open in Gear Comp's window, one tab each: `list` (the default: index, name, file,
    unsaved changes, which one is shown), `switch` to the scene `scene` (its index or name from the
    list, its file name or path), `new` (a new tab with an empty scene), `close` the scene `scene`
    (default: the one shown; with unsaved changes the user is asked whether to save them and may
    cancel). The other tools act on the scene shown; from outside Gear Comp (--call, MCP) their
    `scene` argument names another open scene instead. Only in Gear Comp's window.

    Arguments:
        action (one of: list, switch, new, close)
        scene (string or integer)
    """
    return _call("scene_tabs", _args({"action": action, "scene": scene}))


def history(action, *, steps=None):
    """The user's undo history, as Ctrl+Z / Ctrl+Shift+Z: `undo` or `redo` `steps` steps (default 1);
    `status` only tells how many steps each way. Every change, the user's and the agents', is a
    step. Only in Gear Comp's window.

    Arguments:
        action (one of: undo, redo, status, required)
        steps (integer)
    """
    return _call("history", _args({"action": action, "steps": steps}))


def render(action, *, background=None, id=None, job=None):
    """Render Write nodes, as the Render menu: `start` renders the Write `id` in the window (the
    interface waits; Esc cancels) or, with `background`, in its own process (the interface stays
    free; `id` omitted renders every Write); `status` tells whether a render runs in the window and
    lists the background renders (state, frames, output); `cancel` stops the background render `job`
    (from status). An agent's `start` replaces no existing file: if a Write's output files exist (a
    Write with Skip existing is never refused), it is refused, naming the Write, its folder and the
    number of files; ask the user to start the render themselves (Render menu, F7) or point the
    Write to a new name. Only in Gear Comp's window.

    Arguments:
        action (one of: start, status, cancel, required)
        background (boolean)
        id (integer): node id
        job (integer)
    """
    return _call("render", _args({"action": action, "background": background, "id": id, "job": job}))


def farm_submit(queue, *, args=None, device=None, frames=None, min_free_mb=None, outputs=None):
    """Send the saved scene to a render queue: a folder on shared storage that render machines watch
    (`gear-comp --worker <folder>` runs on each). Writes one job file in `queue`/todo/; a worker
    with a free graphics card takes it, renders it and keeps its status up to date (farm_status).
    The scene's file is rendered as saved, so save it first (save_scene); its path is written as it
    is, a drive letter turned into its network path when Settings > Paths maps it: a scene on a
    mapped drive needs a network path (//server/share/…), since the render machine may not have the
    drive. `outputs`: Write node names (default: every enabled Write); `frames`: a frame list as
    gear-comp takes it (1001-1100, 1001-1100x2, 1001,1005; default: each Write's own range);
    `device`: "auto" (the first card with `min_free_mb` free, default the render's tile pool, 8000
    MB) or a card index from the workers' list; `args`: extra gear-comp flags, only --views, --step,
    --chunk, --strict, --no-strict, --skip-existing, --frame-timeout, --ocio and --pool (flags that
    run code or reach another machine are refused). Returns the job's id.

    Arguments:
        queue (string, required): the queue's folder (a network path)
        args (list of string)
        device (string or integer)
        frames (string)
        min_free_mb (integer)
        outputs (list of string)
    """
    return _call("farm_submit", _args({"queue": queue, "args": args, "device": device, "frames": frames, "min_free_mb": min_free_mb, "outputs": outputs}))


def farm_status(queue, *, id=None):
    """A render queue's jobs and workers (see farm_submit): with `id`, that job (folder todo / running
    / done / failed, the machine running it, the job and its status: state queued / running / done /
    failed / cancelled, frames_done, frames_total, current_frame, outputs written, error); without,
    every job of the queue. `workers`: each render machine's cards (index, name, total and free
    memory in MB, the job on it) and the seconds since it last wrote (more than a minute: it is
    probably stopped).

    Arguments:
        queue (string, required)
        id (string)
    """
    return _call("farm_status", _args({"queue": queue, "id": id}))


def kernel_check(source):
    """Check a Kernel node's WGSL code without the GPU and without changing the scene (about a
    millisecond): ok, the image inputs, settings and probes its annotations declare (// @input A, B;
    // @param name: f32 = 0.5 [0, 1]; // @probe name = C at (x, y)), whether it reads G.frame,
    errors [{line, col, message, snippet}] with the lines of `source` (snippet: the line and a caret
    under the place), and warnings in the same form for code that runs but probably not as meant (an
    input read at a position that does not depend on p: use a probe). The whole kernel language (fn
    kernel(p: vec2<i32>) -> vec4<f32>, A(p), P.name, G.x…) is in node_details' help of a Kernel
    node.

    Arguments:
        source (string, required): the kernel's WGSL code
    """
    return _call("kernel_check", _args({"source": source}))


def kernel_test(source, *, compare=None, frame=None, inputs=None, size=None, values=None):
    """Compile a Kernel's code on the graphics card and run it once, without changing the scene or its
    undo history: on synthetic images ("ramp": u, v, 1 − u; "noise"; "checker": 32-pixel squares of
    0.1 / 0.9; "solid:r,g,b,a") of `size` (default [256, 256]), or on nodes of the scene (ids; the
    result then has the first one's size, measured at a level at most 1024 wide). `inputs` lists A,
    B, C, D in order (default: A ramp, B noise, C checker, D solid:0.18,0.18,0.18,1). Returns ok,
    errors as kernel_check (and the graphics driver's), the result's statistics (per channel mean,
    min, max, percentiles; nan and inf counts), compile and run times, and with `compare` (a node
    id) its difference to that node (mean and max absolute difference per channel). `values`:
    settings by name (a number or a list), their defaults otherwise; `frame`: the frame (G.frame).

    Arguments:
        source (string, required)
        compare (integer)
        frame (integer)
        inputs (list of integer or string)
        size (list of integer (2 items))
        values (object)
    """
    return _call("kernel_test", _args({"source": source, "compare": compare, "frame": frame, "inputs": inputs, "size": size, "values": values}))


def run_workflow(id):
    """Start the run of an Add-on Task node: its input frames over its range are exported, handed to
    the add-on whose task it runs, and the result frames come back into the cache; the node then
    serves them instead of passing its input through. Returns at once (the window serves the run);
    follow it with workflow_status. Refused when the node has no task, when an input it needs is not
    connected, or when its add-on is not installed. A run already going on for this node is
    replaced.

    Arguments:
        id (integer, required): node id
    """
    return _call("run_workflow", _args({"id": id}))


def workflow_status(*, id=None):
    """Add-on Task runs: with `id`, that node's run (under way, or the last one finished: state,
    progress 0..1, label, eta_s, error) and whether its result is on disk; without, every run under
    way and the session's log.

    Arguments:
        id (integer)
    """
    return _call("workflow_status", _args({"id": id}))


def collect_workflow_result(id):
    """Copy an Add-on Task node's result (its frames and job.json) out of the cache into a folder
    beside the saved scene, task_results/<node>_<key>/, and add a Read of that copy beside the node,
    at the node's range. The Read names the folder relative to the scene, so the scene opens the
    frames offline, with the cache emptied, and after the project folder moves or is copied
    elsewhere. Each variant gets its own folder (another setting or seed, or another run of a seed
    left at -1): collecting it leaves the ones collected before untouched, and collecting the same
    result again changes nothing. Refused when the result is not in the cache (run_workflow first)
    or the scene was never saved (save_scene first). Returns {read: the Read's id, folder, path: the
    Read's path, frames}.

    Arguments:
        id (integer, required)
    """
    return _call("collect_workflow_result", _args({"id": id}))


def matte_add_object(id):
    """Add an object to a Matte node (the node's matte is the union of its objects', each followed by
    the model on its own). Returns its id, for matte_click and matte_track. matte_click makes the
    first object itself when the node has none.

    Arguments:
        id (integer, required): node id
    """
    return _call("matte_add_object", _args({"id": id}))


def matte_click(id, frame, x, y, *, object=None, positive=None):
    """Click on a Matte node's object at frame `frame`, as in the viewer: `x`, `y` in full-resolution
    pixels of the node's input, y DOWN (0 at the top, as pick_pixel and image_stats; the node stores
    y up), `positive` true (default: this is the object) or false (this is not it, e.g. a part to
    leave out). `object`: an object id (matte_add_object); default the node's last object, made when
    the node has none. The frame becomes a key frame of the object. In Gear Comp's window its matte
    is computed at once (follow it with matte_status); without a window matte_track computes it.
    Returns the object and its clicks on that frame (y down).

    Arguments:
        id (integer, required): node id
        frame (integer, required)
        x (number, required)
        y (number, required)
        object (integer)
        positive (boolean)
    """
    return _call("matte_click", _args({"id": id, "frame": frame, "x": x, "y": y, "object": object, "positive": positive}))


def matte_clear(id, *, frame=None, object=None):
    """Remove clicks of a Matte node, with the mattes that came from them: `object` and `frame`: that
    object's clicks on that frame; `frame` alone: every object's clicks on that frame; `object`
    alone: the object, its clicks and its mattes; neither: every object, click and matte.

    Arguments:
        id (integer, required): node id
        frame (integer)
        object (integer)
    """
    return _call("matte_clear", _args({"id": id, "frame": frame, "object": object}))


def matte_track(id, *, direction=None, first=None, from_=None, last=None, object=None):
    """Follow a Matte node's objects through the shot with the segmentation model on this computer, as
    the panel's Track buttons: `direction` forward (from the frame after `from` to `last`), backward
    (from the frame before `from` to `first`), all (the default: the whole shot, from the first key
    frame forward, then backward) or keys (only the clicked frames). Key frames whose clicks the
    model does not have yet are computed first. `object`: only that object (default: every object
    with clicks); `from`: default the current frame; `first` / `last`: the shot (default: the frames
    of what the node reads). Each frame's matte goes to the object's .gcmatte file beside the scene
    (in the data folder for a scene never saved), which the node and the renders read. Without a
    window it blocks until the run ends and returns the key frames computed, frames_followed, the
    frames, the files, the doubtful frames (where the model is unsure: check them first) and the
    seconds. In Gear Comp's window it returns at once (the window runs it, the viewer showing each
    frame); follow it with matte_status. The model sees the frames through the viewer's view as the
    window does: without a window, the OCIO config's default display and view when it is an ACES
    view (else plain sRGB), so a viewer set to another view in the window can give slightly
    different mattes. Refused when the model is not installed (it is never downloaded here).

    Arguments:
        id (integer, required): node id
        direction (one of: forward, backward, all, keys)
        first (integer)
        from_ (integer)
        last (integer)
        object (integer)
    """
    return _call("matte_track", _args({"id": id, "direction": direction, "first": first, "from": from_, "last": last, "object": object}))


def matte_status():
    """The Matte tracking: in Gear Comp's window whether a run goes on (node, frames done, progress
    0..1) and the panel's last message (error true when it failed); without a window nothing runs
    between calls, and `last` is the report of the last matte_track.
    """
    return _call("matte_status", _args({}))


def script_editor(*, code=None, mode=None):
    """Read or write the code in the Script Editor (Scripts > Script Editor), for the user to read,
    change and run themselves. Without `code`: returns the editor's code, its file (null: unsaved),
    lines, error_line (the line its last run failed at), running, and `output`, the last lines of
    the editor's output ({kind: code | stdout | stderr | value | error | info | warn, text}), to see
    what the user's run printed or why it failed, and `history`, the last scripts run from the
    editor, newest first ({code, file}; the user browses them with Ctrl+[ / Ctrl+]). With `code`:
    puts it in the editor and shows the editor, never runs it. `mode`: replace (default: the code
    becomes an unsaved script; the user's previous code stays one click away, “Restore previous
    code”) or append (added at the end, the file kept). Use it when the user asks for a script to
    try or keep; to run code yourself use run_python. Does not change the scene. Only in Gear Comp's
    window.

    Arguments:
        code (string)
        mode (one of: replace, append)
    """
    return _call("script_editor", _args({"code": code, "mode": mode}))


def scripting_reference(*, topic=None):
    """The Python scripting reference: calling the tools from Python (gear_comp.tools.<tool>,
    gear_comp.Scene / Node), pixels as numpy arrays (gear_comp.pixels, gear_comp.show), Scripts menu
    entries, panels and events (gear_comp.menu, gear_comp.panel, gear_comp.on), startup scripts and
    render-farm hooks. `topic`: overview (default), scene, pixels, ui, host, tools (every tool as a
    Python signature) or all. Read-only.

    Arguments:
        topic (string)
    """
    return _call("scripting_reference", _args({"topic": topic}))


def addon_commands():
    """The commands the installed add-ons offer (start a server, free the graphics card, step to the
    next cut…): {addons: [{id, name, commands: [{name, summary, schema (its arguments), changes
    (true: it writes files or changes the scene)}]}]}. Nothing is started by asking. An add-on whose
    commands cannot be read has an “error”.
    """
    return _call("addon_commands", _args({}))


def addon_command(addon, command, arguments):
    """Run a command of an add-on (addon_commands lists them) and return its answer, with `session`,
    how often its program was started (see panel). Its program starts if it was not running, and no
    panel of it needs to be open; the window stays usable meanwhile. An error starts with its code
    (bad_argument, unknown_command, timeout…). Not in a batch.

    Arguments:
        addon (string, required)
        command (string, required)
        arguments (object, required)
    """
    return _call("addon_command", _args({"addon": addon, "command": command, "arguments": arguments}))


def panel(key, *, open=None):
    """Open the panel of an add-on in Gear Comp's window, or close it with `open` false (default true):
    `key` names it, "<add-on>/<panel>" (an unknown key is answered with this session's panels).
    Returns what list_ui says of the add-ons: `panels`, the keys of the panels open now, and
    `addons`, [{id, session}], how often each add-on's program was started: when it differs from the
    last time, the program was started again and lost what it held. Only in Gear Comp's window.

    Arguments:
        key (string, required)
        open (boolean)
    """
    return _call("panel", _args({"key": key, "open": open}))


def checkpoint(*, label=None):
    """Remember the graph as it is now (nodes, settings, connections, animation, like an undo step) to
    come back to it with revert: try a change, measure it, revert if it is worse. Kept in memory for
    this session only, not in the scene file: the last 50 (the oldest are dropped). Returns its id,
    label and node count.

    Arguments:
        label (string)
    """
    return _call("checkpoint", _args({"label": label}))


def revert(id):
    """Put the graph back exactly as it was at a checkpoint (id from checkpoint or list_checkpoints):
    nodes, settings, connections, animation. The current frame stays and the Reads open their files
    again. The checkpoint is kept (revert to it again later). In Gear Comp's window it is one undo
    step. Refused for a checkpoint of another scene.

    Arguments:
        id (integer, required)
    """
    return _call("revert", _args({"id": id}))


def list_checkpoints():
    """The checkpoints kept, oldest first: id, label, node count, frame, scene, seconds since, and
    whether it belongs to the open scene.
    """
    return _call("list_checkpoints", _args({}))


def batch(calls, *, stop_on_error=None):
    """Run several tools in one call, in order: `calls` = [{"tool": name, "args": {…}}] (at most 1000),
    each one exactly as if called alone (same checks and permissions; the window-only tools work in
    Gear Comp's window). With stop_on_error (default true) the batch stops at the first failure; the
    calls before it stay done (take a checkpoint first to undo them all with revert). Returns
    `results`: one {ok: true, result} or {ok: false, error} per call run, in order, `ran`, `failed`,
    and `stopped_at` (index of the failed call) when it stopped. In Gear Comp's window the whole
    batch is one undo step. Use it for many small edits (a hundred set_params: one round trip). A
    batch cannot contain another batch.

    Arguments:
        calls (list of object, required)
        stop_on_error (boolean)
    """
    return _call("batch", _args({"calls": calls, "stop_on_error": stop_on_error}))


def export_pixels(id, *, force=None, frame=None, layer=None, level=None, overwrite=None, path=None, rect=None):
    """Write a node's pixels to a NumPy .npy file for a script to analyse (numpy.load): float32, shape
    (height, width, channels), C order, top image row first, scene-linear ACEScg values. `layer`:
    rgba (default, 4 channels) or a layer name from node_details (its channels, 1 to 4); `rect`:
    [x0, y0, x1, y1] in full-resolution pixels, y down, x1 and y1 excluded, as in image_stats
    (default: the whole image); `level`: 0 full resolution (default), 1 half, 2 quarter… (the rect
    is still in full-resolution pixels); `frame`: computed at that frame (the current frame stays);
    `path`: the file to write, ending in .npy (default: a new file in exchange/ of Gear Comp's cache
    folder); an existing file is refused unless `overwrite`: true, and is then replaced whole
    (written next to it, then renamed). Refused above 8192 × 8192 × 4 values unless `force`: true.
    Returns path, width, height, channels, dtype ("float32"), shape, channel_names, the rect read
    (full-resolution pixels) and the frame.

    Arguments:
        id (integer, required): node id
        force (boolean)
        frame (integer)
        layer (string)
        level (integer)
        overwrite (boolean)
        path (string)
        rect (list of number (4 items))
    """
    return _call("export_pixels", _args({"id": id, "force": force, "frame": frame, "layer": layer, "level": level, "overwrite": overwrite, "path": path, "rect": rect}))


def import_pixels(path, *, name=None, x=None, y=None):
    """Bring an image from a NumPy .npy file (numpy.save) into the scene as a new Read node: float32 or
    float16, shape (height, width), (height, width, 1), (height, width, 3) or (height, width, 4), C
    order, top image row first, scene-linear ACEScg values. At most 8192 × 8192 pixels (2^26). One
    channel gives r = g = b = a (a matte for a mask input); three get an alpha of 1. The pixels are
    written to an EXR in exchange/ of Gear Comp's cache folder (half from float16, float from
    float32), which the Read opens. `name`: the node's name (default Import); `x`, `y`: its place in
    the graph (default: right of the graph). Returns the node's id and name, width, height, channels
    and the EXR's path.

    Arguments:
        path (string, required)
        name (string)
        x (number)
        y (number)
    """
    return _call("import_pixels", _args({"path": path, "name": name, "x": x, "y": y}))
