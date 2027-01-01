# Add-ons

This page describes the add-on format shared by the Gear applications. It is for two readers:
people who make an add-on, and developers of an application that hosts add-ons.

Gear Comp, Gear View and Gear Shape read version 1 of the format through `gear-addon`. This copy goes with
the crate in Gear Comp's repository. The command-line tool `gear-addon` that it names is not in this
repository: here, `pack` is the example `pack_addon` (see [BUILDING.md](../../../BUILDING.md)), and an install
is made from Gear Comp's *Add-ons > Manage add-ons…*.

## Names and places

| What | Rule | Example |
|---|---|---|
| Id | `<publisher>.<name>` with exactly one dot | `acme.film-tools` |
| Publisher | The GitHub account or organization holding the source, in lowercase. Put a letter in front if it starts with a digit. | `acme` |
| Name | Say what it does in one to three words joined by `-`. Leave out “gear”, “addon”, the kind and the version. Use an application's name only for its own subject. | `film-tools` |
| Name shown | The same words written normally. Only Gear Productions may include “Gear”. | Film Tools |
| Repository, crate and program | `gear-addon-<name>`, the same for all three. `addon.toml` is at the root of the repository. | `gear-addon-film-tools` |
| Add-on that is part of one application | In that application's repository under `addons/<name>/`, so that both change together. The crate and program keep the name above. | `gear-cut/addons/cut` |
| GitHub topic | Put `gear-addon` on every such repository so people can find them together. | |
| Release tag | `v` and the version. In an application's repository, `<name>-v` and the version. | `v1.2.0`, `cut-v1.2.0` |
| Package | Keep the name `gear-addon pack` gives it. | `acme.film-tools-1.2.0.gearaddon` |

`gear.` belongs to Gear Productions. `example.` is for samples and is never published.
Gear Productions uses plain `gear-…` for applications and shared libraries. An add-on repository
starts with `gear-addon-`. One add-on, one repository. Only the index says whether an add-on is official.

## What an add-on is

An add-on is a folder. At its root is a file named `addon.toml`, the manifest. The manifest says
what the add-on is, who publishes it, and what it gives to which application.

An add-on can give several things at once: a library that reads file formats, a folder of
presets, a program that runs an AI model. Each of these is one `[[provides]]` entry in the
manifest. An application takes the entries meant for it and ignores the others. So one add-on can
serve several Gear applications, and one install serves them all.

An add-on travels as one file with the extension `.gearaddon`: a package. Installing an add-on
means unpacking its package in a folder that all Gear applications look in.

Every add-on is delivered as it is, without warranty of any kind. This is true of Gear's own
add-ons as much as of anyone else's. Applications say so where they list add-ons.

## Add-ons that are only files

Export presets, node groups, sampling presets and saved projects can ship without a program.
Each application lists the slots it reads and the file formats it accepts. Name a data slot
`<app>.<what>`, for example `gear-texture.export`. Set `apps` to the intended application.

The slot and file contents here are illustrative. Start with this `addon.toml` in a folder named
`data-only`.

```toml
manifest = 1

[addon]
id = "example.game-maps"
name = "Game Maps"
category = "presets"
version = "1.0.0"
publisher = "Example"
license = "MIT"

[[provides]]
kind = "data"
apps = ["gear-texture"]
slot = "gear-texture.export"
path = "exports"
```

Beside the manifest, make an `exports` folder. Save `{"name":"Color","map":"base-color"}` as
`color.gtexport` and `{"name":"Normal","map":"normal"}` as `normal.gtexport` in it.
Both `pack` and `verify` reject a missing or empty data folder. A preset made of several files can have a
subfolder of its own: `data_files` below lists only the files directly in the folder, and an application that
reads subfolders takes the folder's path from `Scan::provided`.
With the command-line tool:

```
gear-addon pack data-only -o .
gear-addon verify example.game-maps-1.0.0.gearaddon
gear-addon install example.game-maps-1.0.0.gearaddon
gear-addon list
```

`pack` prints the package's sha256 and size. You need both to publish the add-on in an index.

While you work on an add-on you do not need to pack it. Set the variable `GEAR_ADDONS` to your
add-on's folder, or to a folder that holds several, and the applications find it there.

An application asks its [scan](#for-application-developers) for one slot at a time.

```rust
let exports = scan.data_files(&app, "gear-texture.export", &["gtexport"]);
```

`exports.files` is sorted by add-on id and file stem. Each file has an `addon_id`, `addon_name`,
`path` and an `id` such as `example.game-maps/color`. Use a different stem for each file in the
same add-on and slot. The first path in sort order wins a tie. `exports.problems` names any
duplicates, links or unreadable paths. The application reads each file with its usual reader,
shows the source as read-only and saves edits separately.

## The manifest

The first line is `manifest = 1`, the version of the format. An application that meets a higher
number refuses the add-on and says that the application is too old for it.

A key the format does not define is ignored, with a warning that `gear-addon verify` and
`gear-addon list` print. This lets a later version of the format add keys without breaking older
applications.

### `[addon]`

| Key | Needed | Meaning |
|---|---|---|
| `id` | yes | [Publisher and name](#names-and-places), 3 to 64 characters in all. Use lowercase letters and digits, with single hyphens only between them. The publisher starts with a letter. The id never changes once published. |
| `name` | yes | The name shown to users. |
| `category` | yes | One [category](#categories) for the whole add-on. |
| `version` | yes | `major.minor.patch`, with an optional pre-release part: `1.2.0`, `1.2.0-beta.1`. A pre-release comes before its release. No `+build` part. |
| `publisher` | yes | Who publishes the add-on. |
| `description` | no | One line. |
| `license` | yes | An SPDX expression (`MIT`, `Apache-2.0`), or `Proprietary`. |
| `source` | no | The `https://` address of the source code. Empty or absent means the add-on is **binary only**: nobody outside its publisher can read what it does. Applications show this to users. |
| `homepage` | no | An `https://` address. |

### Categories

| Key | What the add-on does |
|---|---|
| `formats` | Reads or writes a file format. |
| `image` | Changes or measures pictures with nodes, effects, colour, tracking or mattes. |
| `scene` | Works with models, materials, worlds, simulation or lights. |
| `diffusion` | Generates or edits pictures with trained networks. |
| `review` | Looks at, compares or follows an edit. |
| `pipeline` | Connects to other tools such as production trackers, farms or storage. |
| `presets` | Supplies data only, such as looks, templates or workflows. |

`pack`, `verify` and `index check` require one of these keys. An older application keeps an
installed add-on with an unfamiliar category, shows it under **Other** and gives a warning.

### `[requires]`

Optional. Each line names an application and the lowest version of it the add-on works with:

```toml
[requires]
gear-comp = "0.3.0"
```

An application older than that finds the add-on, shows why it cannot use it, and takes nothing
from it. An application that is not named is not restricted. Note that `0.3.0-beta.6` is older
than `0.3.0`.

### `[[provides]]`

One entry per thing the add-on gives.

| Key | Meaning |
|---|---|
| `kind` | What it is. See [Kinds](#kinds). |
| `apps` | The ids of the applications this entry is for: `["gear-comp", "gear-view"]`. Absent or empty: every application that hosts the kind. |
| `slot` | The named place of the application that this entry fills, such as `tracker.guide` or `gear-texture.export`. The application defines the names. |
| `path` | A file or folder of the add-on that is the same on every system: a data folder, a scripts folder, an OpenFX bundle. |
| `[provides.files]` | For what differs per system, a library or a program: one path per platform. Use this or `path`, never both. |
| `[[provides.fetch]]` | Files the add-on needs but does not ship. See [Files fetched at first use](#files-fetched-at-first-use). |
| `[[provides.node]]`, `[[provides.panel]]` | A program's nodes and panels. The messages are the types of `gear-addon-live`, in `src/wire.rs`. |
| `[[provides.command]]` | A program's commands, read without starting it. See [Kinds](#kinds). |
| `[provides.jobs]` | A program that runs [jobs](../../gear-addon-live/docs/JOBS.md). |

Every path is relative to the add-on's folder, is written with `/`, and stays inside the folder:
no `..`, no drive letter, no leading `/`. It must also be a valid name on Windows, Linux and
macOS alike, so that one package unpacks everywhere. This rules out the characters
`: * ? " < > |`, names that end with a dot or a space, and the Windows device names (`nul`,
`con`, `com1`...).

The platforms are:

| Key | System |
|---|---|
| `windows-x86_64` | Windows, Intel or AMD 64-bit |
| `linux-x86_64` | Linux, Intel or AMD 64-bit |
| `linux-aarch64` | Linux, ARM 64-bit |
| `macos-aarch64` | macOS, Apple silicon |
| `macos-x86_64` | macOS, Intel |

A platform that is not in this list is ignored, with a warning.

## Kinds

| Kind | What the entry points to | Needs | Hosted by |
|---|---|---|---|
| `format` | A library that reads file formats through the Gear format plugin interface. The same library serves every application that has the interface. | `files` | Gear View and Gear Comp have the interface |
| `ofx` | An OpenFX bundle (the `.ofx.bundle` folder). | `path` | Gear Comp has an OpenFX host |
| `helper` | A program that runs in its own process. See [Helper programs](#helper-programs). | `files`, `slot` | Gear Comp (`matte.model`, `crypto.model`, `edges.model`, `tracker.guide`) |
| `program` | A program that computes nodes, draws panels, answers commands or runs [jobs](../../gear-addon-live/docs/JOBS.md). | `files`, and `node`, `panel`, `command` or `jobs` | Gear Comp and Gear View |
| `scripts` | A folder of scripts. | `path` | Gear Comp |
| `data` | A [folder of files](#add-ons-that-are-only-files) for a named slot. | `path`, `slot` | Gear Comp (`gear-comp.toolset`, `gear-comp.gizmo`), Gear Texture (`gear-texture.export`) |
| `models` | Model files fetched at first use. | `fetch`, `slot` | No application yet |

A kind that is not in this table is kept and ignored. An add-on made for a newer application
still installs, and older applications skip the entries they do not know.

A program may provide commands alone. Each `[[provides.command]]` has the following keys.

| Key | Meaning |
|---|---|
| `id` | Required. A name unique among the entry's commands, with the same rules as a node id. |
| `name` | Optional, at most 60 characters. A short label such as `Start server`. An application may show named commands in its menus, and asks the person for the settings first. A command without a name is for agents and scripts. A command with a `schema` cannot have a name. |
| `summary` | Required. One line saying what the command does. |
| `changes` | Set to `true` if it writes files or changes the application's document. Defaults to `false`. |
| `[[provides.command.setting]]` | One argument per setting, with the same keys and kinds as nodes and [jobs](../../gear-addon-live/docs/JOBS.md#a-task). An argument is required unless you give a `default` or set `optional = true`. Use only one. Omitted optional arguments stay absent. |
| `schema` | A relative path to a JSON Schema file in place of settings. Pack and verify check that it exists and is JSON. The program checks the object's contents. |

Here is the manifest of an add-on with a format library for three systems:

```toml
manifest = 1

[addon]
id = "example.format"
category = "formats"
name = "Example format"
version = "0.1.0"
publisher = "Example"
license = "Proprietary"

[[provides]]
kind = "format"
apps = ["gear-comp", "gear-view"]
[provides.files]
windows-x86_64 = "bin/example_format.dll"
linux-x86_64 = "bin/libexample_format.so"
macos-aarch64 = "bin/libexample_format.dylib"
```

## Where add-ons are found

An application looks in three places, in this order:

1. **Development folders.** Each folder listed in the variable `GEAR_ADDONS` (a list of paths,
   as `PATH` is). A folder that holds an `addon.toml` itself is one add-on.
2. **Beside the program.** A folder named `addons` next to the application's executable. This is
   for add-ons that ship with the application.
3. **The per-user folder**, shared by all Gear applications. Installs go here.
   - Windows: `%LOCALAPPDATA%\Gear\addons`
   - macOS: `~/Library/Application Support/Gear/addons`
   - Linux: `$XDG_DATA_HOME/gear/addons`, or `~/.local/share/gear/addons`

In each place, an add-on is a folder that holds `addon.toml`, one or two levels down. An
installed add-on is at `<id>/<version>/`. Folders whose name starts with a dot are not looked in.

When the same id is found more than once, one copy is used:

- a version the application can use comes before one that needs a newer application;
- then the highest version wins;
- then the earlier place wins.

Several versions of an add-on can sit side by side in the per-user folder. This is needed on
Windows, where a library in use cannot be replaced: the new version is installed beside the old
one, and applications pick it up when they next start. An application clears old versions when it
starts (`prune`). An old version is kept when the new one asks more of another application than
the old one did, because that other application may still need it.

A user can switch an add-on off. The list of switched-off ids is the file `state.toml` in the
per-user folder, so the choice holds for every Gear application.

A folder with an `addon.toml` that cannot be read is skipped. The application keeps the reason
and shows it; one broken add-on never stops the others.

## Where an add-on came from

An application knows, for each add-on, how it got there. It shows this to the user as the level
of trust.

| Origin | Meaning |
|---|---|
| Development | From a folder of `GEAR_ADDONS`. |
| Shipped | From the `addons` folder beside the program. |
| From a file | Installed from a package file the user chose. The file's name and sha256 are recorded. |
| From the index | Installed from the index of published add-ons, which fixed the package's sha256. The index may mark the add-on as official: the index owner's own. |
| Unknown | In the per-user folder with no record: copied there by hand. |

The record is a small file, `.origin.toml`, written in the add-on's folder at install time. A
package cannot contain it.

Two things are shown next to the origin:

- **Binary only**, when the manifest names no source code.
- The as-is statement: every add-on is delivered as it is, without warranty.

A format library and a helper program are code that runs with the user's rights. Installing an
add-on is as serious as installing a program. Nothing in this format makes an unknown add-on
safe to run.

## Packages

A package is a gzip-compressed tar archive with the extension `.gearaddon`. Its name is
`<id>-<version>.gearaddon`, or `<id>-<version>-<platform>.gearaddon` when it holds the files of
one platform only. `addon.toml` is at the root of the archive.

`gear-addon pack <folder>` writes it. The same folder always gives the same bytes, with the same
version of the tool: entries are sorted, and times, owners and permissions are not stored. So
anyone can pack an add-on's sources again and compare the sha256 with the published one.

`pack` leaves out `.git`, `.DS_Store` and `Thumbs.db`. It refuses links, and names that would
not unpack on every system.

A manifest may name libraries for several platforms while the folder holds only some of them. A
package is valid when it holds every file of at least one platform, and everything named by a
`path`.

When a package is read, by `gear-addon verify` or at install time, these are refused:

- a path that is absolute, holds `..`, or is not a valid name on every system;
- links of any kind, devices and other special entries;
- the same path twice, also when only upper and lower case differ;
- a second `addon.toml` anywhere, and an `.origin.toml` at the root;
- more than 20,000 entries, or more than 8 GiB once unpacked (an application can lower both);
- contents that do not match the checksum written at packing (a file damaged on the way or
  changed afterwards), or more than 1 MiB of data after the archive;
- a manifest that breaks a rule, or names files that are not in the package.

An install unpacks into a temporary folder first, checks everything, and only then moves the
folder into place. If any step fails, nothing is left behind and what was installed before is
untouched.

## Files fetched at first use

Model weights are often large and have their own licence. An add-on does not ship them. It lists
them, and the application fetches them when they are first needed:

```toml
[[provides]]
kind = "models"
slot = "matte.model"
[[provides.fetch]]
name = "encoder.onnx"
url = "https://example.org/models/encoder.onnx"
sha256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
size = 123456789
license = "Apache-2.0"
```

| Key | Needed | Meaning |
|---|---|---|
| `name` | yes | The file's name once fetched. A relative path. |
| `url` | yes | An `https://` address. |
| `sha256` | yes | 64 hexadecimal digits. |
| `size` | yes | The size in bytes. |
| `license` | no | The licence of the file itself. |

A `helper` entry can list files to fetch in the same way.

A fetched file is checked against its size and sha256 before it is used. It is kept in the
per-user folder under `.fetched/<id>/`, outside the add-on's own folder, so a new version of the
add-on does not fetch it again.

## Helper programs

A helper is a program that an add-on ships and that an application runs in a separate process.
It is the way to give an application an AI model, or anything else that is heavy or may crash.
When a helper crashes or hangs, the application reports an error and goes on.

A helper can be written in any language. Rust helpers use `gear_addon::helper::serve`, which
does everything below; `crates/adam-ai-helper` in this repository is a complete one.

### The exchange

The application starts the program named in the manifest, in the folder the program is in. They
exchange lines of text. Each line is one JSON document, in UTF-8, ended by a line feed.

The application writes calls on the helper's standard input:

```json
{"id":1,"method":"scale","params":{"factor":2}}
```

The helper answers each call on its standard output, with the same `id`:

```json
{"id":1,"result":{"done":true}}
{"id":1,"error":"factor must be above 0"}
```

While it works on a call, the helper may write events. An event has no `id`:

```json
{"event":"progress","params":{"done":40,"of":100}}
```

Rules:

- One call at a time. The application waits for the answer before it sends the next call.
- The helper's standard output carries answers and events, and nothing else. Whatever the helper
  wants to log goes on its standard error. The application keeps the end of it for error reports.
- A line that is not an answer or an event is an error: the application stops the helper. A
  library that prints on the standard output will cause this. Redirect it.
- The application sets a time limit on each call: the longest the helper may stay silent. Each
  event starts the limit again. When it passes, the application stops the helper.
- When the application has finished, it closes the helper's standard input. The helper then
  ends. A helper that has not ended after two seconds is stopped.
- After a crash, a time limit or a broken line, the application may start the helper again.

### The first call

The first call is always `hello`:

```json
{"id":0,"method":"hello","params":{"protocol":1,"app":"gear-comp","session":"C:\\Users\\me\\AppData\\Local\\Temp\\session-12"}}
```

| Param | Meaning |
|---|---|
| `protocol` | The version of this exchange. It is 1. |
| `app` | The id of the application. |
| `session` | A folder the application made for this helper. See below. |

The helper answers with who it is:

```json
{"id":0,"result":{"protocol":1,"name":"example","version":"0.1.0","slots":["example.echo"]}}
```

`slots` lists the slots of the application the helper serves. The methods of each slot are
defined by the application that has the slot, not by this format.

### Large data

Pictures and other large data never go through the pipe. Both sides write them as files in the
session folder and name them in the JSON:

```json
{"file":"frame.f32","dtype":"f32","shape":[1080,1920,4]}
```

| Key | Meaning |
|---|---|
| `file` | A file name in the session folder. Not a path. |
| `dtype` | The type of one element: `u8`, `i8`, `u16`, `i16`, `f16`, `u32`, `i32`, `f32`, `u64`, `i64` or `f64`. |
| `shape` | The number of elements along each axis. |

The file holds the elements and nothing else: little-endian, the last axis varying fastest. Its
size is exactly the product of the shape times the size of one element; a file of another size
is refused.

The application removes the session folder, and everything in it, when it has finished with the
helper.

## For application developers

An application uses the crate `gear-addon`. The crate knows no application. It finds,
checks and installs; what to do with a library or a folder is the application's own, thin part.

In this repository the crate is `vendor/gear-addon`: add it as a path dependency. For programs, add
`vendor/gear-addon-live` as well, with the `host` feature.

```rust
use gear_addon::{App, Kind, Store};

let app = App::running("gear-comp", env!("CARGO_PKG_VERSION"))?;
let store = Store::open(app.clone());
store.prune();                       // at start, before anything is loaded
let scan = store.scan();             // never fails; scan.skipped has what could not be read

for (addon, library) in scan.provided(&app, &Kind::Format) {
    // library.path exists and is the file for this system: load it
}
for addon in &scan.addons {
    // for the list shown to the user: addon.manifest, addon.origin, addon.binary_only(),
    // addon.enabled, addon.problems
}
```

- `provided` gives only what is meant for this application, on this system, from add-ons that
  are switched on and that the application is new enough for. The paths it gives exist.
- `store.install_file(path)`, `store.remove(id)` and `store.set_enabled(id, on)` are what the
  add-ons window of an application calls.
- Texts shown to users belong to the application, which translates them. The crate gives values
  to match on (`Origin`, `Problem`, the variants of `Error`) and plain English for logs.
- With the feature `registry`: `registry::fetch_index(address)`, `index.available(&app,
  platform)`, `store.install_from_index(...)` and `store.fetch(id, &fetch, progress)`. The crate
  holds no address; the application says where its index is.
- With the feature `helper`: `helper::Helper::start(program, session_dir)`, then `call(method,
  params, timeout)`.

## What is decided, and what is open

Decided, and implemented in the crate:

- The manifest, the kinds, the package rules and the three places, as this page describes them.
- Trust comes from where an add-on was installed from. The index fixes the sha256 of every
  package it lists. There are **no signatures** in version 1.
- Binary-only add-ons are labelled. Every add-on carries the as-is statement.
- Model files are fetched, never packaged.
- Helper programs speak JSON lines and exchange large data through files.

Open:

- Whether add-ons from outside Gear may be binary only in the published index, or only Gear's.
- The methods of each helper slot. They belong to the applications; Gear Comp's are the calls its own
  add-on answers, in `crates/adam-ai-helper`.
- Whether a format library should run in a separate process, as helpers do. Today it is loaded
  into the application, and a crash in it ends the application.
- Whether a signature is added on top of the index's sha256, and whose keys would count.
- Add-ons that need other add-ons. The format has no way to say so today.

Not checked: the crate's tests ran on Windows only. The code for Linux and macOS (folders,
marking a helper as a program) is written and has not been run.
