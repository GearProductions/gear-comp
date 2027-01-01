# Jobs

A job is work of seconds to hours that an add-on does on files: relight a clip, make a mesh from
a picture, write music. An application lists what the add-on can do, starts it, follows it, may
stop it, and finds a folder at the end: whole, or not there.

This page is for the author of an add-on with jobs, for the developer of an application that runs
them, and for whoever runs one from a script. It is an entry of the kind `program`.
[ADDONS.md](../../gear-addon/docs/ADDONS.md) describes add-ons in general.

Nothing in a job says what the program works with: its own code, a local engine, a server. An
application never has to know.

State of this page: the crates do all of it, and Gear Comp's *Add-on Task* node runs jobs. The format can
still change. The command-line tool `gear-addon` that this page names is not in this repository.

## An example

Frame Average averages the frames of a clip over time, and needs no network, no graphics card and no
model. Its manifest says that it has jobs:

```toml
[[provides]]
kind = "program"
[provides.files]
windows-x86_64 = "bin/gear-addon-frame-average.exe"
linux-x86_64 = "bin/gear-addon-frame-average"
[provides.jobs]
name = "Frame Average"
description = "Averages the frames of a clip over time"
```

An application reads this without starting the program. Which tasks there are is asked of the
program, once it is needed: they may depend on a folder, or on what a server has.

| Key of `[provides.jobs]` | Meaning |
|---|---|
| `name` | What the application calls it in a menu. |
| `description` | One line. |
| `imports` | The endings of the files the add-on can make tasks of (`["json"]`). See [Importing a task](#importing-a-task). |

The program, with the crate `gear-addon-live` and its feature `program`:

```rust
use gear_addon_live::program::{Fault, Job, Kind, Media, Port, Program, Stage, Task};
use gear_addon_live::SettingSpec;

fn main() {
    let task = Task::new("average", "Average over time", "1")
        .input(Port::new(Kind::Clip, "clip", "Clip", &["npy", "exr"]))
        .setting(SettingSpec::integer("radius", "Radius", 2, 0, 32))
        .output(Port::new(Kind::Clip, "result", "Result", &["npy", "exr"]));
    Program::new("Frame Average", "0.1.0").task(task, average).run();
}

fn average(job: &Job) -> Result<(), Fault> {
    let clip = job.input("clip")?;
    let result = Media::frames("result.####.npy", clip.first.unwrap(), clip.last.unwrap()).space(&clip.space);
    for (i, (frame, name)) in result.paths().enumerate() {
        job.progress(Stage::Running, i, clip.count(), format!("Averaging frame {frame}"))?;
        // read the frames around it (clip.paths()), write job.out(&name) as job.format("result") says
    }
    job.give("result", result);
    Ok(())
}
```

A picture or a clip a task gives always comes as `exr` too: the task is refused otherwise. The
example writes both, with the crate's `npy` and `exr` (feature `exr`).

`job.progress(...)?` also stops the work when the user cancels. An `Err` is a failure, and so is a
panic. The program does not check its settings, write a record, clean up or name the result: the
other side does.

And from a terminal, with no application open:

```
gear-addon job run example.frame-average average --in clip=plate.####.npy --space acescg --set radius=3 -o averaged
```

Frame Average also takes an optional mask over the same frames. Add
`--in mask=mask.####.npy --space mask=raw`. A first channel of zero keeps the original
pixel, one gives the average, and values in between blend the two.

## A task

What `list` gives for each task:

| Field | Meaning |
|---|---|
| `id` | Its name for programs. Scenes keep it: it does not change. |
| `name`, `description`, `group` | For the user. `group` is its place in a menu. |
| `family`, `variant` | Tasks of one family are ways of doing the same thing (`HDR`, `SDR`). An application may show them as one, with a choice. The first in the list is the usual one. A variant never runs in place of another: when the one asked cannot run, it is unavailable, and the application may offer the other, which is another request with its own key. |
| `hash` | Changes when the task would give another result for the same request. |
| `inputs`, `outputs` | See below. An application offers a task where it has something of an input's kind. |
| `settings` | See below. |
| `unavailable` | Absent when it can run. Otherwise `reason`, `fix`, and `person: true` when the fix is for a person to do in the add-on's panel. |

An unavailable task stays in the list, with its reason: a missing model is not a missing task.

**Inputs and outputs** have an `id`, a `name`, a `hint`, a `kind`, `optional`, and:

- `kind`: `picture`, `clip`, `mask`, `audio`, `mesh` or `text`. A text is in the message itself;
  the others are files.
- `range`: one file per frame. Always so for a clip. A mask may be one picture, or one per frame.
- `formats`: the endings the files may have, the best one first.
- `space`: the colour space the task takes or gives. On an input, empty means any space.
  On a picture or clip output, empty means the space of the first picture or clip input.

**Settings** are those of a node's manifest (`id`, `name`, `hint`, `default`, `min`, `max`,
`slider`, `options`, `hidden`), so an application draws both with the same code. `min` and `max`
are limits: a value beyond them is refused. `slider`, two numbers inside them, is the range a
slider shows, the values most use. The kinds:

| Kind | Value |
|---|---|
| `number`, `integer` | Within `min` and `max`. |
| `toggle` | `true` or `false`. |
| `choice` | The text of one of the `options`, a node's as a job's. A scene keeps the text: one that is no longer an option stays, and is shown as missing. |
| `color` | Four numbers. |
| `text` | A text. |
| `seed` | A whole number from 0, or -1 for a new one at each run. The one drawn is told with the result. |
| `file` | The path of a file that is not an input (a look). `options` are its endings. Empty: none. |
| `boxes` | Parts of the picture, with words: `[{"id", "text", "rect": [top, left, bottom, right]}]`, the sides as fractions of the picture. |

A setting with `hidden: true` is sent like the others and not shown. One with `extra: true` is
offered to the user who asks for more. Its default is what the task does without it. Only a
value that differs from that default after settling is sent, counted in the key and recorded.
For example, an optional model added by the user needs a strength of `0` by default so it
stays unused. A model the task already uses at full strength has a default of `1`.

A setting has one value for the whole job. An application that animates it settles it first.

## Where a job runs

An add-on that can work in several places lists them: **targets**.

| Field | Meaning |
|---|---|
| `id`, `label` | Its name for programs, which scenes keep, and for the user. |
| `backend` | The kind of engine it is. Two targets that may give different pictures for the same request have different ones. |
| `sends_outside` | The inputs leave the studio. |
| `allowed` | For one that sends outside: a person has allowed it on this machine. |
| `unavailable` | As a task's. |

The first in the list is the default. A task that runs on some of them only names them in its own
`targets`, its default first. An add-on that works in one place lists none.

- **A job runs on the target it names, or not at all.** Without a name it takes the default. A
  target that is not on this machine is refused (`unknown_target`), and one that does not answer
  too (`unavailable`), with the fix. No other takes its place, not even for the default.
- **No address goes through here.** A scene and a request hold the name. The add-on's own
  configuration says what the name is on this machine; a machine with no window has that
  configuration too. A target that is known and does not answer stays in the list, unavailable:
  the keys of its results can still be computed.
- **What sends pictures outside is refused until a person allows it**, in the add-on's own panel,
  on this machine. A target with `sends_outside` and without `allowed` cannot run, whatever else
  the program says: a forgotten field refuses. No message, no request and no command can give the
  leave or carry it, only report that it is not there. The program looks again just before each
  job, for a person may have taken it back.

In Rust, `Program::targets(|| vec![...])` gives them, and `job.target()` says which one a job is
for. The example lists a second target, made up, that nobody has allowed.

## A request

```json
{
  "task": "average",
  "hash": "ef6b13ace7dbebfd3ac6e1580986d877",
  "inputs": {
    "clip": { "path": "/shots/a/plate.####.npy", "first": 1001, "last": 1040, "rate": 24.0, "space": "acescg", "pixel_aspect": 1.0 }
  },
  "settings": { "radius": 3 }
}
```

- `hash` is the task's when it was listed. If the task has changed since, the request is refused.
  Without it, the task is taken as it is now.
- `target` names where to run. Absent: the default. `backend` is that target's when it was listed,
  and is checked like `hash`; the application's side fills both when it settles the request.
- The files of a range are named with `####` where the frame's number goes, with zeros up to as
  many digits. Every frame from `first` to `last` is there.
- `space` names the colour space of the values in the files. The application must give it for
  pictures and clips. If the input port names a space, the application supplies the files in
  that space and names it in the request. A mismatch is refused before the program runs.
  If the port leaves it empty, the task accepts any space and the add-on converts as needed.
  Use `acescg`, `acescct`, `srgb`, `rec709`, `linear-srgb`, `raw` (no colour conversion), or a
  name from the OCIO config at `ocio`.
- A mask's value is the first channel of each pixel (red in RGB or RGBA). Ignore the others.
  A mask port that names `raw` requires `"space": "raw"` in the request.
- Pictures are premultiplied when they have an alpha, and the top row comes first.
- `formats` asks for an output in another of its formats: `{"result": "exr"}`.
- `fingerprints` stands for the files' contents: see [the key](#the-key-of-a-result).

What is not given has its default. What does not exist, or does not fit, is refused with what
would fit. It is never bent to fit.

### Which file format

| Format | Use it for |
|---|---|
| `.npy`, 32-bit float | Files that live as long as the job. Writing one is copying memory. The crate reads and writes them (`npy`): height, width, channels. A 1920x1080 RGB frame is 24 MB. |
| `.npy`, 16-bit float | The same, at half the size, from an engine that works in 16 bits: `npy::write_half`. Both are read as 32-bit floats. |
| `.exr`, 32-bit float | Results that are kept: smaller, and open everywhere. The crate's `exr` (feature `exr`, pure Rust) reads and writes 1 to 4 channels, ZIP. |
| `.exr`, 16-bit float | Not for scene-linear pictures on their way in: it rounds them, and cuts light above 65504. |
| `.png`, `.jpg` | Pictures that are `srgb` or `rec709` to begin with. |

A task lists what it reads and writes, and the application writes one of these. Every task on
clips should take `npy`: it costs neither side anything.

There is no channel for the frames themselves. If files are too slow one day, a media would name
another way in than `path` (shared memory, a pipe); starting, following and ending would stay the
same.

## The result

A folder, with the files the task gave and `job.json`:

```json
{
  "record": 1,
  "key": "92f60ad4746d394cf2ce814a656123ac",
  "addon": "example.frame-average",
  "addon_version": "0.1.0",
  "task": "average",
  "hash": "ef6b13ace7dbebfd3ac6e1580986d877",
  "backend": "frame-average",
  "inputs": { "clip": { "first": 1001, "last": 1040, "rate": 24.0, "space": "acescg", "pixel_aspect": 1.0 } },
  "settings": { "grain": 0.1, "radius": 3, "seed": -1, "weights": "Even" },
  "fingerprints": { "clip": "00b805ef7fd569a04ff1ac5d3d6a1626fddf3db1de068bf67066301c62d7ac64" },
  "outputs": {
    "result": { "path": "result.####.npy", "first": 1001, "last": 1040, "rate": 24.0, "width": 960, "height": 540, "space": "acescg", "pixel_aspect": 1.0, "bytes": 248837120 }
  },
  "used": { "seed": 796140528877508 },
  "started": 1797837752,
  "seconds": 0.603,
  "app": "gear-addon"
}
```

An output says its own size, range and rate: they may differ from the input's. A picture or a
clip comes in its input's colour space (the task's first picture or clip input), unless its port
names another (`Port::space`); one that comes in another is refused. Beside `outputs`, the
program may give:

- `used`: the settings whose value was not the one asked, such as the seed drawn. The settings
  asked with these over them make the same result again.
- `warnings`: what the user should know of a result that is there.
- `times`: seconds, by step.
- `meta`: anything else worth keeping, such as the model.

`backend` is what it ran on, and `target` is there when the request named one. `run` tells this
making of the result from another of the same key.

`note` is what the application asked to keep: the camera, the scene. The program does not see it.

A record names no folder of the machine, no machine and no address: paths are left out and a file
setting is its name alone. In what the program says anywhere (lists, progress, failures, warnings,
`meta`), `scheme://...`, IP addresses and `localhost` are replaced by `(address)`. This is a net,
not a filter: it does not know a machine's name. The add-on must not say one.

### Whole, or not there

The program works in a folder beside the result. When it says that it is done, the application's
side checks that every output of the task is there, inside the folder, with every frame and no
empty file; writes `job.json`; then gives the folder its name. A crash, a full disk, a cancel or a
power cut leave the result that was there before, or nothing.

A folder is a result when `Record::open` says so: it reads `job.json` and checks every file's
size. A folder that holds something else is never replaced.

While `shots/averaged` is made, `shots/.gear-jobs` holds its lock and its unfinished files. **The
lock is the crate's**, not the application's: two applications, or two machines of a farm that
share the folder, that want the same result make it once. The second waits (and can be
cancelled), then finds it. The system frees the lock when its holder ends, however it ends. What
a crash left is removed by the next one that makes this result, or by `runs::sweep(parent)`, which
an application runs on a cache folder when it starts. The lock files stay; they are empty. On a
network drive this needs a server that passes file locks on, as Windows shares and NFS 4 do.

On Windows a folder cannot be renamed while one of its files is open. A result that replaces one
being read waits for it (`Options::publish_limit`, 5 minutes, and a cancel), saying
`waiting-for-readers`. If it is not let go, the new result is kept beside it as `<name>.made`, the
job fails and says so, and the next one there, or a sweep, puts it in place without making it
again. While a result replaces another there is a moment with neither: one that reads a result
while it may be replaced looks again when it finds none.

Only `out` must be on the result's disk, for the result to take its name there. The program's
`temp` may be on a local disk: `Options::temp` names a folder, in which the job's own is removed
when it ends.

### The key of a result

The key names a result: same key, same result. An application computes it by itself, so asking
"is this one made?" at each frame costs no message. In Rust:

```rust
use gear_addon_live::job::{key, Record};

let key = key("example.frame-average", &listing, &request)?;   // the listing, kept
let made = Record::open(folder).is_ok_and(|r| r.key == key);
```

`key` reads no file. It takes the request's `fingerprints`: for each input that is a file, each
`file` setting, and `ocio`, a text that changes when the content does. An application that knows
its pictures by a digest of the graph gives that, and need not write the files to know the key:
an input with a fingerprint may name no file. A fingerprint that is missing when the job starts
is made from the bytes of the files.

The listing an application keeps with a node may be cut to the node's task and its target, and
saved as JSON: it gives the same key. Keep the task's `hash` and the target's `backend` in the
request too. A job looks for its result first, keyed as it was asked (`job::key_as_asked`): the
hash and backend it names stand, and its target need not be set up on this machine. So a result
made on a farm is used on a laptop that has no farm. Only when the result is not there are the
task and target checked, and a changed one refused.

In the key: the add-on's id, the task's id and hash, the backend, the target when the request
names one, each input's fingerprint, range, rate, space and pixel aspect, every setting sent, the
formats asked, and the OCIO config. Not in it: paths, names, the add-on's version (an update that
changes a result changes the task's hash) and the note. A seed of -1 is in it as -1: the result is
found again, and running with `again` draws another.

To compute it in another language, first settle each setting and its default according to its
kind. Fill in missing settings with their defaults. Omit an `extra` from `settings` if its
settled value equals its settled default (`1` and `1.0` are equal for a `number`). An optional
model's strength therefore needs a default of `0` to mean unused.

Write this value, with a file setting replaced by its
fingerprint, a text input by `{"text": ...}`, `backend` by that of the target the job would run on
(empty when the add-on lists none), and `null` for what is absent:

```json
{
  "gear-job": 1,
  "addon": "acme.ai",
  "task": "relight",
  "hash": "...",
  "backend": "one",
  "target": null,
  "inputs": { "plate": { "content": "<fingerprint>", "first": 1001, "last": 1010, "rate": 24.0, "space": "acescg", "pixel_aspect": 1.0 } },
  "settings": { "look": "", "strength": 1.0 },
  "formats": {},
  "ocio": null
}
```

as bytes, by these rules, and take the first 32 hexadecimal digits of their sha256:

| Value | Bytes |
|---|---|
| null, true, false | `n`, `t`, `f` |
| a whole number (`1.0` is one) | `i1;` |
| another number | `d`, the 16 hexadecimal digits of the 64-bit float, `;` |
| a text | `s`, its length in bytes, `:`, the text |
| a list | `a`, its count, `:`, its items |
| an object | `o`, its count, `:`, each key and its value, the keys in the order of their bytes |

The hash of a task is made the same way from `["gear-task-1", id, <sha256 of its definition>]`.
The definition is up to the add-on: a number raised when the results change, or the bytes of the
file the task is read from. `Task::new` takes it.

## Following and stopping

A progress has a `stage` (`waiting`, `preparing`, `sending`, `running`, `receiving`, `writing`,
`cancelling`), `done` of `total` in that stage, the `fraction` of the whole job, `eta` in seconds,
a `message`, and sometimes a `preview`, a picture of the work so far.

A **message** is `{"id", "text", "values"}`: `text` is the whole sentence in English, `id` names
the sentence and `values` is what changes in it, for an application that has its own translation.
`Message::new("frame", "Averaging frame {frame}", json!({"frame": 7}))` makes one; a plain text is
one without an `id`.

**Cancelling is not instant, and is not a failure.** The application sees `Cancelling` at once.
The program stops at the end of its step, which on a graphics card may take many seconds, then the
job is `Cancelled`: never `Failed`. A program that has not stopped after **60 seconds**
(`Options::stop_limit`) is stopped itself. Its other jobs then fail and say so, and it starts anew
at the next job.

A program whose work is on another machine takes it off with `job.on_cancel(...)`, which runs at
once, on its own thread.

**A job does not outlive its application.** When the pipe closes, because the application ended or
crashed, the program cancels its jobs, on a remote machine too, and leaves. `Program` does this by
itself; it gives the jobs 4 seconds.

## Failures

A failure has a `code` for a program, a `message` and a `fix`: "The model is not there" and
"Download it in the add-on's panel".

| Code | |
|---|---|
| `failed` | The work itself failed. |
| `unknown_task`, `task_changed` | The list is not what the application thinks: it asks again. |
| `unknown_target` | The target it names is not set up on this machine. |
| `unavailable` | The task, or its target, cannot run now. |
| `bad_setting`, `bad_input`, `bad_folder` | The request. Nothing ran. |
| `bad_output` | The program gave something else than it says. A mistake of the add-on. |
| `crashed` | The program ended before the job, or was stopped. The next job starts it again. |

## What a job may not do

Installing a server, starting one, opening it to others, downloading a model, signing in, setting
up a target, letting pictures out: these are **not jobs**. There is no message for them, so that a
script or an agent that runs jobs cannot do them. A task that needs one is `unavailable`, with
`person: true`, and a person does it in the add-on's own panel.

A key or a password stays in the add-on, in the system's own store. No message carries one, and
nothing an add-on says in a task, a progress or a result should name a server.

### Importing a task

An application can hand over a file (`import`) for the add-on to make tasks of: a graph, a preset.
The add-on answers with their ids, and with a new list. It takes a description in, and nothing
more: a file that would have code installed or fetched is refused, with the reason.

The tasks may also change by themselves: a file is dropped in a folder, a server comes back. The
program says `app.tasks_changed()`, and the application gets the new list without asking.

## From a terminal

`gear-addon job` does all of this with no application. It answers with one JSON object a line.

| Command | |
|---|---|
| `job list [<add-on>] [--takes <kind>] [--gives <kind>]` | The tasks there are now. `input_spaces` lists required spaces by input id. |
| `job describe <add-on> <task>` | One, whole. |
| `job targets <add-on>` | The places it can run its jobs in. |
| `job run <add-on> <task> -o <folder> ...` | Runs it, on `--target` or the default. `--check` gives the key and the settled request, and runs nothing. |
| `job cancel <folder>` | Stops the job that makes this result, whichever program runs it, and waits until it has. |
| `job result <folder>` | The record, once every file is checked. |
| `job import <add-on> <file>` | See above. |

`run` prints a line for each stage and one a second, then the end:

```
{"state":"running","progress":{"stage":"running","done":13,"total":40,"fraction":0.325,"eta":4.2,"message":{...}}}
{"state":"done","folder":"...","reused":false,"result":{...}}
```

It ends with 0 when done, 1 when it failed (the reason is also on the standard error), 2 when it
was cancelled. `reused` says that the folder had this very result: nothing was computed.
`gear-addon job help` has the options.

## In an application

With the crate `gear-addon-live` and its feature `host`:

```rust
use gear_addon_live::{host::Session, job, runs::{Jobs, Options, State}};

let session = Session::new(&provided.path, app_info);      // starts nothing
let jobs = Jobs::new(&session, addon.id(), &addon.version().to_string());

if let Some(listing) = jobs.listing() { /* the menu; None until the program has answered */ }

let run = jobs.start(request, &folder, Options::default()); // returns at once
let status = run.status();                                  // at each frame of the interface
run.cancel();
match run.wait(|status| { /* a line of progress */ }) {     // a farm, a command line
    State::Done(record) => { record.file(&folder, "result", 1001); }
    State::Failed(fault) => eprintln!("{fault}"),
    State::Cancelled => {}
    _ => {}
}
```

- The same session serves the add-on's nodes, panels, commands and jobs.
- Several jobs run at once. A program that computes on this machine's graphics card runs one at a
  time (`Program::jobs_at_once(1)`), and the others say that they wait.
- `Run` dropped before its end is a cancel.
- `status().silent` is the time since the program last said anything. A long silence is worth
  showing. It is not an error: only the program knows how long its steps are.
- `session.on_news(...)` is called when there is something new to draw.
- Writing the frames, and not using a result whose plate changed meanwhile, are the application's.
  Write them in `Options::prepare`: it runs once the lock is held and the result is known to be
  missing, so of two machines that want one result, only the one that makes it writes them. It
  may set the inputs' paths and nothing else; their fingerprints are in the request before.
  `Preparing::progress` shows how far it is and `Preparing::go()?` stops it on a cancel. Its
  error ends the job as failed, with its words, before the program is told anything.

## The messages

For a program in another language. They go with those of nodes and panels (the types of `src/wire.rs`), on
the same pipes: a line of JSON each, the first being `hello` and its answer `ready`. A message that is not
known is skipped.

From the application:

```json
{"m":"tasks"}
{"m":"import","id":7,"path":"/home/me/relight.json"}
{"m":"start","id":8,"key":"92f60ad4746d394cf2ce814a656123ac","request":{"task":"average","inputs":{"clip":{"path":"/shots/a/plate.####.npy","first":1001,"last":1040,"space":"acescg","pixel_aspect":1.0}},"settings":{"radius":3}},"out":"/shots/.gear-jobs/averaged.part-1/out","temp":"/shots/.gear-jobs/averaged.part-1/temp"}
{"m":"cancel","id":8}
{"m":"quit"}
```

From the program:

```json
{"m":"tasks","tasks":[{"id":"average","name":"Average over time","hash":"ef6b13ace7dbebfd3ac6e1580986d877","inputs":[{"id":"clip","name":"Clip","kind":"clip","range":true,"formats":["npy","exr"]}],"settings":[{"id":"radius","name":"Radius","kind":"integer","default":2,"min":0.0,"max":32.0}],"outputs":[{"id":"result","name":"Result","kind":"clip","range":true,"formats":["npy","exr"]}]}],"targets":[{"id":"here","label":"This computer","backend":"frame-average"},{"id":"render-service","label":"A render service (made up)","backend":"made-up","sends_outside":true,"unavailable":{"reason":{"id":"outside","text":"A render service (made up) sends the pictures outside, and nobody has allowed it here","values":{"target":"A render service (made up)"}},"fix":{"text":"a person allows it in the add-on's panel"},"person":true}}]}
{"m":"imported","id":7,"tasks":["relight"]}
{"m":"imported","id":7,"fault":{"code":"failed","message":{"text":"It needs a node that is not installed"},"fix":{"text":"Install it in the add-on's panel"}}}
{"m":"progress","id":8,"progress":{"stage":"running","done":13,"total":40,"fraction":0.325,"eta":4.2,"message":{"id":"frame","text":"Averaging frame 1014","values":{"frame":1014}},"preview":"look-3.png"}}
{"m":"ended","id":8,"end":{"state":"done","outcome":{"outputs":{"result":{"path":"result.####.npy","first":1001,"last":1040,"width":960,"height":540,"space":"acescg","pixel_aspect":1.0}},"used":{"seed":796140528877508},"warnings":[{"text":"The brightest light was cut"}],"times":{"running":3.5}}}}
{"m":"ended","id":8,"end":{"state":"failed","fault":{"code":"failed","message":{"text":"Not enough memory"},"fix":{"text":"Lower the size"}}}}
{"m":"ended","id":8,"end":{"state":"cancelled"}}
```

- `out` and `temp` are there, empty, and the job's own. An output's path is relative to `out`, a
  preview's to `temp`.
- Each `start` gets one `ended`, also after a `cancel`. Then the program does not touch the two
  folders any more.
- `quit`, and the end of the input, mean the same: stop every job, wherever it computes, and
  leave.

## What this does not do

- An input is one thing. A task that takes up to four reference pictures lists four optional
  inputs.
- A task is available or not as a whole: one that lacks a model on one target only says so when it
  is run there, or leaves that target out of its `targets`.
- A setting cannot depend on another. Tasks that differ that much are variants of a family.
- Add-ons do not ship translations. An application may translate the `id`s of the add-ons it
  knows.
- Not checked: only Windows has been run. The Unix part compiles.
