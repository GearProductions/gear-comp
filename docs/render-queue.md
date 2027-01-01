# Render queue: jobs on shared storage for render workers

A render queue is a folder on shared storage that workers watch. Any app or agent submits a job by writing one file;
a worker on a render machine takes it, renders it and keeps its status up to date in the same folder. Nobody needs to
be at the render machine. Gear Comp (`gear-comp --worker`) and Gear Render read and write the same format.

## Folders

```
<queue>/
  todo/<id>.json                 a job waiting
  running/<machine>/<id>.json    a job a worker took (moved there by an atomic rename: one worker wins)
  done/<id>.json                 finished
  failed/<id>.json               failed, cancelled or refused
  status/<id>.json               the job's status, rewritten as it goes
  cancel/<id>                    anyone drops this file to cancel the job
  workers/<machine>.json         each worker's devices and what it is doing
  workers/<machine>.lock         held by the worker of that name while it runs
```

The machine's name appears only at run time, in these folder and file names. It is never written in code or in a
repository.

## A job (`todo/<id>.json`)

```json
{"version": 1, "id": "20261221-0930-shot010", "app": "gear-comp", "scene": "//server/share/shot010/shot010_v003.gcomp",
 "outputs": ["Write1"], "frames": "1-100", "device": "auto", "min_free_mb": 9000, "args": [],
 "created": "2026-12-21T09:30:00Z", "submitter": "agent"}
```

- `app`: `gear-comp` or `gear-render`. A worker refuses a job of another app (`failed`, with the reason).
- `scene`: for Gear Comp a `.gcomp` file; for Gear Render its scene or a frozen `--job` folder. Use network paths
  (`//server/share/...`): a drive letter may not exist on the render machine.
- `outputs`: the Write nodes (Gear Comp) or outputs (Gear Render) to render; empty: all of them.
- `frames`: the frame list, as the app's command line takes it; empty: the scene's own range.
- `device`: `auto` (the first card with `min_free_mb` free) or a card index from `workers/<machine>.json`.
- `min_free_mb`: optional; the free memory a card needs before the job starts on it. Without a card with that much
  free, the job waits in `todo/`.
- `args`: optional flags of the app. A worker passes only the flags on its app's allow list; flags that run code or
  reach another machine (Gear Comp: `--script`) are refused, so that a file dropped in the queue cannot
  make the render machine run code.

## A status (`status/<id>.json`)

```json
{"version": 1, "id": "20261221-0930-shot010", "state": "running", "machine": "render-01", "device": 1,
 "frames_done": 42, "frames_total": 100, "current_frame": 43, "started": "2026-12-21T09:31:02Z",
 "updated": "2026-12-21T09:40:17Z", "error": null, "outputs": ["//server/share/shot010/out/shot010.0001.exr"]}
```

- `state`: `queued`, `running`, `done`, `failed` or `cancelled`.
- `updated` is rewritten at least every 30 s while the job runs, even without a new frame (heartbeat).
- A job in `running/<machine>/` whose `updated` is more than 5 minutes old is taken over by another worker, which
  skips the frames already written.

## A worker (`workers/<machine>.json`)

```json
{"version": 1, "machine": "render-01", "updated": "2026-12-21T09:40:17Z", "job": "20261221-0930-shot010",
 "devices": [{"index": 0, "name": "card name", "total_mb": 24564, "free_mb": 3100, "job": null},
             {"index": 1, "name": "card name", "total_mb": 24564, "free_mb": 15800, "job": "20261221-0930-shot010"}]}
```

## Rules

- Every file is written to a `.tmp` name beside it, then renamed: a reader never sees half a file.
- Frames are written beside their final name and moved into place. A job resumed after a crash skips the frames its
  status lists in `outputs`, and only those: a file another render left there is rendered again, so a shot corrected
  and sent again to the same folder gets new frames.
- One worker per name: what is in `running/<machine>/` belongs to the worker of that name, which resumes it when it
  starts. A worker holds a lock on `workers/<machine>.lock` while it runs; several workers on one machine each need a
  name of their own (Gear Comp: `--machine`, with `--gpus` for its cards).
- `cancel/<id>`: the worker stops at the end of the frame (or pass) in progress and sets `cancelled`.
- `"version": 1` in every file; unknown fields are ignored when reading.
