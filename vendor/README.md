# Copied libraries

What each folder here is, where it comes from, and what Gear changed in it. Their licence texts
are in the folders where the original carries them, and in `THIRD-PARTY-NOTICES.html` at the root.

## Other people's libraries, with Gear's changes

| Folder | Original | Licence | What Gear changed |
|---|---|---|---|
| `egui-wgpu` | egui-wgpu 0.36.2 (crates.io) | Apache-2.0 (the original gives the choice with MIT) | `src/renderer.rs`: when the graphics card refuses the buffer that carries the interface's vertices or indices (remote desktop, video memory full), the frame is skipped; the original stops the program. `src/winit.rs`, `src/winit/win32_processor.rs` and `src/capture.rs` show the frames of the Windows Vulkan processor renderer through GDI when lavapipe cannot present them. `Cargo.toml` enables the existing Windows GDI bindings for this. |
| `wgpu-hal` | wgpu-hal 30.0.1 (crates.io) | MIT OR Apache-2.0 | `src/vulkan/swapchain/native.rs`: on Windows, a window image whose acquire fence is not signalled within the frame timeout is a skipped frame; the original reports a lost device. |

The root `Cargo.toml` puts both in place of the published crates (`[patch.crates-io]`).

To move one to a newer version: copy the new version, apply the change above again, and update
this table.

## Gear's own libraries

Copies of crates that live in other Gear repositories. The file named gives the revision each
was copied from, and says what differs from it, if anything.

| Folder | Repository | Revision |
|---|---|---|
| `iris-plugin` | gear-view | `GEAR_VIEW_REV` |
| `gear-demosaic`, `gear-learnt` | gear-photo | `GEAR_PHOTO_REV` |
| `gear-addon`, `gear-addon-live` | gear-addons | `GEAR_ADDONS_REV` |
| `gear-ui` | gear-ui | `GEAR_UI_REV` |
