//! Simplified Chinese translations (English source text, Simplified Chinese text): the keys of fr_render.rs.

pub const PAIRS: &[(&str, &str)] = &[
    ("EXR compression", "EXR 压缩"),
    ("Lossless: none, rle, zip1, zip16, piz (and pxr24 in 16 bits). Lossy: b44, b44a, dwaa, dwab, pxr24 in 32 bits. The text metadata, time code and frame rate of the EXR read upstream are kept.", "无损：none、rle、zip1、zip16、piz（以及 16 位下的 pxr24）。有损：b44、b44a、dwaa、dwab、32 位下的 pxr24。上游读取的 EXR 的文本元数据、时间码和帧率会被保留。"),
    ("DPX 10-bit RGB (no alpha: the image over black); time code and frame rate from the EXR read upstream.", "DPX 10 位 RGB（无 Alpha：图像叠加在黑色上）；时间码和帧率来自上游读取的 EXR。"),
    ("JPEG 8-bit, quality 95 (no alpha: the image over black).", "JPEG 8 位，质量 95（无 Alpha：图像叠加在黑色上）。"),
    ("Video: one file for the whole range, frames in order, no frame number in its name. The display / view below (or the output colourspace) is applied, then the image is encoded in YCbCr (video range) and tagged with that display's colours.", "视频：整个范围输出为一个文件，帧按顺序排列，文件名中不含帧号。先应用下方的显示设备 / 视图（或输出色彩空间），然后将图像编码为 YCbCr（视频范围），并标记为该显示设备的色彩。"),
    ("Alpha kept (straight).", "保留 Alpha（非预乘）。"),
    ("No alpha: the image over black.", "无 Alpha：图像叠加在黑色上。"),
    ("H.264 for review: the first encoder this machine has among NVIDIA NVENC, Apple VideoToolbox, AMD AMF, Intel Quick Sync, Windows Media Foundation and OpenH264.", "用于审阅的 H.264：使用此计算机在 NVIDIA NVENC、Apple VideoToolbox、AMD AMF、Intel Quick Sync、Windows Media Foundation 和 OpenH264 中找到的第一个编码器。"),
    ("Not available on this machine: {}", "此计算机不可用：{}"),
    ("Farm: render a video Write in one task (it cannot be split into chunks).", "渲染农场：视频 Write 在一个任务中渲染（无法拆分为多个块）。"),
    ("Render finished: {} ({} frames, encoder {})", "渲染完成：{}（{} 帧，编码器 {}）"),
    ("Encoding the frame into the video…", "正在将帧编码到视频中…"),
    ("The agent's render was refused: it would replace existing files", "智能体的渲染被拒绝：它会替换现有文件"),
];
