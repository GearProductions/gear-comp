//! Traditional Chinese translations (English source text, Traditional Chinese text): the keys of fr_render.rs.

pub const PAIRS: &[(&str, &str)] = &[
    ("EXR compression", "EXR 壓縮"),
    ("Lossless: none, rle, zip1, zip16, piz (and pxr24 in 16 bits). Lossy: b44, b44a, dwaa, dwab, pxr24 in 32 bits. The text metadata, time code and frame rate of the EXR read upstream are kept.", "無損：none、rle、zip1、zip16、piz（16 位元時另有 pxr24）。有損：b44、b44a、dwaa、dwab、32 位元的 pxr24。上游讀取之 EXR 的文字中繼資料、時間碼與影格速率會保留。"),
    ("DPX 10-bit RGB (no alpha: the image over black); time code and frame rate from the EXR read upstream.", "DPX 10 位元 RGB（無 Alpha：影像疊在黑色上）；時間碼與影格速率取自上游讀取的 EXR。"),
    ("JPEG 8-bit, quality 95 (no alpha: the image over black).", "JPEG 8 位元，品質 95（無 Alpha：影像疊在黑色上）。"),
    ("Video: one file for the whole range, frames in order, no frame number in its name. The display / view below (or the output colourspace) is applied, then the image is encoded in YCbCr (video range) and tagged with that display's colours.", "影片：整個範圍輸出為單一檔案，影格依序排列，檔名中不含影格編號。先套用下方的顯示／檢視（或輸出色彩空間），再將影像編碼為 YCbCr（視訊範圍），並標記該顯示的色彩。"),
    ("Alpha kept (straight).", "保留 Alpha（未預乘）。"),
    ("No alpha: the image over black.", "無 Alpha：影像疊在黑色上。"),
    ("H.264 for review: the first encoder this machine has among NVIDIA NVENC, Apple VideoToolbox, AMD AMF, Intel Quick Sync, Windows Media Foundation and OpenH264.", "用於審閱的 H.264：使用這台電腦上第一個可用的編碼器，依序為 NVIDIA NVENC、Apple VideoToolbox、AMD AMF、Intel Quick Sync、Windows Media Foundation 與 OpenH264。"),
    ("Not available on this machine: {}", "這台電腦無法使用：{}"),
    ("Farm: render a video Write in one task (it cannot be split into chunks).", "算圖農場：影片 Write 以單一工作算圖（無法分割成區段）。"),
    ("Render finished: {} ({} frames, encoder {})", "算圖完成：{}（{} 個影格，編碼器 {}）"),
    ("Encoding the frame into the video…", "正在將影格編碼至影片…"),
    ("The agent's render was refused: it would replace existing files", "已拒絕代理程式的算圖：它會取代現有檔案"),
];
