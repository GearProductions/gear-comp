//! Japanese translations (English source text, Japanese text): the keys of fr_render.rs.

pub const PAIRS: &[(&str, &str)] = &[
    ("EXR compression", "EXR 圧縮"),
    ("Lossless: none, rle, zip1, zip16, piz (and pxr24 in 16 bits). Lossy: b44, b44a, dwaa, dwab, pxr24 in 32 bits. The text metadata, time code and frame rate of the EXR read upstream are kept.", "可逆：none、rle、zip1、zip16、piz（16 ビットでは pxr24 も）。非可逆：b44、b44a、dwaa、dwab、32 ビットでの pxr24。上流で読み込んだ EXR のテキストメタデータ、タイムコード、フレームレートは保持されます。"),
    ("DPX 10-bit RGB (no alpha: the image over black); time code and frame rate from the EXR read upstream.", "DPX 10 ビット RGB（アルファなし：画像は黒の上に合成）。タイムコードとフレームレートは上流で読み込んだ EXR から取得します。"),
    ("JPEG 8-bit, quality 95 (no alpha: the image over black).", "JPEG 8 ビット、品質 95（アルファなし：画像は黒の上に合成）。"),
    ("Video: one file for the whole range, frames in order, no frame number in its name. The display / view below (or the output colourspace) is applied, then the image is encoded in YCbCr (video range) and tagged with that display's colours.", "ビデオ：範囲全体を 1 ファイルに、フレーム順で書き出します。ファイル名にフレーム番号は付きません。下のディスプレイ / ビュー（または出力カラースペース）を適用し、画像を YCbCr（ビデオレンジ）でエンコードして、そのディスプレイの色情報をタグ付けします。"),
    ("Alpha kept (straight).", "アルファを保持（ストレート）。"),
    ("No alpha: the image over black.", "アルファなし：画像は黒の上に合成。"),
    ("H.264 for review: the first encoder this machine has among NVIDIA NVENC, Apple VideoToolbox, AMD AMF, Intel Quick Sync, Windows Media Foundation and OpenH264.", "レビュー用 H.264：NVIDIA NVENC、Apple VideoToolbox、AMD AMF、Intel Quick Sync、Windows Media Foundation、OpenH264 のうち、このマシンで最初に見つかったエンコーダーを使用します。"),
    ("Not available on this machine: {}", "このマシンでは使用できません：{}"),
    ("Farm: render a video Write in one task (it cannot be split into chunks).", "ファーム：ビデオの Write は 1 つのタスクでレンダリングします（チャンクに分割できません）。"),
    ("Render finished: {} ({} frames, encoder {})", "レンダリング完了：{}（{} フレーム、エンコーダー {}）"),
    ("Encoding the frame into the video…", "フレームをビデオにエンコード中…"),
    ("The agent's render was refused: it would replace existing files", "エージェントのレンダリングは拒否されました：既存のファイルを置き換えることになります"),
];
