//! Japanese translations (English source text, Japanese text): the keys of fr_models.rs.

pub const PAIRS: &[(&str, &str)] = &[
    ("Gear's model repository is not public yet: until it is, a download needs the Hugging Face token of an account that can read it. Put it in the HF_TOKEN environment variable, then start Gear Comp again.", "Gear のモデルリポジトリはまだ公開されていません。公開されるまでは、ダウンロードにリポジトリを読み取れるアカウントの Hugging Face トークンが必要です。環境変数 HF_TOKEN に設定してから、Gear Comp を再起動してください。"),
    ("Gear's model repository is not public yet, and your Hugging Face token cannot read it. Put the token of an account that can in the HF_TOKEN environment variable, then start Gear Comp again.", "Gear のモデルリポジトリはまだ公開されておらず、お使いの Hugging Face トークンでは読み取れません。読み取れるアカウントのトークンを環境変数 HF_TOKEN に設定してから、Gear Comp を再起動してください。"),
    ("the download stopped", "ダウンロードが停止しました"),
    ("Model not installed: nothing can be clicked or followed yet.", "モデルがインストールされていません。まだクリックも追跡もできません。"),
    ("Edge model not installed: the subjects cannot be drawn on this computer yet.", "エッジモデルがインストールされていません。このコンピューターではまだ被写体を描画できません。"),
    (
        "Gear's model repository is not public yet: until it is, a download needs the Hugging Face token of an account that can read it. Paste it here.",
        "Gear のモデルリポジトリはまだ公開されていません。公開されるまで、ダウンロードには閲覧権限のあるアカウントの Hugging Face トークンが必要です。ここに貼り付けてください。",
    ),
    (
        "Gear's model repository is not public yet, and your Hugging Face token cannot read it. Paste the token of an account that can.",
        "Gear のモデルリポジトリはまだ公開されておらず、お使いの Hugging Face トークンでは閲覧できません。閲覧できるアカウントのトークンを貼り付けてください。",
    ),
    ("Hugging Face token", "Hugging Face トークン"),
    ("Save and try again", "保存して再試行"),
];
