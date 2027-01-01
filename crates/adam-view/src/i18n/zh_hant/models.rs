//! Traditional Chinese translations (English source text, Traditional Chinese text): the keys of fr_models.rs.

pub const PAIRS: &[(&str, &str)] = &[
    ("Gear's model repository is not public yet: until it is, a download needs the Hugging Face token of an account that can read it. Put it in the HF_TOKEN environment variable, then start Gear Comp again.", "Gear 的模型存放庫尚未公開：在此之前，下載需要可讀取該存放庫之帳號的 Hugging Face 權杖。請將其設定到環境變數 HF_TOKEN 中，然後重新啟動 Gear Comp。"),
    ("Gear's model repository is not public yet, and your Hugging Face token cannot read it. Put the token of an account that can in the HF_TOKEN environment variable, then start Gear Comp again.", "Gear 的模型存放庫尚未公開，而您的 Hugging Face 權杖無法讀取它。請將有權讀取之帳號的權杖設定到環境變數 HF_TOKEN 中，然後重新啟動 Gear Comp。"),
    ("the download stopped", "下載已停止"),
    ("Model not installed: nothing can be clicked or followed yet.", "未安裝模型：目前還無法點選或追蹤任何物件。"),
    ("Edge model not installed: the subjects cannot be drawn on this computer yet.", "未安裝邊緣模型：這台電腦目前還無法繪製主體。"),
    (
        "Gear's model repository is not public yet: until it is, a download needs the Hugging Face token of an account that can read it. Paste it here.",
        "Gear 的模型儲存庫尚未公開：在此之前，下載需要有讀取權限的帳戶的 Hugging Face 權杖。請貼在這裡。",
    ),
    (
        "Gear's model repository is not public yet, and your Hugging Face token cannot read it. Paste the token of an account that can.",
        "Gear 的模型儲存庫尚未公開，您的 Hugging Face 權杖無法讀取它。請貼上有權限的帳戶的權杖。",
    ),
    ("Hugging Face token", "Hugging Face 權杖"),
    ("Save and try again", "儲存並重試"),
];
