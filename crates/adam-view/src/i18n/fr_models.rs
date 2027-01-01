//! French of the AI models' downloads (model_files.rs) and of the lines the Matte and AI
//! Cryptomatte panels show for a model that is not on this computer. The texts shared with the
//! trackers' guide ("Download failed: {}", "Try again"…) are in fr_track.rs.

pub const PAIRS: &[(&str, &str)] = &[
    (
        "Gear's model repository is not public yet: until it is, a download needs the Hugging Face token of an account that can read it. Put it in the HF_TOKEN environment variable, then start Gear Comp again.",
        "Le dépôt de modèles de Gear n'est pas encore public : d'ici là, un téléchargement demande le jeton Hugging Face d'un compte qui peut le lire. Mettez-le dans la variable d'environnement HF_TOKEN, puis relancez Gear Comp.",
    ),
    (
        "Gear's model repository is not public yet, and your Hugging Face token cannot read it. Put the token of an account that can in the HF_TOKEN environment variable, then start Gear Comp again.",
        "Le dépôt de modèles de Gear n'est pas encore public, et votre jeton Hugging Face ne peut pas le lire. Mettez le jeton d'un compte qui le peut dans la variable d'environnement HF_TOKEN, puis relancez Gear Comp.",
    ),
    ("the download stopped", "le téléchargement s'est arrêté"),
    ("Model not installed: nothing can be clicked or followed yet.", "Modèle non installé : rien ne peut encore être cliqué ni suivi."),
    ("Edge model not installed: the subjects cannot be drawn on this computer yet.", "Modèle de bords non installé : les sujets ne peuvent pas encore être dessinés sur ce poste."),
    (
        "Gear's model repository is not public yet: until it is, a download needs the Hugging Face token of an account that can read it. Paste it here.",
        "Le dépôt de modèles de Gear n'est pas encore public : d'ici là, un téléchargement demande le jeton Hugging Face d'un compte qui peut le lire. Collez-le ici.",
    ),
    (
        "Gear's model repository is not public yet, and your Hugging Face token cannot read it. Paste the token of an account that can.",
        "Le dépôt de modèles de Gear n'est pas encore public, et votre jeton Hugging Face ne peut pas le lire. Collez le jeton d'un compte qui le peut.",
    ),
    ("Hugging Face token", "Jeton Hugging Face"),
    ("Save and try again", "Enregistrer et réessayer"),
];
