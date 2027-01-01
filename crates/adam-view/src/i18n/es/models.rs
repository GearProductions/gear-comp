//! Spanish translations (English source text, Spanish text): the keys of fr_models.rs.

pub const PAIRS: &[(&str, &str)] = &[
    ("Gear's model repository is not public yet: until it is, a download needs the Hugging Face token of an account that can read it. Put it in the HF_TOKEN environment variable, then start Gear Comp again.", "El repositorio de modelos de Gear aún no es público: hasta entonces, una descarga requiere el token de Hugging Face de una cuenta que pueda leerlo. Ponerlo en la variable de entorno HF_TOKEN y reiniciar Gear Comp."),
    ("Gear's model repository is not public yet, and your Hugging Face token cannot read it. Put the token of an account that can in the HF_TOKEN environment variable, then start Gear Comp again.", "El repositorio de modelos de Gear aún no es público y el token de Hugging Face actual no puede leerlo. Poner el token de una cuenta que pueda hacerlo en la variable de entorno HF_TOKEN y reiniciar Gear Comp."),
    ("the download stopped", "la descarga se detuvo"),
    ("Model not installed: nothing can be clicked or followed yet.", "Modelo no instalado: todavía no se puede hacer clic en nada ni seguir nada."),
    ("Edge model not installed: the subjects cannot be drawn on this computer yet.", "Modelo de bordes no instalado: todavía no se pueden dibujar los sujetos en este equipo."),
    (
        "Gear's model repository is not public yet: until it is, a download needs the Hugging Face token of an account that can read it. Paste it here.",
        "El repositorio de modelos de Gear aún no es público: hasta entonces, una descarga necesita el token de Hugging Face de una cuenta que pueda leerlo. Péguelo aquí.",
    ),
    (
        "Gear's model repository is not public yet, and your Hugging Face token cannot read it. Paste the token of an account that can.",
        "El repositorio de modelos de Gear aún no es público y su token de Hugging Face no puede leerlo. Pegue el token de una cuenta que sí pueda.",
    ),
    ("Hugging Face token", "Token de Hugging Face"),
    ("Save and try again", "Guardar y reintentar"),
];
