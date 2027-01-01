//! French of the OpenFX plug-ins (ofx_ui.rs, the OFX node's messages).

pub const PAIRS: &[(&str, &str)] = &[
    ("OpenFX plug-in: {}", "Plug-in OpenFX : {}"),
    ("Not found on this computer.", "Introuvable sur ce poste."),
    ("This computer has version {}.{} of the plug-in.", "Ce poste a la version {}.{} du plug-in."),
    ("({}: not supported by Gear Comp)", "({} : non pris en charge par Gear Comp)"),
    // the engine's reasons (ofx_node.rs), translated where they are shown (t_dyn)
    (
        "OpenFX plug-in {} not found on this computer: the image passes through",
        "Plug-in OpenFX {} introuvable sur ce poste : l'image passe telle quelle",
    ),
    ("OpenFX plug-ins are still being looked for", "Recherche des plug-ins OpenFX en cours"),
    ("OpenFX plug-in rendering…", "Calcul du plug-in OpenFX…"),
];
