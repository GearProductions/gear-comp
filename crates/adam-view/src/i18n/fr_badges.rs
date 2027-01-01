//! French translations (English source text, French text): the node badges and their messages
//! (adam_engine::issues, read through `t_dyn`), the node labels and the Ctrl+F node search
//! (graph_ui.rs, lib.rs, menus.rs, shortcuts.rs).

pub const PAIRS: &[(&str, &str)] = &[
    // labels (Properties panel)
    ("label", "libellé"),
    ("free text, shown under the node", "texte libre, affiché sous le nœud"),
    // Ctrl+F
    ("Find", "Chercher"),
    ("name, label or type…", "nom, libellé ou type…"),
    ("no match", "aucun résultat"),
    ("Previous (Shift+Enter)", "Précédent (Maj+Entrée)"),
    ("Next (Enter)", "Suivant (Entrée)"),
    (
        "find a node by name, label or type (Enter / Shift+Enter: next / previous, Esc: close)",
        "chercher un nœud par nom, libellé ou type (Entrée / Maj+Entrée : suivant / précédent, Échap : fermer)",
    ),
    ("! on a node", "! sur un nœud"),
    (
        "something is wrong with it (red: error, amber: warning); the reason under the mouse, and first in Properties",
        "quelque chose ne va pas (rouge : erreur, ambre : avertissement) ; la raison sous la souris, et en tête des Propriétés",
    ),
    // issue messages (engine and window, English in code)
    ("expression on {}: {}", "expression sur {} : {}"),
    ("line {}:{}: {}", "ligne {}:{} : {}"),
    ("line {}: {}", "ligne {} : {}"),
    (
        "camera file not found: {} (the samples saved in the scene are used)",
        "fichier de caméra introuvable : {} (les échantillons enregistrés dans la scène sont utilisés)",
    ),
    ("format held to {} x {} (the largest side drawn is {})", "format limité à {} x {} (le plus grand côté dessiné est {})"),
    ("output folder does not exist: {} (made when rendering)", "dossier de sortie inexistant : {} (créé au rendu)"),
    ("output folder is a file: {}", "le dossier de sortie est un fichier : {}"),
    ("output folder is read-only: {}", "dossier de sortie en lecture seule : {}"),
];
