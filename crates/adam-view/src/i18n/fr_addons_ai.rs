//! French of the AI add-ons' lines (addons_ai.rs): what the Matte, Auto Cryptomatte, Tracker and
//! PlanarTracker panels say in a build without their models, and how the Add-ons window names
//! the models an add-on's program runs.

pub const PAIRS: &[(&str, &str)] = &[
    (
        "The masks add-on is not installed: what this node already computed stays, nothing new can be computed on this computer.",
        "Le module complémentaire des masques n'est pas installé : ce que ce nœud a déjà calculé reste, rien de nouveau ne peut être calculé sur ce poste.",
    ),
    (
        "The tracking guide add-on is not installed: tracking by correlation only.",
        "Le module complémentaire du guide de suivi n'est pas installé : suivi par corrélation seule.",
    ),
    ("Matte: the masks add-on is not installed (the clicks only show)", "Matte : le module complémentaire des masques n'est pas installé (les clics sont seulement affichés)"),
    ("learned models, run by its own program ({})", "des modèles entraînés, exécutés par son propre programme ({})"),
    ("masks", "masques"),
    ("subject edges", "contours des sujets"),
    ("tracking guide", "guide de suivi"),
    ("toolsets", "jeux d'outils"),
    ("gizmos", "gizmos"),
];
