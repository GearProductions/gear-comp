//! French translations (English source text, French text): Linux and macOS specifics, and
//! running on the processor (soft_gpu).

pub const PAIRS: &[(&str, &str)] = &[
    (
        "Gear Comp runs on the processor (no graphics card, or Settings > Run on the processor): the same images, many times slower.",
        "Gear Comp tourne sur le processeur (pas de carte graphique, ou Préférences > Calculer sur le processeur) : les mêmes images, bien plus lentement.",
    ),
    ("Run on the processor instead of the graphics card", "Calculer sur le processeur au lieu de la carte graphique"),
    (
        "For a machine without a usable graphics card: the same images, many times slower. Applied the next time Gear Comp starts.",
        "Pour une machine sans carte graphique utilisable : les mêmes images, bien plus lentement. Appliqué au prochain lancement de Gear Comp.",
    ),
    (
        "Settings saved. Gear Comp changes between the processor and the graphics card at the next start",
        "Réglages enregistrés. Gear Comp passe du processeur à la carte graphique (ou l'inverse) au prochain lancement",
    ),
];
