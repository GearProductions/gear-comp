//! French translations (English source text, French text): concatenation of the warp nodes and
//! their 2D motion blur (geo_ui.rs, cornerpin_ui.rs, tracker_ui.rs, planar_ui.rs).

pub const PAIRS: &[(&str, &str)] = &[
    (
        "Stacked Transform, CornerPin, Reformat and Tracker nodes are computed together: the image is filtered once, with the filter of the last node.",
        "Les nœuds Transform, CornerPin, Reformat et Tracker empilés sont calculés ensemble : l'image n'est filtrée qu'une fois, avec le filtre du dernier nœud.",
    ),
    ("The motion of the warp nodes concatenated above this one is blurred too.", "Le mouvement des nœuds de déformation concaténés au-dessus de celui-ci est flouté aussi."),
];
