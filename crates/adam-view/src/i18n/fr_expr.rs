//! French translations (English source text, French text): expressions on knobs (knob_expr.rs).

pub const PAIRS: &[(&str, &str)] = &[
    // knob right-click menu, tooltip (lib.rs)
    ("Add expression…", "Ajouter une expression…"),
    ("Edit expression…", "Modifier l'expression…"),
    ("Remove expression", "Supprimer l'expression"),
    ("Right-click: add, edit or remove an expression", "Clic droit : ajouter, modifier ou supprimer une expression"),
    ("Expression", "Expression"),
    // expression editor (anim_ui.rs)
    ("= {} at frame {}", "= {} à l'image {}"),
    (
        "One expression, with the operators and functions of the Expression node. It reads frame, fps, time (frame / fps), curve (this setting's keys), pi, e, and other settings as Node.setting: Transform1.translate.x, Grade1.white[0], Merge1.params[0]; a setting of this node by its name alone.",
        "Une seule expression, avec les opérateurs et fonctions du nœud Expression. Elle lit frame (l'image), fps, time (frame / fps), curve (les clés de ce réglage), pi, e, et les autres réglages en Nœud.réglage : Transform1.translate.x, Grade1.white[0], Merge1.params[0] ; un réglage de ce nœud par son seul nom.",
    ),
    ("This setting in other expressions:", "Ce réglage dans d'autres expressions :"),
    // curve editor (curves_ui.rs)
    ("{} (expression)", "{} (expression)"),
    // engine messages (knob_expr.rs, expr.rs)
    ("cycle: these expressions read each other ({})", "cycle : ces expressions se lisent l'une l'autre ({})"),
    ("the result is not a number (division by zero?)", "le résultat n'est pas un nombre (division par zéro ?)"),
    ("no setting “{}”", "aucun réglage « {} »"),
    ("no setting “{}” (this node only has params[0] to params[15])", "aucun réglage « {} » (ce nœud n'a que params[0] à params[15])"),
    ("“{}” holds several values: name one, e.g. “{}.x” or “{}[0]”", "« {} » contient plusieurs valeurs : nommez-en une, par ex. « {}.x » ou « {}[0] »"),
    ("“{}” is not a number", "« {} » n'est pas un nombre"),
    ("unknown name “{}”: no node “{}”, nor a setting of this node", "nom inconnu « {} » : aucun nœud « {} », ni réglage de ce nœud"),
    ("unknown name “{}” ({})", "nom inconnu « {} » ({})"),
    ("empty expression", "expression vide"),
    ("end of expression expected (a single expression, without “name =”)", "fin d'expression attendue (une seule expression, sans « nom = »)"),
    (
        "it reads itself through other expressions (cycle), or a setting whose expression fails",
        "elle se lit elle-même à travers d'autres expressions (cycle), ou lit un réglage dont l'expression échoue",
    ),
];
