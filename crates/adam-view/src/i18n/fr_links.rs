//! French translations (English source text, French text).

pub const PAIRS: &[(&str, &str)] = &[
    // links_ui.rs
    ("Duplicate as linked", "Dupliquer en lié"),
    ("Duplicate as linked: select nodes other than a Read", "Dupliquer en lié : sélectionner des nœuds autres qu'un Read"),
    ("Link to…", "Lier à…"),
    ("{} linked to {}", "{} lié à {}"),
    ("Unlink", "Délier"),
    ("The node keeps its current settings and becomes independent", "Le nœud garde ses réglages actuels et devient indépendant"),
    ("Select the master", "Sélectionner le maître"),
    ("Duplicate for another shot…", "Dupliquer pour un autre plan…"),
    ("Duplicate for another shot", "Dupliquer pour un autre plan"),
    (
        "Select a shot's branch (Read, compositing, Write): each chosen shot gets a copy reading its own render, the other nodes linked to these ones",
        "Sélectionner la branche d'un plan (Read, compositing, Write) : chaque plan choisi reçoit une copie qui lit son propre rendu, les autres nœuds liés à ceux-ci",
    ),
    ("{} linked node(s) created", "{} nœud(s) lié(s) créé(s)"),
    ("Linked to {} · {} overrides", "Lié à {} · {} réglage(s) propre(s)"),
    ("Revert all to master", "Tout reprendre du maître"),
    (
        "Settings changed here are kept (orange dot); right-click a knob's label: Revert to master",
        "Les réglages changés ici sont gardés (point orange) ; clic droit sur le nom d'un réglage : Reprendre du maître",
    ),
    ("Master of {} linked node(s)", "Maître de {} nœud(s) lié(s)"),
    ("Its changes reach every linked node, except their overridden settings", "Ses changements atteignent chaque nœud lié, sauf leurs réglages propres"),
    ("Duplicate for another shot: select the shot's branch, with its Read", "Dupliquer pour un autre plan : sélectionner la branche du plan, avec son Read"),
    ("No sibling shot folders found next to {}", "Aucun dossier de plan voisin trouvé à côté de {}"),
    (
        "Branch of {} node(s) from {} {}: each ticked shot gets a copy reading its render, the other nodes linked to these ones.",
        "Branche de {} nœud(s) de {} {} : chaque plan coché reçoit une copie qui lit son rendu, les autres nœuds liés à ceux-ci.",
    ),
    ("Select none", "Ne rien sélectionner"),
    ("no matching render", "pas de rendu correspondant"),
    ("{} (no {}: highest version used)", "{} (pas de {} : version la plus haute)"),
    ("Duplicate ({})", "Dupliquer ({})"),
    ("{} node(s) created for the other shots (linked to this branch)", "{} nœud(s) créé(s) pour les autres plans (liés à cette branche)"),
    ("{} node(s) created; {}", "{} nœud(s) créé(s) ; {}"),
    ("these nodes cannot be linked (different types, a Read, or a link cycle)", "ces nœuds ne peuvent pas être liés (types différents, un Read, ou une boucle de liens)"),
    // lib.rs (knobs of a linked node)
    ("Revert to master", "Reprendre du maître"),
];
