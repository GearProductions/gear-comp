//! French translations of the graphics card's failures (device lost, emergency copy, restart).

pub const PAIRS: &[(&str, &str)] = &[
    ("Gear Comp cannot draw the window", "Gear Comp ne peut plus afficher la fenêtre"),
    (
        "The window lost its software renderer during startup.",
        "Le moteur de rendu logiciel de la fenêtre a cessé de fonctionner au démarrage.",
    ),
    ("The window lost its software renderer.", "Le moteur de rendu logiciel de la fenêtre a cessé de fonctionner."),
    (
        "If you have a graphics card, launch gear-comp with GEAR_COMP_GPU=0. To render Write nodes without a window, try gear-comp --gpu cpu.",
        "Si vous avez une carte graphique, lancez gear-comp avec GEAR_COMP_GPU=0. Pour calculer les sorties des nœuds Write sans ouvrir de fenêtre, essayez gear-comp --gpu cpu.",
    ),
    (
        "The graphics driver reported an unexpected error. The session log identifies the active device and driver.",
        "Le pilote graphique a signalé une erreur inattendue. Le journal de session indique le périphérique et le pilote utilisés.",
    ),
    ("Gear Comp lost the graphics card", "Gear Comp a perdu la carte graphique"),
    ("A copy of your scene was saved to:\n{}", "Une copie de votre scène a été enregistrée dans :\n{}"),
    ("none of note", "aucun notable"),
    (
        "The graphics card's memory was almost full ({} of {} GB in use; other programs: {}). When the card runs out of memory, the graphics driver can take it away from a program.",
        "La mémoire de la carte graphique était presque pleine ({} Go sur {} utilisés ; autres programmes : {}). Quand la carte manque de mémoire, le pilote graphique peut la retirer à un programme.",
    ),
    (
        "Another program was using the graphics card heavily at that moment: {}. Very heavy work in another program can make the graphics driver take the card away from Gear Comp.",
        "Un autre programme utilisait intensément la carte graphique à ce moment : {}. Un travail très lourd dans un autre programme peut amener le pilote graphique à retirer la carte à Gear Comp.",
    ),
    (
        "The graphics driver stopped answering or was reset. This can follow a very long computation on the card (for example a Kernel node with a huge loop), a driver update, or a driver or hardware problem.",
        "Le pilote graphique a cessé de répondre ou a été réinitialisé. Cela peut suivre un calcul très long sur la carte (par exemple un nœud Kernel avec une boucle énorme), une mise à jour du pilote, ou un problème du pilote ou du matériel.",
    ),
    ("Gear Comp cannot use the card any more until it restarts.", "Gear Comp ne peut plus utiliser la carte avant d'être redémarré."),
    ("If you can, close or pause {} before restarting.", "Si possible, fermez ou mettez en pause {} avant de redémarrer."),
    ("Technical details: {}", "Détails techniques : {}"),
    ("Graphics card memory almost full ({} of {} GB). Save your scene.", "Mémoire de la carte graphique presque pleine ({} Go sur {}). Enregistrez votre scène."),
    ("{} is using the graphics card heavily ({} %). Save your scene.", "{} utilise intensément la carte graphique ({} %). Enregistrez votre scène."),
    (
        "Other programs already use {} GB of the graphics card: Gear Comp keeps {} GB for its images this session instead of {} GB. Close them and restart Gear Comp to get it all back.",
        "D'autres programmes utilisent déjà {} Go de la carte graphique : Gear Comp garde {} Go pour ses images pendant cette session au lieu de {} Go. Fermez-les et redémarrez Gear Comp pour tout récupérer.",
    ),
    ("The emergency copy could not be written: {}", "La copie de secours n'a pas pu être écrite : {}"),
    ("Restart Gear Comp now? The scene opens again with its unsaved changes.", "Redémarrer Gear Comp maintenant ? La scène se rouvre avec ses modifications non enregistrées."),
    ("Restart Gear Comp now? The scene opens again.", "Redémarrer Gear Comp maintenant ? La scène se rouvre."),
    ("Restart Gear Comp", "Redémarrer Gear Comp"),
    ("Yes restarts Gear Comp, No closes it.", "Oui redémarre Gear Comp, Non le ferme."),
    ("Graphics card error: {}", "Erreur de la carte graphique : {}"),
    ("Gear Comp could not be restarted: {}", "Gear Comp n'a pas pu être redémarré : {}"),
    (
        "Scene recovered from the emergency copy {} after the graphics card was lost: save it to keep the changes.",
        "Scène récupérée de la copie de secours {} après la perte de la carte graphique : enregistrez-la pour garder les modifications.",
    ),
];
