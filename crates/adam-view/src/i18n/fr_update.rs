//! French translations of the update from the program (update_ui.rs) and of its setting. The
//! notice's first texts ("Gear Comp {} is available", "Download", "Hide") are in fr_beta.rs.

pub const PAIRS: &[(&str, &str)] = &[
    ("Update now", "Mettre à jour"),
    ("Install and restart", "Installer et redémarrer"),
    ("Gear Comp {} is ready to install", "Gear Comp {} est prêt à être installé"),
    (
        "Downloads the installer ({} MB), checks that it is signed by “{}” as this copy of Gear Comp is, then offers to install it. You can go on working meanwhile.",
        "Télécharge l'installeur ({} Mo), vérifie qu'il est signé par « {} » comme cette copie de Gear Comp, puis propose de l'installer. Vous pouvez continuer à travailler pendant ce temps.",
    ),
    (
        "Gear Comp asks about unsaved changes, closes, the installer replaces this version, and Gear Comp starts again.",
        "Gear Comp demande quoi faire des modifications non enregistrées, se ferme, l'installeur remplace cette version, puis Gear Comp redémarre.",
    ),
    ("Opens the release's page in the browser.", "Ouvre la page de la version dans le navigateur."),
    ("Checking the download…", "Vérification du téléchargement…"),
    ("{} of {} MB", "{} sur {} Mo"),
    ("Stops the download. What was received is kept for the next time.", "Arrête le téléchargement. Ce qui a été reçu est gardé pour la prochaine fois."),
    ("This release has no installer Gear Comp can take from here: its page has the files.", "Cette version n'a pas d'installeur que Gear Comp puisse prendre d'ici : sa page contient les fichiers."),
    (
        "This copy of Gear Comp was not put here by its installer (a portable folder, a build): the installer would update another copy. The release's page has the files.",
        "Cette copie de Gear Comp n'a pas été mise ici par son installeur (un dossier portable, une compilation) : l'installeur mettrait à jour une autre copie. La page de la version contient les fichiers.",
    ),
    (
        "This copy of Gear Comp is not signed by its publisher, so it cannot check that an installer comes from the same publisher, and runs none. The release's page has the files.",
        "Cette copie de Gear Comp n'est pas signée par son éditeur : elle ne peut donc pas vérifier qu'un installeur vient du même éditeur, et n'en lance aucun. La page de la version contient les fichiers.",
    ),
    (
        "Windows does not accept the signature of this copy of Gear Comp ({}), so it cannot check that an installer comes from the same publisher, and runs none. The release's page has the files.",
        "Windows n'accepte pas la signature de cette copie de Gear Comp ({}) : elle ne peut donc pas vérifier qu'un installeur vient du même éditeur, et n'en lance aucun. La page de la version contient les fichiers.",
    ),
    (
        "The download stopped ({}). What was received is kept: Try again goes on from there.",
        "Le téléchargement s'est arrêté ({}). Ce qui a été reçu est gardé : Réessayer reprend à cet endroit.",
    ),
    ("The server refused the download (answer {}).", "Le serveur a refusé le téléchargement (réponse {})."),
    ("The server sent more than the release announces: nothing was kept.", "Le serveur a envoyé plus que ce que la version annonce : rien n'a été gardé."),
    ("Not enough room on the disk for the download: {} MB are needed in {}.", "Pas assez de place sur le disque pour le téléchargement : il faut {} Mo dans {}."),
    ("The download could not be written: {}", "Le téléchargement n'a pas pu être écrit : {}"),
    ("The downloaded installer cannot be read: {}", "L'installeur téléchargé ne peut pas être lu : {}"),
    (
        "The downloaded file is not the size the release announces ({} bytes, not {}): it was removed and not run.",
        "Le fichier téléchargé n'a pas la taille que la version annonce ({} octets, et non {}) : il a été supprimé sans être lancé.",
    ),
    (
        "The downloaded file does not match the checksum of the release: it was removed and not run.",
        "Le fichier téléchargé ne correspond pas à la somme de contrôle de la version : il a été supprimé sans être lancé.",
    ),
    ("The downloaded installer is not signed: it was removed and not run.", "L'installeur téléchargé n'est pas signé : il a été supprimé sans être lancé."),
    (
        "Windows does not accept the downloaded installer's signature ({}): it was removed and not run.",
        "Windows n'accepte pas la signature de l'installeur téléchargé ({}) : il a été supprimé sans être lancé.",
    ),
    (
        "The downloaded installer is signed by “{}”, and this copy of Gear Comp by “{}”: it was removed and not run.",
        "L'installeur téléchargé est signé par « {} », et cette copie de Gear Comp par « {} » : il a été supprimé sans être lancé.",
    ),
    ("The installer could not be started: {}", "L'installeur n'a pas pu être lancé : {}"),
    ("Quit Gear Comp and install the update?", "Quitter Gear Comp et installer la mise à jour ?"),
    ("Check for updates at startup", "Chercher les mises à jour au démarrage"),
    (
        "Once per launch, Gear Comp reads the list of its releases on the project's page, and tells you when a newer one is there. The request carries Gear Comp's version and nothing else about you or this computer. Off: no request is made.",
        "Une fois par lancement, Gear Comp lit la liste de ses versions sur la page du projet, et vous prévient quand une plus récente s'y trouve. La requête porte la version de Gear Comp et rien d'autre sur vous ou sur cet ordinateur. Décoché : aucune requête n'est faite.",
    ),
];
