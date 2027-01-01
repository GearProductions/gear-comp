//! French translations of the scene backups and their restore (backup.rs).

pub const PAIRS: &[(&str, &str)] = &[
    ("Gear Comp did not close properly", "Gear Comp ne s'est pas fermé correctement"),
    ("A newer backup of this scene was found", "Une sauvegarde plus récente de cette scène a été trouvée"),
    ("Restore the unsaved scene from {}?", "Restaurer la scène non enregistrée du {} ?"),
    (
        "A backup of {} from {} is newer than the saved file ({}). Restore it?",
        "Une sauvegarde de {} datée du {} est plus récente que le fichier enregistré ({}). La restaurer ?",
    ),
    ("Restore", "Restaurer"),
    ("Delete backup", "Supprimer la sauvegarde"),
    ("Restore backup", "Restaurer la sauvegarde"),
    (
        "{} is also open elsewhere ({}). Its backup there is left untouched.",
        "{} est aussi ouvert ailleurs ({}). Sa sauvegarde là-bas n'est pas touchée.",
    ),
    ("Open saved file", "Ouvrir le fichier enregistré"),
    (
        "Scene restored from the backup of {}. Save to keep the changes.",
        "Scène restaurée depuis la sauvegarde du {}. Enregistrez pour garder les modifications.",
    ),
    ("The backup {} cannot be read: {}", "La sauvegarde {} est illisible : {}"),
    ("{} was kept, renamed {}.", "{} a été gardé, renommé {}."),
    (
        "\n\nBackup (less than a minute old), offered at the next start:\n{}",
        "\n\nSauvegarde de secours (moins d'une minute), proposée au prochain démarrage :\n{}",
    ),
];
