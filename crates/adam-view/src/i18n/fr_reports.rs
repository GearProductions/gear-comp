//! French translations of the reports, which the program does not post itself
//! (beta/open.rs). Its other texts are in fr_beta.rs.

pub const PAIRS: &[(&str, &str)] = &[
    ("Reports", "Rapports"),
    (
        "Gear Comp prepares the report and you post it yourself: nothing is sent without you.",
        "Gear Comp prépare le rapport et vous le publiez vous-même : rien n'est envoyé sans vous.",
    ),
    ("The report is your text and these facts, nothing else:", "Le rapport contient votre texte et ces informations, rien d'autre :"),
    (
        "Gear Comp posts nothing itself: you do, on the project's page, where issues are public.",
        "Gear Comp ne publie rien lui-même : c'est vous qui le faites, sur la page du projet, où les tickets sont publics.",
    ),
    (
        "The log is not in the report. It may contain file and folder names: save it and read it before you attach it.",
        "Le journal n'est pas dans le rapport. Il peut contenir des noms de fichiers et de dossiers : enregistrez-le et lisez-le avant de le joindre.",
    ),
    ("Copy the report", "Copier le rapport"),
    ("Save the log…", "Enregistrer le journal…"),
    ("Open the issue page", "Ouvrir la page du ticket"),
    (
        "This build names no project page: copy the report and send it to whoever gave you Gear Comp.",
        "Cette version ne désigne aucune page de projet : copiez le rapport et envoyez-le à la personne qui vous a fourni Gear Comp.",
    ),
    (
        "Opens the page in your browser with the title and the report filled in. Nothing is posted until you submit it there.",
        "Ouvre la page dans votre navigateur, avec le titre et le rapport déjà remplis. Rien n'est publié tant que vous ne validez pas sur cette page.",
    ),
    ("Report copied: paste it where you send it.", "Rapport copié : collez-le là où vous l'envoyez."),
    ("Log saved: {}", "Journal enregistré : {}"),
    ("The log was not saved: {}", "Le journal n'a pas été enregistré : {}"),
    (
        "The issue page is open in your browser. Nothing is posted until you submit it there.",
        "La page du ticket est ouverte dans votre navigateur. Rien n'est publié tant que vous ne validez pas sur cette page.",
    ),
    (
        "The issue page is open in your browser with a shortened text, and the full report is copied: paste it there. Nothing is posted until you submit it.",
        "La page du ticket est ouverte dans votre navigateur avec un texte raccourci, et le rapport complet est copié : collez-le sur cette page. Rien n'est publié tant que vous ne validez pas.",
    ),
    (
        "The browser could not be opened. Copy the report and post it on the project's page.",
        "Le navigateur n'a pas pu être ouvert. Copiez le rapport et publiez-le sur la page du projet.",
    ),
];
