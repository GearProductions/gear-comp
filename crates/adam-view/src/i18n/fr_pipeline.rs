//! French translations (English source text, French text): paths, sequences, scene versions.

pub const PAIRS: &[(&str, &str)] = &[
    // File menu, shortcuts
    ("Save new version", "Enregistrer une nouvelle version"),
    ("{} already exists: not overwritten", "{} existe déjà : non remplacé"),
    ("save a new version (_v001 → _v002)", "enregistrer une nouvelle version (_v001 → _v002)"),
    // Settings: share table
    ("Paths", "Chemins"),
    ("Trusted network machines, besides those of the table (names or addresses, one per line). A scene path to any other machine is not opened: a scene from outside could otherwise send your name or your Windows credentials to it.", "Machines réseau de confiance, en plus de celles du tableau (noms ou adresses, une par ligne). Un chemin de scène vers une autre machine n'est pas ouvert : une scène venue de l'extérieur pourrait sinon lui envoyer votre nom ou vos identifiants Windows."),
    ("GEAR_COMP_TRUSTED_HOSTS is set: its machines are trusted too.", "GEAR_COMP_TRUSTED_HOSTS est défini : ses machines sont aussi de confiance."),
    ("{}: the network machine {} is not a trusted share (Settings › Paths), not opened", "{} : la machine réseau {} n'est pas un partage de confiance (Réglages › Chemins), non ouvert"),
    ("Shared drives named differently on other systems, one per line: Windows=Linux (X:/=/mnt/share/).", "Partages nommés autrement sur d'autres systèmes, un par ligne : Windows=Linux (X:/=/mnt/share/)."),
    ("Each line opens the side that does not exist on this computer as the side that does. Empty: the studio's default, if any.", "Chaque ligne ouvre le côté qui n'existe pas sur cet ordinateur comme le côté qui existe. Vide : celle du studio, s'il y en a une."),
    ("GEAR_COMP_PATH_MAP is set: its entries come first.", "GEAR_COMP_PATH_MAP est défini : ses entrées passent en premier."),
    // Read: frame range and missing frames
    ("Frame range", "Plage d'images"),
    ("first frame", "première image"),
    ("last frame", "dernière image"),
    ("Unchecked: the frames found in the files", "Décoché : les images trouvées dans les fichiers"),
    ("from the files: {}", "d'après les fichiers : {}"),
    ("no frame found", "aucune image trouvée"),
    ("frame offset", "décalage d'images"),
    ("Frame f of the timeline shows frame f − offset of the files", "L'image f de la timeline montre l'image f − décalage des fichiers"),
    ("before the range", "avant la plage"),
    ("after the range", "après la plage"),
    ("hold the first / last frame", "garder la première / dernière image"),
    ("loop", "boucler"),
    ("bounce (back and forth)", "aller-retour"),
    ("black", "noir"),
    ("missing frame", "image manquante"),
    ("hold the frame before", "garder l'image précédente"),
    ("nearest frame", "image la plus proche"),
    ("error (the render fails)", "erreur (le rendu échoue)"),
    // engine messages (missing files and frames)
    ("{}: frame {} missing", "{} : image {} manquante"),
    ("{}: file missing", "{} : fichier manquant"),
    ("{}: no frame found", "{} : aucune image trouvée"),
    // graph: node of a newer Gear Comp
    ("Node type unknown to this version of Gear Comp: {} (kept as it is; its first input passes through)", "Type de nœud inconnu de cette version de Gear Comp : {} (gardé tel quel ; sa première entrée passe au travers)"),
];
