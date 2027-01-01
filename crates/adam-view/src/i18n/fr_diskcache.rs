//! French of the DiskCache node (disk_cache_ui.rs, its Settings section, its Precache job, the
//! engine's and gear-comp's messages about it).

pub const PAIRS: &[(&str, &str)] = &[
    ("Cache", "Cache"),
    (
        "Stores the image computed above this node on disk, frame by frame and without loss, and reads it back instead of computing it again. Anything changed above gives a new image, computed and stored again: nothing to purge by hand.",
        "Garde sur disque l'image calculée au-dessus de ce nœud, image par image et sans perte, et la relit au lieu de la recalculer. Tout changement au-dessus donne une nouvelle image, recalculée et gardée à nouveau : rien à purger à la main.",
    ),
    ("Reads the input live, as if the node were not there: nothing read from or written to disk.", "Lit l'entrée en direct, comme si le nœud n'était pas là : rien n'est lu ni écrit sur le disque."),
    ("precache every layer", "précalculer tous les calques"),
    (
        "Precache stores every layer of the input, not only rgba (the other layers are otherwise stored as they are viewed).",
        "Le précalcul garde tous les calques de l'entrée, pas seulement rgba (sinon les autres calques sont gardés à mesure qu'ils sont vus).",
    ),
    ("The DiskCache folder is off: set one in Settings.", "Le dossier des DiskCache est désactivé : choisissez-en un dans les Réglages."),
    ("Frames {} to {}: {} / {} cached ({} at full resolution)", "Images {} à {} : {} / {} en cache ({} en pleine résolution)"),
    ("This node: {} GB on disk · folder: {} GB", "Ce nœud : {} Go sur le disque · dossier : {} Go"),
    ("Frames {} to {}", "Images {} à {}"),
    ("Folder: {}", "Dossier : {}"),
    ("Settings > DiskCache nodes: the folder and its maximum size.", "Réglages > Nœuds DiskCache : le dossier et sa taille maximale."),
    ("Precaching: {} computed, {} already cached", "Précalcul : {} calculées, {} déjà en cache"),
    ("Precache waiting for its turn (Renders panel)", "Précalcul en attente de son tour (panneau Rendus)"),
    ("Precache", "Précalculer"),
    (
        "Computes every frame of the range at full resolution in the background (its own process, progress in the Renders panel) and stores it.",
        "Calcule chaque image de la plage en pleine résolution en arrière-plan (son propre processus, progression dans le panneau Rendus) et la garde.",
    ),
    ("Clear cache", "Vider le cache"),
    ("Removes the frames this node stored (they are computed again when needed).", "Supprime les images gardées par ce nœud (elles seront recalculées au besoin)."),
    ("Connect the input whose image is to be stored.", "Branchez l'entrée dont l'image doit être gardée."),
    // Settings
    ("DiskCache nodes", "Nœuds DiskCache"),
    ("Frames a DiskCache node stored, read back instead of computing what is above it again.", "Images gardées par les nœuds DiskCache, relues au lieu de recalculer ce qui est au-dessus."),
    (
        "Removes every frame the DiskCache nodes stored in this folder (they are computed again when needed).",
        "Supprime toutes les images gardées par les nœuds DiskCache dans ce dossier (elles seront recalculées au besoin).",
    ),
    // the window
    ("Precache of {} finished: {} frame(s) computed, {} already cached", "Précalcul de {} terminé : {} image(s) calculée(s), {} déjà en cache"),
    ("Precache of {} cancelled after {} frame(s)", "Précalcul de {} annulé après {} image(s)"),
    ("Precache of {} failed: {}", "Échec du précalcul de {} : {}"),
    ("{}: its cached frames removed ({} GB)", "{} : ses images en cache supprimées ({} Go)"),
    ("Precache: save the scene first (the render reads a copy beside it)", "Précalcul : enregistrez d'abord la scène (le rendu lit une copie à côté)"),
    ("Precache of {} queued: frames {} to {} (Renders panel)", "Précalcul de {} en file : images {} à {} (panneau Rendus)"),
    ("{} (precache)", "{} (précalcul)"),
    // the engine and gear-comp (t_dyn)
    ("the DiskCache folder is off (Settings)", "le dossier des DiskCache est désactivé (Réglages)"),
    ("{}: the node is disabled or bypassed", "{} : le nœud est désactivé ou en bypass"),
    ("{}: tile {} does not fit in video memory even alone", "{} : la tuile {} ne tient pas en mémoire vidéo, même seule"),
    (
        "{}: frame {} computed but not written to {} (folder full or not writable?)",
        "{} : image {} calculée mais pas écrite dans {} (dossier plein ou non inscriptible ?)",
    ),
    ("no DiskCache node named \"{}\" (DiskCache nodes: {})", "aucun nœud DiskCache nommé « {} » (nœuds DiskCache : {})"),
];
