//! French translations of the background renders (Renders panel, Render menu, render_queue.rs)
//! and of the Write's own range, skip of frames on disk and read back (lib.rs).

pub const PAIRS: &[(&str, &str)] = &[
    // Render menu
    ("Render {} in the background", "Rendre {} en arrière-plan"),
    ("Render all Writes in the background", "Rendre tous les Write en arrière-plan"),
    ("Renders panel", "Panneau Rendus"),
    ("Renders", "Rendus"),
    // starting a background render
    ("Background render: no Write node in the scene", "Rendu en arrière-plan : aucun nœud Write dans la scène"),
    ("Background render: save the scene first (the render reads a copy beside it)", "Rendu en arrière-plan : enregistrez d'abord la scène (le rendu lit une copie placée à côté)"),
    ("Background render: the scene copy could not be written: {}", "Rendu en arrière-plan : la copie de la scène n'a pu être écrite : {}"),
    ("{} background render(s) queued: see the Renders panel", "{} rendu(s) en arrière-plan en file : voir le panneau Rendus"),
    ("Background render of {} finished: {} frame(s) written, {} already on disk → {}", "Rendu en arrière-plan de {} terminé : {} image(s) écrite(s), {} déjà sur le disque → {}"),
    ("Background render of {} finished: {} frame(s) → {}", "Rendu en arrière-plan de {} terminé : {} image(s) → {}"),
    ("Background render of {} cancelled after {} frame(s)", "Rendu en arrière-plan de {} annulé après {} image(s)"),
    (
        "not enough graphics card memory ({} GB could be freed, {} GB needed): close the programs using the card, or render in this window (Render menu)",
        "mémoire de la carte graphique insuffisante ({} Go libérables, {} Go nécessaires) : fermez les programmes qui utilisent la carte, ou faites le rendu dans cette fenêtre (menu Rendu)",
    ),
    ("Background render of {} failed: {}", "Échec du rendu en arrière-plan de {} : {}"),
    // Renders panel
    (
        "No background render yet. Render menu: “Render … in the background” renders a Write here while you keep working.",
        "Aucun rendu en arrière-plan pour l'instant. Menu Rendu : « Rendre … en arrière-plan » rend un Write ici pendant que vous continuez à travailler.",
    ),
    ("{} rendering · {} waiting · {} finished", "{} en cours · {} en attente · {} terminé(s)"),
    ("Remove finished", "Retirer les terminés"),
    ("frames {} to {}", "images {} à {}"),
    ("waiting", "en attente"),
    ("rendering…", "rendu en cours…"),
    ("done ({} already on disk)", "terminé ({} déjà sur le disque)"),
    ("done", "terminé"),
    ("failed", "échoué"),
    ("cancelled", "annulé"),
    ("{} / {} frames", "{} / {} images"),
    ("Open folder", "Ouvrir le dossier"),
    ("Opens the output folder in the file manager (the last frame written selected)", "Ouvre le dossier de sortie dans le gestionnaire de fichiers (la dernière image écrite sélectionnée)"),
    // gear-comp's own words, shown in the panel
    ("Missing input: {}", "Entrée manquante : {}"),
    ("exit code {}", "code de sortie {}"),
    ("stopped before the end", "arrêté avant la fin"),
    ("cannot start {}: {}", "impossible de lancer {} : {}"),
    // quitting with renders in the background
    ("Quit Gear Comp?", "Quitter Gear Comp ?"),
    ("A render is running. Quit anyway?", "Un rendu est en cours. Quitter quand même ?"),
    ("The render in progress stops when Gear Comp closes.", "Le rendu en cours s'arrête à la fermeture de Gear Comp."),
    (
        "{} background render(s) in progress: they continue on their own after Gear Comp closes (the Renders panel will not show them again).",
        "{} rendu(s) en arrière-plan en cours : ils continuent seuls après la fermeture de Gear Comp (le panneau Rendus ne les montrera plus).",
    ),
    ("{} render(s) waiting in the queue will not start.", "{} rendu(s) en attente dans la file ne démarreront pas."),
    // Write: its own range, skip of frames on disk, read back
    ("Custom range", "Plage personnalisée"),
    ("Render writes frame {}", "Le rendu écrit l'image {}"),
    ("Render writes frames {} to {} ({} frames)", "Le rendu écrit les images {} à {} ({} images)"),
    (
        "The scene's frame rate, the timeline's too: a video clip is encoded at it, EXR and DPX files carry it. An EXR read upstream that has its own rate passes that one on.",
        "La cadence de la scène, celle de la timeline aussi : un clip vidéo est encodé à cette cadence, les fichiers EXR et DPX la portent. Un EXR lu en amont qui a sa propre cadence transmet la sienne.",
    ),
    (
        "Custom range: “Render” writes these frames, whatever the in / out points; gear-comp uses them too when it is given no frame list. Without #### in the name, .#### is added.",
        "Plage personnalisée : « Rendre » écrit ces images, quels que soient les points in / out ; gear-comp les utilise aussi quand on ne lui donne pas de liste d'images. Sans #### dans le nom, .#### est ajouté.",
    ),
    ("first", "première"),
    ("last", "dernière"),
    ("(rendered from the lower to the higher)", "(rendues de la plus petite à la plus grande)"),
    ("skip frames already on disk", "sauter les images déjà sur le disque"),
    (
        "A frame whose file is already there (and not empty) is left as it is: a stopped render resumes where it was, in the interface, in the background or on the farm. A video clip is skipped as a whole.",
        "Une image dont le fichier existe déjà (et n'est pas vide) est laissée telle quelle : un rendu interrompu reprend où il en était, dans l'interface, en arrière-plan ou sur la ferme. Un clip vidéo est sauté en entier.",
    ),
    ("Read back output", "Relire la sortie"),
    (
        "A Read node of this output beside the Write (the frames written so far), to check or reuse the render. Nothing is created while no frame is on disk.",
        "Un nœud Read de cette sortie à côté du Write (les images écrites jusqu'ici), pour vérifier ou réutiliser le rendu. Rien n'est créé tant qu'aucune image n'est sur le disque.",
    ),
    ("Nothing to read back yet: no frame of {} on disk", "Rien à relire pour l'instant : aucune image de {} sur le disque"),
    ("Read back: {}", "Relecture : {}"),
    // the render card
    ("{} frame(s) already on disk, skipped", "{} image(s) déjà sur le disque, sautée(s)"),
    ("Render: every frame of {} was already on disk ({} skipped)", "Rendu : toutes les images de {} étaient déjà sur le disque ({} sautées)"),
    ("Render finished: frames up to {} ({} already on disk, skipped)", "Rendu terminé : images jusqu'à {} ({} déjà sur le disque, sautées)"),
    // keep source where the mask is 0 (Write)
    ("keep source where mask is 0", "garder la source là où le masque vaut 0"),
    ("Where the mask input is exactly 0, the file of the Read on the source input is written back with its own samples, bit for bit (the image is computed in half float: a 16-bit plate written again is otherwise a few levels off). Elsewhere the computed image, soft mask edges included. PNG 8 / 16-bit and TIFF 16-bit outputs, the source of the same size, bit depth and RGBA channels; give the Write the encoding the Read decodes (sRGB (texture) for an sRGB plate).", "Là où l'entrée mask vaut exactement 0, le fichier du Read branché sur l'entrée source est réécrit avec ses propres échantillons, bit pour bit (l'image est calculée en demi-flottant : une plaque 16 bits réécrite est sinon décalée de quelques niveaux). Ailleurs, l'image calculée, bords doux du masque compris. Sorties PNG 8 / 16 bits et TIFF 16 bits, la source de même taille, même profondeur et en canaux RGBA ; donnez au Write l'encodage que le Read décode (sRGB (texture) pour une plaque sRGB)."),
    ("Keep source: integer outputs only (PNG 8 / 16-bit, TIFF 16-bit)", "Garder la source : sorties entières seulement (PNG 8 / 16 bits, TIFF 16 bits)"),
    ("Connect the source input (the Read of the original file) and the mask input (what changed).", "Branchez l'entrée source (le Read du fichier d'origine) et l'entrée mask (ce qui a changé)."),
    // Render > Send to farm… (farm_ui.rs): a render queue on shared storage
    ("Send to farm…", "Envoyer à la ferme…"),
    ("Send to farm", "Envoyer à la ferme"),
    ("auto: the first card with enough free memory", "auto : la première carte ayant assez de mémoire libre"),
    ("card {}", "carte {}"),
    (
        "Send to farm: save the scene first (a render machine renders the scene's file)",
        "Envoyer à la ferme : enregistrez d'abord la scène (une machine de rendu rend le fichier de la scène)",
    ),
    ("Send to farm: choose the queue folder", "Envoyer à la ferme : choisissez le dossier de la file"),
    ("Send to farm: tick at least one Write", "Envoyer à la ferme : cochez au moins un Write"),
    ("Sent to the farm: job {}", "Envoyé à la ferme : job {}"),
    ("Send to farm: {}", "Envoyer à la ferme : {}"),
    ("Queue folder", "Dossier de la file"),
    (
        "A folder on shared storage that the render machines watch (gear-comp --worker <folder>). Use a network path: a drive letter may not exist on the render machine.",
        "Un dossier sur le stockage partagé que surveillent les machines de rendu (gear-comp --worker <dossier>). Utilisez un chemin réseau : une lettre de lecteur peut ne pas exister sur la machine de rendu.",
    ),
    ("Writes", "Nœuds Write"),
    (
        "1001-1100, 1001-1100x2 (every 2nd), 1001,1005,1010-1020; empty: each Write's own range",
        "1001-1100, 1001-1100x2 (une sur 2), 1001,1005,1010-1020 ; vide : la plage propre à chaque Write",
    ),
    ("Device", "Carte graphique"),
    ("Minimum free memory", "Mémoire libre minimale"),
    ("The job waits in the queue until a card has this much memory free", "Le job attend dans la file qu'une carte ait autant de mémoire libre"),
    ("Jobs", "Jobs"),
    ("No job in this queue yet.", "Aucun job dans cette file pour l'instant."),
    ("on {}", "sur {}"),
    ("Workers", "Machines de rendu"),
    (
        "No render machine has joined this queue yet: start gear-comp --worker <folder> on one.",
        "Aucune machine de rendu n'a encore rejoint cette file : lancez gear-comp --worker <dossier> sur l'une d'elles.",
    ),
    ("card {}: {} MB free", "carte {} : {} Mo libres"),
    ("{} · seen {} s ago · {}", "{} · vue il y a {} s · {}"),
    (
        "the scene is on a drive letter, which a render machine may not have: save it on a network path (//server/share/…) or map the drive in Settings > Paths",
        "la scène est sur une lettre de lecteur, qu'une machine de rendu peut ne pas avoir : enregistrez-la sur un chemin réseau (//server/share/…) ou associez le lecteur dans Préférences > Chemins",
    ),
];
