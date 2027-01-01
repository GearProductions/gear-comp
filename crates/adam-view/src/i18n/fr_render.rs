//! French translations of the render settings (Write formats, farm render).

pub const PAIRS: &[(&str, &str)] = &[
    ("EXR compression", "compression EXR"),
    (
        "Lossless: none, rle, zip1, zip16, piz (and pxr24 in 16 bits). Lossy: b44, b44a, dwaa, dwab, pxr24 in 32 bits. The text metadata, time code and frame rate of the EXR read upstream are kept.",
        "Sans perte : none, rle, zip1, zip16, piz (et pxr24 en 16 bits). Avec perte : b44, b44a, dwaa, dwab, pxr24 en 32 bits. Les métadonnées texte, le timecode et la cadence de l'EXR lu en amont sont conservés.",
    ),
    ("DPX 10-bit RGB (no alpha: the image over black); time code and frame rate from the EXR read upstream.", "DPX 10 bits RVB (sans alpha : l'image sur fond noir) ; timecode et cadence de l'EXR lu en amont."),
    ("JPEG 8-bit, quality 95 (no alpha: the image over black).", "JPEG 8 bits, qualité 95 (sans alpha : l'image sur fond noir)."),
    (
        "Video: one file for the whole range, frames in order, no frame number in its name. The display / view below (or the output colourspace) is applied, then the image is encoded in YCbCr (video range) and tagged with that display's colours.",
        "Vidéo : un seul fichier pour toute la plage, images dans l'ordre, sans numéro d'image dans son nom. L'affichage / la vue ci-dessous (ou l'espace colorimétrique de sortie) est appliqué, puis l'image est encodée en YCbCr (plage vidéo) et marquée avec les couleurs de cet affichage.",
    ),
    ("Alpha kept (straight).", "Alpha conservé (non prémultiplié)."),
    ("No alpha: the image over black.", "Sans alpha : l'image sur fond noir."),
    (
        "H.264 for review: the first encoder this machine has among NVIDIA NVENC, Apple VideoToolbox, AMD AMF, Intel Quick Sync, Windows Media Foundation and OpenH264.",
        "H.264 pour la revue : le premier encodeur disponible sur cette machine parmi NVIDIA NVENC, Apple VideoToolbox, AMD AMF, Intel Quick Sync, Windows Media Foundation et OpenH264.",
    ),
    ("Not available on this machine: {}", "Indisponible sur cette machine : {}"),
    ("Farm: render a video Write in one task (it cannot be split into chunks).", "Ferme : rendre un Write vidéo en une seule tâche (il ne peut pas être découpé en morceaux)."),
    ("Render finished: {} ({} frames, encoder {})", "Rendu terminé : {} ({} images, encodeur {})"),
    ("Encoding the frame into the video…", "Encodage de l'image dans la vidéo…"),
    ("The agent's render was refused: it would replace existing files", "Le rendu demandé par l'agent a été refusé : il remplacerait des fichiers existants"),
];
