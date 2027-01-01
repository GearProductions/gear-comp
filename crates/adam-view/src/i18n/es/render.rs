//! Spanish translations (English source text, Spanish text): the keys of fr_render.rs.

pub const PAIRS: &[(&str, &str)] = &[
    ("EXR compression", "compresión EXR"),
    ("Lossless: none, rle, zip1, zip16, piz (and pxr24 in 16 bits). Lossy: b44, b44a, dwaa, dwab, pxr24 in 32 bits. The text metadata, time code and frame rate of the EXR read upstream are kept.", "Sin pérdida: none, rle, zip1, zip16, piz (y pxr24 en 16 bits). Con pérdida: b44, b44a, dwaa, dwab, pxr24 en 32 bits. Se conservan los metadatos de texto, el código de tiempo y la velocidad de fotogramas del EXR leído aguas arriba."),
    ("DPX 10-bit RGB (no alpha: the image over black); time code and frame rate from the EXR read upstream.", "DPX RGB de 10 bits (sin alfa: la imagen sobre negro); código de tiempo y velocidad de fotogramas del EXR leído aguas arriba."),
    ("JPEG 8-bit, quality 95 (no alpha: the image over black).", "JPEG de 8 bits, calidad 95 (sin alfa: la imagen sobre negro)."),
    ("Video: one file for the whole range, frames in order, no frame number in its name. The display / view below (or the output colourspace) is applied, then the image is encoded in YCbCr (video range) and tagged with that display's colours.", "Vídeo: un solo archivo para todo el rango, fotogramas en orden, sin número de fotograma en el nombre. Se aplica la pantalla / vista de abajo (o el espacio de color de salida); después, la imagen se codifica en YCbCr (rango de vídeo) y se etiqueta con los colores de esa pantalla."),
    ("Alpha kept (straight).", "Alfa conservado (no premultiplicado)."),
    ("No alpha: the image over black.", "Sin alfa: la imagen sobre negro."),
    ("H.264 for review: the first encoder this machine has among NVIDIA NVENC, Apple VideoToolbox, AMD AMF, Intel Quick Sync, Windows Media Foundation and OpenH264.", "H.264 para revisión: el primer codificador que tenga este equipo entre NVIDIA NVENC, Apple VideoToolbox, AMD AMF, Intel Quick Sync, Windows Media Foundation y OpenH264."),
    ("Not available on this machine: {}", "No disponible en este equipo: {}"),
    ("Farm: render a video Write in one task (it cannot be split into chunks).", "Granja: renderizar un Write de vídeo en una sola tarea (no se puede dividir en bloques)."),
    ("Render finished: {} ({} frames, encoder {})", "Render terminado: {} ({} fotogramas, codificador {})"),
    ("Encoding the frame into the video…", "Codificando el fotograma en el vídeo…"),
    ("The agent's render was refused: it would replace existing files", "Se rechazó el render del agente: reemplazaría archivos existentes"),
];
