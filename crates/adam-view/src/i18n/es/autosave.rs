//! Spanish translations (English source text, Spanish text): the keys of fr_autosave.rs.

pub const PAIRS: &[(&str, &str)] = &[
    ("Gear Comp did not close properly", "Gear Comp no se cerró correctamente"),
    ("A newer backup of this scene was found", "Se encontró una copia de seguridad más reciente de esta escena"),
    ("Restore the unsaved scene from {}?", "¿Restaurar la escena no guardada del {}?"),
    ("A backup of {} from {} is newer than the saved file ({}). Restore it?", "Una copia de seguridad de {} del {} es más reciente que el archivo guardado ({}). ¿Restaurarla?"),
    ("Restore", "Restaurar"),
    ("Delete backup", "Eliminar la copia de seguridad"),
    ("Restore backup", "Restaurar la copia de seguridad"),
    ("{} is also open elsewhere ({}). Its backup there is left untouched.", "{} también está abierto en otro lugar ({}). Su copia de seguridad allí no se modifica."),
    ("Open saved file", "Abrir el archivo guardado"),
    ("Scene restored from the backup of {}. Save to keep the changes.", "Escena restaurada desde la copia de seguridad del {}. Guardar para conservar los cambios."),
    ("The backup {} cannot be read: {}", "No se puede leer la copia de seguridad {}: {}"),
    ("{} was kept, renamed {}.", "Se conservó {}, con el nombre {}."),
    ("\n\nBackup (less than a minute old), offered at the next start:\n{}", "\n\nCopia de seguridad (de hace menos de un minuto), ofrecida en el próximo inicio:\n{}"),
];
