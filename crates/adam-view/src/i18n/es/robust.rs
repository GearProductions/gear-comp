//! Spanish translations (English source text, Spanish text): the keys of fr_robust.rs.

pub const PAIRS: &[(&str, &str)] = &[
    ("Gear Comp cannot draw the window", "Gear Comp no puede dibujar la ventana"),
    (
        "The window lost its software renderer during startup.",
        "El renderizador por software de la ventana dejó de funcionar durante el inicio.",
    ),
    ("The window lost its software renderer.", "El renderizador por software de la ventana dejó de funcionar."),
    (
        "If you have a graphics card, launch gear-comp with GEAR_COMP_GPU=0. To render Write nodes without a window, try gear-comp --gpu cpu.",
        "Si dispone de una tarjeta gráfica, inicie gear-comp con GEAR_COMP_GPU=0. Para renderizar los nodos Write sin abrir una ventana, pruebe gear-comp --gpu cpu.",
    ),
    (
        "The graphics driver reported an unexpected error. The session log identifies the active device and driver.",
        "El controlador gráfico informó de un error inesperado. El registro de la sesión indica el dispositivo y el controlador activos.",
    ),
    ("Gear Comp lost the graphics card", "Gear Comp perdió la tarjeta gráfica"),
    ("A copy of your scene was saved to:\n{}", "Se guardó una copia de la escena en:\n{}"),
    ("none of note", "ninguno destacable"),
    ("The graphics card's memory was almost full ({} of {} GB in use; other programs: {}). When the card runs out of memory, the graphics driver can take it away from a program.", "La memoria de la tarjeta gráfica estaba casi llena ({} de {} GB en uso; otros programas: {}). Cuando la tarjeta se queda sin memoria, el controlador gráfico puede retirársela a un programa."),
    ("Another program was using the graphics card heavily at that moment: {}. Very heavy work in another program can make the graphics driver take the card away from Gear Comp.", "Otro programa usaba intensamente la tarjeta gráfica en ese momento: {}. Un trabajo muy pesado en otro programa puede hacer que el controlador gráfico retire la tarjeta a Gear Comp."),
    ("The graphics driver stopped answering or was reset. This can follow a very long computation on the card (for example a Kernel node with a huge loop), a driver update, or a driver or hardware problem.", "El controlador gráfico dejó de responder o se reinició. Esto puede ocurrir tras un cálculo muy largo en la tarjeta (por ejemplo, un nodo Kernel con un bucle enorme), una actualización del controlador o un problema del controlador o del hardware."),
    ("Gear Comp cannot use the card any more until it restarts.", "Gear Comp no puede volver a usar la tarjeta hasta que se reinicie."),
    ("If you can, close or pause {} before restarting.", "Si es posible, cerrar o pausar {} antes de reiniciar."),
    ("Technical details: {}", "Detalles técnicos: {}"),
    ("Graphics card memory almost full ({} of {} GB). Save your scene.", "Memoria de la tarjeta gráfica casi llena ({} de {} GB). Guardar la escena."),
    ("{} is using the graphics card heavily ({} %). Save your scene.", "{} está usando intensamente la tarjeta gráfica ({} %). Guardar la escena."),
    ("Other programs already use {} GB of the graphics card: Gear Comp keeps {} GB for its images this session instead of {} GB. Close them and restart Gear Comp to get it all back.", "Otros programas ya usan {} GB de la tarjeta gráfica: Gear Comp reserva {} GB para sus imágenes en esta sesión en lugar de {} GB. Cerrarlos y reiniciar Gear Comp para recuperarlo todo."),
    ("The emergency copy could not be written: {}", "No se pudo escribir la copia de emergencia: {}"),
    ("Restart Gear Comp now? The scene opens again with its unsaved changes.", "¿Reiniciar Gear Comp ahora? La escena se vuelve a abrir con sus cambios no guardados."),
    ("Restart Gear Comp now? The scene opens again.", "¿Reiniciar Gear Comp ahora? La escena se vuelve a abrir."),
    ("Restart Gear Comp", "Reiniciar Gear Comp"),
    ("Yes restarts Gear Comp, No closes it.", "Sí reinicia Gear Comp, No lo cierra."),
    ("Graphics card error: {}", "Error de la tarjeta gráfica: {}"),
    ("Gear Comp could not be restarted: {}", "No se pudo reiniciar Gear Comp: {}"),
    ("Scene recovered from the emergency copy {} after the graphics card was lost: save it to keep the changes.", "Escena recuperada de la copia de emergencia {} tras perder la tarjeta gráfica: guardarla para conservar los cambios."),
];
