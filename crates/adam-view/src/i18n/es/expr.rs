//! Spanish translations (English source text, Spanish text): the keys of fr_expr.rs.

pub const PAIRS: &[(&str, &str)] = &[
    ("Add expression…", "Añadir una expresión…"),
    ("Edit expression…", "Editar la expresión…"),
    ("Remove expression", "Quitar la expresión"),
    ("Right-click: add, edit or remove an expression", "Clic derecho: añadir, editar o quitar una expresión"),
    ("Expression", "Expresión"),
    ("= {} at frame {}", "= {} en el fotograma {}"),
    ("One expression, with the operators and functions of the Expression node. It reads frame, fps, time (frame / fps), curve (this setting's keys), pi, e, and other settings as Node.setting: Transform1.translate.x, Grade1.white[0], Merge1.params[0]; a setting of this node by its name alone.", "Una expresión, con los operadores y funciones del nodo Expression. Lee frame, fps, time (frame / fps), curve (las claves de este ajuste), pi, e, y otros ajustes como Nodo.ajuste: Transform1.translate.x, Grade1.white[0], Merge1.params[0]; un ajuste de este nodo, solo por su nombre."),
    ("This setting in other expressions:", "Este ajuste en otras expresiones:"),
    ("{} (expression)", "{} (expresión)"),
    ("cycle: these expressions read each other ({})", "ciclo: estas expresiones se leen entre sí ({})"),
    ("the result is not a number (division by zero?)", "el resultado no es un número (¿división por cero?)"),
    ("no setting “{}”", "no existe el ajuste “{}”"),
    ("no setting “{}” (this node only has params[0] to params[15])", "no existe el ajuste “{}” (este nodo solo tiene de params[0] a params[15])"),
    ("“{}” holds several values: name one, e.g. “{}.x” or “{}[0]”", "“{}” contiene varios valores: nombrar uno, p. ej., “{}.x” o “{}[0]”"),
    ("“{}” is not a number", "“{}” no es un número"),
    ("unknown name “{}”: no node “{}”, nor a setting of this node", "nombre desconocido “{}”: no hay ningún nodo “{}” ni ningún ajuste de este nodo"),
    ("unknown name “{}” ({})", "nombre desconocido “{}” ({})"),
    ("empty expression", "expresión vacía"),
    ("end of expression expected (a single expression, without “name =”)", "se esperaba el final de la expresión (una sola expresión, sin “nombre =”)"),
    ("it reads itself through other expressions (cycle), or a setting whose expression fails", "se lee a sí misma a través de otras expresiones (ciclo), o lee un ajuste cuya expresión falla"),
];
