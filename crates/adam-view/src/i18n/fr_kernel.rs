//! French translations (English source text, French text): Kernel node panel (kernel_ui.rs),
//! its reference (adam_engine::kernel::HELP), the code editor and the Expression → Kernel
//! conversion (expression_ui.rs).

pub const PAIRS: &[(&str, &str)] = &[
    // templates
    ("Templates…", "Modèles…"),
    ("Saturation", "Saturation"),
    ("Box blur", "Flou moyen (boîte)"),
    ("Unsharp mask", "Masque flou (netteté)"),
    ("Chromatic split", "Séparation chromatique"),
    ("Two-input difference", "Différence de deux entrées"),
    ("Gradient from parameters", "Dégradé paramétré"),
    ("Animated grain", "Grain animé"),
    // files
    ("Load from file…", "Charger un fichier…"),
    ("Replaces the code with a .wgsl file's (the scene keeps its own copy).", "Remplace le code par celui d'un fichier .wgsl (la scène garde sa propre copie)."),
    ("Cannot read {}: {}", "Impossible de lire {} : {}"),
    (
        "Only a .wgsl file can be linked (not {}): the code follows that file only.",
        "Seul un fichier .wgsl peut être lié (pas {}) : le code ne suit que ce type de fichier.",
    ),
    ("Not linked: {} is not a .wgsl file (it is never read; the scene's copy is used)", "Non lié : {} n'est pas un fichier .wgsl (il n'est jamais lu ; la copie de la scène est utilisée)"),
    ("Save to file…", "Enregistrer dans un fichier…"),
    (
        "Writes the code to a .wgsl file (to edit it elsewhere, or check it with gear-comp --check-kernel).",
        "Écrit le code dans un fichier .wgsl (pour le modifier ailleurs, ou le vérifier avec gear-comp --check-kernel).",
    ),
    ("Saved to {}", "Enregistré dans {}"),
    ("Link to a file…", "Lier à un fichier…"),
    (
        "The code follows a .wgsl file: read again whenever the file changes (edit it in any editor). The scene still keeps a copy, so a render needs no file.",
        "Le code suit un fichier .wgsl : relu dès que le fichier change (modifiez-le dans n'importe quel éditeur). La scène en garde une copie : un rendu n'a besoin d'aucun fichier.",
    ),
    ("Unlink the file", "Délier le fichier"),
    ("Linked to {} (read again when it changes)", "Lié à {} (relu quand il change)"),
    ("Linked file not found: {} (the scene's copy is used)", "Fichier lié introuvable : {} (la copie de la scène sert)"),
    // code and state
    ("code (WGSL)", "code (WGSL)"),
    ("no image input", "aucune entrée image"),
    ("inputs {}", "entrées {}"),
    ("{} settings", "{} réglages"),
    ("line {}:{}: {}", "ligne {}:{} : {}"),
    ("Click: puts the cursor on this line.", "Clic : place le curseur sur cette ligne."),
    ("The image passes through unchanged until the code is fixed.", "L'image passe inchangée tant que le code n'est pas corrigé."),
    ("… and {} more", "… et {} de plus"),
    ("Kernel reference", "Référence du Kernel"),
    (
        "Agents check a kernel with kernel_check and run it on test images with kernel_test; on the command line: gear-comp --check-kernel kernel.wgsl.",
        "Les agents vérifient un kernel avec kernel_check et l'exécutent sur des images de test avec kernel_test ; en ligne de commande : gear-comp --check-kernel kernel.wgsl.",
    ),
    ("format without input A", "format sans entrée A"),
    ("0 × 0: the format of the image it is merged with, else the project's (first Read).", "0 × 0 : le format de l'image avec laquelle il est fusionné, sinon celui du projet (premier Read)."),
    // Expression → Kernel
    ("Convert to Kernel", "Convertir en Kernel"),
    (
        "Replaces this node by a Kernel node running the same program in WGSL (loops, neighbouring pixels, several inputs become possible). Undo brings the Expression back.",
        "Remplace ce nœud par un nœud Kernel qui exécute le même programme en WGSL (boucles, pixels voisins, plusieurs entrées deviennent possibles). Annuler ramène l'Expression.",
    ),
    ("Not converted: {}", "Non converti : {}"),
    (
        "it reads another layer (layer.channel), which a Kernel cannot: Shuffle that layer into the rgba of an input instead",
        "il lit un autre calque (calque.canal), ce qu'un Kernel ne peut pas : passez plutôt ce calque dans le rgba d'une entrée avec un Shuffle",
    ),
    // the reference (adam_engine::kernel::HELP)
    (
        adam_engine::kernel::HELP,
        "Nœud Kernel : du code WGSL exécuté par la carte graphique pour chaque pixel.

Obligatoire : fn kernel(p: vec2<i32>) -> vec4<f32>. Elle est appelée une fois par pixel du résultat : p est le pixel au niveau de résolution courant, origine en bas à gauche (x vers la droite, y vers le haut) ; elle renvoie le rgba de ce pixel (ACEScg linéaire de scène, prémultiplié). Tout le reste est du WGSL ordinaire : fonctions, boucles, vecteurs, fonctions mathématiques.

Annotations, en commentaires :
// @input A, B — les entrées image, dans l'ordre (A, B, C, D) ; une entrée mask est toujours ajoutée après elles. Sans @input, le nœud a une entrée, A ; // @input none : aucune entrée image (un générateur).
// @param nom: type = défaut [min, max] — un réglage avec son bouton, lu en P.nom. Types : f32, int (i32), bool, vec2, vec3, vec4, color (un vec4 rgba avec sélecteur de couleur). Défaut et plage sont facultatifs : // @param tint: color = (1, 0.5, 0.2, 1), // @param size: int = 4 [1, 16].
// @probe nom = C at (x, y) — un pixel d'une entrée (A à D, déclarée par @input), lu en P.nom (un vec4<f32> rgba) : la même valeur pour chaque pixel, chaque tuile et chaque niveau de proxy. (x, y) est en pixels de pleine résolution, origine en bas à gauche, y vers le haut, comme G.x G.y ; le pixel lu est celui qui contient ce point (colonne floor(x), ligne floor(y) : A(p) en pleine résolution), le pixel du bord le plus proche hors de l'image. La position peut aussi être le nom d'un réglage vec2, pour l'animer par clés ou la piloter par une expression : // @param spot: vec2 = (1480, 314), puis // @probe glare = C at spot. Gear Comp calcule ce pixel en pleine résolution avant les tuiles du nœud. 8 sondes au plus.
// @reach EXPR — jusqu'où autour de son pixel le kernel lit ses entrées, en pixels du niveau courant (dans les deux directions ; ou // @reach x: … et // @reach y: …) : une expression des paramètres d'un seul nombre (P.radius), de G.scale, G.level, G.width, G.height, G.size.x, G.size.y, par exemple // @reach ceil(P.radius / G.scale) + 1. Le moteur ne calcule alors en amont que les pixels lus, pas les tuiles entières autour : une chaîne de kernels tient beaucoup moins de tuiles. Jamais moins que ce que le code lit (plus est sans risque). Sans elle : jusqu'aux tuiles entières autour.

Lire les entrées :
A(p) B(p) C(p) D(p) : rgba de l'entrée au pixel entier p, dans la grille de pixels du résultat. Hors de l'image : le pixel du bord le plus proche. Portée : au moins ±256 pixels (au niveau courant) autour du pixel calculé (les 3×3 tuiles de 256 pixels autour de la sienne) ; les lectures plus lointaines sont ramenées dans ces tuiles. Une entrée non branchée lit 0. Une lecture à une position fixe, comme C(vec2<i32>(1480, 490)), donne donc un pixel différent d'une tuile à l'autre et à chaque niveau (la vérification le signale) : pour lire un seul point pour toute l'image (un seuil, une couleur de référence), déclarez-le avec @probe.
sample_A(q) … sample_D(q) : lecture bilinéaire à une position en pixels (vec2<f32>), le centre du pixel p étant vec2<f32>(p) + 0.5.

Valeurs globales, dans G : G.x G.y le centre du pixel en pixels de pleine résolution (origine en bas à gauche, comme dans le nœud Expression), G.u G.v les mêmes de 0 à 1, G.width G.height la taille en pleine résolution, G.size la taille de l'image au niveau courant (vec2<i32>), G.level (0 = pleine résolution, 1 = moitié…), G.scale pixels de pleine résolution par pixel du niveau (2^niveau), G.frame l'image courante (f32 ; un kernel qui lit G.frame est recalculé à chaque image).

Niveaux réduits : le viewer calcule souvent à un niveau réduit. Divisez les distances en pixels par G.scale (un rayon de 10 pixels : 10.0 / G.scale) pour que le résultat soit le même à tous les niveaux.

Aides : luma(rgb) (luminance ACEScg), random(p, seed) (0 à 1, un hachage d'une position entière et d'une graine u32), PI, TAU, LUMA_ACESCG, et les opérations couleur de Gear Comp : op_exposure(rgb, stops), op_saturation(rgb, quantité, LUMA_ACESCG), op_contrast(v, quantité, pivot), op_gamma(rgb, gamma), op_white_balance(rgb, kelvin, teinte), op_kelvin_rgb(kelvin), op_rgb_to_hls(rgb), op_hls_to_rgb(h, l, s), op_vibrance(rgb, LUMA_ACESCG, quantité).

Mix et mask : Gear Comp mélange le résultat avec A selon le mix du nœud × le mask ; le kernel ne voit jamais le mask.
Une erreur laisse l'image inchangée (A passe) et s'affiche avec sa ligne et sa colonne. Les noms commençant par adam_ (et AdamJob, AdamParams, AdamGlobals) sont réservés, et les fonctions et types prédéfinis de WGSL (min, pack2x16float, vec4f…) ne peuvent pas être redéclarés au niveau du module ; les points d'entrée et les liaisons de ressources sont ceux de Gear Comp. Mémoire : au plus 16 Ko de variables workgroup, et 16 Ko par pixel de variables private et de fonction réunies. Gardez des boucles bornées : un kernel qui tourne pendant des secondes bloque la carte graphique.

Exemple, un flou 3×3 mélangé par un réglage :
// @input A
// @param amount: f32 = 1 [0, 1]
fn kernel(p: vec2<i32>) -> vec4<f32> {
    var acc = vec4<f32>(0.0);
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            acc += A(p + vec2<i32>(dx, dy));
        }
    }
    return mix(A(p), acc / 9.0, P.amount);
}",
    ),
    ("1 setting", "1 réglage"),
    ("probe P.{}: input {} at {}", "sonde P.{} : entrée {} en {}"),
    ("One pixel of the input, at a position in full-resolution pixels from the bottom left, computed at full resolution before the tiles: the same value for the whole image and at every proxy level.", "Un pixel de l'entrée, à une position en pixels de pleine résolution depuis le bas à gauche, calculé en pleine résolution avant les tuiles : la même valeur pour toute l'image et à chaque niveau de proxy."),
    ("warning, line {}:{}: {}", "avertissement, ligne {}:{} : {}"),
    (adam_engine::kernel::FIXED_READ_WARNING, "la position de cette lecture ne dépend pas de p, le même point pour chaque pixel : un Kernel est calculé par tuiles de 256 pixels et la lecture d'une entrée n'atteint qu'environ ±256 pixels autour de chaque tuile (les lectures plus lointaines sont ramenées dans les tuiles voisines), donc un point lointain lit un pixel différent d'une tuile à l'autre, et encore un autre à un niveau de proxy ; pour lire un seul point pour toute l'image, déclarez-le avec `// @probe name = {} at (x, y)` et utilisez P.name"),
];
