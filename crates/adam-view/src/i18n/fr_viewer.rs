//! French translations (English source text, French text): viewer compare, scopes and overlays.

pub const PAIRS: &[(&str, &str)] = &[
    // display gamma, zebras, false colour (review.rs)
    ("Display gamma, applied after the display transform (viewer only). Double-click on the bar: back to 1.", "Gamma d'affichage, appliqué après la transformée d'affichage (viewer seulement). Double-clic sur la barre : retour à 1."),
    ("zebras", "zébras"),
    ("false colour", "fausses couleurs"),
    (
        "Stripes on the pixels whose scene values (viewer exposure applied, before the display transform) go above 1 (red) or below 0 (blue).",
        "Rayures sur les pixels dont les valeurs de scène (exposition du viewer appliquée, avant la transformée d'affichage) dépassent 1 (rouge) ou passent sous 0 (bleu).",
    ),
    (
        "False colour: the luminance in stops from 18 % grey. Purple: black; blues: shadows; green: middle grey; pink: one stop over (skin); yellow from scene white (1.0); orange, red: brightest.",
        "Fausses couleurs : la luminance en diaphs par rapport au gris 18 %. Violet : noir ; bleus : ombres ; vert : gris moyen ; rose : un diaph au-dessus (peau) ; jaune à partir du blanc de scène (1,0) ; orange, rouge : le plus clair.",
    ),
    ("stops from 18 % grey", "diaphs par rapport au gris 18 %"),
    // A/B compare (review.rs)
    ("A/B off", "A/B arrêté"),
    ("wipe", "volet"),
    ("side by side", "côte à côte"),
    ("difference", "différence"),
    (
        "Compare the active viewer input (A) with another one (B): wipe (drag the centre, turn with the round handle), side by side, difference |A − B| or blend. Shift+W over the viewer: on / off.",
        "Comparer l'entrée active du viewer (A) avec une autre (B) : volet (glisser le centre, tourner avec la poignée ronde), côte à côte, différence |A − B| ou fondu. Maj+W sur le viewer : marche / arrêt.",
    ),
    ("B: the viewer input compared with the active one (A).", "B : l'entrée du viewer comparée à l'entrée active (A)."),
    ("Difference gain: |A − B| multiplied by this.", "Gain de la différence : |A − B| multiplié par cette valeur."),
    ("Share of B in the blend (0 %: A only).", "Part de B dans le fondu (0 % : A seul)."),
    ("B: viewer input {} is empty", "B : l'entrée {} du viewer est vide"),
    ("A/B compare on / off (wipe, side by side, difference, blend: viewer bar)", "comparaison A/B marche / arrêt (volet, côte à côte, différence, fondu : barre du viewer)"),
    // safe areas and aspect masks (geo_ui.rs, viewer bar)
    ("safe areas 4:3 (90 % / 80 %)", "zones de sécurité 4:3 (90 % / 80 %)"),
    ("action safe 93 %", "action 93 %"),
    ("title safe 90 %", "titres 90 %"),
    ("action safe 90 %", "action 90 %"),
    ("title safe 80 %", "titres 80 %"),
    ("no mask", "sans masque"),
    ("Aspect mask on the image (display only): the picture outside 2.39:1, 1.85:1, 16:9 or 4:3 is shaded.", "Masque de format sur l'image (affichage seulement) : l'image hors du 2.39:1, 1.85:1, 16:9 ou 4:3 est assombrie."),
    ("Mask darkness (100 %: black).", "Opacité du masque (100 % : noir)."),
    // scopes (scopes.rs)
    ("Scopes", "Moniteurs"),
    ("Waveform", "Forme d'onde"),
    ("RGB parade", "Parade RVB"),
    ("RGB overlay", "RVB superposés"),
    ("Vectorscope", "Vectorscope"),
    ("No image viewed.", "Aucune image affichée."),
    ("no node in the viewer", "aucun nœud dans le visualiseur"),
    ("Nothing in the viewer yet", "Rien dans le visualiseur pour le moment"),
    ("Select a node and press 1, or drop an image or a clip here.", "Sélectionnez un nœud et appuyez sur 1, ou déposez une image ou un clip ici."),
    ("Fits the image in the viewer (F, or middle double-click)", "Ajuste l'image au viewer (F, ou double-clic molette)"),
    ("Shows the image at its real size, one pixel per pixel (H)", "Affiche l'image à sa taille réelle, un pixel pour un pixel (H)"),
    ("path of the image, the clip or the sequence (frame_####.exr)", "chemin de l'image, du clip ou de la séquence (frame_####.exr)"),
    ("Fit (F)", "Ajuster (F)"),
    ("1:1 (H)", "1:1 (H)"),
];
