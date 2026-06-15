"""
solver.py
---------
Module de résolution du Rubik's Cube 3x3x3.

Responsabilités
---------------
1. Conversion des noms de couleurs détectées en initiales Kociemba
   (via une double table de mapping : couleur → initiale couleur → initiale face)
2. Validation combinatoire et mathématique avant résolution :
   - 9 facettes exactes par couleur (54 au total)
   - 1 centre unique par couleur (position [1][1] de chaque face)
3. Interface avec la bibliothèque `kociemba` pour calculer la solution optimale

Structure des données internes
-------------------------------
faces : dict[str, list[list[str]]]
    Exemple : { 'U': [['W','W','W'], ['W','W','W'], ['W','W','W']], 'R': ... }
    Clés dans l'ordre Kociemba : U, R, F, D, L, B

Mapping couleur → face Kociemba
--------------------------------
    BLANC  → W → U
    ROUGE  → R → R
    VERT   → G → F
    JAUNE  → Y → D
    ORANGE → O → L
    BLEU   → B → B
"""

from __future__ import annotations

from collections import Counter
from typing import Optional

import kociemba

# ---------------------------------------------------------------------------
# Constantes de mapping
# ---------------------------------------------------------------------------

# Couleur détectée  →  initiale Kociemba de la face correspondante
COULEUR_VERS_FACE: dict[str, str] = {
    "BLANC":  "U",
    "ROUGE":  "R",
    "VERT":   "F",
    "JAUNE":  "D",
    "ORANGE": "L",
    "BLEU":   "B",
}

# Couleur du centre attendu pour chaque face (fixe par construction du cube)
# Clé = nom de la face Kociemba, Valeur = couleur détectée attendue au centre
FACE_VERS_COULEUR: dict[str, str] = {v: k for k, v in COULEUR_VERS_FACE.items()}

# Ordre des faces pour la chaîne Kociemba (U=0..8, R=9..17, F=18..26, ...)
ORDRE_FACES_KOCIEMBA: list[str] = ["U", "R", "F", "D", "L", "B"]

# Nombre de facettes par couleur (doit être exactement 9)
FACETTES_PAR_COULEUR = 9

# ---------------------------------------------------------------------------
# Conversion d'une liste linéaire → matrice 3x3
# ---------------------------------------------------------------------------

def liste_vers_matrice(couleurs_9: list[str]) -> list[list[str]]:
    """
    Convertit une liste linéaire de 9 couleurs en matrice 3x3.

    Parameters
    ----------
    couleurs_9 : liste de 9 chaînes (noms complets, ex. 'BLANC')

    Returns
    -------
    Matrice 3x3 de chaînes.
    """
    if len(couleurs_9) != 9:
        raise ValueError(f"La liste doit contenir exactement 9 éléments, reçu {len(couleurs_9)}.")
    return [
        [couleurs_9[0], couleurs_9[1], couleurs_9[2]],
        [couleurs_9[3], couleurs_9[4], couleurs_9[5]],
        [couleurs_9[6], couleurs_9[7], couleurs_9[8]],
    ]


# ---------------------------------------------------------------------------
# Construction du dictionnaire global `faces`
# ---------------------------------------------------------------------------

def construire_faces(
    faces_couleurs: dict[str, list[str]],
) -> dict[str, list[list[str]]]:
    """
    Construit le dictionnaire global `faces` à partir des données brutes
    retournées par le module de vision.

    Parameters
    ----------
    faces_couleurs : dict associant le nom de face physique
                     ('U','R','F','D','L','B') à sa liste de 9 couleurs

    Returns
    -------
    faces : { 'U': [[row0], [row1], [row2]], 'R': ..., ... }

    Raises
    ------
    KeyError  : si une face est absente
    ValueError: si une liste ne contient pas exactement 9 éléments
    """
    faces: dict[str, list[list[str]]] = {}
    for face_id in ORDRE_FACES_KOCIEMBA:
        if face_id not in faces_couleurs:
            raise KeyError(f"Données manquantes pour la face '{face_id}'.")
        faces[face_id] = liste_vers_matrice(faces_couleurs[face_id])
    return faces


# ---------------------------------------------------------------------------
# Validation combinatoire
# ---------------------------------------------------------------------------

def valider_cube(faces: dict[str, list[list[str]]]) -> tuple[bool, str]:
    """
    Vérifie la cohérence combinatoire et mathématique du cube.

    Règles vérifiées
    ----------------
    1. Exactement 9 facettes de chaque couleur (54 facettes au total).
    2. La facette centrale de chaque face correspond à une couleur unique
       et distincte des autres centres.

    Parameters
    ----------
    faces : dictionnaire faces tel que construit par `construire_faces`

    Returns
    -------
    (valide, message) : (True, '') si valide,
                        (False, description_erreur) sinon.
    """
    # -- Collecte de toutes les facettes ---------------------------------------
    toutes_facettes: list[str] = []
    for face_id in ORDRE_FACES_KOCIEMBA:
        matrice = faces[face_id]
        for ligne in matrice:
            toutes_facettes.extend(ligne)

    if len(toutes_facettes) != 54:
        return False, f"Le cube contient {len(toutes_facettes)} facettes au lieu de 54."

    # -- Règle 1 : 9 facettes exactes par couleur ------------------------------
    compteur = Counter(toutes_facettes)
    couleurs_attendues = set(COULEUR_VERS_FACE.keys())

    couleurs_inconnues = set(compteur.keys()) - couleurs_attendues
    if couleurs_inconnues:
        return False, f"Couleurs inconnues détectées : {sorted(couleurs_inconnues)}."

    erreurs_compte: list[str] = []
    for couleur in couleurs_attendues:
        n = compteur.get(couleur, 0)
        if n != FACETTES_PAR_COULEUR:
            erreurs_compte.append(f"  - {couleur} : {n} facette(s) (attendu 9)")

    if erreurs_compte:
        return False, "Décompte incorrect des facettes :\n" + "\n".join(erreurs_compte)

    # -- Règle 2 : centres uniques et distincts --------------------------------
    centres: dict[str, str] = {}   # face_id → couleur centre
    for face_id in ORDRE_FACES_KOCIEMBA:
        centre_couleur = faces[face_id][1][1]
        if centre_couleur in centres.values():
            deja = [f for f, c in centres.items() if c == centre_couleur]
            return False, (
                f"La couleur centre '{centre_couleur}' est présente sur "
                f"plusieurs faces : {deja + [face_id]}."
            )
        centres[face_id] = centre_couleur

    return True, ""


# ---------------------------------------------------------------------------
# Construction de la chaîne Kociemba
# ---------------------------------------------------------------------------

def construire_chaine_kociemba(faces: dict[str, list[list[str]]]) -> str:
    """
    Construit la chaîne de 54 caractères attendue par `kociemba.solve`.

    Format : U0..U8 | R0..R8 | F0..F8 | D0..D8 | L0..L8 | B0..B8
    Chaque caractère est l'initiale de la face Kociemba correspondant
    à la couleur de la facette (via COULEUR_VERS_FACE).

    Parameters
    ----------
    faces : dictionnaire validé par `valider_cube`

    Returns
    -------
    Chaîne de 54 caractères, ex. "UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB"
    """
    chaine = []
    for face_id in ORDRE_FACES_KOCIEMBA:
        for ligne in faces[face_id]:
            for couleur in ligne:
                chaine.append(COULEUR_VERS_FACE[couleur])
    return "".join(chaine)


# ---------------------------------------------------------------------------
# Interface publique : résolution
# ---------------------------------------------------------------------------

def resoudre_cube(
    faces: dict[str, list[list[str]]],
) -> tuple[bool, str, str]:
    """
    Valide le cube puis calcule la solution optimale via Kociemba.

    Parameters
    ----------
    faces : dictionnaire tel que retourné par `construire_faces`

    Returns
    -------
    (succes, solution, message)
    
    succes   : True si la résolution a réussi
    solution : séquence de mouvements standard, ex. "R U R' U'"
               (chaîne vide si succes=False)
    message  : description de l'erreur ou informations complémentaires
    """
    # -- Validation combinatoire -----------------------------------------------
    valide, msg_validation = valider_cube(faces)
    if not valide:
        return False, "", f"Validation échouée : {msg_validation}"

    # -- Construction de la chaîne Kociemba ------------------------------------
    cube_string = construire_chaine_kociemba(faces)

    # -- Résolution ------------------------------------------------------------
    try:
        solution = kociemba.solve(cube_string)
    except Exception as exc:  # noqa: BLE001
        return False, "", (
            f"Erreur Kociemba (chaîne : '{cube_string}') : {exc}\n"
            "Vérifiez que le cube a été correctement photographié et que "
            "les 6 faces correspondent au même cube physique."
        )

    return True, solution, ""


# ---------------------------------------------------------------------------
# Utilitaires pour le guidage pas à pas (utilisés par main.py)
# ---------------------------------------------------------------------------

def decompter_mouvements(solution: str) -> list[str]:
    """
    Découpe la chaîne de solution en une liste de mouvements unitaires.

    Parameters
    ----------
    solution : ex. "R U R' U' F2 B'"

    Returns
    -------
    Liste de mouvements, ex. ["R", "U", "R'", "U'", "F2", "B'"]
    """
    return [m.strip() for m in solution.split() if m.strip()]


'''
def appliquer_mouvement(
    faces: dict[str, list[list[str]]],
    mouvement: str,
) -> dict[str, list[list[str]]]:
    """
    Applique un mouvement Kociemba sur le dictionnaire `faces` et retourne
    un nouveau dictionnaire mis à jour.

    Mouvements supportés : U, D, F, B, R, L et leurs variantes ' (prime) et 2.

    Parameters
    ----------
    faces     : état courant du cube
    mouvement : mouvement au format standard ('R', "R'", 'R2', etc.)

    Returns
    -------
    Nouveau dictionnaire `faces` après application du mouvement.

    Notes
    -----
    Implémentation par rotation des stickers selon la définition standard
    Singmaster. Chaque face tourne dans le sens horaire pour la notation
    de base ; ' inverse le sens ; 2 applique le mouvement deux fois.
    """
    import copy

    def _rotation_cw(matrice: list[list[str]]) -> list[list[str]]:
        """Rotation de la face dans le sens horaire."""
        return [
            [matrice[2][0], matrice[1][0], matrice[0][0]],
            [matrice[2][1], matrice[1][1], matrice[0][1]],
            [matrice[2][2], matrice[1][2], matrice[0][2]],
        ]

    def _rotation_ccw(matrice: list[list[str]]) -> list[list[str]]:
        """Rotation dans le sens anti-horaire."""
        return _rotation_cw(_rotation_cw(_rotation_cw(matrice)))

    f = copy.deepcopy(faces)

    # Normalisation du mouvement
    base   = mouvement.rstrip("'2")
    suffixe = mouvement[len(base):]
    repetitions = 2 if suffixe == "2" else 1
    inverse     = suffixe == "'"

    def _appliquer_une_fois(f: dict) -> dict:
        """Applique une seule rotation standard (CW)."""
        if base == "U":
            f["U"] = _rotation_cw(f["U"])
            (
                f["F"][0], f["R"][0], f["B"][0], f["L"][0]
            ) = (
                list(f["R"][0]), list(f["B"][0]), list(f["L"][0]), list(f["F"][0])
            )
        elif base == "D":
            f["D"] = _rotation_cw(f["D"])
            (
                f["F"][2], f["L"][2], f["B"][2], f["R"][2]
            ) = (
                list(f["L"][2]), list(f["B"][2]), list(f["R"][2]), list(f["F"][2])
            )
        elif base == "F":
            f["F"] = _rotation_cw(f["F"])
            tmp = [f["U"][2][0], f["U"][2][1], f["U"][2][2]]
            f["U"][2][0] = f["L"][0][2]
            f["U"][2][1] = f["L"][1][2]
            f["U"][2][2] = f["L"][2][2]
            f["L"][0][2] = f["D"][0][2]
            f["L"][1][2] = f["D"][0][1]
            f["L"][2][2] = f["D"][0][0]
            f["D"][0][0] = f["R"][2][0]
            f["D"][0][1] = f["R"][1][0]
            f["D"][0][2] = f["R"][0][0]
            f["R"][0][0] = tmp[0]
            f["R"][1][0] = tmp[1]
            f["R"][2][0] = tmp[2]
        elif base == "B":
            f["B"] = _rotation_cw(f["B"])
            tmp = [f["U"][0][0], f["U"][0][1], f["U"][0][2]]
            f["U"][0][0] = f["R"][0][2]
            f["U"][0][1] = f["R"][1][2]
            f["U"][0][2] = f["R"][2][2]
            f["R"][0][2] = f["D"][2][2]
            f["R"][1][2] = f["D"][2][1]
            f["R"][2][2] = f["D"][2][0]
            f["D"][2][0] = f["L"][0][0]
            f["D"][2][1] = f["L"][1][0]
            f["D"][2][2] = f["L"][2][0]
            f["L"][0][0] = tmp[2]
            f["L"][1][0] = tmp[1]
            f["L"][2][0] = tmp[0]
        elif base == "R":
            f["R"] = _rotation_cw(f["R"])
            for i in range(3):
                tmp             = f["U"][i][2]
                f["U"][i][2]    = f["F"][i][2]
                f["F"][i][2]    = f["D"][i][2]
                f["D"][i][2]    = f["B"][2 - i][0]
                f["B"][2 - i][0] = tmp
        elif base == "L":
            f["L"] = _rotation_cw(f["L"])
            for i in range(3):
                tmp              = f["U"][i][0]
                f["U"][i][0]     = f["B"][2 - i][2]
                f["B"][2 - i][2] = f["D"][i][0]
                f["D"][i][0]     = f["F"][i][0]
                f["F"][i][0]     = tmp
        return f

    def _appliquer_inverse(f: dict) -> dict:
        """Applique 3 rotations CW pour simuler une rotation CCW."""
        for _ in range(3):
            f = _appliquer_une_fois(f)
        return f
    
    def _appliquer_deux(f: dict) -> dict:
        """Applique 2 rotations CW pour simuler une rotation CCW."""
        for _ in range(2):
            f = _appliquer_une_fois(f)
        return f
    
    if repetitions == 2:
        appliquer = _appliquer_deux
    elif inverse:
        appliquer = _appliquer_inverse
    else:
        appliquer = _appliquer_une_fois

    f = appliquer(f)

    return f
'''

def appliquer_mouvement(
    faces: dict[str, list[list[str]]],
    mouvement: str,
) -> dict[str, list[list[str]]]:
    import copy

    def _rotation_cw(matrice: list[list[str]]) -> list[list[str]]:
        return [
            [matrice[2][0], matrice[1][0], matrice[0][0]],
            [matrice[2][1], matrice[1][1], matrice[0][1]],
            [matrice[2][2], matrice[1][2], matrice[0][2]],
        ]

    f = copy.deepcopy(faces)

    base    = mouvement.rstrip("'2")
    suffixe = mouvement[len(base):]

    def _appliquer_une_fois(f: dict) -> dict:
        if base == "U":
            f["U"] = _rotation_cw(f["U"])
            f["F"][0], f["R"][0], f["B"][0], f["L"][0] = (
                list(f["R"][0]), list(f["B"][0]), list(f["L"][0]), list(f["F"][0])
            )

        elif base == "D":
            f["D"] = _rotation_cw(f["D"])
            f["F"][2], f["L"][2], f["B"][2], f["R"][2] = (
                list(f["L"][2]), list(f["B"][2]), list(f["R"][2]), list(f["F"][2])
            )

        elif base == "F":
            f["F"] = _rotation_cw(f["F"])
            # Sauvegarde U[2]
            tmp = [f["U"][2][0], f["U"][2][1], f["U"][2][2]]
            # L col 2 → U[2]  (L[0][2] en haut, L[2][2] en bas → U[2][0..2])
            f["U"][2][0] = f["L"][2][2]
            f["U"][2][1] = f["L"][1][2]
            f["U"][2][2] = f["L"][0][2]
            # D[0] → L col 2  (D[0][0] en bas-gauche → L[2][2], D[0][2] → L[0][2])
            f["L"][0][2] = f["D"][0][0]
            f["L"][1][2] = f["D"][0][1]
            f["L"][2][2] = f["D"][0][2]
            # R col 0 → D[0]  (R[0][0] en haut → D[0][2], R[2][0] → D[0][0])
            f["D"][0][0] = f["R"][2][0]
            f["D"][0][1] = f["R"][1][0]
            f["D"][0][2] = f["R"][0][0]
            # tmp (U[2]) → R col 0  (tmp[0] → R[0][0], tmp[2] → R[2][0])
            f["R"][0][0] = tmp[0]
            f["R"][1][0] = tmp[1]
            f["R"][2][0] = tmp[2]

        elif base == "B":
            f["B"] = _rotation_cw(f["B"])
            # Sauvegarde U[0]
            tmp = [f["U"][0][0], f["U"][0][1], f["U"][0][2]]
            # R col 2 → U[0]  (R[0][2] → U[0][2], R[2][2] → U[0][0])
            f["U"][0][0] = f["R"][2][2]
            f["U"][0][1] = f["R"][1][2]
            f["U"][0][2] = f["R"][0][2]
            # D[2] → R col 2  (D[2][2] → R[0][2], D[2][0] → R[2][2])
            f["R"][0][2] = f["D"][2][0]
            f["R"][1][2] = f["D"][2][1]
            f["R"][2][2] = f["D"][2][2]
            # L col 0 → D[2]  (L[0][0] → D[2][2], L[2][0] → D[2][0])
            f["D"][2][0] = f["L"][2][0]
            f["D"][2][1] = f["L"][1][0]
            f["D"][2][2] = f["L"][0][0]
            # tmp (U[0]) → L col 0  (tmp[0] → L[2][0], tmp[2] → L[0][0])
            f["L"][0][0] = tmp[2]
            f["L"][1][0] = tmp[1]
            f["L"][2][0] = tmp[0]

        elif base == "R":
            f["R"] = _rotation_cw(f["R"])
            for i in range(3):
                tmp              = f["U"][i][2]
                f["U"][i][2]     = f["F"][i][2]
                f["F"][i][2]     = f["D"][i][2]
                f["D"][i][2]     = f["B"][2 - i][0]
                f["B"][2 - i][0] = tmp

        elif base == "L":
            f["L"] = _rotation_cw(f["L"])
            for i in range(3):
                tmp              = f["U"][i][0]
                f["U"][i][0]     = f["B"][2 - i][2]
                f["B"][2 - i][2] = f["D"][i][0]
                f["D"][i][0]     = f["F"][i][0]
                f["F"][i][0]     = tmp

        return f

    if suffixe == "2":
        f = _appliquer_une_fois(f)
        f = _appliquer_une_fois(f)
    elif suffixe == "'":
        f = _appliquer_une_fois(f)
        f = _appliquer_une_fois(f)
        f = _appliquer_une_fois(f)
    else:
        f = _appliquer_une_fois(f)

    return f