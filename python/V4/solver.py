#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
solver.py
=========
Module de resolution du Rubik's Cube 3x3x3.

Responsabilites
---------------
1. Mapping navigation spatiale -> faces Kociemba
   Le mapping n'est plus fixe (BLANC=U, ROUGE=R...) — il est deduit
   dynamiquement depuis les couleurs de centres detectees lors du scan.

2. Validation combinatoire : 9 facettes par couleur, centres uniques.

3. Interface kociemba.solve().

Structure des donnees de navigation
------------------------------------
Le module main.py construit un dictionnaire :
    faces_scannees = {
        'F': ['VERT','BLANC',...],   # 9 couleurs face avant
        'R': ['ROUGE','VERT',...],   # face droite (apres rotation droite depuis F)
        'L': [...],
        'U': [...],
        'D': [...],
        'B': [...],
    }
Les cles sont les positions spatiales relatives (F/R/L/U/D/B depuis le point de
vue de l'utilisateur). La couleur du centre de chaque face (position [4]) sert
a construire le mapping couleur -> face Kociemba.

Mapping dynamique (construit depuis les centres detectes) :
    centre_de_F -> face Kociemba 'F'
    centre_de_R -> face Kociemba 'R'
    etc.
"""

from __future__ import annotations

from collections import Counter
from typing import Optional

import kociemba

# ---------------------------------------------------------------------------
# Ordre des faces pour la chaine Kociemba
# ---------------------------------------------------------------------------

ORDRE_FACES_KOCIEMBA: list[str] = ["U", "R", "F", "D", "L", "B"]
FACETTES_PAR_COULEUR = 9

# Toutes les couleurs valides du cube
COULEURS_VALIDES = {"BLANC", "ROUGE", "VERT", "JAUNE", "ORANGE", "BLEU"}

# ---------------------------------------------------------------------------
# Mapping dynamique : construit depuis les centres detectes
# ---------------------------------------------------------------------------

def construire_mapping_depuis_centres(
    faces_scannees: dict[str, list[str]],
) -> tuple[bool, dict[str, str], str]:
    """
    Deduit le mapping couleur->face_Kociemba depuis les centres detectes.

    La position centrale (index 4) de chaque face scannee donne la couleur
    du centre. Ce centre definit quelle face Kociemba cette position represente.

    Exemple :
        face spatiale 'F' a centre 'VERT'  -> VERT correspond a la face Kociemba 'F'
        face spatiale 'R' a centre 'ROUGE' -> ROUGE correspond a la face Kociemba 'R'

    Parameters
    ----------
    faces_scannees : {position_spatiale: [9 couleurs], ...}
                     Les cles doivent etre exactement U, R, F, D, L, B.

    Returns
    -------
    (succes, mapping, message_erreur)
    mapping = { 'BLANC': 'U', 'ROUGE': 'R', ... }  (couleur -> face Kociemba)
    """
    mapping: dict[str, str] = {}
    centres_vus: dict[str, str] = {}   # couleur -> face_spatiale

    for face_spatiale, couleurs_9 in faces_scannees.items():
        if len(couleurs_9) != 9:
            return False, {}, (
                f"Face '{face_spatiale}' : {len(couleurs_9)} couleurs au lieu de 9."
            )

        couleur_centre = couleurs_9[4]   # position centrale = index 4

        if couleur_centre not in COULEURS_VALIDES:
            return False, {}, (
                f"Centre de la face '{face_spatiale}' non reconnu : "
                f"'{couleur_centre}'. Rescannez cette face."
            )

        if couleur_centre in centres_vus:
            return False, {}, (
                f"Couleur de centre '{couleur_centre}' presente sur deux faces : "
                f"'{centres_vus[couleur_centre]}' et '{face_spatiale}'. "
                "Rescannez les faces incriminees."
            )

        centres_vus[couleur_centre] = face_spatiale
        # La face spatiale F/R/L/U/D/B correspond directement a la face Kociemba
        # de meme nom (la navigation spatiale est calquee sur Kociemba).
        mapping[couleur_centre] = face_spatiale

    if len(mapping) != 6:
        manquantes = set(ORDRE_FACES_KOCIEMBA) - set(mapping.values())
        return False, {}, (
            f"Mapping incomplet : faces Kociemba manquantes : {sorted(manquantes)}."
        )

    return True, mapping, ""


# ---------------------------------------------------------------------------
# Construction du dictionnaire faces (matrices 3x3)
# ---------------------------------------------------------------------------

def liste_vers_matrice(couleurs_9: list[str]) -> list[list[str]]:
    """Convertit une liste de 9 couleurs en matrice 3x3."""
    if len(couleurs_9) != 9:
        raise ValueError(f"Attendu 9 elements, recu {len(couleurs_9)}.")
    return [
        [couleurs_9[0], couleurs_9[1], couleurs_9[2]],
        [couleurs_9[3], couleurs_9[4], couleurs_9[5]],
        [couleurs_9[6], couleurs_9[7], couleurs_9[8]],
    ]


def construire_faces(
    faces_scannees: dict[str, list[str]],
) -> dict[str, list[list[str]]]:
    """
    Construit le dictionnaire faces {face_Kociemba: matrice_3x3}.

    Les cles de faces_scannees sont deja les positions spatiales F/R/L/U/D/B
    qui correspondent directement aux faces Kociemba.

    Parameters
    ----------
    faces_scannees : {position_spatiale: [9 couleurs]}

    Returns
    -------
    faces : {'U': [[...],[...],[...]], 'R': ..., 'F': ..., 'D': ..., 'L': ..., 'B': ...}

    Raises
    ------
    KeyError  : face manquante
    ValueError: liste de mauvaise longueur
    """
    faces: dict[str, list[list[str]]] = {}
    for face_id in ORDRE_FACES_KOCIEMBA:
        if face_id not in faces_scannees:
            raise KeyError(f"Donnees manquantes pour la face '{face_id}'.")
        faces[face_id] = liste_vers_matrice(faces_scannees[face_id])
    return faces


# ---------------------------------------------------------------------------
# Validation combinatoire globale
# ---------------------------------------------------------------------------

def valider_cube(faces: dict[str, list[list[str]]]) -> tuple[bool, str]:
    """
    Verifie la coherence combinatoire du cube.

    Regles :
        1. Exactement 9 facettes de chaque couleur (54 total).
        2. Centres tous differents et issus de COULEURS_VALIDES.

    Returns (valide, message).
    """
    toutes_facettes: list[str] = []
    for face_id in ORDRE_FACES_KOCIEMBA:
        for ligne in faces[face_id]:
            toutes_facettes.extend(ligne)

    if len(toutes_facettes) != 54:
        return False, f"Le cube contient {len(toutes_facettes)} facettes (attendu 54)."

    compteur = Counter(toutes_facettes)

    couleurs_inconnues = set(compteur.keys()) - COULEURS_VALIDES
    if couleurs_inconnues:
        return False, f"Couleurs invalides detectees : {sorted(couleurs_inconnues)}."

    erreurs: list[str] = []
    for couleur in COULEURS_VALIDES:
        n = compteur.get(couleur, 0)
        if n != FACETTES_PAR_COULEUR:
            erreurs.append(f"  {couleur} : {n} facette(s) (attendu 9)")
    if erreurs:
        return False, "Decompte incorrect :\n" + "\n".join(erreurs)

    centres: dict[str, str] = {}
    for face_id in ORDRE_FACES_KOCIEMBA:
        centre_couleur = faces[face_id][1][1]
        if centre_couleur in centres.values():
            deja = [f for f, c in centres.items() if c == centre_couleur]
            return False, (
                f"Centre '{centre_couleur}' present sur plusieurs faces : "
                f"{deja + [face_id]}."
            )
        centres[face_id] = centre_couleur

    return True, ""


# ---------------------------------------------------------------------------
# Construction de la chaine Kociemba
# ---------------------------------------------------------------------------

def construire_chaine_kociemba(
    faces: dict[str, list[list[str]]],
    mapping_couleur_vers_face: dict[str, str],
) -> str:
    """
    Construit la chaine de 54 caracteres pour kociemba.solve.

    Format : U(0-8) R(9-17) F(18-26) D(27-35) L(36-44) B(45-53)
    Chaque caractere = initiale de la face Kociemba de la couleur.

    Parameters
    ----------
    faces                    : matrices 3x3 (output de construire_faces)
    mapping_couleur_vers_face: {'BLANC': 'U', 'ROUGE': 'R', ...}

    Returns
    -------
    Chaine de 54 caracteres.
    """
    chaine = []
    for face_id in ORDRE_FACES_KOCIEMBA:
        for ligne in faces[face_id]:
            for couleur in ligne:
                face_kociemba = mapping_couleur_vers_face.get(couleur)
                if face_kociemba is None:
                    raise ValueError(
                        f"Couleur '{couleur}' absente du mapping. "
                        "Verifiez les centres detectes."
                    )
                chaine.append(face_kociemba)
    return "".join(chaine)


# ---------------------------------------------------------------------------
# Interface publique : resolution
# ---------------------------------------------------------------------------

def resoudre_cube(
    faces: dict[str, list[list[str]]],
    mapping_couleur_vers_face: dict[str, str] | None = None,
) -> tuple[bool, str, str]:
    """
    Valide puis resout le cube.

    Parameters
    ----------
    faces                    : output de construire_faces
    mapping_couleur_vers_face: {'BLANC': 'U', ...} depuis construire_mapping_depuis_centres.
                               Si None, utilise le mapping fixe par defaut.

    Returns (succes, solution, message_erreur).
    """
    # Mapping par defaut (cube Rubik's standard avec blanc=haut, vert=front...)
    if mapping_couleur_vers_face is None:
        mapping_couleur_vers_face = {
            "BLANC":  "U",
            "ROUGE":  "R",
            "VERT":   "F",
            "JAUNE":  "D",
            "ORANGE": "L",
            "BLEU":   "B",
        }

    valide, msg = valider_cube(faces)
    if not valide:
        return False, "", f"Validation echouee : {msg}"

    try:
        cube_string = construire_chaine_kociemba(faces, mapping_couleur_vers_face)
    except ValueError as exc:
        return False, "", str(exc)

    try:
        solution = kociemba.solve(cube_string)
    except Exception as exc:
        return False, "", (
            f"Erreur Kociemba (chaine : '{cube_string}') : {exc}\n"
            "Verifiez que les 6 faces correspondent au meme cube physique."
        )

    return True, solution, ""


# ---------------------------------------------------------------------------
# Utilitaires pour le guidage
# ---------------------------------------------------------------------------

def decompter_mouvements(solution: str) -> list[str]:
    """Decoupe la solution en liste de mouvements unitaires."""
    return [m.strip() for m in solution.split() if m.strip()]


def appliquer_mouvement(
    faces: dict[str, list[list[str]]],
    mouvement: str,
) -> dict[str, list[list[str]]]:
    """
    Applique un mouvement Kociemba sur faces et retourne le nouvel etat.

    Mouvements supportes : U, D, F, B, R, L + ' (prime) + 2 (demi-tour).
    Tout mouvement = N applications d'un quart de tour CW :
        X  -> 1   X' -> 3   X2 -> 2
    """
    import copy

    def _rotation_cw(m: list[list[str]]) -> list[list[str]]:
        return [
            [m[2][0], m[1][0], m[0][0]],
            [m[2][1], m[1][1], m[0][1]],
            [m[2][2], m[1][2], m[0][2]],
        ]

    def _quart_cw(f: dict) -> dict:
        if base == "U":
            f["U"] = _rotation_cw(f["U"])
            tmp_f, tmp_r, tmp_b, tmp_l = list(f["F"][0]), list(f["R"][0]), list(f["B"][0]), list(f["L"][0])
            f["F"][0], f["R"][0], f["B"][0], f["L"][0] = tmp_r, tmp_b, tmp_l, tmp_f

        elif base == "D":
            f["D"] = _rotation_cw(f["D"])
            tmp_f, tmp_r, tmp_b, tmp_l = list(f["F"][2]), list(f["R"][2]), list(f["B"][2]), list(f["L"][2])
            f["F"][2], f["L"][2], f["B"][2], f["R"][2] = tmp_l, tmp_b, tmp_r, tmp_f

        elif base == "F":
            f["F"] = _rotation_cw(f["F"])
            tmp_u = [f["U"][2][0], f["U"][2][1], f["U"][2][2]]
            tmp_r = [f["R"][0][0], f["R"][1][0], f["R"][2][0]]
            tmp_d = [f["D"][0][0], f["D"][0][1], f["D"][0][2]]
            tmp_l = [f["L"][0][2], f["L"][1][2], f["L"][2][2]]
            f["U"][2][0], f["U"][2][1], f["U"][2][2] = tmp_l[2], tmp_l[1], tmp_l[0]
            f["R"][0][0], f["R"][1][0], f["R"][2][0] = tmp_u[0], tmp_u[1], tmp_u[2]
            f["D"][0][0], f["D"][0][1], f["D"][0][2] = tmp_r[2], tmp_r[1], tmp_r[0]
            f["L"][0][2], f["L"][1][2], f["L"][2][2] = tmp_d[0], tmp_d[1], tmp_d[2]

        elif base == "B":
            f["B"] = _rotation_cw(f["B"])
            tmp_u = [f["U"][0][0], f["U"][0][1], f["U"][0][2]]
            tmp_r = [f["R"][0][2], f["R"][1][2], f["R"][2][2]]
            tmp_d = [f["D"][2][0], f["D"][2][1], f["D"][2][2]]
            tmp_l = [f["L"][0][0], f["L"][1][0], f["L"][2][0]]
            f["U"][0][0], f["U"][0][1], f["U"][0][2] = tmp_r[2], tmp_r[1], tmp_r[0]
            f["R"][0][2], f["R"][1][2], f["R"][2][2] = tmp_d[2], tmp_d[1], tmp_d[0]
            f["D"][2][0], f["D"][2][1], f["D"][2][2] = tmp_l[2], tmp_l[1], tmp_l[0]
            f["L"][0][0], f["L"][1][0], f["L"][2][0] = tmp_u[0], tmp_u[1], tmp_u[2]

        elif base == "R":
            f["R"] = _rotation_cw(f["R"])
            tmp_u = [f["U"][0][2], f["U"][1][2], f["U"][2][2]]
            tmp_f = [f["F"][0][2], f["F"][1][2], f["F"][2][2]]
            tmp_d = [f["D"][0][2], f["D"][1][2], f["D"][2][2]]
            tmp_b = [f["B"][0][0], f["B"][1][0], f["B"][2][0]]
            f["U"][0][2], f["U"][1][2], f["U"][2][2] = tmp_f[0], tmp_f[1], tmp_f[2]
            f["F"][0][2], f["F"][1][2], f["F"][2][2] = tmp_d[0], tmp_d[1], tmp_d[2]
            f["D"][0][2], f["D"][1][2], f["D"][2][2] = tmp_b[2], tmp_b[1], tmp_b[0]
            f["B"][0][0], f["B"][1][0], f["B"][2][0] = tmp_u[2], tmp_u[1], tmp_u[0]

        elif base == "L":
            f["L"] = _rotation_cw(f["L"])
            tmp_u = [f["U"][0][0], f["U"][1][0], f["U"][2][0]]
            tmp_f = [f["F"][0][0], f["F"][1][0], f["F"][2][0]]
            tmp_d = [f["D"][0][0], f["D"][1][0], f["D"][2][0]]
            tmp_b = [f["B"][0][2], f["B"][1][2], f["B"][2][2]]
            f["U"][0][0], f["U"][1][0], f["U"][2][0] = tmp_b[2], tmp_b[1], tmp_b[0]
            f["B"][0][2], f["B"][1][2], f["B"][2][2] = tmp_d[2], tmp_d[1], tmp_d[0]
            f["D"][0][0], f["D"][1][0], f["D"][2][0] = tmp_f[0], tmp_f[1], tmp_f[2]
            f["F"][0][0], f["F"][1][0], f["F"][2][0] = tmp_u[0], tmp_u[1], tmp_u[2]

        return f

    base    = mouvement.rstrip("'2")
    suffixe = mouvement[len(base):]
    nb_quarts = 3 if suffixe == "'" else (2 if suffixe == "2" else 1)

    f = copy.deepcopy(faces)
    for _ in range(nb_quarts):
        f = _quart_cw(f)
    return f
