"""
main.py
-------
Chef d'orchestre du PoC de résolution de Rubik's Cube 3x3x3.

Flux d'exécution
----------------
1. Chargement séquentiel des 6 images de faces (face_U.png … face_B.png).
2. Analyse de chaque image via `vision.analyser_face_rubiks`.
3. Assemblage du dictionnaire `faces` et conversion en initiales pour Kociemba.
4. Validation combinatoire + résolution optimale via `solver.resoudre_cube`.
5. Affichage de la solution dans la console.
6. Simulation du guidage pas à pas :
   - application simulée de chaque mouvement sur l'état interne
   - détection d'un éventuel « faux mouvement » (simulation d'erreur)
   - recalcul dynamique de la solution à partir du nouvel état si nécessaire
7. Affichage des images annotées via cv2.imshow pour le debug visuel.

Usage
-----
    python main.py [--dossier CHEMIN] [--debug] [--no-gui]

    --dossier : chemin du dossier contenant les images (défaut : répertoire courant)
    --debug   : affiche des informations de diagnostic supplémentaires
    --no-gui  : désactive l'affichage des fenêtres OpenCV (mode console pur)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import vision
import solver

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

# Noms des fichiers images dans l'ordre des faces Kociemba
FICHIERS_FACES: dict[str, str] = {
    "U": "face_U.png",
    "R": "face_R.png",
    "F": "face_F.png",
    "D": "face_D.png",
    "L": "face_L.png",
    "B": "face_B.png",
}

# Delai (ms) entre les images lors de l'affichage de debug
DELAI_AFFICHAGE_MS = 1500

# Indice (0-8) de la facette à « corrompre » pour simuler un faux mouvement.
# None = pas de simulation d'erreur.
# Mettre un entier pour tester le mécanisme de recalcul dynamique.
SIMULATION_FAUX_MOUVEMENT_APRES_ETAPE: Optional[int] = 3  # ex. après le 4ᵉ mouvement

# ---------------------------------------------------------------------------
# Helpers d'affichage console
# ---------------------------------------------------------------------------

_COULEUR_TERMINAL = {
    "TITRE":    "\033[1;36m",   # cyan gras
    "SUCCES":   "\033[1;32m",   # vert gras
    "ERREUR":   "\033[1;31m",   # rouge gras
    "AVERT":    "\033[1;33m",   # jaune gras
    "INFO":     "\033[0;37m",   # gris
    "RESET":    "\033[0m",
}


def _c(texte: str, style: str) -> str:
    """Applique une couleur terminal si le terminal le supporte."""
    if sys.stdout.isatty():
        return f"{_COULEUR_TERMINAL.get(style, '')}{texte}{_COULEUR_TERMINAL['RESET']}"
    return texte


def _titre(texte: str) -> None:
    print("\n" + _c("=" * 60, "TITRE"))
    print(_c(f"  {texte}", "TITRE"))
    print(_c("=" * 60, "TITRE"))


def _ok(texte: str) -> None:
    print(_c(f"  ✔  {texte}", "SUCCES"))


def _err(texte: str) -> None:
    print(_c(f"  ✘  {texte}", "ERREUR"))


def _info(texte: str) -> None:
    print(_c(f"     {texte}", "INFO"))


def _avert(texte: str) -> None:
    print(_c(f"  ⚠  {texte}", "AVERT"))


# ---------------------------------------------------------------------------
# Étape 1 & 2 : chargement et analyse des 6 images
# ---------------------------------------------------------------------------

def charger_et_analyser_faces(
    dossier: Path,
    debug: bool = False,
    afficher_gui: bool = True,
) -> Optional[dict[str, list[str]]]:
    """
    Charge séquentiellement les 6 images de faces et les analyse via
    le module de vision.

    Parameters
    ----------
    dossier     : répertoire contenant les images
    debug       : affiche des informations supplémentaires
    afficher_gui: affiche les images annotées via cv2.imshow

    Returns
    -------
    Dictionnaire { 'U': [couleur0..couleur8], ... } ou None si une image
    n'a pas pu être analysée.
    """
    _titre("ÉTAPE 1/4 — Analyse des 6 faces")

    faces_couleurs: dict[str, list[str]] = {}
    images_annotees: dict[str, np.ndarray] = {}

    for face_id, nom_fichier in FICHIERS_FACES.items():
        chemin = dossier / nom_fichier

        # Vérification existence
        if not chemin.is_file():
            _err(f"Image manquante : {chemin}")
            return None

        # Chargement
        image_bgr = cv2.imread(str(chemin))
        if image_bgr is None:
            _err(f"Impossible de lire l'image : {chemin}")
            return None

        _info(f"Analyse de {nom_fichier}  ({image_bgr.shape[1]}×{image_bgr.shape[0]} px) …")

        # Analyse via vision.py
        succes, couleurs_9, image_annotee, msg_erreur = vision.analyser_face_rubiks(image_bgr)

        images_annotees[face_id] = image_annotee

        if not succes:
            _err(f"  Face {face_id} — échec : {msg_erreur}")
            if afficher_gui:
                cv2.imshow(f"ERREUR — Face {face_id}", image_annotee)
                cv2.waitKey(0)
            return None

        faces_couleurs[face_id] = couleurs_9

        _ok(f"Face {face_id} — {couleurs_9}")

        if debug:
            _info(f"    Valeurs brutes : {couleurs_9}")

    # Affichage groupé des images annotées
    if afficher_gui:
        _titre("  → Appuyez sur une touche pour passer à l'image suivante")
        for face_id, img in images_annotees.items():
            fenetre = f"Face analysée : {face_id}"
            cv2.imshow(fenetre, img)
            cv2.waitKey(DELAI_AFFICHAGE_MS)
            cv2.destroyWindow(fenetre)

    return faces_couleurs


# ---------------------------------------------------------------------------
# Étape 3 : conversion couleurs → initiales Kociemba + assemblage `faces`
# ---------------------------------------------------------------------------

def assembler_faces(
    faces_couleurs: dict[str, list[str]],
) -> Optional[dict[str, list[list[str]]]]:
    """
    Convertit les noms complets de couleurs en initiales Kociemba et
    construit le dictionnaire `faces`.

    Parameters
    ----------
    faces_couleurs : { 'U': ['BLANC', 'ROUGE', ...], ... }

    Returns
    -------
    Dictionnaire `faces` (matrices 3x3) ou None en cas d'erreur.
    """
    _titre("ÉTAPE 2/4 — Assemblage du cube")

    try:
        faces = solver.construire_faces(faces_couleurs)
    except (KeyError, ValueError) as exc:
        _err(str(exc))
        return None

    for face_id in solver.ORDRE_FACES_KOCIEMBA:
        mat = faces[face_id]
        _info(f"  Face {face_id} :  {mat[0]}")
        _info(f"            {mat[1]}")
        _info(f"            {mat[2]}")

    return faces


# ---------------------------------------------------------------------------
# Étape 4 : validation + résolution
# ---------------------------------------------------------------------------

def valider_et_resoudre(
    faces: dict[str, list[list[str]]],
) -> Optional[tuple[str, list[str]]]:
    """
    Valide la cohérence du cube puis calcule la solution Kociemba.

    Returns
    -------
    (solution_brute, liste_mouvements) ou None si échec.
    """
    _titre("ÉTAPE 3/4 — Validation et résolution")

    succes, solution, message = solver.resoudre_cube(faces)

    if not succes:
        _err(message)
        return None

    mouvements = solver.decompter_mouvements(solution)
    _ok(f"Solution trouvée en {len(mouvements)} mouvement(s) !")
    _info(f"  Séquence : {solution}")

    return solution, mouvements


# ---------------------------------------------------------------------------
# Étape 5 : simulation du guidage pas à pas
# ---------------------------------------------------------------------------

def simuler_guidage(
    faces_initiales: dict[str, list[list[str]]],
    mouvements: list[str],
    solution_initiale: str,
) -> None:
    """
    Simule le guidage pas à pas avec :
    - application virtuelle de chaque mouvement
    - injection optionnelle d'un faux mouvement pour tester le recalcul dynamique
    - recalcul de la solution si l'état courant n'est pas celui attendu

    Parameters
    ----------
    faces_initiales  : état initial du cube validé
    mouvements       : liste des mouvements de la solution initiale
    solution_initiale: chaîne brute de la solution (pour affichage)
    """
    _titre("ÉTAPE 4/4 — Simulation du guidage pas à pas")

    etat_courant = faces_initiales
    solution_courante = solution_initiale
    mouvements_courants = list(mouvements)
    faux_mouvement_injecte = False

    print(f"\n  Solution à appliquer : {_c(solution_courante, 'SUCCES')}")
    print(f"  Nombre de mouvements : {len(mouvements_courants)}\n")

    etape = 0
    while mouvements_courants:
        mouvement = mouvements_courants.pop(0)
        etape += 1

        print(f"  [{etape:>3}] Mouvement demandé : {_c(mouvement, 'TITRE')}")

        '''
        # --- Injection d'un faux mouvement (test du mécanisme de recalcul) ---
        if (
            SIMULATION_FAUX_MOUVEMENT_APRES_ETAPE is not None
            and etape == SIMULATION_FAUX_MOUVEMENT_APRES_ETAPE
            and not faux_mouvement_injecte
        ):
            _avert(f"  ⚡ SIMULATION : faux mouvement appliqué à l'étape {etape} !")
            # On applique un mouvement erroné (le suivant dans l'alphabet)
            faux = _choisir_faux_mouvement(mouvement)
            _avert(f"       Mouvement correct={mouvement}  →  faux mouvement={faux}")
            etat_courant = solver.appliquer_mouvement(etat_courant, faux)
            faux_mouvement_injecte = True

            # Recalcul dynamique
            _avert("  ↻  Recalcul de la solution à partir de l'état courant …")
            succes_recalc, nouvelle_solution, msg_recalc = solver.resoudre_cube(etat_courant)

            if not succes_recalc:
                _err(f"  Recalcul impossible : {msg_recalc}")
                return

            mouvements_courants = solver.decompter_mouvements(nouvelle_solution)
            solution_courante   = nouvelle_solution
            _ok(f"  Nouvelle solution ({len(mouvements_courants)} mvts) : {nouvelle_solution}")
            print()
            continue
        '''

        # --- Application normale du mouvement --------------------------------
        etat_courant = solver.appliquer_mouvement(etat_courant, mouvement)
        _ok(f"       Mouvement {mouvement} appliqué.")

        print(etat_courant)

        # Vérification intermédiaire tous les 5 mouvements
        if etape % 5 == 0 and mouvements_courants:
            _verifier_etat_intermediaire(etat_courant, etape)

    # --- Vérification finale : le cube est-il résolu ? -----------------------
    _titre("  VÉRIFICATION FINALE")
    if _cube_est_resolu(etat_courant):
        _ok("Le cube est RÉSOLU ! ✓")
    else:
        _avert("L'état final ne correspond pas à un cube résolu.")
        _info("Cela peut indiquer un problème dans la simulation des mouvements.")


def _choisir_faux_mouvement(mouvement_correct: str) -> str:
    """
    Choisit un mouvement différent du mouvement correct pour simuler
    une erreur. Retourne le mouvement suivant dans la liste standard.
    """
    faces_std = ["U", "R", "F", "D", "L", "B"]
    base = mouvement_correct.rstrip("'2")
    idx  = faces_std.index(base) if base in faces_std else 0
    faux_base = faces_std[(idx + 1) % len(faces_std)]
    # Même suffixe que le mouvement original si possible
    suffixe = mouvement_correct[len(base):]
    return faux_base + suffixe


def _cube_est_resolu(faces: dict[str, list[list[str]]]) -> bool:
    """
    Vérifie si toutes les facettes d'une face ont la même couleur
    (condition nécessaire et suffisante d'un cube résolu).
    """
    for face_id in solver.ORDRE_FACES_KOCIEMBA:
        matrice = faces[face_id]
        couleurs_face = [matrice[l][c] for l in range(3) for c in range(3)]
        if len(set(couleurs_face)) != 1:
            return False
    return True


def _verifier_etat_intermediaire(
    faces: dict[str, list[list[str]]],
    etape: int,
) -> None:
    """
    Tente un recalcul Kociemba sur l'état intermédiaire pour valider
    la cohérence de l'état interne (ne modifie pas le flux principal).
    """
    succes, sol, _ = solver.resoudre_cube(faces)
    if succes:
        nb = len(solver.decompter_mouvements(sol))
        _info(f"       → Vérification étape {etape} : état valide, "
              f"{nb} mouvement(s) restant(s) selon Kociemba.")
    else:
        _avert(f"       → Vérification étape {etape} : état incohérent "
               "(possible bogue dans appliquer_mouvement).")


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PoC Rubik's Cube — résolution par vision par ordinateur"
    )
    parser.add_argument(
        "--dossier",
        type=str,
        default=".",
        help="Chemin du dossier contenant les 6 images (défaut : répertoire courant)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Affiche des informations de diagnostic supplémentaires",
    )
    parser.add_argument(
        "--no-gui",
        dest="no_gui",
        action="store_true",
        help="Désactive l'affichage OpenCV (mode console pur)",
    )
    return parser.parse_args()


def main() -> int:
    """
    Fonction principale.

    Returns
    -------
    0 si tout s'est bien passé, 1 sinon.
    """
    args = parse_args()
    dossier = Path(args.dossier).resolve()
    afficher_gui = not args.no_gui

    _titre("Rubik's Cube Solver — PoC Vision par Ordinateur")
    _info(f"Dossier des images : {dossier}")
    _info(f"Mode debug        : {'oui' if args.debug else 'non'}")
    _info(f"Affichage GUI     : {'oui' if afficher_gui else 'non'}")

    t0 = time.perf_counter()

    # --- Étape 1 & 2 : vision ------------------------------------------------
    faces_couleurs = charger_et_analyser_faces(
        dossier, debug=args.debug, afficher_gui=afficher_gui
    )
    if faces_couleurs is None:
        _err("Arrêt : analyse des images échouée.")
        return 1

    # --- Étape 3 : assemblage ------------------------------------------------
    faces = assembler_faces(faces_couleurs)
    if faces is None:
        _err("Arrêt : assemblage du cube échoué.")
        return 1

    # --- Étape 4 : validation + résolution -----------------------------------
    resultat = valider_et_resoudre(faces)
    if resultat is None:
        _err("Arrêt : résolution échouée.")
        return 1

    solution, mouvements = resultat

    # --- Étape 5 : guidage pas à pas -----------------------------------------
    simuler_guidage(faces, mouvements, solution)

    t1 = time.perf_counter()
    _titre(f"Terminé en {t1 - t0:.2f} s")

    if afficher_gui:
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())
