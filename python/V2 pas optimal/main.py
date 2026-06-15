#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
main.py — CHEF D'ORCHESTRE — RUBIK'S CUBE 3x3x3 (Mode interactif vidéo)
==============================================================================
Machine à états interactive pour le scan des 6 faces via webcam ou caméra IP.

Flux d'exécution
----------------
1. Ouverture du flux vidéo (webcam ou caméra IP, configuré dans vision.py).
2. Pour chacune des 6 faces (ordre Kociemba : U, R, F, D, L, B) :
   a. Affichage continu du flux live dans une fenêtre OpenCV.
   b. Invite console : "Positionnez la face [X] et tapez '1' quand elle est
      stable."  (bouchon clavier de la future commande vocale)
   c. L'utilisateur tape '1' + Entrée → capture instantanée de la frame.
   d. Analyse via vision.analyser_face_rubiks() :
      - ÉCHEC (grille non détectée ou couleurs aberrantes) :
          Affichage de l'image annotée avec les erreurs + message console.
          Invitation à réajuster et retaper '1' (RESTART face courante).
      - SUCCÈS :
          Affichage de la matrice 3×3 dans la console.
          Affichage de l'image annotée dans la fenêtre OpenCV.
          Enregistrement dans le dictionnaire global.
          Passage à la face suivante.
3. Arrêt du flux vidéo après les 6 faces.
4. Validation combinatoire globale (54 facettes, centres uniques).
5. Calcul de la solution optimale via kociemba.
6. Affichage clair de la solution dans la console.

Usage
-----
    python main.py [--debug]

    --debug : affiche les valeurs HSV brutes de chaque facette
==============================================================================
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from typing import Optional

import cv2
import numpy as np

import vision
import solver


# ==============================================================================
#  CONFIGURATION DE LA MACHINE À ÉTATS
# ==============================================================================

# Ordre de scan des faces — obligatoire pour la chaîne Kociemba
ORDRE_SCAN: list[str] = ["U", "R", "F", "D", "L", "B"]

# Noms lisibles des faces pour les messages console
NOM_FACE: dict[str, str] = {
    "U": "U — HAUT   (blanc au centre)",
    "R": "R — DROITE  (rouge au centre)",
    "F": "F — FACE    (vert au centre)",
    "D": "D — BAS     (jaune au centre)",
    "L": "L — GAUCHE  (orange au centre)",
    "B": "B — DERRIÈRE (bleu au centre)",
}

# Durée (ms) d'affichage de la frame annotée après un scan réussi
# avant de passer à la face suivante
DELAI_AFFICHAGE_SUCCES_MS = 2000

# Durée (ms) d'affichage de la frame annotée après un scan en échec
DELAI_AFFICHAGE_ECHEC_MS  = 2500


# ==============================================================================
#  HELPERS D'AFFICHAGE CONSOLE (couleurs ANSI)
# ==============================================================================

_ANSI = {
    "TITRE":  "\033[1;36m",   # cyan gras
    "SUCCES": "\033[1;32m",   # vert gras
    "ERREUR": "\033[1;31m",   # rouge gras
    "AVERT":  "\033[1;33m",   # jaune gras
    "INFO":   "\033[0;37m",   # gris clair
    "RESET":  "\033[0m",
}


def _c(texte: str, style: str) -> str:
    """Entoure le texte de codes ANSI si le terminal les supporte."""
    if sys.stdout.isatty():
        return f"{_ANSI.get(style, '')}{texte}{_ANSI['RESET']}"
    return texte


def _titre(texte: str) -> None:
    sep = "═" * 62
    print(f"\n{_c(sep, 'TITRE')}")
    print(_c(f"  {texte}", "TITRE"))
    print(_c(sep, "TITRE"))


def _ok(texte: str) -> None:
    print(_c(f"  ✔  {texte}", "SUCCES"))


def _err(texte: str) -> None:
    print(_c(f"  ✘  {texte}", "ERREUR"))


def _info(texte: str) -> None:
    print(_c(f"     {texte}", "INFO"))


def _avert(texte: str) -> None:
    print(_c(f"  ⚠  {texte}", "AVERT"))


def _invite(texte: str) -> None:
    """Affiche une invite utilisateur en couleur distincte."""
    print(_c(f"\n  ▶  {texte}", "AVERT"))


# ==============================================================================
#  THREAD DE FLUX LIVE
# ==============================================================================

class FluxLive:
    """
    Thread dédié à l'affichage continu du flux vidéo dans une fenêtre OpenCV.

    Le thread lit les frames en boucle et les affiche dans NOM_FENETRE_LIVE.
    Il peut être mis en pause (pendant l'affichage d'une frame annotée) et
    repris sans recréer le thread.

    Attributes
    ----------
    cap      : cv2.VideoCapture partagé avec le thread principal
    en_pause : bool — si True, le thread s'arrête de lire/afficher
    actif    : bool — False = demande d'arrêt définitif du thread
    """

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self.cap      = cap
        self.en_pause = False
        self.actif    = True
        self._thread  = threading.Thread(target=self._boucle, daemon=True)

    def demarrer(self) -> None:
        self._thread.start()

    def pause(self) -> None:
        self.en_pause = True

    def reprendre(self) -> None:
        self.en_pause = False

    def arreter(self) -> None:
        self.actif    = False
        self.en_pause = False

    def _boucle(self) -> None:
        while self.actif:
            if self.en_pause:
                time.sleep(0.05)
                continue

            ret, frame = self.cap.read()
            if not ret or frame is None:
                time.sleep(0.05)
                continue

            # Overlays d'aide sur le flux live
            frame_affichage = self._dessiner_overlay(frame)
            cv2.imshow(vision.NOM_FENETRE_LIVE, frame_affichage)

            # Traitement des événements OpenCV (obligatoire pour que la
            # fenêtre réponde et se rafraîchisse correctement)
            cv2.waitKey(1)

    @staticmethod
    def _dessiner_overlay(frame: np.ndarray) -> np.ndarray:
        """
        Dessine un cadre de guidage et un message d'aide sur la frame live.
        La croix centrale aide l'utilisateur à centrer le cube.
        """
        img   = frame.copy()
        h, w  = img.shape[:2]
        cx, cy = w // 2, h // 2

        # Cadre central de guidage (carré 60 % de la hauteur)
        taille = int(min(h, w) * 0.55)
        x1 = cx - taille // 2
        y1 = cy - taille // 2
        x2 = cx + taille // 2
        y2 = cy + taille // 2
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 180), 2)

        # Croix centrale
        cv2.line(img, (cx - 15, cy), (cx + 15, cy), (0, 255, 180), 1)
        cv2.line(img, (cx, cy - 15), (cx, cy + 15), (0, 255, 180), 1)

        # Message d'aide en bas
        msg   = "Tapez '1' + Entree dans le terminal pour scanner"
        scale = max(0.45, min(0.65, w / 1000))
        (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        tx = (w - tw) // 2
        ty = h - 20

        cv2.rectangle(img, (tx - 5, ty - th - 5), (tx + tw + 5, ty + 5),
                      (20, 20, 20), cv2.FILLED)
        cv2.putText(img, msg, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 180), 1, cv2.LINE_AA)

        return img


# ==============================================================================
#  LECTURE SÉCURISÉE DE L'ENTRÉE CLAVIER
# ==============================================================================

def lire_entree_utilisateur(invite_msg: str) -> str:
    """
    Affiche une invite et attend que l'utilisateur tape une ligne.
    Gère proprement KeyboardInterrupt (Ctrl+C) pour quitter sans traceback.

    Returns
    -------
    La chaîne saisie, stripped. Chaîne vide si Ctrl+C.
    """
    try:
        return input(invite_msg).strip()
    except KeyboardInterrupt:
        print("\n\n  [Interruption clavier — fermeture]")
        return ""
    except EOFError:
        return ""


# ==============================================================================
#  PHASE 1 : SCAN INTERACTIF DES 6 FACES
# ==============================================================================

def scanner_6_faces(
    cap: cv2.VideoCapture,
    flux_live: FluxLive,
    debug: bool = False,
) -> Optional[dict[str, list[str]]]:
    """
    Machine à états interactive : guide l'utilisateur pour scanner les 6 faces.

    Pour chaque face, boucle jusqu'à succès :
        1. Invite console → attente de '1'
        2. Capture de la frame courante
        3. Analyse vision
        4a. SUCCÈS → enregistrement, affichage, passage à la face suivante
        4b. ÉCHEC  → affichage de l'erreur, invite à recommencer (RESTART)

    Parameters
    ----------
    cap       : flux vidéo ouvert
    flux_live : thread d'affichage live (géré ici pour pause/reprise)
    debug     : si True, affiche les valeurs HSV brutes

    Returns
    -------
    faces_couleurs : { 'U': ['BLANC', ...], ... } pour les 6 faces
    None           : si l'utilisateur abandonne (entrée vide ou Ctrl+C)
    """
    faces_couleurs: dict[str, list[str]] = {}

    _titre("SCAN DES 6 FACES — ACQUISITION INTERACTIVE")
    _info("Ordre de scan : U → R → F → D → L → B")
    _info("Tapez '1' dans le terminal quand la face est stable.")
    _info("Tapez 'q' pour abandonner.")

    nb_total = len(ORDRE_SCAN)

    for idx, face_id in enumerate(ORDRE_SCAN):
        nb_tentatives = 0

        _titre(f"FACE {idx + 1}/{nb_total} : {NOM_FACE[face_id]}")

        while True:
            nb_tentatives += 1

            if nb_tentatives == 1:
                _invite(
                    f"Positionnez la face {NOM_FACE[face_id]} devant la caméra\n"
                    "     et tapez '1' quand elle est prête et stable : "
                )
            else:
                _invite(
                    f"Réajustez le cube et retapez '1' pour rescanner "
                    f"(tentative {nb_tentatives}) : "
                )

            # --- Attente de la saisie utilisateur ----------------------------
            saisie = lire_entree_utilisateur("")

            if saisie == "":
                # Ctrl+C ou EOFError
                _err("Abandon demandé.")
                return None

            if saisie.lower() == "q":
                _err("Abandon demandé par l'utilisateur.")
                return None

            if saisie != "1":
                _avert(f"Entrée '{saisie}' ignorée — tapez '1' pour scanner.")
                continue

            # --- Capture de la frame -----------------------------------------
            flux_live.pause()
            time.sleep(0.05)  # laisse le thread finir son imshow en cours

            ret, frame = vision.capturer_frame(cap)

            if not ret or frame is None:
                flux_live.reprendre()
                _err("Capture échouée (caméra déconnectée ?).")
                _avert("Vérifiez la connexion et retapez '1'.")
                continue

            # --- Analyse vision (pipeline 7 étapes) --------------------------
            _info("Analyse en cours...")
            succes, couleurs_9, image_annotee, msg_erreur = vision.analyser_face_rubiks(frame)

            # Affichage de la frame annotée (succès ou échec)
            titre_fenetre = (
                f"Face {face_id} — {'SUCCÈS' if succes else 'ÉCHEC'}"
            )
            cv2.imshow(titre_fenetre, image_annotee)

            if not succes:
                # ── ÉCHEC : RESTART ──────────────────────────────────────────
                _err(f"Analyse échouée : {msg_erreur}")
                cv2.waitKey(DELAI_AFFICHAGE_ECHEC_MS)
                cv2.destroyWindow(titre_fenetre)
                flux_live.reprendre()
                continue

            # Validation partielle (inconnues, cohérence par face)
            valide, msg_validation = vision.valider_etat_partiel(couleurs_9)

            if not valide:
                _err(f"Couleurs incohérentes : {msg_validation}")
                cv2.waitKey(DELAI_AFFICHAGE_ECHEC_MS)
                cv2.destroyWindow(titre_fenetre)
                flux_live.reprendre()
                continue

            # ── SUCCÈS ───────────────────────────────────────────────────────
            _ok(f"Face {face_id} scannée avec succès ({nb_tentatives} tentative(s)).")

            vision.afficher_matrice_console(couleurs_9)

            if debug:
                _info(f"  Valeurs brutes : {couleurs_9}")

            faces_couleurs[face_id] = couleurs_9

            # Maintien de l'image annotée visible quelques secondes
            cv2.waitKey(DELAI_AFFICHAGE_SUCCES_MS)
            cv2.destroyWindow(titre_fenetre)

            # Reprise du flux live pour la face suivante
            flux_live.reprendre()
            break  # face suivante

    return faces_couleurs


# ==============================================================================
#  PHASE 2 : ASSEMBLAGE, VALIDATION ET RÉSOLUTION
# ==============================================================================

def assembler_et_resoudre(
    faces_couleurs: dict[str, list[str]],
) -> Optional[tuple[str, list[str]]]:
    """
    Construit le dictionnaire `faces`, valide la cohérence combinatoire
    globale du cube et calcule la solution Kociemba.

    Parameters
    ----------
    faces_couleurs : { 'U': ['BLANC', ...], ... } pour les 6 faces

    Returns
    -------
    (solution_brute, liste_mouvements) ou None si échec.
    """
    _titre("ASSEMBLAGE ET VALIDATION DU CUBE")

    # Construction des matrices 3×3
    try:
        faces = solver.construire_faces(faces_couleurs)
    except (KeyError, ValueError) as exc:
        _err(f"Erreur d'assemblage : {exc}")
        return None

    # Affichage du cube assemblé
    for face_id in solver.ORDRE_FACES_KOCIEMBA:
        mat = faces[face_id]
        _info(f"  Face {face_id} :  {mat[0]}")
        _info(f"           {mat[1]}")
        _info(f"           {mat[2]}")

    # Validation combinatoire globale
    _titre("VALIDATION COMBINATOIRE (54 facettes)")
    valide, msg_validation = solver.valider_cube(faces)

    if not valide:
        _err(f"Cube invalide : {msg_validation}")
        _avert("Rescannez les faces incriminées (relancez le programme).")
        return None

    _ok("Cube valide : 9 × 6 couleurs, centres uniques.")

    # Résolution Kociemba
    _titre("RÉSOLUTION KOCIEMBA")
    _info("Calcul de la solution optimale...")

    succes, solution, msg_erreur = solver.resoudre_cube(faces)

    if not succes:
        _err(f"Résolution impossible : {msg_erreur}")
        return None

    mouvements = solver.decompter_mouvements(solution)
    _ok(f"Solution trouvée en {len(mouvements)} mouvement(s) !")

    return solution, mouvements


# ==============================================================================
#  PHASE 3 : AFFICHAGE DE LA SOLUTION
# ==============================================================================

def afficher_solution(solution: str, mouvements: list[str]) -> None:
    """
    Affiche la solution de manière claire et lisible dans la console.

    Format de sortie :
        Séquence complète : R U R' U' F2 ...
        Détail mouvement par mouvement avec numérotation.
    """
    _titre(f"SOLUTION — {len(mouvements)} MOUVEMENT(S)")

    print(f"\n  {_c('Séquence complète :', 'INFO')}  "
          f"{_c(solution, 'SUCCES')}\n")

    print("  Détail :")
    for i, mvt in enumerate(mouvements, start=1):
        # Description lisible du mouvement
        description = _decrire_mouvement(mvt)
        print(f"    {_c(f'[{i:>2}]', 'TITRE')}  {_c(mvt, 'SUCCES'):<6}  {description}")

    print()
    _ok("Appliquez ces mouvements dans l'ordre pour résoudre le cube.")


def _decrire_mouvement(mvt: str) -> str:
    """Retourne une description en français d'un mouvement Singmaster."""
    base    = mvt.rstrip("'2")
    suffixe = mvt[len(base):]

    noms = {
        "U": "Face du Haut",
        "D": "Face du Bas",
        "F": "Face Avant",
        "B": "Face Arrière",
        "R": "Face Droite",
        "L": "Face Gauche",
    }
    directions = {
        "":  "90° horaire",
        "'": "90° anti-horaire",
        "2": "180° (demi-tour)",
    }

    nom_face  = noms.get(base, base)
    direction = directions.get(suffixe, suffixe)
    return f"{nom_face} — {direction}"


# ==============================================================================
#  POINT D'ENTRÉE
# ==============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rubik's Cube Solver — PoC interactif par vision (webcam/IP)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Affiche les valeurs HSV brutes de chaque facette lors du scan",
    )
    return parser.parse_args()


def main() -> int:
    """
    Point d'entrée principal.

    Returns
    -------
    0 : succès complet (6 faces scannées + solution affichée)
    1 : erreur ou abandon
    """
    args = parse_args()

    _titre("Rubik's Cube Solver — PoC Vision Interactif (PC)")
    _info(f"Source caméra  : {vision.SOURCE_CAMERA!r}")
    _info(f"Résolution     : {vision.RESOLUTION_CAMERA}")
    _info(f"Mode debug     : {'oui' if args.debug else 'non'}")
    _info("(Modifiez SOURCE_CAMERA dans vision.py pour changer de caméra)")

    t0 = time.perf_counter()

    # ── Ouverture de la caméra ────────────────────────────────────────────────
    _titre("INITIALISATION DE LA CAMÉRA")
    try:
        cap = vision.ouvrir_camera()
    except RuntimeError as exc:
        _err(str(exc))
        return 1

    # Vérification de la résolution réelle obtenue
    w_reel = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_reel = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    _ok(f"Caméra ouverte — résolution effective : {w_reel}×{h_reel} px")

    # ── Démarrage du flux live ────────────────────────────────────────────────
    flux_live = FluxLive(cap)
    flux_live.demarrer()
    _ok("Flux vidéo live démarré.")

    try:
        # ── Phase 1 : scan interactif des 6 faces ────────────────────────────
        faces_couleurs = scanner_6_faces(cap, flux_live, debug=args.debug)

        if faces_couleurs is None:
            _err("Scan incomplet — abandon.")
            return 1

        _ok("6 faces scannées avec succès.")

        # ── Arrêt du flux live (les 6 faces sont acquises) ───────────────────
        flux_live.arreter()
        cap.release()
        cv2.destroyAllWindows()
        _ok("Flux vidéo fermé.")

        # ── Phase 2 : assemblage + validation + résolution ───────────────────
        resultat = assembler_et_resoudre(faces_couleurs)

        if resultat is None:
            _err("Résolution impossible — vérifiez le scan des faces.")
            return 1

        solution, mouvements = resultat

        # ── Phase 3 : affichage de la solution ───────────────────────────────
        afficher_solution(solution, mouvements)

    except Exception as exc:
        _err(f"Erreur inattendue : {exc}")
        flux_live.arreter()
        cap.release()
        cv2.destroyAllWindows()
        raise

    t1 = time.perf_counter()
    _titre(f"Terminé en {t1 - t0:.1f} s")

    return 0


if __name__ == "__main__":
    sys.exit(main())
