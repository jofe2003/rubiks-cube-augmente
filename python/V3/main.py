#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
main.py — CHEF D'ORCHESTRE — RUBIK'S CUBE 3x3x3 (Mode interactif vidéo)
==============================================================================
Machine à états interactive avec cinématique spatiale de scan :

Ordre de scan (intuitif, suit la physique du cube tenu en main) :
    1. F  — Face AVANT       (face que l'utilisateur regarde naturellement)
    2. R  — Face DROITE      (rotation 90° vers la droite)
    3. L  — Face GAUCHE      (rotation 90° vers la gauche depuis F)
    4. U  — Face du HAUT     (rotation 90° vers le haut depuis F)
    5. D  — Face du BAS      (rotation 90° vers le bas depuis F)
    6. B  — Face ARRIÈRE     (retournement 180°)

Chaque face suit la boucle :
    Invite console → attente '1' → burst de N frames → vote majoritaire
    → SUCCÈS : enregistrement + affichage + face suivante
    → ÉCHEC  : message d'erreur + réinvite (RESTART)

Robustesse low-cost webcam intégrée :
    - Burst + vote majoritaire sur 7 frames (flou de bougé)
    - Filtre bilatéral + CLAHE (bruit + variations de luminosité)
    - Canny adaptatif (pièce sombre/lumineuse)
    - Fallback distance HSV (dérive balance des blancs)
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

# Ordre de scan spatial (suit la cinématique naturelle de rotation du cube)
ORDRE_SCAN: list[str] = ["F", "R", "L", "U", "D", "B"]

# Instructions de repositionnement pour passer de la face courante à la suivante
# Clé = face à scanner, valeur = instruction affichée AVANT le scan de cette face
INSTRUCTION_REPOSITIONNEMENT: dict[str, str] = {
    "F": "Tenez le cube normalement. La face AVANT (verte) face à la caméra.",
    "R": "Faites pivoter le cube de 90° vers la DROITE.\n"
         "     La face DROITE (rouge) doit maintenant faire face à la caméra.",
    "L": "Revenez à la position initiale, puis faites pivoter le cube de 90° vers la GAUCHE.\n"
         "     La face GAUCHE (orange) doit maintenant faire face à la caméra.",
    "U": "Revenez à la position initiale, puis inclinez le cube vers le BAS de 90°.\n"
         "     La face du HAUT (blanche) doit maintenant faire face à la caméra.",
    "D": "Revenez à la position initiale, puis inclinez le cube vers le HAUT de 90°.\n"
         "     La face du BAS (jaune) doit maintenant faire face à la caméra.",
    "B": "Retournez le cube de 180° (face arrière vers vous).\n"
         "     La face ARRIÈRE (bleue) doit maintenant faire face à la caméra.",
}

# Noms lisibles des faces
NOM_FACE: dict[str, str] = {
    "F": "F — AVANT    (vert au centre)",
    "R": "R — DROITE   (rouge au centre)",
    "L": "L — GAUCHE   (orange au centre)",
    "U": "U — HAUT     (blanc au centre)",
    "D": "D — BAS      (jaune au centre)",
    "B": "B — ARRIÈRE  (bleu au centre)",
}

# Durée (ms) d'affichage de la frame annotée après un scan réussi
DELAI_AFFICHAGE_SUCCES_MS = 2500
# Durée (ms) d'affichage après un échec
DELAI_AFFICHAGE_ECHEC_MS  = 2000


# ==============================================================================
#  HELPERS D'AFFICHAGE CONSOLE (codes ANSI)
# ==============================================================================

_ANSI = {
    "TITRE":  "\033[1;36m",
    "SUCCES": "\033[1;32m",
    "ERREUR": "\033[1;31m",
    "AVERT":  "\033[1;33m",
    "INFO":   "\033[0;37m",
    "RESET":  "\033[0m",
}


def _c(texte: str, style: str) -> str:
    if sys.stdout.isatty():
        return f"{_ANSI.get(style, '')}{texte}{_ANSI['RESET']}"
    return texte


def _titre(texte: str) -> None:
    sep = "═" * 64
    print(f"\n{_c(sep, 'TITRE')}")
    print(_c(f"  {texte}", "TITRE"))
    print(_c(sep, "TITRE"))


def _ok(texte: str)    -> None: print(_c(f"  ✔  {texte}", "SUCCES"))
def _err(texte: str)   -> None: print(_c(f"  ✘  {texte}", "ERREUR"))
def _info(texte: str)  -> None: print(_c(f"     {texte}", "INFO"))
def _avert(texte: str) -> None: print(_c(f"  ⚠  {texte}", "AVERT"))


def _invite(texte: str) -> None:
    print(_c(f"\n  ▶  {texte}", "AVERT"))


def _separateur() -> None:
    print(_c("  " + "─" * 60, "INFO"))


# ==============================================================================
#  THREAD DE FLUX LIVE
# ==============================================================================

class FluxLive:
    """
    Thread daemon affichant le flux vidéo en continu dans une fenêtre OpenCV.

    Peut être mis en pause (pendant le burst de capture / l'affichage d'une
    frame annotée) puis repris sans recréer le thread.
    """

    def __init__(self, cap: cv2.VideoCapture, face_courante: str = "?") -> None:
        self.cap           = cap
        self.face_courante = face_courante
        self.en_pause      = False
        self.actif         = True
        self._thread       = threading.Thread(target=self._boucle, daemon=True)

    def demarrer(self) -> None:
        self._thread.start()

    def mettre_a_jour_face(self, face_id: str) -> None:
        self.face_courante = face_id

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
                time.sleep(0.04)
                continue

            ret, frame = self.cap.read()
            if not ret or frame is None:
                time.sleep(0.04)
                continue

            frame_affichage = self._dessiner_overlay(frame)
            cv2.imshow(vision.NOM_FENETRE_LIVE, frame_affichage)
            cv2.waitKey(1)

    def _dessiner_overlay(self, frame: np.ndarray) -> np.ndarray:
        """
        Dessine sur le flux live :
            - Un cadre de guidage (carré 55 % de la hauteur)
            - Le nom de la face à scanner
            - L'instruction de repositionnement
            - Un message d'invite
        """
        img  = frame.copy()
        h, w = img.shape[:2]
        cx, cy = w // 2, h // 2

        # Cadre de guidage
        taille = int(min(h, w) * 0.52)
        x1, y1 = cx - taille // 2, cy - taille // 2
        x2, y2 = cx + taille // 2, cy + taille // 2
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 160), 2)

        # Grille 3×3 en tirets (guide visuel pour aligner le cube)
        pas = taille // 3
        for k in range(1, 3):
            pt1x, pt2x = x1 + k * pas, x1 + k * pas
            cv2.line(img, (pt1x, y1), (pt2x, y2), (0, 180, 130), 1)
            cv2.line(img, (x1, y1 + k * pas), (x2, y1 + k * pas), (0, 180, 130), 1)

        # Bandeau supérieur : face courante
        cv2.rectangle(img, (0, 0), (w, 38), (20, 20, 20), cv2.FILLED)
        label_face = f"Scanner : {NOM_FACE.get(self.face_courante, self.face_courante)}"
        cv2.putText(img, label_face, (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 160), 1, cv2.LINE_AA)

        # Bandeau inférieur : invite
        cv2.rectangle(img, (0, h - 36), (w, h), (20, 20, 20), cv2.FILLED)
        msg = "Tapez '1' + Entree dans le terminal pour scanner"
        (tw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        cv2.putText(img, msg, ((w - tw) // 2, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 220, 160), 1, cv2.LINE_AA)

        return img


# ==============================================================================
#  LECTURE SÉCURISÉE DE L'ENTRÉE CLAVIER
# ==============================================================================

def lire_entree_utilisateur() -> str:
    """Attend une saisie clavier. Retourne '' sur Ctrl+C ou EOF."""
    try:
        return input().strip()
    except (KeyboardInterrupt, EOFError):
        print("\n\n  [Interruption — fermeture]")
        return ""


# ==============================================================================
#  PHASE 1 : SCAN INTERACTIF DES 6 FACES (cinématique spatiale)
# ==============================================================================

def scanner_6_faces(
    cap: cv2.VideoCapture,
    flux_live: FluxLive,
    debug: bool = False,
) -> Optional[dict[str, list[str]]]:
    """
    Machine à états pour le scan des 6 faces selon la cinématique spatiale
    F → R → L → U → D → B.

    Pour chaque face :
        - Affiche l'instruction de repositionnement physique du cube
        - Attend la validation clavier '1'
        - Lance le burst de N frames + vote majoritaire (analyser_face_robuste)
        - En cas d'ÉCHEC : affiche l'erreur et reinvite (RESTART)
        - En cas de SUCCÈS : valide, enregistre et passe à la face suivante

    Returns
    -------
    faces_couleurs : { 'U': ['BLANC', ...], ... } pour les 6 faces
    None           : si abandon (Ctrl+C ou 'q')
    """
    faces_couleurs: dict[str, list[str]] = {}
    nb_total = len(ORDRE_SCAN)

    _titre("SCAN INTERACTIF DES 6 FACES")
    _info("Cinématique : F (avant) → R → L → U → D → B (arrière)")
    _info(f"Chaque scan analyse un burst de {vision.BURST_N_FRAMES} frames "
          f"(accord requis : {vision.BURST_SEUIL_ACCORD * 100:.0f} %).")
    _info("Tapez '1' pour scanner, 'q' pour abandonner.")

    for idx, face_id in enumerate(ORDRE_SCAN):
        nb_tentatives = 0
        flux_live.mettre_a_jour_face(face_id)

        _titre(f"FACE {idx + 1}/{nb_total} : {NOM_FACE[face_id]}")

        # Instruction de repositionnement physique
        instruction = INSTRUCTION_REPOSITIONNEMENT.get(face_id, "")
        if instruction:
            print(_c(f"\n  ↻  {instruction}", "AVERT"))

        while True:
            nb_tentatives += 1
            _separateur()

            if nb_tentatives == 1:
                _invite("Positionnez la face correctement dans le cadre et tapez '1' : ")
            else:
                _invite(
                    f"Réajustez le cube et retapez '1' pour rescanner "
                    f"[tentative {nb_tentatives}] : "
                )

            saisie = lire_entree_utilisateur()

            if saisie == "":
                _err("Abandon.")
                return None
            if saisie.lower() == "q":
                _err("Abandon demandé.")
                return None
            if saisie != "1":
                _avert(f"Entrée '{saisie}' ignorée — tapez '1' pour lancer le scan.")
                continue

            # --- Lancement du burst de capture --------------------------------
            _info(
                f"Capture du burst ({vision.BURST_N_FRAMES} frames, "
                f"intervalle {vision.BURST_DELAI_MS} ms)..."
            )
            flux_live.pause()
            time.sleep(0.06)  # laisse le thread finir son imshow en cours

            succes, couleurs_9, image_annotee, msg_erreur = vision.analyser_face_robuste(
                cap,
                n_frames    = vision.BURST_N_FRAMES,
                seuil_accord= vision.BURST_SEUIL_ACCORD,
            )

            # Affichage de la frame annotée (debug visuel)
            titre_fenetre = f"Scan face {face_id} — {'SUCCÈS' if succes else 'ÉCHEC'}"
            cv2.imshow(titre_fenetre, image_annotee)

            if not succes:
                # ── ÉCHEC niveau pipeline ────────────────────────────────────
                _err(f"Pipeline échoué : {msg_erreur}")
                cv2.waitKey(DELAI_AFFICHAGE_ECHEC_MS)
                cv2.destroyWindow(titre_fenetre)
                flux_live.reprendre()
                continue

            # --- Validation partielle (inconnues, cohérence) ------------------
            valide, msg_validation = vision.valider_etat_partiel(couleurs_9)

            if not valide:
                # ── ÉCHEC niveau couleurs ────────────────────────────────────
                _err(f"Couleurs incohérentes : {msg_validation}")
                if debug:
                    _info(f"  Couleurs reçues : {couleurs_9}")
                cv2.waitKey(DELAI_AFFICHAGE_ECHEC_MS)
                cv2.destroyWindow(titre_fenetre)
                flux_live.reprendre()
                continue

            # ── SUCCÈS ───────────────────────────────────────────────────────
            _ok(f"Face {face_id} validée en {nb_tentatives} tentative(s).")
            vision.afficher_matrice_console(couleurs_9)

            if debug:
                _info(f"  Couleurs brutes : {couleurs_9}")

            faces_couleurs[face_id] = couleurs_9

            cv2.waitKey(DELAI_AFFICHAGE_SUCCES_MS)
            cv2.destroyWindow(titre_fenetre)
            flux_live.reprendre()
            break

    return faces_couleurs


# ==============================================================================
#  PHASE 2 : ASSEMBLAGE, VALIDATION GLOBALE ET RÉSOLUTION
# ==============================================================================

def assembler_et_resoudre(
    faces_couleurs: dict[str, list[str]],
) -> Optional[tuple[str, list[str]]]:
    """
    Construit les matrices, valide les 54 facettes et calcule la solution.

    Returns
    -------
    (solution_brute, liste_mouvements) ou None si échec.
    """
    _titre("ASSEMBLAGE ET VALIDATION GLOBALE")

    try:
        faces = solver.construire_faces(faces_couleurs)
    except (KeyError, ValueError) as exc:
        _err(f"Erreur d'assemblage : {exc}")
        return None

    for face_id in solver.ORDRE_FACES_KOCIEMBA:
        mat = faces[face_id]
        _info(f"  Face {face_id} :  {mat[0]}")
        _info(f"           {mat[1]}")
        _info(f"           {mat[2]}")

    _separateur()

    valide, msg_validation = solver.valider_cube(faces)
    if not valide:
        _err(f"Cube invalide : {msg_validation}")
        _avert("Rescannez les faces incriminées.")
        return None

    _ok("Cube valide : 9 × 6 couleurs, centres uniques.")

    _titre("RÉSOLUTION KOCIEMBA")
    _info("Calcul de la solution optimale en cours...")

    succes, solution, msg_erreur = solver.resoudre_cube(faces)
    if not succes:
        _err(f"Résolution impossible : {msg_erreur}")
        return None

    mouvements = solver.decompter_mouvements(solution)
    _ok(f"Solution trouvée : {len(mouvements)} mouvement(s).")

    return solution, mouvements


# ==============================================================================
#  PHASE 3 : AFFICHAGE CLAIR DE LA SOLUTION
# ==============================================================================

def afficher_solution(solution: str, mouvements: list[str]) -> None:
    """
    Affiche la solution mouvement par mouvement avec description en français.
    """
    _titre(f"SOLUTION OPTIMALE — {len(mouvements)} MOUVEMENT(S)")

    print(f"\n  {_c('Séquence complète :', 'INFO')}  {_c(solution, 'SUCCES')}\n")
    print("  Détail mouvement par mouvement :")
    _separateur()

    for i, mvt in enumerate(mouvements, start=1):
        desc = _decrire_mouvement(mvt)
        print(f"    {_c(f'[{i:>2}]', 'TITRE')}  {_c(mvt, 'SUCCES'):<6}  {desc}")

    _separateur()
    print()
    _ok("Appliquez ces mouvements dans l'ordre pour résoudre le cube.")
    _info("Notation Singmaster : U=Haut, D=Bas, F=Avant, B=Arrière, R=Droite, L=Gauche")
    _info("Suffixe ' = sens anti-horaire  |  2 = demi-tour")


def _decrire_mouvement(mvt: str) -> str:
    """Retourne une description en français d'un mouvement Singmaster."""
    base    = mvt.rstrip("'2")
    suffixe = mvt[len(base):]
    noms = {
        "U": "Face du Haut",   "D": "Face du Bas",
        "F": "Face Avant",     "B": "Face Arrière",
        "R": "Face Droite",    "L": "Face Gauche",
    }
    directions = {"": "90° horaire", "'": "90° anti-horaire", "2": "180° demi-tour"}
    return f"{noms.get(base, base)} — {directions.get(suffixe, suffixe)}"


# ==============================================================================
#  POINT D'ENTRÉE
# ==============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rubik's Cube Solver — PoC interactif webcam bas de gamme"
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Affiche les couleurs brutes et valeurs HSV à chaque scan",
    )
    return parser.parse_args()


def main() -> int:
    args  = parse_args()

    _titre("Rubik's Cube Solver — PoC Vision Robuste (webcam low-cost)")
    _info(f"Source caméra  : {vision.SOURCE_CAMERA!r}")
    _info(f"Résolution     : {vision.RESOLUTION_CAMERA}")
    _info(f"Burst          : {vision.BURST_N_FRAMES} frames, "
          f"accord ≥ {vision.BURST_SEUIL_ACCORD * 100:.0f} %")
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

    w_reel = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_reel = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    _ok(f"Caméra ouverte — résolution effective : {w_reel}×{h_reel} px")

    # ── Démarrage du flux live ────────────────────────────────────────────────
    flux_live = FluxLive(cap, face_courante=ORDRE_SCAN[0])
    flux_live.demarrer()
    _ok("Flux vidéo live démarré.")

    try:
        # ── Phase 1 : scan interactif ─────────────────────────────────────────
        faces_couleurs = scanner_6_faces(cap, flux_live, debug=args.debug)

        if faces_couleurs is None:
            _err("Scan incomplet — abandon.")
            return 1

        _ok("6 faces scannées avec succès.")

        # ── Arrêt du flux live ────────────────────────────────────────────────
        flux_live.arreter()
        cap.release()
        cv2.destroyAllWindows()
        _ok("Flux vidéo fermé.")

        # ── Phase 2 : assemblage + validation + résolution ────────────────────
        resultat = assembler_et_resoudre(faces_couleurs)
        if resultat is None:
            _err("Résolution impossible — relancez et rescannez les faces incriminées.")
            return 1

        solution, mouvements = resultat

        # ── Phase 3 : affichage de la solution ────────────────────────────────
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
