#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
main.py — CHEF D'ORCHESTRE — RUBIK'S CUBE 3x3x3
==============================================================================
Architecture :
    CameraBuffer : thread unique qui lit cap.read() en boucle.
    Toutes les autres fonctions lisent via buf.lire() — aucun conflit caméra.

Flux par face :
    1. Console : instruction de rotation.
    2. Console : "Presentez la face et tapez '1' quand vous etes pret."
    3. '1' -> scan sur fenetre temporelle (vote majoritaire, progress bar live).
    4. Résultat affiché dans une fenetre + matrice console.
    5. Confirmation :
         '2' -> couleurs correctes, face suivante.
         '3' -> couleurs incorrectes, RESTART meme face.
    'q' -> abandon a tout moment.

Usage :
    python main.py [--duree N] [--debug]
==============================================================================
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from collections import Counter
from typing import Optional

import cv2
import numpy as np

import vision
import solver


# ==============================================================================
#  CONFIGURATION
# ==============================================================================

SEQUENCE_SCAN = [
    ("F", None,
     "Presentez la premiere face du cube (face AVANT)."),
    ("R", "DROITE",
     "Tournez le cube de 90 degres vers la DROITE."),
    ("L", "GAUCHE",
     "Revenez a la position initiale, puis tournez vers la GAUCHE de 90 degres."),
    ("U", "HAUT",
     "Revenez a la position initiale, puis inclinez vers le BAS de 90 degres\n"
     "     (la face du HAUT vient face a la camera)."),
    ("D", "BAS",
     "Revenez a la position initiale, puis inclinez vers le HAUT de 90 degres\n"
     "     (la face du BAS vient face a la camera)."),
    ("B", "ARRIERE",
     "Retournez le cube de 180 degres\n"
     "     (la face ARRIERE vient face a la camera)."),
]

ICONE_DIRECTION = {
    "DROITE": "->", "GAUCHE": "<-",
    "HAUT": "^",    "BAS": "v",
    "ARRIERE": "<>",
}


# ==============================================================================
#  CAMERA BUFFER — UN SEUL THREAD LIT cap.read()
# ==============================================================================

class CameraBuffer:
    """
    Thread daemon unique qui appelle cap.read() en boucle.
    Toutes les fonctions lisent la derniere frame via buf.lire().
    cap.read() n'est appele qu'ici — aucun conflit d'acces camera.
    """

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self._cap    = cap
        self._lock   = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._actif  = True
        self._thread = threading.Thread(target=self._boucle, daemon=True)

    def demarrer(self) -> None:
        self._thread.start()
        t0 = time.time()
        while self._frame is None and time.time() - t0 < 5.0:
            time.sleep(0.02)

    def arreter(self) -> None:
        self._actif = False

    def lire(self) -> Optional[np.ndarray]:
        """Retourne une copie thread-safe de la derniere frame, ou None."""
        with self._lock:
            if self._frame is None:
                return None
            return self._frame.copy()

    def _boucle(self) -> None:
        while self._actif:
            ret, frame = self._cap.read()
            if ret and frame is not None:
                with self._lock:
                    self._frame = frame
            else:
                time.sleep(0.01)


# ==============================================================================
#  HELPERS CONSOLE
# ==============================================================================

_ANSI = {
    "TITRE":  "\033[1;36m", "SUCCES": "\033[1;32m",
    "ERREUR": "\033[1;31m", "AVERT":  "\033[1;33m",
    "INFO":   "\033[0;37m", "RESET":  "\033[0m",
    "GRAS":   "\033[1m",
}

def _c(texte: str, style: str) -> str:
    if sys.stdout.isatty():
        return f"{_ANSI.get(style,'')}{texte}{_ANSI['RESET']}"
    return texte

def _titre(texte: str) -> None:
    sep = "=" * 64
    print(f"\n{_c(sep,'TITRE')}\n{_c('  '+texte,'TITRE')}\n{_c(sep,'TITRE')}")

def _ok(t):    print(_c(f"  ok  {t}", "SUCCES"))
def _err(t):   print(_c(f"  !! {t}", "ERREUR"))
def _info(t):  print(_c(f"     {t}", "INFO"))
def _avert(t): print(_c(f"  >> {t}", "AVERT"))
def _sep():    print(_c("  " + "-" * 60, "INFO"))

def _lire_entree() -> str:
    try:
        return input().strip()
    except (KeyboardInterrupt, EOFError):
        print("\n\n  [Interruption]")
        return ""


# ==============================================================================
#  AFFICHAGE OPENCV
# ==============================================================================

def _afficher(image: np.ndarray) -> None:
    """Affiche dans NOM_FENETRE_LIVE et pompe les evenements OpenCV."""
    cv2.imshow(vision.NOM_FENETRE_LIVE, image)
    cv2.waitKey(1)


def _run_live(buf: CameraBuffer, stop_event: threading.Event, msg: str) -> None:
    """
    Thread daemon : affiche le flux live annote jusqu'a ce que stop_event soit set.
    Annote avec les contours + couleurs detectees sur toute l'image.
    """
    while not stop_event.is_set():
        frame = buf.lire()
        if frame is None:
            time.sleep(0.03)
            cv2.waitKey(1)
            continue

        gris, img_clahe = vision.preparer_image(frame)
        canny    = vision.detecter_contours_canny(gris)
        facettes = vision.filtrer_facettes(canny, frame.shape[0] * frame.shape[1])
        ok, bbox, _ = vision.reconstruire_grille(facettes, frame)

        couleurs_live = []
        if ok and bbox is not None:
            for lig in range(3):
                for col in range(3):
                    hm, sm, vm = vision.extraire_valeur_hsv_mediane(
                        img_clahe, bbox, lig, col)
                    couleurs_live.append(vision.classifier_couleur_hsv(hm, sm, vm))

        img_annot = vision.annoter_frame_live(
            frame, facettes, bbox if ok else None,
            couleurs_live, img_clahe if ok else None,
            statut=msg, couleur_statut=(0, 220, 160),
        )
        cv2.imshow(vision.NOM_FENETRE_LIVE, img_annot)
        cv2.waitKey(1)
        time.sleep(0.04)


# ==============================================================================
#  CONFIRMATION APRES SCAN
# ==============================================================================

def _confirmer(
    buf: CameraBuffer,
    face_id: str,
    image_annotee: np.ndarray,
) -> str:
    """
    Affiche le resultat du scan et attend 2 (confirmer) ou 3 (rescanner).
    Le flux live continue dans NOM_FENETRE_LIVE pendant la question.
    Retourne '2', '3', ou '' (abandon).
    """
    titre_fen = f"Resultat — Face {face_id}"
    cv2.imshow(titre_fen, image_annotee)
    cv2.waitKey(1)

    stop_live = threading.Event()
    t_live = threading.Thread(
        target=lambda: _run_live(
            buf, stop_live,
            f"Face {face_id} | 2 = confirmer  3 = rescanner"),
        daemon=True,
    )
    t_live.start()

    print()
    print(_c("  ┌──────────────────────────────────────────────────────┐", "AVERT"))
    print(_c("  │  Verifiez les couleurs dans la fenetre de resultat.  │", "AVERT"))
    print(_c("  │   2  ->  Couleurs correctes, passer a la suite       │", "AVERT"))
    print(_c("  │   3  ->  Couleurs incorrectes, rescanner cette face  │", "AVERT"))
    print(_c("  └──────────────────────────────────────────────────────┘", "AVERT"))
    _avert("Votre choix (2 ou 3) : ")

    choix = ""
    while True:
        saisie = _lire_entree()
        if saisie == "" or saisie.lower() == "q":
            choix = ""
            break
        if saisie in ("2", "3"):
            choix = saisie
            break
        _avert(f"  '{saisie}' invalide — tapez 2 (OK) ou 3 (rescanner).")

    stop_live.set()
    t_live.join(timeout=0.3)
    cv2.destroyWindow(titre_fen)
    return choix


# ==============================================================================
#  PHASE 1 : SCAN INTERACTIF DES 6 FACES
# ==============================================================================

def scanner_6_faces(
    buf: CameraBuffer,
    duree_scan_s: float,
    debug: bool = False,
) -> Optional[dict[str, list[str]]]:
    """
    Pour chaque face :
        instruction -> attente '1' (live en fond) -> scan -> confirmation 2/3
    """
    faces_scannees:   dict[str, list[str]] = {}
    centres_detectes: dict[str, str]       = {}
    nb_total = len(SEQUENCE_SCAN)

    _titre("SCAN DES 6 FACES")
    _info(f"Fenetre de scan : {duree_scan_s:.0f}s  |  "
          f"accord : {vision.SCAN_SEUIL_ACCORD*100:.0f}%")
    _info("1 = lancer le scan  |  2 = confirmer  |  3 = rescanner  |  q = quitter")
    _sep()

    for idx, (face_id, direction, instruction_base) in enumerate(SEQUENCE_SCAN):

        centre_connu = centres_detectes.get(face_id)
        _titre(f"FACE {idx+1}/{nb_total} : {face_id}" +
               (f"  (centre attendu : {centre_connu})" if centre_connu else ""))

        # Instruction de rotation physique
        if direction is not None:
            print()
            print(_c(f"  {ICONE_DIRECTION.get(direction,'')}  {instruction_base}", "AVERT"))
        else:
            print()
            _info(instruction_base)
        print()

        nb_tentatives = 0

        while True:
            nb_tentatives += 1
            _sep()

            msg_live = (f"Face {face_id} — tapez '1' pour scanner"
                        + (f" | centre : {centre_connu}" if centre_connu else ""))

            if nb_tentatives == 1:
                _avert(f"Presentez la face {face_id} et tapez '1' quand pret : ")
            else:
                _avert(f"Reajustez et retapez '1'  [tentative {nb_tentatives}] : ")

            # Live en fond pendant l'attente de la saisie
            stop_live = threading.Event()
            t_live = threading.Thread(
                target=lambda ev=stop_live, m=msg_live: _run_live(buf, ev, m),
                daemon=True,
            )
            t_live.start()

            saisie = _lire_entree()
            stop_live.set()
            t_live.join(timeout=0.3)

            if saisie == "" or saisie.lower() == "q":
                _err("Abandon.")
                return None

            if saisie != "1":
                _avert(f"Entree '{saisie}' ignoree — tapez '1'.")
                continue

            # ── Scan sur fenetre temporelle ───────────────────────────────────
            _info(f"Scan en cours ({duree_scan_s:.0f}s)...")
            nom_affichage = (f"Face {face_id}" +
                             (f" | centre : {centre_connu}" if centre_connu else ""))

            succes, couleurs_9, image_annotee, msg_err = vision.scanner_face_fenetre_buffer(
                buf,
                nom_face     = nom_affichage,
                duree_s      = duree_scan_s,
                seuil_accord = vision.SCAN_SEUIL_ACCORD,
                cb_frame     = _afficher,
            )

            if not succes:
                _err(f"Scan echoue : {msg_err}")
                continue

            valide, msg_val = vision.valider_etat_partiel(couleurs_9)
            if not valide:
                _err(f"Couleurs incoherentes : {msg_val}")
                if debug:
                    _info(f"  Couleurs : {couleurs_9}")
                continue

            couleur_centre = couleurs_9[4]
            _ok(f"Scan OK ({nb_tentatives} tentative(s)). "
                f"Centre : {_c(couleur_centre, 'GRAS')} -> face '{face_id}'")
            vision.afficher_matrice_console(couleurs_9)
            if debug:
                _info(f"  Brut : {couleurs_9}")

            # ── Confirmation 2 / 3 ───────────────────────────────────────────
            choix = _confirmer(buf, face_id, image_annotee)

            if choix == "":
                _err("Abandon.")
                return None

            if choix == "3":
                _avert("Couleurs rejetees — nouvelle tentative.")
                continue

            # choix == "2" : confirme
            faces_scannees[face_id]   = couleurs_9
            centres_detectes[face_id] = couleur_centre
            _ok(f"Face {face_id} confirmee.")

            if idx + 1 < nb_total:
                _, dir_suiv, _ = SEQUENCE_SCAN[idx + 1]
                if dir_suiv:
                    print()
                    print(_c(f"  >> Prochaine : tournez vers la {dir_suiv}.", "AVERT"))
            break

    return faces_scannees


# ==============================================================================
#  PHASE 2 : MAPPING + VALIDATION + RESOLUTION
# ==============================================================================

def assembler_et_resoudre(
    faces_scannees: dict[str, list[str]],
) -> Optional[tuple[str, list[str], dict[str, str]]]:

    _titre("MAPPING DYNAMIQUE ET VALIDATION")

    succes_map, mapping, msg_map = solver.construire_mapping_depuis_centres(
        faces_scannees)
    if not succes_map:
        _err(f"Mapping impossible : {msg_map}")
        return None

    _ok("Mapping couleur -> face Kociemba :")
    for couleur, face_k in sorted(mapping.items(), key=lambda x: x[1]):
        _info(f"  {couleur:<8} -> '{face_k}'")

    try:
        faces = solver.construire_faces(faces_scannees)
    except (KeyError, ValueError) as exc:
        _err(f"Erreur assemblage : {exc}")
        return None

    _sep()
    for face_id in solver.ORDRE_FACES_KOCIEMBA:
        mat = faces[face_id]
        _info(f"  {face_id} (centre={mat[1][1]}) : "
              f"{mat[0]} / {mat[1]} / {mat[2]}")

    _sep()
    valide, msg_val = solver.valider_cube(faces)
    if not valide:
        _err(f"Cube invalide : {msg_val}")
        return None
    _ok("Validation OK : 9 x 6 couleurs, centres uniques.")

    _titre("RESOLUTION KOCIEMBA")
    succes_res, solution, msg_res = solver.resoudre_cube(faces, mapping)
    if not succes_res:
        _err(f"Resolution impossible : {msg_res}")
        return None

    mouvements = solver.decompter_mouvements(solution)
    _ok(f"Solution : {len(mouvements)} mouvement(s).")
    return solution, mouvements, mapping


# ==============================================================================
#  PHASE 3 : AFFICHAGE DE LA SOLUTION
# ==============================================================================

def afficher_solution(
    solution: str,
    mouvements: list[str],
    mapping: dict[str, str],
) -> None:
    _titre(f"SOLUTION — {len(mouvements)} MOUVEMENT(S)")
    inverse = {v: k for k, v in mapping.items()}

    print(f"\n  {_c('Sequence :', 'INFO')}  {_c(solution, 'SUCCES')}\n")
    _sep()
    for i, mvt in enumerate(mouvements, start=1):
        base    = mvt.rstrip("'2")
        suffixe = mvt[len(base):]
        couleur = inverse.get(base, base)
        direc   = {
            "": "90 deg horaire",
            "'": "90 deg anti-horaire",
            "2": "180 deg demi-tour",
        }.get(suffixe, suffixe)
        print(f"    {_c(f'[{i:>2}]','TITRE')}  {_c(mvt,'SUCCES'):<6}  "
              f"Face {_c(couleur,'GRAS')} ({base}) — {direc}")
    _sep()
    print()
    _ok("Appliquez ces mouvements dans l'ordre.")
    _info("Notation : ' = anti-horaire  |  2 = demi-tour")


# ==============================================================================
#  POINT D'ENTREE
# ==============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rubik's Cube Solver — Scan Manuel + Vote Majoritaire")
    parser.add_argument(
        "--duree", type=float, default=vision.SCAN_DUREE_S,
        help=f"Duree fenetre de scan en secondes (defaut : {vision.SCAN_DUREE_S})")
    parser.add_argument(
        "--debug", action="store_true",
        help="Affiche les couleurs brutes apres chaque scan")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    _titre("Rubik's Cube Solver — Scan Manuel + Vote Majoritaire")
    _info(f"Source camera  : {vision.SOURCE_CAMERA!r}")
    _info(f"Resolution     : {vision.RESOLUTION_CAMERA}")
    _info(f"Duree scan     : {args.duree:.0f}s  |  "
          f"accord : {vision.SCAN_SEUIL_ACCORD*100:.0f}%")
    _sep()

    t0 = time.perf_counter()

    _titre("INITIALISATION DE LA CAMERA")
    try:
        cap = vision.ouvrir_camera()
    except RuntimeError as exc:
        _err(str(exc))
        return 1

    w_reel = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_reel = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    _ok(f"Camera ouverte : {w_reel}x{h_reel} px")

    buf = CameraBuffer(cap)
    buf.demarrer()
    _ok("Buffer camera actif.")

    try:
        faces_scannees = scanner_6_faces(buf, args.duree, debug=args.debug)

        if faces_scannees is None:
            _err("Scan incomplet.")
            return 1

        _ok("6 faces scannees.")
        buf.arreter()
        cap.release()
        cv2.destroyAllWindows()
        _ok("Camera fermee.")

        resultat = assembler_et_resoudre(faces_scannees)
        if resultat is None:
            return 1

        solution, mouvements, mapping = resultat
        afficher_solution(solution, mouvements, mapping)

    except Exception as exc:
        _err(f"Erreur inattendue : {exc}")
        buf.arreter()
        cap.release()
        cv2.destroyAllWindows()
        raise

    _titre(f"Termine en {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
