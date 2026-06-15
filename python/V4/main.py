#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
main.py — CHEF D'ORCHESTRE — RUBIK'S CUBE 3x3x3 (Navigation spatiale)
==============================================================================
Architecture camera :
    Un unique thread (CameraBuffer) lit cap.read() en boucle et stocke
    la derniere frame dans self.frame (protege par un Lock).
    TOUTES les fonctions (live, compte a rebours, scan) lisent depuis
    ce buffer. cap.read() n'est JAMAIS appele ailleurs.

Cinematique de scan F -> R -> L -> U -> D -> B :
    1. Flux live continu dans la fenetre OpenCV.
    2. Instruction de rotation + invite console "tapez 1".
    3. Compte a rebours 3 s (flux live + overlay).
    4. Scan 5 s : vote majoritaire sur toutes les frames.
    5. SUCCES -> face suivante.  ECHEC -> RESTART meme face.

Usage :
    python main.py [--duree N] [--debug]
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
#  CONFIGURATION
# ==============================================================================

SEQUENCE_SCAN = [
    ("F", None,
     "Presentez la premiere face du cube (ce sera la face AVANT)."),
    ("R", "DROITE",
     "Tournez le cube de 90 degres vers la DROITE."),
    ("L", "GAUCHE",
     "Revenez a la position initiale, puis tournez de 90 degres vers la GAUCHE."),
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

DUREE_COMPTE_A_REBOURS_S = 3.0   # temps de positionnement avant le scan


# ==============================================================================
#  CAMERA BUFFER — UN SEUL THREAD LIT LA CAMERA
# ==============================================================================

class CameraBuffer:
    """
    Thread unique qui appelle cap.read() en boucle et expose la derniere
    frame via self.derniere_frame (thread-safe via Lock).

    Tous les consommateurs (live, compte a rebours, scan) lisent depuis
    ce buffer sans jamais toucher a cap.read() directement.
    """

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self._cap    = cap
        self._lock   = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._actif  = True
        self._thread = threading.Thread(target=self._boucle, daemon=True)

    def demarrer(self) -> None:
        self._thread.start()
        # Attendre la premiere frame valide avant de rendre la main
        t0 = time.time()
        while self._frame is None and time.time() - t0 < 5.0:
            time.sleep(0.02)

    def arreter(self) -> None:
        self._actif = False

    def lire(self) -> Optional[np.ndarray]:
        """Retourne une COPIE de la derniere frame, ou None si pas encore dispo."""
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
def _sep():    print(_c("  " + "-"*60, "INFO"))

def _lire_entree() -> str:
    try:
        return input().strip()
    except (KeyboardInterrupt, EOFError):
        print("\n\n  [Interruption]")
        return ""


# ==============================================================================
#  FLUX LIVE CONTINU
# ==============================================================================

def _afficher_live(buf: CameraBuffer, face_id: str, instruction: str) -> None:
    """
    Affiche le flux live dans NOM_FENETRE_LIVE avec un overlay d'aide.
    Appelee en boucle depuis scanner_6_faces pendant l'attente de '1'.
    Bloquant pendant LIVE_LOOP_MS ms puis retourne (non-bloquant par design).
    """
    frame = buf.lire()
    if frame is None:
        cv2.waitKey(10)
        return

    img  = frame.copy()
    h, w = img.shape[:2]

    # Cadre de guidage 3x3
    taille = int(min(h, w) * 0.52)
    cx, cy = w // 2, h // 2
    x1, y1 = cx - taille // 2, cy - taille // 2
    x2, y2 = cx + taille // 2, cy + taille // 2
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 160), 2)
    pas = taille // 3
    for k in range(1, 3):
        cv2.line(img, (x1 + k*pas, y1), (x1 + k*pas, y2), (0, 160, 120), 1)
        cv2.line(img, (x1, y1 + k*pas), (x2, y1 + k*pas), (0, 160, 120), 1)

    # Bandeau haut
    cv2.rectangle(img, (0, 0), (w, 38), (20, 20, 20), cv2.FILLED)
    cv2.putText(img, f"Prochaine face : {face_id}  |  {instruction[:55]}",
                (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 160), 1, cv2.LINE_AA)

    # Bandeau bas
    cv2.rectangle(img, (0, h-32), (w, h), (20, 20, 20), cv2.FILLED)
    cv2.putText(img, "Tapez '1' + Entree dans le terminal pour lancer le scan",
                (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 220, 160), 1, cv2.LINE_AA)

    cv2.imshow(vision.NOM_FENETRE_LIVE, img)
    cv2.waitKey(1)


# ==============================================================================
#  COMPTE A REBOURS (utilise le buffer, pas cap.read)
# ==============================================================================

def _compte_a_rebours(buf: CameraBuffer, duree_s: float, message: str) -> None:
    """
    Affiche un compte a rebours dans la fenetre OpenCV.
    Lit les frames depuis CameraBuffer (pas de cap.read ici).
    """
    t0 = time.time()
    while True:
        elapsed = time.time() - t0
        restant = duree_s - elapsed
        if restant <= 0:
            break

        frame = buf.lire()
        if frame is None:
            cv2.waitKey(30)
            continue

        img  = frame.copy()
        h, w = img.shape[:2]

        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), cv2.FILLED)
        cv2.addWeighted(overlay, 0.50, img, 0.50, 0, img)

        chiffre = str(int(restant) + 1)
        scale   = 4.5
        (tw, th), _ = cv2.getTextSize(chiffre, cv2.FONT_HERSHEY_SIMPLEX, scale, 8)
        cv2.putText(img, chiffre,
                    ((w - tw)//2, (h + th)//2),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 220, 160), 8, cv2.LINE_AA)

        for i, line in enumerate(message.split("\n")):
            line = line.strip()
            (lw, _), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            cv2.putText(img, line,
                        ((w - lw)//2, h//2 + th//2 + 50 + i*34),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 2, cv2.LINE_AA)

        cv2.imshow(vision.NOM_FENETRE_LIVE, img)
        cv2.waitKey(1)


# ==============================================================================
#  SCAN SUR FENETRE TEMPORELLE (utilise le buffer)
# ==============================================================================

def _scanner_face_depuis_buffer(
    buf: CameraBuffer,
    nom_face: str,
    duree_s: float,
    seuil_accord: float,
) -> tuple:
    """
    Vote majoritaire sur duree_s secondes depuis le CameraBuffer.

    Identique a vision.scanner_face_fenetre mais lit depuis buf.lire()
    au lieu de cap.read() — elimine tout conflit d'acces a la camera.

    Returns (succes, couleurs_9, meilleure_image_annotee, message_erreur).
    """
    from collections import Counter as _Counter

    resultats:    list[list[str]] = []
    annotees:     list[tuple]     = []
    grille_live:  Optional[tuple] = None
    couleurs_live: list           = []
    t_debut = time.time()

    while True:
        elapsed = time.time() - t_debut
        if elapsed >= duree_s:
            break

        frame = buf.lire()
        if frame is None:
            time.sleep(0.02)
            continue

        succes, couleurs, image_annotee, _ = vision.analyser_face_rubiks(frame)

        if succes and len(couleurs) == 9:
            resultats.append(couleurs)
            nb_connus = sum(1 for c in couleurs if c != vision.COULEUR_INCONNUE)
            annotees.append((nb_connus, image_annotee))
            couleurs_live = couleurs

            # Recupere la bbox live pour l'overlay
            gris_c, img_c = vision.preparer_image(frame)
            canny_c = vision.detecter_contours_canny(gris_c)
            fac_c   = vision.filtrer_facettes(canny_c, frame.shape[0]*frame.shape[1])
            ok_g, bbox_c, _ = vision.reconstruire_grille(fac_c, frame)
            if ok_g:
                grille_live = bbox_c

            # Fin anticipee si accord tres fort
            if len(resultats) >= 10:
                accord_global = True
                for idx_cell in range(9):
                    votes = [r[idx_cell] for r in resultats]
                    top_n = _Counter(votes).most_common(1)[0][1]
                    if top_n / len(resultats) < vision.SCAN_FIN_RAPIDE:
                        accord_global = False
                        break
                if accord_global:
                    break

        # Overlay de scan dans la fenetre
        img_overlay = vision._dessiner_overlay_scan(
            frame, nom_face, elapsed, duree_s,
            len(resultats), len(resultats),
            couleurs_live, grille_live,
        )
        cv2.imshow(vision.NOM_FENETRE_LIVE, img_overlay)
        cv2.waitKey(1)

    # Vote majoritaire
    nb_ok = len(resultats)
    if nb_ok == 0:
        return False, [], np.zeros((10, 10, 3), dtype=np.uint8), (
            "Aucune frame analysable. Verifiez la camera et l'eclairage."
        )

    min_accord_n = max(1, int(np.ceil(seuil_accord * nb_ok)))
    couleurs_vote: list[str] = []
    for idx_cell in range(9):
        votes    = [r[idx_cell] for r in resultats]
        top_c, top_n = Counter(votes).most_common(1)[0]
        couleurs_vote.append(top_c if top_n >= min_accord_n else vision.COULEUR_INCONNUE)

    annotees.sort(key=lambda x: x[0], reverse=True)
    meilleure_img = annotees[0][1] if annotees else np.zeros((10,10,3), dtype=np.uint8)
    vision._annoter_bilan_vote(meilleure_img, couleurs_vote, nb_ok)

    return True, couleurs_vote, meilleure_img, ""


# ==============================================================================
#  PHASE 1 : SCAN INTERACTIF DES 6 FACES
# ==============================================================================

def scanner_6_faces(
    buf: CameraBuffer,
    duree_scan_s: float,
    debug: bool = False,
) -> Optional[dict[str, list[str]]]:
    """
    Machine a etats : lit depuis CameraBuffer, jamais depuis cap directement.

    Boucle pour chaque face :
        - Flux live pendant l'attente de '1' (non-bloquant, rafraichi toutes les 50ms)
        - Compte a rebours 3 s
        - Scan vote majoritaire duree_scan_s s
        - Validation -> succes ou RESTART
    """
    faces_scannees:   dict[str, list[str]] = {}
    centres_detectes: dict[str, str]       = {}

    _titre("SCAN DES 6 FACES — NAVIGATION SPATIALE")
    _info(f"Fenetre de scan : {duree_scan_s:.0f} s par face  |  seuil accord : {vision.SCAN_SEUIL_ACCORD*100:.0f}%")
    _info("Tapez '1' pour lancer le scan, 'q' pour abandonner.")
    _sep()

    nb_total = len(SEQUENCE_SCAN)

    for idx, (face_id, direction, instruction_base) in enumerate(SEQUENCE_SCAN):

        centre_connu = centres_detectes.get(face_id)
        _titre(f"FACE {idx+1}/{nb_total} : {face_id}" +
               (f"  (centre attendu : {centre_connu})" if centre_connu else ""))

        # Instruction de rotation
        if direction is not None:
            print()
            print(_c(f"  {ICONE_DIRECTION.get(direction,'')}  {instruction_base}", "AVERT"))
            print()
        else:
            print()
            _info(instruction_base)
            print()

        nb_tentatives = 0

        while True:
            nb_tentatives += 1
            _sep()

            if nb_tentatives == 1:
                _avert(f"Positionnez la face {face_id} dans le cadre et tapez '1' : ")
            else:
                _avert(f"Reajustez et retapez '1'  [tentative {nb_tentatives}] : ")

            # ── Attente clavier avec flux live raffraichi ─────────────────────
            # On utilise un thread pour afficher le live pendant que le thread
            # principal bloque sur input(). Le live s'arrete des que '1' est tape.
            live_actif = threading.Event()
            live_actif.set()

            def _boucle_live():
                instruction_courte = instruction_base.split("\n")[0][:50]
                while live_actif.is_set():
                    _afficher_live(buf, face_id, instruction_courte)
                    time.sleep(0.05)

            t_live = threading.Thread(target=_boucle_live, daemon=True)
            t_live.start()

            saisie = _lire_entree()

            live_actif.clear()
            t_live.join(timeout=0.2)

            if saisie == "" or saisie.lower() == "q":
                _err("Abandon.")
                return None

            if saisie != "1":
                _avert(f"Entree '{saisie}' ignoree — tapez '1'.")
                continue

            # ── Compte a rebours 3 s ──────────────────────────────────────────
            _info("Positionnez le cube... scan dans 3 secondes.")
            _compte_a_rebours(buf, DUREE_COMPTE_A_REBOURS_S,
                              f"Scan face {face_id} dans...")

            # ── Scan sur fenetre temporelle ───────────────────────────────────
            _info(f"Scan en cours ({duree_scan_s:.0f} s)...")
            nom_affichage = f"Face {face_id}" + (
                f" — centre : {centre_connu}" if centre_connu else "")

            succes, couleurs_9, image_annotee, msg_err = _scanner_face_depuis_buffer(
                buf, nom_affichage, duree_scan_s, vision.SCAN_SEUIL_ACCORD)

            # Affiche le resultat du scan
            titre_fen = f"Scan {face_id} — {'OK' if succes else 'ECHEC'}"
            cv2.imshow(titre_fen, image_annotee)
            cv2.waitKey(1)

            if not succes:
                _err(f"Scan echoue : {msg_err}")
                cv2.waitKey(2000)
                cv2.destroyWindow(titre_fen)
                continue

            # Validation partielle
            valide, msg_val = vision.valider_etat_partiel(couleurs_9)
            if not valide:
                _err(f"Couleurs incoherentes : {msg_val}")
                if debug:
                    _info(f"  Couleurs : {couleurs_9}")
                cv2.waitKey(2000)
                cv2.destroyWindow(titre_fen)
                continue

            # ── SUCCES : affichage + confirmation utilisateur ─────────────────
            couleur_centre = couleurs_9[4]
            _ok(f"Scan face {face_id} termine ({nb_tentatives} tentative(s)).")
            _ok(f"Centre detecte : {_c(couleur_centre, 'GRAS')} -> face Kociemba '{face_id}'")
            vision.afficher_matrice_console(couleurs_9)
            if debug:
                _info(f"  Brut : {couleurs_9}")

            # L'image annotee reste affichee pendant la question de confirmation.
            # Un thread live maintient la fenetre principale active (evenements OpenCV).
            cv2.imshow(titre_fen, image_annotee)
            cv2.waitKey(1)

            # Flux live en arriere-plan pendant la question (fenetre principale active)
            confirmation_actif = threading.Event()
            confirmation_actif.set()

            def _live_confirmation():
                while confirmation_actif.is_set():
                    frame_live = buf.lire()
                    if frame_live is not None:
                        cv2.imshow(vision.NOM_FENETRE_LIVE, frame_live)
                    cv2.waitKey(1)
                    time.sleep(0.05)

            t_conf = threading.Thread(target=_live_confirmation, daemon=True)
            t_conf.start()

            # Question de confirmation
            print()
            print(_c("  ┌─────────────────────────────────────────────────────┐", "AVERT"))
            print(_c("  │  Verifiez les couleurs dans la fenetre annotee.     │", "AVERT"))
            print(_c("  │   2  ->  Couleurs correctes, passer a la suite      │", "AVERT"))
            print(_c("  │   3  ->  Couleurs incorrectes, rescanner cette face │", "AVERT"))
            print(_c("  └─────────────────────────────────────────────────────┘", "AVERT"))
            _avert("Votre choix (2 ou 3) : ")

            while True:
                choix = _lire_entree()

                if choix == "" or choix.lower() == "q":
                    confirmation_actif.clear()
                    t_conf.join(timeout=0.3)
                    cv2.destroyWindow(titre_fen)
                    _err("Abandon.")
                    return None

                if choix == "2":
                    # Couleurs confirmees -> on enregistre et on passe a la suite
                    confirmation_actif.clear()
                    t_conf.join(timeout=0.3)
                    cv2.destroyWindow(titre_fen)

                    faces_scannees[face_id]   = couleurs_9
                    centres_detectes[face_id] = couleur_centre

                    _ok(f"Face {face_id} confirmee.")

                    # Annonce prochaine rotation
                    if idx + 1 < nb_total:
                        _, dir_suiv, _ = SEQUENCE_SCAN[idx + 1]
                        if dir_suiv:
                            print()
                            print(_c(f"  >> Prochaine etape : tournez vers la {dir_suiv}.", "AVERT"))
                    break

                elif choix == "3":
                    # Couleurs incorrectes -> on ferme et on rescanne la meme face
                    confirmation_actif.clear()
                    t_conf.join(timeout=0.3)
                    cv2.destroyWindow(titre_fen)
                    _avert("Couleurs rejetees — nouvelle tentative de la meme face.")
                    break

                else:
                    _avert(f"Entree '{choix}' invalide — tapez 2 (confirmer) ou 3 (rescanner).")

            # Si choix==2 : break de la boucle while True (face validee)
            # Si choix==3 : on continue la boucle while True (nouvelle tentative)
            if choix == "2":
                break
            # choix == "3" : la boucle while True repart naturellement

    return faces_scannees


# ==============================================================================
#  PHASE 2 : MAPPING + VALIDATION + RESOLUTION
# ==============================================================================

def assembler_et_resoudre(
    faces_scannees: dict[str, list[str]],
) -> Optional[tuple[str, list[str], dict[str, str]]]:

    _titre("MAPPING DYNAMIQUE ET VALIDATION")

    succes_map, mapping, msg_map = solver.construire_mapping_depuis_centres(faces_scannees)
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
        _info(f"  Face {face_id} (centre={mat[1][1]}) : {mat[0]} / {mat[1]} / {mat[2]}")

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
    mapping_couleur_vers_face: dict[str, str],
) -> None:
    _titre(f"SOLUTION — {len(mouvements)} MOUVEMENT(S)")
    inverse = {v: k for k, v in mapping_couleur_vers_face.items()}

    print(f"\n  {_c('Sequence :', 'INFO')}  {_c(solution, 'SUCCES')}\n")
    _sep()
    for i, mvt in enumerate(mouvements, start=1):
        base    = mvt.rstrip("'2")
        suffixe = mvt[len(base):]
        couleur = inverse.get(base, base)
        direc   = {"": "90 deg horaire", "'": "90 deg anti-horaire",
                   "2": "180 deg demi-tour"}.get(suffixe, suffixe)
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
        description="Rubik's Cube Solver — Navigation spatiale + Scan temporel")
    parser.add_argument("--duree", type=float, default=vision.SCAN_DUREE_S,
        help=f"Duree fenetre de scan en secondes (defaut : {vision.SCAN_DUREE_S})")
    parser.add_argument("--debug", action="store_true",
        help="Affiche les couleurs brutes apres chaque scan")
    return parser.parse_args()


def main() -> int:
    from collections import Counter  # noqa: F401 — requis dans _scanner_face_depuis_buffer

    args = parse_args()

    _titre("Rubik's Cube Solver — Navigation Spatiale + Scan Temporel")
    _info(f"Source camera : {vision.SOURCE_CAMERA!r}")
    _info(f"Resolution    : {vision.RESOLUTION_CAMERA}")
    _info(f"Duree scan    : {args.duree:.0f} s  |  accord : {vision.SCAN_SEUIL_ACCORD*100:.0f}%")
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

    # ── CameraBuffer : seul consommateur de cap.read() ────────────────────────
    buf = CameraBuffer(cap)
    buf.demarrer()
    _ok("Buffer camera actif.")

    try:
        faces_scannees = scanner_6_faces(buf, args.duree, debug=args.debug)

        if faces_scannees is None:
            _err("Scan incomplet.")
            return 1

        _ok("6 faces scannees.")

        # Camera fermee seulement ici, apres les 6 scans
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

    _titre(f"Termine en {time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    # Counter est utilise dans _scanner_face_depuis_buffer (scope module)
    from collections import Counter
    sys.exit(main())
