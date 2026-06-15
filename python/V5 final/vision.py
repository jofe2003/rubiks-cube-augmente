#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
vision.py — MODULE VISION & ACQUISITION — RUBIK'S CUBE 3x3x3
==============================================================================
Pipeline robuste pour webcam intégrée 1280x720, cube à < 20 cm.

Etapes du pipeline :
  1  -> Gaussien 3x3 + CLAHE canal V (séparés : Canny vs HSV)
  2  -> Canny T1=20/T2=60 fixes + fermeture morpho 3x3
  3  -> Filtrage quadrilatères (AR, aire, dédup)
  4  -> Enveloppe globale -> grille bbox
  5  -> Subdivision + réduction ROI 20%
  6  -> Médiane HSV sur ROI (immunisé reflets)
  7  -> Classification seuils + fallback distance euclidienne
  8  -> Détection stabilité cube (fenêtre glissante)
  9  -> Vote majoritaire sur fenêtre temporelle

Signatures publiques :
    analyser_face_rubiks(image_bgr)
        -> (succes, couleurs_9, image_annotee, message_erreur)
    attendre_cube_stable(buf, timeout_s, duree_stabilite_s, cb_frame)
        -> (succes, message)
    scanner_face_fenetre_buffer(buf, nom_face, duree_s, seuil_accord)
        -> (succes, couleurs_9, image_annotee, message_erreur)
    ouvrir_camera()          -> cv2.VideoCapture
    capturer_frame(cap)      -> (succes, frame_bgr)
    valider_etat_partiel(couleurs_9) -> (valide, message)
    afficher_matrice_console(couleurs_9) -> None
==============================================================================
"""

import cv2
import numpy as np
import time
from collections import Counter


# ==============================================================================
#  CONFIGURATION CAMERA
# ==============================================================================

SOURCE_CAMERA     = 0
RESOLUTION_CAMERA = (1280, 720)
DELAI_CHAUFFE_CAM_S = 2.0
NOM_FENETRE_LIVE  = "Rubik's Cube — Vision"


# ==============================================================================
#  PARAMETRES DU PIPELINE
# ==============================================================================

# Gaussien 3x3 — rayon 1px, préserve joints noirs 3-5px
GAUSSIAN_KERNEL_SIZE = (3, 3)
GAUSSIAN_SIGMA       = 0

# CLAHE uniquement pour HSV, pas avant Canny
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_SIZE  = (8, 8)

# Canny seuils fixes bas (joints noirs >> T2=60 quelles que soient les conditions)
CANNY_T1          = 20
CANNY_T2          = 60
CANNY_APERTURE    = 3
CANNY_L2_GRADIENT = True

# Fermeture morpho 3x3 — referme interruptions de joints (1-3px, reflets ponctuels)
MORPH_KERNEL_SIZE = (3, 3)

# Filtrage géométrique des contours
POLY_APPROX_EPSILON_FACTOR = 0.04
ASPECT_RATIO_MIN = 0.65
ASPECT_RATIO_MAX = 1.55
AREA_RATIO_MIN   = 0.005
AREA_RATIO_MAX   = 0.15
NB_FACETTES_MIN  = 3
DIST_DEDUP       = 25

ROI_SHRINK_FACTOR = 0.20

# Détection stabilité cube
# Fraction des frames dans la fenêtre glissante qui doivent détecter un cube
STABILITE_SEUIL_FRAMES = 0.70
# Durée de la fenêtre glissante pour déclarer le cube stable
STABILITE_FENETRE_S    = 1.2
# Variation max de la bbox entre frames consécutives (px) pour être "stable"
STABILITE_BBOX_DELTA   = 60

# Scan temporel
SCAN_DUREE_S      = 5.0
SCAN_SEUIL_ACCORD = 0.60
SCAN_FIN_RAPIDE   = 0.85

# Seuils HSV — H∈[0,179], S∈[0,255], V∈[0,255]
HSV_SEUILS = {
    'BLANC': {
        'plages': [(0, 179, 0, 70, 140, 255)],
        'couleur_bgr': (255, 255, 255),
        'centre_hsv': (0, 20, 200),
    },
    'JAUNE': {
        'plages': [(21, 38, 90, 255, 80, 255)],
        'couleur_bgr': (0, 230, 230),
        'centre_hsv': (28, 220, 200),
    },
    'ORANGE': {
        'plages': [(5, 20, 90, 255, 60, 255)],
        'couleur_bgr': (0, 100, 220),
        'centre_hsv': (12, 160, 170),
    },
    'ROUGE': {
        'plages': [(0, 4, 90, 255, 60, 255), (165, 179, 90, 255, 60, 255)],
        'couleur_bgr': (20, 20, 200),
        'centre_hsv': (0, 200, 150),
    },
    'VERT': {
        'plages': [(45, 90, 55, 255, 40, 255)],
        'couleur_bgr': (0, 180, 40),
        'centre_hsv': (65, 200, 160),
    },
    'BLEU': {
        'plages': [(90, 135, 60, 255, 40, 255)],
        'couleur_bgr': (200, 60, 10),
        'centre_hsv': (110, 200, 150),
    },
}

FALLBACK_DISTANCE_MAX = 0.40
COULEUR_INCONNUE      = 'INCONNU'
COULEUR_INCONNUE_BGR  = (128, 128, 128)


# ==============================================================================
#  GESTION DE LA CAMERA
# ==============================================================================

def ouvrir_camera() -> cv2.VideoCapture:
    """Ouvre et initialise la caméra. Raises RuntimeError si impossible."""
    cap = cv2.VideoCapture(SOURCE_CAMERA)
    if not cap.isOpened():
        raise RuntimeError(
            f"Impossible d'ouvrir la camera (source : {SOURCE_CAMERA!r}).\n"
            "  Verifiez que la camera est branchee."
        )
    if RESOLUTION_CAMERA is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  RESOLUTION_CAMERA[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, RESOLUTION_CAMERA[1])
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    t0 = time.time()
    while time.time() - t0 < DELAI_CHAUFFE_CAM_S:
        cap.read()
    return cap


def capturer_frame(cap: cv2.VideoCapture) -> tuple:
    """Capture une frame. Retourne (succes, frame_bgr)."""
    ret, frame = cap.read()
    if not ret or frame is None:
        return False, None
    return True, frame


# ==============================================================================
#  ETAPE 1 : PREPARATION
# ==============================================================================

def preparer_image(image_bgr: np.ndarray) -> tuple:
    """
    Retourne (gris_pour_canny, image_bgr_clahe).
    gris_pour_canny : gaussien 3x3 seulement, pas de CLAHE.
    image_bgr_clahe : gaussien + CLAHE sur canal V, pour la classification HSV.
    """
    img_gauss = cv2.GaussianBlur(image_bgr, GAUSSIAN_KERNEL_SIZE, GAUSSIAN_SIGMA)
    gris      = cv2.cvtColor(img_gauss, cv2.COLOR_BGR2GRAY)

    hsv      = cv2.cvtColor(img_gauss, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    clahe    = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_SIZE)
    v_clahe  = clahe.apply(v_ch)
    img_clahe = cv2.cvtColor(cv2.merge([h_ch, s_ch, v_clahe]), cv2.COLOR_HSV2BGR)

    return gris, img_clahe


# ==============================================================================
#  ETAPE 2 : CANNY + FERMETURE MORPHO
# ==============================================================================

def detecter_contours_canny(image_grise: np.ndarray) -> np.ndarray:
    """Canny T1=20/T2=60 + fermeture morphologique 3x3."""
    canny = cv2.Canny(image_grise, CANNY_T1, CANNY_T2,
                      apertureSize=CANNY_APERTURE, L2gradient=CANNY_L2_GRADIENT)
    noyau = cv2.getStructuringElement(cv2.MORPH_RECT, MORPH_KERNEL_SIZE)
    return cv2.morphologyEx(canny, cv2.MORPH_CLOSE, noyau)


# ==============================================================================
#  ETAPE 3 : FILTRAGE DES CONTOURS
# ==============================================================================

def filtrer_facettes(image_canny: np.ndarray, surface_image: int) -> list:
    """Sélectionne les contours quadrilatéraux ressemblant à des facettes."""
    contours_bruts, _ = cv2.findContours(
        image_canny, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    facettes_valides = []
    for contour in contours_bruts:
        perimetre = cv2.arcLength(contour, closed=True)
        epsilon   = POLY_APPROX_EPSILON_FACTOR * perimetre
        approx    = cv2.approxPolyDP(contour, epsilon, closed=True)
        if len(approx) != 4:
            continue
        _, _, w, h = cv2.boundingRect(approx)
        if h == 0:
            continue
        if not (ASPECT_RATIO_MIN <= float(w) / float(h) <= ASPECT_RATIO_MAX):
            continue
        aire  = cv2.contourArea(approx)
        ratio = aire / surface_image
        if not (AREA_RATIO_MIN <= ratio <= AREA_RATIO_MAX):
            continue
        facettes_valides.append(approx)

    facettes_valides.sort(key=lambda c: cv2.contourArea(c), reverse=True)
    facettes_uniques = []
    for candidat in facettes_valides:
        M = cv2.moments(candidat)
        if M['m00'] == 0:
            continue
        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])
        trop_proche = False
        for garde in facettes_uniques:
            Mg = cv2.moments(garde)
            if Mg['m00'] == 0:
                continue
            gx = int(Mg['m10'] / Mg['m00'])
            gy = int(Mg['m01'] / Mg['m00'])
            if abs(cx - gx) < DIST_DEDUP and abs(cy - gy) < DIST_DEDUP:
                trop_proche = True
                break
        if not trop_proche:
            facettes_uniques.append(candidat)

    return facettes_uniques


# ==============================================================================
#  ETAPE 4 : RECONSTRUCTION GRILLE
# ==============================================================================

def reconstruire_grille(facettes: list, image_bgr: np.ndarray) -> tuple:
    """
    Enveloppe globale -> bbox de la grille.
    Retourne (succes, grille_bbox, message_erreur).
    """
    if len(facettes) < NB_FACETTES_MIN:
        return False, None, (
            f"{len(facettes)} contour(s) valide(s) (min {NB_FACETTES_MIN})."
        )
    tous_les_points = np.vstack([c.reshape(-1, 2) for c in facettes])
    gx, gy, gw, gh  = cv2.boundingRect(tous_les_points)
    h_img, w_img    = image_bgr.shape[:2]
    if (gw * gh) / (w_img * h_img) < 0.04:
        return False, None, "Grille trop petite — rapprochez le cube."
    return True, (gx, gy, gw, gh), ""


# ==============================================================================
#  ETAPES 5 & 6 : ROI + MEDIANE HSV
# ==============================================================================

def extraire_valeur_hsv_mediane(
    image_bgr_clahe: np.ndarray,
    grille_bbox: tuple,
    ligne: int,
    col: int,
) -> tuple:
    """Médiane H,S,V sur le ROI central réduit d'une cellule."""
    gx, gy, gw, gh = grille_bbox
    h_img, w_img   = image_bgr_clahe.shape[:2]
    cell_w   = gw / 3.0
    cell_h   = gh / 3.0
    shrink_x = cell_w * (ROI_SHRINK_FACTOR / 2.0)
    shrink_y = cell_h * (ROI_SHRINK_FACTOR / 2.0)
    x1 = max(0, min(int(gx + col       * cell_w + shrink_x), w_img - 1))
    y1 = max(0, min(int(gy + ligne      * cell_h + shrink_y), h_img - 1))
    x2 = max(x1 + 1, min(int(gx + (col + 1) * cell_w - shrink_x), w_img))
    y2 = max(y1 + 1, min(int(gy + (ligne+1)  * cell_h - shrink_y), h_img))
    roi_bgr    = image_bgr_clahe[y1:y2, x1:x2]
    roi_hsv    = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    pixels_hsv = roi_hsv.reshape(-1, 3).astype(np.float32)
    mediane    = np.median(pixels_hsv, axis=0)
    return float(mediane[0]), float(mediane[1]), float(mediane[2])


def calculer_roi_coords(grille_bbox: tuple, ligne: int, col: int) -> tuple:
    """Retourne (x1,y1,x2,y2) du ROI réduit pour le dessin."""
    gx, gy, gw, gh = grille_bbox
    cell_w   = gw / 3.0
    cell_h   = gh / 3.0
    shrink_x = cell_w * (ROI_SHRINK_FACTOR / 2.0)
    shrink_y = cell_h * (ROI_SHRINK_FACTOR / 2.0)
    return (
        int(gx + col       * cell_w + shrink_x),
        int(gy + ligne      * cell_h + shrink_y),
        int(gx + (col + 1) * cell_w - shrink_x),
        int(gy + (ligne+1)  * cell_h - shrink_y),
    )


# ==============================================================================
#  ETAPE 7 : CLASSIFICATION HSV + FALLBACK DISTANCE
# ==============================================================================

def classifier_couleur_hsv(h: float, s: float, v: float) -> str:
    """
    Niveau 1 : seuils stricts (ordre BLANC > JAUNE > ORANGE > ROUGE > VERT > BLEU).
    Niveau 2 : fallback distance euclidienne normalisée (H/90, S/255, V/255).
    """
    for nom_couleur, definition in HSV_SEUILS.items():
        for (h_min, h_max, s_min, s_max, v_min, v_max) in definition['plages']:
            if h_min <= h <= h_max and s_min <= s <= s_max and v_min <= v <= v_max:
                return nom_couleur

    h_n, s_n, v_n = h / 90.0, s / 255.0, v / 255.0
    meilleur_nom   = COULEUR_INCONNUE
    meilleure_dist = float('inf')
    for nom_couleur, definition in HSV_SEUILS.items():
        hc, sc, vc = definition['centre_hsv']
        dist = ((h_n - hc/90.0)**2 + (s_n - sc/255.0)**2 + (v_n - vc/255.0)**2) ** 0.5
        if nom_couleur == 'ROUGE':
            dist2 = ((h_n - 179/90.0)**2 + (s_n - sc/255.0)**2 + (v_n - vc/255.0)**2) ** 0.5
            dist  = min(dist, dist2)
        if dist < meilleure_dist:
            meilleure_dist = dist
            meilleur_nom   = nom_couleur

    return meilleur_nom if meilleure_dist <= FALLBACK_DISTANCE_MAX else COULEUR_INCONNUE


# ==============================================================================
#  ANNOTATION PLEIN CADRE (pas de carré de guidage fixe)
# ==============================================================================

def annoter_frame_live(
    image_bgr: np.ndarray,
    facettes: list,
    grille_bbox: tuple | None,
    couleurs: list,
    img_clahe: np.ndarray | None = None,
    statut: str = "",
    couleur_statut: tuple = (0, 220, 160),
) -> np.ndarray:
    """
    Annote une frame avec les résultats du pipeline sur toute l'image.
    Pas de carré de guidage fixe — les annotations suivent le cube détecté.

    Dessine :
      - Contours verts des facettes détectées
      - Rectangle cyan autour de la grille (bbox)
      - Disques de couleur + labels dans chaque cellule si grille détectée
      - Bandeau de statut en bas
    """
    img  = image_bgr.copy()
    h, w = img.shape[:2]

    # Contours des facettes détectées
    for cnt in facettes:
        cv2.drawContours(img, [cnt], -1, (0, 200, 60), 2)

    if grille_bbox is not None:
        gx, gy, gw, gh = grille_bbox

        # Rectangle autour de la grille
        cv2.rectangle(img, (gx, gy), (gx + gw, gy + gh), (255, 180, 0), 2)

        # Lignes de subdivision 3x3
        for k in range(1, 3):
            cv2.line(img, (gx + k*gw//3, gy), (gx + k*gw//3, gy+gh), (180, 140, 0), 1)
            cv2.line(img, (gx, gy + k*gh//3), (gx+gw, gy + k*gh//3), (180, 140, 0), 1)

        # Couleurs des cellules
        for lig in range(3):
            for col in range(3):
                idx = lig * 3 + col
                if idx < len(couleurs):
                    coul = couleurs[idx]
                    bgr  = HSV_SEUILS.get(coul, {}).get('couleur_bgr', COULEUR_INCONNUE_BGR)
                    ccx  = int(gx + (col  + 0.5) * gw / 3)
                    ccy  = int(gy + (lig  + 0.5) * gh / 3)

                    # Disque de couleur
                    cv2.circle(img, (ccx, ccy), 14, bgr, -1)
                    cv2.circle(img, (ccx, ccy), 14, (20, 20, 20), 1)

                    # Label de couleur sous le disque
                    label = coul[:3] if coul != COULEUR_INCONNUE else "???"
                    scale = max(0.32, min(0.45, w / 1000))
                    (lw, lh), _ = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
                    cv2.putText(img, label,
                                (ccx - lw//2, ccy + 28),
                                cv2.FONT_HERSHEY_SIMPLEX, scale,
                                bgr, 1, cv2.LINE_AA)

                    # Valeurs HSV en petit si image CLAHE disponible
                    if img_clahe is not None:
                        hm, sm, vm = extraire_valeur_hsv_mediane(
                            img_clahe, grille_bbox, lig, col)
                        rx1, ry1, rx2, ry2 = calculer_roi_coords(grille_bbox, lig, col)
                        cv2.putText(img,
                                    f"H{hm:.0f}S{sm:.0f}V{vm:.0f}",
                                    (rx1 + 2, ry2 - 3),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.25,
                                    (160, 160, 160), 1, cv2.LINE_AA)

    # Bandeau de statut en bas
    cv2.rectangle(img, (0, h - 30), (w, h), (20, 20, 20), cv2.FILLED)
    cv2.putText(img, statut, (8, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, couleur_statut, 1, cv2.LINE_AA)

    return img


# ==============================================================================
#  ETAPE 8 : DETECTION AUTOMATIQUE DE STABILITE DU CUBE
# ==============================================================================

def attendre_cube_stable(
    buf,                        # CameraBuffer (import circulaire evite par duck typing)
    timeout_s: float   = 15.0,
    duree_stabilite_s: float = STABILITE_FENETRE_S,
    cb_frame=None,              # callback(image_annotee) pour affichage externe
) -> tuple:
    """
    Surveille le flux vidéo jusqu'à ce qu'un cube soit détecté et stable.

    Algorithme (fenêtre glissante) :
        - Analyse chaque frame du buffer (pipeline étapes 1→4).
        - Maintient une liste des résultats des N dernières secondes.
        - Déclare le cube "stable" quand :
            a) >= STABILITE_SEUIL_FRAMES (70%) des frames dans la fenêtre
               ont une grille valide.
            b) La bbox ne varie pas de plus de STABILITE_BBOX_DELTA px
               entre les frames successives valides.
        - Timeout si rien détecté au bout de timeout_s secondes.

    Parameters
    ----------
    buf               : CameraBuffer (duck typing : doit avoir .lire())
    timeout_s         : durée max d'attente avant de rendre la main (échec)
    duree_stabilite_s : longueur de la fenêtre glissante
    cb_frame          : appelé à chaque frame avec l'image annotée (affichage)

    Returns
    -------
    (succes, message) :
        succes=True  -> cube stable détecté, le scan peut démarrer
        succes=False -> timeout atteint
    """
    historique: list[tuple] = []   # (timestamp, bbox_ou_None)
    t_debut = time.time()

    while True:
        elapsed = time.time() - t_debut
        if elapsed >= timeout_s:
            if cb_frame:
                frame = buf.lire()
                if frame is not None:
                    img_vide = annoter_frame_live(
                        frame, [], None, [],
                        statut=f"Aucun cube detecte ({elapsed:.0f}s) — "
                               "Presentez le cube ou tapez '1'",
                        couleur_statut=(0, 80, 220),
                    )
                    cb_frame(img_vide)
            return False, f"Timeout : aucun cube stable detecte en {timeout_s:.0f} s."

        frame = buf.lire()
        if frame is None:
            time.sleep(0.02)
            continue

        # Pipeline détection
        gris_c, img_clahe = preparer_image(frame)
        canny_c   = detecter_contours_canny(gris_c)
        facettes  = filtrer_facettes(canny_c, frame.shape[0] * frame.shape[1])
        ok, bbox, _ = reconstruire_grille(facettes, frame)

        maintenant = time.time()
        historique.append((maintenant, bbox if ok else None))

        # Nettoyage des entrées trop anciennes
        historique = [(t, b) for t, b in historique
                      if maintenant - t <= duree_stabilite_s]

        # Calcul du taux de détection dans la fenêtre
        nb_total  = len(historique)
        nb_valides = sum(1 for _, b in historique if b is not None)
        taux = nb_valides / nb_total if nb_total > 0 else 0.0

        # Vérification de la stabilité bbox (variation entre frames successives)
        bboxes_valides = [b for _, b in historique if b is not None]
        stable_position = True
        if len(bboxes_valides) >= 2:
            for i in range(1, len(bboxes_valides)):
                b0 = bboxes_valides[i-1]
                b1 = bboxes_valides[i]
                delta = (abs(b0[0]-b1[0]) + abs(b0[1]-b1[1]) +
                         abs(b0[2]-b1[2]) + abs(b0[3]-b1[3]))
                if delta > STABILITE_BBOX_DELTA:
                    stable_position = False
                    break

        cube_stable = (
            nb_total >= 5 and
            taux >= STABILITE_SEUIL_FRAMES and
            stable_position
        )

        # Statut et couleurs pour l'annotation
        if cube_stable:
            statut        = f"CUBE STABLE ({taux*100:.0f}% accord) — Scan dans 0.5s..."
            couleur_stat  = (60, 220, 60)
        elif ok:
            statut        = f"Cube detecte... stabilisation ({taux*100:.0f}%)"
            couleur_stat  = (0, 200, 200)
        else:
            statut        = f"Cherche le cube... ({elapsed:.1f}s / {timeout_s:.0f}s)"
            couleur_stat  = (0, 160, 220)

        # Couleurs live des cellules si grille détectée
        couleurs_live = []
        if ok and bbox is not None:
            for lig in range(3):
                for col in range(3):
                    hm, sm, vm = extraire_valeur_hsv_mediane(img_clahe, bbox, lig, col)
                    couleurs_live.append(classifier_couleur_hsv(hm, sm, vm))

        # Annotation plein cadre + callback
        if cb_frame:
            img_annot = annoter_frame_live(
                frame, facettes, bbox if ok else None,
                couleurs_live, img_clahe,
                statut=statut, couleur_statut=couleur_stat,
            )
            cb_frame(img_annot)

        if cube_stable:
            time.sleep(0.5)   # courte pause visuelle "CUBE STABLE"
            return True, "Cube stable detecte."

        time.sleep(0.02)


# ==============================================================================
#  ANALYSE D'UNE FRAME COMPLETE (pipeline 1->7)
# ==============================================================================

def analyser_face_rubiks(image_bgr: np.ndarray) -> tuple:
    """
    Pipeline complet sur une frame. Opère sur toute l'image (pas de zone fixe).

    Returns (succes, couleurs_9, image_annotee, message_erreur).
    """
    image_annotee = image_bgr.copy()
    h_img, w_img  = image_bgr.shape[:2]
    surface_image = h_img * w_img

    gris_canny, img_clahe = preparer_image(image_bgr)
    image_canny = detecter_contours_canny(gris_canny)
    facettes    = filtrer_facettes(image_canny, surface_image)

    succes_grille, grille_bbox, erreur_grille = reconstruire_grille(facettes, image_bgr)

    if not succes_grille:
        image_annotee = annoter_frame_live(
            image_bgr, facettes, None, [],
            statut=f"ERREUR : {erreur_grille}",
            couleur_statut=(0, 0, 220),
        )
        return False, [], image_annotee, erreur_grille

    couleurs = []
    for lig in range(3):
        for col in range(3):
            hm, sm, vm = extraire_valeur_hsv_mediane(img_clahe, grille_bbox, lig, col)
            couleurs.append(classifier_couleur_hsv(hm, sm, vm))

    image_annotee = annoter_frame_live(
        image_bgr, facettes, grille_bbox, couleurs,
        img_clahe=img_clahe,
        statut="Analyse OK",
        couleur_statut=(60, 220, 60),
    )

    return True, couleurs, image_annotee, ""


# ==============================================================================
#  ETAPE 9 : SCAN SUR FENETRE TEMPORELLE (depuis CameraBuffer)
# ==============================================================================

def scanner_face_fenetre_buffer(
    buf,
    nom_face: str,
    duree_s: float      = SCAN_DUREE_S,
    seuil_accord: float = SCAN_SEUIL_ACCORD,
    cb_frame=None,
) -> tuple:
    """
    Vote majoritaire sur une fenêtre temporelle depuis le CameraBuffer.

    Lit les frames depuis buf.lire() — aucun conflit d'accès caméra.
    Affiche le flux live annoté plein cadre via cb_frame.

    Returns (succes, couleurs_9, meilleure_image_annotee, message_erreur).
    """
    resultats: list[list[str]] = []
    annotees:  list[tuple]     = []
    t_debut = time.time()

    while True:
        elapsed = time.time() - t_debut
        if elapsed >= duree_s:
            break

        frame = buf.lire()
        if frame is None:
            time.sleep(0.02)
            continue

        succes, couleurs, image_annotee, _ = analyser_face_rubiks(frame)

        # Progress bar dans le bandeau bas
        progress = min(1.0, elapsed / duree_s)
        h, w = image_annotee.shape[:2]
        barre_y = h - 30
        fill_w  = int((w - 20) * progress)
        cv2.rectangle(image_annotee, (10, barre_y), (w - 10, barre_y + 8),
                      (60, 60, 60), cv2.FILLED)
        if fill_w > 0:
            couleur_barre = (60, 200, 60) if progress < 0.85 else (60, 220, 220)
            cv2.rectangle(image_annotee, (10, barre_y),
                          (10 + fill_w, barre_y + 8), couleur_barre, cv2.FILLED)

        # Compteur frames + nom face
        cv2.putText(image_annotee,
                    f"SCAN {nom_face} | {len(resultats)} frames | {duree_s - elapsed:.1f}s",
                    (8, barre_y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 200), 1, cv2.LINE_AA)

        if cb_frame:
            cb_frame(image_annotee)

        if succes and len(couleurs) == 9:
            resultats.append(couleurs)
            nb_connus = sum(1 for c in couleurs if c != COULEUR_INCONNUE)
            annotees.append((nb_connus, image_annotee.copy()))

            # Fin anticipée si accord très fort
            if len(resultats) >= 10:
                accord_global = True
                for idx_cell in range(9):
                    votes = [r[idx_cell] for r in resultats]
                    top_n = Counter(votes).most_common(1)[0][1]
                    if top_n / len(resultats) < SCAN_FIN_RAPIDE:
                        accord_global = False
                        break
                if accord_global:
                    break

        time.sleep(0.02)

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
        couleurs_vote.append(top_c if top_n >= min_accord_n else COULEUR_INCONNUE)

    annotees.sort(key=lambda x: x[0], reverse=True)
    meilleure_img = annotees[0][1].copy() if annotees else np.zeros((10,10,3), dtype=np.uint8)

    # Bilan vote
    nb_inconnus = sum(1 for c in couleurs_vote if c == COULEUR_INCONNUE)
    h_m, w_m = meilleure_img.shape[:2]
    cv2.rectangle(meilleure_img, (0, h_m - 30), (w_m, h_m), (20, 20, 20), cv2.FILLED)
    bilan_txt = (f"Vote {nb_ok} frames | accord complet" if nb_inconnus == 0
                 else f"Vote {nb_ok} frames | {nb_inconnus} cellule(s) incertaine(s)")
    bilan_bgr = (60, 200, 60) if nb_inconnus == 0 else (0, 100, 230)
    cv2.putText(meilleure_img, bilan_txt, (8, h_m - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, bilan_bgr, 1, cv2.LINE_AA)

    return True, couleurs_vote, meilleure_img, ""


# ==============================================================================
#  VALIDATION COMBINATOIRE PARTIELLE
# ==============================================================================

def valider_etat_partiel(couleurs_9: list) -> tuple:
    """
    Vérifie : aucun INCONNU, aucune couleur > 9 occurrences.
    Returns (valide, message).
    """
    inconnues = [c for c in couleurs_9 if c == COULEUR_INCONNUE]
    if inconnues:
        return False, (f"{len(inconnues)} facette(s) non classifiee(s). "
                       "Ameliorez l'eclairage ou repositionnez le cube.")
    for couleur, count in Counter(couleurs_9).items():
        if count > 9:
            return False, f"Couleur '{couleur}' detectee {count} fois (max 9)."
    return True, "OK"


# ==============================================================================
#  AFFICHAGE CONSOLE : MATRICE 3x3
# ==============================================================================

def afficher_matrice_console(couleurs_9: list) -> None:
    """Affiche la matrice 3x3 dans le terminal."""
    if len(couleurs_9) != 9:
        print(f"[ERREUR] Liste de longueur {len(couleurs_9)}, attendu 9.")
        return
    C     = 10
    sep_h = "╔" + ("═" * C + "╦") * 2 + "═" * C + "╗"
    sep_m = "╠" + ("═" * C + "╬") * 2 + "═" * C + "╣"
    sep_b = "╚" + ("═" * C + "╩") * 2 + "═" * C + "╝"
    print("\n" + "─" * 38)
    print("   RESULTAT — FACE RUBIK'S CUBE 3x3")
    print("─" * 38)
    print(sep_h)
    for ligne in range(3):
        cellules = [couleurs_9[ligne * 3 + col].center(C) for col in range(3)]
        print("║" + "║".join(cellules) + "║")
        if ligne < 2:
            print(sep_m)
    print(sep_b)
    print("\n  Format lineaire :")
    for i, c in enumerate(couleurs_9):
        print(f"    [{i}] {c}")
    print()
