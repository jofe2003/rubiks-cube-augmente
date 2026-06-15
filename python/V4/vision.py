#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
vision.py — MODULE VISION & ACQUISITION — RUBIK'S CUBE 3x3x3
==============================================================================
Pipeline robuste conçu pour webcams intégrées bas de gamme (1280x720) :

  Etape 1  -> Preparation     : Gaussien 3x3 (debruitage minimal, preserve joints)
                                + CLAHE sur canal V (uniquement pour HSV)
  Etape 2  -> Segmentation    : Canny T1=20/T2=60 fixes + fermeture morpho 3x3
  Etape 3  -> Filtrage        : Quadrilateraux valides (AR, aire, dedup)
  Etape 4  -> Reconstruction  : Enveloppe globale -> grille bbox
  Etape 5  -> Extraction ROI  : Subdivision + reduction 20%/bord
  Etape 6  -> Robustesse HSV  : Mediane sur ROI (immunise aux reflets <= 50%)
  Etape 7  -> Classification  : Seuils HSV + fallback distance euclidienne
  Etape 8  -> Stabilisation   : Vote majoritaire sur fenetre temporelle de N s

Signatures publiques :
    analyser_face_rubiks(image_bgr)
        -> (succes, couleurs_9, image_annotee, message_erreur)
    scanner_face_fenetre(cap, nom_face, duree_s, seuil_accord, cb_progress)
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

# Indice webcam locale (0) ou URL camera IP :
#   SOURCE_CAMERA = "http://192.168.1.42:8080/video"
#   SOURCE_CAMERA = "rtsp://user:pass@192.168.1.42:554/stream"
SOURCE_CAMERA     = 0
RESOLUTION_CAMERA = (1280, 720)   # None = resolution native
DELAI_CHAUFFE_CAM_S = 2.0
NOM_FENETRE_LIVE  = "Rubik's Cube — Scan"


# ==============================================================================
#  PARAMETRES DU PIPELINE
# ==============================================================================

# Gaussien 3x3 (rayon 1px — preserve joints noirs 3-5px)
GAUSSIAN_KERNEL_SIZE = (3, 3)
GAUSSIAN_SIGMA       = 0

# CLAHE (uniquement pour la classification HSV — PAS avant Canny)
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_SIZE  = (8, 8)

# Canny seuils FIXES bas (joints noirs gradient 80-180 >> T2=60 quoi qu'il arrive)
CANNY_T1          = 20
CANNY_T2          = 60
CANNY_APERTURE    = 3
CANNY_L2_GRADIENT = True

# Fermeture morphologique 3x3 post-Canny (referme interruptions de joints 1-3px)
MORPH_KERNEL_SIZE = (3, 3)

# Filtrage geometrique des contours
POLY_APPROX_EPSILON_FACTOR = 0.04
ASPECT_RATIO_MIN = 0.65
ASPECT_RATIO_MAX = 1.55
AREA_RATIO_MIN   = 0.005   # 0.5% — calibre 1280x720 cube <20cm
AREA_RATIO_MAX   = 0.15    # 15%
NB_FACETTES_MIN  = 3
DIST_DEDUP       = 25      # px

# Reduction du ROI (60% centraux de chaque cellule)
ROI_SHRINK_FACTOR = 0.20

# Fenetre temporelle de scan
SCAN_DUREE_S      = 5.0    # duree totale de la fenetre
SCAN_SEUIL_ACCORD = 0.60   # fraction minimale d'accord pour valider une cellule
SCAN_FIN_RAPIDE   = 0.85   # si >= 85% des frames agreent sur toutes cellules -> fin anticipee

# Seuils HSV — H in [0,179], S in [0,255], V in [0,255]
# Format plage : (H_min, H_max, S_min, S_max, V_min, V_max)
# Ordre d'evaluation optimal : BLANC > JAUNE > ORANGE > ROUGE > VERT > BLEU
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
        'plages': [
            (0,   4,   90, 255, 60, 255),
            (165, 179, 90, 255, 60, 255),
        ],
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
    """
    Ouvre le flux video, configure la resolution et attend la stabilisation AEC/AWB.

    Raises
    ------
    RuntimeError si la camera ne peut pas etre ouverte.
    """
    cap = cv2.VideoCapture(SOURCE_CAMERA)
    if not cap.isOpened():
        raise RuntimeError(
            f"Impossible d'ouvrir la camera (source : {SOURCE_CAMERA!r}).\n"
            "  Verifiez que la camera est branchee et que SOURCE_CAMERA est correct."
        )
    if RESOLUTION_CAMERA is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  RESOLUTION_CAMERA[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, RESOLUTION_CAMERA[1])
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)   # stabilise la mise au point entre frames

    t0 = time.time()
    while time.time() - t0 < DELAI_CHAUFFE_CAM_S:
        cap.read()
    return cap


def capturer_frame(cap: cv2.VideoCapture) -> tuple:
    """Capture une unique frame. Retourne (succes, frame_bgr)."""
    ret, frame = cap.read()
    if not ret or frame is None:
        return False, None
    return True, frame


# ==============================================================================
#  ETAPE 1 : PREPARATION DE L'IMAGE
# ==============================================================================

def preparer_image(image_bgr: np.ndarray) -> tuple:
    """
    Deux sorties avec roles distincts :

    gris_pour_canny   : gaussien 3x3 uniquement.
                        Rayon 1px -> supprime bruit CMOS sans toucher joints (3-5px).
                        PAS de CLAHE : amplifierait le bruit dans zones sombres.

    image_bgr_clahe   : gaussien + CLAHE sur canal V.
                        Utilisee exclusivement pour la mediane HSV (Etape 6).
                        Compense ombres et reflets diffus sur les facettes.

    Returns (gris_pour_canny, image_bgr_clahe)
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
#  ETAPE 2 : CANNY FIXES + FERMETURE MORPHOLOGIQUE
# ==============================================================================

def detecter_contours_canny(image_grise: np.ndarray) -> np.ndarray:
    """
    Canny T1=20/T2=60 fixes puis fermeture morphologique 3x3.

    Seuils fixes (non adaptatifs) : la mediane globale incluait le fond clair
    de la piece et poussait T2 jusqu'a 170, effacant les joints du cube.
    T1=20/T2=60 restent toujours sous le gradient des joints (80-180).

    Fermeture morphologique : referme les interruptions de joints (1-3px)
    causees par les reflets speculaires ponctuels.

    Returns carte_bords (0/255).
    """
    canny = cv2.Canny(
        image_grise,
        threshold1   = CANNY_T1,
        threshold2   = CANNY_T2,
        apertureSize = CANNY_APERTURE,
        L2gradient   = CANNY_L2_GRADIENT,
    )
    noyau = cv2.getStructuringElement(cv2.MORPH_RECT, MORPH_KERNEL_SIZE)
    return cv2.morphologyEx(canny, cv2.MORPH_CLOSE, noyau)


# ==============================================================================
#  ETAPE 3 : FILTRAGE DES CONTOURS
# ==============================================================================

def filtrer_facettes(image_canny: np.ndarray, surface_image: int) -> list:
    """
    Selectionne les contours quadrilateraux ressemblant a des facettes.

    Filtrage en cascade :
        1. Douglas-Peucker eps=4% -> 4 sommets exacts
        2. Aspect ratio in [0.65 ; 1.55]
        3. Aire relative in [0.5% ; 15%]
        4. Dedup centroide < 25px -> garde le plus grand

    Returns liste de contours (array 4x1x2).
    """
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
#  ETAPE 4 : RECONSTRUCTION DE LA GRILLE 3x3
# ==============================================================================

def reconstruire_grille(facettes: list, image_bgr: np.ndarray) -> tuple:
    """
    Enveloppe globale des facettes -> bbox de la grille.

    Returns (succes, grille_bbox, message_erreur)
    grille_bbox = (gx, gy, gw, gh) ou None.
    """
    nb = len(facettes)
    if nb < NB_FACETTES_MIN:
        return False, None, (
            f"[ETAPE 4] {nb} contour(s) valide(s) (min {NB_FACETTES_MIN}).\n"
            "  Causes : eclairage insuffisant, cube trop loin ou incline."
        )

    tous_les_points = np.vstack([c.reshape(-1, 2) for c in facettes])
    gx, gy, gw, gh  = cv2.boundingRect(tous_les_points)

    h_img, w_img = image_bgr.shape[:2]
    ratio_grille = (gw * gh) / (w_img * h_img)
    if ratio_grille < 0.04:
        return False, None, (
            f"[ETAPE 4] Grille trop petite ({gw}x{gh}px, ratio={ratio_grille:.3f}).\n"
            "  Rapprochez le cube."
        )

    return True, (gx, gy, gw, gh), ""


# ==============================================================================
#  ETAPES 5 & 6 : EXTRACTION ROI + MEDIANE HSV
# ==============================================================================

def extraire_valeur_hsv_mediane(
    image_bgr_clahe: np.ndarray,
    grille_bbox: tuple,
    ligne: int,
    col: int,
) -> tuple:
    """
    Mediane H, S, V sur le ROI central reduit d'une cellule.

    Utilise l'image apres CLAHE (luminosite normalisee).
    La mediane (bp=50%) est immunisee contre les reflets <= 50% du ROI.

    Returns (h_med, s_med, v_med).
    """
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
    """Retourne (x1, y1, x2, y2) du ROI reduit pour le dessin."""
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
    Niveau 1 — seuils stricts (ordre optimal : BLANC > JAUNE > ORANGE > ROUGE > ...).
    Niveau 2 — fallback distance euclidienne normalisee (H/90, S/255, V/255).
               Absorbe la derive de balance des blancs webcam.
               Retourne COULEUR_INCONNUE si distance > FALLBACK_DISTANCE_MAX.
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
#  ASSEMBLAGE : ANALYSE D'UNE FRAME (pipeline 1->7)
# ==============================================================================

def analyser_face_rubiks(image_bgr: np.ndarray) -> tuple:
    """
    Orchestre le pipeline complet sur une frame.

    Returns (succes, couleurs_9, image_annotee, message_erreur).
    succes=True ne garantit pas l'absence d'INCONNU.
    """
    image_annotee = image_bgr.copy()
    h_img, w_img  = image_bgr.shape[:2]
    surface_image = h_img * w_img

    gris_canny, img_clahe = preparer_image(image_bgr)
    image_canny = detecter_contours_canny(gris_canny)
    facettes    = filtrer_facettes(image_canny, surface_image)

    for contour in facettes:
        cv2.drawContours(image_annotee, [contour], -1, (0, 200, 60), 2)

    succes_grille, grille_bbox, erreur_grille = reconstruire_grille(facettes, image_bgr)

    if not succes_grille:
        for contour in facettes:
            cv2.drawContours(image_annotee, [contour], -1, (0, 0, 200), 2)
        cv2.putText(
            image_annotee,
            f"ERREUR: {len(facettes)} contours (min {NB_FACETTES_MIN})",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 200), 2, cv2.LINE_AA,
        )
        return False, [], image_annotee, erreur_grille

    gx, gy, gw, gh = grille_bbox
    cv2.rectangle(image_annotee, (gx, gy), (gx + gw, gy + gh), (255, 180, 0), 2)

    couleurs_classifiees = []
    for ligne in range(3):
        for col in range(3):
            idx = ligne * 3 + col
            h_med, s_med, v_med = extraire_valeur_hsv_mediane(
                img_clahe, grille_bbox, ligne, col)
            couleur     = classifier_couleur_hsv(h_med, s_med, v_med)
            couleur_bgr = HSV_SEUILS.get(couleur, {}).get('couleur_bgr', COULEUR_INCONNUE_BGR)
            couleurs_classifiees.append(couleur)

            rx1, ry1, rx2, ry2 = calculer_roi_coords(grille_bbox, ligne, col)
            cv2.rectangle(image_annotee, (rx1, ry1), (rx2, ry2), couleur_bgr, 2)

            cx = int(gx + (col   + 0.5) * (gw / 3.0))
            cy = int(gy + (ligne + 0.5) * (gh / 3.0))
            label = f"#{idx+1} {couleur}"
            scale = max(0.35, min(0.55, w_img / 900))
            epais = 1 if w_img < 600 else 2
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, scale, epais)
            tx, ty = cx - tw // 2, cy + th // 2
            cv2.rectangle(
                image_annotee,
                (tx - 2, ty - th - 4), (tx + tw + 2, ty + baseline + 2),
                (15, 15, 15), cv2.FILLED)
            cv2.putText(
                image_annotee, label, (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, scale, couleur_bgr, epais, cv2.LINE_AA)
            cv2.putText(
                image_annotee,
                f"H{h_med:.0f}S{s_med:.0f}V{v_med:.0f}",
                (rx1 + 2, ry2 - 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.27, (180, 180, 180), 1, cv2.LINE_AA)

    return True, couleurs_classifiees, image_annotee, ""


# ==============================================================================
#  ETAPE 8 : SCAN SUR FENETRE TEMPORELLE AVEC PROGRESS BAR
# ==============================================================================

def _dessiner_overlay_scan(
    frame: np.ndarray,
    nom_face: str,
    elapsed: float,
    duree_s: float,
    nb_frames_ok: int,
    nb_frames_total: int,
    couleurs_live: list,
    grille_bbox: tuple | None,
) -> np.ndarray:
    """
    Dessine sur le flux live pendant le scan :
      - Cadre de guidage 3x3
      - Barre de progression temporelle
      - Compteur de frames validees
      - Couleurs live des 9 cellules (si grille detectee)
      - Nom de la face en cours
    """
    img  = frame.copy()
    h, w = img.shape[:2]

    # ── Cadre de guidage ──────────────────────────────────────────────────────
    taille = int(min(h, w) * 0.52)
    cx, cy = w // 2, h // 2
    x1, y1 = cx - taille // 2, cy - taille // 2
    x2, y2 = cx + taille // 2, cy + taille // 2
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 160), 2)

    # Grille 3x3 en tirets
    pas = taille // 3
    for k in range(1, 3):
        cv2.line(img, (x1 + k*pas, y1), (x1 + k*pas, y2), (0, 160, 120), 1)
        cv2.line(img, (x1, y1 + k*pas), (x2, y1 + k*pas), (0, 160, 120), 1)

    # Disques de couleur live dans chaque cellule
    if grille_bbox is not None and len(couleurs_live) == 9:
        gx, gy, gw, gh = grille_bbox
        for lig in range(3):
            for col in range(3):
                coul = couleurs_live[lig * 3 + col]
                bgr  = HSV_SEUILS.get(coul, {}).get('couleur_bgr', COULEUR_INCONNUE_BGR)
                ccx  = int(gx + (col  + 0.5) * gw / 3)
                ccy  = int(gy + (lig  + 0.5) * gh / 3)
                cv2.circle(img, (ccx, ccy), 10, bgr, -1)
                cv2.circle(img, (ccx, ccy), 10, (30, 30, 30), 1)

    # ── Bandeau superieur : nom de la face ────────────────────────────────────
    cv2.rectangle(img, (0, 0), (w, 40), (20, 20, 20), cv2.FILLED)
    cv2.putText(img, f"SCAN : {nom_face}", (10, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 160), 2, cv2.LINE_AA)

    # Compteur frames
    cv2.putText(img, f"frames : {nb_frames_ok}/{nb_frames_total}", (w - 200, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)

    # ── Barre de progression temporelle ──────────────────────────────────────
    barre_y  = h - 28
    barre_h  = 16
    barre_x1 = 10
    barre_x2 = w - 10
    barre_w  = barre_x2 - barre_x1
    progress = min(1.0, elapsed / duree_s)

    cv2.rectangle(img, (barre_x1, barre_y), (barre_x2, barre_y + barre_h),
                  (50, 50, 50), cv2.FILLED)
    fill_w = int(barre_w * progress)
    couleur_barre = (60, 200, 60) if progress < 0.85 else (60, 220, 220)
    if fill_w > 0:
        cv2.rectangle(img,
                      (barre_x1, barre_y),
                      (barre_x1 + fill_w, barre_y + barre_h),
                      couleur_barre, cv2.FILLED)
    cv2.rectangle(img, (barre_x1, barre_y), (barre_x2, barre_y + barre_h),
                  (120, 120, 120), 1)

    secs_restantes = max(0.0, duree_s - elapsed)
    cv2.putText(img, f"{secs_restantes:.1f}s", (barre_x1 + 4, barre_y + 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)

    return img


def scanner_face_fenetre(
    cap: cv2.VideoCapture,
    nom_face: str,
    duree_s: float      = SCAN_DUREE_S,
    seuil_accord: float = SCAN_SEUIL_ACCORD,
    cb_progress=None,
) -> tuple:
    """
    Scan sur fenetre temporelle avec vote majoritaire.

    Pendant `duree_s` secondes, toutes les frames sont analysees en continu.
    Chaque frame reussie vote pour chaque cellule. Le scan peut se terminer
    avant `duree_s` si SCAN_FIN_RAPIDE est atteint (cube parfaitement immobile).

    La barre de progression et les couleurs live sont affichees dans la fenetre
    OpenCV NOM_FENETRE_LIVE — l'utilisateur sait qu'il ne doit pas bouger.

    Parameters
    ----------
    cap          : flux video ouvert
    nom_face     : label affiche dans la fenetre (ex. "F — AVANT (vert)")
    duree_s      : duree maximale de la fenetre
    seuil_accord : fraction minimale d'accord pour valider une cellule
    cb_progress  : callback optionnel(elapsed, duree) pour integ. externe

    Returns
    -------
    (succes, couleurs_9, meilleure_image_annotee, message_erreur)
    """
    resultats:   list[list[str]] = []   # couleurs_9 de chaque frame reussie
    annotees:    list[tuple]     = []   # (nb_connus, image_annotee)
    t_debut      = time.time()
    grille_live  = None
    couleurs_live: list = []

    while True:
        elapsed = time.time() - t_debut
        if elapsed >= duree_s:
            break

        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        # Analyse de la frame
        succes, couleurs, image_annotee, _ = analyser_face_rubiks(frame)

        if succes and len(couleurs) == 9:
            resultats.append(couleurs)
            nb_connus = sum(1 for c in couleurs if c != COULEUR_INCONNUE)
            annotees.append((nb_connus, image_annotee))
            couleurs_live = couleurs

            # Recupere la bbox live pour l'overlay
            gris_c, img_c = preparer_image(frame)
            canny_c = detecter_contours_canny(gris_c)
            fac_c   = filtrer_facettes(canny_c, frame.shape[0] * frame.shape[1])
            ok_g, bbox_c, _ = reconstruire_grille(fac_c, frame)
            if ok_g:
                grille_live = bbox_c

            # Fin anticipee si accord tres fort sur toutes les cellules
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

        # Callback progress externe (optionnel)
        if cb_progress:
            cb_progress(elapsed, duree_s)

        # Affichage overlay dans la fenetre
        img_overlay = _dessiner_overlay_scan(
            frame, nom_face, elapsed, duree_s,
            len(resultats), len(resultats),
            couleurs_live, grille_live,
        )
        cv2.imshow(NOM_FENETRE_LIVE, img_overlay)
        cv2.waitKey(1)

    # ── Vote majoritaire facette par facette ───────────────────────────────────
    nb_ok = len(resultats)
    if nb_ok == 0:
        return False, [], np.zeros((10, 10, 3), dtype=np.uint8), (
            "Aucune frame analysable. Verifiez la camera et l'eclairage."
        )

    min_accord_n = max(1, int(np.ceil(seuil_accord * nb_ok)))
    couleurs_vote: list[str] = []
    for idx_cell in range(9):
        votes   = [r[idx_cell] for r in resultats]
        top_c, top_n = Counter(votes).most_common(1)[0]
        couleurs_vote.append(top_c if top_n >= min_accord_n else COULEUR_INCONNUE)

    # Meilleure image : frame avec le plus de cellules connues
    annotees.sort(key=lambda x: x[0], reverse=True)
    meilleure_img = annotees[0][1] if annotees else np.zeros((10, 10, 3), dtype=np.uint8)

    # Surimpression du bilan vote
    _annoter_bilan_vote(meilleure_img, couleurs_vote, nb_ok)

    return True, couleurs_vote, meilleure_img, ""


def _annoter_bilan_vote(
    image: np.ndarray,
    couleurs_vote: list,
    nb_frames_ok: int,
) -> None:
    """Bandeau bilan vote en bas de l'image (in-place)."""
    h, w = image.shape[:2]
    cv2.rectangle(image, (0, h - 36), (w, h), (20, 20, 20), cv2.FILLED)
    nb_inconnus = sum(1 for c in couleurs_vote if c == COULEUR_INCONNUE)
    if nb_inconnus == 0:
        texte = f"Vote OK : {nb_frames_ok} frames — accord complet"
        couleur = (60, 200, 60)
    else:
        texte = f"Vote : {nb_frames_ok} frames — {nb_inconnus} cellule(s) incertaine(s)"
        couleur = (0, 100, 230)
    cv2.putText(image, texte, (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, couleur, 1, cv2.LINE_AA)


# ==============================================================================
#  VALIDATION COMBINATOIRE PARTIELLE (par face)
# ==============================================================================

def valider_etat_partiel(couleurs_9: list) -> tuple:
    """
    Verifie coherence des 9 facettes d'une face.
    1. Aucune couleur INCONNU.
    2. Aucune couleur > 9 occurrences.
    Returns (valide, message).
    """
    inconnues = [c for c in couleurs_9 if c == COULEUR_INCONNUE]
    if inconnues:
        return False, (
            f"{len(inconnues)} facette(s) non classifiee(s). "
            "Ameliorez l'eclairage ou repositionnez le cube."
        )
    comptage = Counter(couleurs_9)
    for couleur, count in comptage.items():
        if count > 9:
            return False, (
                f"Couleur '{couleur}' detectee {count} fois (max 9)."
            )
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
    print("\n  Format lineaire (indices 0->8) :")
    for i, couleur in enumerate(couleurs_9):
        print(f"    [{i}] {couleur}")
    print()
