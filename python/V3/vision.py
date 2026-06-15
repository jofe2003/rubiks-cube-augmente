#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
vision.py — MODULE VISION & ACQUISITION — RUBIK'S CUBE 3x3x3
==============================================================================
Pipeline robuste (8 étapes) conçu pour webcams bas de gamme :

  Étape 1  → Préparation     : Filtre bilatéral (préserve les bords nets,
                               réduit grain CMOS mieux qu'un gaussien pur)
                               + CLAHE sur canal V (normalise luminosité locale)
  Étape 2  → Segmentation    : Canny adaptatif (seuils auto via médiane)
  Étape 3  → Filtrage        : Sélection des quadrilatères valides (facettes)
               • Douglas-Peucker ε=4 %  →  4 sommets exacts
               • Aspect ratio ∈ [0.70 ; 1.40]  (plus tolérant en conditions réelles)
               • Aire relative ∈ [0.25 % ; 14 %]
               • Dédoublonnage centroïde (distance < 30 px → garde le plus grand)
  Étape 4  → Reconstruction  : Enveloppe globale des facettes → grille bbox
  Étape 5  → Extraction ROI  : Subdivision analytique + réduction 20 %/bord
  Étape 6  → Robustesse HSV  : Médiane sur ROI (immunisé aux reflets ≤ 50 %)
  Étape 7  → Classification  : Seuils HSV primaires
                               + fallback distance euclidienne HSV (dérive WB)
  Étape 8  → Stabilisation   : Vote majoritaire sur burst de N frames
                               (absorbe les flous de bougé)

Signatures publiques :
    analyser_face_rubiks(image_bgr)
        → (succes, couleurs_9, image_annotee, message_erreur)
    analyser_face_robuste(cap, n_frames, seuil_accord)
        → (succes, couleurs_9, image_annotee, message_erreur)
    ouvrir_camera()          → cv2.VideoCapture
    capturer_frame(cap)      → (succes, frame_bgr)
    valider_etat_partiel(couleurs_9) → (valide, message)
    afficher_matrice_console(couleurs_9) → None
==============================================================================
"""

import cv2
import numpy as np
from collections import Counter


# ==============================================================================
#  CONFIGURATION CAMÉRA — À MODIFIER SELON VOTRE SETUP
# ==============================================================================

# Indice de la webcam locale (0 = première webcam du système)
# Pour une caméra IP, remplacer par l'URL du flux, ex. :
#   SOURCE_CAMERA = "http://192.168.1.42:8080/video"
#   SOURCE_CAMERA = "rtsp://user:pass@192.168.1.42:554/stream"
SOURCE_CAMERA = 0

# Résolution cible du flux vidéo (largeur × hauteur en pixels).
# None = conserver la résolution native de la caméra.
RESOLUTION_CAMERA = (1280, 720)

# Délai de chauffe de la caméra en secondes.
# Les webcams USB stabilisent leur AEC/AWB (auto-exposition / auto-balance des
# blancs) après 1–2 secondes. Augmenter si les premières frames sont très sombres.
DELAI_CHAUFFE_CAM_S = 2.0

# Nom de la fenêtre OpenCV du flux live
NOM_FENETRE_LIVE = "Rubik's Cube — Flux Live"


# ==============================================================================
#  PARAMÈTRES GLOBAUX DU PIPELINE
# ==============================================================================
#
# STRATÉGIE CALIBRÉE POUR : webcam intégrée 1280×720, cube à < 20 cm
#
# Diagnostic (logs debug_vision.py) :
#   → bruts=50–200 contours   (normal : 3 000–8 000)
#     Cause : filtre bilatéral d=9 sur 1280×720 flouait les joints noirs
#             (3–5 px de large). Le filtre opère sur ~81 px² et efface
#             précisément les joints fins avant que Canny les détecte.
#   → Canny adaptatif T2 montait à 140–170 car la médiane globale de
#     l'image (fond clair de la pièce + cube) tirait la médiane vers 100–130.
#     Les joints noirs n'avaient plus assez de contraste relatif pour passer.
#   → NB_FACETTES_MIN=4 trop strict : logs stables à 2–3 facettes maximum.
#
# Nouvelle stratégie :
#   1. Gaussien 3×3 minimal   → supprime bruit CMOS pixel-à-pixel,
#                               rayon=1 px donc n'atténue pas les joints (3–5 px)
#   2. Canny T1=20 / T2=60 FIXES → toujours sous le gradient des joints noirs
#                                  indépendamment du fond de la pièce
#   3. Fermeture morphologique 3×3 post-Canny → referme les interruptions de
#      joints causées par des reflets spéculaires ponctuels (1–3 px)
#   4. CLAHE appliqué UNIQUEMENT pour la classification HSV (pas avant Canny)
#   5. NB_FACETTES_MIN=3 → robuste aux facettes partiellement visibles

# --- Filtre gaussien léger (Étape 1 — débruitage) ----------------------------
# Noyau 3×3 : rayon effectif = 1 px.
# Élimine le bruit CMOS grain-à-grain sans atténuer les joints noirs
# (largeur 3–5 px >> rayon 1 px).
GAUSSIAN_KERNEL_SIZE = (3, 3)
GAUSSIAN_SIGMA       = 0

# --- CLAHE sur canal V (classification HSV uniquement — PAS avant Canny) -----
# Appliqué sur le ROI de chaque cellule avant calcul de la médiane HSV.
# Compense les ombres locales et reflets sans amplifier le bruit pour Canny.
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_SIZE  = (8, 8)

# --- Canny à seuils FIXES bas (Étape 2) ---------------------------------------
# T1=20 / T2=60 : ratio 3 (recommandation Canny), seuils volontairement bas.
# Joints noirs d'un Rubik's cube → gradient typique 80–180 après gaussien 3×3.
# Même en pièce bien éclairée (fond clair), les joints restent au-dessus de T2.
# Contre-indication de l'adaptatif : médiane globale incluant le fond clair
# poussait T2 à 140–170 → joints à gradient 80 passaient en dessous.
CANNY_T1          = 20
CANNY_T2          = 60
CANNY_APERTURE    = 3
CANNY_L2_GRADIENT = True

# --- Fermeture morphologique post-Canny (Étape 2b) ----------------------------
# Les reflets spéculaires ponctuels (hotspots plastique brillant) interrompent
# les joints sur 1–3 px. Une fermeture morphologique (dilatation + érosion)
# avec un noyau 3×3 referme ces interruptions sans épaissir les bords.
# Noyau 3×3 et non 5×5 : on veut refermer 1–3 px, pas créer de faux contours.
MORPH_KERNEL_SIZE = (3, 3)

# --- Filtrage des contours (Étape 3) -----------------------------------------
POLY_APPROX_EPSILON_FACTOR = 0.04
# Aspect ratio élargi pour absorber les poses inclinées (cube tenu à la main)
ASPECT_RATIO_MIN = 0.65
ASPECT_RATIO_MAX = 1.55
# Calibration pour 1280×720 à < 20 cm :
#   Facette ≈ 120×120 px = 14 400 px² / 921 600 px² = 1.56 %
#   Marges ×3 : min=0.5 %, max=15 %
AREA_RATIO_MIN   = 0.005
AREA_RATIO_MAX   = 0.15
# Abaissé de 4 → 3 : les logs montraient 2–3 facettes stables, jamais 4+
NB_FACETTES_MIN  = 3
DIST_DEDUP       = 25   # px

# --- Réduction du ROI (Étape 5) -----------------------------------------------
ROI_SHRINK_FACTOR = 0.20

# --- Stabilisation temporelle (Étape 8) ---------------------------------------
BURST_N_FRAMES     = 7
BURST_SEUIL_ACCORD = 0.57
BURST_DELAI_MS     = 80

# --- Seuils HSV de classification (Étape 7) -----------------------------------
# Convention OpenCV : H ∈ [0,179], S ∈ [0,255], V ∈ [0,255]
# Format plage : (H_min, H_max, S_min, S_max, V_min, V_max)
#
# Seuils légèrement élargis pour absorber la dérive de balance des blancs des
# webcams bas de gamme, sans créer de chevauchements.
# La coupure orange/jaune reste nette : H_max_orange=20 / H_min_jaune=21.
#
HSV_SEUILS = {
    # ── BLANC ────────────────────────────────────────────────────────────────
    # Webcam bas de gamme : le BLANC peut avoir S jusqu'à 70 sous éclairage
    # chaud ou fluorescent. V_min abaissé à 140 pour les pièces sombres.
    'BLANC': {
        'plages': [(0, 179, 0, 70, 140, 255)],
        'couleur_bgr': (255, 255, 255),
        # Centre HSV de référence pour le fallback distance
        'centre_hsv': (0, 20, 200),
    },
    # ── JAUNE ────────────────────────────────────────────────────────────────
    # H_OpenCV ≈ 24–30. S_min abaissé à 90 (jaunissement balance des blancs).
    'JAUNE': {
        'plages': [(21, 38, 90, 255, 80, 255)],
        'couleur_bgr': (0, 230, 230),
        'centre_hsv': (28, 220, 200),
    },
    # ── ORANGE ───────────────────────────────────────────────────────────────
    # H_OpenCV ≈ 10–15. Coupure à H=20 (frontière nette avec jaune H=21).
    # S_min abaissé à 90 pour les oranges légèrement délavés.
    'ORANGE': {
        'plages': [(5, 20, 90, 255, 60, 255)],
        'couleur_bgr': (0, 100, 220),
        # S_centre abaissé à 160 (vs 220) : représente mieux les oranges légèrement
        # délavés par une balance des blancs déviant vers le chaud. Validé sur
        # l'ensemble des cas limites (orange délavé S=85 → dist=0.294 < BLANC=0.311).
        'centre_hsv': (12, 160, 170),
    },
    # ── ROUGE ────────────────────────────────────────────────────────────────
    # Deux plages (discontinuité H=0°≡360°).
    # H_max basse abaissé à 4 (H=5 = début orange) — frontière nette.
    'ROUGE': {
        'plages': [
            (0,   4,   90, 255, 60, 255),
            (165, 179, 90, 255, 60, 255),
        ],
        'couleur_bgr': (20, 20, 200),
        # S_centre abaissé à 200 pour représenter les rouges légèrement délavés.
        'centre_hsv': (0, 200, 150),
    },
    # ── VERT ─────────────────────────────────────────────────────────────────
    'VERT': {
        'plages': [(45, 90, 55, 255, 40, 255)],
        'couleur_bgr': (0, 180, 40),
        'centre_hsv': (65, 200, 160),
    },
    # ── BLEU ─────────────────────────────────────────────────────────────────
    # S_min abaissé à 60 pour le bleu sous éclairage fluorescent.
    'BLEU': {
        'plages': [(90, 135, 60, 255, 40, 255)],
        'couleur_bgr': (200, 60, 10),
        'centre_hsv': (110, 200, 150),
    },
}

# Seuil de distance euclidienne HSV maximum pour le fallback classification.
# Au-delà, on préfère retourner INCONNU plutôt que de risquer un faux positif.
# Espace HSV normalisé : H/90, S/255, V/255 → distances homogènes dans [0,1]
FALLBACK_DISTANCE_MAX = 0.40

COULEUR_INCONNUE     = 'INCONNU'
COULEUR_INCONNUE_BGR = (128, 128, 128)



# ==============================================================================
#  GESTION DE LA CAMÉRA
# ==============================================================================

def ouvrir_camera() -> cv2.VideoCapture:
    """
    Ouvre le flux vidéo défini par SOURCE_CAMERA et configure la résolution.

    Désactive également l'auto-focus si le driver le supporte (réduit les
    micro-variations de mise au point entre frames du burst).

    Returns
    -------
    cap : cv2.VideoCapture ouvert et stabilisé

    Raises
    ------
    RuntimeError : si la caméra ne peut pas être ouverte
    """
    import time as _time

    cap = cv2.VideoCapture(SOURCE_CAMERA)

    if not cap.isOpened():
        raise RuntimeError(
            f"Impossible d'ouvrir la caméra (source : {SOURCE_CAMERA!r}).\n"
            "  → Vérifiez que la caméra est branchée et que SOURCE_CAMERA "
            "est correct dans vision.py."
        )

    if RESOLUTION_CAMERA is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  RESOLUTION_CAMERA[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, RESOLUTION_CAMERA[1])

    # Désactivation de l'auto-focus si supporté par le driver V4L2 / DirectShow.
    # Évite les re-mises au point entre les frames du burst de stabilisation.
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)

    # Chauffe : purge les premières frames instables (AEC/AWB non stabilisés)
    t_debut = _time.time()
    while _time.time() - t_debut < DELAI_CHAUFFE_CAM_S:
        cap.read()

    return cap


def capturer_frame(cap: cv2.VideoCapture) -> tuple:
    """
    Capture une unique frame depuis le flux vidéo actif.

    Returns
    -------
    (succes, frame_bgr)
    """
    ret, frame = cap.read()
    if not ret or frame is None:
        return False, None
    return True, frame



# ==============================================================================
#  ÉTAPE 1 : PRÉPARATION DE L'IMAGE
# ==============================================================================

def preparer_image(image_bgr: np.ndarray) -> tuple:
    """
    Prépare l'image pour Canny et pour la classification HSV.

    Deux sorties indépendantes (séparation des rôles) :
    ───────────────────────────────────────────────────
    1. gris_pour_canny : gaussien 3×3 uniquement
       → noyau minimal (rayon 1 px) qui supprime le bruit CMOS grain-à-grain
         sans atténuer les joints noirs (3–5 px de large).
       → PAS de CLAHE avant Canny : la normalisation de contraste amplifierait
         le bruit dans les zones sombres et créerait de faux bords.

    2. image_bgr_clahe : image avec CLAHE sur canal V
       → utilisée exclusivement pour le calcul de la médiane HSV (Étape 6)
       → compense les ombres portées et reflets diffus sur les facettes
         sans polluer la détection de contours.

    Returns
    -------
    (gris_pour_canny, image_bgr_clahe)
    """
    # --- Gaussien 3×3 sur image BGR complète ----------------------------------
    img_gauss = cv2.GaussianBlur(image_bgr, GAUSSIAN_KERNEL_SIZE, GAUSSIAN_SIGMA)
    gris      = cv2.cvtColor(img_gauss, cv2.COLOR_BGR2GRAY)

    # --- CLAHE sur canal V (pour la classification HSV uniquement) ------------
    hsv      = cv2.cvtColor(img_gauss, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    clahe    = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_SIZE)
    v_clahe  = clahe.apply(v_ch)
    img_clahe = cv2.cvtColor(cv2.merge([h_ch, s_ch, v_clahe]), cv2.COLOR_HSV2BGR)

    return gris, img_clahe


# ==============================================================================
#  ÉTAPE 2 : DÉTECTION DE CONTOURS (CANNY À SEUILS FIXES + FERMETURE MORPHO)
# ==============================================================================

def detecter_contours_canny(image_grise: np.ndarray) -> np.ndarray:
    """
    Détecte les bords avec Canny à seuils fixes puis referme les interruptions
    de joints par fermeture morphologique.

    Pourquoi seuils fixes et non adaptatifs :
        Le Canny adaptatif basait ses seuils sur la médiane globale de l'image.
        Avec un fond de pièce clair (médiane 100–130), T2 montait à 140–170,
        au-dessus du gradient de certains joints noirs (80–120) → joints ratés.
        Les seuils fixes T1=20/T2=60 restent toujours sous le gradient des
        joints noirs, quelle que soit la luminosité ambiante.

    Fermeture morphologique (dilatation → érosion, noyau 3×3) :
        Les reflets spéculaires ponctuels interrompent les joints sur 1–3 px.
        La fermeture referme ces trous sans épaissir les bords (noyau minimal).

    Returns
    -------
    carte_bords_fermee : image binaire (0/255) après fermeture morphologique
    """
    canny = cv2.Canny(
        image_grise,
        threshold1   = CANNY_T1,
        threshold2   = CANNY_T2,
        apertureSize = CANNY_APERTURE,
        L2gradient   = CANNY_L2_GRADIENT,
    )

    noyau = cv2.getStructuringElement(cv2.MORPH_RECT, MORPH_KERNEL_SIZE)
    ferme = cv2.morphologyEx(canny, cv2.MORPH_CLOSE, noyau)

    return ferme


# ==============================================================================
#  ÉTAPE 3 : FILTRAGE DES CONTOURS — SÉLECTION DES FACETTES
# ==============================================================================

def filtrer_facettes(image_canny: np.ndarray, surface_image: int) -> list:
    """
    Extrait les contours quadrilatéraux respectant les invariants géométriques
    des facettes d'un Rubik's Cube.

    Note topologique :
        Canny crée UNE SEULE arête pour un bord partagé entre deux facettes
        adjacentes → certaines facettes n'ont pas de contour autonome.
        Solution : enveloppe globale + subdivision analytique (Étape 4).

    Filtrage en cascade :
        1. Douglas-Peucker (ε=4 % périmètre) → 4 sommets exacts
        2. Aspect ratio ∈ [ASPECT_RATIO_MIN ; ASPECT_RATIO_MAX]
        3. Aire relative ∈ [AREA_RATIO_MIN ; AREA_RATIO_MAX]
        4. Dédoublonnage centroïde < DIST_DEDUP px → garde le plus grand

    Returns
    -------
    facettes_uniques : liste de contours approchés (array 4×1×2 chacun)
    """
    contours_bruts, _ = cv2.findContours(
        image_canny,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE,
    )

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

    # Dédoublonnage : centroïdes < DIST_DEDUP px → garde le plus grand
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
#  ÉTAPE 4 : RECONSTRUCTION ANALYTIQUE DE LA GRILLE 3×3
# ==============================================================================

def reconstruire_grille(facettes: list, image_bgr: np.ndarray) -> tuple:
    """
    Calcule l'enveloppe globale des facettes et retourne la bbox de la grille.

    Returns
    -------
    (succes, grille_bbox, message_erreur)
    grille_bbox = (gx, gy, gw, gh) ou None si échec
    """
    nb = len(facettes)

    if nb < NB_FACETTES_MIN:
        return False, None, (
            f"[ÉTAPE 4] {nb} contour(s) valide(s) — minimum requis : {NB_FACETTES_MIN}.\n"
            "  → Causes : éclairage insuffisant, cube trop loin ou trop incliné."
        )

    tous_les_points = np.vstack([c.reshape(-1, 2) for c in facettes])
    gx, gy, gw, gh  = cv2.boundingRect(tous_les_points)

    h_img, w_img = image_bgr.shape[:2]
    ratio_grille = (gw * gh) / (w_img * h_img)

    if ratio_grille < 0.04:
        return False, None, (
            f"[ÉTAPE 4] Grille trop petite ({gw}x{gh} px, ratio={ratio_grille:.3f}).\n"
            "  -> Rapprochez le cube de la camera."
        )

    return True, (gx, gy, gw, gh), ""


# ==============================================================================
#  ÉTAPES 5 & 6 : EXTRACTION DU ROI + MÉDIANE HSV
# ==============================================================================

def extraire_valeur_hsv_mediane(
    image_bgr_clahe: np.ndarray,
    grille_bbox: tuple,
    ligne: int,
    col: int,
) -> tuple:
    """
    Calcule la médiane H, S, V sur le ROI central réduit d'une cellule.

    Utilise image_bgr_clahe (après normalisation de luminosité) pour que la
    médiane HSV ne soit pas biaisée par des ombres locales ou surexpositions.

    Returns
    -------
    (h_med, s_med, v_med) : triplet médian (float, plages OpenCV)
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
    """Retourne (x1, y1, x2, y2) du ROI réduit d'une cellule (pour le dessin)."""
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
#  ÉTAPE 7 : CLASSIFICATION DOUBLE — SEUILS + FALLBACK DISTANCE
# ==============================================================================

def classifier_couleur_hsv(h: float, s: float, v: float) -> str:
    """
    Classification en deux niveaux :

    Niveau 1 — Seuils HSV stricts (prioritaire)
    Niveau 2 — Fallback distance euclidienne normalisée si INCONNU
               (absorbe la dérive de balance des blancs webcam)

    Returns
    -------
    Nom couleur (clé HSV_SEUILS) ou COULEUR_INCONNUE.
    """
    # Niveau 1 : seuils stricts
    for nom_couleur, definition in HSV_SEUILS.items():
        for (h_min, h_max, s_min, s_max, v_min, v_max) in definition['plages']:
            if (h_min <= h <= h_max and
                    s_min <= s <= s_max and
                    v_min <= v <= v_max):
                return nom_couleur

    # Niveau 2 : fallback distance euclidienne normalisée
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
#  ASSEMBLAGE : ANALYSE COMPLÈTE D'UNE FRAME (pipeline 1→7)
# ==============================================================================

def analyser_face_rubiks(image_bgr: np.ndarray) -> tuple:
    """
    Orchestre le pipeline complet (Étapes 1→7).

    Returns
    -------
    (succes, couleurs_9, image_annotee, message_erreur)
    succes=True ne garantit pas l'absence d'INCONNU — appeler valider_etat_partiel().
    """
    image_annotee = image_bgr.copy()
    h_img, w_img  = image_bgr.shape[:2]
    surface_image = h_img * w_img

    # Étape 1 : gaussien 3×3 → gris pour Canny | CLAHE → classification HSV
    gris_canny, img_clahe = preparer_image(image_bgr)

    # Étape 2 : Canny seuils fixes + fermeture morphologique
    image_canny = detecter_contours_canny(gris_canny)

    # Étape 3 : filtrage géométrique
    facettes = filtrer_facettes(image_canny, surface_image)
    for contour in facettes:
        cv2.drawContours(image_annotee, [contour], -1, (0, 200, 60), 2)

    # Étape 4 : reconstruction grille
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

    # Étapes 5, 6, 7 : ROI → médiane HSV (sur img_clahe) → classification
    couleurs_classifiees = []

    for ligne in range(3):
        for col in range(3):
            idx = ligne * 3 + col

            h_med, s_med, v_med = extraire_valeur_hsv_mediane(
                img_clahe, grille_bbox, ligne, col
            )
            couleur     = classifier_couleur_hsv(h_med, s_med, v_med)
            couleur_bgr = HSV_SEUILS.get(couleur, {}).get('couleur_bgr', COULEUR_INCONNUE_BGR)
            couleurs_classifiees.append(couleur)

            rx1, ry1, rx2, ry2 = calculer_roi_coords(grille_bbox, ligne, col)
            cv2.rectangle(image_annotee, (rx1, ry1), (rx2, ry2), couleur_bgr, 2)

            cx = int(gx + (col   + 0.5) * (gw / 3.0))
            cy = int(gy + (ligne + 0.5) * (gh / 3.0))
            label = f"#{idx + 1} {couleur}"
            scale = max(0.35, min(0.55, w_img / 900))
            epais = 1 if w_img < 600 else 2

            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, scale, epais
            )
            tx, ty = cx - tw // 2, cy + th // 2
            cv2.rectangle(
                image_annotee,
                (tx - 2, ty - th - 4), (tx + tw + 2, ty + baseline + 2),
                (15, 15, 15), cv2.FILLED,
            )
            cv2.putText(
                image_annotee, label, (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, scale, couleur_bgr, epais, cv2.LINE_AA,
            )
            cv2.putText(
                image_annotee,
                f"H{h_med:.0f} S{s_med:.0f} V{v_med:.0f}",
                (rx1 + 2, ry2 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.28, (200, 200, 200), 1, cv2.LINE_AA,
            )

    return True, couleurs_classifiees, image_annotee, ""


# ==============================================================================
#  ÉTAPE 8 : STABILISATION TEMPORELLE — VOTE MAJORITAIRE SUR BURST
# ==============================================================================

def analyser_face_robuste(
    cap: cv2.VideoCapture,
    n_frames: int   = BURST_N_FRAMES,
    seuil_accord: float = BURST_SEUIL_ACCORD,
) -> tuple:
    """
    Analyse robuste par vote majoritaire sur un burst de N frames.

    Problème adressé :
        Au moment précis où l'utilisateur appuie sur une touche, la frame peut
        être floue (bougé de main) ou partiellement occultée. En analysant
        plusieurs frames consécutives et en ne retenant que les couleurs sur
        lesquelles N frames sont en accord, on élimine les artéfacts transitoires.

    Algorithme :
        1. Capturer N frames séparées de BURST_DELAI_MS ms.
        2. Analyser chaque frame avec analyser_face_rubiks().
        3. Pour chaque cellule i (0–8) : voter la couleur majoritaire.
           Si la couleur majoritaire représente < seuil_accord × N frames
           → la cellule est marquée INCONNU (désaccord trop fort = bougé ou
           éclairage instable).
        4. Retourner les couleurs du vote + la meilleure image annotée
           (celle qui correspond à la frame ayant le plus de cellules classifiées).

    Parameters
    ----------
    cap          : flux vidéo ouvert
    n_frames     : nombre de frames dans le burst (défaut : BURST_N_FRAMES)
    seuil_accord : fraction minimale d'accord (défaut : BURST_SEUIL_ACCORD)

    Returns
    -------
    (succes, couleurs_9, meilleure_image_annotee, message_erreur)
    """
    import time as _time

    resultats_par_frame: list[list[str]] = []   # résultats de chaque frame réussie
    images_annotees: list[tuple]         = []   # (nb_classes_connues, image_annotee)

    for i in range(n_frames):
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        succes, couleurs, image_annotee, _ = analyser_face_rubiks(frame)

        if succes and len(couleurs) == 9:
            resultats_par_frame.append(couleurs)
            nb_connus = sum(1 for c in couleurs if c != COULEUR_INCONNUE)
            images_annotees.append((nb_connus, image_annotee))

        # Pause entre les captures (laisse le bras se stabiliser)
        if i < n_frames - 1:
            _time.sleep(BURST_DELAI_MS / 1000.0)

    # Pas assez de frames analysables
    nb_ok = len(resultats_par_frame)
    if nb_ok == 0:
        return False, [], np.zeros((10, 10, 3), dtype=np.uint8), (
            "Aucune frame analysable dans le burst. "
            "Vérifiez la caméra et l'éclairage."
        )

    min_accord = int(np.ceil(seuil_accord * nb_ok))

    # Vote majoritaire facette par facette
    couleurs_vote: list[str] = []
    for cellule_idx in range(9):
        votes_cellule = [r[cellule_idx] for r in resultats_par_frame]
        compteur      = Counter(votes_cellule)
        couleur_maj, nb_votes = compteur.most_common(1)[0]

        if nb_votes >= min_accord:
            couleurs_vote.append(couleur_maj)
        else:
            couleurs_vote.append(COULEUR_INCONNUE)

    # Meilleure image annotée = frame avec le plus de cellules classifiées
    images_annotees.sort(key=lambda x: x[0], reverse=True)
    meilleure_image = images_annotees[0][1] if images_annotees else np.zeros((10,10,3), dtype=np.uint8)

    # Surimpression du résultat du vote sur la meilleure image
    _annoter_vote(meilleure_image, couleurs_vote, nb_ok, n_frames)

    return True, couleurs_vote, meilleure_image, ""


def _annoter_vote(
    image: np.ndarray,
    couleurs_vote: list[str],
    nb_frames_ok: int,
    n_frames_total: int,
) -> None:
    """
    Ajoute une banderole de résultat du vote en bas de l'image (in-place).
    """
    h, w = image.shape[:2]

    # Bandeau de fond
    cv2.rectangle(image, (0, h - 40), (w, h), (20, 20, 20), cv2.FILLED)

    # Résumé vote
    nb_inconnus = sum(1 for c in couleurs_vote if c == COULEUR_INCONNUE)
    statut      = f"Vote {nb_frames_ok}/{n_frames_total} frames"
    if nb_inconnus > 0:
        statut += f" | {nb_inconnus} INCONNU(s)"
        couleur_txt = (0, 80, 230)
    else:
        statut += " | ACCORD COMPLET"
        couleur_txt = (60, 200, 60)

    cv2.putText(
        image, statut, (10, h - 14),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, couleur_txt, 1, cv2.LINE_AA,
    )


# ==============================================================================
#  VALIDATION COMBINATOIRE PARTIELLE (par face)
# ==============================================================================

def valider_etat_partiel(couleurs_9: list) -> tuple:
    """
    Vérifie la cohérence des 9 facettes d'une face.

    Règles :
        1. Aucune couleur INCONNU
        2. Aucune couleur ne dépasse 9 occurrences

    Returns
    -------
    (valide, message)
    """
    inconnues = [c for c in couleurs_9 if c == COULEUR_INCONNUE]
    if inconnues:
        return False, (
            f"{len(inconnues)} facette(s) non classifiée(s). "
            "Recalibrez les seuils HSV, améliorez l'éclairage "
            "ou repositionnez le cube."
        )

    comptage = Counter(couleurs_9)
    for couleur, count in comptage.items():
        if count > 9:
            return False, (
                f"Couleur '{couleur}' détectée {count} fois "
                "(max physique = 9 par face)."
            )

    return True, "OK"


# ==============================================================================
#  AFFICHAGE CONSOLE : MATRICE 3×3 TEXTUELLE
# ==============================================================================

def afficher_matrice_console(couleurs_9: list) -> None:
    """
    Affiche la matrice 3×3 des couleurs dans le terminal.

    Format :
        ╔══════════╦══════════╦══════════╗
        ║  ROUGE   ║  BLANC   ║   VERT   ║
        ...
        ╚══════════╩══════════╩══════════╝
    """
    if len(couleurs_9) != 9:
        print(f"[ERREUR AFFICHAGE] Liste de longueur {len(couleurs_9)}, attendu 9.")
        return

    C     = 10
    sep_h = "╔" + ("═" * C + "╦") * 2 + "═" * C + "╗"
    sep_m = "╠" + ("═" * C + "╬") * 2 + "═" * C + "╣"
    sep_b = "╚" + ("═" * C + "╩") * 2 + "═" * C + "╝"

    print("\n" + "─" * 38)
    print("   RÉSULTAT — FACE RUBIK'S CUBE 3×3")
    print("─" * 38)
    print(sep_h)
    for ligne in range(3):
        cellules = [couleurs_9[ligne * 3 + col].center(C) for col in range(3)]
        print("║" + "║".join(cellules) + "║")
        if ligne < 2:
            print(sep_m)
    print(sep_b)
    print("\n  Format linéaire (indices 0→8) :")
    for i, couleur in enumerate(couleurs_9):
        print(f"    [{i}] {couleur}")
    print()
