#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
vision.py — MODULE VISION & ACQUISITION — RUBIK'S CUBE 3x3x3
==============================================================================
Pipeline complet (7 étapes) :
  Étape 1  → Préparation     : Niveaux de gris + Filtre Gaussien (5×5, σ=0)
  Étape 2  → Segmentation    : Détection de contours (Canny, T1=40/T2=140, L2)
  Étape 3  → Filtrage        : Sélection des quadrilatères valides (facettes)
               • Douglas-Peucker ε=4 %  →  4 sommets exacts
               • Aspect ratio ∈ [0.75 ; 1.25]
               • Aire relative ∈ [0.3 % ; 12 %]
               • Dédoublonnage centroïde (distance < 25 px → garde le plus grand)
  Étape 4  → Reconstruction  : Enveloppe globale des facettes → grille bbox
               Note : findContours produit UNE arête pour deux facettes
               adjacentes ; certaines facettes n'ont donc pas de contour
               autonome. On fusionne tous les points des contours détectés,
               on calcule le boundingRect global, puis on subdivise
               analytiquement en 9 cellules équiréparties. Robuste avec
               seulement 4 facettes détectées sur 9.
  Étape 5  → Extraction ROI  : Subdivision analytique + réduction 20 %/bord
  Étape 6  → Robustesse HSV  : Médiane (breakdown point 50 %, immunisé reflets)
  Étape 7  → Classification  : Seuils HSV stricts, sans chevauchement jaune/orange

Signature publique principale :
    analyser_face_rubiks(image_bgr)
        → (succes, couleurs_9, image_annotee, message_erreur)

Utilitaires publics :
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

# Délai de chauffe de la caméra en secondes (certaines webcams nécessitent
# quelques frames pour stabiliser l'exposition automatique).
DELAI_CHAUFFE_CAM_S = 1.0

# Nom de la fenêtre OpenCV du flux live (partagé entre vision.py et main.py)
NOM_FENETRE_LIVE = "Rubik's Cube — Flux Live"


# ==============================================================================
#  PARAMÈTRES GLOBAUX DU PIPELINE — modifiables sans toucher à la logique métier
# ==============================================================================

# --- Filtre gaussien (Étape 1) ------------------------------------------------
GAUSSIAN_KERNEL_SIZE = (5, 5)
# 5×5 : compromis optimal entre atténuation du bruit CMOS haute fréquence et
# préservation des transitions nettes des joints noirs (ΔI ≈ 120–180 niveaux
# de gris à 40 cm).
GAUSSIAN_SIGMA = 0
# σ=0 → OpenCV calcule automatiquement σ ≈ 1.1 (homogène quelle que soit la résolution)

# --- Détecteur de Canny (Étape 2) --------------------------------------------
CANNY_THRESHOLD_LOW  = 40
# T₁ : les joints noirs génèrent ΔI >> 40 → aucun bord de facette manqué
CANNY_THRESHOLD_HIGH = 140
# T₂ : ratio T₂/T₁ ≈ 3.5 (recommandation Canny originale : 2–3).
# Bords faibles (T₁ ≤ G < T₂) conservés seulement s'ils sont 8-connexes
# à un pixel fort (G ≥ T₂).
CANNY_APERTURE    = 3
CANNY_L2_GRADIENT = True
# True → magnitude exacte √(Gx²+Gy²), meilleure localisation des coins

# --- Filtrage des contours (Étape 3) -----------------------------------------
POLY_APPROX_EPSILON_FACTOR = 0.04
# ε = 4 % du périmètre → tolère ≈ ±15° de déformation de perspective
ASPECT_RATIO_MIN = 0.75
ASPECT_RATIO_MAX = 1.25
# Tolérance autour du carré parfait (AR=1.0) pour absorber les poses inclinées
AREA_RATIO_MIN = 0.003
AREA_RATIO_MAX = 0.12
# 0.3 % min → exclut bruit et micro-artefacts Canny
# 12 %  max → exclut rectangles de fond et cadre entier

# Minimum de facettes valides pour estimer la grille (voir note Étape 4)
NB_FACETTES_MIN = 4

# --- Réduction du ROI (Étape 5) ----------------------------------------------
ROI_SHRINK_FACTOR = 0.20
# 20 % de réduction par bord → on opère sur les 60 % centraux de chaque cellule :
# élimine joints noirs (~5–10 %), ombres de bord et reflets latéraux.

# --- Seuils HSV de classification (Étape 7) ----------------------------------
# Convention OpenCV : H ∈ [0,179], S ∈ [0,255], V ∈ [0,255]
# Format de chaque plage : (H_min, H_max, S_min, S_max, V_min, V_max)
#
# ┌─────────────────────────────────────────────────────────────────────────┐
# │  CORRECTION DU CHEVAUCHEMENT JAUNE / ORANGE                            │
# │                                                                         │
# │  Mesures réelles sur couleurs Rubik's standard (BGR→HSV OpenCV) :      │
# │    Orange pur (BGR 0,102,255) → H ≈ 12                                 │
# │    Orange photo réel          → H ≈ 10–16                              │
# │    Frontière orange/jaune     → H ≈ 19–21  (zone d'ambiguïté)         │
# │    Jaune-orangé               → H ≈ 21–23                              │
# │    Jaune Rubik's standard     → H ≈ 24–30                              │
# │                                                                         │
# │  Correction : coupure nette à H=20 (fin orange) / H=21 (début jaune). │
# └─────────────────────────────────────────────────────────────────────────┘
#
# L'ordre des clés définit l'ordre d'évaluation dans classifier_couleur_hsv().
# Ordre optimal :
#   BLANC  en premier  → condition S<60 la plus discriminante
#   JAUNE  avant ORANGE → évite tout risque résiduel sur la frontière H=20/21
#   ORANGE             → H=[5,20], frontière nette avec ROUGE et JAUNE
#   ROUGE              → deux plages (discontinuité circulaire H=0°≡360°)
#   VERT, BLEU         → plages stables, peu de risque de confusion
#
HSV_SEUILS = {
    # ── BLANC ─────────────────────────────────────────────────────────────────
    # Blancheur = absence de chrominance + haute luminosité.
    # H libre (0–179), S faible (<60), V élevé (>160).
    'BLANC': {
        'plages': [(0, 179, 0, 60, 160, 255)],
        'couleur_bgr': (255, 255, 255),
    },
    # ── JAUNE ─────────────────────────────────────────────────────────────────
    # H_OpenCV ≈ 24–30 pour le jaune Rubik's standard (H_réel ≈ 48–60°).
    # Plage [21,38] : démarre après la fin de l'orange (H_max=20).
    # S_min=100 : exclut les blancs chauds à chrominance faible.
    'JAUNE': {
        'plages': [(21, 38, 100, 255, 80, 255)],
        'couleur_bgr': (0, 230, 230),
    },
    # ── ORANGE ────────────────────────────────────────────────────────────────
    # H_OpenCV ≈ 10–15 pour l'orange Rubik's standard.
    # Plage [5,20] : commence après le rouge basse (H_max=4), finit avant
    # le jaune (H_min=21).
    'ORANGE': {
        'plages': [(5, 20, 100, 255, 60, 255)],
        'couleur_bgr': (0, 100, 220),
    },
    # ── ROUGE ─────────────────────────────────────────────────────────────────
    # CAS SPÉCIAL : discontinuité circulaire HSV.
    # Plage basse H ∈ [0, 4]    → rouge chaud / brique
    # Plage haute H ∈ [165,179] → rouge froid / magenta-rouge
    'ROUGE': {
        'plages': [
            (0,   4,   100, 255, 60, 255),
            (165, 179, 100, 255, 60, 255),
        ],
        'couleur_bgr': (20, 20, 200),
    },
    # ── VERT ──────────────────────────────────────────────────────────────────
    'VERT': {
        'plages': [(45, 90, 60, 255, 40, 255)],
        'couleur_bgr': (0, 180, 40),
    },
    # ── BLEU ──────────────────────────────────────────────────────────────────
    'BLEU': {
        'plages': [(90, 135, 70, 255, 40, 255)],
        'couleur_bgr': (200, 60, 10),
    },
}

COULEUR_INCONNUE     = 'INCONNU'
COULEUR_INCONNUE_BGR = (128, 128, 128)


# ==============================================================================
#  GESTION DE LA CAMÉRA
# ==============================================================================

def ouvrir_camera() -> cv2.VideoCapture:
    """
    Ouvre le flux vidéo défini par SOURCE_CAMERA et configure la résolution.

    SOURCE_CAMERA peut être :
        - Un entier (ex. 0) pour une webcam locale
        - Une chaîne URL pour une caméra IP (HTTP MJPEG, RTSP, etc.)

    Returns
    -------
    cap : objet cv2.VideoCapture ouvert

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

    # Configuration de la résolution si demandée
    if RESOLUTION_CAMERA is not None:
        largeur, hauteur = RESOLUTION_CAMERA
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  largeur)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, hauteur)

    # Chauffe : on lit quelques frames pour laisser l'exposition automatique
    # se stabiliser (surtout utile pour les webcams USB bas de gamme).
    t_debut = _time.time()
    while _time.time() - t_debut < DELAI_CHAUFFE_CAM_S:
        cap.read()

    return cap


def capturer_frame(cap: cv2.VideoCapture) -> tuple:
    """
    Capture une unique frame depuis le flux vidéo actif.

    Parameters
    ----------
    cap : cv2.VideoCapture ouvert par ouvrir_camera()

    Returns
    -------
    (succes, frame_bgr) :
        succes    → False si la capture échoue (caméra débranchée, fin de flux)
        frame_bgr → image numpy BGR ou None si succes=False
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
    Convertit l'image couleur en niveaux de gris et applique un filtre gaussien.

    Returns
    -------
    (gris, gris_floue) : Image niveaux de gris brute et filtrée
    """
    gris       = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gris_floue = cv2.GaussianBlur(gris, GAUSSIAN_KERNEL_SIZE, GAUSSIAN_SIGMA)
    return gris, gris_floue


# ==============================================================================
#  ÉTAPE 2 : DÉTECTION DE CONTOURS (CANNY)
# ==============================================================================

def detecter_contours_canny(image_gris_floue: np.ndarray) -> np.ndarray:
    """
    Applique le détecteur de Canny sur l'image pré-filtrée.

    Returns
    -------
    carte_bords : Image binaire (0/255)
    """
    return cv2.Canny(
        image_gris_floue,
        threshold1    = CANNY_THRESHOLD_LOW,
        threshold2    = CANNY_THRESHOLD_HIGH,
        apertureSize  = CANNY_APERTURE,
        L2gradient    = CANNY_L2_GRADIENT,
    )


# ==============================================================================
#  ÉTAPE 3 : FILTRAGE DES CONTOURS — SÉLECTION DES FACETTES
# ==============================================================================

def filtrer_facettes(image_canny: np.ndarray, surface_image: int) -> list:
    """
    Extrait les contours quadrilatéraux respectant les invariants géométriques
    des facettes d'un Rubik's Cube.

    Note topologique :
        Canny crée UNE SEULE chaîne de bords pour une arête partagée entre deux
        facettes adjacentes. Les facettes dont TOUS les bords sont partagés avec
        des voisins n'ont pas de contour autonome (invisibles pour findContours).
        Solution : enveloppe globale + subdivision analytique à l'Étape 4.

    Returns
    -------
    facettes_uniques : Liste de contours approchés (array 4×1×2 chacun)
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

        x, y, w, h = cv2.boundingRect(approx)
        if h == 0:
            continue
        if not (ASPECT_RATIO_MIN <= float(w) / float(h) <= ASPECT_RATIO_MAX):
            continue

        aire  = cv2.contourArea(approx)
        ratio = aire / surface_image
        if not (AREA_RATIO_MIN <= ratio <= AREA_RATIO_MAX):
            continue

        facettes_valides.append(approx)

    # Dédoublonnage par centroïde (< 25 px → garde le plus grand)
    DIST_DEDUP = 25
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
    Calcule l'enveloppe globale des facettes (boundingRect).

    Returns
    -------
    (succes, grille_bbox, message_erreur)
    grille_bbox = (gx, gy, gw, gh) ou None si échec
    """
    nb = len(facettes)

    if nb < NB_FACETTES_MIN:
        msg = (
            f"[ÉTAPE 4] Seulement {nb} contour(s) valide(s) "
            f"(minimum requis : {NB_FACETTES_MIN}).\n"
            "  → Vérifiez l'éclairage, la distance et l'inclinaison du cube."
        )
        return False, None, msg

    tous_les_points = np.vstack([c.reshape(-1, 2) for c in facettes])
    gx, gy, gw, gh  = cv2.boundingRect(tous_les_points)

    h_img, w_img = image_bgr.shape[:2]
    ratio_grille = (gw * gh) / (w_img * h_img)

    if ratio_grille < 0.05:
        msg = (
            f"[ÉTAPE 4] Grille trop petite ({gw}×{gh} px, ratio={ratio_grille:.3f}).\n"
            "  → Rapprochez le cube de la caméra."
        )
        return False, None, msg

    return True, (gx, gy, gw, gh), ""


# ==============================================================================
#  ÉTAPES 5 & 6 : EXTRACTION DU ROI + MÉDIANE HSV
# ==============================================================================

def extraire_valeur_hsv_mediane(
    image_bgr: np.ndarray,
    grille_bbox: tuple,
    ligne: int,
    col: int,
) -> tuple:
    """
    Calcule la médiane H, S, V sur le ROI central réduit d'une cellule.

    Returns
    -------
    (h_med, s_med, v_med) : Triplet médian (float, plages OpenCV)
    """
    gx, gy, gw, gh = grille_bbox
    h_img, w_img   = image_bgr.shape[:2]

    cell_w   = gw / 3.0
    cell_h   = gh / 3.0
    shrink_x = cell_w * (ROI_SHRINK_FACTOR / 2.0)
    shrink_y = cell_h * (ROI_SHRINK_FACTOR / 2.0)

    x1 = int(gx + col       * cell_w + shrink_x)
    y1 = int(gy + ligne      * cell_h + shrink_y)
    x2 = int(gx + (col + 1) * cell_w - shrink_x)
    y2 = int(gy + (ligne+1)  * cell_h - shrink_y)

    x1 = max(0, min(x1, w_img - 1))
    y1 = max(0, min(y1, h_img - 1))
    x2 = max(x1 + 1, min(x2, w_img))
    y2 = max(y1 + 1, min(y2, h_img))

    roi_bgr    = image_bgr[y1:y2, x1:x2]
    roi_hsv    = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    pixels_hsv = roi_hsv.reshape(-1, 3).astype(np.float32)
    mediane    = np.median(pixels_hsv, axis=0)

    return float(mediane[0]), float(mediane[1]), float(mediane[2])


def calculer_roi_coords(grille_bbox: tuple, ligne: int, col: int) -> tuple:
    """
    Retourne (x1, y1, x2, y2) du ROI réduit d'une cellule (pour le dessin).
    """
    gx, gy, gw, gh = grille_bbox
    cell_w   = gw / 3.0
    cell_h   = gh / 3.0
    shrink_x = cell_w * (ROI_SHRINK_FACTOR / 2.0)
    shrink_y = cell_h * (ROI_SHRINK_FACTOR / 2.0)
    x1 = int(gx + col       * cell_w + shrink_x)
    y1 = int(gy + ligne      * cell_h + shrink_y)
    x2 = int(gx + (col + 1) * cell_w - shrink_x)
    y2 = int(gy + (ligne+1)  * cell_h - shrink_y)
    return x1, y1, x2, y2


# ==============================================================================
#  ÉTAPE 7 : CLASSIFICATION PAR SEUILS HSV
# ==============================================================================

def classifier_couleur_hsv(h: float, s: float, v: float) -> str:
    """
    Classifie (h, s, v) en l'une des 6 couleurs officielles du Rubik's Cube.

    Returns
    -------
    Nom de la couleur (clé de HSV_SEUILS) ou COULEUR_INCONNUE.
    """
    for nom_couleur, definition in HSV_SEUILS.items():
        for (h_min, h_max, s_min, s_max, v_min, v_max) in definition['plages']:
            if (h_min <= h <= h_max and
                    s_min <= s <= s_max and
                    v_min <= v <= v_max):
                return nom_couleur
    return COULEUR_INCONNUE


# ==============================================================================
#  ASSEMBLAGE : ANALYSE COMPLÈTE D'UNE FACE
# ==============================================================================

def analyser_face_rubiks(image_bgr: np.ndarray) -> tuple:
    """
    Orchestre le pipeline complet (Étapes 1→7) sur une image de face de Rubik's Cube.

    Parameters
    ----------
    image_bgr : Image couleur BGR

    Returns
    -------
    (succes, couleurs_9, image_annotee, message_erreur)

    succes        : True si le pipeline a abouti (≥ NB_FACETTES_MIN détectées
                    et grille suffisamment grande). Ne garantit PAS que toutes
                    les couleurs sont connues — utiliser valider_etat_partiel().
    couleurs_9    : Liste de 9 strings dans l'ordre ligne×colonne (0→8).
                    Peut contenir des COULEUR_INCONNUE si succes=True.
                    Liste vide si succes=False.
    image_annotee : Copie annotée, toujours retournée même en cas d'échec.
    message_erreur: Chaîne vide si succes=True.
    """
    image_annotee = image_bgr.copy()
    h_img, w_img  = image_bgr.shape[:2]
    surface_image = h_img * w_img

    # Étape 1
    _, image_grise_floue = preparer_image(image_bgr)

    # Étape 2
    image_canny = detecter_contours_canny(image_grise_floue)

    # Étape 3
    facettes = filtrer_facettes(image_canny, surface_image)

    for contour in facettes:
        cv2.drawContours(image_annotee, [contour], -1, (0, 200, 60), 2)

    # Étape 4
    succes_grille, grille_bbox, erreur_grille = reconstruire_grille(facettes, image_bgr)

    if not succes_grille:
        for contour in facettes:
            cv2.drawContours(image_annotee, [contour], -1, (0, 0, 200), 2)
        cv2.putText(
            image_annotee,
            f"ERREUR: {len(facettes)} contours valides (min {NB_FACETTES_MIN})",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 200), 2, cv2.LINE_AA,
        )
        return False, [], image_annotee, erreur_grille

    gx, gy, gw, gh = grille_bbox
    cv2.rectangle(image_annotee, (gx, gy), (gx + gw, gy + gh), (255, 180, 0), 2)

    # Étapes 5, 6, 7
    couleurs_classifiees = []

    for ligne in range(3):
        for col in range(3):
            index_facette = ligne * 3 + col

            h_med, s_med, v_med = extraire_valeur_hsv_mediane(
                image_bgr, grille_bbox, ligne, col
            )
            couleur     = classifier_couleur_hsv(h_med, s_med, v_med)
            couleur_bgr = HSV_SEUILS.get(couleur, {}).get('couleur_bgr', COULEUR_INCONNUE_BGR)
            couleurs_classifiees.append(couleur)

            rx1, ry1, rx2, ry2 = calculer_roi_coords(grille_bbox, ligne, col)
            cv2.rectangle(image_annotee, (rx1, ry1), (rx2, ry2), couleur_bgr, 1)

            cx = int(gx + (col   + 0.5) * (gw / 3.0))
            cy = int(gy + (ligne + 0.5) * (gh / 3.0))

            label = f"#{index_facette + 1} {couleur}"
            scale = max(0.35, min(0.55, w_img / 900))
            epais = 1 if w_img < 600 else 2

            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, scale, epais
            )
            tx = cx - tw // 2
            ty = cy + th // 2

            cv2.rectangle(
                image_annotee,
                (tx - 2,      ty - th - 4),
                (tx + tw + 2, ty + baseline + 2),
                (15, 15, 15),
                cv2.FILLED,
            )
            cv2.putText(
                image_annotee, label, (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, scale,
                couleur_bgr, epais, cv2.LINE_AA,
            )

    return True, couleurs_classifiees, image_annotee, ""


# ==============================================================================
#  VALIDATION COMBINATOIRE PARTIELLE (par face)
# ==============================================================================

def valider_etat_partiel(couleurs_9: list) -> tuple:
    """
    Vérifie la cohérence combinatoire des 9 facettes d'une face.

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
            "Recalibrez les seuils HSV ou améliorez l'éclairage."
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
    Affiche la matrice 3×3 des couleurs détectées dans le terminal.

    Format :
        ╔══════════╦══════════╦══════════╗
        ║  ROUGE   ║  BLANC   ║   VERT   ║
        ╠══════════╬══════════╬══════════╣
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
