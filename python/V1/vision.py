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
    valider_etat_partiel(couleurs_9) → (valide, message)
    afficher_matrice_console(couleurs_9) → None
==============================================================================
"""

import cv2
import numpy as np
from collections import Counter


# ==============================================================================
#  PARAMÈTRES GLOBAUX — modifiables sans toucher à la logique métier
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
# │  CORRECTION DU CHEVAUCHEMENT JAUNE / ORANGE (bug version précédente)   │
# │                                                                         │
# │  Mesures réelles sur couleurs Rubik's standard (BGR→HSV OpenCV) :      │
# │    Orange pur (BGR 0,102,255) → H ≈ 12                                 │
# │    Orange photo réel          → H ≈ 10–16                              │
# │    Frontière orange/jaune     → H ≈ 19–21  (zone d'ambiguïté)         │
# │    Jaune-orangé               → H ≈ 21–23                              │
# │    Jaune Rubik's standard     → H ≈ 24–30                              │
# │                                                                         │
# │  Ancien bug : JAUNE=[15,35] et ORANGE=[5,18] → plage [15,18] était     │
# │  revendiquée par les DEUX couleurs. Un orange légèrement chaud (H=16)  │
# │  pouvait être classifié JAUNE selon l'ordre d'évaluation.              │
# │                                                                         │
# │  Correction : coupure nette à H=20 (fin orange) / H=21 (début jaune). │
# │  Aucun pixel dans la zone [20,20] — gap d'un degré OpenCV = 2° réels. │
# └─────────────────────────────────────────────────────────────────────────┘
#
# L'ordre des clés dans ce dictionnaire définit l'ordre d'évaluation dans
# classifier_couleur_hsv(). Ordre optimal :
#   BLANC  en premier  → condition S<60 la plus discriminante
#   JAUNE  avant ORANGE → évite tout risque résiduel sur la frontière H=20/21
#   ORANGE             → H=[5,20], frontière nette avec ROUGE (H=4) et JAUNE (H=21)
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
    # Plage [21,38] : démarre après la fin de l'orange (H_max=20), couvre
    # les jaunissements photo (blanc chaud) jusqu'à H=38.
    # S_min=100 : exclut les blancs chauds à chrominance faible.
    'JAUNE': {
        'plages': [(21, 38, 100, 255, 80, 255)],
        'couleur_bgr': (0, 230, 230),
    },
    # ── ORANGE ────────────────────────────────────────────────────────────────
    # H_OpenCV ≈ 10–15 pour l'orange Rubik's standard (H_réel ≈ 20–30°).
    # Plage [5,20] : commence après le rouge basse (H_max=4), finit avant
    # le jaune (H_min=21). Coupure à H=20 correspond à H_réel≈40°.
    # S_min relevé à 100 (vs 130 précédemment) pour capter les oranges
    # légèrement délavés en conditions d'éclairage dégradées.
    # V_min=60 : inclut les oranges en sous-exposition partielle.
    'ORANGE': {
        'plages': [(5, 20, 100, 255, 60, 255)],
        'couleur_bgr': (0, 100, 220),
    },
    # ── ROUGE ─────────────────────────────────────────────────────────────────
    # CAS SPÉCIAL : discontinuité circulaire HSV.
    # Rouge pur H=0°≡360° — en OpenCV :
    #   Plage basse H ∈ [0, 4]    → rouge chaud / brique
    #                               H=5 est réservé au début de l'orange
    #   Plage haute H ∈ [165,179] → rouge froid / magenta-rouge
    # Les deux plages sont testées par OR dans classifier_couleur_hsv().
    # S_min relevé à 100 (cohérent avec orange) pour exclure les gris rosés.
    'ROUGE': {
        'plages': [
            (0,   4,   100, 255, 60, 255),   # Plage basse — H=5 = début orange
            (165, 179, 100, 255, 60, 255),   # Plage haute
        ],
        'couleur_bgr': (20, 20, 200),
    },
    # ── VERT ──────────────────────────────────────────────────────────────────
    # H_OpenCV ≈ 60–70 pour le vert Rubik's standard (H_réel ≈ 120–140°).
    # Plage [45,90] : robuste, aucun chevauchement avec les autres couleurs.
    'VERT': {
        'plages': [(45, 90, 60, 255, 40, 255)],
        'couleur_bgr': (0, 180, 40),
    },
    # ── BLEU ──────────────────────────────────────────────────────────────────
    # H_OpenCV ≈ 110–125 pour le bleu Rubik's standard (H_réel ≈ 220–250°).
    # Plage [90,135] : robuste, aucun chevauchement avec les autres couleurs.
    'BLEU': {
        'plages': [(90, 135, 70, 255, 40, 255)],
        'couleur_bgr': (200, 60, 10),
    },
}

COULEUR_INCONNUE     = 'INCONNU'
COULEUR_INCONNUE_BGR = (128, 128, 128)


# ==============================================================================
#  ÉTAPE 1 : PRÉPARATION DE L'IMAGE
# ==============================================================================

def preparer_image(image_bgr: np.ndarray) -> tuple:
    """
    Convertit l'image couleur en niveaux de gris et applique un filtre gaussien.

    Justification du filtre gaussien pré-Canny :
    ─────────────────────────────────────────────
    Canny calcule les gradients ∂I/∂x et ∂I/∂y via des noyaux de Sobel.
    Sans pré-filtrage, le bruit de capteur (grain CMOS, artefacts JPEG)
    génère des gradients parasites → faux bords détectés.

    Le noyau gaussien G_σ(x,y) = (1/2πσ²)·exp(-(x²+y²)/2σ²) est un filtre
    passe-bas qui atténue les hautes fréquences spatiales (bruit) tout en
    préservant les transitions basses fréquences (bords de facettes, ~10 px).

    Paramètres :
        image_bgr : Image couleur BGR chargée par cv2.imread

    Retourne :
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

    Les 4 étapes internes de Canny :
    ──────────────────────────────────
    1. Calcul du gradient G = √(Gx²+Gy²), θ = arctan(Gy/Gx) via Sobel 3×3
    2. Non-Maximum Suppression → contours d'épaisseur 1 pixel
    3. Double seuillage par hystérésis (T₁=40, T₂=140)
    4. Propagation de connectivité 8-voisinage : un pixel faible est conservé
       seulement s'il est 8-connexe à un pixel fort.

    Paramètres :
        image_gris_floue : Sortie de preparer_image()

    Retourne :
        carte_bords : Image binaire (0/255) — 255 = bord détecté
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

    Note topologique importante :
    ──────────────────────────────
    Canny crée UNE SEULE chaîne de bords pour une arête partagée entre deux
    facettes adjacentes. cv2.findContours attribue cette arête à UN SEUL des
    deux contours. Les facettes dont TOUS les bords sont partagés avec des
    voisins n'ont pas de contour autonome → "invisibles" pour findContours.
    Solution adoptée à l'Étape 4 : enveloppe globale + subdivision analytique.

    Filtrage en cascade (4 filtres + dédoublonnage) :
    ──────────────────────────────────────────────────
    1. approxPolyDP (Douglas-Peucker, ε=4 % périmètre) → coins essentiels
    2. Nombre de sommets == 4 → quadrilatère strict
    3. Aspect ratio ∈ [0.75 ; 1.25] → forme globalement carrée
    4. Aire relative ∈ [0.3 % ; 12 %] → taille cohérente avec une facette
    5. Dédoublonnage centroïde (< 25 px) : garde le plus grand (contour externe)

    Paramètres :
        image_canny   : Carte des bords (sortie detecter_contours_canny)
        surface_image : h_img × w_img en pixels²

    Retourne :
        facettes_uniques : Liste de contours approchés (array 4×1×2 chacun)
    """
    # RETR_LIST : tous les contours sans hiérarchie parent/enfant — maximise
    # le nombre de candidats, y compris les contours internes des joints.
    # CHAIN_APPROX_SIMPLE : compresse les segments droits (économie mémoire).
    contours_bruts, _ = cv2.findContours(
        image_canny,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    facettes_valides = []

    for contour in contours_bruts:

        # ── Filtre 1 : Approximation polygonale Douglas-Peucker ───────────────
        # ε proportionnel au périmètre → invariant d'échelle (résolution agnostique)
        perimetre = cv2.arcLength(contour, closed=True)
        epsilon   = POLY_APPROX_EPSILON_FACTOR * perimetre
        approx    = cv2.approxPolyDP(contour, epsilon, closed=True)

        # ── Filtre 2 : Quadrilatère strict ────────────────────────────────────
        if len(approx) != 4:
            continue

        # ── Filtre 3 : Aspect ratio proche d'un carré ────────────────────────
        x, y, w, h = cv2.boundingRect(approx)
        if h == 0:
            continue
        aspect_ratio = float(w) / float(h)
        if not (ASPECT_RATIO_MIN <= aspect_ratio <= ASPECT_RATIO_MAX):
            continue

        # ── Filtre 4 : Aire relative cohérente ───────────────────────────────
        aire  = cv2.contourArea(approx)
        ratio = aire / surface_image
        if not (AREA_RATIO_MIN <= ratio <= AREA_RATIO_MAX):
            continue

        facettes_valides.append(approx)

    # ── Dédoublonnage par centroïde ───────────────────────────────────────────
    # Les joints noirs génèrent un contour interne ET externe presque identiques.
    # Deux quads avec centroïdes à moins de DIST_DEDUP px sont considérés doublons.
    # On trie par aire décroissante et on garde le premier (externe, plus précis).
    DIST_DEDUP = 25  # pixels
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
    Calcule l'enveloppe globale des facettes détectées (boundingRect).

    Stratégie (deux phases) :
    ─────────────────────────────────────────────
    Phase A — Enveloppe globale :
        Fusion de tous les points de tous les contours valides dans un seul
        tableau NumPy. cv2.boundingRect donne le rectangle englobant de la
        grille entière. Robuste avec seulement 4–6 facettes sur 9 (les
        facettes manquantes partagent leurs bords — cf. note Étape 3).

    Phase B — Validation taille :
        La bbox doit couvrir au moins 5 % de l'image pour rejeter les faux
        positifs sur des objets de fond de taille similaire à une facette.

    Note : la subdivision 3×3 est effectuée à l'Étape 5 par calcul
    arithmétique des coordonnées — pas de warp de perspective.

    Paramètres :
        facettes  : Liste de contours validés (≥ NB_FACETTES_MIN requis)
        image_bgr : Image source (pour récupérer les dimensions)

    Retourne :
        (succes, grille_bbox, message_erreur)
        grille_bbox = (gx, gy, gw, gh) ou None si échec
    """
    nb = len(facettes)

    if nb < NB_FACETTES_MIN:
        msg = (
            f"[ERREUR ÉTAPE 4] Seulement {nb} contour(s) valide(s) trouvé(s) "
            f"(minimum requis : {NB_FACETTES_MIN}).\n"
            f"  → Causes possibles :\n"
            f"     - Éclairage insuffisant ou surexposition (reflets)\n"
            f"     - Cube trop loin ou trop incliné (> 30°)\n"
            f"     - Paramètres CANNY_THRESHOLD_* ou AREA_RATIO_* à recalibrer\n"
            f"  → ACTION : Ajustez les paramètres ou repositionnez le cube."
        )
        return False, None, msg

    # Phase A : fusion de tous les points → enveloppe globale
    # np.vstack aplatit Nx1x2 → N×2 pour chaque contour puis empile tout
    tous_les_points = np.vstack([c.reshape(-1, 2) for c in facettes])
    gx, gy, gw, gh  = cv2.boundingRect(tous_les_points)

    # Phase B : validation taille minimale
    h_img, w_img = image_bgr.shape[:2]
    ratio_grille = (gw * gh) / (w_img * h_img)

    if ratio_grille < 0.05:
        msg = (
            f"[ERREUR ÉTAPE 4] Grille détectée trop petite "
            f"({gw}×{gh} px, ratio={ratio_grille:.3f} < 0.05).\n"
            f"  → Rapprochez le cube de la caméra."
        )
        return False, None, msg

    # La subdivision 3×3 est réalisée à l'Étape 5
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
    Extrait la valeur médiane H, S, V sur le ROI central réduit d'une cellule.

    Étape 5 — Subdivision et réduction du ROI :
    ─────────────────────────────────────────────
    La grille (gx, gy, gw, gh) est divisée en 3 colonnes × 3 lignes.
    Pour la cellule (ligne, col), les coordonnées du ROI réduit sont :
        x1 = gx + col     × (gw/3) + shrink_x
        x2 = gx + (col+1) × (gw/3) - shrink_x   shrink_x = (gw/3) × (factor/2)
    On opère sur les 60 % centraux (ROI_SHRINK_FACTOR=20 % retiré par bord) :
      - Élimine les joints noirs (≈ 5–10 % de la largeur d'une cellule)
      - Élimine les ombres de bord et les reflets latéraux

    Étape 6 — Pourquoi la MÉDIANE et pas la MOYENNE ?
    ────────────────────────────────────────────────────
    Un reflet spéculaire sur plastique brillant crée un cluster de pixels
    (H=quelconque, S≈0, V≈255) — outliers statistiques dans la distribution HSV.

    Propriété clé — Breakdown Point (BP) :
      - Moyenne  : BP = 0 %  → un seul outlier peut la déplacer arbitrairement
      - Médiane  : BP = 50 % → il faut corrompre > 50 % des pixels pour la biaiser

    En pratique, les reflets couvrent ≤ 30 % d'une facette → médiane immunisée.

    Paramètres :
        image_bgr   : Image source couleur BGR
        grille_bbox : (gx, gy, gw, gh) de la grille complète
        ligne, col  : Indices 0–2 de la cellule dans la grille 3×3

    Retourne :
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

    # Clipping aux bords de l'image (robustesse si cube en bordure de cadre)
    x1 = max(0, min(x1, w_img - 1))
    y1 = max(0, min(y1, h_img - 1))
    x2 = max(x1 + 1, min(x2, w_img))
    y2 = max(y1 + 1, min(y2, h_img))

    roi_bgr = image_bgr[y1:y2, x1:x2]
    roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)

    # reshape(-1, 3) : aplatit (H×W×3) → (N×3), chaque ligne = [h, s, v]
    # np.median(axis=0) : médiane colonne par colonne → [med_H, med_S, med_V]
    pixels_hsv = roi_hsv.reshape(-1, 3).astype(np.float32)
    mediane    = np.median(pixels_hsv, axis=0)

    return float(mediane[0]), float(mediane[1]), float(mediane[2])


def calculer_roi_coords(grille_bbox: tuple, ligne: int, col: int) -> tuple:
    """
    Retourne les coordonnées (x1, y1, x2, y2) du ROI réduit d'une cellule.
    Utilisé pour le dessin des annotations dans analyser_face_rubiks().

    Paramètres :
        grille_bbox : (gx, gy, gw, gh)
        ligne, col  : Indices 0–2

    Retourne :
        (x1, y1, x2, y2) : Rectangle du ROI réduit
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
#  ÉTAPE 7 : CLASSIFICATION DE LA COULEUR PAR SEUILS HSV
# ==============================================================================

def classifier_couleur_hsv(h: float, s: float, v: float) -> str:
    """
    Classifie une valeur HSV en l'une des 6 couleurs officielles du Rubik's Cube.

    Algorithme de décision par seuillage multi-plage :
    ────────────────────────────────────────────────────
    Pour chaque couleur déclarée dans HSV_SEUILS, on vérifie si (h, s, v)
    appartient à au moins une de ses plages. Premier match → retour immédiat.

    Ordre de test (optimisé pour éviter toute ambiguïté) :
        BLANC  → S<60 est la condition la plus discriminante, testée en premier
        JAUNE  → H=[21,38], testé avant ORANGE pour sécuriser la frontière H=20/21
        ORANGE → H=[5,20], frontière nette avec ROUGE (H=4) et JAUNE (H=21)
        ROUGE  → deux plages OR-ionnées (discontinuité circulaire H=0°≡360°)
        VERT   → H=[45,90], pas de risque de confusion
        BLEU   → H=[90,135], pas de risque de confusion

    Cas particulier ROUGE :
        Plage basse H ∈ [0,4]    → rouge chaud / brique
        Plage haute H ∈ [165,179] → rouge froid / magenta
        Testées séquentiellement — OR logique implicite.

    Paramètres :
        h, s, v : Médianes H, S, V (float, plages OpenCV)

    Retourne :
        Nom de la couleur (str, clé de HSV_SEUILS) ou COULEUR_INCONNUE.
    """
    for nom_couleur, definition in HSV_SEUILS.items():
        for (h_min, h_max, s_min, s_max, v_min, v_max) in definition['plages']:
            if (h_min <= h <= h_max and
                    s_min <= s <= s_max and
                    v_min <= v <= v_max):
                return nom_couleur

    # Aucune plage ne correspond → valeur ambiguë
    # (reflet extrême, bord de facette, éclairage hors-norme)
    return COULEUR_INCONNUE


# ==============================================================================
#  ASSEMBLAGE : ANALYSE COMPLÈTE D'UNE FACE (point d'entrée principal)
# ==============================================================================

def analyser_face_rubiks(image_bgr: np.ndarray) -> tuple:
    """
    Orchestre le pipeline complet (Étapes 1→7) sur une image de face de Rubik's Cube.

    Paramètres :
        image_bgr : Image couleur BGR (lue par cv2.imread)

    Retourne :
        (succes, couleurs_9, image_annotee, message_erreur)

        succes        : True si le pipeline a abouti (≥ NB_FACETTES_MIN détectées
                        et grille suffisamment grande). N'implique PAS que toutes
                        les couleurs sont connues — utiliser valider_etat_partiel().
        couleurs_9    : Liste de 9 strings dans l'ordre ligne×colonne (0→8).
                        Peut contenir des COULEUR_INCONNUE si succes=True.
                        Liste vide si succes=False.
        image_annotee : Copie annotée (contours, bbox grille, ROI, labels).
                        Toujours retournée, même en cas d'échec (pour le debug).
        message_erreur: Description de l'erreur (chaîne vide si succes=True).
    """
    image_annotee = image_bgr.copy()
    h_img, w_img  = image_bgr.shape[:2]
    surface_image = h_img * w_img

    # ─────────────────────────────────────────────────────────────────────────
    #  ÉTAPE 1 : Préparation
    # ─────────────────────────────────────────────────────────────────────────
    print("[ÉTAPE 1] Conversion niveaux de gris + filtre gaussien...")
    _, image_grise_floue = preparer_image(image_bgr)

    # ─────────────────────────────────────────────────────────────────────────
    #  ÉTAPE 2 : Canny
    # ─────────────────────────────────────────────────────────────────────────
    print("[ÉTAPE 2] Détection des contours (Canny)...")
    image_canny = detecter_contours_canny(image_grise_floue)

    # ─────────────────────────────────────────────────────────────────────────
    #  ÉTAPE 3 : Filtrage géométrique
    # ─────────────────────────────────────────────────────────────────────────
    print("[ÉTAPE 3] Filtrage des contours quadrilatéraux...")
    facettes = filtrer_facettes(image_canny, surface_image)
    print(f"          {len(facettes)} contour(s) valide(s) retenu(s) sur la grille.")

    # Dessin debug des contours détectés (vert) — fait ici pour apparaître
    # dans l'image de debug même si l'Étape 4 échoue ensuite
    for contour in facettes:
        cv2.drawContours(image_annotee, [contour], -1, (0, 200, 60), 2)

    # ─────────────────────────────────────────────────────────────────────────
    #  ÉTAPE 4 : Reconstruction de la grille
    # ─────────────────────────────────────────────────────────────────────────
    print("[ÉTAPE 4] Reconstruction analytique de la grille 3×3...")
    succes_grille, grille_bbox, erreur_grille = reconstruire_grille(facettes, image_bgr)

    if not succes_grille:
        # Re-dessin en rouge pour signaler l'échec dans l'image de debug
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
    print(f"          Grille détectée : origine=({gx},{gy}), taille={gw}×{gh} px")

    # Rectangle de la grille globale (cyan)
    cv2.rectangle(image_annotee, (gx, gy), (gx + gw, gy + gh), (255, 180, 0), 2)

    # ─────────────────────────────────────────────────────────────────────────
    #  ÉTAPES 5, 6, 7 : ROI → Médiane HSV → Classification pour chaque cellule
    # ─────────────────────────────────────────────────────────────────────────
    print("[ÉTAPES 5-7] Extraction ROI, médiane HSV, classification...")
    couleurs_classifiees = []

    for ligne in range(3):
        for col in range(3):
            index_facette = ligne * 3 + col

            # Étapes 5 & 6 : médiane HSV sur ROI réduit
            h_med, s_med, v_med = extraire_valeur_hsv_mediane(
                image_bgr, grille_bbox, ligne, col
            )

            # Étape 7 : classification
            couleur = classifier_couleur_hsv(h_med, s_med, v_med)
            couleurs_classifiees.append(couleur)

            # Couleur BGR pour les annotations (gris si inconnu)
            couleur_bgr = HSV_SEUILS.get(couleur, {}).get(
                'couleur_bgr', COULEUR_INCONNUE_BGR
            )

            # Dessin du ROI réduit avec la couleur détectée
            rx1, ry1, rx2, ry2 = calculer_roi_coords(grille_bbox, ligne, col)
            cv2.rectangle(image_annotee, (rx1, ry1), (rx2, ry2), couleur_bgr, 1)

            # Centroïde de la cellule pour positionner le label
            cx = int(gx + (col   + 0.5) * (gw / 3.0))
            cy = int(gy + (ligne + 0.5) * (gh / 3.0))

            # Label : numéro + couleur, taille adaptative à la résolution
            label = f"#{index_facette + 1} {couleur}"
            scale = max(0.35, min(0.55, w_img / 900))
            epais = 1 if w_img < 600 else 2

            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, scale, epais
            )
            tx = cx - tw // 2
            ty = cy + th // 2

            # Fond noir pour la lisibilité du texte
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

            print(
                f"          Facette #{index_facette + 1:02d} ({ligne},{col}) → "
                f"HSV=({h_med:5.1f}, {s_med:5.1f}, {v_med:5.1f}) → {couleur}"
            )

    return True, couleurs_classifiees, image_annotee, ""


# ==============================================================================
#  VALIDATION COMBINATOIRE PARTIELLE (par face)
# ==============================================================================

def valider_etat_partiel(couleurs_9: list) -> tuple:
    """
    Vérifie la cohérence combinatoire des 9 facettes d'une face.

    Règles vérifiées (sur 1 face) :
        1. Aucune couleur INCONNU parmi les 9 facettes
        2. Aucune couleur ne dépasse 9 occurrences

    Note : la validation complète (9 × 6 couleurs = 54 facettes équiréparties)
    est réalisée par solver.valider_cube() après le scan des 6 faces.

    Paramètres :
        couleurs_9 : Liste de 9 couleurs classifiées

    Retourne :
        (valide, message) : bool + description de l'erreur éventuelle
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

    Format de sortie :
        ╔══════════╦══════════╦══════════╗
        ║  ROUGE   ║  BLANC   ║   VERT   ║
        ╠══════════╬══════════╬══════════╣
        ║  JAUNE   ║  BLEU    ║  ORANGE  ║
        ╠══════════╬══════════╬══════════╣
        ║   VERT   ║  ROUGE   ║  BLANC   ║
        ╚══════════╩══════════╩══════════╝

    Paramètres :
        couleurs_9 : Liste de 9 couleurs dans l'ordre [ligne0_col0 → ligne2_col2]
    """
    if len(couleurs_9) != 9:
        print(f"[ERREUR AFFICHAGE] Liste de longueur {len(couleurs_9)}, attendu 9.")
        return

    C     = 10  # largeur de cellule en caractères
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
    print("\n  Format linéaire (indices 0→8, pour Kociemba) :")
    for i, couleur in enumerate(couleurs_9):
        print(f"    [{i}] {couleur}")
    print()
