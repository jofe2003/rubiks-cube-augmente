#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
MODULE VISION & ACQUISITION — RUBIK'S CUBE 3x3x3 (Prototype Python/OpenCV)
==============================================================================
Projet   : Application AR de résolution de Rubik's Cube — Magic Leap 2
Module   : 1 — Vision & Acquisition
Auteur   : Ingénieur Vision par Ordinateur
École    : École Centrale de Lille
Langage  : Python 3.10+ / OpenCV 4.x / NumPy
Cible    : Ce prototype Python sera transposé en C# (Unity) pour Magic Leap 2

PIPELINE COMPLET :
  Étape 1  → Préparation     : Niveaux de gris + Filtre Gaussien
  Étape 2  → Segmentation    : Détection de contours (algorithme de Canny)
  Étape 3  → Filtrage        : Sélection des quadrilatères valides (facettes)
  Étape 4  → Tri spatial     : Reconstruction analytique de la grille 3×3
               Note technique : findContours ne retourne que les contours dont
               l'arête est un bord topologique unique. Les facettes intérieures
               de la grille partagent leurs bords avec les voisins — Canny ne
               génère qu'une seule chaîne pour une arête commune. On détecte donc
               les 4 à 9 facettes visibles, on calcule leur enveloppe globale, puis
               on la subdivise analytiquement en 9 cellules 3×3 équiréparties.
               Cette approche est plus robuste que de chercher exactement 9 contours.
  Étape 5  → Extraction ROI  : Subdivision de la grille + réduction de 20% par cellule
  Étape 6  → Robustesse HSV  : Calcul de la médiane (immunité aux outliers spéculaires)
  Étape 7  → Classification  : Décision couleur via seuils HSV stricts

Usage    : python3 rubiks_vision_acquisition.py [chemin_image]
Exemple  : python3 rubiks_vision_acquisition.py ma_photo_rubiks.jpg
           python3 rubiks_vision_acquisition.py   ← génère une image de test

Dépendances : pip install opencv-python numpy
==============================================================================
"""

import sys
import os
import cv2
import numpy as np
from collections import Counter


# ==============================================================================
#  PARAMÈTRES GLOBAUX — MODIFIABLES SANS TOUCHER À LA LOGIQUE MÉTIER
# ==============================================================================

# --- Filtre gaussien (Étape 1) ------------------------------------------------
GAUSSIAN_KERNEL_SIZE = (5, 5)
# Taille du noyau : impaire. 5×5 — compromis optimal entre atténuation du bruit
# haute fréquence du capteur CMOS et préservation des transitions nettes des
# joints noirs (ΔI ≈ 120–180 niveaux de gris à 40 cm sur la Magic Leap 2).
GAUSSIAN_SIGMA = 0
# Sigma=0 → OpenCV calcule σ automatiquement : σ ≈ 0.3·((k-1)·0.5-1)+0.8 ≈ 1.1
# Garantit un lissage homogène indépendamment de la résolution de l'image.

# --- Détecteur de Canny (Étape 2) --------------------------------------------
CANNY_THRESHOLD_LOW  = 40
# T₁ (seuil bas) : les joints noirs du Rubik's génèrent ΔI >> 40 → aucun bord manqué.
CANNY_THRESHOLD_HIGH = 140
# T₂ (seuil haut) : ratio T₂/T₁ ≈ 3.5 (recommandation Canny originale : 2–3).
# Les bords faibles (T₁ ≤ G < T₂) ne sont conservés que s'ils sont
# 8-connexes à un pixel de bord fort (G ≥ T₂).
CANNY_APERTURE   = 3
# Taille du noyau Sobel pour le calcul des gradients Gx, Gy.
CANNY_L2_GRADIENT = True
# True → magnitude exacte : |∇I| = √(Gx²+Gy²)
# False → approximation rapide : |∇I| ≈ |Gx|+|Gy|

# --- Filtrage des contours (Étape 3) -----------------------------------------
POLY_APPROX_EPSILON_FACTOR = 0.04
# ε = 4 % du périmètre pour cv2.approxPolyDP (algorithme de Douglas-Peucker).
# Tolère ≈ ±15° de déformation de perspective sans perdre la forme quadrilatérale.
ASPECT_RATIO_MIN = 0.75
ASPECT_RATIO_MAX = 1.25
# Tolérance autour du carré parfait (AR=1.0) pour absorber les déformations de pose.
AREA_RATIO_MIN = 0.003
AREA_RATIO_MAX = 0.12
# Part de la surface totale de l'image qu'une facette individuelle doit occuper.
# 0.3 % minimum → exclut bruit et micro-artefacts Canny.
# 12 % maximum → exclut les grands rectangles de fond ou le cadre entier.

# Nombre MINIMUM de contours valides requis pour estimer la grille.
# On n'exige plus exactement 9 (topologie Canny rend certaines facettes invisibles
# si leurs bords sont partagés — voir note Étape 4 ci-dessus). Avec ≥ 4 contours
# correctement espacés, le calcul de la boîte englobante globale est fiable.
NB_FACETTES_MIN = 4

# --- Réduction du ROI (Étape 5) ----------------------------------------------
ROI_SHRINK_FACTOR = 0.20
# Réduction de 20 % de chaque bord → on ne traite que les 60 % centraux.
# Élimine : joints noirs (~5–10 % de la largeur), ombres de bord, reflets latéraux.

# --- Seuils HSV de classification (Étape 7) ----------------------------------
# Convention OpenCV : H ∈ [0, 179], S ∈ [0, 255], V ∈ [0, 255]
# Chaque entrée : liste de plages (H_min, H_max, S_min, S_max, V_min, V_max)
# Cas ROUGE : plage DISCONTINUE — rouge pur H=0°≡H=360°, deux masques requis.
HSV_SEUILS = {
    # ── BLANC ─────────────────────────────────────────────────────────────────
    # Blancheur = absence de chrominance + haute luminosité. H libre, S≈0, V élevé.
    'BLANC': {
        'plages': [(0, 179, 0, 60, 160, 255)],
        'couleur_bgr': (255, 255, 255),
    },
    # ── JAUNE ─────────────────────────────────────────────────────────────────
    # H≈25–35° → H_OpenCV≈12–18. Saturation élevée, valeur haute.
    'JAUNE': {
        'plages': [(15, 35, 100, 255, 80, 255)],
        'couleur_bgr': (0, 230, 230),  # Jaune en BGR
    },
    # ── ORANGE ────────────────────────────────────────────────────────────────
    # H≈10–20° → H_OpenCV≈5–15. Zone délicate entre rouge (H<10) et jaune (H>20).
    'ORANGE': {
        'plages': [(5, 18, 130, 255, 80, 255)],
        'couleur_bgr': (0, 100, 220),  # Orange en BGR
    },
    # ── ROUGE ─────────────────────────────────────────────────────────────────
    # CAS SPÉCIAL : discontinuité circulaire HSV.
    # Le rouge pur correspond à H=0°≡H=360°. En OpenCV :
    #   Plage basse H ∈ [0,  7]   → rouge "chaud" (tendance orange-rouge)
    #   Plage haute H ∈ [165,179] → rouge "froid" (tendance magenta-rouge)
    # Les deux plages sont testées par OR logique dans classifier_couleur_hsv().
    'ROUGE': {
        'plages': [
            (0,   7,   120, 255, 60, 255),   # Plage basse
            (165, 179, 120, 255, 60, 255),   # Plage haute
        ],
        'couleur_bgr': (20, 20, 200),  # Rouge en BGR
    },
    # ── VERT ──────────────────────────────────────────────────────────────────
    # H≈120–140° → H_OpenCV≈60–70.
    'VERT': {
        'plages': [(45, 90, 60, 255, 40, 255)],
        'couleur_bgr': (0, 180, 40),   # Vert en BGR
    },
    # ── BLEU ──────────────────────────────────────────────────────────────────
    # H≈220–250° → H_OpenCV≈110–125.
    'BLEU': {
        'plages': [(90, 135, 70, 255, 40, 255)],
        'couleur_bgr': (200, 60, 10),  # Bleu en BGR
    },
}

COULEUR_INCONNUE = 'INCONNU'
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
    préservant les transitions basses fréquences (bords de facettes, ~10 px à 40 cm).

    Paramètres :
        image_bgr : Image couleur BGR chargée par cv2.imread

    Retourne :
        (gris, gris_floue) : Image niveaux de gris brute et filtrée
    """
    # Conversion BGR → niveaux de gris (1 canal).
    # Les détecteurs de bords opèrent sur les gradients d'INTENSITÉ, pas de couleur.
    gris = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Lissage gaussien — paramètres calibrés dans les constantes globales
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
    1. Calcul du gradient
       G = √(Gx²+Gy²),  θ = arctan(Gy/Gx)
       via noyaux de Sobel d'ordre (CANNY_APERTURE × CANNY_APERTURE)

    2. Non-Maximum Suppression (NMS)
       Pour chaque pixel, supprime G s'il n'est pas maximum local
       dans la direction θ → contours d'épaisseur 1 pixel (critère de localisation).

    3. Double seuillage par hystérésis
       Fort  : G ≥ T₂   → bord certain
       Faible: T₁≤G<T₂  → bord probable
       Bruit : G<T₁     → rejeté

    4. Propagation de connectivité 8-voisinage
       Un pixel faible est conservé UNIQUEMENT s'il est 8-connexe à un pixel fort.
       → Élimine les fausses détections isolées dues au bruit résiduel.

    Paramètres :
        image_gris_floue : Sortie de preparer_image()

    Retourne :
        carte_bords : Image binaire (0/255) — 255 indique un bord détecté
    """
    carte_bords = cv2.Canny(
        image_gris_floue,
        threshold1  = CANNY_THRESHOLD_LOW,
        threshold2  = CANNY_THRESHOLD_HIGH,
        apertureSize = CANNY_APERTURE,
        L2gradient   = CANNY_L2_GRADIENT
    )
    return carte_bords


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
    facettes adjacentes. cv2.findContours attribue cette arête commune à UN SEUL
    des deux contours. Par conséquent, les facettes dont TOUS les bords sont
    partagés avec des voisins n'ont pas de contour autonome → elles sont
    "invisibles" pour findContours.
    Solution adoptée à l'Étape 4 : calcul de l'enveloppe globale + subdivision.

    Filtrage en cascade (4 étapes) :
    ──────────────────────────────────
    1. approxPolyDP (Douglas-Peucker) : réduit le contour bruité à ses coins essentiels
    2. Nombre de sommets == 4          : ne retient que les quadrilatères
    3. Aspect ratio ∈ [0.75 ; 1.25]   : forme globalement carrée
    4. Aire relative ∈ [0.3% ; 12%]   : taille cohérente avec une facette

    Paramètres :
        image_canny   : Carte des bords (sortie Étape 2)
        surface_image : Largeur × Hauteur en pixels

    Retourne :
        facettes_valides : Liste de contours approchés (array 4×1×2 chacun)
    """
    # RETR_LIST : récupère tous les contours sans hiérarchie parent/enfant,
    # ce qui maximise le nombre de candidats détectés y compris les contours
    # internes (arête intérieure d'une même bordure de facette).
    # CHAIN_APPROX_SIMPLE : compresse les segments droits pour économiser la mémoire.
    contours_bruts, _ = cv2.findContours(
        image_canny,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    facettes_valides = []

    for contour in contours_bruts:

        # ── Filtre 1 : Approximation polygonale (Douglas-Peucker) ─────────────
        # ε proportionnel au périmètre → invariant d'échelle.
        perimetre  = cv2.arcLength(contour, closed=True)
        epsilon    = POLY_APPROX_EPSILON_FACTOR * perimetre
        approx     = cv2.approxPolyDP(contour, epsilon, closed=True)

        # ── Filtre 2 : Quadrilatère strict ─────────────────────────────────────
        if len(approx) != 4:
            continue

        # ── Filtre 3 : Aspect ratio proche d'un carré ──────────────────────────
        x, y, w, h = cv2.boundingRect(approx)
        if h == 0:
            continue
        aspect_ratio = float(w) / float(h)
        if not (ASPECT_RATIO_MIN <= aspect_ratio <= ASPECT_RATIO_MAX):
            continue

        # ── Filtre 4 : Aire relative cohérente ─────────────────────────────────
        aire   = cv2.contourArea(approx)
        ratio  = aire / surface_image
        if not (AREA_RATIO_MIN <= ratio <= AREA_RATIO_MAX):
            continue

        facettes_valides.append(approx)

    # Dédoublonnage par centroïde : deux contours quasi-identiques (bordure interne
    # et externe d'un même bord noir) donnent deux quads avec centroïdes proches.
    # On garde le plus grand (aire maximale = contour externe, plus précis).
    DIST_DEDUP = 25  # pixels — distance max pour considérer deux centroïdes identiques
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

def reconstruire_grille(
        facettes: list,
        image_bgr: np.ndarray
) -> tuple:
    """
    Calcule l'enveloppe globale des facettes détectées et la subdivise en 9 cellules.

    Stratégie de reconstruction (deux phases) :
    ─────────────────────────────────────────────
    Phase A — Enveloppe globale :
        On fusionne tous les points des contours valides dans un seul tableau NumPy.
        cv2.boundingRect sur ce tableau donne le rectangle englobant de la grille entière.
        Cette enveloppe est robuste même avec seulement 4–6 facettes détectées sur 9
        (les facettes manquantes partagent leurs bords avec des voisins, cf. note Étape 3).

    Phase B — Subdivision analytique :
        La grille est divisée en 3×3 = 9 cellules équiréparties.
        Le centroïde de chaque cellule sera utilisé pour l'extraction du ROI.
        Cette approche suppose une perspective quasi-frontale (cube tenu de face),
        condition réaliste pour un scan guidé par l'IHM (Module 4).

    Validation :
        On vérifie que la boîte englobante est suffisamment grande
        (évite de valider un faux positif sur un objet de fond).

    Paramètres :
        facettes  : Liste de contours validés (≥ NB_FACETTES_MIN requis)
        image_bgr : Image source (pour récupérer les dimensions)

    Retourne :
        (succes, grille_bbox, message_erreur)
        grille_bbox = (gx, gy, gw, gh) — rectangle de la grille globale
    """
    nb = len(facettes)

    if nb < NB_FACETTES_MIN:
        msg = (
            f"[ERREUR ÉTAPE 4] Seulement {nb} contour(s) valide(s) trouvé(s) "
            f"(minimum requis : {NB_FACETTES_MIN}).\n"
            f"  → Causes possibles :\n"
            f"     - Éclairage insuffisant ou surexposition (reflets)\n"
            f"     - Cube trop loin ou trop incliné (>30°)\n"
            f"     - Paramètres CANNY_THRESHOLD_* ou AREA_RATIO_* à recalibrer\n"
            f"  → ACTION : Ajustez les paramètres ou repositionnez le cube."
        )
        return False, None, msg

    # ── Phase A : Fusion de tous les points de contours ───────────────────────
    # np.vstack empile les arrays en ignorant la dimension intermédiaire (Nx1x2 → N×2)
    tous_les_points = np.vstack([c.reshape(-1, 2) for c in facettes])
    gx, gy, gw, gh = cv2.boundingRect(tous_les_points)

    # ── Validation de taille minimale ─────────────────────────────────────────
    h_img, w_img = image_bgr.shape[:2]
    surface_grille = gw * gh
    ratio_grille   = surface_grille / (w_img * h_img)

    if ratio_grille < 0.05:
        msg = (
            f"[ERREUR ÉTAPE 4] Grille détectée trop petite "
            f"({gw}×{gh} px, ratio={ratio_grille:.3f} < 0.05).\n"
            f"  → Rapprochez le cube de la caméra."
        )
        return False, None, msg

    # ── Phase B : La subdivision 3×3 sera effectuée à l'Étape 5 ──────────────
    return True, (gx, gy, gw, gh), ""


# ==============================================================================
#  ÉTAPES 5 & 6 : EXTRACTION DU ROI + MÉDIANE HSV
# ==============================================================================

def extraire_valeur_hsv_mediane(
        image_bgr: np.ndarray,
        grille_bbox: tuple,
        ligne: int,
        col: int
) -> tuple:
    """
    Extrait la valeur médiane H, S, V sur le ROI central d'une cellule de la grille.

    Étape 5 — Subdivision et réduction du ROI :
    ─────────────────────────────────────────────
    La grille (gx, gy, gw, gh) est divisée en 3 colonnes × 3 lignes.
    Pour la cellule (ligne, col), le ROI réduit vaut :
        x1 = gx + col  × (gw/3) + shrink_x
        x2 = gx + (col+1) × (gw/3) - shrink_x   avec shrink_x = (gw/3)·(factor/2)
    On n'opère que sur les 60 % centraux (40 % retirés au total, 20 % par bord) :
      - Élimine les joints noirs (≈ 5–10 % de la largeur d'une cellule)
      - Élimine les ombres de bord et reflets latéraux

    Étape 6 — Pourquoi la MÉDIANE et pas la MOYENNE ?
    ────────────────────────────────────────────────────
    Un reflet spéculaire sur plastique brillant crée un cluster de pixels
    (H=quelconque, S≈0, V≈255). Ce sont des OUTLIERS statistiques dans
    la distribution HSV de la facette.

    Propriété clé — Point de rupture (Breakdown Point) :
      - Moyenne  : BP = 0 % → un seul outlier peut la déplacer arbitrairement
      - Médiane  : BP = 50 % → il faut corrompre > 50 % des pixels pour la biaiser

    En pratique, les reflets couvrent ≤ 30 % d'une facette → médiane immunisée.

    Exemple numérique :
      100 pixels bleus (H=112) + 10 pixels reflet blanc (H=85)
      → Moyenne(H) ≈ 104.5  (biaisée, risque de confusion vert/bleu)
      → Médiane(H) = 112     (valeur de population majoritaire, correct)

    Paramètres :
        image_bgr    : Image source couleur BGR
        grille_bbox  : (gx, gy, gw, gh) de la grille complète
        ligne, col   : Indices 0–2 de la cellule dans la grille 3×3

    Retourne :
        (h_med, s_med, v_med) : Triplet médian (float, plages OpenCV)
    """
    gx, gy, gw, gh = grille_bbox
    h_img, w_img   = image_bgr.shape[:2]

    # ── Calcul des coordonnées de la cellule ──────────────────────────────────
    cell_w = gw / 3.0
    cell_h = gh / 3.0

    # Marges de réduction (ROI_SHRINK_FACTOR de chaque bord)
    shrink_x = cell_w * (ROI_SHRINK_FACTOR / 2.0)
    shrink_y = cell_h * (ROI_SHRINK_FACTOR / 2.0)

    x1 = int(gx + col      * cell_w + shrink_x)
    y1 = int(gy + ligne     * cell_h + shrink_y)
    x2 = int(gx + (col + 1)* cell_w - shrink_x)
    y2 = int(gy + (ligne+1) * cell_h - shrink_y)

    # Clipping aux bords de l'image (robustesse pour les cubes en bordure de cadre)
    x1 = max(0, min(x1, w_img - 1))
    y1 = max(0, min(y1, h_img - 1))
    x2 = max(x1 + 1, min(x2, w_img))
    y2 = max(y1 + 1, min(y2, h_img))

    # ── Extraction et conversion BGR → HSV ────────────────────────────────────
    roi_bgr = image_bgr[y1:y2, x1:x2]
    roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)

    # ── Calcul de la médiane par canal ────────────────────────────────────────
    # reshape(-1, 3) : aplatit (H×W×3) → (N×3), chaque ligne = [h, s, v]
    # np.median(axis=0) : médiane colonne par colonne → [med_H, med_S, med_V]
    pixels_hsv = roi_hsv.reshape(-1, 3).astype(np.float32)
    mediane    = np.median(pixels_hsv, axis=0)

    return float(mediane[0]), float(mediane[1]), float(mediane[2])


def calculer_roi_coords(grille_bbox: tuple, ligne: int, col: int) -> tuple:
    """
    Retourne les coordonnées (x1, y1, x2, y2) du ROI réduit pour une cellule.
    Utilisé pour le dessin des annotations dans l'image de debug.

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
    appartient à au moins une des plages de cette couleur.

    Ordre de test :
        BLANC est évalué en premier — sa condition (S faible) est la plus
        discriminante et évite des confusions avec des gris légèrement teintés.
        Ensuite : JAUNE → ORANGE → ROUGE → VERT → BLEU.
        Le premier match retourne immédiatement le résultat.

    Cas particulier ROUGE :
        Deux plages OR-ionnées couvrent la discontinuité circulaire de la teinte
        rouge dans HSV : H ∈ [0,7] ∪ [165,179] en convention OpenCV.
        Les deux plages sont testées séquentiellement dans la boucle.

    Paramètres :
        h, s, v : Médianes H, S, V (float, plages OpenCV)

    Retourne :
        Nom de la couleur classifiée (str parmi les clés de HSV_SEUILS)
        ou COULEUR_INCONNUE si aucune plage ne matche.
    """
    for nom_couleur, definition in HSV_SEUILS.items():
        for (h_min, h_max, s_min, s_max, v_min, v_max) in definition['plages']:
            if (h_min <= h <= h_max and
                    s_min <= s <= s_max and
                    v_min <= v <= v_max):
                return nom_couleur

    # Aucune plage ne matche → valeur ambiguë (reflet extrême, bord de facette, etc.)
    return COULEUR_INCONNUE


# ==============================================================================
#  ASSEMBLAGE : ANALYSE COMPLÈTE D'UNE FACE
# ==============================================================================

def analyser_face_rubiks(image_bgr: np.ndarray) -> tuple:
    """
    Orchestre le pipeline complet (Étapes 1→7) sur une image de face de Rubik's Cube.

    C'est le point d'entrée unique du Module 1 vers les autres modules :
        Module 1 (ce fichier)   → retourne liste de 9 couleurs classifiées
        Module 2 (Tracking 3D)  → reçoit pose du cube (solvePnP) en parallèle
        Module 3 (Kociemba)     → reçoit la string de 54 couleurs (6 appels)
        Module 4 (IHM AR)       → utilise les couleurs pour les overlays

    Paramètres :
        image_bgr : Image couleur BGR (lue par cv2.imread)

    Retourne :
        (succes, couleurs_9, image_annotee, message_erreur)
        couleurs_9   : Liste de 9 strings couleur dans l'ordre grille [ligne×col]
        image_annotee: Copie annotée avec contours, labels et ROI dessinés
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

    # Dessin debug des contours détectés (vert)
    for contour in facettes:
        cv2.drawContours(image_annotee, [contour], -1, (0, 200, 60), 2)

    # ─────────────────────────────────────────────────────────────────────────
    #  ÉTAPE 4 : Reconstruction de la grille
    # ─────────────────────────────────────────────────────────────────────────
    print("[ÉTAPE 4] Reconstruction analytique de la grille 3×3...")
    succes_grille, grille_bbox, erreur_grille = reconstruire_grille(facettes, image_bgr)

    if not succes_grille:
        # Affichage debug : contours rejetés en rouge
        for contour in facettes:
            cv2.drawContours(image_annotee, [contour], -1, (0, 0, 200), 2)
        cv2.putText(
            image_annotee,
            f"ERREUR: {len(facettes)} contours valides (min {NB_FACETTES_MIN})",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 200), 2, cv2.LINE_AA
        )
        return False, [], image_annotee, erreur_grille

    gx, gy, gw, gh = grille_bbox
    print(f"          Grille détectée : origine=({gx},{gy}), taille={gw}×{gh} px")

    # Dessin du rectangle de la grille globale (cyan)
    cv2.rectangle(image_annotee, (gx, gy), (gx + gw, gy + gh), (255, 180, 0), 2)

    # ─────────────────────────────────────────────────────────────────────────
    #  ÉTAPES 5, 6, 7 : ROI → Médiane HSV → Classification pour chaque cellule
    # ─────────────────────────────────────────────────────────────────────────
    print("[ÉTAPES 5-7] Extraction ROI, médiane HSV, classification...")
    couleurs_classifiees = []

    for ligne in range(3):
        for col in range(3):
            index_facette = ligne * 3 + col

            # ── Étapes 5 & 6 : Médiane HSV sur ROI réduit ──────────────────
            h_med, s_med, v_med = extraire_valeur_hsv_mediane(
                image_bgr, grille_bbox, ligne, col
            )

            # ── Étape 7 : Classification ─────────────────────────────────────
            couleur = classifier_couleur_hsv(h_med, s_med, v_med)
            couleurs_classifiees.append(couleur)

            # ── Récupération des métadonnées d'affichage ─────────────────────
            couleur_bgr = HSV_SEUILS.get(couleur, {}).get(
                'couleur_bgr', COULEUR_INCONNUE_BGR
            )

            # ── Dessin du ROI réduit (rectangle tirets) ──────────────────────
            rx1, ry1, rx2, ry2 = calculer_roi_coords(grille_bbox, ligne, col)
            cv2.rectangle(image_annotee, (rx1, ry1), (rx2, ry2), couleur_bgr, 1)

            # ── Centroïde de la cellule pour positionner le label ─────────────
            cx = int(gx + (col  + 0.5) * (gw / 3.0))
            cy = int(gy + (ligne + 0.5) * (gh / 3.0))

            # ── Label : numéro + couleur ─────────────────────────────────────
            label  = f"#{index_facette + 1} {couleur}"
            scale  = max(0.35, min(0.55, w_img / 900))
            epais  = 1 if w_img < 600 else 2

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
                cv2.FILLED
            )
            cv2.putText(
                image_annotee, label,
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, scale,
                couleur_bgr, epais, cv2.LINE_AA
            )

            print(f"          Facette #{index_facette + 1:02d} ({ligne},{col}) → "
                  f"HSV=({h_med:5.1f}, {s_med:5.1f}, {v_med:5.1f}) → {couleur}")

    return True, couleurs_classifiees, image_annotee, ""


# ==============================================================================
#  VALIDATION COMBINATOIRE PARTIELLE
# ==============================================================================

def valider_etat_partiel(couleurs_9: list) -> tuple:
    """
    Vérifie la cohérence combinatoire des 9 facettes d'une face.

    Règles vérifiées (sur 1 face) :
        1. Aucune couleur INCONNU dans les 9 facettes
        2. Aucune couleur ne dépasse 9 occurrences

    Note : la validation complète (9 × 6 couleurs = 54 facettes équiréparties)
    est réalisée par le Module 3 (Kociemba) après le scan des 6 faces.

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

    C = 10  # Largeur de cellule en caractères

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


# ==============================================================================
#  CHARGEMENT SÉCURISÉ DE L'IMAGE
# ==============================================================================

def charger_image(chemin_fichier: str) -> np.ndarray:
    """
    Charge une image depuis le disque avec gestion complète des erreurs.

    Gestion des cas d'échec :
        - Fichier inexistant     → os.path.exists() → erreur explicite
        - Fichier non-image / corrompu → cv2.imread retourne None → détecté
        - Image RGBA (PNG 4 canaux) → cv2.IMREAD_COLOR retire le canal alpha

    Paramètres :
        chemin_fichier : Chemin relatif ou absolu (str)

    Retourne :
        image_bgr : Tableau NumPy (H×W×3 uint8, format BGR)

    Lève :
        SystemExit(1) si le chargement échoue
    """
    if not os.path.exists(chemin_fichier):
        print(f"[ERREUR FATALE] Fichier introuvable : '{chemin_fichier}'",
              file=sys.stderr)
        sys.exit(1)

    if not os.path.isfile(chemin_fichier):
        print(f"[ERREUR FATALE] '{chemin_fichier}' n'est pas un fichier régulier.",
              file=sys.stderr)
        sys.exit(1)

    image_bgr = cv2.imread(chemin_fichier, cv2.IMREAD_COLOR)

    if image_bgr is None:
        print(f"[ERREUR FATALE] Impossible de décoder l'image : '{chemin_fichier}'",
              file=sys.stderr)
        print("  Vérifiez : format supporté (JPEG/PNG/BMP/TIFF), "
              "fichier non corrompu, permissions de lecture.",
              file=sys.stderr)
        sys.exit(1)

    h, w = image_bgr.shape[:2]
    print(f"[OK] Image chargée : '{chemin_fichier}' — {w}×{h} px "
          f"({image_bgr.shape[2]} canaux)")

    return image_bgr


# ==============================================================================
#  GÉNÉRATION D'UNE IMAGE DE TEST SYNTHÉTIQUE
# ==============================================================================

def generer_image_test_synthetique() -> str:
    """
    Génère une image synthétique réaliste d'une face de Rubik's Cube mélangée.

    Caractéristiques de l'image générée :
        - Fond gris foncé (simule un arrière-plan neutre)
        - 9 facettes aux 6 couleurs officielles du Rubik's Cube
        - Bruit gaussien sur chaque facette (σ=8, simule le grain du capteur)
        - Reflet spéculaire central sur chaque facette (spot blanc ~10 % de la surface)
          → valide la robustesse de la médiane HSV contre les outliers

    Disposition de la face générée :
        ROUGE  | BLANC  | VERT
        JAUNE  | BLEU   | ORANGE
        VERT   | ROUGE  | BLANC

    Retourne :
        chemin_sortie : Chemin vers l'image sauvegardée (str)
    """
    IMG_SIZE    = 480
    MARGE       = 60
    TAILLE_CELL = 96
    GAP         = 12

    image = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    image[:] = (45, 45, 45)

    # Correspondance couleur → BGR (convention OpenCV, pas RGB)
    couleurs_bgr = {
        'BLANC':  np.array([255, 255, 255], dtype=np.int16),
        'JAUNE':  np.array([  0, 230, 230], dtype=np.int16),
        'ORANGE': np.array([  0, 100, 220], dtype=np.int16),
        'ROUGE':  np.array([ 20,  20, 200], dtype=np.int16),
        'VERT':   np.array([  0, 180,  40], dtype=np.int16),
        'BLEU':   np.array([200,  60,  10], dtype=np.int16),
    }

    disposition = [
        'ROUGE', 'BLANC', 'VERT',
        'JAUNE', 'BLEU',  'ORANGE',
        'VERT',  'ROUGE', 'BLANC',
    ]

    np.random.seed(42)  # Seed fixe → résultats reproductibles pour les tests

    for idx, nom_couleur in enumerate(disposition):
        ligne = idx // 3
        col   = idx % 3
        x1    = MARGE + col   * (TAILLE_CELL + GAP)
        y1    = MARGE + ligne * (TAILLE_CELL + GAP)
        x2    = x1 + TAILLE_CELL
        y2    = y1 + TAILLE_CELL

        # ── Remplissage couleur de base ────────────────────────────────────────
        image[y1:y2, x1:x2] = np.clip(couleurs_bgr[nom_couleur], 0, 255).astype(np.uint8)

        # ── Bruit gaussien (simulation texture plastique) ──────────────────────
        bruit   = np.random.normal(0, 8, (TAILLE_CELL, TAILLE_CELL, 3))
        region  = image[y1:y2, x1:x2].astype(np.float32) + bruit
        image[y1:y2, x1:x2] = np.clip(region, 0, 255).astype(np.uint8)

        # ── Reflet spéculaire central (test médiane vs moyenne) ────────────────
        # Placé dans les 50% centraux de la cellule pour ne pas toucher les bords
        # et éviter de fusionner avec les contours Canny de la grille.
        margin_spot = TAILLE_CELL // 4   # 24 px de marge par rapport au bord
        spot_cx = np.random.randint(x1 + margin_spot, x2 - margin_spot)
        spot_cy = np.random.randint(y1 + margin_spot, y2 - margin_spot)
        spot_r  = TAILLE_CELL // 12      # Rayon ≈ 8 px ≈ 8% de la largeur de cellule
        cv2.circle(image, (spot_cx, spot_cy), spot_r, (235, 245, 245), -1)

    chemin_sortie = "rubiks_image_test_synthetique.jpg"
    cv2.imwrite(chemin_sortie, image)

    print(f"[OK] Image de test synthétique générée : '{chemin_sortie}' "
          f"({IMG_SIZE}×{IMG_SIZE} px)")
    print("     Disposition : ROUGE|BLANC|VERT / JAUNE|BLEU|ORANGE / VERT|ROUGE|BLANC")

    return chemin_sortie


# ==============================================================================
#  POINT D'ENTRÉE PRINCIPAL
# ==============================================================================

def main() -> None:
    """
    Fonction principale : orchestration complète du pipeline Vision & Acquisition.

    Usage   : python3 rubiks_vision_acquisition.py [chemin_image]
    Si aucun argument n'est fourni, une image de test synthétique est générée
    automatiquement pour permettre la validation du pipeline hors caméra.

    Code de sortie :
        0 → Succès : 9 facettes détectées et classifiées
        1 → Erreur de chargement d'image (fichier manquant ou corrompu)
        2 → Erreur de traitement (moins de NB_FACETTES_MIN contours détectés)
    """
    print("=" * 58)
    print("  MODULE VISION & ACQUISITION — RUBIK'S CUBE AR")
    print("  Prototype Python/OpenCV — École Centrale de Lille")
    print("=" * 58)

    """
    # ── Parsing des arguments CLI ──────────────────────────────────────────────
    if len(sys.argv) < 2:
        print("\n[INFO] Aucun argument. Génération d'une image de test synthétique.")
        print("       Usage : python3 rubiks_vision_acquisition.py <chemin_image>\n")
        chemin_image = generer_image_test_synthetique()
    else:
        chemin_image = sys.argv[1]
    """

    for i in ("B", "D", "F", "L", "R", "U"):

        face = "face_" + i + ".png"

        # ── Chargement sécurisé ────────────────────────────────────────────────────
        image_bgr = charger_image(face)

        # ── Exécution du pipeline ──────────────────────────────────────────────────
        print("\n[DÉBUT PIPELINE]")
        succes, couleurs_9, image_annotee, message_erreur = analyser_face_rubiks(image_bgr)

        # ── Traitement du résultat ─────────────────────────────────────────────────
        if not succes:
            print(f"\n{message_erreur}")
            nom_debug = "debug_vision_erreur.png"
            cv2.imwrite(nom_debug, image_annotee)
            print(f"[DEBUG] Image de diagnostic sauvegardée : '{nom_debug}'")
            # Tentative d'affichage (échoue silencieusement si pas de display)
            try:
                cv2.imshow("DEBUG — Vision & Acquisition (Erreur)", image_annotee)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            except Exception:
                pass
            sys.exit(2)

        # ── Affichage console ──────────────────────────────────────────────────────
        afficher_matrice_console(couleurs_9)

        # ── Validation combinatoire ────────────────────────────────────────────────
        valide, msg_valid = valider_etat_partiel(couleurs_9)
        if valide:
            print("[VALIDATION] Répartition des couleurs cohérente.")
        else:
            print(f"[ATTENTION] {msg_valid}")
            print("  → Rescan recommandé avant envoi au moteur Kociemba.")

        # ── Sauvegarde de l'image annotée ─────────────────────────────────────────
        nom_sortie = "rubiks_resultat_annote.png"
        cv2.imwrite(nom_sortie, image_annotee)
        print(f"\n[SAUVEGARDÉ] Image annotée : '{nom_sortie}'")

        # ── Affichage fenêtre OpenCV ───────────────────────────────────────────────
        # Redimensionnement adaptatif si l'image est très grande
        h_orig, w_orig = image_annotee.shape[:2]
        FENETRE_MAX    = 900
        facteur        = min(1.0, FENETRE_MAX / max(h_orig, w_orig))
        if facteur < 1.0:
            image_affichage = cv2.resize(
                image_annotee,
                (int(w_orig * facteur), int(h_orig * facteur)),
                interpolation=cv2.INTER_AREA
            )
        else:
            image_affichage = image_annotee

        try:
            cv2.imshow("Module Vision & Acquisition — Rubik's Cube AR", image_affichage)
            print("[AFFICHAGE] Appuyez sur une touche dans la fenêtre pour quitter.")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except Exception:
            print("[INFO] Pas d'interface graphique disponible — résultat sauvegardé uniquement.")

        print("[FIN] Pipeline terminé avec succès.")


# ==============================================================================
#  BLOC D'EXÉCUTION
# ==============================================================================

if __name__ == '__main__':
    main()
