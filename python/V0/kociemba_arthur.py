import kociemba
def faces_to_cube_string(faces: dict[str, list[list[str]]]) -> str:
    """
    Convertit un dictionnaire de faces en chaîne de 54 caractères
    au format attendu par kociemba.
    
    Format d'entrée:
        faces = {
            'U': [['W','W','W'], ['W','W','W'], ['W','W','W']],  # Up (haut)
            'R': [['R','R','R'], ['R','R','R'], ['R','R','R']],  # Right (droite)
            'F': [['G','G','G'], ['G','G','G'], ['G','G','G']],  # Front (face)
            'D': [['Y','Y','Y'], ['Y','Y','Y'], ['Y','Y','Y']],  # Down (bas)
            'L': [['O','O','O'], ['O','O','O'], ['O','O','O']],  # Left (gauche)
            'B': [['B','B','B'], ['B','B','B'], ['B','B','B']],  # Back (arrière)
        }
        
    Chaque face est une grille 3x3, lue de gauche à droite, de haut en bas.
    
    Couleurs standard:
        W = White (blanc)   -> face U
        Y = Yellow (jaune)  -> face D
        G = Green (vert)    -> face F
        B = Blue (bleu)     -> face B
        R = Red (rouge)     -> face R
        O = Orange          -> face L
    """
    # Mapping couleur -> lettre de face (basé sur les centres standard)
    color_to_face = {
        'W': 'U', 'Y': 'D',
        'G': 'F', 'B': 'B',
        'R': 'R', 'O': 'L'
    }
    
    # Ordre des faces dans la chaîne kociemba: U R F D L B
    face_order = ['U', 'R', 'F', 'D', 'L', 'B']
    
    cube_string = ""
    for face in face_order:
        for row in faces[face]:
            for color in row:
                cube_string += color_to_face[color.upper()]
    
    return cube_string
def solve_rubiks_cube(faces: dict[str, list[list[str]]]) -> str:
    """
    Résout le Rubik's Cube et retourne la séquence de mouvements.
    
    Args:
        faces: Dictionnaire avec les 6 faces (U, R, F, D, L, B),
               chacune étant une liste 3x3 de couleurs.
    
    Returns:
        Solution sous forme de notation standard (ex: "R U R' U'")
    """
    cube_string = faces_to_cube_string(faces)
    solution = kociemba.solve(cube_string)
    return solution
# --- Exemple d'utilisation ---
if __name__ == "__main__":
    # Exemple: cube mélangé
    # Chaque face est une grille 3x3
    # Position des cases:
    #   0 1 2
    #   3 4 5  (4 = centre, ne change jamais)
    #   6 7 8
    
    cube_simple = {
    'U': [['W', 'W', 'W'],
          ['W', 'W', 'W'],
          ['O', 'O', 'O']],

    'R': [['W', 'R', 'R'],
          ['W', 'R', 'R'],
          ['W', 'R', 'R']],

    'F': [['G', 'G', 'G'],
          ['G', 'G', 'G'],
          ['G', 'G', 'G']],

    'D': [['R', 'R', 'R'],
          ['Y', 'Y', 'Y'],
          ['Y', 'Y', 'Y']],

    'L': [['O', 'O', 'Y'],
          ['O', 'O', 'Y'],
          ['O', 'O', 'Y']],

    'B': [['B', 'B', 'B'],
          ['B', 'B', 'B'],
          ['B', 'B', 'B']],
}
    
    solution = solve_rubiks_cube(cube_simple)
    print(f"Solution: {solution}")
    print(f"Nombre de mouvements: {len(solution.split())}")
