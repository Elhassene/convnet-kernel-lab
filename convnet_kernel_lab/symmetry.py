import numpy as np

def normalize_fro(mat: np.ndarray) -> np.ndarray:
    f = np.linalg.norm(mat, "fro")
    return mat if f == 0 else (mat / f)

def rotate_90(mat):  return np.rot90(mat, k=1)
def rotate_180(mat): return np.rot90(mat, k=2)
def rotate_270(mat): return np.rot90(mat, k=3)
def reflect_vertical(mat):   return np.fliplr(mat)
def reflect_horizontal(mat): return np.flipud(mat)
def reflect_diagonal_tl_br(mat): return mat.T
def reflect_diagonal_tr_bl(mat): return np.fliplr(mat).T

TRANSFORMATIONS = [
    rotate_90, rotate_180, rotate_270,
    reflect_vertical, reflect_horizontal,
    reflect_diagonal_tl_br, reflect_diagonal_tr_bl,
]

def compute_symmetry_score(mat: np.ndarray) -> float:
    nk = normalize_fro(mat)
    d = [np.linalg.norm(tf(nk) - nk, "fro") for tf in TRANSFORMATIONS]
    avg = float(np.mean(d))
    s = 1.0 - 0.5 * avg
    return float(np.clip(s, 0.0, 1.0))
