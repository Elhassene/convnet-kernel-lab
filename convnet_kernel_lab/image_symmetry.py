import numpy as np
from .symmetry import compute_symmetry_score

def symmetry_map_from_image(gray: np.ndarray) -> np.ndarray:
    if gray.ndim != 2:
        raise ValueError("symmetry_map_from_image expects a 2D grayscale array")
    H, W = gray.shape
    if H < 3 or W < 3:
        raise ValueError("image too small for 3x3 patches")
    out = np.zeros((H - 2, W - 2), dtype=float)
    for i in range(1, H - 1):
        for j in range(1, W - 1):
            patch = gray[i-1:i+2, j-1:j+2]
            out[i-1, j-1] = compute_symmetry_score(patch)
    return out
