import numpy as np
from convnet_kernel_lab import compute_symmetry_score, recondition_kernel

def test_symmetry_score_identity():
    mat = np.eye(3)
    s = compute_symmetry_score(mat)
    assert 0.0 <= s <= 1.0

def test_recondition_no_crash():
    mat = np.array([[1.0, 0.0, 0.0],
                    [0.0, 0.1, 0.0],
                    [0.0, 0.0, 0.01]])
    F_rec, info = recondition_kernel(mat, C=10)
    assert F_rec.shape == mat.shape
    assert "cond_after" in info
