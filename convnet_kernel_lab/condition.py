import numpy as np

def kernel_distance(F_in: np.ndarray, F_out: np.ndarray) -> float:
    return float(np.linalg.norm(F_in - F_out, "fro"))

def recondition_kernel(F: np.ndarray, C: float):
    C = max(float(C), 1.0)
    U, s, Vh = np.linalg.svd(F, full_matrices=False)

    if s.size == 0:
        info = {
            "shape": F.shape,
            "rank": 0,
            "fro_norm": 0.0,
            "spectral_norm": 0.0,
            "sigma_min": 0.0,
            "singular_values_before": s.copy(),
            "cond_before": float("inf"),
            "C": float(C),
            "reconditioned": False,
            "modified_count": 0,
            "floor_value": None,
            "singular_values_after": s.copy(),
            "cond_after": float("inf"),
            "changed_indices": [],
            "changes": [],
        }
        return F.copy(), info

    sigma_max = float(s[0])
    sigma_min = float(s[-1])
    cond_before = float("inf") if sigma_min == 0.0 else sigma_max / sigma_min

    info = {
        "shape": F.shape,
        "rank": int(np.linalg.matrix_rank(F)),
        "fro_norm": float(np.linalg.norm(F, "fro")),
        "spectral_norm": sigma_max,
        "sigma_min": sigma_min,
        "singular_values_before": s.copy(),
        "cond_before": cond_before,
        "C": float(C),
    }

    if cond_before <= C or sigma_max == 0.0:
        info.update({
            "reconditioned": False,
            "modified_count": 0,
            "floor_value": None,
            "singular_values_after": s.copy(),
            "cond_after": cond_before,
            "changed_indices": [],
            "changes": [],
        })
        return F.copy(), info

    floor_val = sigma_max / C
    s_new = s.copy()
    n = len(s_new)

    j = n - 1
    while j >= 0 and s_new[j] < floor_val:
        s_new[j] = floor_val
        j -= 1

    for i in range(j + 1, n):
        s_new[i] = 0.5 * (s_new[i - 1] + s_new[i])

    before = s.copy()
    changed_mask = ~np.isclose(s_new, before, rtol=0.0, atol=1e-12)
    changed_idx = np.where(changed_mask)[0].tolist()
    changes = [(int(i), float(before[i]), float(s_new[i])) for i in changed_idx]

    F_rec = (U * s_new) @ Vh
    sigma_min_after = float(s_new[-1])
    cond_after = float("inf") if sigma_min_after == 0.0 else float(s_new[0]) / sigma_min_after

    info.update({
        "reconditioned": True,
        "modified_count": len(changed_idx),
        "floor_value": float(floor_val),
        "singular_values_after": s_new,
        "cond_after": float(cond_after),
        "changed_indices": changed_idx,
        "changes": changes,
    })
    return F_rec, info
