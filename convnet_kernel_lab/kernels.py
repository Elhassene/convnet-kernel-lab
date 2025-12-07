import numpy as np
import pandas as pd
from io import StringIO

def kernels_to_matrices(K: np.ndarray):
    if K.ndim != 4:
        return None, None, None
    if K.shape[0] <= 11 and K.shape[1] <= 11:
        h, w, in_ch, out_ch = K.shape
        mats = np.transpose(K, (2, 3, 0, 1))
    else:
        out_ch, in_ch, h, w = K.shape
        mats = np.transpose(K, (1, 0, 2, 3))
    mats = mats.reshape(-1, h, w)
    return mats, h, w

def parse_flattened_csv(csv_bytes: bytes):
    df = pd.read_csv(StringIO(csv_bytes.decode("utf-8")), header=None)
    n2 = df.shape[1]
    n = int(np.sqrt(n2))
    if n * n != n2:
        return None, None
    mats = df.values.reshape(-1, n, n)
    return mats, n
