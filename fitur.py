import numpy as np
FITUR = ['sapi_per_rt','kambing_per_rt','domba_per_rt','ayam_kampung_per_rt','broiler_per_rt','pct_diversifikasi','pct_penyuluhan']
LOG = ['domba_per_rt','broiler_per_rt','pct_diversifikasi','pct_penyuluhan']   # sama dengan Tahap 4.3
def log_kolom(X):
    X = X.copy()
    for c in LOG: X[c] = np.log1p(X[c])
    return X
