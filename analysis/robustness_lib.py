"""Helpers shared by robustness.py and table4_paired_ci.py."""
import numpy as np
SEED = 42
def decode_preds(X, y, g, k, n_repeats=10, seed=SEED):
    """Same protocol as analysis2.scanner_decoding, with the PCA size as a parameter; returns per-repeat predictions."""
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    preds = []
    for r in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=min(5, len(np.unique(g))), shuffle=True, random_state=seed + r)
        pred = np.empty_like(y)
        for tr, te in cv.split(X, y, g):
            kk = int(min(k, len(tr) - 1, X.shape[1]))
            clf = make_pipeline(StandardScaler(), PCA(n_components=kk, random_state=seed), LogisticRegression(C=1.0, max_iter=5000))
            clf.fit(X[tr], y[tr]); pred[te] = clf.predict(X[te])
        preds.append(pred)
    return np.array(preds)

def bacc(y, p, idx=None):
    if idx is not None: y, p = y[idx], p[idx]
    cls = np.unique(y)
    return float(np.mean([(p[y == c] == c).mean() for c in cls]))

