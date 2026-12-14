"""perm_tests.py: is scanner decoding above chance? Within-person label permutation test (exploratory, Section 3.8).

Under the null hypothesis the embedding carries no scanner information, so scanner labels can be shuffled among each
person's own scans; this keeps the person x scanner layout of ON-Harmony intact. The observed and permuted scores
use the same folds (Ojala and Garriga, 2010). p = (1 + #null >= observed) / (1 + n_perm).
Usage: python perm_tests.py <results_A dir> <analysis_A dir> [n_perm] [rungs comma-separated]"""
import os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis2 as A


def fixed_fold_bacc(X, y, g, seed=0):
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import balanced_accuracy_score
    cv = StratifiedGroupKFold(n_splits=min(5, len(np.unique(g))), shuffle=True, random_state=seed)
    folds = list(cv.split(X, y, g))
    # PCA + scaling depend only on X, so fit them once per fold and reuse them for every permutation
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    prepped = []
    for tr, te in folds:
        sc = StandardScaler().fit(X[tr])
        k = int(min(32, len(tr) - 1, X.shape[1]))
        pca = PCA(n_components=k, random_state=A.SEED).fit(sc.transform(X[tr]))
        prepped.append((tr, te, pca.transform(sc.transform(X[tr])), pca.transform(sc.transform(X[te]))))

    def score(labels):
        from sklearn.linear_model import LogisticRegression
        pred = np.empty_like(labels)
        for tr, te, Ztr, Zte in prepped:
            pred[te] = LogisticRegression(C=1.0, max_iter=5000).fit(Ztr, labels[tr]).predict(Zte)
        return balanced_accuracy_score(labels, pred)
    return score


def within_person_permutation(y, g, rng):
    y2 = y.copy()
    for s in np.unique(g):
        idx = np.where(g == s)[0]
        y2[idx] = y[rng.permutation(idx)]
    return y2


def main(res_dir, ana_dir, n_perm=100, rungs=("R3_brain", "R4_nyul")):
    meta = pd.read_csv(os.path.join(res_dir, "meta.csv"))
    E, it = A.load_npz_with_items(os.path.join(res_dir, "emb_main.npz"), os.path.join(res_dir, "items_main.csv"), meta)
    encoders = sorted({k.split("|")[0] for k in E.files})
    dmask = ((it.dataset == "onharmony") & it.main.astype(bool)).values
    rows, t0 = [], time.time()
    for rung in rungs:
        for enc in encoders:
            X, m = A.get_X(E, it, enc, rung, mask=dmask)
            if X is None or len(X) < 10:
                continue
            y, g = m.scanner.values, m.subject.values
            score = fixed_fold_bacc(X, y, g)
            obs = score(y)
            rng = np.random.default_rng(A.SEED)
            null = np.array([score(within_person_permutation(y, g, rng)) for _ in range(n_perm)])
            rows.append(dict(rung=rung, encoder=enc, bacc_fixed_folds=obs, null_mean=null.mean(),
                             null_95=np.percentile(null, 95), p_perm=(1 + (null >= obs).sum()) / (1 + n_perm), n_perm=n_perm))
            print(f"{rung} {enc}: {obs:.3f} vs null {null.mean():.3f} (95th {np.percentile(null, 95):.3f}) "
                  f"p={rows[-1]['p_perm']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(ana_dir, "scanner_decoding_permutation.csv"), index=False)


if __name__ == "__main__":
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    r = tuple(sys.argv[4].split(",")) if len(sys.argv) > 4 else ("R3_brain", "R4_nyul")
    main(sys.argv[1], sys.argv[2], n, r)
