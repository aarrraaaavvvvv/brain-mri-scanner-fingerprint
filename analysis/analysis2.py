"""
analysis2.py: offline statistics for the v2 scanner-fingerprint study (runs on the saved embeddings only).

Measures per (encoder, stage):
  A  scanner decoding with people held out (linear probe; per-person accuracy for paired tests)
  A' the same with non-linear probes (kNN, RBF-SVM, MLP)
  B  cross-scanner identification (per query and per person)
  C  scanner-swap index (people with rescans) with bootstrap CI
  D  unique variance of person and scanner
  ICC(2,1) per embedding dimension (median), for comparison with Navarro-Gonzalez et al. (2026)
plus embedding-level ComBat / INLP (cross-fitted, leave-one-person-out), perturbation calibration,
brain-age head stability, the travelling-cohort replication and IXI held-out-hospital probes.
"""
import numpy as np
import pandas as pd
from scipy import stats

SEED = 42
N_BOOT = 2000


# ------------------------------------------------------------------------------------------------
# basic helpers
# ------------------------------------------------------------------------------------------------
def zscore(X):
    X = np.asarray(X, dtype=np.float64)
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-12] = 1.0
    return (X - mu) / sd


def cosine_sim(X):
    Z = zscore(X)
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    return Z @ Z.T


def boot_ci(per_person_values, n=N_BOOT, seed=SEED, stat=np.mean):
    v = np.asarray(per_person_values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = [stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


# ------------------------------------------------------------------------------------------------
# A. scanner decoding (people held out), linear and non-linear probes
# ------------------------------------------------------------------------------------------------
def make_probe(kind, n_train, dim, seed=SEED):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    from sklearn.neural_network import MLPClassifier
    k = int(min(32, n_train - 1, dim))
    if kind == "linear":
        head = LogisticRegression(C=1.0, max_iter=5000)
    elif kind == "knn":
        head = KNeighborsClassifier(n_neighbors=int(max(1, min(5, n_train))), metric="cosine")
    elif kind == "svm_rbf":
        head = SVC(C=1.0, kernel="rbf", gamma="scale")
    elif kind == "mlp":
        head = MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-2, max_iter=2000, early_stopping=False,
                             random_state=seed)
    else:
        raise ValueError(kind)
    return make_pipeline(StandardScaler(), PCA(n_components=k, random_state=seed), head)


def scanner_decoding(X, scanner, subject, kind="linear", n_repeats=10, seed=SEED, return_per_person=False):
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import balanced_accuracy_score
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(scanner)
    g = np.asarray(subject)
    scores, per_person = [], []
    n_splits = min(5, len(np.unique(g)))
    for r in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        pred = np.empty_like(y)
        for tr, te in cv.split(X, y, g):
            clf = make_probe(kind, len(tr), X.shape[1], seed)
            clf.fit(X[tr], y[tr])
            pred[te] = clf.predict(X[te])
        scores.append(balanced_accuracy_score(y, pred))
        per_person.append(pd.Series(pred == y).groupby(g).mean())
    out = (float(np.mean(scores)), float(np.std(scores)))
    if return_per_person:
        return out + (pd.concat(per_person, axis=1).mean(1),)
    return out


# ------------------------------------------------------------------------------------------------
# B. cross-scanner identification, C. swap index, D. variance partition, ICC
# ------------------------------------------------------------------------------------------------
def identification(X, subject, scanner):
    """Per query: is the nearest scan from another scanner the same person? Exact chance per query."""
    S = cosine_sim(X)
    subject, scanner = np.asarray(subject), np.asarray(scanner)
    rows = []
    for i in range(len(S)):
        ok = scanner != scanner[i]
        cand = np.where(ok)[0]
        j = cand[np.argmax(S[i, cand])]
        n_same = int((subject[cand] == subject[i]).sum())
        rows.append(dict(i=i, subject=subject[i], scanner=scanner[i], hit=bool(subject[j] == subject[i]),
                         chance=n_same / len(cand)))
    return pd.DataFrame(rows)


def distance_table(X, subject, scanner, is_repeat):
    """Mean cosine distances per person: rescans (same scanner), swaps (other scanners), other people."""
    D = 1.0 - cosine_sim(X)
    subject, scanner = np.asarray(subject), np.asarray(scanner)
    rows = []
    for s in np.unique(subject):
        me = np.where(subject == s)[0]
        others = np.where(subject != s)[0]
        resc, swap = [], []
        for a in me:
            for b in me:
                if a < b:
                    (resc if scanner[a] == scanner[b] else swap).append(D[a, b])
        rows.append(dict(subject=s, d_rescan=np.mean(resc) if resc else np.nan, d_swap=np.mean(swap) if swap else np.nan,
                         d_other=D[np.ix_(me, others)].mean()))
    return pd.DataFrame(rows)


def swap_index(dt):
    per = dt.dropna(subset=["d_rescan"]).copy()
    if per.empty:
        return np.nan, per
    ssi = (per.d_swap.mean() - per.d_rescan.mean()) / (per.d_other.mean() - per.d_rescan.mean())
    per["ssi_person"] = (per.d_swap - per.d_rescan) / (per.d_other - per.d_rescan)
    return float(ssi), per


def boot_swap_index(per, n=N_BOOT, seed=SEED):
    if len(per) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        b = per.iloc[rng.integers(0, len(per), len(per))]
        v.append((b.d_swap.mean() - b.d_rescan.mean()) / (b.d_other.mean() - b.d_rescan.mean()))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def variance_partition(X, subject, scanner):
    Z = zscore(X)
    P = pd.get_dummies(pd.Series(subject)).values.astype(float)
    S = pd.get_dummies(pd.Series(scanner)).values.astype(float)

    def r2(D):
        D = np.column_stack([np.ones(len(Z)), D])
        beta, *_ = np.linalg.lstsq(D, Z, rcond=None)
        res = Z - D @ beta
        return 1.0 - (res ** 2).sum() / (Z ** 2).sum()
    full, p_only, s_only = r2(np.column_stack([P, S])), r2(P), r2(S)
    return dict(unique_person=full - s_only, unique_scanner=full - p_only, r2_full=full)


def icc21_median(X, subject, scanner):
    """ICC(2,1) per dimension on the complete person x scanner table (main set), median over dimensions.
    ON-Harmony is incomplete (6 of 8 scanners per person), so the two-way ANOVA uses the people x scanners
    cells that exist; with missing cells we use the mixed-model-free approximation from mean squares."""
    df = pd.DataFrame(np.asarray(X, dtype=float))
    df["subject"], df["scanner"] = np.asarray(subject), np.asarray(scanner)
    iccs = []
    for c in range(np.asarray(X).shape[1]):
        t = df.pivot_table(index="subject", columns="scanner", values=c, aggfunc="mean")
        Y = t.values
        n, k = Y.shape
        mask = np.isfinite(Y)
        if mask.sum() < 4:
            continue
        grand = np.nanmean(Y)
        row_m = np.nanmean(Y, axis=1, keepdims=True)
        col_m = np.nanmean(Y, axis=0, keepdims=True)
        k_eff = mask.sum(1).mean()
        n_eff = mask.sum(0).mean()
        msr = k_eff * np.nansum((row_m - grand) ** 2) / (n - 1)
        msc = n_eff * np.nansum((col_m - grand) ** 2) / (k - 1)
        resid = Y - row_m - col_m + grand
        dfe = mask.sum() - n - k + 1
        mse = np.nansum(resid[mask] ** 2) / max(dfe, 1)
        den = msr + (k_eff - 1) * mse + k_eff * (msc - mse) / n
        if not np.isfinite(den) or abs(den) < 1e-12:
            continue   # a constant dimension (e.g. a dead ReLU unit) has no defined ICC
        iccs.append((msr - mse) / den)
    return float(np.nanmedian(iccs)) if iccs else np.nan


# ------------------------------------------------------------------------------------------------
# embedding-level harmonisation, cross-fitted so that a person's own scans never inform their correction
# ------------------------------------------------------------------------------------------------
def combat_fit(X, batch, eb=True):
    """Parametric empirical-Bayes ComBat (Johnson et al., 2007) without covariates. Returns parameters."""
    X = np.asarray(X, dtype=np.float64)
    batches = np.unique(batch)
    grand = X.mean(0)
    pooled_sd = X.std(0)
    pooled_sd[pooled_sd < 1e-12] = 1.0
    Z = (X - grand) / pooled_sd
    gam, dl = {}, {}
    for b in batches:
        Zb = Z[batch == b]
        gam[b] = Zb.mean(0)
        dl[b] = np.maximum(Zb.var(0, ddof=1), 1e-6) if len(Zb) > 1 else np.ones(Z.shape[1])
    eb = eb and len(batches) > 1 and all((batch == b).sum() > 2 for b in batches)
    if eb:
        G = np.array([gam[b] for b in batches])
        D = np.array([dl[b] for b in batches])
        gbar, t2 = G.mean(1), np.maximum(G.var(1, ddof=1), 1e-8)
        dvar = np.maximum(np.array([d.var() for d in D]), 1e-8)
        abar = np.array([(d.mean() ** 2 + 2 * v) / v for d, v in zip(D, dvar)])
        bbar = np.array([(d.mean() ** 3 + d.mean() * v) / v for d, v in zip(D, dvar)])
        for i, b in enumerate(batches):
            nb = (batch == b).sum()
            g_old, d_old = gam[b].copy(), dl[b].copy()
            Zb = Z[batch == b]
            for _ in range(100):
                g_new = (nb * t2[i] * gam[b] + d_old * gbar[i]) / (nb * t2[i] + d_old)
                ss = ((Zb - g_new) ** 2).sum(0)
                d_new = (bbar[i] + 0.5 * ss) / (nb / 2.0 + abar[i] - 1.0)
                if np.max(np.abs(g_new - g_old)) < 1e-4 and np.max(np.abs(d_new - d_old)) < 1e-4:
                    break
                g_old, d_old = g_new, d_new
            if np.all(np.isfinite(g_new)) and np.all(np.isfinite(d_new)):
                gam[b], dl[b] = g_new, np.maximum(d_new, 1e-6)
    return dict(grand=grand, sd=pooled_sd, gam=gam, dl=dl)


def combat_apply(X, batch, p):
    Z = (np.asarray(X, dtype=np.float64) - p["grand"]) / p["sd"]
    out = np.empty_like(Z)
    for i, b in enumerate(batch):
        out[i] = (Z[i] - p["gam"][b]) / np.sqrt(np.maximum(p["dl"][b], 1e-12))
    return out * p["sd"] + p["grand"]


def inlp_fit(X, y, groups=None, n_iter=20, seed=SEED, margin=0.05):
    """Iterative nullspace projection (Ravfogel et al., 2020) with multinomial logistic classifiers.
    As in the original method, a held-out development split (here: whole people) decides when to stop:
    iteration ends once the scanner is no longer decodable on the development people above chance + margin."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    Z = zscore(X)
    y = np.asarray(y)
    d = Z.shape[1]
    P = np.eye(d)
    rng = np.random.default_rng(seed)
    if groups is None:
        groups = np.arange(len(y))
    groups = np.asarray(groups)
    ug = np.unique(groups)
    if len(ug) >= 3:
        dev_groups = set(rng.choice(ug, size=max(1, len(ug) // 5), replace=False))
        dev = np.array([gg in dev_groups for gg in groups])
    else:  # too few people to hold any out: no early stopping is possible, so run a single projection
        dev = np.zeros(len(y), dtype=bool)
        n_iter = 1
    chance = 1.0 / len(np.unique(y))
    for _ in range(n_iter):
        if len(np.unique(y[~dev])) < 2:
            break
        clf = LogisticRegression(C=1.0, max_iter=3000)
        clf.fit(Z[~dev] @ P, y[~dev])
        if dev.any() and len(np.unique(y[dev])) > 1:
            acc = balanced_accuracy_score(y[dev], clf.predict(Z[dev] @ P))
            if acc <= chance + margin:
                break
        W = clf.coef_
        U, S, _ = np.linalg.svd(W.T, full_matrices=False)
        U = U[:, S > 1e-10]
        P = P @ (np.eye(d) - U @ U.T)
    return P


def crossfit_harmonise(X, subject, scanner, method):
    """Leave-one-person-out: the correction applied to person p's scans is estimated without person p."""
    X = np.asarray(X, dtype=np.float64)
    subject, scanner = np.asarray(subject), np.asarray(scanner)
    out = np.empty_like(X)
    for s in np.unique(subject):
        tr, te = subject != s, subject == s
        if method == "combat":
            p = combat_fit(X[tr], scanner[tr])
            out[te] = combat_apply(X[te], scanner[te], p)
        elif method == "inlp":
            mu, sd = X[tr].mean(0), X[tr].std(0)
            sd[sd < 1e-12] = 1.0
            P = inlp_fit((X[tr] - mu) / sd, scanner[tr], subject[tr])
            out[te] = ((X[te] - mu) / sd) @ P
        else:
            raise ValueError(method)
    return out


def harmonise_transductive(X, scanner, method, subject=None):
    """Fit on every scan and apply to every scan: how ComBat-style harmonisation is used in practice."""
    X = np.asarray(X, dtype=np.float64)
    scanner = np.asarray(scanner)
    if method == "combat":
        return combat_apply(X, scanner, combat_fit(X, scanner))
    if method == "inlp":
        mu, sd = X.mean(0), X.std(0)
        sd[sd < 1e-12] = 1.0
        return ((X - mu) / sd) @ inlp_fit((X - mu) / sd, scanner, subject)
    raise ValueError(method)


def scanner_decoding_harmonised(X, scanner, subject, method, n_repeats=10, seed=SEED):
    """Residual scanner information for NEW people: in every fold the harmoniser is fitted on the training
    people only and applied to training and test scans, then a fresh linear probe is trained and tested.
    (Leave-one-person-out cross-fitting of the harmoniser itself produces below-chance artefacts, so we
    do not use it for decoding.)"""
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import balanced_accuracy_score
    X = np.asarray(X, dtype=np.float64)
    y, g = np.asarray(scanner), np.asarray(subject)
    scores = []
    for r in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=min(5, len(np.unique(g))), shuffle=True, random_state=seed + r)
        pred = np.empty_like(y)
        for tr, te in cv.split(X, y, g):
            if method == "combat":
                p = combat_fit(X[tr], y[tr])
                Xtr, Xte = combat_apply(X[tr], y[tr], p), combat_apply(X[te], y[te], p)
            else:
                mu, sd = X[tr].mean(0), X[tr].std(0)
                sd[sd < 1e-12] = 1.0
                P = inlp_fit((X[tr] - mu) / sd, y[tr], g[tr])
                Xtr, Xte = ((X[tr] - mu) / sd) @ P, ((X[te] - mu) / sd) @ P
            clf = make_probe("linear", len(tr), X.shape[1], seed)
            pred[te] = clf.fit(Xtr, y[tr]).predict(Xte)
        scores.append(balanced_accuracy_score(y, pred))
    return float(np.mean(scores)), float(np.std(scores))


def evaluate_harmonised(X_all, meta_all, method, n_repeats=5):
    """Scanner decoding for new people (fold-wise harmoniser) + identification, swap index and variance
    partition after transductive harmonisation of the whole dataset."""
    main = meta_all.main.values.astype(bool)
    Xh = harmonise_transductive(X_all, meta_all.scanner.values, method, meta_all.subject.values)
    r = evaluate(Xh[main], meta_all[main].reset_index(drop=True), Xh, meta_all, probes=("linear",),
                 n_repeats=1, with_icc=False)
    m, s = scanner_decoding_harmonised(X_all[main], meta_all.scanner.values[main], meta_all.subject.values[main],
                                       method, n_repeats=n_repeats)
    r["scanner_bacc_linear"], r["scanner_bacc_linear_sd"] = m, s
    r["scanner_bacc_note"] = "harmoniser fitted on training people in each fold"
    return r


# ------------------------------------------------------------------------------------------------
# the full set of measures for one representation
# ------------------------------------------------------------------------------------------------
def evaluate(X_main, meta_main, X_all=None, meta_all=None, probes=("linear",), n_repeats=10, with_icc=True):
    out = {}
    subj, scan = meta_main.subject.values, meta_main.scanner.values
    for kind in probes:
        m, s, per = scanner_decoding(X_main, scan, subj, kind=kind, n_repeats=n_repeats, return_per_person=True)
        out[f"scanner_bacc_{kind}"] = m
        out[f"scanner_bacc_{kind}_sd"] = s
        if kind == "linear":
            out["_per_person_scanner_acc"] = per
    idt = identification(X_main, subj, scan)
    per_id = idt.groupby("subject").hit.mean()
    out["identification"] = float(idt.hit.mean())
    out["identification_chance"] = float(idt.chance.mean())
    out["identification_ci"] = boot_ci(per_id.values)
    out["_per_person_identification"] = per_id
    out.update(variance_partition(X_main, subj, scan))
    if with_icc:
        out["icc21_median"] = icc21_median(X_main, subj, scan)
    if X_all is not None:
        dt = distance_table(X_all, meta_all.subject.values, meta_all.scanner.values, ~meta_all.main.values)
        ssi, per = swap_index(dt)
        out["ssi"] = ssi
        out["ssi_ci"] = boot_swap_index(per)
        out["ssi_n_people"] = int(len(per))
        out["_per_person_ssi"] = per.set_index("subject").ssi_person if len(per) else pd.Series(dtype=float)
    return out


def paired_one_sided(a, b):
    """Wilcoxon signed-rank on per-person values, H1: a > b. Returns (median difference, p, n)."""
    d = (pd.Series(a) - pd.Series(b)).dropna()
    if len(d) < 3 or np.allclose(d, 0):
        return float(d.median()) if len(d) else np.nan, 1.0, int(len(d))
    p = stats.wilcoxon(d, alternative="greater", zero_method="wilcox").pvalue
    return float(d.median()), float(p), int(len(d))


# ------------------------------------------------------------------------------------------------
# loading notebook outputs
# ------------------------------------------------------------------------------------------------
def load_npz_with_items(npz_path, items_csv, meta):
    E = np.load(npz_path)
    it = pd.read_csv(items_csv)
    it = it.merge(meta, on="scan_id", how="left")
    return E, it


def get_X(E, it, encoder, rung, field="final", mask=None):
    sel = (it.rung == rung).values.copy()
    if mask is not None:
        sel = sel & np.asarray(mask, dtype=bool)
    key = f"{encoder}|{field}"
    if key not in E:
        return None, None
    X = E[key][sel].astype(np.float64)
    keep = np.isfinite(X).all(1)
    return X[keep], it[sel][keep].reset_index(drop=True)
