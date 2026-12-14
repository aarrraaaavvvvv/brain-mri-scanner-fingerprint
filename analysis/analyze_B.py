"""Statistics for notebook B outputs (IXI). Usage: python analyze_B.py <results_B dir> <out dir> [--quick]"""
import sys, os, json, time
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis2 as A

RUNGS = ["R0_raw", "R2_reg", "R3_brain", "R4_nyul"]


def age_probe(n_train, dim, seed=42):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.linear_model import RidgeCV
    return make_pipeline(StandardScaler(), PCA(n_components=int(max(1, min(64, n_train - 1, dim))), random_state=seed),
                         RidgeCV(alphas=np.logspace(-2, 4, 13)))


def sex_probe(n_train, dim, seed=42):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegressionCV
    return make_pipeline(StandardScaler(), PCA(n_components=int(max(1, min(64, n_train - 1, dim))), random_state=seed),
                         LogisticRegressionCV(Cs=np.logspace(-3, 2, 11), max_iter=5000))


def hospital_decoding(X, site, n_repeats=10, seed=42):
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import balanced_accuracy_score
    s = []
    k = min(5, int(pd.Series(site).value_counts().min()))
    if k < 2:
        return float("nan")
    for r in range(n_repeats):
        cv = StratifiedKFold(k, shuffle=True, random_state=seed + r)
        pred = np.empty_like(site)
        for tr, te in cv.split(X, site):
            clf = A.make_probe("linear", len(tr), X.shape[1], seed)
            pred[te] = clf.fit(X[tr], site[tr]).predict(X[te])
        s.append(balanced_accuracy_score(site, pred))
    return float(np.mean(s))


def matched_sample(ref_idx, pool_idx, age, sex, rng):
    """Greedy one-to-one matching without replacement: for each reference person (random order) take the
    unused pool person of the same sex with the nearest age (any sex if none is left). The matched training
    set therefore has the same size and nearly the same age and sex make-up as the within-hospital one."""
    pool_idx = np.asarray(pool_idx)
    used = np.zeros(len(pool_idx), dtype=bool)
    chosen = []
    for i in rng.permutation(np.asarray(ref_idx)):
        cand = ~used
        same = cand & (sex[pool_idx] == sex[i])
        if same.any():
            cand = same
        if not cand.any():
            break
        js = np.where(cand)[0]
        j = js[np.argmin(np.abs(age[pool_idx[js]] - age[i]))]
        used[j] = True
        chosen.append(pool_idx[j])
    return np.array(chosen, dtype=int)


def held_out_vs_within(X, age, sex, site, target, n_inner=5, seed=42, n_repeats=3):
    """For each hospital h, the same test people are predicted by two models of equal training size:
    'within' is trained on other people from h (cross-validation inside h); 'held_out' is trained on people
    from the other hospitals, matched one-to-one on sex and age to the within-hospital training fold. Matching
    removes the age/sex make-up of each hospital as an explanation, so the gap (penalty) reflects what differs
    between hospitals beyond age and sex, scanner included. 'held_out_unmatched' (random subsample of equal
    size) is kept as a sensitivity check."""
    from sklearn.model_selection import KFold, StratifiedKFold
    from sklearn.metrics import mean_absolute_error, balanced_accuracy_score
    rng = np.random.default_rng(seed)
    y = age.astype(float) if target == "age" else (sex == "F").astype(int)
    mk = age_probe if target == "age" else sex_probe
    score = mean_absolute_error if target == "age" else balanced_accuracy_score
    rows = []
    for h in np.unique(site):
        idx_h = np.where(site == h)[0]
        other = np.where(site != h)[0]
        n_small = len(idx_h) if target == "age" else int(np.bincount(y[idx_h], minlength=2).min())
        if n_small < (10 if target == "age" else 5):   # too few people (or of one sex) to cross-validate inside h
            continue
        n_folds = min(n_inner, n_small)
        for r in range(n_repeats):
            cv = (KFold(n_folds, shuffle=True, random_state=seed + r) if target == "age"
                  else StratifiedKFold(n_folds, shuffle=True, random_state=seed + r))
            preds = {k: np.empty(len(idx_h), dtype=float) for k in ["within", "held_out", "held_out_unmatched"]}
            for tr, te in cv.split(idx_h, y[idx_h]):
                tr_g, te_g = idx_h[tr], idx_h[te]
                sets = {"within": tr_g, "held_out": matched_sample(tr_g, other, age, sex, rng),
                        "held_out_unmatched": rng.choice(other, size=min(len(tr_g), len(other)), replace=False)}
                for name, s in sets.items():
                    preds[name][te] = mk(len(s), X.shape[1]).fit(X[s], y[s]).predict(X[te_g])
            rows.append(dict(hospital=h, repeat=r, **{k: score(y[idx_h], v) for k, v in preds.items()}))
    if not rows:
        return pd.DataFrame(columns=["within", "held_out", "held_out_unmatched", "penalty", "penalty_unmatched"])
    df = pd.DataFrame(rows).groupby("hospital")[["within", "held_out", "held_out_unmatched"]].mean()
    sign = 1 if target == "age" else -1  # penalty > 0 always means "worse at an unseen hospital"
    df["penalty"] = sign * (df.held_out - df.within)
    df["penalty_unmatched"] = sign * (df.held_out_unmatched - df.within)
    return df


def main(res_dir, out_dir, quick=False):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    meta = pd.read_csv(os.path.join(res_dir, "meta.csv"))
    rows = []
    for rung in RUNGS:
        p = os.path.join(res_dir, f"emb_{rung}.npz")
        if not os.path.exists(p):
            continue
        E, it = A.load_npz_with_items(p, os.path.join(res_dir, f"items_{rung}.csv"), meta)
        encoders = sorted({k.split("|")[0] for k in E.files})
        for enc in encoders:
            X, m = A.get_X(E, it, enc, rung)
            if X is None:
                continue
            ok = (m.age.notna() & m.sex.isin(["M", "F"])).values
            X, m = X[ok], m[ok].reset_index(drop=True)
            site = m.scanner.values
            age_v, sex_v = m.age.values.astype(float), m.sex.values.astype(str)
            hd = hospital_decoding(X, site, n_repeats=3 if quick else 10)
            nrep = 1 if quick else 3
            age = held_out_vs_within(X, age_v, sex_v, site, "age", n_repeats=nrep)
            sex = held_out_vs_within(X, age_v, sex_v, site, "sex", n_repeats=nrep)
            rows.append(dict(rung=rung, encoder=enc, n=len(X), hospital_bacc=hd,
                             age_mae_within=age.within.mean(), age_mae_held_out=age.held_out.mean(),
                             age_penalty=age.penalty.mean(), age_penalty_unmatched=age.penalty_unmatched.mean(),
                             sex_bacc_within=sex.within.mean(), sex_bacc_held_out=sex.held_out.mean(),
                             sex_penalty=sex.penalty.mean(), sex_penalty_unmatched=sex.penalty_unmatched.mean(),
                             age_by_hospital=json.dumps(age.round(3).reset_index().to_dict("records"))))
            print(f"{rung} {enc}: hospital {hd:.2f}, age within {age.within.mean():.2f} held-out {age.held_out.mean():.2f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(out_dir, "ixi_probes.csv"), index=False)
    # H3: across encoder x stage cells, hospital decodability vs age penalty (one-sided permutation test)
    if len(tab) >= 4:
        rho = stats.spearmanr(tab.hospital_bacc, tab.age_penalty).correlation
        rng = np.random.default_rng(42)
        null = [stats.spearmanr(tab.hospital_bacc, rng.permutation(tab.age_penalty.values)).correlation for _ in range(10000)]
        p = float((np.sum(np.array(null) >= rho) + 1) / (len(null) + 1))
        pd.DataFrame([dict(hypothesis="H3 hospital decodability vs held-out age penalty", spearman_rho=rho, p_one_sided=p,
                           n_cells=len(tab))]).to_csv(os.path.join(out_dir, "h3_test.csv"), index=False)
        print(f"H3: rho={rho:.3f} p={p:.4f} over {len(tab)} cells")
    # brain-age head by hospital
    hp = os.path.join(res_dir, "heads.csv")
    if os.path.exists(hp):
        H = pd.read_csv(hp).merge(meta[["scan_id", "scanner", "age"]], on="scan_id")
        H = H[H.age.notna()]
        H["pred_y"] = H.brainage / 12.0
        H["err"] = H.pred_y - H.age
        g = H.groupby(["rung", "scanner"]).agg(n=("err", "size"), mae=("err", lambda e: np.mean(np.abs(e))),
                                               bias=("err", "mean")).reset_index()
        g.to_csv(os.path.join(out_dir, "brainage_by_hospital.csv"), index=False)
        print(g.round(2).to_string(index=False))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], quick="--quick" in sys.argv)
