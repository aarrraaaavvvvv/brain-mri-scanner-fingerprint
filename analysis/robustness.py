"""Reviewer robustness checks computed from logged outputs only.
(1) probe-capacity sensitivity (PCA 16/32/64/max) for scanner decoding, ON-Harmony R3 and R4;
(2) 95% bootstrap CIs (2,000 resamples of people) for Table 3 (H1, H2) and Table 4 (three terms at R4);
(3) H3 dependence checks on the IXI probe table: representation-block and encoder-family permutations,
    repeated-measures (within-representation) correlation, between-representation correlation, per-family rho,
    and the H3 test with the median instead of the mean penalty across hospitals.
Usage: python robustness.py <results_A dir> <ixi_probes.csv> <out dir>"""
import sys, os, json, itertools
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr, wilcoxon
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis2 as A

res, ixi_csv, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
SEED, NB = 42, 2000
FAM = ["BrainIAC", "SAM-Med3D", "MedicalNet", "Neuro-SimCLR"]
meta = pd.read_csv(f"{res}/meta.csv")
E, it = A.load_npz_with_items(f"{res}/emb_main.npz", f"{res}/items_main.csv", meta)
REPS = sorted({k.split("|")[0] for k in E.files})
print("representations:", REPS)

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

# ---------------- (1) probe capacity + stored predictions at k=32 ----------------
rows, P32, Y, G, HITS = [], {}, {}, {}, {}
for rung in ["R2_reg", "R3_brain", "R4_nyul"]:
    for rep in REPS:
        X, m = A.get_X(E, it, rep, rung, mask=(it.dataset == "onharmony").values)
        if X is None: continue
        mm = m.main.values.astype(bool); X, m = X[mm], m[mm].reset_index(drop=True)
        y, g = m.scanner.values, m.subject.values
        Y[rung], G[rung] = y, g
        idt = A.identification(X, g, y); HITS[(rung, rep)] = idt.hit.values.astype(float)
        if rung == "R2_reg": continue
        for k in [16, 32, 64, 10 ** 6]:
            pr = decode_preds(X, y, g, k)
            if k == 32: P32[(rung, rep)] = pr
            rows.append(dict(rung=rung, representation=rep, pca=("max" if k > 1000 else k),
                             scanner_bacc=float(np.mean([bacc(y, p) for p in pr]))))
        print(rung, rep, "done", flush=True)
cap = pd.DataFrame(rows)
cap.to_csv(f"{out}/probe_capacity.csv", index=False)

# check k=32 reproduces the logged values
logged = pd.read_csv(f"{res}/../anaA/measures_by_encoder_stage.csv") if os.path.exists(f"{res}/../anaA/measures_by_encoder_stage.csv") else None
if logged is not None:
    L = logged[logged.dataset == "onharmony"].set_index(["rung", "encoder"])
    c32 = cap[cap.pca == 32].set_index(["rung", "representation"])
    diff = max(abs(c32.loc[i, "scanner_bacc"] - L.loc[i, "scanner_bacc_linear"]) for i in c32.index)
    idd = max(abs(HITS[i].mean() - L.loc[i, "identification"]) for i in HITS)
    print(f"max |recomputed - logged|: scanner {diff:.2e}, identification {idd:.2e}")

# ---------------- (2) CIs ----------------
rng = np.random.default_rng(SEED)
def boot_people(g, stat, n=NB):
    people = np.unique(g); idx_of = {p: np.where(g == p)[0] for p in people}
    vals = []
    for _ in range(n):
        s = rng.choice(people, len(people), replace=True)
        vals.append(stat(np.concatenate([idx_of[p] for p in s])))
    return np.percentile(vals, [2.5, 97.5])

def twins(f): return [r for r in REPS if r.startswith(f + "_rand")]
def m_scan(rung, rep, idx=None):
    return float(np.mean([bacc(Y[rung], p, idx) for p in P32[(rung, rep)]]))
def m_id(rung, rep, idx=None):
    h = HITS[(rung, rep)]; return float(h.mean() if idx is None else h[idx].mean())
def avg(fn, rung, reps, idx=None): return float(np.mean([fn(rung, r, idx) for r in reps]))

t4 = []
r4 = "R4_nyul"; g4 = G[r4]
for f in FAM:
    tw = twins(f)
    for meas, fn in [("scanner", m_scan), ("identification", m_id)]:
        terms = {"image": lambda idx: fn(r4, "Voxels", idx),
                 "network": lambda idx: avg(fn, r4, tw, idx) - fn(r4, "Voxels", idx),
                 "pretraining": lambda idx: fn(r4, f, idx) - avg(fn, r4, tw, idx)}
        for term, s in terms.items():
            lo, hi = boot_people(g4, s)
            t4.append(dict(encoder=f, measure=meas, term=term, estimate=s(None), ci_lo=lo, ci_hi=hi, n_twin_seeds=len(tw)))
# replication cohort: identification pretraining term at R4
for f in FAM:
    tw = twins(f)
    Xs = {}
    for rep in [f] + tw:
        X, m = A.get_X(E, it, rep, r4, mask=(it.dataset == "travelling_cohort").values)
        mm = m.main.values.astype(bool); X, m = X[mm], m[mm].reset_index(drop=True)
        Xs[rep] = A.identification(X, m.subject.values, m.scanner.values).hit.values.astype(float); gt = m.subject.values
    s = lambda idx: Xs[f][idx].mean() - np.mean([Xs[t][idx].mean() for t in tw])
    allidx = np.arange(len(gt)); lo, hi = boot_people(gt, s)
    t4.append(dict(encoder=f, measure="replication_identification", term="pretraining", estimate=s(allidx), ci_lo=lo, ci_hi=hi, n_twin_seeds=len(tw)))
T4 = pd.DataFrame(t4); T4.to_csv(f"{out}/table4_ci.csv", index=False)

t3 = []
def per_person(vals, g): return pd.Series(vals).groupby(g).mean()
for f in FAM:
    a = per_person(HITS[("R3_brain", f)], G["R3_brain"]); b = per_person(HITS[("R2_reg", f)], G["R2_reg"])
    d = (a - b).dropna().values
    t3.append(dict(hypothesis="H1", encoder=f, median_diff=float(np.median(d)),
                   ci_lo=float(np.percentile([np.median(rng.choice(d, len(d))) for _ in range(NB)], 2.5)),
                   ci_hi=float(np.percentile([np.median(rng.choice(d, len(d))) for _ in range(NB)], 97.5))))
    acc = lambda rep: per_person(np.mean([(p == Y[r4]) for p in P32[(r4, rep)]], axis=0), g4)
    d = (acc(f) - acc(f + "_rand0")).dropna().values
    bs = [np.median(rng.choice(d, len(d))) for _ in range(NB)]
    t3.append(dict(hypothesis="H2", encoder=f, median_diff=float(np.median(d)),
                   ci_lo=float(np.percentile(bs, 2.5)), ci_hi=float(np.percentile(bs, 97.5))))
T3 = pd.DataFrame(t3); T3.to_csv(f"{out}/table3_ci.csv", index=False)
print(T3.round(3).to_string()); print(T4.round(3).to_string())

# ---------------- (3) H3 dependence checks ----------------
t = pd.read_csv(ixi_csv)
t["family"] = t.encoder.str.replace(r"_rand\d+", "", regex=True)
t["median_penalty"] = [float(np.median([h["penalty"] for h in json.loads(s)])) for s in t.age_by_hospital]
t[["rung", "encoder", "age_penalty", "median_penalty"]].to_csv(f"{out}/ixi_median_penalty.csv", index=False)
reps9 = sorted(t.encoder.unique()); stages = sorted(t.rung.unique())
Xm = np.array([[t[(t.encoder == r) & (t.rung == s)].hospital_bacc.item() for s in stages] for r in reps9])
Ym = np.array([[t[(t.encoder == r) & (t.rung == s)].age_penalty.item() for s in stages] for r in reps9])
rx, ry = rankdata(Xm.ravel()).reshape(Xm.shape), rankdata(Ym.ravel()).reshape(Ym.shape)
def rho_of(perm):  # pair representation i's decodability with representation perm[i]'s penalties
    a, b = rx.ravel(), ry[list(perm)].ravel()
    return np.corrcoef(a, b)[0, 1]
obs = rho_of(range(9))
null = np.array([rho_of(p) for p in itertools.permutations(range(9))])
p_block = float((null >= obs - 1e-12).mean())
# encoder-family permutation: swap the 8-cell blocks of the four encoder families, voxels fixed
fam_of = [r.split("_rand")[0] for r in reps9]
fams = FAM
def rho_fam(perm):
    order = []
    for r in reps9:
        f = r.split("_rand")[0]
        if f == "Voxels": order.append(reps9.index(r)); continue
        f2 = fams[perm[fams.index(f)]]
        order.append(reps9.index(r.replace(f, f2)))
    return rho_of(order)
nullf = np.array([rho_fam(p) for p in itertools.permutations(range(4))])
p_fam = float((nullf >= obs - 1e-12).mean())
# repeated-measures correlation on ranks (within representation, across stages) and between-representation
dx, dy = rx - rx.mean(1, keepdims=True), ry - ry.mean(1, keepdims=True)
r_within = float((dx * dy).sum() / np.sqrt((dx ** 2).sum() * (dy ** 2).sum()))
dof = Xm.size - Xm.shape[0] - 1
from scipy.stats import t as tdist
p_within = float(tdist.sf(r_within * np.sqrt(dof / (1 - r_within ** 2)), dof))
rb = spearmanr(Xm.mean(1), Ym.mean(1)); 
# mixed model on ranks: rank(penalty) ~ rank(decodability) + stage, random intercept per representation
import statsmodels.formula.api as smf
d = pd.DataFrame(dict(rx=rx.ravel(), ry=ry.ravel(), rep=np.repeat(reps9, 4), stage=np.tile(stages, 9)))
mm = smf.mixedlm("ry ~ rx + C(stage)", d, groups=d["rep"]).fit(reml=True)
fam_rho = []
for f in FAM + ["Voxels"]:
    q = t[t.family == f]; r_ = spearmanr(q.hospital_bacc, q.age_penalty)
    fam_rho.append(dict(family=f, n_cells=len(q), spearman_rho=float(r_.statistic)))
for f in reps9:
    q = t[t.encoder == f]; fam_rho.append(dict(family=f + " (stages only)", n_cells=len(q), spearman_rho=float(spearmanr(q.hospital_bacc, q.age_penalty).statistic)))
# H3 with median penalty, same cell-level permutation as the main test
rmed = rankdata(t.median_penalty.values); rxx = rankdata(t.hospital_bacc.values)
obs_med = np.corrcoef(rxx, rmed)[0, 1]
nm = np.array([np.corrcoef(rxx, rng.permutation(rmed))[0, 1] for _ in range(10000)])
H = dict(main_rho=obs, block_perm_representation=dict(p=p_block, n_perm=len(null)),
         block_perm_family=dict(p=p_fam, n_perm=len(nullf)),
         within_representation_rmcorr=dict(r=r_within, p_one_sided=p_within, dof=dof),
         between_representation=dict(rho=float(rb.statistic), p_two_sided=float(rb.pvalue), n=9),
         mixed_model=dict(slope=float(mm.params["rx"]), se=float(mm.bse["rx"]), p_two_sided=float(mm.pvalues["rx"])),
         median_penalty=dict(rho=float(obs_med), p_one_sided=float(((nm >= obs_med).sum() + 1) / 10001)),
         medicalnet_R4=dict(mean=float(t[(t.encoder == "MedicalNet") & (t.rung == "R4_nyul")].age_penalty.item()),
                            median=float(t[(t.encoder == "MedicalNet") & (t.rung == "R4_nyul")].median_penalty.item())))
json.dump(H, open(f"{out}/h3_dependence.json", "w"), indent=1)
pd.DataFrame(fam_rho).to_csv(f"{out}/h3_per_encoder.csv", index=False)
print(json.dumps(H, indent=1)); print(pd.DataFrame(fam_rho).round(2).to_string())
