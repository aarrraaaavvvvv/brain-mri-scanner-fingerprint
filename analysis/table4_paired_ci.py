"""Table 4 terms at R4 with paired bootstrap CIs (the same 2,000 resamples of people for every term)."""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis2 as A
from robustness_lib import decode_preds, bacc
res, out = sys.argv[1:3]
SEED, NB = 42, 2000
meta = pd.read_csv(f"{res}/meta.csv")
E, it = A.load_npz_with_items(f"{res}/emb_main.npz", f"{res}/items_main.csv", meta)
REPS = sorted({k.split("|")[0] for k in E.files})
FAM = ["BrainIAC", "SAM-Med3D", "MedicalNet", "Neuro-SimCLR"]
def load(rep, ds, rung="R4_nyul"):
    X, m = A.get_X(E, it, rep, rung, mask=(it.dataset == ds).values)
    mm = m.main.values.astype(bool); return X[mm], m[mm].reset_index(drop=True)
rows = []
for ds in ["onharmony", "travelling_cohort"]:
    S, H = {}, {}
    for rep in REPS:
        X, m = load(rep, ds); y, g = m.scanner.values, m.subject.values
        H[rep] = A.identification(X, g, y).hit.values.astype(float)
        if ds == "onharmony": S[rep] = decode_preds(X, y, g, 32)
    people = np.unique(g); idx_of = {p: np.where(g == p)[0] for p in people}
    rng = np.random.default_rng(SEED)
    boots = [np.concatenate([idx_of[p] for p in rng.choice(people, len(people))]) for _ in range(NB)]
    allidx = np.arange(len(g))
    sc = lambda rep, idx: float(np.mean([bacc(y, p, idx) for p in S[rep]]))
    idf = lambda rep, idx: float(H[rep][idx].mean())
    for f in FAM:
        tw = [r for r in REPS if r.startswith(f + "_rand")]
        meas = [("identification", idf)] + ([("scanner", sc)] if ds == "onharmony" else [])
        for name, fn in meas:
            terms = {"image": lambda i: fn("Voxels", i),
                     "network": lambda i: np.mean([fn(t, i) for t in tw]) - fn("Voxels", i),
                     "pretraining": lambda i: fn(f, i) - np.mean([fn(t, i) for t in tw])}
            for tname, t in terms.items():
                b = [t(i) for i in boots]
                rows.append(dict(dataset=ds, encoder=f, measure=name, term=tname, estimate=t(allidx),
                                 ci_lo=np.percentile(b, 2.5), ci_hi=np.percentile(b, 97.5)))
    print(ds, "done", flush=True)
T = pd.DataFrame(rows); T.to_csv(out, index=False); print(T.round(3).to_string())
