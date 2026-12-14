"""Sensitivity: drop one person (sub-15320, least consistent registration) and recompute the main measures."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis2 as A
res, ana, drop = sys.argv[1], sys.argv[2], sys.argv[3]
meta = pd.read_csv(os.path.join(res, "meta.csv"))
E, it = A.load_npz_with_items(os.path.join(res, "emb_main.npz"), os.path.join(res, "items_main.csv"), meta)
rows = []
for rung in ["R2_reg", "R3_brain", "R4_nyul"]:
    for enc in sorted({k.split("|")[0] for k in E.files}):
        for excl in [False, True]:
            mask = (it.dataset == "onharmony").values & ((it.subject != drop).values if excl else True)
            X, m = A.get_X(E, it, enc, rung, mask=mask)
            mm = m.main.values.astype(bool)
            r = A.evaluate(X[mm], m[mm].reset_index(drop=True), X, m, n_repeats=3, with_icc=False)
            rows.append(dict(rung=rung, encoder=enc, excluded=drop if excl else "none",
                             scanner_bacc_linear=r["scanner_bacc_linear"], identification=r["identification"], ssi=r["ssi"]))
    print(rung, "done", flush=True)
pd.DataFrame(rows).to_csv(os.path.join(ana, "sensitivity_exclude_person.csv"), index=False)
