"""Per-person scanner accuracy and cross-scanner identification for every model at R3 and R4 (for Figure 4).
Same probe settings as analyze_A (linear, 10 repeats, people held out)."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis2 as A
res, ana = sys.argv[1], sys.argv[2]
meta = pd.read_csv(os.path.join(res, "meta.csv"))
E, it = A.load_npz_with_items(os.path.join(res, "emb_main.npz"), os.path.join(res, "items_main.csv"), meta)
dm = (it.dataset == "onharmony").values
rows = []
for rung in ["R3_brain", "R4_nyul"]:
    for enc in sorted({k.split("|")[0] for k in E.files}):
        X, m = A.get_X(E, it, enc, rung, mask=dm)
        mm = m.main.values.astype(bool)
        r = A.evaluate(X[mm], m[mm].reset_index(drop=True), X, m, n_repeats=10, with_icc=False)
        for meas in ["_per_person_scanner_acc", "_per_person_identification"]:
            v = r.get(meas)
            if v is None:
                continue
            v = pd.Series(v) if not isinstance(v, pd.Series) else v
            for person, val in v.items():
                rows.append(dict(rung=rung, encoder=enc, measure=meas.replace("_per_person_", ""), person=person, value=float(val)))
    print(rung, "done", flush=True)
pd.DataFrame(rows).to_csv(os.path.join(ana, "per_person.csv"), index=False)
