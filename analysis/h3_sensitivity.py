"""Exploratory sensitivity checks of H3 on the logged IXI probe table (same one-sided Spearman permutation test)."""
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata
src, out = sys.argv[1:3]
t = pd.read_csv(src)
rng = np.random.default_rng(42)
N = 10000
def test(x, y):
    rx, ry = rankdata(x), rankdata(y)
    rx = (rx - rx.mean()) / rx.std(); ry = (ry - ry.mean()) / ry.std()
    rho = float((rx * ry).mean())
    P = np.array([rng.permutation(ry) for _ in range(N)])
    null = (P * rx).mean(1)
    return rho, (int((null >= rho).sum()) + 1) / (N + 1)
rows = []
cases = [("main: matched age penalty, all cells", t, "age_penalty"),
         ("unmatched age penalty", t, "age_penalty_unmatched"),
         ("matched sex penalty", t, "sex_penalty"),
         ("unmatched sex penalty", t, "sex_penalty_unmatched"),
         ("matched age penalty, MedicalNet and twin excluded", t[~t.encoder.str.startswith("MedicalNet")], "age_penalty"),
         ("matched age penalty, R3 and R4 only", t[t.rung.isin(["R3_brain", "R4_nyul"])], "age_penalty")]
for name, d, col in cases:
    rho, p = test(d.hospital_bacc.values, d[col].values)
    rows.append(dict(check=name, n_cells=len(d), spearman_rho=round(rho, 4), p_one_sided=p))
r = pd.DataFrame(rows); r.to_csv(out, index=False); print(r.to_string())
