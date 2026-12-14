"""Statistics for notebook C (reviewer checks). Usage:
    python analyze_C.py <results_C dir> <results_A dir> <out dir> [--boots N]
Writes:
  repro_vs_A.csv        same scan, same network, notebook A vs C: cosine similarity of the embeddings
  measures_all.csv      scanner decoding (ON-Harmony) and cross-scanner identification for every representation x stage
  seeds_terms.csv       Table 4 terms at R4 with three twin seeds (paired bootstrap CIs over people), per seed and
                        averaged, and with the voxel baseline from BrainIAC's input or from the model's own input
  h2_three_seeds.csv    H2 (pretrained > random twin, per-person scanner accuracy at R4) against each seed and their mean
  fidelity_summary.txt  BrainIAC checks (repo input/features, repo Pixar example, Pixar MAE, unchanged script)
"""
import sys, os, json, argparse
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis2 as A
from robustness_lib import decode_preds, bacc

ap = argparse.ArgumentParser()
ap.add_argument("res_c"); ap.add_argument("res_a"); ap.add_argument("out")
ap.add_argument("--boots", type=int, default=2000)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
SEED = 42
FAM = ["BrainIAC", "SAM-Med3D", "MedicalNet", "Neuro-SimCLR"]
RUNGS = ["R0_raw", "R1_n4", "R2_reg", "R3_brain", "R4_nyul"]
report = []


def say(s=""):
    print(s, flush=True)
    report.append(str(s))


# ------------------------------------------------------------------ embeddings
have_emb = os.path.exists(os.path.join(args.res_c, "emb_main.npz"))
if have_emb:
    meta = pd.read_csv(os.path.join(args.res_c, "meta.csv"))
    E, it = A.load_npz_with_items(os.path.join(args.res_c, "emb_main.npz"), os.path.join(args.res_c, "items_main.csv"), meta)
    REPS = sorted({k.split("|")[0] for k in E.files})
    say(f"representations in notebook C: {REPS}")

    # ---- 1. reproducibility against notebook A
    EA = np.load(os.path.join(args.res_a, "emb_main.npz"))
    itA = pd.read_csv(os.path.join(args.res_a, "items_main.csv"))
    keyA = {(s, r): i for i, (s, r) in enumerate(zip(itA.scan_id, itA.rung))}
    rows = []
    for rep in sorted({k.split("|")[0] for k in EA.files} & set(REPS)):
        XA, XC = EA[f"{rep}|final"], E[f"{rep}|final"]
        for rung in RUNGS:
            idx = [(i, keyA[(s, r)]) for i, (s, r) in enumerate(zip(it.scan_id, it.rung)) if r == rung and (s, r) in keyA]
            if not idx:
                continue
            c = np.array([np.dot(XC[i], XA[j]) / (np.linalg.norm(XC[i]) * np.linalg.norm(XA[j]) + 1e-12) for i, j in idx])
            rows.append(dict(representation=rep, rung=rung, n=len(idx), cos_median=np.median(c), cos_min=c.min()))
    rep_df = pd.DataFrame(rows)
    rep_df.to_csv(os.path.join(args.out, "repro_vs_A.csv"), index=False)
    say("\n== notebook C vs A, same scan and network: cosine similarity (median, min) ==")
    if len(rep_df):
        say(rep_df.pivot(index="representation", columns="rung", values="cos_median").round(4).to_string())
        say("minimum over scans:")
        say(rep_df.pivot(index="representation", columns="rung", values="cos_min").round(4).to_string())

    # ---- 2. every representation x stage: point estimates
    def load(rep, ds, rung):
        X, m = A.get_X(E, it, rep, rung, mask=(it.dataset == ds).values)
        if X is None:
            return None, None
        mm = m.main.values.astype(bool)
        return X[mm], m[mm].reset_index(drop=True)

    rows = []
    for ds in ["onharmony", "travelling_cohort"]:
        for rung in RUNGS:
            for rep in REPS:
                X, m = load(rep, ds, rung)
                if X is None or len(X) < 4:
                    continue
                y, g = m.scanner.values, m.subject.values
                row = dict(dataset=ds, rung=rung, representation=rep,
                           identification=float(A.identification(X, g, y).hit.mean()))
                if ds == "onharmony":
                    P = decode_preds(X, y, g, 32)
                    row["scanner_bacc"] = float(np.mean([bacc(y, p) for p in P]))
                rows.append(row)
        say(f"measures: {ds} done")
    M = pd.DataFrame(rows)
    M.to_csv(os.path.join(args.out, "measures_all.csv"), index=False)
    for ds, col in [("onharmony", "scanner_bacc"), ("onharmony", "identification"), ("travelling_cohort", "identification")]:
        say(f"\n== {ds}: {col} ==")
        say(M[M.dataset == ds].pivot(index="representation", columns="rung", values=col)[RUNGS].round(2).to_string())

    # ---- 3. Table 4 terms at R4 with three seeds, paired bootstrap over people
    rows, h2rows = [], []
    for ds in ["onharmony", "travelling_cohort"]:
        S, H, PP = {}, {}, {}
        for rep in REPS:
            X, m = load(rep, ds, "R4_nyul")
            if X is None:
                continue
            y, g = m.scanner.values, m.subject.values
            H[rep] = A.identification(X, g, y).hit.values.astype(float)
            if ds == "onharmony":
                S[rep] = decode_preds(X, y, g, 32)
                PP[rep] = np.mean([pd.Series(p == y).groupby(g).mean().values for p in S[rep]], axis=0)
        people = np.unique(g)
        idx_of = {p: np.where(g == p)[0] for p in people}
        rng = np.random.default_rng(SEED)
        boots = [np.concatenate([idx_of[p] for p in rng.choice(people, len(people))]) for _ in range(args.boots)]
        allidx = np.arange(len(g))
        sc = lambda rep, idx: float(np.mean([bacc(y, p, idx) for p in S[rep]]))
        idf = lambda rep, idx: float(H[rep][idx].mean())
        for f in FAM:
            if f not in H:
                continue
            tw = [r for r in REPS if r.startswith(f + "_rand") and r in H]
            vox = {"BrainIAC input": "Voxels", "own input": "Voxels" if f == "BrainIAC" else f"Voxels_{f}"}
            meas = [("identification", idf)] + ([("scanner", sc)] if ds == "onharmony" else [])
            for name, fn in meas:
                terms = {}
                for vlabel, vrep in vox.items():
                    if vrep not in H:
                        continue
                    terms[f"image ({vlabel})"] = lambda i, v=vrep: fn(v, i)
                    terms[f"network, twin mean ({vlabel})"] = lambda i, v=vrep: np.mean([fn(t, i) for t in tw]) - fn(v, i)
                terms["pretraining, twin mean"] = lambda i: fn(f, i) - np.mean([fn(t, i) for t in tw])
                for t in tw:
                    terms[f"pretraining vs {t}"] = lambda i, t=t: fn(f, i) - fn(t, i)
                    terms[f"twin {t}"] = lambda i, t=t: fn(t, i)
                terms["twin SD across seeds"] = lambda i: float(np.std([fn(t, i) for t in tw], ddof=1)) if len(tw) > 1 else np.nan
                for tname, t in terms.items():
                    b = np.array([t(i) for i in boots])
                    rows.append(dict(dataset=ds, encoder=f, measure=name, term=tname, n_twins=len(tw),
                                     estimate=t(allidx), ci_lo=np.nanpercentile(b, 2.5), ci_hi=np.nanpercentile(b, 97.5)))
            if ds == "onharmony" and tw:
                pp_mean = pd.Series(np.mean([PP[t] for t in tw], axis=0), index=people)
                for label, ref in [("mean of twins", pp_mean)] + [("seed " + t.rsplit("rand", 1)[1], pd.Series(PP[t], index=people))
                                                                  for t in tw]:
                    dmed, p, n = A.paired_one_sided(pd.Series(PP[f], index=people), ref)
                    h2rows.append(dict(encoder=f, against=label, median_diff=dmed, p=p, n=n))
        say(f"terms: {ds} done")
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(args.out, "seeds_terms.csv"), index=False)
    H2 = pd.DataFrame(h2rows)
    if len(H2):
        for lab in H2.against.unique():
            sel = H2.against == lab
            H2.loc[sel, "p_holm"] = A.holm(H2.loc[sel, "p"].tolist())
    H2.to_csv(os.path.join(args.out, "h2_three_seeds.csv"), index=False)
    fmt = lambda r: f"{r.estimate:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]"
    T["text"] = T.apply(fmt, axis=1)
    say("\n== Table 4 terms at R4, three twin seeds (paired bootstrap 95% CIs over people) ==")
    say(T.pivot_table(index=["dataset", "measure", "term"], columns="encoder", values="text", aggfunc="first").to_string())
    say("\n== H2 at R4: per-person scanner accuracy, pretrained > twin (Wilcoxon, one-sided; Holm over the 4 models, per comparison) ==")
    say(H2.sort_values(["against", "encoder"]).round(4).to_string())

# ------------------------------------------------------------------ fidelity
fd = os.path.join(args.res_c, "fidelity")
say("\n== BrainIAC fidelity ==")
if os.path.exists(os.path.join(fd, "fidelity.json")):
    say(json.dumps(json.load(open(os.path.join(fd, "fidelity.json"))), indent=1))
for f in ["pixar_summary.csv", "exact_script_vs_ours.csv"]:
    p = os.path.join(fd, f)
    if os.path.exists(p):
        say(f"\n{f}:\n" + pd.read_csv(p).round(3).to_string())
open(os.path.join(args.out, "fidelity_summary.txt" if not have_emb else "report.txt"), "w").write("\n".join(report))
print("done")
