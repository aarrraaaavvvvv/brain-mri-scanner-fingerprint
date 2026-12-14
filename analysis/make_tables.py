"""make_tables.py: render the paper's tables straight from the analysis CSVs, so every number in the text can be
traced to a file written by analyze_A.py / analyze_B.py. Writes markdown tables plus key_numbers.json.
Usage: python make_tables.py <analysis_A dir> <analysis_B dir or -> <out dir>"""
import os, sys, json
import numpy as np
import pandas as pd

FAMILIES = ["BrainIAC", "SAM-Med3D", "MedicalNet", "Neuro-SimCLR"]
RUNGS = ["R0_raw", "R1_n4", "R2_reg", "R3_brain", "R4_nyul"]
RUNG_LABEL = {"R0_raw": "Raw", "R1_n4": "+N4", "R2_reg": "+Reg", "R3_brain": "+Strip", "R4_nyul": "+Nyúl"}


def f2(v, nd=2):
    return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}"


def ci(v, nd=2):
    if not isinstance(v, str) or not v.startswith("["):
        return ""
    a = json.loads(v.replace("NaN", "null"))
    if a[0] is None:
        return ""
    return f" [{a[0]:.{nd}f}, {a[1]:.{nd}f}]"


def md_table(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    out += ["| " + " | ".join(str(x) for x in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(out)


def random_mean(t, fam, rung, col):
    v = t[(t.encoder.str.startswith(f"{fam}_rand")) & (t.rung == rung)][col].astype(float)
    return (float(v.mean()), int(len(v))) if len(v) else (np.nan, 0)


def table_main(t, rungs, with_nonlinear=True):
    rows = []
    nl_cols = [c for c in ["scanner_bacc_knn", "scanner_bacc_svm_rbf", "scanner_bacc_mlp"] if c in t]
    for fam in FAMILIES + ["Voxels"]:
        for role in (["pretrained", "random"] if fam != "Voxels" else ["voxels"]):
            for rung in rungs:
                if role == "random":
                    s, n = random_mean(t, fam, rung, "scanner_bacc_linear")
                    if n == 0:
                        continue
                    r = dict(Model=fam, Weights=f"random (mean of {n})" if n > 1 else "random", Stage=RUNG_LABEL[rung],
                             **{"Scanner, linear": f2(s)})
                    if with_nonlinear and nl_cols:
                        r["Scanner, best nonlinear"] = f2(max(random_mean(t, fam, rung, c)[0] for c in nl_cols))
                    r["Identification"] = f2(random_mean(t, fam, rung, "identification")[0])
                    r["Swap index"] = f2(random_mean(t, fam, rung, "ssi")[0])
                    r["Unique person / scanner"] = (f2(random_mean(t, fam, rung, "unique_person")[0]) + " / "
                                                    + f2(random_mean(t, fam, rung, "unique_scanner")[0]))
                    if "icc21_median" in t:
                        r["Median ICC"] = f2(random_mean(t, fam, rung, "icc21_median")[0])
                else:
                    g = t[(t.encoder == fam) & (t.rung == rung)]
                    if g.empty:
                        continue
                    g = g.iloc[0]
                    r = dict(Model=fam, Weights="pretrained" if role == "pretrained" else "none (voxels)",
                             Stage=RUNG_LABEL[rung], **{"Scanner, linear": f2(g.scanner_bacc_linear)})
                    if with_nonlinear and nl_cols:
                        r["Scanner, best nonlinear"] = f2(max(float(g[c]) for c in nl_cols))
                    r["Identification"] = f2(g.identification) + ci(g.get("identification_ci"))
                    r["Swap index"] = f2(g.ssi) + ci(g.get("ssi_ci"))
                    r["Unique person / scanner"] = f2(g.unique_person) + " / " + f2(g.unique_scanner)
                    if "icc21_median" in t:
                        r["Median ICC"] = f2(g.get("icc21_median", np.nan))
                rows.append(r)
    return pd.DataFrame(rows)


def main(ana_a, ana_b, out):
    os.makedirs(out, exist_ok=True)
    key = {}
    T = pd.read_csv(os.path.join(ana_a, "measures_by_encoder_stage.csv"))
    onh = T[T.dataset == "onharmony"]
    chance_id = float(onh.identification_chance.mean())
    n_scanners = 8
    key["chance_scanner_onh"] = 1 / n_scanners
    key["chance_identification_onh"] = chance_id
    parts = []
    tm = table_main(onh, ["R0_raw", "R3_brain", "R4_nyul"])
    parts.append(("table2_main_R0_R3_R4.md", "Table 2. Scanner and person information in each representation (ON-Harmony, "
                  f"120 scans of 20 people on 8 scanners). Chance: scanner 1/8 = 0.125; identification {chance_id:.3f}. "
                  "Brackets: 95% bootstrap intervals over people.", tm))
    parts.append(("tableS1_all_stages.md", "Table S1. All preprocessing stages.", table_main(onh, RUNGS)))
    for _, g in onh.iterrows():
        for c in ["scanner_bacc_linear", "identification", "ssi", "unique_person", "unique_scanner", "icc21_median"]:
            if c in g and pd.notna(g[c]):
                key[f"onh|{g.encoder}|{g.rung}|{c}"] = float(g[c])
    tc = T[T.dataset == "travelling_cohort"]
    if len(tc):
        parts.append(("tableS2_travelling_cohort.md", "Table S2. Replication cohort (10 people, two scanners).",
                      table_main(tc, ["R0_raw", "R3_brain", "R4_nyul"], with_nonlinear=False)))
        for _, g in tc.iterrows():
            key[f"tc|{g.encoder}|{g.rung}|identification"] = float(g.identification)
            key[f"tc|{g.encoder}|{g.rung}|scanner_bacc_linear"] = float(g.scanner_bacc_linear)
    # pre-specified tests
    P = pd.read_csv(os.path.join(ana_a, "prespecified_tests.csv"))
    if ana_b != "-" and os.path.exists(os.path.join(ana_b, "h3_test.csv")):
        h3 = pd.read_csv(os.path.join(ana_b, "h3_test.csv")).iloc[0]
        P = pd.concat([P, pd.DataFrame([dict(hypothesis=h3.hypothesis, encoder="all cells", median_diff=h3.spearman_rho,
                                             p=h3.p_one_sided, n=int(h3.n_cells))])], ignore_index=True)
    P = P.sort_values("hypothesis", kind="stable")
    def eff(r):
        if str(r.hypothesis).startswith("H5") and "onh_diff" in r and pd.notna(r.get("onh_diff")):
            agree = ("no change in one cohort" if (r.median_diff == 0 or r.onh_diff == 0)
                     else ("same sign" if r.sign_agrees else "opposite sign"))
            return f"{r.median_diff:+.3f} (ON-Harmony {r.onh_diff:+.3f}; {agree})"
        return f2(r.median_diff, 3)
    pt = pd.DataFrame(dict(Hypothesis=P.hypothesis, Model=P.encoder,
                           Effect=[eff(r) for _, r in P.iterrows()], n=P.n,
                           p=[("–" if pd.isna(v) else f"{v:.3g}") for v in P.p],
                           **{"p (Holm)": [("–" if pd.isna(v) else f"{v:.3g}") for v in P.get("p_holm", pd.Series([np.nan] * len(P)))]}))
    parts.append(("table3_prespecified.md", "Table 3. Pre-specified tests (Section 3.6). Effect: median paired difference "
                  "(H1, H2), Spearman rho (H3), difference in SD in years (H4), change in the replication cohort (H5).", pt))
    for _, r in P.iterrows():
        key[f"test|{r.hypothesis}|{r.encoder}"] = dict(effect=float(r.median_diff) if pd.notna(r.median_diff) else None,
                                                       p=float(r.p) if pd.notna(r.p) else None,
                                                       p_holm=float(r.p_holm) if "p_holm" in r and pd.notna(r.p_holm) else None,
                                                       n=int(r.n))
    # harmonisation
    hp = os.path.join(ana_a, "embedding_harmonisation.csv")
    if os.path.exists(hp) and os.path.getsize(hp) > 10:
        Hm = pd.read_csv(hp)
        rows = []
        for fam in FAMILIES + ["Voxels"]:
            for rung in ["R0_raw", "R4_nyul"]:
                base = onh[(onh.encoder == fam) & (onh.rung == rung)]
                if base.empty:
                    continue
                b = base.iloc[0]
                rows.append(dict(Model=fam, Stage=RUNG_LABEL[rung], Method="none", **{"Scanner, new people": f2(b.scanner_bacc_linear),
                                 "Identification": f2(b.identification), "Swap index": f2(b.ssi)}))
                for meth, lab in [("combat", "ComBat"), ("inlp", "INLP")]:
                    h = Hm[(Hm.encoder == fam) & (Hm.rung == rung) & (Hm.method == meth)]
                    if len(h):
                        h = h.iloc[0]
                        rows.append(dict(Model=fam, Stage=RUNG_LABEL[rung], Method=lab,
                                         **{"Scanner, new people": f2(h.scanner_bacc_linear), "Identification": f2(h.identification),
                                            "Swap index": f2(h.ssi)}))
                        key[f"harm|{fam}|{rung}|{meth}"] = dict(scanner=float(h.scanner_bacc_linear), ident=float(h.identification))
        parts.append(("table4_harmonisation.md", "Table 4. Removing the scanner from the embeddings (ComBat, INLP) versus "
                      "image-space preprocessing.", pd.DataFrame(rows)))
    # brain age
    bp = os.path.join(ana_a, "brainage_stability.csv")
    if os.path.exists(bp):
        B = pd.read_csv(bp)
        B["rung"] = pd.Categorical(B.rung, RUNGS + ["R3_official"], ordered=True)
        B = B.sort_values("rung")
        parts.append(("table5_brainage.md", "Table 5. BrainIAC brain-age head across scanners (years).",
                      pd.DataFrame({"Stage": [RUNG_LABEL.get(r, r) for r in B.rung], "MAE": B.mae_years.map(f2),
                                    "Mean error": B.bias_years.map(f2), "SD across scanners": B.sd_between_scanners.map(f2),
                                    "SD across rescans": B.sd_rescan.map(f2), "Range across scanners": B.range_between_scanners.map(f2)})))
        for _, r in B.iterrows():
            key[f"brainage|{r.rung}"] = {c: float(r[c]) for c in ["mae_years", "bias_years", "sd_between_scanners", "sd_rescan",
                                                                   "range_between_scanners"]}
    # IXI
    if ana_b != "-" and os.path.exists(os.path.join(ana_b, "ixi_probes.csv")):
        X = pd.read_csv(os.path.join(ana_b, "ixi_probes.csv"))
        X["rung"] = pd.Categorical(X.rung, RUNGS, ordered=True)
        X = X.sort_values(["encoder", "rung"])
        parts.append(("table6_ixi.md", "Table 6. IXI (three hospitals). Hospital decoding (chance 1/3) and the extra error "
                      "when a probe meets a hospital it was not trained on (age in years, sex in balanced accuracy; training sets "
                      "matched in size, age and sex).",
                      pd.DataFrame({"Model": X.encoder, "Stage": [RUNG_LABEL[r] for r in X.rung], "Hospital decoding": X.hospital_bacc.map(f2),
                                    "Age MAE within": X.age_mae_within.map(f2), "Age MAE unseen": X.age_mae_held_out.map(f2),
                                    "Age penalty": X.age_penalty.map(f2), "Sex penalty": X.sex_penalty.map(f2)})))
        for _, r in X.iterrows():
            key[f"ixi|{r.encoder}|{r.rung}"] = dict(hospital=float(r.hospital_bacc), age_penalty=float(r.age_penalty),
                                                    sex_penalty=float(r.sex_penalty))
    pp = os.path.join(ana_a, "scanner_decoding_permutation.csv")
    if os.path.exists(pp) and os.path.getsize(pp) > 10:
        Q = pd.read_csv(pp)
        Q["rung"] = pd.Categorical(Q.rung, RUNGS, ordered=True)
        Q = Q.sort_values(["rung", "encoder"])
        n_perm = int(Q.n_perm.iloc[0])
        parts.append(("tableS3_permutation.md", f"Table S3. Is the scanner still decodable? Within-person label permutation "
                      f"test ({n_perm} permutations, fixed folds; smallest possible p = {1 / (n_perm + 1):.3f}).",
                      pd.DataFrame({"Stage": [RUNG_LABEL[r] for r in Q.rung], "Model": Q.encoder,
                                    "Balanced accuracy": Q.bacc_fixed_folds.map(f2), "Null mean": Q.null_mean.map(f2),
                                    "Null 95th percentile": Q.null_95.map(f2), "p": Q.p_perm.map(lambda v: f"{v:.3f}")})))
        for _, r in Q.iterrows():
            key[f"perm|{r.encoder}|{r.rung}"] = dict(bacc=float(r.bacc_fixed_folds), null95=float(r.null_95), p=float(r.p_perm))
    with open(os.path.join(out, "tables.md"), "w") as f:
        for fn, cap, df in parts:
            body = f"**{cap}**\n\n{md_table(df)}\n"
            open(os.path.join(out, fn), "w").write(body)
            f.write(body + "\n")
    json.dump(key, open(os.path.join(out, "key_numbers.json"), "w"), indent=1)
    print(f"{len(parts)} tables, {len(key)} key numbers -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
