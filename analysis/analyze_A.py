"""Statistics for notebook A outputs (ON-Harmony + travelling cohort). Usage: python analyze_A.py <results_A dir> <out dir> [--quick]"""
import sys, os, json, glob, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis2 as A

RUNGS = ["R0_raw", "R1_n4", "R2_reg", "R3_brain", "R4_nyul"]
FAMILIES = ["BrainIAC", "SAM-Med3D", "MedicalNet", "Neuro-SimCLR"]


def main(res_dir, out_dir, quick=False):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    n_rep = 3 if quick else 10
    meta = pd.read_csv(os.path.join(res_dir, "meta.csv"))
    E, it = A.load_npz_with_items(os.path.join(res_dir, "emb_main.npz"), os.path.join(res_dir, "items_main.csv"), meta)
    encoders = sorted({k.split("|")[0] for k in E.files})
    pretrained = [f for f in FAMILIES if f in encoders]
    log = open(os.path.join(out_dir, "analysis_log.txt"), "w")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")

    say(f"encoders: {encoders}")
    rows, per_person = [], {}
    for ds in ["onharmony", "travelling_cohort"]:
        dmask = (it.dataset == ds).values
        if not dmask.any():
            continue
        for rung in RUNGS:
            for enc in encoders:
                X_all, m_all = A.get_X(E, it, enc, rung, mask=dmask)
                if X_all is None or len(X_all) < 4:
                    continue
                main = m_all.main.values.astype(bool)
                probes = ("linear",) if (quick or ds != "onharmony") else ("linear", "knn", "svm_rbf", "mlp")
                r = A.evaluate(X_all[main], m_all[main].reset_index(drop=True), X_all, m_all, probes=probes,
                               n_repeats=n_rep if ds == "onharmony" else max(3, n_rep // 2),
                               with_icc=(ds == "onharmony"))
                per_person[(ds, rung, enc)] = {k: r[k] for k in r if k.startswith("_")}
                rows.append(dict(dataset=ds, rung=rung, encoder=enc, n_scans=len(X_all),
                                 **{k: (json.dumps(v) if isinstance(v, tuple) else v) for k, v in r.items() if not k.startswith("_")}))
            say(f"{ds} {rung} done ({time.time() - t0:.0f}s)")
    main_tab = pd.DataFrame(rows)
    main_tab.to_csv(os.path.join(out_dir, "measures_by_encoder_stage.csv"), index=False)

    # ---------------- pre-specified tests (ON-Harmony) ----------------
    tests = []
    for fam in pretrained:
        k2, k3 = ("onharmony", "R2_reg", fam), ("onharmony", "R3_brain", fam)
        if k2 in per_person and k3 in per_person:
            d, p, n = A.paired_one_sided(per_person[k3]["_per_person_identification"],
                                         per_person[k2]["_per_person_identification"])
            tests.append(dict(hypothesis="H1 identification R3 > R2", encoder=fam, median_diff=d, p=p, n=n))
    h1 = [t for t in tests if t["hypothesis"].startswith("H1")]
    for t, padj in zip(h1, A.holm([t["p"] for t in h1])):
        t["p_holm"] = padj
    h2 = []
    for fam in pretrained:
        kp, kr = ("onharmony", "R4_nyul", fam), ("onharmony", "R4_nyul", f"{fam}_rand0")
        if kp in per_person and kr in per_person:
            d, p, n = A.paired_one_sided(per_person[kp]["_per_person_scanner_acc"], per_person[kr]["_per_person_scanner_acc"])
            h2.append(dict(hypothesis="H2 scanner acc pretrained > random at R4", encoder=fam, median_diff=d, p=p, n=n))
    for t, padj in zip(h2, A.holm([t["p"] for t in h2])):
        t["p_holm"] = padj
    tests += h2
    # H5 replication: sign of BrainIAC identification change R0 -> R3 in the travelling cohort
    tab = main_tab.set_index(["dataset", "rung", "encoder"])
    try:
        d_onh = tab.loc[("onharmony", "R3_brain", "BrainIAC"), "identification"] - tab.loc[("onharmony", "R0_raw", "BrainIAC"), "identification"]
        d_tc = tab.loc[("travelling_cohort", "R3_brain", "BrainIAC"), "identification"] - tab.loc[("travelling_cohort", "R0_raw", "BrainIAC"), "identification"]
        n_tc = int(it[(it.dataset == "travelling_cohort")].subject.nunique())
        tests.append(dict(hypothesis="H5 replication: sign of BrainIAC identification change R0->R3", encoder="BrainIAC",
                          median_diff=d_tc, p=np.nan, n=n_tc, onh_diff=d_onh, sign_agrees=bool(np.sign(d_tc) == np.sign(d_onh))))
    except KeyError:
        pass

    # ---------------- H4 brain-age head stability ----------------
    hp = os.path.join(res_dir, "heads.csv")
    if os.path.exists(hp):
        H = pd.read_csv(hp)
        H = H[H.perturbation == "none"].merge(meta[["scan_id", "dataset", "subject", "scanner", "main", "age"]], on="scan_id")
        if "brainage" in H:
            H["pred_y"] = H.brainage / 12.0
            rows_h = []
            for rung, g in H[H.dataset == "onharmony"].groupby("rung"):
                gm = g[g.main]
                within_scanner = []
                for (s, sc), gg in g.groupby(["subject", "scanner"]):
                    if len(gg) > 1:
                        within_scanner.append(dict(subject=s, var_rescan=gg.pred_y.var(ddof=1)))
                # one value per person (pooled over that person's rescan scanners), so the test has one pair per person
                ws = (pd.DataFrame(within_scanner).groupby("subject").var_rescan.mean().pow(0.5).rename("sd_rescan").reset_index()
                      if within_scanner else pd.DataFrame(columns=["subject", "sd_rescan"]))
                bs = gm.groupby("subject").pred_y.std(ddof=1).rename("sd_between")
                ratio = ws.set_index("subject").join(bs).dropna() if len(ws) else pd.DataFrame()
                ratio = ratio[(ratio.sd_rescan > 0) & (ratio.sd_between > 0)] if len(ratio) else ratio
                p = np.nan
                if len(ratio) >= 3:
                    lr = np.log(ratio.sd_between / ratio.sd_rescan)
                    p = A.stats.wilcoxon(lr, alternative="greater").pvalue
                rows_h.append(dict(rung=rung, mae_years=float(np.mean(np.abs(gm.pred_y - gm.age))),
                                   bias_years=float(np.mean(gm.pred_y - gm.age)),
                                   sd_between_scanners=float(bs.mean()), sd_rescan=float(ws.sd_rescan.mean()) if len(ws) else np.nan,
                                   range_between_scanners=float(gm.groupby("subject").pred_y.agg(lambda v: v.max() - v.min()).mean()),
                                   n_rescan_people=int(len(ratio)), p_H4=p))
            ht = pd.DataFrame(rows_h)
            # scanner effect in a linear mixed model: predicted age ~ scanner (fixed) + person (random intercept),
            # first-session scans; likelihood-ratio test against the model without scanner (both fitted by ML)
            mm = []
            for rung, g in H[(H.dataset == "onharmony") & H.main].groupby("rung"):
                try:
                    import statsmodels.formula.api as smf
                    from scipy.stats import chi2
                    full = smf.mixedlm("pred_y ~ C(scanner)", g, groups=g["subject"]).fit(reml=False)
                    null = smf.mixedlm("pred_y ~ 1", g, groups=g["subject"]).fit(reml=False)
                    lr = 2 * (full.llf - null.llf)
                    df_lr = int(g.scanner.nunique() - 1)
                    fe = np.r_[0.0, full.fe_params.values[1:]]          # scanner offsets relative to the first scanner
                    mm.append(dict(rung=rung, scanner_lr=float(lr), scanner_df=df_lr, scanner_p=float(chi2.sf(lr, df_lr)),
                                   scanner_offset_sd_years=float(np.std(fe - fe.mean(), ddof=1)),
                                   scanner_offset_range_years=float(fe.max() - fe.min()),
                                   person_sd_years=float(np.sqrt(full.cov_re.values[0, 0])),
                                   residual_sd_years=float(np.sqrt(full.scale))))
                except Exception as e:  # noqa
                    say(f"mixed model failed for {rung}: {e!r}")
            if mm:
                ht = ht.merge(pd.DataFrame(mm), on="rung", how="left")
            ht.to_csv(os.path.join(out_dir, "brainage_stability.csv"), index=False)
            say(ht.round(3).to_string(index=False))
            r3 = ht[ht.rung == "R3_brain"]
            if len(r3):
                tests.append(dict(hypothesis="H4 brain-age SD between scanners > rescans (R3)", encoder="BrainIAC head",
                                  median_diff=float(r3.sd_between_scanners.iloc[0] - r3.sd_rescan.iloc[0]),
                                  p=float(r3.p_H4.iloc[0]), n=int(r3.n_rescan_people.iloc[0])))
        if "mci" in H:
            H["p_mci"] = 1 / (1 + np.exp(-H.mci))
            flips = H[(H.dataset == "onharmony") & H.main].groupby(["rung", "subject"]).p_mci.agg(lambda v: (v > 0.5).any() and (v <= 0.5).any())
            flips.groupby("rung").mean().rename("share_of_people_with_flipped_MCI_call").to_csv(os.path.join(out_dir, "mci_flips.csv"))
    pd.DataFrame(tests).to_csv(os.path.join(out_dir, "prespecified_tests.csv"), index=False)
    say(pd.DataFrame(tests).round(4).to_string(index=False))

    # ---------------- embedding-level harmonisation (exploratory) ----------------
    rows_h = []
    dmask = (it.dataset == "onharmony").values
    for rung in (["R0_raw", "R4_nyul"] if quick else ["R0_raw", "R2_reg", "R3_brain", "R4_nyul"]):
        for enc in pretrained + ["Voxels"]:
            X_all, m_all = A.get_X(E, it, enc, rung, mask=dmask)
            if X_all is None:
                continue
            main = m_all.main.values.astype(bool)
            for method in ["combat", "inlp"]:
                try:
                    r = A.evaluate_harmonised(X_all, m_all, method, n_repeats=max(3, n_rep // 2))
                    rows_h.append(dict(rung=rung, encoder=enc, method=method,
                                       **{k: (json.dumps(v) if isinstance(v, tuple) else v) for k, v in r.items() if not k.startswith("_")}))
                except Exception as e:  # noqa
                    say(f"harmonisation {method} failed for {enc} {rung}: {e!r}")
        say(f"harmonisation {rung} done ({time.time() - t0:.0f}s)")
    pd.DataFrame(rows_h).to_csv(os.path.join(out_dir, "embedding_harmonisation.csv"), index=False)

    # ---------------- layer-wise (exploratory) ----------------
    rows_l = []
    for enc in encoders:
        for tag in ["L", "T"]:
            keys = sorted([k for k in E.files if k.startswith(f"{enc}|{tag}") and k.split("|")[1][1:].isdigit()])
            for k in keys:
                layer = int(k.split("|")[1][1:])
                for rung in ["R0_raw", "R3_brain", "R4_nyul"]:
                    X_all, m_all = A.get_X(E, it, enc, rung, field=k.split("|")[1], mask=dmask)
                    if X_all is None or len(X_all) < 10:
                        continue
                    main = m_all.main.values.astype(bool)
                    sb, _ = A.scanner_decoding(X_all[main], m_all.scanner[main].values, m_all.subject[main].values, n_repeats=3)
                    idt = A.identification(X_all[main], m_all.subject[main].values, m_all.scanner[main].values)
                    rows_l.append(dict(encoder=enc, feature=tag, layer=layer, rung=rung, scanner_bacc=sb, identification=idt.hit.mean()))
        say(f"layers {enc} done ({time.time() - t0:.0f}s)")
    pd.DataFrame(rows_l).to_csv(os.path.join(out_dir, "layerwise.csv"), index=False)

    # ---------------- official BrainIAC registration vs ANTs (fidelity) ----------------
    po = os.path.join(res_dir, "emb_official.npz")
    if os.path.exists(po):
        Eo, ito = A.load_npz_with_items(po, os.path.join(res_dir, "items_official.csv"), meta)
        rows_o = []
        for enc in sorted({k.split("|")[0] for k in Eo.files}):
            X, m = A.get_X(Eo, ito, enc, "R3_official")
            if X is None:
                continue
            r = A.evaluate(X, m, None, None, probes=("linear",), n_repeats=n_rep, with_icc=False)
            rows_o.append(dict(encoder=enc, **{k: (json.dumps(v) if isinstance(v, tuple) else v) for k, v in r.items() if not k.startswith("_")}))
        pd.DataFrame(rows_o).to_csv(os.path.join(out_dir, "official_pipeline.csv"), index=False)

    # ---------------- perturbations (exploratory): displacement relative to between-person distance ----------------
    rows_p = []
    for pf in sorted(glob.glob(os.path.join(res_dir, "emb_perturb_*.npz"))):
        kind = os.path.basename(pf)[len("emb_perturb_"):-4]
        Ep, itp = A.load_npz_with_items(pf, os.path.join(res_dir, f"items_perturb_{kind}.csv"), meta)
        for enc in encoders:
            key = f"{enc}|final"
            if key not in Ep.files:
                continue
            X0, m0 = A.get_X(E, it, enc, "R3_brain", mask=dmask & it.main.values.astype(bool))
            if X0 is None:
                continue
            Xp = Ep[key].astype(np.float64)
            idx = {s: i for i, s in enumerate(m0.scan_id)}
            sel = [i for i, s in enumerate(itp.scan_id) if s in idx]
            Xp = Xp[sel]
            X0m = X0[[idx[s] for s in itp.scan_id.values[sel]]]
            mu, sd = X0.mean(0), X0.std(0)
            sd[sd < 1e-12] = 1.0
            Z0, Zp = (X0m - mu) / sd, (Xp - mu) / sd
            cos = lambda a, b: 1 - (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
            disp = cos(Z0, Zp)
            Zall = (X0 - mu) / sd
            Zn = Zall / (np.linalg.norm(Zall, axis=1, keepdims=True) + 1e-12)
            D = 1 - Zn @ Zn.T
            subj, scan = m0.subject.values, m0.scanner.values
            between_person_same_scanner = np.median([D[i, j] for i in range(len(D)) for j in range(len(D))
                                                      if i < j and scan[i] == scan[j] and subj[i] != subj[j]])
            same_person_other_scanner = np.median([D[i, j] for i in range(len(D)) for j in range(len(D))
                                                    if i < j and scan[i] != scan[j] and subj[i] == subj[j]])
            rows_p.append(dict(perturbation=kind, encoder=enc, median_displacement=float(np.median(disp)),
                               displacement_vs_between_person=float(np.median(disp) / between_person_same_scanner),
                               real_scanner_change_vs_between_person=float(same_person_other_scanner / between_person_same_scanner)))
    pd.DataFrame(rows_p).to_csv(os.path.join(out_dir, "perturbations.csv"), index=False)
    say(f"ALL DONE in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], quick="--quick" in sys.argv)
