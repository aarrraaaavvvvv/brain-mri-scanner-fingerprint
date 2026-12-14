"""Builds v2_C_reviewer.ipynb: the reviewer-requested GPU runs.
  1. BrainIAC fidelity: the repo's own saved input and features, the brain-age head on the repo's Pixar example,
     all 155 Pixar (ds000228) scans through BrainIAC's registration + HD-BET, and BrainIAC's preprocessing script
     run unchanged on two Pixar scans.
  2. Random-weight twins with seeds 0, 1, 2 for every encoder, and a voxel baseline from each encoder's own input,
     on ON-Harmony + the travelling cohort at every stage (same ladder as notebook A).
Cells for setup, weights and templates are taken from notebook B as it ran (v2_B_ixi.ipynb)."""
import json, os, sys, copy

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_NB = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "v2_B_ixi.ipynb")
OUT_NB = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "v2_C_reviewer.ipynb")
CORE = open(next(p for p in [os.path.join(HERE, "core2.py"), os.path.join(HERE, "..", "core2.py")] if os.path.exists(p))).read()
base = json.load(open(SRC_NB))
cells_b = base["cells"]


def src(i):
    s = cells_b[i]["source"]
    return "".join(s) if isinstance(s, list) else s


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}


SETUP = src(1).replace('NAME = "results_B"', 'NAME = "results_C"')
assert 'NAME = "results_C"' in SETUP
old = "'ds004712': ('https://github.com/OpenNeuroDatasets/ds004712.git', None)}"
assert old in SETUP, "REPOS line changed"
SETUP = SETUP.replace(old, "'ds004712': ('https://github.com/OpenNeuroDatasets/ds004712.git', None), "
                           "'ds000228': ('https://github.com/OpenNeuroDatasets/ds000228.git', "
                           "'dafa3a5237adc54de843ef584ab2261fcd901378')}")
IMPORT, WEIGHTS, TEMPLATES = src(4), src(6), src(8)
assert "import core2 as C" in IMPORT and "DROPBOX_BRAINIAC" in WEIGHTS and "TMP_FROM_MNI" in TEMPLATES

cells = []
cells.append(md(r"""
# v2 · Notebook C — reviewer checks (BrainIAC fidelity, twin seeds, per-model voxel baselines)

**What it does (about 4–4.5 h on a Kaggle T4):**
1. **BrainIAC fidelity.** Compares our BrainIAC input and features with the ones saved in BrainIAC's own repository,
   runs the released brain-age head on the repository's processed Pixar example, and runs all 155 scans of the
   Pixar dataset (OpenNeuro ds000228: 122 children aged 3–12 and 33 adults, one of BrainIAC's external brain-age
   test sets) through BrainIAC's registration + HD-BET and the head.
2. **Twin seeds and voxel baselines.** Rebuilds the notebook-A ladder for ON-Harmony + the travelling cohort and
   embeds every scan at every stage with the four models, **three random-weight twins per model (seeds 0, 1, 2)**,
   and a **voxel baseline made from each model's own input**.
3. Runs **BrainIAC's preprocessing script unchanged** on two Pixar scans (it is slow, so it goes last).

Each part catches its own errors, so a failure in one part does not stop the others.

**How to run:** Settings → Accelerator **GPU T4** · Settings → **Internet on** → **Save Version → Save & Run All (Commit)**.
You can close the tab. When it finishes, open the version → **Output** → download **`results_C.zip`** and send it to me.
"""))
cells.append(code(SETUP))
cells.append(md("## Pipeline code (the same core2.py as notebooks A and B, plus the travelling-cohort subject fix)"))
cells.append(code("%%writefile core2.py\n" + CORE))
cells.append(code(IMPORT))
cells.append(md("## 1. Model weights (official sources only)"))
cells.append(code(WEIGHTS))
cells.append(md("## 2. Templates"))
cells.append(code(TEMPLATES))

cells.append(md(r"""
## 3. BrainIAC fidelity
**3a.** The repository ships one processed FLAIR image together with the model input its own code saved
(`inference/saliency_maps/..._image.nii.gz`) and the backbone features its own code saved (`inference/features/features.csv`).
We recompute both. The repository also ships a processed T1w scan of a Pixar child (`subpixar009_T1w`, age 3.5 years):
we run the brain-age head on it.
"""))
cells.append(code(r'''
FAILED = []
FID = os.path.join(OUT, "fidelity")
os.makedirs(FID, exist_ok=True)
fid = {}
SAMPLE_DIR = os.path.join(BSRC, "data", "sample", "processed")
import traceback


def head_predict(head, paths, batch=4):
    """BrainIAC's validation transform (resize to 96^3, z-score over non-zero voxels) + the released head.
    Returns the head's raw output, which is in months."""
    out = []
    for i in range(0, len(paths), batch):
        x = np.stack([C.brainiac_input(C.load_vol(p)[0]) for p in paths[i:i + batch]])
        with torch.no_grad():
            out.append(head(torch.as_tensor(x).to(DEVICE).float()).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


try:
    ref_in = np.asarray(nib.load(os.path.join(BSRC, "inference", "saliency_maps",
                                              "sample_0000_label_0.00_image.nii.gz")).dataobj, dtype=np.float32)
    x_s = C.brainiac_input(C.load_vol(os.path.join(SAMPLE_DIR, "I10307487_0000.nii.gz"))[0])
    fid["input_max_abs_diff"] = float(np.abs(x_s[0] - ref_in).max())
    ref = pd.read_csv(os.path.join(BSRC, "inference", "features", "features.csv"))
    f_ref = ref[[c for c in ref.columns if c.startswith("Feature_")]].to_numpy(dtype=np.float64)[0]
    enc = C.BrainIACEncoder(CKPT["BrainIAC.ckpt"], store_layers=False)
    for dev in (["cuda", "cpu"] if GPU else ["cpu"]):
        enc.net.to(dev)
        with torch.no_grad():
            f = enc(torch.as_tensor(x_s[None]).to(dev).float())["final"].double().cpu().numpy()[0]
        np.save(os.path.join(FID, f"features_ours_{dev}.npy"), f)
        fid[f"features_{dev}"] = dict(n=int(f_ref.size), r=float(np.corrcoef(f, f_ref)[0, 1]),
                                      max_abs_diff=float(np.abs(f - f_ref).max()),
                                      rel_diff=float(np.linalg.norm(f - f_ref) / np.linalg.norm(f_ref)))
    del enc
    C.release_memory()
    HEAD = C.BrainIACHead(CKPT["brainage.ckpt"]).to(DEVICE)
    p = os.path.join(SAMPLE_DIR, "subpixar009_T1w.nii.gz")
    fid["repo_pixar_example"] = dict(shape=list(nib.load(p).shape),
                                     pred_months=float(head_predict(HEAD, [p])[0]))
except Exception as e:
    FAILED.append("3a fidelity samples")
    C.log(f"3a failed: {e!r}", LOG)
    traceback.print_exc()
json.dump(fid, open(os.path.join(FID, "fidelity.json"), "w"), indent=1)
C.log("3a: " + json.dumps(fid), LOG)
'''))
cells.append(md(r"""
**3b.** All Pixar scans: raw → N4 → BrainIAC's registration to its template → HD-BET (exactly what the paper
calls "BrainIAC's own pipeline"), then the brain-age head. The head is also run on the raw scan, on the registered head
before skull stripping, and on the skull-stripped brain moved into the MNI152NLin2009cAsym 1 mm grid
(the array shape of the repository's processed Pixar example).
"""))
cells.append(code(r'''
S3_PIX = "https://s3.amazonaws.com/openneuro.org/ds000228"
EXACT_IDS = []
try:
    t = time.time()
    pix = pd.read_csv(os.path.join(REPO["ds000228"], "participants.tsv"), sep="\t")
    pix = pix.rename(columns={"participant_id": "subject", "Age": "age", "Gender": "sex", "Child_Adult": "group"})
    pix = pix[["subject", "age", "sex", "group"]].copy()
    pix["scan_id"] = "pixar_" + pix.subject
    pix["url"] = [f"{S3_PIX}/{s}/anat/{s}_T1w.nii.gz" for s in pix.subject]
    pix_paths = C.fetch_files(pix, os.path.join(WORK, "raw_pixar"), workers=8)
    pix.drop(columns=["url"]).to_csv(os.path.join(FID, "pixar_meta.csv"), index=False)
    C.log(f"Pixar: {len(pix)} T1w, {pix.group.value_counts().to_dict()}, ages {pix.age.min():.1f}-{pix.age.max():.1f} "
          f"({time.time() - t:.0f}s)", LOG)
    adults = pix[pix.group == "adult"]
    EXACT_IDS = ["pixar_sub-pixar009"] + adults.iloc[[int(np.argmin(np.abs(adults.age.values - adults.age.median())))]].scan_id.tolist()
    dp = C.ladder_dirs(os.path.join(WORK, "pixar"))
    t = time.time()
    qp = C.run_cpu_stages(pix_paths, dp, MNI, TEMPLATE_TMP, TMP_FROM_MNI, n_proc=NPROC, official_ids=list(pix_paths),
                          keep_r1=False, logf=LOG)
    PIX = [s for s in pix.scan_id if qp[s].get("ok") and os.path.exists(os.path.join(dp["R2_official"], s + ".nii.gz"))]
    C.run_official_skullstrip(PIX, dp, BSRC, WORK, HDBET_DEVICE, LOG)
    PIX = [s for s in PIX if os.path.exists(os.path.join(dp["R3_official"], s + ".nii.gz"))]
    C.log(f"Pixar through BrainIAC's registration + HD-BET: {len(PIX)}/{len(pix)} in {(time.time() - t) / 60:.1f} min", LOG)
    pd.DataFrame([qp[s] for s in pix.scan_id]).to_csv(os.path.join(FID, "pixar_qc.csv"), index=False)

    import ants
    try:
        from templateflow import api as tflow
        ASYM = tflow.get("MNI152NLin2009cAsym", resolution=1, suffix="T1w", desc=None, extension=".nii.gz")
        ASYM = str(ASYM[0] if isinstance(ASYM, list) else ASYM)
    except Exception as e:
        ASYM = None
        C.log(f"MNI152NLin2009cAsym unavailable ({e!r}); the MNI variant uses the Sym grid", LOG)
    ASYM_DIR = os.path.join(WORK, "pixar", "img", "R3_mni_grid")
    os.makedirs(ASYM_DIR, exist_ok=True)
    _fixed_mni = ants.image_read(MNI)
    _fixed_asym = ants.image_read(ASYM) if ASYM else None

    def official_in_mni_grid(sid):
        """R3_official (BrainIAC template grid) carried into MNI space by the fixed template-pair transform, then
        resampled onto the MNI152NLin2009cAsym 1 mm grid. No new registration."""
        dst = os.path.join(ASYM_DIR, sid + ".nii.gz")
        if not os.path.exists(dst):
            img = ants.image_read(os.path.join(dp["R3_official"], sid + ".nii.gz"))
            w = ants.apply_transforms(fixed=_fixed_mni, moving=img, transformlist=TMP_FROM_MNI,
                                      whichtoinvert=[True] * len(TMP_FROM_MNI), interpolator="linear")
            if _fixed_asym is not None:
                w = ants.resample_image_to_target(w, _fixed_asym, interp_type="linear")
            ants.image_write(w, dst)
        return dst

    variants = [("raw", lambda s: os.path.join(dp["R0_raw"], s + ".nii.gz")),
                ("official_registered_head", lambda s: os.path.join(dp["R2_official"], s + ".nii.gz")),
                ("official", lambda s: os.path.join(dp["R3_official"], s + ".nii.gz")),
                ("official_in_mni_grid", official_in_mni_grid)]
    rows = []
    for vname, fn in variants:
        try:
            t = time.time()
            pr = head_predict(HEAD, [fn(s) for s in PIX])
            rows += [dict(scan_id=s, variant=vname, pred_months=float(v)) for s, v in zip(PIX, pr)]
            C.log(f"Pixar head, {vname}: {len(pr)} scans ({time.time() - t:.0f}s)", LOG)
        except Exception as e:
            C.log(f"Pixar variant {vname} failed: {e!r}", LOG)
            traceback.print_exc()
    ph = pd.DataFrame(rows).merge(pix.drop(columns=["url"]), on="scan_id")
    ph["pred_years"] = ph.pred_months / 12.0
    ph["err_years"] = ph.pred_years - ph.age
    ph.to_csv(os.path.join(FID, "pixar_heads.csv"), index=False)

    def _summ(g):
        return pd.Series(dict(n=len(g), MAE_y=np.abs(g.err_years).mean(), bias_y=g.err_years.mean(),
                              r=np.corrcoef(g.pred_years, g.age)[0, 1] if len(g) > 2 else np.nan,
                              pred_min_y=g.pred_years.min(), pred_max_y=g.pred_years.max()))
    summ = pd.concat([ph.groupby(["variant", "group"]).apply(_summ),
                      ph.assign(group="all").groupby(["variant", "group"]).apply(_summ)]).round(2)
    summ.to_csv(os.path.join(FID, "pixar_summary.csv"))
    print(summ)
    C.log("Pixar brain-age summary:\n" + summ.to_string(), LOG)
    ex = "pixar_sub-pixar009"
    if ex in PIX:
        C.montage([os.path.join(SAMPLE_DIR, "subpixar009_T1w.nii.gz"), os.path.join(dp["R0_raw"], ex + ".nii.gz"),
                   os.path.join(dp["R3_official"], ex + ".nii.gz"), official_in_mni_grid(ex)],
                  ["repo example (processed)", "raw", "BrainIAC pipeline (ours)", "same, MNI Asym grid"],
                  os.path.join(FID, "qc_pixar009.png"), ncol=4)
    # free disk: keep only the skull-stripped official images (small) and the raw scans needed in part 5
    for k in ["R0_raw", "R1_n4", "R2_official", "xfm"]:
        shutil.rmtree(dp[k], ignore_errors=True)
    shutil.rmtree(ASYM_DIR, ignore_errors=True)
except Exception as e:
    FAILED.append("3b Pixar")
    C.log(f"3b failed: {e!r}", LOG)
    traceback.print_exc()
'''))

cells.append(md(r"""
## 4. Random-weight twins with three seeds + a voxel baseline from each model's own input
Same data and ladder as notebook A (ON-Harmony 165 scans + travelling cohort 20 scans; R0 raw → R1 N4 → R2 rigid
brain-to-brain registration → R3 HD-BET → R4 Nyúl). The pretrained models are embedded again so that every term of the
decomposition comes from the same images; comparing them with notebook A also checks that the ladder reproduces.
"""))
cells.append(code(r'''
try:
    meta = C.list_onharmony(REPO["ds004712"])
    t = time.time()
    paths = C.fetch_files(meta, os.path.join(WORK, "raw_onh"), workers=8)
    meta["path"] = meta.scan_id.map(paths)
    C.log(f"ON-Harmony: {len(meta)} T1w, {meta.subject.nunique()} people, {meta.scanner.nunique()} scanners "
          f"({time.time() - t:.0f}s)", LOG)
    try:
        t = time.time()
        tc = C.prepare_travelling_cohort(WORK, os.path.join(WORK, "raw_tc"), LOG)
        C.log(f"travelling cohort: {len(tc)} T1w, {tc.subject.nunique()} people ({time.time() - t:.0f}s)", LOG)
    except Exception as e:
        tc = None
        C.log(f"travelling cohort unavailable ({e!r}); continuing with ON-Harmony only", LOG)
    cols = ["dataset", "scan_id", "subject", "scanner", "repeat", "main", "path"]
    allmeta = pd.concat([meta[cols + ["age", "sex"]]] + ([tc[cols]] if tc is not None else []), ignore_index=True)
    allmeta.drop(columns=["path"]).to_csv(os.path.join(OUT, "meta.csv"), index=False)
    print(allmeta.groupby(["dataset", "scanner"]).size())
except Exception as e:
    FAILED.append("4 data")
    C.log(f"4 data failed: {e!r}", LOG)
    traceback.print_exc()
'''))
cells.append(code(r'''
try:
    d = C.ladder_dirs(os.path.join(WORK, "onh"))
    raw_paths = dict(zip(allmeta.scan_id, allmeta.path))
    t = time.time()
    qc, ok_ids = C.run_ladder(raw_paths, d, MNI, MNI_BRAIN_MASK, TEMPLATE_TMP, TMP_FROM_MNI, BSRC, WORK, HDBET_DEVICE,
                              n_proc=NPROC, official_ids=(), keep_r1=True, logf=LOG)
    SIDS = [s for s in allmeta.scan_id if s in set(ok_ids)]
    onh_main = allmeta[(allmeta.dataset == "onharmony") & allmeta.main & allmeta.scan_id.isin(SIDS)].scan_id.tolist()
    scale = C.run_nyul(SIDS, d, n_proc=NPROC, fit_ids=onh_main, logf=LOG, scale_path=os.path.join(OUT, "nyul_scale.npy"))
    qc_df = allmeta[["dataset", "scan_id", "subject", "scanner"]].merge(pd.DataFrame([qc[s] for s in raw_paths]),
                                                                       on="scan_id", how="left")
    qc_df.to_csv(os.path.join(OUT, "qc.csv"), index=False)
    C.log(f"ladder: {len(SIDS)}/{len(raw_paths)} scans in {(time.time() - t) / 60:.1f} min", LOG)
except Exception as e:
    FAILED.append("4 ladder")
    C.log(f"4 ladder failed: {e!r}", LOG)
    traceback.print_exc()
'''))
cells.append(code(r'''
class VoxelPool:
    """Model-free baseline from one model's own input tensor: 12x12x12 average pooling (1,728 values), the same
    recipe as the voxel baseline from BrainIAC's input ('Voxels')."""
    family = "Voxels"

    def __init__(self, inp):
        self.inp = inp
        self.net = torch.nn.Identity()
        self.store_layers = False
        self.info = {"family": "Voxels", "input": inp}

    def __call__(self, x, want_tokens=False):
        v = torch.nn.functional.adaptive_avg_pool3d(x, 12).flatten(1)
        return {"final": v, "final_mean": v}


SEEDS = (0, 1, 2)
FAMS = [("SAM-Med3D", C.SAMMed3DEncoder, "SAM-Med3D", "sam"), ("MedicalNet", C.MedicalNetEncoder, "MedicalNet", "mednet"),
        ("Neuro-SimCLR", C.NeuroSimCLREncoder, "3D-Neuro-SimCLR", "simclr")]


def build_encoders_C():
    E = {"BrainIAC": C.BrainIACEncoder(CKPT["BrainIAC.ckpt"], store_layers=False)}
    for s in SEEDS:
        E[f"BrainIAC_rand{s}"] = C.BrainIACEncoder(None, seed=s, store_layers=False)
    for name, cls, repo, key in FAMS:
        try:
            if key in CKPT:
                E[name] = cls(REPO[repo], CKPT[key], store_layers=False)
            for s in SEEDS:
                E[f"{name}_rand{s}"] = cls(REPO[repo], None, seed=s, store_layers=False)
            E[f"Voxels_{name}"] = VoxelPool(key)
        except Exception as e:
            C.log(f"encoder {name} could not be built ({e!r}); skipped", LOG)
    for k, e in E.items():
        C.log(f"encoder {k}: {e.info}", LOG)
    C.release_memory()
    return E


def save_emb(res, items, name):
    np.savez_compressed(os.path.join(OUT, f"emb_{name}.npz"), **res)
    pd.DataFrame(items, columns=["scan_id", "rung"]).to_csv(os.path.join(OUT, f"items_{name}.csv"), index=False)
    C.log(f"saved emb_{name}.npz ({len(items)} items, {len(res)} arrays)", LOG)


try:
    ENC = build_encoders_C()
    ITEMS = [(s, r) for r in C.RUNGS for s in SIDS]
    t = time.time()
    try:
        res = C.run_embeddings(ENC, d, ITEMS, DEVICE, batch_size=2, workers=NPROC, token_rungs=(), layer_rungs=(),
                               logf=LOG)
    except RuntimeError as e:          # includes torch.cuda.OutOfMemoryError
        if "out of memory" not in str(e).lower():
            raise
        C.log("GPU memory full with every network loaded: embedding one model family at a time", LOG)
        for e_ in ENC.values():
            e_.net.to("cpu")
        torch.cuda.empty_cache()
        res = {}
        for fam in ["BrainIAC", "SAM-Med3D", "MedicalNet", "Neuro-SimCLR"]:
            sub = {k: v for k, v in ENC.items() if k == fam or k.startswith(fam + "_rand") or k == f"Voxels_{fam}"}
            res.update(C.run_embeddings(sub, d, ITEMS, DEVICE, batch_size=2, workers=NPROC, token_rungs=(),
                                        layer_rungs=(), logf=LOG))
            for v in sub.values():
                v.net.to("cpu")
            torch.cuda.empty_cache()
    save_emb(res, ITEMS, "main")
    C.log(f"embeddings in {(time.time() - t) / 60:.1f} min", LOG)
    del res
    C.release_memory()
except Exception as e:
    FAILED.append("4 embeddings")
    C.log(f"4 embeddings failed: {e!r}", LOG)
    traceback.print_exc()
'''))
cells.append(md("### Quick look (the full statistics are computed offline from the saved files)"))
cells.append(code(r'''
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score


def quick_scanner_acc(X, scanner, subject, seed=0):
    """Scanner prediction with whole people held out (one 5-fold repeat; the paper uses 10 repeats)."""
    y = pd.factorize(scanner)[0]
    cv = StratifiedGroupKFold(n_splits=min(5, len(set(subject))), shuffle=True, random_state=seed)
    pred = np.zeros_like(y)
    for tr, te in cv.split(X, y, subject):
        m = make_pipeline(StandardScaler(), PCA(min(32, len(tr) - 1, X.shape[1]), random_state=0),
                          LogisticRegression(C=1.0, max_iter=5000))
        pred[te] = m.fit(X[tr], y[tr]).predict(X[te])
    return balanced_accuracy_score(y, pred)


def quick_identification(X, subject, scanner):
    Z = X - X.mean(0)
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
    S = Z @ Z.T
    subject, scanner = np.asarray(subject), np.asarray(scanner)
    hits = []
    for i in range(len(Z)):
        ok = scanner != scanner[i]
        j = np.where(ok)[0][np.argmax(S[i, ok])]
        hits.append(subject[j] == subject[i])
    return float(np.mean(hits))


try:
    E = np.load(os.path.join(OUT, "emb_main.npz"))
    it = pd.read_csv(os.path.join(OUT, "items_main.csv")).merge(
        allmeta[["scan_id", "dataset", "subject", "scanner", "main"]], on="scan_id")
    reps = sorted({k.split("|")[0] for k in E.files})
    rows = []
    for enc in reps:
        for rung in ["R0_raw", "R3_brain", "R4_nyul"]:
            sel = ((it.rung == rung) & (it.dataset == "onharmony") & it.main).values
            X = E[f"{enc}|final"][sel]
            rows.append(dict(encoder=enc, rung=rung,
                             scanner_bacc=quick_scanner_acc(X, it.scanner[sel].values, it.subject[sel].values),
                             cross_scanner_id=quick_identification(X, it.subject[sel].values, it.scanner[sel].values)))
    quick = pd.DataFrame(rows)
    quick.to_csv(os.path.join(OUT, "quick_look.csv"), index=False)
    print(quick.pivot(index="encoder", columns="rung").round(2).to_string())
except Exception as e:
    FAILED.append("4 quick look")
    C.log(f"quick look failed: {e!r}", LOG)
    traceback.print_exc()
'''))

cells.append(md(r"""
## 5. BrainIAC's preprocessing script, run unchanged, on two Pixar scans
`src/preprocessing/mri_preprocess_3d_simple.py` from the pinned BrainIAC commit (full-resolution N4, SimpleITK
registration to the template, HD-BET). It is slow (over 10 minutes per scan), so it runs last, on the repository's
example child (sub-pixar009) and one adult, with a 75-minute limit. Its output is compared with our re-implementation.
"""))
cells.append(code(r'''
try:
    t = time.time()
    pkg = C.prepare_hdbet(BSRC, WORK)      # BrainIAC's preprocessing folder; only HD-BET's imports are patched
    ex_in, ex_out = os.path.join(WORK, "exact_in"), os.path.join(FID, "exact_out")
    os.makedirs(ex_in, exist_ok=True)
    os.makedirs(ex_out, exist_ok=True)
    for sid in EXACT_IDS:
        shutil.copy(os.path.join(WORK, "raw_pixar", sid + ".nii.gz"),
                    os.path.join(ex_in, sid.replace("pixar_", "") + "_T1w.nii.gz"))
    env = dict(os.environ, PYTHONPATH=pkg + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run([sys.executable, "mri_preprocess_3d_simple.py", "--temp_img", "atlases/temp_head.nii.gz",
                        "--input_dir", ex_in, "--output_dir", ex_out], cwd=pkg, env=env, text=True,
                       capture_output=True, timeout=75 * 60)
    open(os.path.join(FID, "exact_script_log.txt"), "w").write(r.stdout[-20000:] + "\n--- stderr ---\n" + r.stderr[-20000:])
    C.log(f"BrainIAC's script: exit {r.returncode} in {(time.time() - t) / 60:.1f} min; outputs {sorted(os.listdir(ex_out))}", LOG)
    rows = []
    for sid in EXACT_IDS:
        f_exact = os.path.join(ex_out, sid.replace("pixar_", "") + "_T1w_0000.nii.gz")
        f_ours = os.path.join(WORK, "pixar", "img", "R3_official", sid + ".nii.gz")
        row = dict(scan_id=sid, exact_exists=os.path.exists(f_exact))
        if row["exact_exists"]:
            a = C.load_vol(f_exact)[0]
            row.update(exact_shape="x".join(map(str, a.shape)), exact_brain_ml=float((a > 0).sum() / 1000),
                       exact_pred_months=float(head_predict(HEAD, [f_exact])[0]))
            if os.path.exists(f_ours):
                b = C.load_vol(f_ours)[0]
                if a.shape == b.shape:
                    ma, mb = a > 0, b > 0
                    u = ma | mb
                    row.update(dice_vs_ours=float(2 * (ma & mb).sum() / (ma.sum() + mb.sum())),
                               corr_vs_ours=float(np.corrcoef(a[u], b[u])[0, 1]),
                               ours_pred_months=float(head_predict(HEAD, [f_ours])[0]))
        rows.append(row)
    ex_df = pd.DataFrame(rows).merge(pix[["scan_id", "age", "group"]], on="scan_id", how="left")
    ex_df.to_csv(os.path.join(FID, "exact_script_vs_ours.csv"), index=False)
    print(ex_df.to_string())
except Exception as e:
    FAILED.append("5 exact script")
    C.log(f"5 failed: {e!r}", LOG)
    traceback.print_exc()
'''))
cells.append(code(r'''
run_info = dict(name=NAME, minutes=(time.time() - T_START) / 60, python=platform.python_version(), torch=torch.__version__,
                gpu=torch.cuda.get_device_name(0) if GPU else None, failed_parts=FAILED,
                n_scans=len(allmeta) if "allmeta" in globals() else None,
                n_ok=len(SIDS) if "SIDS" in globals() else None,
                n_pixar=len(PIX) if "PIX" in globals() else None,
                repos={k: sh(f"git -C {v} rev-parse HEAD").strip() for k, v in REPO.items()},
                ckpt={k: C.sha256(v) for k, v in CKPT.items()},
                encoders={k: e.info for k, e in ENC.items()} if "ENC" in globals() else {})
json.dump(run_info, open(os.path.join(OUT, "run_info.json"), "w"), indent=1, default=str)
shutil.copy("core2.py", os.path.join(OUT, "core2.py"))
zip_path = shutil.make_archive(OUT, "zip", OUT)
shutil.rmtree(OUT)
print(f"DONE in {run_info['minutes']:.0f} min -> {zip_path} ({os.path.getsize(zip_path) / 1e6:.0f} MB); "
      f"parts that failed: {FAILED or 'none'}")
'''))

nbo = {"cells": cells, "metadata": base.get("metadata", {}), "nbformat": 4, "nbformat_minor": base.get("nbformat_minor", 5)}
os.makedirs(os.path.dirname(OUT_NB), exist_ok=True)
json.dump(nbo, open(OUT_NB, "w"), indent=1)
print("wrote", OUT_NB, len(cells), "cells")
