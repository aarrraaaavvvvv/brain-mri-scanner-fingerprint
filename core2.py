"""
core2.py: v2 pipeline for the scanner-fingerprint study.

What it does (all on frozen models, no training):
  * robust preprocessing ladder: R0 raw -> R1 N4 -> R2 ANTs rigid to MNI152NLin2009cSym (also resampled
    to BrainIAC's template grid) -> R3 HD-BET skull strip -> R4 Nyul piecewise-linear standardisation
  * BrainIAC's own released pipeline (SimpleITK rigid to its template + HD-BET) as a fidelity reference
  * four pretrained encoders, each with random-weight twins: BrainIAC (ViT-B, SimCLR), SAM-Med3D-turbo
    (ViT-B, supervised promptable segmentation), MedicalNet ResNet-50 (supervised segmentation, 23
    datasets), 3D-Neuro-SimCLR ResNet-18 (SimCLR on brain MRI), plus a model-free voxel baseline
  * BrainIAC's released downstream heads (brain age, MCI) applied to every scan
  * controlled image perturbations (contrast, noise, blur, bias field, resolution) for the mechanism test
Outputs are embeddings, predictions and QC tables; all statistics are computed afterwards from them.
"""
import os, re, glob, json, time, hashlib, shutil, sys, random, zipfile, tarfile, urllib.request, subprocess
import concurrent.futures as cf_futures
import multiprocessing as mp

os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import nibabel as nib
import SimpleITK as sitk

SEED = 42
RUNGS = ["R0_raw", "R1_n4", "R2_reg", "R3_brain", "R4_nyul"]
S3_ONH = "https://s3.amazonaws.com/openneuro.org/ds004712"
DROPBOX_BRAINIAC = ("https://www.dropbox.com/scl/fo/i51xt63roognvt7vuslbl/AG99uZljziHss5zJz4HiFis"
                    "?rlkey=9w55le6tslwxlfz6c0viylmjb&st=b9cnvwh8&dl=1")
URL_SAM = "https://huggingface.co/blueyo0/SAM-Med3D/resolve/main/sam_med3d_turbo.pth"
URL_MEDNET = "https://huggingface.co/TencentMedicalNet/MedicalNet-Resnet50/resolve/main/resnet_50_23dataset.pth"
URL_SIMCLR = "https://github.com/emilykaczmarek/3D-Neuro-SimCLR/releases/download/v1.0.0/simclr_3d_brain_foundation.tar"
URL_MNI_ZIP = "http://www.bic.mni.mcgill.ca/~vfonov/icbm/2009/mni_icbm152_nlin_sym_09c_nifti.zip"
URL_ZENODO_TC = "https://zenodo.org/records/18769049/files/bids_root.zip?download=1"
URL_IXI_T1 = "http://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-T1.tar"
URL_IXI_XLS = "http://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI.xls"


def set_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def log(msg, path=None):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if path:
        with open(path, "a") as f:
            f.write(line + "\n")


BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36",
    "Accept": "*/*", "Accept-Language": "en-US,en;q=0.9"}


def _url_variants(url):
    """Zenodo answers some cloud machines with 403 on /records/.../files/...; its API route is an alternative."""
    out = [url]
    m = re.match(r"https://zenodo\.org/records/(\d+)/files/([^?]+)", url)
    if m:
        out += [f"https://zenodo.org/api/records/{m.group(1)}/files/{m.group(2)}/content",
                f"https://zenodo.org/record/{m.group(1)}/files/{m.group(2)}?download=1"]
    return out


def download(url, dst, tries=5, min_bytes=1):
    if os.path.exists(dst) and os.path.getsize(dst) >= min_bytes:
        return dst
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    tmp = dst + ".part"
    errors = []
    for u in _url_variants(url):
        for k in range(tries):
            try:
                req = urllib.request.Request(u, headers=BROWSER_HEADERS)
                with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                    shutil.copyfileobj(r, f, length=1 << 22)
                if os.path.getsize(tmp) < min_bytes:
                    raise RuntimeError(f"file too small ({os.path.getsize(tmp)} bytes)")
                os.replace(tmp, dst)
                return dst
            except Exception as e:  # noqa
                errors.append(f"{u}: {e}")
                if "403" in str(e) or "404" in str(e):
                    break           # a refusal will not change on retry; try the next route
                time.sleep(3 * (k + 1))
        if shutil.which("curl"):    # last resort per route: curl, which some servers treat differently
            r = subprocess.run(["curl", "-fsSL", "--retry", "3", "-A", BROWSER_HEADERS["User-Agent"], "-o", tmp, u],
                               capture_output=True, text=True)
            if r.returncode == 0 and os.path.exists(tmp) and os.path.getsize(tmp) >= min_bytes:
                os.replace(tmp, dst)
                return dst
            errors.append(f"curl {u}: {r.stderr.strip()[:120]}")
    raise RuntimeError(f"download failed {url}: " + " | ".join(errors[-4:]))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------
# 1. Datasets
# ----------------------------------------------------------------------------------------------
def list_onharmony(ds_git_dir):
    rows = []
    for p in sorted(glob.glob(os.path.join(ds_git_dir, "sub-*/ses-*/anat/*_T1w.nii.gz"))):
        rel = os.path.relpath(p, ds_git_dir)
        m = re.search(r"(sub-[0-9]+)_ses-([A-Z]+[0-9])([A-Z]+)([0-9]{3})_T1w", rel)
        scanner = m.group(2) + m.group(3)
        rows.append(dict(dataset="onharmony", rel=rel, url=f"{S3_ONH}/{rel}", subject=m.group(1),
                         scanner=scanner, site=m.group(2)[:3], repeat=int(m.group(4)),
                         scan_id="onh_" + os.path.basename(rel).replace("_T1w.nii.gz", "")))
    meta = pd.DataFrame(rows)
    parts = pd.read_csv(os.path.join(ds_git_dir, "participants.tsv"), sep="\t")
    meta = meta.merge(parts.rename(columns={"participant_id": "subject"})[["subject", "age", "sex"]],
                      on="subject", how="left")
    meta["main"] = meta["repeat"] == 1
    return meta


def fetch_files(meta, raw_dir, workers=8):
    os.makedirs(raw_dir, exist_ok=True)
    jobs = {r.scan_id: (r.url, os.path.join(raw_dir, r.scan_id + ".nii.gz")) for r in meta.itertuples()}
    with cf_futures.ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(download, u, d, 5, 10000) for u, d in jobs.values()]
        for f in cf_futures.as_completed(futs):
            f.result()
    for sid, (u, d) in jobs.items():
        nib.load(d).header  # readable NIfTI
    return {sid: d for sid, (u, d) in jobs.items()}


def prepare_travelling_cohort(work_dir, raw_dir, logf=None):
    """Butry et al. 2026 travelling cohort (Zenodo 18769049, CC BY 4.0): 10 people, Siemens Prisma 3T and
    Philips Achieva 3T. Extracts only the T1w images (and their JSON sidecars) from the BIDS zip."""
    os.makedirs(raw_dir, exist_ok=True)
    zpath = os.path.join(work_dir, "tc_bids_root.zip")
    done = os.path.join(raw_dir, "_index.csv")
    if os.path.exists(done):
        return pd.read_csv(done)
    download(URL_ZENODO_TC, zpath, min_bytes=10_000_000)
    rows = []
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
        t1 = [n for n in names if re.search(r"(^|/)anat/[^/]*_T1w\.nii(\.gz)?$", n)]
        log(f"travelling cohort: {len(t1)} T1w files in zip", logf)
        for n in t1:
            sub = re.search(r"(sub-[A-Za-z0-9]+)", n).group(1)
            ses_m = re.search(r"(ses-[A-Za-z0-9]+)", n)
            ses = ses_m.group(1) if ses_m else "ses-NA"
            run_m = re.search(r"(run-[0-9]+)", n)
            sid = "tc_" + os.path.basename(n).split(".nii")[0].replace("_T1w", "")
            dst = os.path.join(raw_dir, sid + ".nii.gz")
            with z.open(n) as src:
                data = src.read()
            if n.endswith(".nii"):
                img = nib.Nifti1Image.from_bytes(data)
                nib.save(img, dst)
            else:
                open(dst, "wb").write(data)
            side = n.split(".nii")[0] + ".json"
            info = {}
            if side in names:
                try:
                    info = json.loads(z.read(side))
                except Exception:  # noqa
                    info = {}
            vendor = str(info.get("Manufacturer", "")).strip()
            model = str(info.get("ManufacturersModelName", "")).strip()
            rows.append(dict(dataset="travelling_cohort", scan_id=sid, subject="tc_" + re.sub(r"[PS]$", "", sub), session=ses,
                             run=run_m.group(1) if run_m else "", vendor=vendor, model=model, path=dst))
    meta = pd.DataFrame(rows)
    # scanner = vendor+model when sidecars exist, otherwise the session label
    meta["scanner"] = np.where((meta.vendor + meta.model).str.len() > 0,
                               (meta.vendor + " " + meta.model).str.strip(), meta.session)
    meta = meta.sort_values(["subject", "scanner", "session", "run"]).reset_index(drop=True)
    meta["repeat"] = meta.groupby(["subject", "scanner"]).cumcount() + 1
    meta["main"] = meta["repeat"] == 1
    meta.to_csv(done, index=False)
    os.remove(zpath)
    return meta


def prepare_ixi(work_dir, raw_dir, logf=None):
    """IXI (CC BY-SA 3.0): ~580 healthy adults, 3 London hospitals (Guy's Philips 1.5T, Hammersmith
    Philips 3T, IOP GE 1.5T). Returns metadata with hospital, age and sex."""
    os.makedirs(raw_dir, exist_ok=True)
    done = os.path.join(raw_dir, "_index.csv")
    if os.path.exists(done):
        return pd.read_csv(done)
    tpath = os.path.join(work_dir, "IXI-T1.tar")
    download(URL_IXI_T1, tpath, min_bytes=100_000_000)
    with tarfile.open(tpath) as t:
        t.extractall(raw_dir)
    os.remove(tpath)
    rows = []
    for p in sorted(glob.glob(os.path.join(raw_dir, "IXI*-T1.nii.gz"))):
        m = re.search(r"IXI(\d+)-(Guys|HH|IOP)-\d+-T1", os.path.basename(p))
        rows.append(dict(dataset="ixi", ixi_id=int(m.group(1)), scanner=m.group(2), path=p,
                         scan_id="ixi_" + os.path.basename(p).replace("-T1.nii.gz", "")))
    meta = pd.DataFrame(rows)
    xls = download(URL_IXI_XLS, os.path.join(work_dir, "IXI.xls"), min_bytes=1000)
    d = pd.read_excel(xls)
    col_id = [c for c in d.columns if c.strip().upper() == "IXI_ID"][0]
    col_age = [c for c in d.columns if c.strip().upper() == "AGE"][0]
    col_sex = [c for c in d.columns if c.strip().upper().startswith("SEX")][0]
    demo = d.rename(columns={col_id: "ixi_id", col_age: "age", col_sex: "sex_id"})[["ixi_id", "age", "sex_id"]]
    demo = demo.dropna(subset=["age"]).groupby("ixi_id").first().reset_index()
    meta = meta.merge(demo, on="ixi_id", how="left")
    meta["sex"] = meta.sex_id.map({1: "M", 2: "F"})
    meta["subject"] = meta.scan_id
    meta["repeat"] = 1
    meta["main"] = True
    meta.to_csv(done, index=False)
    return meta


# ----------------------------------------------------------------------------------------------
# 2. Templates
# ----------------------------------------------------------------------------------------------
def get_mni_template(work_dir, logf=None):
    """MNI152NLin2009cSym 1 mm head (the space 3D-Neuro-SimCLR was trained in)."""
    out = os.path.join(work_dir, "templates", "mni152nlin2009csym_t1_1mm.nii.gz")
    if os.path.exists(out):
        return out
    os.makedirs(os.path.dirname(out), exist_ok=True)
    try:
        from templateflow import api as tflow
        p = tflow.get("MNI152NLin2009cSym", resolution=1, suffix="T1w", desc=None, extension=".nii.gz")
        p = p[0] if isinstance(p, list) else p
        shutil.copy(str(p), out)
        log(f"MNI template from TemplateFlow: {p}", logf)
        return out
    except Exception as e:  # noqa
        log(f"TemplateFlow failed ({e}); trying the MNI website zip", logf)
    zp = download(URL_MNI_ZIP, os.path.join(work_dir, "templates", "mni09c.zip"), min_bytes=1_000_000)
    with zipfile.ZipFile(zp) as z:
        name = [n for n in z.namelist() if n.endswith("mni_icbm152_t1_tal_nlin_sym_09c.nii")][0]
        img = nib.Nifti1Image.from_bytes(z.read(name))
        nib.save(img, out)
    log("MNI template from the MNI website zip", logf)
    return out


def template_pair_transform(tmp_path, mni_path, out_prefix, tmp_mask=None, mni_mask=None):
    """Rigid transform from BrainIAC's template grid to MNI space (computed once). Composed with each scan's
    MNI registration as [tmp_from_mni, scan_fwd], which we verified on a synthetic rigidly moved image
    (NCC 0.991 against the template-resampled reference, versus 0.950 for the reversed order).
    With brain masks, the two templates are aligned brain to brain (skull and neck play no part)."""
    import ants
    f, m = ants.image_read(tmp_path), ants.image_read(mni_path)
    if tmp_mask and mni_mask:
        f = f * ants.image_read(tmp_mask)
        m = m * ants.image_read(mni_mask)
    reg = ants.registration(fixed=f, moving=m, type_of_transform="Rigid", random_seed=SEED, outprefix=out_prefix)
    return list(reg["fwdtransforms"])


# ----------------------------------------------------------------------------------------------
# 3. Preprocessing
# ----------------------------------------------------------------------------------------------
def _save_like(arr, ref_nifti_path_or_img, dst, dtype=np.float32):
    ref = nib.load(ref_nifti_path_or_img) if isinstance(ref_nifti_path_or_img, str) else ref_nifti_path_or_img
    nib.save(nib.Nifti1Image(arr.astype(dtype), ref.affine), dst)


def to_int16(arr, mask=None):
    """Store intensities compactly; every downstream step is invariant to a positive linear rescale."""
    a = np.asarray(arr, dtype=np.float32)
    ref = a[mask > 0] if mask is not None and np.any(mask > 0) else a[a > 0] if np.any(a > 0) else a
    hi = float(np.percentile(ref, 99.9)) if ref.size else 1.0
    hi = hi if hi > 0 else 1.0
    return np.clip(a / hi * 16000.0, -32000, 32000).astype(np.int16)


def r0_canonical(src, dst):
    img = nib.as_closest_canonical(nib.load(src))
    data = np.asarray(img.dataobj, dtype=np.float32)
    if data.ndim == 4:
        data = data[..., 0]
    nib.save(nib.Nifti1Image(to_int16(data), img.affine), dst)
    return dict(shape0="x".join(map(str, data.shape)), zooms0="x".join(f"{z:.2f}" for z in img.header.get_zooms()[:3]))


def r1_n4(src, dst, shrink=4, n_iter=(50, 50, 50, 50)):
    """ITK N4 (the algorithm ANTs uses), fitted on a 4x shrunk image with an Otsu head mask, applied at full
    resolution. BrainIAC's own call runs N4 unmasked at full resolution, which took >10 min per scan."""
    sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(1)
    img = sitk.ReadImage(src, sitk.sitkFloat32)
    mask = sitk.OtsuThreshold(img, 0, 1, 200)
    small = sitk.Shrink(img, [shrink] * 3)
    small_mask = sitk.Shrink(mask, [shrink] * 3)
    n4 = sitk.N4BiasFieldCorrectionImageFilter()
    n4.SetMaximumNumberOfIterations(list(n_iter))
    n4.Execute(small, small_mask)
    out = img / sitk.Exp(n4.GetLogBiasFieldAsImage(img))
    a = sitk.GetArrayFromImage(out)
    o = sitk.GetImageFromArray(to_int16(a))
    o.CopyInformation(img)
    sitk.WriteImage(o, dst, True)
    return {}


def otsu_mask(path):
    img = sitk.ReadImage(path, sitk.sitkFloat32)
    m = sitk.BinaryFillhole(sitk.OtsuThreshold(img, 0, 1, 200))
    m = sitk.BinaryMorphologicalClosing(m, [2, 2, 2])
    return sitk.GetArrayFromImage(m).transpose(2, 1, 0).astype(np.uint8)  # back to nibabel (x,y,z) order


def _ants_write_int16(img, dst):
    """Write an ANTs image as a compact int16 NIfTI (ANTs itself writes float32, ~3x larger)."""
    import ants
    tmp = dst[:-7] + ".f32.nii.gz"
    ants.image_write(img, tmp)
    im = nib.load(tmp)
    a = np.asarray(im.dataobj, dtype=np.float32)
    nib.save(nib.Nifti1Image(to_int16(np.maximum(a, 0.0)), im.affine), dst)
    os.remove(tmp)


def r2_ants(src_n4, dst_mni, dst_tmp, mni_path, tmp_path, tmp_from_mni, xfm_dir):
    """ANTs rigid (6 dof, Mattes MI, 4-level pyramid, default convergence) to MNI152NLin2009cSym, and the
    same image resampled into BrainIAC's template grid by composing the fixed MNI->template transform."""
    import ants
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
    fixed = ants.image_read(mni_path)
    moving = ants.image_read(src_n4).astype("float32")
    sid = os.path.basename(dst_mni).replace(".nii.gz", "")
    reg = ants.registration(fixed=fixed, moving=moving, type_of_transform="Rigid", random_seed=SEED,
                            outprefix=os.path.join(xfm_dir, sid + "_"))
    w = reg["warpedmovout"]
    _ants_write_int16(w, dst_mni)
    tmp = ants.image_read(tmp_path)
    w2 = ants.apply_transforms(fixed=tmp, moving=moving, transformlist=list(tmp_from_mni) + list(reg["fwdtransforms"]),
                               interpolator="linear")
    _ants_write_int16(w2, dst_tmp)
    # QC: normalised cross-correlation with the template inside the template's head
    f = fixed.numpy(); m = w.numpy()
    sel = f > np.percentile(f, 60)
    ncc = float(np.corrcoef(f[sel], m[sel])[0, 1])
    return dict(reg_ncc_mni=ncc)


def _centroid_mm(mask_img):
    a = mask_img.numpy() > 0.5
    if not a.any():
        return np.full(3, np.nan)
    idx = np.argwhere(a).mean(0)
    return np.asarray(mask_img.origin) + np.asarray(mask_img.direction) @ (idx * np.asarray(mask_img.spacing))


def r2r3_brain(src_n4, native_mask, sid, d, mni_path, mni_mask_path, tmp_path, tmp_from_mni, xfm_dir):
    """R2 and R3 in one step. The rigid transform (6 dof, Mattes MI, 4-level pyramid, centre-of-mass start) is
    estimated between the brain-extracted scan (HD-BET on the bias-corrected native image) and the
    brain-extracted template, so neck, skull and scalp, which differ between scanners and fields of view, cannot
    pull the alignment. R2 = the whole bias-corrected head under that transform; R3 = R2 inside the scan's own
    brain mask carried by the same transform. Both are written in MNI space and in BrainIAC's template grid."""
    import ants
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
    fixed = ants.image_read(mni_path)
    fmask = ants.image_read(mni_mask_path)
    head = ants.image_read(src_n4).astype("float32")
    nmask = ants.image_read(native_mask)
    reg = ants.registration(fixed=fixed * fmask, moving=head * nmask, type_of_transform="Rigid", random_seed=SEED,
                            outprefix=os.path.join(xfm_dir, sid + "_"))
    fwd = list(reg["fwdtransforms"])
    tmp = ants.image_read(tmp_path)
    out = {}
    for grid, ref, tl in [("mni", fixed, fwd), ("tmp", tmp, list(tmp_from_mni) + fwd)]:
        w = ants.apply_transforms(fixed=ref, moving=head, transformlist=tl, interpolator="linear")
        wm = ants.apply_transforms(fixed=ref, moving=nmask, transformlist=tl, interpolator="linear")
        mk = (wm.numpy() > 0.5)
        aff = nib.load(mni_path if grid == "mni" else tmp_path).affine
        _ants_write_int16(w, os.path.join(d[f"R2_{grid}"], sid + ".nii.gz"))
        a = np.maximum(w.numpy(), 0.0)
        p3 = os.path.join(d[f"R3_{grid}"], sid + ".nii.gz")
        # ANTs and nibabel share voxel order for images written by ANTs; reuse the R2 file's affine for safety
        aff = nib.load(os.path.join(d[f"R2_{grid}"], sid + ".nii.gz")).affine
        nib.save(nib.Nifti1Image(to_int16(np.where(mk, a, 0.0), mk), aff), p3)
        nib.save(nib.Nifti1Image(mk.astype(np.uint8), aff), p3[:-7] + "_mask.nii.gz")
        if grid == "mni":
            f = fixed.numpy(); fm = fmask.numpy() > 0.5
            out["ncc_brain"] = float(np.corrcoef(f[fm], a[fm])[0, 1])
            out["dice_brain"] = dice(mk, fm)
            cm = _centroid_mm(wm); ct = _centroid_mm(fmask)
            out["centroid_offset_mm"] = float(np.linalg.norm(cm - ct))
            out["centroid_dz_mm"] = float((cm - ct)[2])
    return out


def r2_brainiac_official(src_n4, dst, template_path, seed=SEED):
    """BrainIAC's released registration (SimpleITK rigid, Mattes MI, 1% sampling, gradient descent)."""
    sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(1)
    fixed = sitk.ReadImage(template_path, sitk.sitkFloat32)
    sp, sz = fixed.GetSpacing(), fixed.GetSize()
    fixed = sitk.Resample(fixed, [int(round(sz[i] * sp[i])) for i in range(3)], sitk.Transform(), sitk.sitkLinear,
                          fixed.GetOrigin(), (1.0, 1.0, 1.0), fixed.GetDirection(), 0.0, sitk.sitkFloat32)
    moving = sitk.ReadImage(src_n4, sitk.sitkFloat32)
    init = sitk.CenteredTransformInitializer(fixed, moving, sitk.Euler3DTransform(),
                                             sitk.CenteredTransformInitializerFilter.GEOMETRY)
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.01, seed)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsGradientDescent(learningRate=1.0, numberOfIterations=100, convergenceMinimumValue=1e-6,
                                      convergenceWindowSize=10)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2, 1])
    reg.SetSmoothingSigmasPerLevel([2, 1, 0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(init)
    tx = reg.Execute(fixed, moving)
    out = sitk.Resample(moving, fixed, tx, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    o = sitk.GetImageFromArray(to_int16(np.maximum(sitk.GetArrayFromImage(out), 0.0)))
    o.CopyInformation(out)
    sitk.WriteImage(o, dst, True)
    return dict(official_reg_metric=float(reg.GetMetricValue()), official_reg_iters=int(reg.GetOptimizerIteration()))


def prepare_hdbet(brainiac_src_dir, work_dir):
    """BrainIAC's bundled HD-BET ('fast' weights), patched for current Python, PyTorch and NumPy."""
    dst = os.path.join(work_dir, "hdbet_pkg")
    if not os.path.isdir(dst):
        shutil.copytree(os.path.join(brainiac_src_dir, "preprocessing"), dst)
    run_py = os.path.join(dst, "HD_BET", "run.py")
    s = open(run_py).read()
    if "import imp\n" in s:
        s = s.replace("import imp\n", "import importlib.util\n")
        s = s.replace("cf = imp.load_source('cf', config_file)",
                      "_spec = importlib.util.spec_from_file_location('cf', config_file); "
                      "cf = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(cf)")
        s = s.replace("torch.load(p, map_location=lambda storage, loc: storage)",
                      "torch.load(p, map_location=lambda storage, loc: storage, weights_only=False)")
        open(run_py, "w").write(s)
    dl_py = os.path.join(dst, "HD_BET", "data_loading.py")
    s = open(dl_py).read()
    bad = "np.any(np.array(seg_old_size) != np.array(dct['size'])[[2, 1, 0]])"
    if bad in s:
        open(dl_py, "w").write(s.replace(bad, "np.any(np.array(seg_old_size.shape) != np.array(dct['size'])[[2, 1, 0]])"))
    if dst not in sys.path:
        sys.path.insert(0, dst)
    return dst


def hdbet(srcs, dsts, device):
    from HD_BET.run import run_hd_bet
    todo = [(s, d) for s, d in zip(srcs, dsts) if not os.path.exists(d[:-7] + "_mask.nii.gz")]
    if todo:
        run_hd_bet([t[0] for t in todo], [t[1] for t in todo], mode="fast", device=device, postprocess=True,
                   do_tta=False, keep_mask=True, overwrite=True)


def apply_mask_and_store(img_path, mask_path, dst):
    img = nib.load(img_path)
    a = np.asarray(img.dataobj, dtype=np.float32)
    m = np.asarray(nib.load(mask_path).dataobj) > 0
    out = np.where(m, a, 0.0)
    nib.save(nib.Nifti1Image(to_int16(out, m), img.affine), dst)


def transfer_mask_mni_to_tmp(mask_mni_path, dst, tmp_path, tmp_from_mni):
    import ants
    m = ants.image_read(mask_mni_path)
    t = ants.image_read(tmp_path)
    w = ants.apply_transforms(fixed=t, moving=m, transformlist=list(tmp_from_mni), interpolator="nearestNeighbor")
    nib.save(nib.Nifti1Image((w.numpy() > 0.5).astype(np.uint8), nib.load(tmp_path).affine), dst)


def dice(a, b):
    a = a > 0; b = b > 0
    return float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))


# Nyul & Udupa piecewise-linear standardisation (landmarks 1, 10, ..., 90, 99th percentiles in the brain)
NYUL_P = np.array([1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 99], dtype=float)


def nyul_landmarks(path, mask_path):
    a = np.asarray(nib.load(path).dataobj, dtype=np.float32)
    m = np.asarray(nib.load(mask_path).dataobj) > 0
    return np.percentile(a[m], NYUL_P)


def nyul_scale_from_landmarks(lands, smin=1.0, smax=100.0):
    lands = np.asarray(lands, dtype=float)
    lo, hi = lands[:, :1], lands[:, -1:]
    return np.mean(smin + (lands - lo) / np.maximum(hi - lo, 1e-6) * (smax - smin), axis=0)


def nyul_apply(path, mask_path, scale, dst):
    """Map the image's own landmark percentiles onto the shared standard scale (piecewise linear, linear
    extrapolation at both ends). Brain voxels are kept strictly positive so that later 'non-zero'
    normalisations still treat them as brain."""
    img = nib.load(path)
    a = np.asarray(img.dataobj, dtype=np.float32)
    m = np.asarray(nib.load(mask_path).dataobj) > 0
    lm = np.percentile(a[m], NYUL_P)
    lm = np.maximum.accumulate(lm + np.arange(len(lm)) * 1e-6)
    out = np.interp(a, lm, scale)
    lo, hi = a < lm[0], a > lm[-1]
    out[lo] = scale[0] + (a[lo] - lm[0]) * (scale[1] - scale[0]) / max(lm[1] - lm[0], 1e-6)
    out[hi] = scale[-1] + (a[hi] - lm[-1]) * (scale[-1] - scale[-2]) / max(lm[-1] - lm[-2], 1e-6)
    out = np.where(m, np.maximum(out, 0.1), 0.0)
    nib.save(nib.Nifti1Image(to_int16(out, m), img.affine), dst)
    shutil.copy(mask_path, dst[:-7] + "_mask.nii.gz")
    return dst


def _nyul_job(args):
    return nyul_apply(*args)


def _landmark_job(args):
    return nyul_landmarks(*args)


def _cpu_chain(args):
    """R0 -> R1 for one scan, plus BrainIAC's official registration if asked. With head_reg=True also the old
    head-to-head ANTs R2 (kept only for the registration check notebook)."""
    sid, raw, d, mni_path, tmp_path, tmp_from_mni, xfm_dir, official, keep_r1 = args[:9]
    head_reg = args[9] if len(args) > 9 else False
    t0 = time.time()
    qc_json = os.path.join(xfm_dir, sid + "_qc.json")
    out = {"scan_id": sid}
    if os.path.exists(qc_json):   # resumed run: keep the QC numbers measured the first time
        try:
            out.update(json.load(open(qc_json)))
        except Exception:  # noqa
            pass
    p0 = os.path.join(d["R0_raw"], sid + ".nii.gz")
    p1 = os.path.join(d["R1_n4"], sid + ".nii.gz")
    p2m = os.path.join(d["R2_mni"], sid + ".nii.gz")
    p2t = os.path.join(d["R2_tmp"], sid + ".nii.gz")
    po = os.path.join(d["R2_official"], sid + ".nii.gz")
    try:
        if not os.path.exists(p0):
            out.update(r0_canonical(raw, p0))
        need_r2 = head_reg and not (os.path.exists(p2m) and os.path.exists(p2t))
        need_off = official and not os.path.exists(po)
        if (need_r2 or need_off or keep_r1) and not os.path.exists(p1):
            t1 = time.time(); r1_n4(p0, p1); out["n4_sec"] = time.time() - t1
        if need_r2:
            t1 = time.time()
            out.update(r2_ants(p1, p2m, p2t, mni_path, tmp_path, tmp_from_mni, xfm_dir))
            out["ants_sec"] = time.time() - t1
        if need_off:
            out.update(r2_brainiac_official(p1, po, tmp_path))
        if not keep_r1 and os.path.exists(p1):
            os.remove(p1)
        out["ok"] = True
    except Exception as e:  # noqa
        out["ok"] = False
        out["error"] = repr(e)[:300]
    out["cpu_sec"] = out.get("cpu_sec", 0.0) + time.time() - t0
    if out["ok"]:
        json.dump({k: v for k, v in out.items() if k != "ok"}, open(qc_json, "w"))
    return out


def ladder_dirs(work_dir):
    d = {k: os.path.join(work_dir, "img", k) for k in
         ["R0_raw", "R1_n4", "R2_mni", "R2_tmp", "R3_mni", "R3_tmp", "R4_mni", "R4_tmp", "R2_official", "R3_official",
          "hdbet_mni", "hdbet_native", "xfm"]}
    for v in d.values():
        os.makedirs(v, exist_ok=True)
    return d


def run_cpu_stages(raw_paths, d, mni_path, tmp_path, tmp_from_mni, n_proc=4, official_ids=(), keep_r1=True,
                   logf=None, head_reg=False):
    """Stage 1 on CPU: R0 and R1 for every scan (+ BrainIAC's official registration for official_ids)."""
    official_ids = set(official_ids)
    jobs = [(sid, raw, d, mni_path, tmp_path, tmp_from_mni, d["xfm"], sid in official_ids, keep_r1, head_reg)
            for sid, raw in raw_paths.items()]
    qc = {}
    log(f"R0-R1{' + official registration' if official_ids else ''} for {len(jobs)} scans on {n_proc} processes", logf)
    t0 = time.time()
    with cf_futures.ProcessPoolExecutor(n_proc, mp_context=mp.get_context("spawn")) as ex:
        for i, res in enumerate(ex.map(_cpu_chain, jobs)):
            qc[res["scan_id"]] = res
            if (i + 1) % 25 == 0 or i + 1 == len(jobs):
                log(f"  stage 1 done {i + 1}/{len(jobs)} ({(time.time() - t0) / 60:.1f} min)", logf)
    bad = [k for k, v in qc.items() if not v.get("ok")]
    if bad:
        log(f"  {len(bad)} scans failed stage 1 and are dropped, e.g. {bad[:3]}: {qc[bad[0]].get('error')}", logf)
    return qc


def run_native_skullstrip(sids, d, brainiac_src_dir, work_dir, device, logf=None):
    """HD-BET on each bias-corrected native scan; keeps only the mask (used to register and to make R3)."""
    log(f"HD-BET on {len(sids)} native bias-corrected scans", logf)
    prepare_hdbet(brainiac_src_dir, work_dir)
    hdbet([os.path.join(d["R1_n4"], s + ".nii.gz") for s in sids],
          [os.path.join(d["hdbet_native"], s + ".nii.gz") for s in sids], device)
    vols = {}
    for s in sids:
        im = os.path.join(d["hdbet_native"], s + ".nii.gz")
        if os.path.exists(im):
            os.remove(im)
        mp_ = os.path.join(d["hdbet_native"], s + "_mask.nii.gz")
        if os.path.exists(mp_):
            m = nib.load(mp_)
            vols[s] = float((np.asarray(m.dataobj) > 0).sum() * np.prod(m.header.get_zooms()[:3]) / 1000.0)
    return vols


def _reg_job(args):
    sid, d, mni_path, mni_mask, tmp_path, tmp_from_mni = args
    t0 = time.time()
    qc_json = os.path.join(d["xfm"], sid + "_reg_qc.json")
    if os.path.exists(qc_json) and all(os.path.exists(os.path.join(d[k], sid + ".nii.gz"))
                                       for k in ["R2_mni", "R2_tmp", "R3_mni", "R3_tmp"]):
        out = json.load(open(qc_json)); out.update(scan_id=sid, ok=True)
        return out
    out = {"scan_id": sid}
    try:
        out.update(r2r3_brain(os.path.join(d["R1_n4"], sid + ".nii.gz"),
                              os.path.join(d["hdbet_native"], sid + "_mask.nii.gz"), sid, d, mni_path, mni_mask,
                              tmp_path, tmp_from_mni, d["xfm"]))
        out["reg_sec"] = time.time() - t0
        out["ok"] = True
        json.dump({k: v for k, v in out.items() if k not in ("ok", "scan_id")}, open(qc_json, "w"))
    except Exception as e:  # noqa
        out["ok"] = False
        out["error"] = repr(e)[:300]
    return out


def run_registration(sids, d, mni_path, mni_mask, tmp_path, tmp_from_mni, n_proc=4, keep_r1=True, logf=None):
    """Stage 2 on CPU: brain-to-brain rigid registration, writing R2 and R3 (MNI and BrainIAC grids)."""
    jobs = [(s, d, mni_path, mni_mask, tmp_path, tmp_from_mni) for s in sids]
    log(f"R2-R3: brain-to-brain registration of {len(jobs)} scans on {n_proc} processes", logf)
    t0, qc = time.time(), {}
    with cf_futures.ProcessPoolExecutor(n_proc, mp_context=mp.get_context("spawn")) as ex:
        for i, res in enumerate(ex.map(_reg_job, jobs)):
            qc[res["scan_id"]] = res
            if (i + 1) % 25 == 0 or i + 1 == len(jobs):
                log(f"  registered {i + 1}/{len(jobs)} ({(time.time() - t0) / 60:.1f} min)", logf)
    bad = [k for k, v in qc.items() if not v.get("ok")]
    if bad:
        log(f"  {len(bad)} scans failed registration and are dropped, e.g. {bad[:3]}: {qc[bad[0]].get('error')}", logf)
    if not keep_r1:
        for s in sids:
            p1 = os.path.join(d["R1_n4"], s + ".nii.gz")
            if os.path.exists(p1):
                os.remove(p1)
    return qc


def run_official_skullstrip(off_ids, d, brainiac_src_dir, work_dir, device, logf=None):
    if not off_ids:
        return
    log(f"R3 official: HD-BET on {len(off_ids)} images registered with BrainIAC's own procedure", logf)
    prepare_hdbet(brainiac_src_dir, work_dir)
    hdbet([os.path.join(d["R2_official"], s + ".nii.gz") for s in off_ids],
          [os.path.join(d["R3_official"], s + ".nii.gz") for s in off_ids], device)


def consistency_qc(d, meta_df, grid="mni"):
    """Travelling-heads registration check: a person's brain should land in the same place on every scanner.
    Per scan: mean Dice of its R3 brain mask with the masks of the same person's other scans, and mean correlation
    of the R3 images inside the union of the two masks."""
    rows = []
    for subj, g in meta_df.groupby("subject"):
        ids = [s for s in g.scan_id if os.path.exists(os.path.join(d[f"R3_{grid}"], s + "_mask.nii.gz"))]
        M = {s: np.asarray(nib.load(os.path.join(d[f"R3_{grid}"], s + "_mask.nii.gz")).dataobj) > 0 for s in ids}
        I = {s: np.asarray(nib.load(os.path.join(d[f"R3_{grid}"], s + ".nii.gz")).dataobj, dtype=np.float32) for s in ids}
        for s in ids:
            dl, cl = [], []
            for t in ids:
                if t == s:
                    continue
                dl.append(dice(M[s], M[t]))
                u = M[s] | M[t]
                cl.append(float(np.corrcoef(I[s][u], I[t][u])[0, 1]))
            rows.append(dict(scan_id=s, subject=subj, same_person_dice=np.mean(dl) if dl else np.nan,
                             same_person_corr=np.mean(cl) if cl else np.nan))
    return pd.DataFrame(rows)


def montage_person(paths, titles, mni_mask_path, out_png):
    """One column per scan; axial, coronal and sagittal mid-slices with the template brain outline in red."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tm = np.asarray(nib.load(mni_mask_path).dataobj) > 0 if mni_mask_path else None
    n = len(paths)
    fig, axes = plt.subplots(3, n, figsize=(1.9 * n, 5.8), squeeze=False)
    for j, (p, t) in enumerate(zip(paths, titles)):
        a = np.asarray(nib.load(p).dataobj, dtype=np.float32)
        vmax = np.percentile(a[a > 0], 99) if (a > 0).any() else 1
        cx, cy, cz = [s // 2 for s in a.shape]
        for i, (sl, ms) in enumerate([(a[:, :, cz], None if tm is None else tm[:, :, cz]),
                                      (a[:, cy, :], None if tm is None else tm[:, cy, :]),
                                      (a[cx, :, :], None if tm is None else tm[cx, :, :])]):
            ax = axes[i, j]
            ax.imshow(np.rot90(sl), cmap="gray", vmin=0, vmax=vmax)
            if ms is not None and ms.shape == sl.shape:
                ax.contour(np.rot90(ms.astype(float)), levels=[0.5], colors="red", linewidths=0.6)
            ax.axis("off")
            if i == 0:
                ax.set_title(t, fontsize=6)
    plt.tight_layout()
    plt.savefig(out_png, dpi=90)
    plt.close(fig)


def run_skullstrip(sids, d, tmp_path, tmp_from_mni, brainiac_src_dir, work_dir, device, official_ids=(), logf=None):
    log(f"R3: HD-BET on {len(sids)} MNI-space images", logf)
    prepare_hdbet(brainiac_src_dir, work_dir)
    hdbet([os.path.join(d["R2_mni"], s + ".nii.gz") for s in sids],
          [os.path.join(d["hdbet_mni"], s + ".nii.gz") for s in sids], device)
    vols = {}
    for s in sids:
        mm = os.path.join(d["hdbet_mni"], s + "_mask.nii.gz")
        p3m = os.path.join(d["R3_mni"], s + ".nii.gz")
        if not os.path.exists(p3m):
            apply_mask_and_store(os.path.join(d["R2_mni"], s + ".nii.gz"), mm, p3m)
            shutil.copy(mm, p3m[:-7] + "_mask.nii.gz")
        p3t = os.path.join(d["R3_tmp"], s + ".nii.gz")
        if not os.path.exists(p3t):
            mt = p3t[:-7] + "_mask.nii.gz"
            transfer_mask_mni_to_tmp(mm, mt, tmp_path, tmp_from_mni)
            apply_mask_and_store(os.path.join(d["R2_tmp"], s + ".nii.gz"), mt, p3t)
        m = np.asarray(nib.load(mm).dataobj) > 0
        vols[s] = float(m.sum() * np.prod(nib.load(mm).header.get_zooms()[:3]) / 1000.0)
        hd_img = os.path.join(d["hdbet_mni"], s + ".nii.gz")
        if os.path.exists(hd_img):
            os.remove(hd_img)  # the masked copy lives in R3_mni
    off = [s for s in sids if s in set(official_ids)]
    if off:
        log(f"R3 official: HD-BET on {len(off)} images registered with BrainIAC's own procedure", logf)
        hdbet([os.path.join(d["R2_official"], s + ".nii.gz") for s in off],
              [os.path.join(d["R3_official"], s + ".nii.gz") for s in off], device)
    return vols


def run_nyul(sids, d, n_proc=4, fit_ids=None, logf=None, scale_path=None):
    """R4. The standard scale is learned without labels from fit_ids (default: all scans)."""
    fit_ids = list(fit_ids) if fit_ids is not None else list(sids)
    with cf_futures.ProcessPoolExecutor(n_proc, mp_context=mp.get_context("spawn")) as ex:
        lands = list(ex.map(_landmark_job, [(os.path.join(d["R3_mni"], s + ".nii.gz"),
                                             os.path.join(d["R3_mni"], s + "_mask.nii.gz")) for s in fit_ids]))
    scale = nyul_scale_from_landmarks(lands)
    if scale_path:
        np.save(scale_path, scale)
    log(f"R4: Nyul scale learned from {len(fit_ids)} skull-stripped images: {np.round(scale, 1).tolist()}", logf)
    jobs = []
    for s in sids:
        for g in ["mni", "tmp"]:
            dst = os.path.join(d[f"R4_{g}"], s + ".nii.gz")
            if not os.path.exists(dst):
                jobs.append((os.path.join(d[f"R3_{g}"], s + ".nii.gz"), os.path.join(d[f"R3_{g}"], s + "_mask.nii.gz"),
                             scale, dst))
    with cf_futures.ProcessPoolExecutor(n_proc, mp_context=mp.get_context("spawn")) as ex:
        list(ex.map(_nyul_job, jobs))
    return scale


def registration_qc(d, sids, mni_path, mni_brain_mask_path):
    """Per scan: NCC with the MNI template inside the template's brain mask, Dice of the scan's brain mask with
    the template's brain mask, and brain volume."""
    t = np.asarray(nib.load(mni_path).dataobj, dtype=np.float32)
    tm = np.asarray(nib.load(mni_brain_mask_path).dataobj) > 0
    rows = []
    for s in sids:
        a = np.asarray(nib.load(os.path.join(d["R2_mni"], s + ".nii.gz")).dataobj, dtype=np.float32)
        mp_ = os.path.join(d["R3_mni"], s + "_mask.nii.gz")
        m = np.asarray(nib.load(mp_).dataobj) > 0 if os.path.exists(mp_) else None
        rows.append(dict(scan_id=s, ncc_brain=float(np.corrcoef(t[tm], a[tm])[0, 1]),
                         dice_brain=dice(m, tm) if m is not None else np.nan))
    return pd.DataFrame(rows)


def montage(paths, titles, out_png, ncol=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(paths)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.2 * ncol, 2.4 * nrow))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, p, t in zip(np.atleast_1d(axes).ravel(), paths, titles):
        a = np.asarray(nib.load(p).dataobj, dtype=np.float32)
        sl = np.rot90(a[:, :, a.shape[2] // 2])
        ax.imshow(sl, cmap="gray", vmin=0, vmax=np.percentile(a[a > 0], 99) if (a > 0).any() else 1)
        ax.set_title(t, fontsize=7)
    plt.tight_layout()
    plt.savefig(out_png, dpi=80)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
# 4. Loading a (scan, stage) pair and building every encoder's input
# ----------------------------------------------------------------------------------------------
def stage_paths(d, sid, rung):
    """Returns {'native'|'mni'|'tmp': (image, mask or None)} for one scan at one stage."""
    if rung == "R0_raw":
        return {"native": (os.path.join(d["R0_raw"], sid + ".nii.gz"), None)}
    if rung == "R1_n4":
        return {"native": (os.path.join(d["R1_n4"], sid + ".nii.gz"), None)}
    if rung == "R2_reg":
        return {"mni": (os.path.join(d["R2_mni"], sid + ".nii.gz"), None),
                "tmp": (os.path.join(d["R2_tmp"], sid + ".nii.gz"), None)}
    if rung in ("R3_brain", "R4_nyul"):
        k = "R3" if rung == "R3_brain" else "R4"
        return {g: (os.path.join(d[f"{k}_{g}"], sid + ".nii.gz"), os.path.join(d[f"{k}_{g}"], sid + "_mask.nii.gz"))
                for g in ["mni", "tmp"]}
    if rung == "R3_official":
        p = os.path.join(d["R3_official"], sid + ".nii.gz")
        return {"tmp": (p, p[:-7] + "_mask.nii.gz")}
    raise ValueError(rung)


def load_vol(path):
    img = nib.load(path)
    return np.asarray(img.dataobj, dtype=np.float32), np.array(img.header.get_zooms()[:3], dtype=float)


def _resize(a, shape, mode="trilinear"):
    import torch
    import torch.nn.functional as F
    t = torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32)[None, None]
    if mode == "nearest":
        return F.interpolate(t, size=tuple(shape), mode="nearest")[0, 0].numpy()
    return F.interpolate(t, size=tuple(shape), mode="trilinear", align_corners=False)[0, 0].numpy()


def head_mask_np(a):
    """Otsu foreground of an unstripped head (for encoders that standardise within a mask)."""
    img = sitk.GetImageFromArray(a.astype(np.float32))
    m = sitk.BinaryFillhole(sitk.OtsuThreshold(img, 0, 1, 200))
    return sitk.GetArrayFromImage(m).astype(np.uint8)


def brainiac_input(a):
    """BrainIAC's validation transform: trilinear resize to 96^3 + z-score over non-zero voxels."""
    from monai.transforms import Resize, NormalizeIntensity
    x = Resize((96, 96, 96), mode="trilinear")(a[None])
    x = NormalizeIntensity(nonzero=True, channel_wise=True)(x)
    return np.asarray(x, dtype=np.float32)


def sam_input(a, zooms, mask=None):
    """SAM-Med3D: resample to 1.5 mm, crop/pad 128^3 around the foreground centre, z-score over x > 0."""
    new_shape = [max(int(round(a.shape[i] * zooms[i] / 1.5)), 8) for i in range(3)]
    r = _resize(a, new_shape)
    fg = r > 0 if mask is None else _resize(mask.astype(np.float32), new_shape, "nearest") > 0
    c = np.array(np.nonzero(fg)).mean(1).round().astype(int) if fg.any() else np.array(new_shape) // 2
    out = np.zeros((128, 128, 128), np.float32)
    src_lo = [c[i] - 64 for i in range(3)]
    sl_src, sl_dst = [], []
    for i in range(3):
        lo, hi = src_lo[i], src_lo[i] + 128
        a_lo, a_hi = max(lo, 0), min(hi, new_shape[i])
        sl_src.append(slice(a_lo, a_hi)); sl_dst.append(slice(a_lo - lo, a_lo - lo + (a_hi - a_lo)))
    out[tuple(sl_dst)] = r[tuple(sl_src)]
    v = out[out > 0]
    if v.size:
        out = (out - v.mean()) / max(v.std(), 1e-6)
    return out[None]


def mednet_input(a):
    """MedicalNet's loader: crop to the bounding box of voxels that differ from the corner value
    ('drop_invalid_range'), resize to 128^3, normalise with the mean/sd of voxels > 0. The background is left at 0
    rather than MedicalNet's random-noise fill, so identical scans give identical embeddings."""
    idx = np.nonzero(a != a[0, 0, 0])
    if len(idx[0]):
        lo = [int(i.min()) for i in idx]; hi = [int(i.max()) + 1 for i in idx]
        a = a[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    r = _resize(a, (128, 128, 128))
    v = r[r > 0]
    out = np.where(r > 0, (r - v.mean()) / max(v.std(), 1e-6), 0.0) if v.size else r
    return out[None].astype(np.float32)


def simclr_input(a, mask, grid):
    """3D-Neuro-SimCLR: (x,y,z) -> (z,y,x), crop [10:160, 19:211, 1:] in MNI152NLin2009cSym 1 mm space,
    standardise within the mask. Images outside MNI space are resized to the same 150x192x192 input."""
    t = np.transpose(a, (2, 1, 0))
    mt = np.transpose(mask, (2, 1, 0)).astype(np.float32)
    if grid == "mni" and t.shape == (193, 229, 193):
        t = t[10:160, 19:211, 1:]; mt = mt[10:160, 19:211, 1:]
    else:
        t = _resize(t, (150, 192, 192)); mt = _resize(mt, (150, 192, 192), "nearest")
    m = mt > 0
    v = t[m]
    out = np.where(m, (t - v.mean()) / max(v.std(), 1e-6), 0.0) if v.size else t
    return out[None].astype(np.float32)


PERTURBATIONS = ["gamma_0.8", "gamma_1.25", "noise_3pct", "blur_1mm", "bias_15pct", "lowres_2.4mm"]


def perturb(a, mask, zooms, kind, seed=SEED):
    """Controlled image changes applied inside the brain mask of a skull-stripped image."""
    from scipy.ndimage import gaussian_filter
    m = mask > 0
    p99 = np.percentile(a[m], 99) if m.any() else a.max()
    x = a.copy()
    if kind.startswith("gamma"):
        g = float(kind.split("_")[1])
        x[m] = (np.clip(a[m] / p99, 0, None) ** g) * p99
    elif kind == "noise_3pct":
        rng = np.random.default_rng(seed)
        x[m] = a[m] + rng.normal(0, 0.03 * p99, m.sum())
    elif kind == "blur_1mm":
        x = np.where(m, gaussian_filter(a, sigma=[1.0 / z for z in zooms]), 0.0)
    elif kind == "bias_15pct":
        g = np.linspace(-1, 1, a.shape[0])[:, None, None]
        x = np.where(m, a * (1 + 0.15 * g), 0.0)
    elif kind == "lowres_2.4mm":
        small = [max(int(round(a.shape[i] * zooms[i] / 2.4)), 8) for i in range(3)]
        x = np.where(m, _resize(_resize(a, small), a.shape), 0.0)
    else:
        raise ValueError(kind)
    return np.where(m, np.maximum(x, 0.0), 0.0).astype(np.float32)


def build_inputs(paths, rung, perturbation=None):
    """All encoder inputs for one (scan, stage). paths = stage_paths(...)."""
    out = {}
    if "native" in paths:
        a, z = load_vol(paths["native"][0])
        hm = head_mask_np(a)
        bi = brainiac_input(a)
        out.update(brainiac=bi, sam=sam_input(a, z, hm), mednet=mednet_input(a), simclr=simclr_input(a, hm, "native"))
        return out
    if "tmp" in paths:
        a, z = load_vol(paths["tmp"][0])
        m = (np.asarray(nib.load(paths["tmp"][1]).dataobj) > 0) if paths["tmp"][1] else None
        if perturbation and m is not None:
            a = perturb(a, m, z, perturbation)
        out["brainiac"] = brainiac_input(a)
    if "mni" in paths:
        a, z = load_vol(paths["mni"][0])
        m = (np.asarray(nib.load(paths["mni"][1]).dataobj) > 0).astype(np.uint8) if paths["mni"][1] else None
        if perturbation and m is not None:
            a = perturb(a, m > 0, z, perturbation)
        mm = m if m is not None else head_mask_np(a)
        out.update(sam=sam_input(a, z, mm), mednet=mednet_input(a), simclr=simclr_input(a, mm, "mni"))
    return out


class StageDataset:
    def __init__(self, d, items, perturbation=None):
        self.d, self.items, self.perturbation = d, items, perturbation  # items: list of (sid, rung)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        sid, rung = self.items[i]
        x = build_inputs(stage_paths(self.d, sid, rung), rung, self.perturbation)
        return {"i": i, **{k: v for k, v in x.items()}}


# ----------------------------------------------------------------------------------------------
# 5. Encoders
# ----------------------------------------------------------------------------------------------
def _load_module(name, path):
    import importlib.util, types
    sys.modules.setdefault("torchvision", sys.modules.get("torchvision") or types.ModuleType("torchvision"))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class BrainIACEncoder:
    family, inp = "BrainIAC", "brainiac"

    def __init__(self, ckpt=None, seed=0, store_layers=True):
        import torch
        from monai.networks.nets import ViT
        torch.manual_seed(seed)
        self.net = ViT(in_channels=1, img_size=(96, 96, 96), patch_size=(16, 16, 16), hidden_size=768, mlp_dim=3072,
                       num_layers=12, num_heads=12)
        self.store_layers = store_layers
        self.info = {"family": self.family, "pretrained": ckpt is not None, "seed": seed}
        if ckpt:
            st = torch.load(ckpt, map_location="cpu", weights_only=False)
            st = st.get("state_dict", st)
            sd = {k[len("backbone."):]: v for k, v in st.items() if k.startswith("backbone.")}
            res = self.net.load_state_dict(sd, strict=False)
            miss = [k for k in res.missing_keys if "norm_cross_attn" not in k]
            assert not miss, f"BrainIAC weights incomplete: {miss[:5]}"
            self.info.update(n_tensors_loaded=len(sd), n_missing_unused=len(res.missing_keys), sha256=sha256(ckpt))
        self.net.eval()

    def __call__(self, x, want_tokens=False):
        import torch
        out, hs = self.net(x)
        r = {"final": out[:, 0], "final_mean": out.mean(1)}
        if self.store_layers:
            r["layers"] = [h.mean(1) for h in hs]
            r["layers_tok0"] = [h[:, 0] for h in hs]
        if want_tokens:  # 6x6x6 patch tokens pooled to a 3x3x3 grid of regions
            t = out.reshape(out.shape[0], 6, 6, 6, out.shape[-1]).permute(0, 4, 1, 2, 3)
            r["regions"] = torch.nn.functional.avg_pool3d(t, 2).flatten(2).transpose(1, 2)  # (B, 27, 768)
        return r


class SAMMed3DEncoder:
    family, inp = "SAM-Med3D", "sam"

    def __init__(self, repo, ckpt=None, seed=0, store_layers=True):
        import torch
        from functools import partial
        mod = _load_module("sam_ie3d", os.path.join(repo, "segment_anything", "modeling", "image_encoder3D.py"))
        torch.manual_seed(seed)
        self.net = mod.ImageEncoderViT3D(depth=12, embed_dim=768, img_size=128, mlp_ratio=4,
                                         norm_layer=partial(torch.nn.LayerNorm, eps=1e-6), num_heads=12, patch_size=16,
                                         qkv_bias=True, use_rel_pos=True, global_attn_indexes=[2, 5, 8, 11],
                                         window_size=14, out_chans=384)
        self.store_layers = store_layers
        self.info = {"family": self.family, "pretrained": ckpt is not None, "seed": seed}
        if ckpt:
            st = torch.load(ckpt, map_location="cpu", weights_only=False)
            for k in ("model_state_dict", "state_dict", "model"):
                if isinstance(st, dict) and k in st and isinstance(st[k], dict):
                    st = st[k]
                    break
            sd = {}
            for k, v in st.items():
                k2 = k.replace("module.", "")
                if k2.startswith("image_encoder."):
                    sd[k2[len("image_encoder."):]] = v
            assert sd, f"no image_encoder.* tensors in the SAM-Med3D checkpoint; first keys: {list(st)[:5]}"
            res = self.net.load_state_dict(sd, strict=False)
            assert not res.missing_keys, f"SAM-Med3D weights incomplete: {res.missing_keys[:5]}"
            self.info.update(n_tensors_loaded=len(sd), unexpected=len(res.unexpected_keys), sha256=sha256(ckpt))
        self.net.eval()
        self._acts = []
        for blk in self.net.blocks:
            blk.register_forward_hook(lambda m, i, o: self._acts.append(o.flatten(1, 3).mean(1)))

    def __call__(self, x, want_tokens=False):
        self._acts = []
        y = self.net(x)  # neck output (B, 384, 8, 8, 8)
        r = {"final": y.mean((2, 3, 4)), "final_mean": self._acts[-1]}
        if self.store_layers:
            r["layers"] = list(self._acts)
        return r


class ResNetEncoderBase:
    def _hook(self):
        self._acts = {}
        for n in ["layer1", "layer2", "layer3", "layer4"]:
            getattr(self.net, n).register_forward_hook(lambda m, i, o, n=n: self._acts.__setitem__(n, o.mean((2, 3, 4))))

    def __call__(self, x, want_tokens=False):
        self.net(x)
        L = [self._acts[n] for n in ["layer1", "layer2", "layer3", "layer4"]]
        r = {"final": L[-1], "final_mean": L[-1]}
        if self.store_layers:
            r["layers"] = L
        return r


class MedicalNetEncoder(ResNetEncoderBase):
    family, inp = "MedicalNet", "mednet"

    def __init__(self, repo, ckpt=None, seed=0, store_layers=True):
        import torch
        mod = _load_module("mednet_resnet", os.path.join(repo, "models", "resnet.py"))
        torch.manual_seed(seed)
        self.net = mod.resnet50(sample_input_D=128, sample_input_H=128, sample_input_W=128, num_seg_classes=2,
                                shortcut_type="B", no_cuda=True)
        self.net.conv_seg = torch.nn.Identity()
        self.store_layers = store_layers
        self.info = {"family": self.family, "pretrained": ckpt is not None, "seed": seed}
        if ckpt:
            st = torch.load(ckpt, map_location="cpu", weights_only=False)
            st = st.get("state_dict", st)
            sd = {k.replace("module.", ""): v for k, v in st.items()
                  if not k.replace("module.", "").startswith("conv_seg")}
            res = self.net.load_state_dict(sd, strict=False)
            assert not res.missing_keys, f"MedicalNet weights incomplete: {res.missing_keys[:5]}"
            self.info.update(n_tensors_loaded=len(sd), sha256=sha256(ckpt))
        self.net.eval()
        self._hook()


class NeuroSimCLREncoder(ResNetEncoderBase):
    family, inp = "Neuro-SimCLR", "simclr"

    def __init__(self, repo, ckpt=None, seed=0, store_layers=True):
        import torch
        mod = _load_module("simclr_resnet", os.path.join(repo, "simclr", "modules", "resnet.py"))
        torch.manual_seed(seed)
        self.net = mod.resnet18(spatial_dims=3, n_input_channels=1, num_classes=0)
        self.net.fc = torch.nn.Identity()
        self.store_layers = store_layers
        self.info = {"family": self.family, "pretrained": ckpt is not None, "seed": seed}
        if ckpt:
            raw = torch.load(ckpt, map_location="cpu", weights_only=False)
            st = raw.get("model_state_dict", raw)
            sd = {}
            for k, v in st.items():
                k2 = k.replace("module.", "")
                if k2.startswith("encoder.") and not k2.startswith("encoder.fc."):
                    sd[k2[len("encoder."):]] = v
            res = self.net.load_state_dict(sd, strict=False)
            miss = [k for k in res.missing_keys if not k.startswith("fc.")]
            assert not miss, f"Neuro-SimCLR weights incomplete: {miss[:5]}"
            self.info.update(n_tensors_loaded=len(sd), sha256=sha256(ckpt), epoch=int(raw.get("epoch", -1)))
        self.net.eval()
        self._hook()


def voxel_features(brainiac_batch):
    import torch.nn.functional as F
    return F.adaptive_avg_pool3d(brainiac_batch, 12).flatten(1)


def _mp_kwargs(workers):
    """Loader workers are started with 'spawn' so they do not inherit (and copy-on-write) the parent's memory,
    which holds every encoder; forked workers multiplied memory use several-fold in testing."""
    return {"multiprocessing_context": "spawn"} if workers and workers > 0 else {}


def release_memory():
    import gc, ctypes
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # noqa
        pass


def _worker_init(_):
    import torch
    torch.set_num_threads(1)
    sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(1)


def _collate(b):
    import torch
    out = {"i": [x["i"] for x in b]}
    for k in b[0]:
        if k != "i":
            out[k] = torch.as_tensor(np.stack([x[k] for x in b]))
    return out


def _f16(t):
    return np.clip(t.float().cpu().numpy(), -6e4, 6e4).astype(np.float16)


def run_embeddings(encoders, d, items, device, out_path=None, batch_size=2, workers=4, perturbation=None,
                   token_rungs=(), layer_rungs=("R0_raw", "R3_brain", "R4_nyul"), logf=None):
    """encoders: dict name -> encoder. Returns (and optionally saves) {'<name>|<field>': array over items}.
    Fields: final, final_mean (float32), L01.. (layer token means), T01.. (BrainIAC layer token 0), regions."""
    import torch
    from torch.utils.data import DataLoader
    for e in encoders.values():
        e.net.to(device)
    ds = StageDataset(d, items, perturbation)
    dl = DataLoader(ds, batch_size=batch_size, num_workers=workers, collate_fn=_collate, worker_init_fn=_worker_init,
                    persistent_workers=False, **_mp_kwargs(workers))
    res = {}
    n = len(items)
    t0 = time.time()

    def put(key, idx, val, dtype):
        if key not in res:
            res[key] = np.full((n,) + tuple(val.shape[1:]), np.nan, dtype)
        res[key][idx] = val

    with torch.no_grad():
        for bi, b in enumerate(dl):
            idx = b["i"]
            rungs = [items[i][1] for i in idx]
            lay = [k for k, rr in enumerate(rungs) if rr in layer_rungs]
            tok = [k for k, rr in enumerate(rungs) if rr in token_rungs]
            for name, enc in encoders.items():
                if enc.inp not in b:
                    continue
                x = b[enc.inp].to(device).float()
                r = enc(x, want_tokens=bool(tok))
                put(f"{name}|final", idx, r["final"].float().cpu().numpy(), np.float32)
                put(f"{name}|final_mean", idx, r["final_mean"].float().cpu().numpy(), np.float32)
                if lay:
                    for tag, field in (("L", "layers"), ("T", "layers_tok0")):
                        for li, lv in enumerate(r.get(field, [])):
                            put(f"{name}|{tag}{li + 1:02d}", [idx[k] for k in lay], _f16(lv[lay]), np.float16)
                if tok and "regions" in r:
                    put(f"{name}|regions", [idx[k] for k in tok], _f16(r["regions"][tok]), np.float16)
            put("Voxels|final", idx, voxel_features(b["brainiac"]).numpy(), np.float32)
            if (bi + 1) % 25 == 0 or (bi + 1) * batch_size >= n:
                log(f"  embedded {min((bi + 1) * batch_size, n)}/{n} ({time.time() - t0:.0f}s)", logf)
    if out_path:
        np.savez_compressed(out_path, **res)
    return res


# ----------------------------------------------------------------------------------------------
# 6. BrainIAC's released downstream heads (brain age, MCI): same ViT + one linear layer on token 0
# ----------------------------------------------------------------------------------------------
class BrainIACHead:
    def __init__(self, ckpt):
        import torch
        from monai.networks.nets import ViT
        self.vit = ViT(in_channels=1, img_size=(96, 96, 96), patch_size=(16, 16, 16), hidden_size=768, mlp_dim=3072,
                       num_layers=12, num_heads=12)
        self.fc = torch.nn.Linear(768, 1)
        st = torch.load(ckpt, map_location="cpu", weights_only=False)
        st = st.get("state_dict", st)
        st = {(k[6:] if k.startswith("model.") else k): v for k, v in st.items()}
        vit_sd = {k[len("backbone.backbone."):]: v for k, v in st.items() if k.startswith("backbone.backbone.")}
        fc_sd = {k[len("classifier.fc."):]: v for k, v in st.items() if k.startswith("classifier.fc.")}
        res = self.vit.load_state_dict(vit_sd, strict=False)
        miss = [k for k in res.missing_keys if "norm_cross_attn" not in k]
        assert not miss and len(fc_sd) == 2, f"head checkpoint incomplete: {miss[:5]}, fc keys {list(fc_sd)}"
        self.fc.load_state_dict(fc_sd)
        self.vit.eval(); self.fc.eval()
        self.info = dict(n_vit=len(vit_sd), sha256=sha256(ckpt))

    def to(self, device):
        self.vit.to(device); self.fc.to(device)
        return self

    def __call__(self, x):
        out, _ = self.vit(x)
        return self.fc(out[:, 0])[:, 0]


def _collate_heads(b):
    import torch
    return [x[0] for x in b], torch.as_tensor(np.stack([x[1] for x in b]))


class HeadsDataset:
    """BrainIAC-format input (template grid when available, else native) for one (scan, stage)."""

    def __init__(self, d, items, perturbation=None):
        self.d, self.items, self.perturbation = d, items, perturbation

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        sid, rung = self.items[i]
        p = stage_paths(self.d, sid, rung)
        if "tmp" in p:
            a, z = load_vol(p["tmp"][0])
            if self.perturbation and p["tmp"][1]:
                a = perturb(a, np.asarray(nib.load(p["tmp"][1]).dataobj) > 0, z, self.perturbation)
        else:
            a, _ = load_vol(p["native"][0])
        return i, brainiac_input(a)


def run_heads(heads, d, items, device, batch_size=4, workers=4, perturbation=None):
    import torch
    from torch.utils.data import DataLoader
    for h in heads.values():
        h.to(device)
    dl = DataLoader(HeadsDataset(d, items, perturbation), batch_size=batch_size, num_workers=workers,
                    collate_fn=_collate_heads, worker_init_fn=_worker_init, **_mp_kwargs(workers))
    out = {k: np.full(len(items), np.nan) for k in heads}
    with torch.no_grad():
        for idx, x in dl:
            x = x.to(device).float()
            for k, h in heads.items():
                out[k][idx] = h(x).float().cpu().numpy()
    df = pd.DataFrame(items, columns=["scan_id", "rung"])
    for k, v in out.items():
        df[k] = v
    return df


def run_ladder(raw_paths, d, mni_path, mni_mask, tmp_path, tmp_from_mni, brainiac_src_dir, work_dir, device,
               n_proc=4, official_ids=(), keep_r1=True, logf=None):
    """R0 -> R1 (CPU) -> HD-BET on the native R1 (GPU) -> brain-to-brain rigid registration writing R2 and R3
    (CPU) -> HD-BET on BrainIAC's officially registered images (GPU). Returns (qc dict per scan, ok scan ids)."""
    t = time.time()
    qc = run_cpu_stages(raw_paths, d, mni_path, tmp_path, tmp_from_mni, n_proc=n_proc, official_ids=official_ids,
                        keep_r1=True, logf=logf)
    sids = [s for s in raw_paths if qc[s].get("ok")]
    log(f"stage 1: {len(sids)}/{len(raw_paths)} ok in {(time.time() - t) / 60:.1f} min", logf)
    t = time.time()
    vols = run_native_skullstrip(sids, d, brainiac_src_dir, work_dir, device, logf)
    sids = [s for s in sids if s in vols]
    log(f"native skull stripping in {(time.time() - t) / 60:.1f} min", logf)
    t = time.time()
    rq = run_registration(sids, d, mni_path, mni_mask, tmp_path, tmp_from_mni, n_proc=n_proc, keep_r1=keep_r1,
                          logf=logf)
    for s in sids:
        qc[s].update({k: v for k, v in rq[s].items() if k not in ("scan_id",)})
        qc[s]["brain_vol_ml"] = vols.get(s)
    sids = [s for s in sids if rq[s].get("ok")]
    log(f"R2-R3: {len(sids)} ok in {(time.time() - t) / 60:.1f} min", logf)
    off = [s for s in sids if s in set(official_ids) and os.path.exists(os.path.join(d["R2_official"], s + ".nii.gz"))]
    run_official_skullstrip(off, d, brainiac_src_dir, work_dir, device, logf)
    return qc, sids
