# Analysis plan for notebook C (reviewer checks)

Written on 14 December 2026, **before notebook C was run**. The commit that adds this file is the timestamp. The
exact notebook and analysis code it fixes are listed with their SHA-256 hashes at the end. Any change made after the
run will be a separate, later commit.

**Context.** Notebooks A (ON-Harmony + a travelling cohort) and B (IXI) were run and analysed before this plan.
Their hypotheses H1–H5 were written down before the main analysis but were not registered publicly; this plan does
not change that. It covers only the extra checks requested in review.

All probes are the same as in the paper: scanner decoding uses a balanced-accuracy linear probe (standardise, PCA to
32 components, logistic regression) with whole people held out (StratifiedGroupKFold, 5 folds, 10 repeats, seed 42).
Cross-scanner identification uses the nearest neighbour by cosine similarity among scans from other scanners.
Confidence intervals come from a paired bootstrap of people (2,000 resamples, seed 42); every term uses the same resamples.

## 1. BrainIAC fidelity

| Check | What is computed | How it is read |
|---|---|---|
| 1a. Input | Largest absolute difference between our 96³ BrainIAC input and the input BrainIAC's own code saved in its repository (`inference/saliency_maps/sample_0000_label_0.00_image.nii.gz`) | 0 means identical. Already run on CPU on 14 Dec 2026: 0.0 |
| 1b. Backbone features | Pearson r and relative L2 difference between our features and the repository's `inference/features/features.csv`, on GPU and CPU | Reproduced if r ≥ 0.999 |
| 1c. Repository Pixar example | Brain-age head output on `data/sample/processed/subpixar009_T1w.nii.gz` (participant age 3.52 years = 42.2 months) | Reported as is |
| 1d. Pixar dataset (OpenNeuro ds000228; 155 scans: 122 children aged 3.5–12.3 years, 33 adults aged 18–39 years) | MAE, mean signed error and Pearson r of predicted against true age, for all scans and by group (children, adults). Four inputs: raw scan; BrainIAC's registration only; BrainIAC's registration + HD-BET (**primary**, "BrainIAC's own pipeline"); the primary input moved to the MNI152NLin2009cAsym grid | The primary MAE is compared with BrainIAC's reported external-test MAE (4.38 years, pooled over external sets that include Pixar and IXI). An exact match is not expected because that figure is pooled. If the primary MAE on Pixar children is 5 years or less, the head is taken to work on data like its training data, and its failure on ON-Harmony and IXI adults is attributed to the age range. If it is larger, the paper will say the failure is not specific to our data |
| 1e. Unchanged script | BrainIAC's `mri_preprocess_3d_simple.py`, run unchanged on two Pixar scans (sub-pixar009 and the adult nearest the median adult age): brain-mask Dice and intensity correlation with our re-implementation, and the difference in head output | Reported as is |

## 2. Random-weight twins with three seeds

SAM-Med3D, MedicalNet and Neuro-SimCLR get twins with seeds 1 and 2, in addition to seed 0. To keep all terms on the
same images, all four models are re-embedded with seeds 0, 1 and 2 at every stage.

- The Table 4 terms at R4 are recomputed with the twin value set to the **mean over seeds 0–2**. Per-seed values
  and the SD across seeds are also reported.
- H2 is re-tested: per-person scanner accuracy at R4, pretrained against the mean of the three twins, with a
  one-sided Wilcoxon signed-rank test and Holm correction over the four models. It is also tested against each seed separately.
- **Decision rule:** the paper keeps its statement about the sign of each model's pretraining term if the three-seed
  estimate has the same sign and its 95% CI excludes zero wherever the seed-0 CI did. Otherwise the text is changed to
  report the three-seed result.

## 3. Voxel baselines from each model's own input

Each model gets a model-free baseline from its own input tensor: 12×12×12 average pooling (1,728 values), the same
recipe as the existing BrainIAC-input baseline.

- The image term (scanner decoding and identification) and the network term (twin mean minus voxels) are reported
  with both baselines.
- **The own-input baseline becomes the primary one in Table 4**; the BrainIAC-input version is kept for comparison.

## 4. Reproducibility of notebook A

The preprocessing ladder is rebuilt with the same code, data and seeds.

- For each scan, stage and network that appears in both runs, the cosine similarity between the notebook-A and
  notebook-C embeddings is computed.
- The paper's main numbers stay those from notebook A. The three-seed and own-input analyses use notebook C
  throughout.
- If any Table 4 term computed from notebook C's pretrained and seed-0 embeddings differs from notebook A by more
  than 0.05, the difference will be reported in the paper.

## Files fixed by this plan (SHA-256)

These are the exact files that will be run and used for the analysis; anyone can check them against these hashes
with `sha256sum`.

| File | SHA-256 |
|---|---|
| `notebooks/v2_C_reviewer.ipynb` | `9a48ce5a08840f4b552a052eba1a550bb6dbef84ab2391e287e16c942f4e4984` |
| `core2.py` (also embedded in the notebook) | `13e2b5e51a44126ba112a569fd279f1464293402b9b325f787814599d5e2f7ec` |
| `analysis/analyze_C.py` | `d378c1b3ad5f592ee7b66c4d84b456f4fab69e1af46c119d6d0dbf610d9ccad3` |
| `analysis/analysis2.py` | `4a23bb5b2a2a692ce8ebca91a44963511289985c9456ea770580a8f01cb3a9bd` |
| `analysis/robustness_lib.py` | `4737295c0a572c7c01092324b7123835d7fed0b995e72809f0e9f238427ef372` |
| `notebooks/build_notebook_C.py` (rebuilds the notebook byte for byte from `v2_B_ixi.ipynb` + `core2.py`) | `d50656575292f0158f0578bf6cb28b83ea0d144d952394dde944643105c6ef9e` |
| `notebooks/v2_B_ixi.ipynb` | `705c13abf2f818ab1ce0388ffa22a285bcf64faab3bf39523278f1d14c170709` |
