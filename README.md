# Image, network or pretraining? Scanner information in brain MRI foundation models

Code for a travelling-heads study of four frozen brain MRI foundation models: BrainIAC, SAM-Med3D-turbo, MedicalNet
(ResNet-50) and 3D-Neuro-SimCLR. Each model's scanner signal is split into three parts:

- what the **image** already carries (a model-free voxel baseline);
- what any network of that architecture adds (a **random-weight twin**);
- what **pretraining** adds.

Each part is measured after every step of a preprocessing ladder: raw → N4 → rigid registration → skull stripping →
Nyúl intensity standardisation.

A personal research project by Aarav Sharma. The paper is in preparation.

## Layout

| Path | What it is |
|---|---|
| `core2.py` | All pipeline code: data download, preprocessing ladder, encoders, released BrainIAC heads |
| `notebooks/v2_B_ixi.ipynb` | Notebook B as it ran on Kaggle: IXI (three London hospitals), held-out-hospital probes, BrainIAC brain-age head |
| `notebooks/v2_C_reviewer.ipynb` | Notebook C: BrainIAC fidelity checks (Pixar), random-weight twins with three seeds, voxel baselines from each model's own input |
| `notebooks/build_notebook_C.py` | Builds notebook C from notebook B's setup cells and `core2.py` |
| `analysis/` | Offline statistics, run on the notebooks' output zips (`analyze_A.py`, `analyze_B.py`, `analyze_C.py`, robustness checks, tables) |
| `ANALYSIS_PLAN_C.md` | Analysis plan for notebook C, committed before it was run |

Notebook A (ON-Harmony + travelling cohort) will be added. `ANALYSIS_PLAN_C.md` lists the SHA-256 hashes of the
files that notebook C and its analysis use.

## Running

Each notebook is self-contained. On Kaggle: choose the **GPU T4** accelerator, turn **Internet on**, then use
**Save & Run All**. Each notebook writes one `results_*.zip`. To analyse a result:

```
python analysis/analyze_C.py <unzipped results_C> <unzipped results_A> <out dir>
```

Every number in the paper is computed from these output files.

## Data and models (all public)

- ON-Harmony travelling heads: OpenNeuro ds004712 (Warrington et al., 2023)
- Travelling cohort: Zenodo 18769049, CC BY 4.0 (Butry et al., 2026)
- IXI: brain-development.org, CC BY-SA 3.0
- Pixar: OpenNeuro ds000228, PDDL (Richardson et al., 2018)
- Model weights come from each model's official release. Pinned commits are in `notebooks/v2_B_ixi.ipynb`.

## License

MIT (see `LICENSE`). The datasets and model weights keep their own licences.
