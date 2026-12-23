# TAPT-PINN v1.0

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25578211.svg)](https://doi.org/10.5281/zenodo.25578211)

Code for the GMD manuscript *TAPT-PINN v1.0: temporally aligned transfer learning for window-wise physics-informed neural networks of passive tracer transport on the sphere* by Mohit Kumar and Sarvesh Kumar Dubey (Centre for Atmospheric Sciences, IIT Delhi).

## What the model is

A physics-informed neural network (PINN) solves the advection of a passive tracer on the sphere in the deformational flow of Lauritzen et al. (2012). The time interval [0, T] is split into four windows, and each window has its own network. A window starts from the prediction of the previous window at the window boundary.

**TAPT-PINN** transfers these networks from one tracer profile (the source) to another (the target) window by window: the network of window *k* of the source gives the starting weights of window *k* of the target. The time normalisation is rebuilt for each target window.

## Folders

| Folder | Content |
|---|---|
| `train/` | The five training scripts, unchanged from the versions that made the results. `adv_used.py` trains from scratch (first set). `adv_tl_fixed.py` holds transfer strategies 1, 2 and 3, and `adv_tl_unified.py` the unified variant (first set). `adv_ablate.py` trains from scratch with the switches of the second set (single network, bounds). `adv_tl_ablate.py` transfers with those switches (TAPT-PINN, misaligned, no projection, single network, bounds). |
| `jobs/first_set/` | PBS job files of Stages A, B and C, and their submit scripts. `A_PT-TC1_seed43_aug.sh` and `A_PT-TC1_seed44_aug.sh` are the later runs of seeds 43 and 44 (see Notes on the runs). |
| `jobs/second_set/` | PBS job files of Stages RA, RB, RBx and RM, and their submit scripts. |
| `diagnostics/` | `diagnostics_matrix.py` (grid, initial conditions, error, mass and filament diagnostics), and `repredict.py`, `pinn_layers.py` and `diagnostics_fixed.py` for the second set. |
| `diagnostics/first_set/` | The same three scripts for the first set. |
| `diagnostics/mass/` | Mass diagnostics, and re-prediction of the single-network runs and of the runs that are not in the first-set re-prediction. |
| `figures/main/` | One script per figure of the paper, `make_all.py`, and shared style and layout modules. |
| `figures/supplement/` | Scripts of Figs. S1 to S12 and Table S3. |
| `data/figures/` | The numbers behind every figure and Table S3 (CSV), as produced for the paper. |
| `data/metrics/` | Per-run metrics of both sets, mass per run, and wall-clock time per run. |
| `paths.py` | The one place where the scripts look for the data and write their output. |

The large data (trained networks, logs, loss histories and re-predicted fields) are in the data archive `TAPT-PINN_data_v1.0.zip` on Zenodo, https://doi.org/10.5281/zenodo.25578377. It is not part of this repository.

## Installation

Python 3.12 with the packages in `requirements.txt`:

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The training runs used Keras 3.14.1. The TensorFlow and pyDOE versions used for training were not recorded. The re-prediction used TensorFlow 2.21.0, Keras 3.14.1 and NumPy 2.5.3.

The figure checks call `pdftotext` (poppler-utils).

Unpack the data archive next to this repository (as `TAPT-PINN_data_v1.0/`), or set `TAPT_DATA` to its folder. Everything the diagnostics and figure scripts write goes to `results/` in this repository, or to the folder in `TAPT_OUT`.

## Training

The job files were run from the root of the original project, where the scripts were in `py_script/` (first set) and `rerun_exp/py_script/` (second set). Here all five scripts are in `train/`. Replace `-P <PROJECT>` in a job file with your own PBS project before you submit it.

One training from scratch, Gaussian hills (test case 1), from `jobs/first_set/stageA/A_PT-TC1_seed42.sh`:

```
python3 train/adv_used.py \
    --test_case 1 \
    --epochs 6000 \
    --n_layers 6 \
    --n_units 64 \
    --n_pde 200000 \
    --n_iv 20000 \
    --output_dir ./results/runs/A_PT-TC1_seed42 \
    --skip_numerical \
    --seed 42
```

One TAPT-PINN transfer from Gaussian hills to cosine bells, from `jobs/second_set/stageRB/RB_TC1to2_full_seed42.sh`:

```
python3 train/adv_tl_ablate.py \
    --source_dir ./results/runs/A_PT-TC1_seed42 \
    --source_test 1 \
    --target_test 2 \
    --strategy 2 \
    --epochs 5000 \
    --lr 1e-3 \
    --n_pde 200000 \
    --n_iv 20000 \
    --n_units 64 \
    --n_layers 6 \
    --n_windows 4 \
    --transfer_mode matched \
    --skip_scratch \
    --output_dir ./results/runs/RB_TC1to2_full_seed42 \
    --seed 42
```

The job files also write a `run_meta.json` into the output folder before training. The re-prediction scripts read it.

## Diagnostics

All re-prediction runs on the CPU in float64 (`CUDA_VISIBLE_DEVICES=""`). The scripts read the run folders in `TAPT_DATA/runs` and write below `TAPT_OUT`:

```
CUDA_VISIBLE_DEVICES="" python diagnostics/first_set/repredict.py    # Stage A, B, C runs
CUDA_VISIBLE_DEVICES="" python diagnostics/repredict.py              # RB, RBx, RM runs
CUDA_VISIBLE_DEVICES="" python diagnostics/mass/repredict_mc.py      # single-network runs and the rest
python diagnostics/mass/mass_compute.py                              # mass per run
```

Each re-prediction writes, per run, the field at the 13 output times, each from the network of its own window (`pred_fixed.npy`), and the field at the end of each window (`pred_boundary_end.npy`).

`diagnostics_fixed.py` (in `diagnostics/` and in `diagnostics/first_set/`) computes the metrics per run. It also reads older metric files for a comparison column, and these are not published yet (see below).

## Figures

The figure scripts read the published re-predicted fields from `TAPT_DATA` and the CSV files in `data/metrics/`. Run them in this order, because some scripts read what an earlier one wrote:

```
python figures/main/make_all.py           # Figs. 3 to 13, Figs. S5, S6, S8, S9, window-start heatmap
python figures/main/fig01_test_cases.py   # Fig. 1
python figures/main/fig02_schematic.py    # Fig. 2 (after make_all.py: it reads the run list of Fig. 4)
python figures/supplement/make_all.py     # Figs. S1, S2 and Table S3 (and the first layout of S3, S4, S7, S10 to S12)
python figures/supplement/maps_v2.py      # final layout of Figs. S3, S4, S7, S10, S11, S12
python figures/supplement/checks_v2.py    # checks of the map figures
```

The figures go to `TAPT_OUT/figures_main/figs` and `TAPT_OUT/figures_supplement/figs`, and their numbers to the `data` folders next to them.

| Paper | Script | Output name | Data file in `data/figures/` |
|---|---|---|---|
| Fig. 1 | `figures/main/fig01_test_cases.py` | `Fig01_test_cases` | (initial conditions computed in the script) |
| Fig. 2 | `figures/main/fig02_schematic.py` | `Fig02_schematic` | (fields of the runs of Fig. 4) |
| Fig. 3 | `figures/main/fig03_overview_best.py` | `Fig03_overview_best` | `Fig03_overview_best.csv`, `Fig03_overview_best_l2_all_valid_runs.csv` |
| Fig. 4 | `figures/main/fig04_fields_final.py` | `Fig04_fields_final` | `Fig04_fields_final.csv` |
| Fig. 5 | `figures/main/fig05_l2_routes.py` | `Fig05_l2_routes` | `Fig05_l2_routes.csv` |
| Fig. 6 | `figures/main/fig06_training.py`, then `fig06_training_ab.py` | `Fig06_training_B` | `Fig06_training.csv`, `Fig06_training_B.csv` |
| Fig. 7 | `figures/main/fig07_filament_all.py` | `Fig07_filament_all` | `Fig07_filament_all.csv` |
| Fig. 8 | `figures/main/fig08_alignment.py` | `Fig08_alignment` | `Fig08_alignment.csv` |
| Fig. 9 | `figures/main/fig09_range_time.py` | `Fig09_range_time` | `Fig09_range_time.csv` |
| Fig. 10 | `figures/main/fig10_bounded_fields.py` | `Fig10_bounded_fields` | `Fig10_bounded_fields.csv` |
| Fig. 11 | `figures/main/fig11_bound_cost.py` | `Fig11_bound_cost` | `Fig11_bound_cost.csv` |
| Fig. 12 | `figures/main/fig12_mass.py` | `Fig12_mass` | `Fig12_mass.csv` |
| Fig. 13 | `figures/main/fig13_design_checks.py` | `Fig13_design_checks` | `Fig13_design_checks.csv` |
| Fig. S1 | `figures/supplement/figS01_mass_all.py` | `FigS01_mass_all` | `FigS01_mass_all.csv` |
| Fig. S2 | `figures/supplement/figS02_filament_all.py` | `FigS02_filament_all` | `FigS02_filament_all.csv` |
| Fig. S3 | `figures/supplement/figS03_fields_scratch.py` via `maps_v2.py` | `FigS03_fields_scratch_v2` | `FigS03_fields_scratch_v2.csv` |
| Fig. S4 | `figures/supplement/figS04_fields_tapt.py` via `maps_v2.py` | `FigS04_fields_tapt_v2` | `FigS04_fields_tapt_v2.csv` |
| Fig. S5 | `figures/supplement/figS_profile_final.py` | `FigS_profile_final` | `FigS_profile_final.csv` |
| Fig. S6 | `figures/supplement/figS_loss_split.py` | `FigS_loss_split` | `FigS_loss_split.csv` |
| Fig. S7 | `figures/supplement/figS05_fields_alignment.py` via `maps_v2.py` | `FigS05_fields_alignment_v2` | `FigS05_fields_alignment_v2.csv` |
| Fig. S8 | `figures/supplement/figS_handoff.py` | `FigS_handoff` | `FigS_handoff.csv` |
| Fig. S9 | `figures/supplement/figS_pcgrad.py` | `FigS_pcgrad` | `FigS_pcgrad.csv` |
| Fig. S10 | `figures/supplement/figS06_fields_pcgrad.py` via `maps_v2.py` | `FigS06_fields_pcgrad_v2` | `FigS06_fields_pcgrad_v2.csv` |
| Fig. S11 | `figures/supplement/figS07_fields_single.py` via `maps_v2.py` | `FigS07_fields_single_v2` | `FigS07_fields_single_v2.csv` |
| Fig. S12 | `figures/supplement/figS08_fields_bounds.py` via `maps_v2.py` | `FigS08_fields_bounds_v2` | `FigS08_fields_bounds_v2.csv` |
| Table S3 | `figures/supplement/tableS3_all_diagnostics.py` | `TableS3_all_diagnostics.csv` | `TableS3_all_diagnostics.csv`, `TableS3_all_diagnostics_per_seed.csv` |

`fig06_training_ab.py` also draws the window-start loss heatmap (`FigS_window_start_heatmap`, data `FigS_window_start_heatmap.csv` and `FigS_window_start.csv`).

## Notes on the runs

- G, C and S in the paper are test cases 1, 2 and 3 in the code. TAPT-PINN is strategy 2 with `--transfer_mode matched`. First-window-only is strategy 3.
- The prediction files that the training scripts write use the wrong window network at some output times between t = 0 and t = T. The paper uses `repredict.py`, which takes the correct window at all 13 times. The values at t = T are not affected.
- The source model for all transfers from G with four windows is the last of three runs written to `A_PT-TC1_seed42`, and its seed was not recorded.
- The seed of the run in `A_PT-TC3_seed44` was not recorded, because two job files (seeds 44 and 45) write to this folder.
- Runs are not bitwise reproducible, since no deterministic mode was set.
- With the hard bound, the output layer is not copied from the source, only the six hidden layers.

## Licence

Not yet decided.

## How to cite

Please cite the GMD paper (reference to be added) and this code:

Kumar, M. and Dubey, S. K.: TAPT-PINN v1.0, Zenodo [code], https://doi.org/10.5281/zenodo.25578211, 2026.

If you use the data, please also cite:

Kumar, M. and Dubey, S. K.: TAPT-PINN v1.0: trained networks and predicted fields for the GMD manuscript, Zenodo [data set], https://doi.org/10.5281/zenodo.25578377, 2026.

This DOI is for version 1.0. The concept DOI https://doi.org/10.5281/zenodo.25578210 always resolves to the latest version. See also `CITATION.cff`.
