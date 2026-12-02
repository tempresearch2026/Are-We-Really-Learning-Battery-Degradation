# Are We Really Learning Battery Degradation?

Code, data and figures for the manuscript

> **Reassessing Battery State of Health Estimation: The Impact of True Health History on Recursive Prediction**
> (under review, *Energy Storage*, Wiley)

The study asks how much the accuracy of State of Health (SOH) estimation models depends on access to the **true SOH history**. A battery management system cannot measure SOH directly, so a deployed model must use its own earlier predictions instead of true past SOH values. We compare:

- **Standard (one-step) evaluation**: true SOH lags (SOH₍t−1₎, SOH₍t−2₎) are model inputs, as in most published studies.
- **Recursive evaluation**: the lags are replaced by the model's own previous predictions, starting from y₀ = 1.0.

Models: XGBoost, LSTM and GRU, with a Persistence reference, a lag-free model, and a hybrid recursive predictor. Every learning-based result is reported as the mean ± standard deviation over five random seeds (42, 0, 1, 2, 3).

## Main findings

- Recursive evaluation increased the error of XGBoost and LSTM in all ten lithium-ion cells, and of GRU in nine of them. The pooled XGBoost RMSE rose from 0.017 to 0.066 (cell-level Wilcoxon p ≤ 0.004). The error also rose for all three models on the LFP cell CH17.
- A five-condition decomposition shows that most of this loss comes from losing the true SOH history. Error feedback adds a loss whose size depends on the dataset, and the initial SOH assumption has little effect.
- Without true history, a lag-free model was as accurate as, or more accurate than, the recursive lag model in eight of ten cells.
- A hybrid recursive predictor was frozen before independent testing. It reduced the recursive error when the test cell's operating conditions were covered by training. It failed on a cell discharged at a current not seen in training.

## Datasets

| Source | Cells | Chemistry | Role |
|---|---|---|---|
| NASA PCoE Battery Data Set | B0005, B0006, B0007, B0018 | LCO (18650) | Primary analysis (leave-one-cell-out, n = 4) |
| NASA PCoE Battery Data Set | B0034, B0036 | LCO (18650) | Extended validation (n = 6 NASA cells) |
| CALCE CS2 | CS2_35, CS2_36, CS2_37, CS2_38 | LCO (prismatic) | Extended validation from a second laboratory (n = 4) |
| Severson et al. (2019) | CH17 (batch 2018-04-12) | LFP | Single-cell, within-battery analysis (70/30 split) |

The raw data belong to their original providers. Please cite them and obtain them from their sources:

- NASA PCoE: B. Saha and K. Goebel, *Battery Data Set*, NASA Prognostics Data Repository, NASA Ames Research Center.
- CALCE: CALCE Battery Research Group, University of Maryland, https://calce.umd.edu/battery-data
- Severson: K. A. Severson et al., "Data-driven prediction of battery cycle life before capacity degradation," *Nature Energy* 4, 383–391 (2019), https://data.matr.io/1/

### Converted files

All lithium-ion cells use the same per-cell CSV format, `<cell>_discharge_soh_standardized.csv`, with one row per measurement sample:

| Column | Meaning |
|---|---|
| `terminal_voltage` | Terminal voltage (V) |
| `terminal_current` | Current (A, negative = discharge) |
| `temperature` | Cell temperature (°C); empty for CALCE, which records none |
| `charge_current`, `charge_voltage` | Charger-side signals where available (empty otherwise) |
| `time` | Time since the start of the discharge (s) |
| `cycle` | Discharge index after cleaning |
| `SOH` | Discharge capacity / nominal capacity (2.0 Ah NASA, 1.1 Ah CALCE) |

SOH is computed as the integral of the discharge current over time, divided by the nominal capacity. This rule exactly reproduces the original B0005 file.

### Data cleaning

Three plausibility rules were fixed before any model was trained and applied to every cell:

1. A discharge is removed if it was not preceded by a complete charge.
2. A discharge is removed if its SOH exceeds 1.05.
3. A discharge is removed if its SOH falls below 0.5.

The rules removed nothing from B0005, B0006, B0007 or B0018. B0033 was excluded before modelling because 10 of its 197 discharges (5.1%) failed these rules. The per-cell cleaning log is in `data/cleaning_log/`.

## Repository structure

```
├── data/
│   ├── nasa/                 # B0005, B0006, B0007, B0018, B0034, B0036 (*_discharge_soh_standardized.csv)
│   ├── calce/                # CS2_35 ... CS2_38 (*_discharge_soh_standardized.csv)
│   └── cleaning_log/         # removed discharges per cell and rule
├── code/
│   ├── original/             # scripts of the submitted version
│   ├── V3_Li_Ion_revision_standalone.py
│   └── V3_LFP_CH17_revision_standalone.py
├── results/
│   ├── revision_liion_results/    # 6 NASA + 4 CALCE cells, 5 seeds
│   ├── revision_nasa4_results/    # 4 primary NASA cells, 5 seeds
│   └── revision_lfp_results/      # CH17, 5 seeds, four split ratios
└── figures/                  # all figures of the manuscript (JPEG)
```

Adjust the folder names if your copy differs. The paths that the scripts read are set in the `CONFIG` block or on the command line.

## Code

Each revision script runs on its own. **Part 1** is the analysis code of the submitted version, unchanged; only its `__main__` block was removed. **Part 2** adds the analyses of the revision and reuses the functions of Part 1: feature extraction, lags, XGBoost tuning, the recursive definition with y₀ = 1.0, LSTM/GRU and statistics.

### Requirements

Python 3.9 or later with:

```
numpy pandas scipy scikit-learn xgboost tensorflow shap statsmodels scikit-posthocs matplotlib
```

### Running

```bash
# Lithium-ion cells (NASA + CALCE)
python code/V3_Li_Ion_revision_standalone.py --quick                      # smoke test, a few minutes
python code/V3_Li_Ion_revision_standalone.py --nasa-dir data/nasa --calce-dir data/calce
python code/V3_Li_Ion_revision_standalone.py --only-original              # 4 primary NASA cells, 5 seeds

# LFP cell CH17
python code/V3_LFP_CH17_revision_standalone.py --lfp-file <path to CH17 csv>
```

Useful options:

- `--resume`: continues an interrupted run (results are saved after every block).
- `--skip-dl`: runs XGBoost and the hybrid only.
- `--seeds 42 0 1`: changes the seed list.
- `--out-dir`: sets the output folder.

A full run with LSTM and GRU takes several hours on a CPU.

### What each analysis produces

| Analysis | Output files |
|---|---|
| Standard vs recursive, all models, 5 seeds | `raw_results_all_runs.csv`, `per_cell_mean_sd_over_seeds.csv`, `summary_mean_sd_over_seeds.csv` |
| Decomposition (A standard, B estimated lags, C\* recursive with true y₀, C recursive with y₀ = 1.0, D lag-free) and initial-SOH sensitivity | `xgb_decomposition_and_y0_RMSE.csv` |
| Error versus recursive step | `error_vs_step_mean.csv`, `error_vs_step_long.csv`, `fig_error_vs_step.png` |
| Frozen hybrid, noise level chosen on training cells only | `hybrid_noise_selection.csv`, `run_meta.json` |
| Cell-level statistics (n = 4, 6, 10) | `stat_report_revision.json` |
| CH17 distribution shift and split ratios | `distribution_shift_summary.csv`, `distribution_shift_features.csv` |

For LSTM and GRU, `C_recursive_nanfix` is the corrected recursive routine reported in the manuscript. The rolling features of the first two test cycles are filled with training medians. `C_recursive` is the routine of the submitted version and is kept for transparency.

## Figures

The `figures/` folder holds every figure of the manuscript as a JPEG at 300 dpi.

| File | Content |
|---|---|
| `Figure_1a.jpg`, `Figure_1b.jpg` | Mean RMSE and MAE of the four primary NASA cells, standard vs recursive (error bars: SD over seeds) |
| `Figure_1c.jpg` | ΔRMSE (recursive − standard) per cell and model |
| `Figure_1d.jpg` | Absolute-error distribution of recursive XGBoost (all seeds) |
| `Figure_2a–d.jpg` | Actual vs predicted SOH, recursive XGBoost and frozen hybrid (B0005, B0006, B0007, B0018; seed 42) |
| `Figure_3a–d.jpg` | Actual vs predicted SOH, recursive LSTM (same cells) |
| `Figure_4a–d.jpg` | Actual vs predicted SOH, recursive GRU (same cells) |
| `Figure_5a–c.jpg` | CH17: actual vs predicted SOH for the XGBoost, LSTM and GRU hybrid recursive predictors |
| `Figure_6.jpg` | Mean absolute recursive error versus recursive step k (NASA PCoE, CALCE CS2, CH17) |

## Citation

If you use this code or the converted data, please cite the article once it is published. The reference will be added here.

## License

To be added by the authors.
