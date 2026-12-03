# CISC7204 Class D - Team 04: Semester Project Archive

**Course:** CISC7204 Data Science and Data Visualization (2026/27, Semester 1)
**Team:** Class D - Team 04
**Members:** ZHOU ZIROU (mc64893), GUO YUANQI (mc64906), LIU HAIXIANG (mc64929), CHAN KA WAI (mc64933), LUO JUNPENG (mc65102), WANG XIAOYANG (mc65211)
**Project:** Hotel booking cancellation prediction under a frozen evaluation protocol
**Frozen run:** `outputs/20261110T034047Z_full_seed42`

## 1. What this archive contains

| Required item | Where it is |
|---|---|
| README with installation and test-run guide | this file |
| Full data sets with a short description | `data/raw/A.csv`, `data/raw/B.csv`, `data/source_manifest.json`, section 4 below |
| Jupyter notebooks | `notebooks/01_project_rerun.ipynb` plus an HTML export |
| Codebook | `data/data_dictionary.csv` (dataset A and derived fields), `data/data_dictionary_B.csv` (dataset B) |
| Visuals | `figures/` (six figures, also embedded in the notebook and in the run directory) |
| GitHub URL of the public repository | section 3 below |

Everything unpacks into this single `hotel_cancellation/` folder.

## 2. Reading order

1. `notebooks/01_project_rerun.ipynb` - main experiment, outputs and figures, including the visual-design review (Cairo's five questions).
2. `outputs/01_source_calculations.xlsx` - all A records with the six derived fields as Excel formulas (columns T:Z).
3. `outputs/latest_run.txt` - points to the active run directory, which holds the result summary, the evaluation workbook, predictions and evidence.
4. `protocol.md` - evaluation rules frozen before the hold-out was read; `protocol_reference.md` - the earlier feasibility plan.
5. `references/` - read-only copies of the team proposal, work plan, and the pre-rerun presentation deck and script. The deck and script are kept for provenance only: their numbers predate this rerun and are superseded by `results_summary.md`.

## 3. Public repository

Project repository (public): **https://github.com/liuhaixiang-um/cisc7204-Class_D-Team_04**

The repository mirrors this archive: README, data manifest, notebooks, source code, requirements and result tables. Replace the placeholder above with the published URL before submission.

## 4. Data

| Dataset | Rows x columns | Source | Role |
|---|---|---|---|
| A (`data/raw/A.csv`) | 36,275 x 19 | Kaggle, `ahsan81/hotel-reservations-classification-dataset` (mirror link in `data/source_manifest.json`) | Development (29,021) and hold-out (7,254) |
| B (`data/raw/B.csv`) | 119,390 x 32 | Kaggle, `jessemostipak/hotel-booking-demand` | External transfer test only |

Both files are shipped in full. `data/source_manifest.json` records the source page, download URL, byte size and SHA-256 for each file, and `verify_provenance.py` re-checks those hashes offline. A is modelled on 22 features: 16 raw fields plus 6 fields derived in the workbook (the identifier, the raw day-of-month and the target are not features). B is modelled on a 9-feature subset that exists in both datasets with comparable meaning. The target is cancellation (1 = canceled). Dataset A contains 37 impossible dates (2018-02-29), 78 zero-night stays and 545 zero-price bookings; all are retained in the main analysis and used to define the sensitivity runs.

## 5. Setup

Python 3.12 or newer (the pinned SciPy 1.18 requires 3.12+), then the pinned libraries:

```bash
python -m pip install -r requirements.lock.txt
```

The lock file pins pandas 3.0.3, numpy 2.4.6, scikit-learn 1.9.0, scipy 1.18.0, statsmodels, matplotlib, seaborn, plotly, joblib, openpyxl and the Jupyter stack. The recorded run used Python 3.14.6; the proposal specified 3.11, and the difference is recorded in `environment_versions.json`. The pins require Python 3.12 or newer: SciPy 1.18 dropped 3.11 wheels, so a 3.11 interpreter cannot install the lock file as written.

## 6. Test-run the work

```bash
# from this folder
python -m jupyter lab notebooks/01_project_rerun.ipynb
```

Choose any Python kernel that has `requirements.lock.txt` installed, then run all cells. The notebook opens the frozen run by default (`FROZEN_RUN` in the first cell), so it replays the recorded pipeline on the shipped artifacts: data audit, EDA, model comparison, threshold selection, bootstrap, sensitivity runs, external evaluation, figures, and the workbook reconciliation. It does not retrain and needs no network access.

Headless equivalent:

```bash
python run_notebook.py
```

To retrain from the raw inputs instead, clear the default:

```bash
HOTEL_RESUME_RUN= python run_notebook.py          # Linux / macOS
set HOTEL_RESUME_RUN= && python run_notebook.py   # Windows cmd
```

The package was re-executed end to end in a clean Python 3.12.14 environment built from `requirements.lock.txt`: every reported metric, the permutation-importance table and the workbook reconciliation (130 comparisons, maximum difference 4.4e-15) reproduced exactly.

A full retrain rebuilds every split, search and prediction. The recorded run took about 18.5 minutes for the main forest search and 11.2 minutes for the reduced search, plus validation and workbook work, so allow an hour on a laptop.

## 7. Reproducing a number

Run `results_summary.md` -> sheets `Summary` and `Metrics` of `02_evaluation_calculations.xlsx` -> `Score_groups` / `Pred_main` / `Pred_external` (per-row probabilities) -> the prediction CSVs beside them -> model parameters under `models/` -> `split_membership.csv` and the A/B SHA-256 in `data/source_manifest.json`.

Each notebook cell carries an execution number, output and timing. `events.jsonl` records the stages, `artifact_inventory.json` lists the run files with hashes, and `excel_metric_reconciliation.csv` is the Python-versus-Excel comparison (maximum absolute difference 4.4e-15 over 130 comparisons).

## 8. A note on the spreadsheets

The two workbooks are frozen artifacts of the recorded run and ship as `.xlsx`, not as screenshots. `01_source_calculations.xlsx` holds the source records and the six derived-field formulas; `02_evaluation_calculations.xlsx` recomputes the confusion matrix, precision, recall, F1, accuracy, Brier, ROC-AUC, AP, threshold table and bootstrap intervals with native formulas. Model training, cross-validation and probability scoring are done in Python, and the Python metrics are an independent reconciliation. The internal spreadsheet toolchain used to author the workbooks is not part of this archive: the reported results are reproduced by the notebook and the shipped CSVs, and the workbooks are verified cell by cell against Python.

## 9. Known limitations

- **Retrospective snapshot.** A's booking-creation availability is unverified; B was extracted close to the day before arrival and includes No-Show records, so its label semantics differ from A's.
- **Field semantics.** A's currency is unverified; B's child count is combined with babies for the shared feature; B's meal, market-segment and room-type codings are not force-mapped to A.
- **Reduced model split.** The 9-feature reduced model forms its groups from its own feature set, so it has its own development/hold-out split (29,020 / 7,255) rather than the main split (29,021 / 7,254). Both splits are group-disjoint, but differences between the reduced and full models must not be read as a pure feature-ablation effect.
- **No nested CV.** The main search selected the model family on cross-validated out-of-fold scores; the reported CV mean summarises the selected candidate, not an unbiased estimate of the whole selection procedure.
- **Prediction, not causation.** Permutation importance and partial dependence describe model associations; the external result is a transfer stress test, not evidence of deployment benefit or revenue impact.
- **Untested operational value.** No cost-weighted decision curve is reported, so the 616 false positives are described statistically, not financially.
