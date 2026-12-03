# Frozen execution protocol

Frozen before hold-out model evaluation. This is a reimplementation of the supplied Proposal, not a claim to recover the former experiment.

- Sources: only Proposal Dataset A (specified GitHub mirror), Dataset B (specified Kaggle dataset). Raw files and SHA-256 recorded in data/source_manifest.json.
- Environment: existing local Anaconda /opt/anaconda3/bin/python, Python 3.14.6. This documented change from Proposal Python 3.11 avoids altering the user's base environment. Installed package versions are locked.
- Excel owns seven full-column calculations: target encoding and the six derived features. Cached results are reconciled against independent calculations before model fitting. Model training and CV necessarily use Python; Excel also recomputes EDA rates and evaluation metrics.
- Primary unit: reservation. Positive target: cancellation. All A records retained; invalid weekday becomes Unknown; zero-price/zero-night rows flagged. No guessed date corrections.
- Original 17 predictor columns, excluding ID and y, define groups. Deterministic format normalization only before grouping. Hash/version and actual membership persisted.
- Main split: first yielded split from StratifiedGroupKFold(5, shuffle=True, random_state=42). Inner development CV: same method/seed, five group folds. All four model families share folds.
- Full original search: LR 4 candidates; DT 180; RF 50 random candidates from original 108 combinations; five folds each. No budget reduction based on scores. Search CV F1 primary, ROC-AUC tie-break; search summaries are not unbiased nested-CV estimates.
- Threshold grid: .01 to .99 in steps of .01, chosen on development OOF predictions; F1 primary; nearest .50 then higher threshold for ties. Dummy stays at .50.
- Recommendation selected from development CV before hold-out prediction. Report all prespecified models on fixed hold-out, at .50 and frozen OOF threshold. No hold-out feedback into selection.
- Hold-out F1/ROC-AUC uncertainty: 1,000 predictor-group bootstrap replicates; paired F1 differences. LR penalized coefficient intervals: 200 development-group bootstrap refits, with method limits disclosed. No nested CV claimed.
- Main interpretation: ten-repeat raw-column permutation importance on hold-out for all three learned models, and partial dependence for lead time/price/special requests; association only. Correlation among derived/raw fields qualifies interpretation.
- Prespecified sensitivity: exclude invalid date, zero nights, zero price; train-fold winsorisation at 1/99% for price and lead time; without arrival year; exclude price/price-per-guest/parking/special requests. Keep original parameters/threshold/split; report eligible sample baseline and projected-feature coincidences. Sensitivity does not select final model.
- Reduced external model: nine fields from the feasibility plan. Separate regrouping/split on these nine fields; same winning model family, retuned only within reduced A development. Freeze before reading B performance; same fitted model and threshold evaluate reduced A hold-out and B.
- B mapping: children+babies as in Proposal, with semantic caveat. No price, parking, special requests, room/meal/market coding, year, or B post-outcome fields. B missing numeric features use A-side median imputer.
- B is retrospective transfer evaluation: source snapshot is relative to the day before arrival; booking-creation availability and label equivalence are not certified. B already appears in previous team materials, so this is a rerun, not a genuinely unseen new dataset.
- Raw numeric calculations and model metric checks use Python as independent reconciliations; final arithmetic in the workbook uses native Excel formulas. ROC/AP use score-tie-group counts, not rounded probabilities. Bootstrap interval endpoints can be independently calculated with Excel percentile formulas.
- Targets F1 >= .60 and ROC-AUC >= .80 are assessment goals, not conditions for selecting a convenient seed or repeating tests. Old PPT values are not acceptance targets.
- Every stage logs timestamps; each notebook cell retains outputs and execution order. Code/protocol/data hashes, folds, model parameters, predictions and artifact inventory are saved.

Full nested CV is not part of this run: it was an optional extension in the feasibility plan, would greatly multiply search cost, and will not be claimed as complete. No causal inference, live deployment or revenue uplift claim is made.
