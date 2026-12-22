# Model card: AI4I failure-label classifier

## Purpose
Teaching demonstration for binary classification of `Machine failure` on one synthetic AI4I observation. A score indicates model ranking/estimated probability for the recorded row. This is not a time-to-failure forecast or maintenance instruction.

## Data and inputs
UCI AI4I 2020: 10,000 synthetic rows, 339 failure labels, no missing entries in the supplied run. Inputs: Type (L/M/H), air temperature (K), process temperature (K), rotational speed (rpm), torque (Nm), tool wear (min). Product ID, row ID and failure mode indicators are excluded. The dataset's failure label is defined from its failure modes, so including those indicator columns would reveal target information.

## Method
First 60% of CSV rows train; next 20% validate; last 20% test. Row ordering is not independently verified as a chronology or a group-disjoint split. Median/most-frequent imputation, standardization and one-hot encoding are fitted on training rows within scikit-learn pipelines. Baseline DummyClassifier, class-weighted logistic regression and class-weighted random forest are compared; forest is selected by validation average precision. Decision threshold 0.5 is a teaching default.

## Recorded notebook outcome
Validation AP: baseline 0.0225, logistic regression 0.3690, random forest 0.6019. Test AP 0.6983; threshold-0.5 precision 0.8214, recall 0.5897, F1 0.6866; TN 1956, FP 5, FN 16, TP 23. Test failure prevalence 1.95%; validation prevalence 2.25% versus training 4.25%.

## Key limitations and further checks
- 16 missed failures at threshold 0.5. Operational use requires verified alert and miss costs and threshold choice on validation data.
- Test results were already inspected. Do not use this test set repeatedly to tune parameters, feature choice, or threshold.
- No machine IDs or reliable timestamps establish prospective evaluation; no calibration, uncertainty interval or external validation is reported.
- Synthetic target reflects simulation rules, not observed field failures; expected field performance is unknown.
- The Streamlit demo shows model output and does not trigger a plant action or promise downtime reduction.

## Attribution
AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, https://doi.org/10.24432/C5HS5C, CC BY 4.0. Notebook outputs and results from the provided personal learning run.
