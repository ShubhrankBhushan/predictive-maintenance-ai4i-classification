# Machine Failure Classification on the AI4I 2020 Dataset

**Python · pandas · scikit-learn · logistic regression · random forest · model evaluation · Streamlit**

This project classifies whether a recorded machine observation has a failure label. It uses the [AI4I 2020 dataset](https://archive.ics.uci.edu/dataset/601/ai4i), which contains **10,000 synthetic observations**, to demonstrate a complete workflow: inspect the data, prevent target leakage, preprocess inputs, compare models, evaluate a held-out set, and expose predictions in a local app.

The project is a learning demonstration. Its label describes failure **in the observed row**; the model does not estimate when a future breakdown will occur.

**Explore the evidence:** [Executed notebook](notebooks/ai4i_colab_analysis.ipynb) · [Recorded notebook metrics](reports/colab_evaluation.json) · [Model card](docs/MODEL_CARD.md)

## Problem and approach

Failures are uncommon in this dataset: **339 of 10,000 observations (3.39%)**. A model that predicts no failures could appear accurate while catching none. I therefore compared a constant-prior baseline, logistic regression, and random forest using **average precision** on the validation set. I also report precision, recall, F1, and confusion counts at a demonstration threshold of 0.5.

The input features are product `Type`, air temperature, process temperature, rotational speed, torque, and tool wear. I excluded the record identifiers and the failure-mode fields (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) because the latter reveal information used to define the target. Numeric imputation and scaling, and categorical imputation and one-hot encoding, sit inside scikit-learn pipelines and are fitted on the training partition.

The notebook splits the CSV by row position: 6,000 training, 2,000 validation, and 2,000 test rows. This is an ordered partition of the supplied file; the dataset does not establish that it simulates a production time or equipment split.

## Results from the executed notebook

| Model | Validation average precision | Precision at 0.5 | Recall at 0.5 |
|---|---:|---:|---:|
| Constant-prior baseline | 0.0225 | 0.000 | 0.000 |
| Logistic regression | 0.3690 | 0.144 | 0.689 |
| **Random forest** | **0.6019** | **0.682** | 0.333 |

Random forest was selected using **validation average precision**. Its single reported held-out test evaluation was:

| Test measure | Result |
|---|---:|
| Average precision | 0.6983 |
| Precision at threshold 0.5 | 0.8214 |
| Recall at threshold 0.5 | 0.5897 |
| F1 at threshold 0.5 | 0.6866 |
| True positives / false positives | 23 / 5 |
| False negatives / true negatives | 16 / 1,956 |

At this threshold the model caught **23 of 39 failures** and missed **16**. The test set has a 1.95% failure rate, compared with 2.25% in validation and 4.25% in training. This difference matters when interpreting alert precision. Average precision evaluates ranking across thresholds; the precision and recall above describe decisions at 0.5.

These numbers are taken from the saved Colab run. The separate `src/train.py` script produces its own evaluation JSON when run locally; compare that report with the notebook before claiming they reproduce exactly.

## Run the project locally

1. Download `ai4i2020.csv` from [UCI](https://archive.ics.uci.edu/dataset/601/ai4i) and save it as `data/ai4i2020.csv`. Start a terminal in the **repository root**, the folder containing `requirements.txt`.
2. Create an environment and install the dependencies:

   **Windows PowerShell**

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

   **macOS / Linux**

   ```bash
   python3 -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt
   ```

3. Inspect the data, train the models, and read the generated evaluation:

   **Windows PowerShell**

   ```powershell
   .\.venv\Scripts\python.exe -m src.inspect_data
   .\.venv\Scripts\python.exe -m src.train
   Get-Content reports\evaluation.json
   ```

   **macOS / Linux**

   ```bash
   .venv/bin/python -m src.inspect_data
   .venv/bin/python -m src.train
   cat reports/evaluation.json
   ```

   Training writes `models/failure_model.joblib` and `reports/evaluation.json`. These are generated artifacts; `reports/colab_evaluation.json` records the original notebook output.

4. To try the **local Streamlit demo** after training:

   **Windows PowerShell:** ` .\.venv\Scripts\python.exe -m streamlit run app.py `  
   **macOS / Linux:** ` .venv/bin/python -m streamlit run app.py `

   Enter the six model inputs and click **Estimate failure risk**. The displayed value is a model estimate for that observation; changing an input demonstrates model behavior, not a causal effect. The app code is included; no hosted deployment is claimed.

To reproduce the notebook instead, open `notebooks/ai4i_colab_analysis.ipynb` in Google Colab, run its cells, and upload the same UCI CSV when prompted. The committed notebook contains outputs from the supplied run.

## Repository guide

| Path | What it contains |
|---|---|
| `notebooks/ai4i_colab_analysis.ipynb` | Executed exploration, training, model comparison, test metrics, and sample prediction |
| `src/common.py` | Shared feature schema and local paths |
| `src/inspect_data.py` | Input, missing-value, and failure-rate checks |
| `src/train.py` | Local preprocessing, model comparison, evaluation, and model export |
| `app.py` | Streamlit interface for a locally trained model |
| `reports/colab_evaluation.json` | Values transcribed from the notebook outputs |
| `docs/MODEL_CARD.md` | Intended use, assumptions, risks, and evaluation details |

## Limits and next step

The test results have already been inspected, so further model selection should use a new evaluation plan rather than repeated changes guided by this test set. The data is synthetic and lacks verified machine IDs, a future failure horizon, operational alert costs, and external validation. Before proposing plant use, I would obtain time-stamped equipment data, select a threshold from the costs of missed failures and false alerts, assess calibration, and test on genuinely later or independent machines.

**Source and attribution:** *AI4I 2020 Predictive Maintenance Dataset*, UCI Machine Learning Repository, [DOI: 10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This is a personal, guided learning project.
