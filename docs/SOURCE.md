# Data Source & Provenance

## Primary dataset

**UCI Statlog German Credit Data**

* **Repository:** UCI Machine Learning Repository
* **Download URL:** `https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data`
* **File:** `german.data` (whitespace-delimited, no header)
* **License / terms:** Publicly distributed research dataset; used for
  academic/benchmark purposes. Attributes are coded with the UCI `A##` scheme.
* **Citation:** Hoffman, A. (1994). *German Credit Data*. UCI Machine Learning
  Repository. University of California, Irvine, School of Information and
  Computer Sciences.

## Dataset description

| Property | Value |
|---|---|
| Rows | 1000 |
| Attributes | 20 features + target |
| Target coding (UCI) | `1 = good`, `2 = bad` |
| Class balance | 700 good / 300 bad (bad rate 30%) |
| Missing values | 0 (complete) |

### Attributes (canonical German Credit set)

| Column | Type | Description |
|---|---|---|
| `status` | categorical | Checking account status / balance |
| `duration` | continuous | Duration of credit (months) |
| `credit_history` | categorical | Credit history |
| `purpose` | categorical | Purpose of the loan |
| `amount` | continuous | Credit amount (DM) |
| `savings` | categorical | Savings account / bonds |
| `employment_duration` | categorical | Employment since |
| `installment_rate` | categorical | Installment rate (% disposable income) |
| `personal_status_sex` | categorical **(PROTECTED)** | Personal status and sex |
| `other_debtors` | categorical | Other debtors / guarantors |
| `present_residence` | categorical | Residence since (years) |
| `property` | categorical | Property owned |
| `age` | continuous | Age (years) |
| `other_installment_plans` | categorical | Other installment plans |
| `housing` | categorical | Housing situation |
| `number_credits` | categorical | Number of existing credits |
| `job` | categorical | Job skill level |
| `people_liable` | categorical | People liable for maintenance |
| `telephone` | categorical | Telephone registration |
| `foreign_worker` | categorical **(PROTECTED)** | Foreign worker |
| `credit_risk` | target (UCI) | 1=good, 2=bad |

## Target normalisation

The UCI coding is flipped to the industry PD convention in
`src/creditrisk/data.py::to_frame`:

* `credit_risk == 2 (bad)` → `default = 1`
* `credit_risk == 1 (good)` → `default = 0`

so `default = 1` means **bad/default** throughout the project.

## Integrity & reproducibility

* The file is downloaded on demand (idempotent) to `data/raw/german.data` by
  `creditrisk.data.download_german`.
* `creditrisk.data.fingerprint` computes the **SHA-256** of the raw file; the
  hash is recorded in `models/model_metadata.json`.
* `creditrisk.data.validate_schema` enforces a strict data contract (column
  names, counts, target codes, nulls) and raises **named** errors on violation.

## Synthetic data (tests / CI only)

The test suite and CI use **synthetic** data generated with a fixed seed
(`SYNTHETIC_SEED = 20240115`) in `tests/conftest.py`. It mirrors the real schema
exactly so the same code paths are exercised, is clearly labelled `SYNTHETIC`
(`df.attrs["is_synthetic"] = True`), and is **never** used to produce model
artefacts. This keeps the test suite deterministic, fast and offline.

## External code / models

* Models: scikit-learn (LogisticRegression, RandomForest,
  HistGradientBoosting), XGBoost, LightGBM.
* Interpretability: SHAP (`explain.py`).
* All dependencies are pinned in `requirements.txt` / `pyproject.toml`.
