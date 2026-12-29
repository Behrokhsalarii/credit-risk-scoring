"""Dataset schema and column groupings for the UCI Statlog German Credit data.

All names follow the canonical German Credit attribute set. We deliberately
separate CONTINUOUS (quantile-binned for WOE), CATEGORICAL (natural levels),
and PROTECTED (excluded from model features by default under fairness policy).
"""
from __future__ import annotations

import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Raw UCI column order (20 attributes + target `credit_risk`).
RAW_COLUMNS = [
    "status", "duration", "credit_history", "purpose", "amount", "savings",
    "employment_duration", "installment_rate", "personal_status_sex",
    "other_debtors", "present_residence", "property", "age",
    "other_installment_plans", "housing", "number_credits", "job",
    "people_liable", "telephone", "foreign_worker", "credit_risk",
]

# After normalisation the target is `default` (1 = bad/default, 0 = good).
TARGET = "default"

# Continuous attributes: quantile-binned for WOE, passed through for trees.
CONTINUOUS = ["duration", "amount", "age"]

# Remaining categorical attributes (incl. ordinal numeric codes treated as levels).
CATEGORICAL = [
    "status", "credit_history", "purpose", "savings", "employment_duration",
    "installment_rate", "personal_status_sex", "other_debtors",
    "present_residence", "property", "other_installment_plans", "housing",
    "number_credits", "job", "people_liable", "telephone", "foreign_worker",
]

# Protected / sensitive attributes. Excluded from model features by default.
PROTECTED = ["personal_status_sex", "foreign_worker"]

# Features actually fed to the model (everything except protected attributes).
MODEL_FEATURES = [c for c in (CONTINUOUS + CATEGORICAL) if c not in PROTECTED]

# Human-readable descriptions used in the data dictionary / README.
DESCRIPTIONS = {
    "status": "Checking account status / balance",
    "duration": "Duration of credit in months (continuous)",
    "credit_history": "Credit history (credits taken, paid, etc.)",
    "purpose": "Purpose of the loan",
    "amount": "Credit amount in DM (continuous)",
    "savings": "Savings account / bonds",
    "employment_duration": "Present employment since",
    "installment_rate": "Installment rate in % of disposable income",
    "personal_status_sex": "Personal status and sex (PROTECTED)",
    "other_debtors": "Other debtors / guarantors",
    "present_residence": "Present residence since (years)",
    "property": "Property owned",
    "age": "Age in years (continuous)",
    "other_installment_plans": "Other installment plans",
    "housing": "Housing situation",
    "number_credits": "Number of existing credits at bank",
    "job": "Job skill level",
    "people_liable": "Number of people liable for maintenance",
    "telephone": "Telephone registration",
    "foreign_worker": "Foreign worker (PROTECTED)",
    "credit_risk": "UCI target: 1=good, 2=bad",
    "default": "Normalised target: 1=bad/default, 0=good",
}
