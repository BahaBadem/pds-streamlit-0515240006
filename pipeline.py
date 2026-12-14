"""Data preparation and modelling for the Bank Campaign Explorer.

The ColumnTransformer/Pipeline pattern follows the official scikit-learn example:
https://scikit-learn.org/stable/auto_examples/compose/plot_column_transformer_mixed_types.html
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from project_state import DATA_PATH, ROOT, model_fingerprint

SOURCE_URL = "https://archive.ics.uci.edu/dataset/222/bank+marketing"
SEED = 42
TARGET = "y"
NUMERIC_FEATURES = ["age", "campaign", "previous", "euribor3m"]
CATEGORICAL_FEATURES = [
    "job", "marital", "education", "housing", "loan", "contact", "month", "poutcome"
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
LABELS = {
    "age": "Age (years)",
    "campaign": "Contact number in this campaign",
    "previous": "Contacts before this campaign",
    "euribor3m": "3-month Euribor rate (%)",
    "job": "Job",
    "marital": "Marital status",
    "education": "Education",
    "housing": "Housing loan",
    "loan": "Personal loan",
    "contact": "Contact channel",
    "month": "Contact month",
    "poutcome": "Previous campaign outcome",
}
DESCRIPTIONS = {
    "age": "Client age in years.",
    "campaign": "Contact number including the current/planned call, not future calls.",
    "previous": "Number of contacts before this campaign.",
    "euribor3m": "Historical three-month Euribor interest rate at contact time, in percent.",
    "job": "Client occupation; unknown is treated as missing.",
    "marital": "Marital status; divorced also includes widowed in the source.",
    "education": "Recorded education level; unknown is treated as missing.",
    "housing": "Whether the client has a housing loan.",
    "loan": "Whether the client has a personal loan.",
    "contact": "Communication channel used for the call.",
    "month": "Month of the campaign contact.",
    "poutcome": "Previous campaign result: nonexistent, failure or success.",
}


def load_data(path=DATA_PATH):
    """Read the original semicolon-delimited UCI file, without altering it."""
    data = pd.read_csv(path, sep=";")
    required = set(FEATURES + [TARGET, "duration"])
    if not required.issubset(data.columns):
        raise ValueError(f"Required columns missing: {sorted(required - set(data.columns))}")
    if data[TARGET].isna().any() or set(data[TARGET].unique()) != {"yes", "no"}:
        raise ValueError("The target must contain both 'yes' and 'no', with no missing values.")
    return data


def make_features(data):
    """Deterministic missing-token replacement; no statistics are learned here."""
    features = data.loc[:, FEATURES].copy()
    # Use object dtype for compatibility with sklearn and pandas StringDtype.
    for name in CATEGORICAL_FEATURES:
        features[name] = features[name].astype(object).replace("unknown", np.nan)
    return features


def make_pipeline():
    """All learned preprocessing is fitted by Pipeline.fit on training rows only."""
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ], verbose_feature_names_out=False)
    # Tree thresholds do not require standardized numeric inputs.
    classifier = RandomForestClassifier(
        n_estimators=160,
        max_depth=12,
        min_samples_leaf=4,
        class_weight="balanced_subsample",
        random_state=SEED,
        n_jobs=2,
    )
    return Pipeline([("preprocess", preprocess), ("classifier", classifier)])


def grouped_importances(model):
    """Sum dummy-variable importance back to its original input variable."""
    preprocessor = model.named_steps["preprocess"]
    encoder = preprocessor.named_transformers_["categorical"].named_steps["encoder"]
    origins = NUMERIC_FEATURES.copy()
    for feature, categories in zip(CATEGORICAL_FEATURES, encoder.categories_):
        origins.extend([feature] * len(categories))
    details = pd.DataFrame({
        "encoded_feature": preprocessor.get_feature_names_out(),
        "feature": origins,
        "importance": model.named_steps["classifier"].feature_importances_,
    })
    grouped = details.groupby("feature", as_index=False)["importance"].sum()
    grouped = grouped.sort_values("importance", ascending=False).reset_index(drop=True)
    return grouped, details.sort_values("importance", ascending=False).reset_index(drop=True)


def train_and_evaluate(data):
    model_version = model_fingerprint()
    features = make_features(data)
    target = data[TARGET].map({"no": 0, "yes": 1})
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=SEED, stratify=target
    )
    model = make_pipeline()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    positive_index = list(model.classes_).index(1)
    probabilities = model.predict_proba(X_test)[:, positive_index]
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    baseline_predictions = baseline.predict(X_test)
    baseline_probabilities = baseline.predict_proba(X_test)[:, list(baseline.classes_).index(1)]
    accuracy = accuracy_score(y_test, predictions)
    metrics = {
        "accuracy": accuracy,
        "error_rate": 1 - accuracy,
        "precision_yes": precision_score(y_test, predictions, zero_division=0),
        "recall_yes": recall_score(y_test, predictions, zero_division=0),
        "f1_yes": f1_score(y_test, predictions, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "baseline_accuracy": accuracy_score(y_test, baseline_predictions),
    }
    baseline_accuracy = accuracy_score(y_test, baseline_predictions)
    baseline_metrics = {
        "accuracy": baseline_accuracy,
        "error_rate": 1 - baseline_accuracy,
        "precision_yes": precision_score(y_test, baseline_predictions, zero_division=0),
        "recall_yes": recall_score(y_test, baseline_predictions, zero_division=0),
        "f1_yes": f1_score(y_test, baseline_predictions, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_test, baseline_predictions),
        "roc_auc": roc_auc_score(y_test, baseline_probabilities),
    }
    importance, encoded_importance = grouped_importances(model)
    report = classification_report(
        y_test, predictions, labels=[0, 1], target_names=["No", "Yes"],
        output_dict=True, zero_division=0,
    )
    # Accuracy is displayed separately; its scalar is not a per-class support row.
    report.pop("accuracy", None)
    return {
        "model": model,
        "model_fingerprint": model_version,
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "metrics": metrics,
        "baseline_metrics": baseline_metrics,
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]),
        "report": pd.DataFrame(report).T,
        "importance": importance,
        "encoded_importance": encoded_importance,
    }
