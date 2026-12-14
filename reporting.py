"""Serializable evaluation evidence, without raw client rows or model binaries."""

import hashlib
from importlib.metadata import version
import platform

from pipeline import DATA_PATH, FEATURES, SEED, SOURCE_URL


def evaluation_report(results, data, data_path=DATA_PATH):
    """Describe the exact evaluated model; never fit or change it during export."""
    true_negative, false_positive, false_negative, true_positive = (
        int(value) for value in results["confusion_matrix"].ravel()
    )
    return {
        "report_schema_version": 2,
        "project": "Bank Campaign Explorer",
        "model_source_sha256": results["model_fingerprint"],
        "dataset": {
            "name": "UCI Bank Marketing: bank-additional-full.csv",
            "source": SOURCE_URL,
            "license": "CC BY 4.0",
            "period": "May 2008–November 2010",
            "sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
            "records": len(data),
            "source_columns": data.columns.tolist(),
            "target": "y",
            "target_counts": {str(label): int(count) for label, count in data.y.value_counts().items()},
            "positive_class": {"source_label": "yes", "encoded_label": 1},
        },
        "split": {
            "method": "stratified random train/test split",
            "random_state": SEED,
            "test_fraction": 0.2,
            "training_records": len(results["X_train"]),
            "test_records": len(results["X_test"]),
        },
        "model": {
            "algorithm": "RandomForestClassifier",
            "raw_inputs": FEATURES.copy(),
            "encoded_input_count": len(results["model"].named_steps["preprocess"].get_feature_names_out()),
            "parameters": results["model"].named_steps["classifier"].get_params(),
            "preprocessing": [
                "Deterministic unknown-to-missing replacement for categorical inputs",
                "Training-only median imputation for numeric inputs (complete in supplied file)",
                "Training-only mode imputation for categorical inputs",
                "Training-only one-hot encoding with handle_unknown='ignore'",
                "No scaling: Random Forest uses threshold splits",
            ],
            "excluded_duration_reason": "Call duration is unavailable before the call",
            "probabilities_calibrated": False,
        },
        "test_metrics": {key: float(value) for key, value in results["metrics"].items() if key != "baseline_accuracy"},
        "baseline": {
            "algorithm": "DummyClassifier(strategy='most_frequent')",
            "test_metrics": {key: float(value) for key, value in results["baseline_metrics"].items()},
        },
        "test_confusion_matrix": {
            "row_order_actual": ["no", "yes"],
            "column_order_predicted": ["no", "yes"],
            "values": results["confusion_matrix"].tolist(),
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_positive": true_positive,
        },
        "training_feature_importance": results["importance"].to_dict(orient="records"),
        "environment": {"python": platform.python_version(), **{
            name: version(name)
            for name in ["streamlit", "pandas", "numpy", "scikit-learn", "scipy", "matplotlib", "seaborn"]
        }},
        "limitations": [
            "Historical, single-bank data; not validated for present-day use",
            "Random split does not test generalization to a later period",
            "Client IDs are absent; repeated-client overlap cannot be ruled out",
            "Class imbalance requires more than accuracy for evaluation",
            "Impurity feature importance is not causal and can favour high-cardinality inputs",
        ],
    }
