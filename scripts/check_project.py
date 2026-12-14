"""Read-only checks of local files and reproducibility; does not publish or submit."""

import argparse
import ast
from collections import Counter
import csv
from importlib import metadata
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from project_state import DATA_PATH, file_fingerprint, model_fingerprint

REQUIRED_FILES = [
    "app.py", "pipeline.py", "reporting.py", "project_state.py", "requirements.txt",
    "README.md", ".streamlit/config.toml", "data/bank-additional-full.csv",
    "data/bank-additional-names.txt", "data/SOURCE.md", "reports/evaluation.json",
    "tests/test_project.py", "scripts/download_data.py", "scripts/export_evaluation.py",
]


def check_project(submission=False):
    checks = []

    def record(ok, message):
        checks.append(("PASS" if ok else "FAIL", message))

    missing = [name for name in REQUIRED_FILES if not (ROOT / name).is_file() or (ROOT / name).stat().st_size == 0]
    record(not missing, "Required files present" if not missing else "Missing/empty: " + ", ".join(missing))

    syntax_errors = []
    python_files = [ROOT / name for name in ["app.py", "pipeline.py", "reporting.py", "project_state.py"]]
    python_files += list((ROOT / "scripts").glob("*.py")) + list((ROOT / "tests").glob("*.py"))
    for path in python_files:
        try:
            ast.parse(path.read_text(), filename=str(path.relative_to(ROOT)))
        except (OSError, SyntaxError) as error:
            syntax_errors.append(str(error))
    record(not syntax_errors, "Python syntax valid" if not syntax_errors else "Python syntax/read errors: " + "; ".join(syntax_errors))

    dependency_errors = []
    try:
        for line in (ROOT / "requirements.txt").read_text().splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            name, expected = line.split("==", 1)
            try:
                actual = metadata.version(name)
            except metadata.PackageNotFoundError:
                dependency_errors.append(f"{name} is not installed")
                continue
            if actual != expected:
                dependency_errors.append(f"{name}: installed {actual}, expected {expected}")
        record(not dependency_errors, "Installed package versions match requirements.txt" if not dependency_errors else "; ".join(dependency_errors))
    except (OSError, ValueError) as error:
        record(False, f"Cannot check requirements: {error}")

    try:
        with DATA_PATH.open(newline="") as source:
            rows = csv.DictReader(source, delimiter=";")
            columns = rows.fieldnames
            counts = Counter(row["y"] for row in rows)
        row_count = sum(counts.values())
        record(row_count >= 300 and set(counts) == {"no", "yes"}, f"Classification dataset: {row_count:,} records, classes {dict(counts)}")
        report = json.loads((ROOT / "reports/evaluation.json").read_text())
        record(report["dataset"]["sha256"] == file_fingerprint(DATA_PATH), "Evaluation report matches current CSV contents")
        record(report.get("model_source_sha256") == model_fingerprint(), "Evaluation report matches current model code")
        record(report["dataset"]["records"] == row_count and report["dataset"]["target_counts"] == dict(counts)
               and report["dataset"]["source_columns"] == columns, "Report row counts, classes and source columns match the CSV")
        matrix = report["test_confusion_matrix"]["values"]
        tn, fp = matrix[0]
        fn, tp = matrix[1]
        total = tn + fp + fn + tp
        test_metrics = report["test_metrics"]
        metrics_valid = (
            total == report["split"]["test_records"]
            and total + report["split"]["training_records"] == row_count
            and math.isclose(test_metrics["accuracy"], (tn + tp) / total)
            and math.isclose(test_metrics["error_rate"], 1 - test_metrics["accuracy"])
            and math.isclose(test_metrics["recall_yes"], tp / (tp + fn))
            and math.isclose(test_metrics["precision_yes"], tp / (tp + fp))
        )
        record(metrics_valid, "Exported metrics agree with held-out confusion counts")
        model_inputs = report["model"]["raw_inputs"]
        record(len(model_inputs) >= 5 and "y" not in model_inputs and "duration" not in model_inputs,
               "Model inputs exclude the target and after-call duration")
    except (OSError, ValueError, KeyError, TypeError, IndexError, ZeroDivisionError) as error:
        record(False, f"Dataset/report check could not complete: {error}")

    try:
        readme = (ROOT / "README.md").read_text()
        record(all(text in readme for text in ["Ahmet Baha Büyükadem", "0515240006", "## References", "## AI Use Statement"]),
               "README includes student identity, references and AI use statement")
        if submission:
            repository = re.search(r"\*\*Public repository:\*\*\s+https://github\.com/[^\s/]+/[^\s/]+", readme)
            app_url = re.search(r"\*\*Live Streamlit app:\*\*\s+https://[a-z0-9-]+\.streamlit\.app(?:/)?(?:\s|$)", readme)
            record(bool(repository), "README contains a GitHub repository URL (presence only)")
            checks.append(("PASS" if app_url else "PENDING", "README contains a deployed app URL (presence only)" if app_url else "Add the verified deployed app URL to README"))
    except OSError as error:
        record(False, f"Cannot read README: {error}")
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", action="store_true", help="Also check that README contains repository and live app URLs")
    args = parser.parse_args()
    checks = check_project(submission=args.submission)
    for status, message in checks:
        print(f"{status}: {message}")
    print("Manual checks remain: live browser behaviour, anonymous deployed access, student code review and form submission.")
    if any(status == "FAIL" for status, _ in checks):
        print("Regenerate stale reports with: python scripts/export_evaluation.py")
        return 1
    if any(status == "PENDING" for status, _ in checks):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
