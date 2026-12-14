"""Regenerate evaluation evidence from the original CSV and fixed training code."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import load_data, train_and_evaluate
from reporting import evaluation_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "evaluation.json")
    args = parser.parse_args()
    data = load_data()
    results = train_and_evaluate(data)
    report = evaluation_report(results, data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"Evaluation report: {args.output}")
    print(f"Test accuracy: {results['metrics']['accuracy']:.2%}")
    print(f"Subscriber recall: {results['metrics']['recall_yes']:.2%}")


if __name__ == "__main__":
    main()
