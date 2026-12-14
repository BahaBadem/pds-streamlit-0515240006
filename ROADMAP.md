# Project progress

## Local implementation

- [x] Read the six-page assignment and retain requirements in PROJECT_GUIDELINES.md.
- [x] Confirm banking topic, dataset not used in class, and student number.
- [x] Download original UCI data and retain attribution, licence and data dictionary.
- [x] Implement six tabs with explanations, interactive charts and prediction form.
- [x] Exclude duration; fit imputation/encoding/model on training rows only.
- [x] Add training-only RF importance, sorted ranking and chart.
- [x] Display real held-out metrics, baseline and confusion matrix.
- [x] Add README, references, truthful AI use declaration and pinned requirements.
- [x] Verify modelling invariants and app interactions (13 checks passed after the third implementation pass).
- [x] Verify the live local app in a browser at http://[::1]:8501 (desktop).

## Student review and publication

The student subsequently authorized the assistant to publish the complete project and finish the final checks. The initial remote history is preserved. Command-line Git cannot resolve github.com in this environment, so the assistant is publishing through ordinary GitHub web commits. The course form will be submitted by the student.

- [ ] Student reviews the code and can explain the pipeline, charts, split, metrics and duration exclusion.
- [x] Create a public GitHub repository and insert its verified URL in README.
- [x] Verify the complete current project has been published to the repository (all 21 file contents match).
- [ ] Deploy on Streamlit Community Cloud with Python 3.13 and insert the verified app URL.
- [ ] Test the deployed URL anonymously and submit predictions.
- [ ] Student submits the form by 18 December 2026, 23:59.
- [ ] Keep the app online and repository public through 18 January 2027; freeze repository changes after the deadline.

## Second implementation pass

- [x] Compute the majority baseline's full test metrics and show a direct comparison table.
- [x] Explain actual false-positive and missed-subscriber counts beside the confusion matrix.
- [x] Add evaluation JSON and importance CSV downloads from the app.
- [x] Add reproducible export script with source checksum, versions and fixed model settings.
- [x] Explain predictions outside numeric training ranges.
- [x] Add Turkish code-review notes for the student.
- [x] Verify the updated app, export report and new input-range behaviour (11 tests passed in 19.563 seconds).

Second-pass evidence: `reports/evaluation.json` was generated from the original CSV and fixed model. On the 8,238 test records, the confusion matrix is [[6477, 833], [335, 593]] with actual labels as rows and predicted labels as columns, both ordered no/yes. The export was checked against these counts and the source checksum. Form predictions, history consistency and the out-of-training-range explanation passed AppTest. No further remote commit or push was performed after the user's instruction to handle Git themselves.

## Third implementation pass: reproducibility and handoff

- [x] Add explicit data/model fingerprints to the Streamlit cache keys.
- [x] Add the trained-model source fingerprint and Python version to the evaluation report.
- [x] Regenerate the report and verify that it matches both current data and current model code.
- [x] Add run_app.command for macOS and check its zsh syntax.
- [x] Add scripts/check_project.py; all 10 local checks passed.
- [x] Add SUBMISSION_CHECKLIST.md with rubric mapping and manual verification steps.
- [x] Run 13 tests successfully in 22.884 seconds, including cache reuse/invalidation and missing-data startup handling.
- [x] User confirmed the app opens at http://localhost:8501.
- [x] Assistant live-browser check: localhost and 127.0.0.1 initially returned connection refused. Read-only port inspection showed an IPv6 listener; http://[::1]:8501 worked. The assistant verified all six tabs, a histogram-variable change, loaded chart images, prediction, rejection of inconsistent previous-contact history, correction back to a valid prediction, CSV download and JSON download. Desktop metric truncation was found and fixed, then checked visually after reload. Downloaded JSON matches the local report; CSV contains 12 ranked inputs summing to one. Phone-width layout remains an optional manual check.
- [ ] Submission-mode check: local checks and repository URL presence passed; exit 2 correctly reports the missing deployed app URL. This does not claim anonymous deployment access.

Latest Git read-only status: local repository exists, but it has no commit and no origin configured. The user controls linking, committing and pushing. The local URL-named experiment directory was preserved and excluded by .gitignore.

Publication update: the student created local commit 16af48b ("coding and local verification completed") and then explicitly asked the assistant to upload it. The local working tree was clean at that point. All 21 project files have been published through ordinary GitHub web commits, preserving remote history. GitHub's recursive tree at 9aa1436c4b8aefb4ab6b468d529fd20f3d55eb8d was compared with Git blob hashes of the local files: all 21 contents matched, including the full CSV, model code, configuration, tools, tests and report. Subsequent publication-checklist updates do not change the evaluated model. No force push or history rewrite is used. Streamlit Cloud deployment, anonymous access and form submission remain pending.

## Environment note

The initial empty virtual environment could not install from PyPI because command-line network resolution failed. Existing system packages were available, but the system SciPy extension failed to load. A matching official PyPI SciPy 1.15.3 macOS ARM64 wheel was downloaded and installed into the project virtual environment. For this local environment, system site packages are enabled and the repaired local SciPy takes precedence. On another machine or Community Cloud, create a clean environment and install requirements.txt normally.

## Verification results

Verified 14 December 2026:

- `python -m unittest discover -s tests -v`: **9 checks passed** in 18.257 seconds on the first complete run.
- The source has 41,188 rows, 21 original columns, and the expected 36,548 no / 4,640 yes outcomes.
- Training/test indices are disjoint and cover the dataset; the target balance is preserved.
- The fitted pipeline receives only the 12 selected inputs, excluding duration and y.
- Imputer statistics and encoder categories match training values. Missing numeric values, unknown tokens and an unseen category can be predicted without refitting.
- Metrics match actual held-out predictions; importances sum to one and are sorted.
- Streamlit AppTest opens all six tabs without exceptions. Default prediction works, inconsistent prior-contact history is rejected, valid past success works, and chart controls can change.
- Test accuracy 85.8218%, error 14.1782%, subscriber precision 41.5849%, recall 63.9009%, F1 0.5038, balanced accuracy 76.2528%, ROC AUC 0.8093. Majority baseline accuracy 88.7351%.
- The runtime denied binding the local server port (`PermissionError: Operation not permitted`), so **a live browser preview has not been verified**. Start the app from the student's own Terminal to continue that check. AppTest is not claimed as anonymous deployment verification.

The local files are a reviewable implementation; public GitHub publication, deployment, anonymous access, student understanding and form submission remain pending.
