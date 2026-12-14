# Bank Campaign Explorer

An interactive classification app for exploring which historical bank campaign records resulted in a term-deposit subscription.

**Student:** Ahmet Baha Büyükadem  
**Student number:** 0515240006  
**Course:** Programming for Data Science  
**Public repository:** https://github.com/BahaBadem/pds-streamlit-0515240006  
**Live Streamlit app:** Pending deployment

## Problem and relevance

Customer outreach consumes staff time and campaign budgets. This project asks whether a client will subscribe to a term deposit, using information available at contact time. The app helps a marketing analyst explore response patterns and understand a classification workflow. The problem remains relevant; the dataset itself is historical and is not presented as current banking data.

This is a classroom demonstration, not a production customer-targeting system or a financial advice tool. The app interface and explanations are in English, matching the course guideline.

## Dataset

- **Source:** [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing).
- **Creators:** S. Moro, P. Rita and P. Cortez.
- **Citation:** Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. [DOI: 10.24432/C5K306](https://doi.org/10.24432/C5K306).
- **Licence:** [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Exact file:** `bank-additional-full.csv`, 41,188 rows and 21 columns, including 20 original inputs and target `y`.
- **Period:** May 2008 to November 2010, a Portuguese banking institution.
- **Unit of observation:** A client record associated with a campaign contact, including contact history. Client IDs are unavailable, so repeated clients across rows cannot be ruled out.
- **Target:** `y = yes` (subscribed) or `no` (did not subscribe). Encoding: no=0, yes=1.
- **Class counts:** no=36,548; yes=4,640 (11.27%).
- **Missingness:** No empty CSV cells. Several categorical columns use the token `unknown` for missing information.

The original CSV is included unchanged under `data/`, so the app needs no network connection or credentials to load data. The accompanying original UCI data dictionary is also included. No personally identifying client data or user uploads are collected.

## Inputs and prediction timing

The model uses 12 inputs chosen from the data dictionary before test evaluation:

| Numeric | Categorical |
| --- | --- |
| age | job |
| campaign | marital |
| previous | education |
| euribor3m | housing |
| | loan |
| | contact |
| | month |
| | poutcome |

`campaign` means the number of the current/planned contact, including that contact, never future calls. Other inputs describe client background, known contact context or previous campaign history. `euribor3m` is the historical interest-rate context; the form does not retrieve current rates.

`duration` is excluded: it is measured after a call and would not be available for a before-call prediction. The source data dictionary explicitly warns about using it. Other exclusions keep the form compact: `default` has many unknown entries; `day_of_week` is omitted for simplicity; `pdays` uses a special 999 sentinel; and the other macroeconomic series are omitted in favour of one illustrative rate. This subset is not claimed to be optimal.

## Six-step app

1. **Data:** problem, relevance, provenance, rows/columns, target distribution, preview, types, summaries and input dictionary.
2. **Charts:** an interactive histogram, a class-comparison box plot, and a scatter plot. Each has an explanation based on the displayed data.
3. **Preparation:** missing-token handling and training-only imputation; one-hot encoding with before/after examples; numeric ranges and a justified no-scaling decision; an exploratory correlation heatmap.
4. **Importance:** Random Forest impurity importances learned on training data, sorted table and chart, interpretation and caveats. Dummy-column contributions are aggregated to their original input.
5. **Model:** fixed stratified train/test split, pipeline explanation, held-out accuracy/error, subscriber precision/recall/F1, ROC AUC, majority comparison table, report and confusion matrix with actual subscriber/missed-opportunity counts. A downloadable JSON report records the evaluated data checksum, model settings, metrics and importance ranking.
6. **Predict:** a form for all 12 raw inputs, history consistency validation, model prediction and estimated probability. Accuracy and error remain visible beside the result. A warning identifies numeric inputs outside the training range.

## Reproducible modelling

- 80/20 stratified split, `random_state=42` (32,950 training and 8,238 test rows).
- Deterministic conversion of `unknown` to missing values in selected categorical inputs. `poutcome=nonexistent` is a meaningful category and is retained.
- A `ColumnTransformer` inside a scikit-learn `Pipeline` learns numeric medians and categorical modes from **training rows only**. Numeric values are complete in the supplied file, so the numeric imputer is defensive and leaves them unchanged.
- One-hot encoding learns training categories only, with `handle_unknown='ignore'` for unseen inputs.
- Random Forest: 160 trees, maximum depth 12, minimum samples per leaf 4, `class_weight='balanced_subsample'`, `random_state=42`, `n_jobs=2`.
- Random Forest uses threshold splits, so standardization is unnecessary despite different numeric scales.
- All 12 inputs are retained; no PCA, top-k selection, test-set threshold tuning or hyperparameter search is performed.
- The same fitted pipeline processes held-out rows and user inputs. Predictions use the default 0.50 decision threshold.
- Accuracy and error are computed from actual predictions, not hard-coded into the interface. `error_rate = 1 - accuracy`.
- `@st.cache_data` caches CSV loading and `@st.cache_resource` caches the fitted model and evaluation. Both caches use explicit content fingerprints of the CSV and modelling source, so edits invalidate old results.

## Limitations

The target is imbalanced, so high accuracy can coexist with poor subscriber recall. The app displays an always-no baseline and class-specific metrics to make that visible. Balanced training weights do not alter the test distribution.

### Measured local results (14 December 2026)

| Metric | Random Forest |
| --- | ---: |
| Test accuracy | 85.82% |
| Test error rate | 14.18% |
| Subscriber precision | 41.58% |
| Subscriber recall | 63.90% |
| Subscriber F1 | 0.504 |
| Balanced accuracy | 76.25% |
| ROC AUC | 0.809 |

The always-no baseline has 88.74% accuracy, 0% subscriber recall and 50% balanced accuracy. The weighted forest sacrifices overall accuracy to identify more subscribers; it does not outperform the baseline on accuracy. These are fixed held-out results, not an assertion of present-day usefulness.

The data is date ordered, but this project uses the guideline's random-split benchmark. A chronological holdout and independent external validation would be needed to assess future campaigns. With no client identifiers, a disjoint-client split cannot be verified. The data comes from one bank and an older economic period. Age, education and other demographic associations may encode bias. Feature importance describes model use, not causation; impurity scores can favour continuous or high-cardinality inputs. Forest probabilities are not calibrated.

## Run locally

Use Python 3.13 for the pinned environment tested in this project.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL shown by Streamlit, normally `http://localhost:8501`.

On macOS, after dependencies have been installed, run the launcher from the project folder:

```bash
zsh run_app.command
```

It uses the project's virtual environment when present and starts from the correct working directory. Calling it through zsh also works when a download does not retain executable permissions. Keep that Terminal window open while using the app. If an instance is already running, use its URL rather than starting another instance.

On the development Mac, the browser was verified at `http://[::1]:8501` because the server was listening over IPv6. This is a local preview address, not the public submission URL.

To restore the original dataset when network access is available:

```bash
python scripts/download_data.py
```

To run the modelling and app interaction checks:

```bash
python -m unittest discover -s tests -v
```

Generate a fresh machine-readable evaluation report from the fixed pipeline:

```bash
python scripts/export_evaluation.py
```

The default output is `reports/evaluation.json`. The app offers equivalent JSON export in the Model tab and CSV export of the training feature ranking in the Importance tab. These exports do not refit the app's cached model and contain no individual client records.

Run the read-only local readiness checks after any final changes:

```bash
python scripts/check_project.py
python scripts/check_project.py --submission
```

The first command checks files, Python syntax, installed versions, dataset/report fingerprints and metric consistency. The second also checks that README contains repository and live app URLs. Exit codes: 0=checks passed, 1=local failure, 2=a publication field is still pending. URL presence is not proof of deployment or anonymous access. Follow `SUBMISSION_CHECKLIST.md` for the manual checks.

## Repository layout

- `app.py`: six-tab interface, explanations, plots and prediction form.
- `pipeline.py`: selected inputs, preparation, model, metrics and feature importances.
- `reporting.py`: serializable evaluation evidence with dataset checksum and environment versions.
- `project_state.py`: content fingerprints used for cache invalidation and report verification.
- `data/bank-additional-full.csv`: unmodified original UCI data.
- `data/bank-additional-names.txt`: original UCI data dictionary.
- `data/SOURCE.md`: provenance and licence.
- `requirements.txt`: pinned runtime dependencies.
- `.streamlit/config.toml`: application theme.
- `scripts/download_data.py`: restore data from the official UCI archive.
- `scripts/export_evaluation.py`: regenerate the evaluation report from the CSV and fixed model.
- `scripts/check_project.py`: read-only checks of local readiness and publication fields.
- `run_app.command`: macOS launcher using the project's environment and working directory.
- `tests/test_project.py`: modelling invariants and Streamlit interactions.
- `reports/evaluation.json`: the actual locally generated evaluation report.
- `PROJECT_EXPLANATION_TR.md`: a Turkish explanation for student review.
- `PROJECT_GUIDELINES.md`: project requirements retained for ongoing work.
- `ROADMAP.md`: verified progress and remaining submission steps.
- `SUBMISSION_CHECKLIST.md`: rubric mapping and manual launch/deployment/submission checklist.

## Deploy and submit

The student authorized publication of the complete current project to the linked public repository. The folder structure, including `data/` and `.streamlit/`, must remain intact. The live deployment and anonymous access must be verified before submitting the course form.

1. Publish this project to a **public** repository, suggested name `pds-streamlit-0515240006`. Exclude virtual environments, temporary files and secrets.
2. In [Streamlit Community Cloud](https://share.streamlit.io), select the repository, branch, `app.py` and Python 3.13, then deploy.
3. Replace the pending repository/app fields above with verified links. Open the deployed app in a private browser window and submit a prediction.
4. Submit the name, student number, public repository URL and deployed URL through the [course form](https://forms.gle/ofh8L9KMJic74CRS9) by **18 December 2026, 23:59**.
5. Keep the repository public and the app available until at least **18 January 2027**. Do not change the repository after the deadline; the last pre-deadline commit is graded.

## References

1. [UCI Bank Marketing dataset, citation and licence](https://archive.ics.uci.edu/dataset/222/bank+marketing), including the supplied data dictionary and its duration warning.
2. [scikit-learn: Column Transformer with Mixed Types](https://scikit-learn.org/stable/auto_examples/compose/plot_column_transformer_mixed_types.html), for the imputer/encoder/ColumnTransformer/Pipeline pattern. The application implementation is original to this project.
3. [scikit-learn: RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html).
4. [scikit-learn: Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html), especially data leakage and pipelines.
5. [Streamlit API reference](https://docs.streamlit.io/develop/api-reference), for tabs, forms, dataframes and caching.
6. [Streamlit AppTest](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest), for app interaction checks.
7. Course handout: *Streamlit Project Instructions.pdf*, supplied by the student.

## AI Use Statement

OpenAI ChatGPT (Codex) assisted with interpreting the assignment, evaluating dataset suitability, drafting this application's code, explanations, README and verification checks, and diagnosing the local Python environment. AI assistance included substantial code generation. The data came from the official UCI source; the pipeline and metrics are executed on the actual data, and verification is recorded in `ROADMAP.md`. No ready-made app or another student's project was copied.

**Student review remains required before submission:** Ahmet Baha Büyükadem must inspect and understand the generated code, verify the explanations and results, make any needed corrections, and be able to explain the implementation. Automated checks do not establish student understanding or authorship. Update this statement truthfully with the review actually completed.
