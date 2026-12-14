# Project requirements and decisions

Source of truth: the student's six-page **Streamlit Project Instructions.pdf**, saved as `libfile_6b85f24f33ac819183839fc9da7725b2`.

Read this file when continuing the project. Use the original PDF if any requirement is ambiguous.

## Confirmed decisions

- Student: Ahmet Baha Büyükadem, number 0515240006.
- User chose banking campaign response prediction.
- User confirmed UCI Bank Marketing was **not used in class**.
- Dataset: UCI `bank-additional-full.csv`; include attribution and CC BY 4.0 licence.
- App language: English to match the course handout; explain work to the student in Turkish.
- Model: Random Forest, with a fixed, manageable set of 12 pre-call inputs. Exclude `duration`.
- Local workspace: `/Users/ahmetbahabuyukadem/Desktop/Streamlit`.
- User's latest instruction explicitly authorizes the assistant to publish the current project to GitHub, then complete final checks. The student will submit the course form themselves.
- Public repository: https://github.com/BahaBadem/pds-streamlit-0515240006. Publication uses normal GitHub web commits because the command-line environment cannot resolve github.com. Preserve the existing remote history.

## Assignment requirements

- Individual classification project, 40 points. No copying a ready-made app or another student's work. AI assistance must be declared and understood by the student.
- Meaningful current problem, non-cliche dataset, no in-class dataset. Suggested minimum ~300 records and five predictive inputs, ideally numeric and categorical.
- Explain relevance, source, observation unit, target, predictors and class balance.
- Data preview, shape, types and describe() summaries.
- At least two of scatter/histogram/box plot; 2–4 explanatory sentences beside each.
- At least two needed preparation techniques, with reasons and before/after evidence. State missingness explicitly. Inspect numeric ranges and explain whether scaling is needed for the chosen model.
- Every learned preparation/selection step must fit training rows only. Use the same fitted pipeline for test rows and form inputs. Never include the target or target-derived inputs as predictors.
- At least one in-class importance method (correlation, chi-squared, RFE, RF importance), applied to training data, with sorted table, bar chart and interpretation linked to charts. Selection and PCA are optional.
- Classifier must be kNN or Random Forest. Fixed train/test split and random state. Show held-out accuracy and error=1-accuracy beside the model.
- Prediction interface for raw inputs; same preparation; visible prediction with accuracy/error alongside it. Probabilities are optional.
- Public GitHub repository with app.py, requirements.txt, dataset or download code, README with student name/number, title, data/source, live app URL, local run instructions, References and AI Use Statement.
- Run locally, deploy on Streamlit Community Cloud, verify anonymous access in a private window.
- Submit through https://forms.gle/ofh8L9KMJic74CRS9 by **18 December 2026, 23:59**.
- Keep the app available and repository public through **18 January 2027**. No repository changes after the deadline.

## Grading weights

| Area | Points |
| --- | ---: |
| Topic, data and problem | 3 |
| Visualization | 7 |
| Preparation | 7 |
| Importance/selection | 6 |
| Model | 8 |
| Prediction form | 5 |
| GitHub/deployment | 4 |
| Total | 40 |

## Workflow constraints

- Report actual results and completed checks honestly. Do not claim publication or submission before verification.
- Keep a readable codebase and explain each stage so the student can review it.
- Use only public, non-identifying client data.
- Treat the old dataset as historical; do not imply current predictive validity.
- Update ROADMAP.md after meaningful checks. Ask about publication only once the local result is concrete and reviewable, unless the user has already authorized it.
