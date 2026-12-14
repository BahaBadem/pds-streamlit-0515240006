"""Streamlit interface. Run with: python -m streamlit run app.py.

Widget and caching references: https://docs.streamlit.io/develop/api-reference
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from pipeline import (
    CATEGORICAL_FEATURES, DESCRIPTIONS, FEATURES, LABELS, NUMERIC_FEATURES,
    SEED, SOURCE_URL, load_data, make_features, train_and_evaluate,
)
from reporting import evaluation_report
from project_state import DATA_PATH, file_fingerprint, model_fingerprint

st.set_page_config(page_title="Bank Campaign Explorer", page_icon="📊", layout="wide")
COLORS = {"no": "#7C8A9C", "yes": "#B9364B"}
sns.set_theme(style="whitegrid", rc={
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "#FCFAF7", "axes.facecolor": "#FCFAF7",
    "grid.alpha": 0.25, "axes.titleweight": "bold",
})
st.markdown("""
<style>
.block-container {padding-top: 2.2rem; max-width: 1450px;}
h1 {letter-spacing: -.045em; font-weight: 750 !important;}
h2, h3 {letter-spacing: -.025em;}
[data-testid="stMetric"] {background: #F3EEEA; border-radius: 12px; padding: 16px;}
[data-testid="stMetricValue"] {font-size: 1.65rem;}
[data-testid="stSidebar"] {border-right: 1px solid #E4DDD5;}
[data-testid="stSidebar"] [data-testid="stMetric"] {padding: 12px 10px;}
[data-testid="stSidebar"] [data-testid="stMetricValue"] {font-size: 1.5rem;}
.eyebrow {color: #B9364B; font-size: .78rem; font-weight: 700; letter-spacing: .14em;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def cached_data(dataset_version, model_version):
    # Explicit keys keep validation/data fresh after CSV or pipeline edits.
    return load_data()


@st.cache_resource
def cached_results(dataset_version, model_version):
    return train_and_evaluate(cached_data(dataset_version, model_version))


def show_figure(fig):
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def show_performance(metrics):
    col1, col2 = st.columns(2)
    col1.metric("Test accuracy", f"{metrics['accuracy']:.1%}")
    col2.metric("Test error rate", f"{metrics['error_rate']:.1%}")


try:
    dataset_version = file_fingerprint(DATA_PATH)
    model_version = model_fingerprint()
    data = cached_data(dataset_version, model_version)
    with st.spinner("Preparing the training pipeline and test evaluation…"):
        results = cached_results(dataset_version, model_version)
except (FileNotFoundError, ValueError) as error:
    st.error(f"The dataset could not be loaded: {error}")
    st.info("Restore data/bank-additional-full.csv from the official UCI download.")
    st.stop()

model = results["model"]
metrics = results["metrics"]
X_train, X_test = results["X_train"], results["X_test"]
preprocessor = model.named_steps["preprocess"]
numeric_imputer = preprocessor.named_transformers_["numeric"].named_steps["imputer"]
category_pipeline = preprocessor.named_transformers_["categorical"]
categorical_imputer = category_pipeline.named_steps["imputer"]
encoder = category_pipeline.named_steps["encoder"]

with st.sidebar:
    st.markdown('<p class="eyebrow">BANK CAMPAIGN EXPLORER</p>', unsafe_allow_html=True)
    st.header("Model snapshot")
    st.caption("One fixed model · one held-out test set")
    show_performance(metrics)
    st.metric("Recall · subscribed clients", f"{metrics['recall_yes']:.1%}")
    st.caption("Recall: the share of actual subscribers the model identifies.")
    st.divider()
    st.write("**Random Forest** · 160 trees")
    st.write(f"Training: **{len(X_train):,}** rows")
    st.write(f"Test: **{len(X_test):,}** rows")
    st.caption(f"80/20 stratified split · random_state={SEED}")
    st.markdown(f"[UCI dataset & licence]({SOURCE_URL})")
    st.divider()
    st.caption("Ahmet Baha Büyükadem · 0515240006")
    st.caption("Programming for Data Science · Term Project")

st.markdown('<p class="eyebrow">FROM CAMPAIGN DATA TO A CLASSIFICATION DECISION</p>', unsafe_allow_html=True)
st.title("Who might say yes?")
st.write(
    "Explore historical bank campaigns, understand the inputs, and predict whether "
    "a contacted client will subscribe to a term deposit."
)
overview_metrics = st.columns(4)
overview_metrics[0].metric("Campaign records", f"{len(data):,}")
overview_metrics[1].metric("Model inputs", len(FEATURES))
overview_metrics[2].metric("Historical subscription rate", f"{data.y.eq('yes').mean():.1%}")
overview_metrics[3].metric("Prediction timing", "Before call")
st.caption("Historical Portuguese bank data, May 2008–November 2010. This classroom model is not validated for present-day banking campaigns.")
st.divider()

tabs = st.tabs([
    "01 · Data", "02 · Charts", "03 · Preparation",
    "04 · Importance", "05 · Model", "06 · Predict",
])

with tabs[0]:
    st.header("The campaign, the client, the outcome")
    left, right = st.columns([1.6, 1])
    with left:
        st.write(
            "Banks have limited time for customer outreach. Anticipating campaign response "
            "can help marketing teams understand which historical client and contact "
            "characteristics are associated with subscriptions, and study how to allocate calls. "
            "The question remains relevant, while these older records provide a reproducible learning example."
        )
        st.markdown(f"**Dataset:** UCI Bank Marketing · `bank-additional-full.csv` · [original source]({SOURCE_URL})")
        st.write(
            "Each row is a client record associated with a campaign contact, including previous "
            "contact history. The source provides no client identifier, so we cannot verify whether "
            "different rows represent repeated clients. Target **y** is **yes** if the client subscribed "
            "to a term deposit and **no** otherwise."
        )
        st.info(
            "The model uses 12 explicitly chosen inputs available at contact time. "
            "Call duration is excluded because it is known only after the call. "
            "Other source columns remain available for inspection, but do not enter the model."
        )
    with right:
        counts = data.y.value_counts().reindex(["no", "yes"])
        fig, ax = plt.subplots(figsize=(5, 3.3))
        ax.bar(["No", "Yes"], counts.values, color=[COLORS["no"], COLORS["yes"]])
        ax.set(title="Did the client subscribe?", ylabel="Number of records")
        for i, count in enumerate(counts):
            ax.text(i, count + 350, f"{count:,}", ha="center")
        ax.set_ylim(0, counts.max() * 1.17)
        show_figure(fig)
        st.caption("The target is imbalanced: most campaign records end without a subscription.")
    st.subheader("Original data preview")
    st.caption(f"Shape: {data.shape[0]:,} rows × {data.shape[1]} source columns, including the target.")
    st.dataframe(data.head(25), hide_index=True, width="stretch")
    with st.expander("Data types and summary statistics"):
        st.dataframe(data.dtypes.astype(str).rename("Data type"), width="stretch")
        st.dataframe(data.describe().T, width="stretch")
        st.dataframe(data.describe(include=["object", "str"]).T, width="stretch")
    with st.expander("The 12 model inputs and why these columns"):
        st.dataframe(pd.DataFrame([
            {"Variable": feature, "Meaning": DESCRIPTIONS[feature],
             "Type": "Numeric" if feature in NUMERIC_FEATURES else "Categorical"}
            for feature in FEATURES
        ]), hide_index=True, width="stretch")
        st.write(
            "These inputs cover client background, current contact context and prior campaign history. "
            "The small, fixed set keeps the prediction form manageable. It was chosen from the data "
            "dictionary before evaluation, not by searching for the best test score."
        )
        st.write(
            "Excluded: duration (not known before the call), default (many unknown entries), "
            "day_of_week (simpler interface), pdays (special 999 sentinel), and the additional "
            "macroeconomic columns (a compact example uses euribor3m). "
            "No claim is made that this subset is optimal."
        )

with tabs[1]:
    st.header("See the patterns before fitting a model")
    st.caption("Exploratory charts use the full source data; these charts do not fit or alter the model.")
    chart_left, chart_right = st.columns([1.7, 1])
    with chart_left:
        hist_feature = st.selectbox("Histogram variable", NUMERIC_FEATURES, format_func=LABELS.get)
        fig, ax = plt.subplots(figsize=(7, 3.8))
        sns.histplot(data=data, x=hist_feature, bins=30, color=COLORS["yes"], ax=ax)
        ax.set(title=f"Distribution of {LABELS[hist_feature]}", xlabel=LABELS[hist_feature], ylabel="Number of records")
        show_figure(fig)
    with chart_right:
        st.subheader("01 / Distribution")
        q = data[hist_feature].quantile([0.25, 0.5, 0.75])
        st.write(
            f"The histogram counts records at different values of {hist_feature}. "
            f"The median is {q.loc[0.5]:.2f}; the middle half lies between "
            f"{q.loc[0.25]:.2f} and {q.loc[0.75]:.2f}. "
            "Dense and sparse regions help us see which inputs are well represented; "
            "a single distribution does not tell us which class will occur."
        )
        st.caption("Extreme recorded values are retained; no outlier threshold is learned from the test set.")
    st.divider()
    chart_left, chart_right = st.columns([1.7, 1])
    with chart_left:
        box_feature = st.selectbox("Compare classes using", NUMERIC_FEATURES, index=3, format_func=LABELS.get)
        fig, ax = plt.subplots(figsize=(7, 3.8))
        sns.boxplot(data=data, x="y", y=box_feature, hue="y", order=["no", "yes"],
                    palette=COLORS, legend=False, ax=ax)
        ax.set(title=f"{LABELS[box_feature]} by subscription outcome",
               xlabel="Subscribed to a term deposit?", ylabel=LABELS[box_feature])
        show_figure(fig)
    with chart_right:
        st.subheader("02 / Class comparison")
        medians = data.groupby("y")[box_feature].median()
        st.write(
            f"The boxes compare the middle half of {box_feature} for each target class; "
            "points outside the whiskers show unusually high or low observations. "
            f"The medians are {medians['no']:.2f} for no and {medians['yes']:.2f} for yes. "
            "Differences can suggest a useful predictor, but overlapping values mean "
            "that this variable alone cannot perfectly separate the outcomes."
        )
    st.divider()
    chart_left, chart_right = st.columns([1.7, 1])
    with chart_left:
        plot_sample = data.sample(n=min(2500, len(data)), random_state=SEED)
        fig, ax = plt.subplots(figsize=(7, 3.8))
        sns.scatterplot(data=plot_sample, x="age", y="euribor3m", hue="y", palette=COLORS,
                        hue_order=["no", "yes"], s=17, alpha=.35, ax=ax)
        ax.set(title="Age and interest-rate context", xlabel=LABELS["age"], ylabel=LABELS["euribor3m"])
        ax.legend(title="Subscribed?")
        show_figure(fig)
    with chart_right:
        st.subheader("03 / Two variables together")
        st.write(
            "Each point is one record, coloured by subscription outcome, in a fixed random "
            "sample of 2,500 rows to reduce overplotting. Horizontal bands reflect repeated "
            "interest-rate conditions across many clients. The classes overlap, so interactions "
            "and additional inputs may help; this association is not evidence of causation."
        )

with tabs[2]:
    st.header("Prepare the inputs without looking ahead")
    st.write("All statistics and categories below come from the training set. Test rows are transformed with those same fitted steps.")
    st.subheader("1 / Missing values → training-set imputation")
    st.write(
        "The CSV has no empty cells, but 'unknown' indicates missing information in several "
        "categorical inputs. We convert only that token to missing and fill each such field "
        "with its most frequent training value. 'nonexistent' in poutcome is kept because "
        "having no previous campaign is meaningful."
    )
    clean_features = make_features(data)
    missing_table = pd.DataFrame({
        "Empty cells in original CSV": data[FEATURES].isna().sum(),
        "Unknown tokens": data[FEATURES].eq("unknown").sum(),
        "Missing after token conversion": clean_features.isna().sum(),
    })
    st.dataframe(missing_table, width="stretch")
    st.caption("This count describes the whole dataset. Fill values are fitted on training rows only.")
    cat_before = X_train[CATEGORICAL_FEATURES]
    cat_after = pd.DataFrame(categorical_imputer.transform(cat_before),
                             columns=CATEGORICAL_FEATURES, index=X_train.index)
    fill_table = pd.DataFrame({
        "Input": CATEGORICAL_FEATURES,
        "Training missing before": cat_before.isna().sum().values,
        "Training fill value (mode)": categorical_imputer.statistics_,
        "Training missing after": cat_after.isna().sum().values,
    })
    st.dataframe(fill_table, hide_index=True, width="stretch")
    affected_rows = cat_before.index[cat_before.isna().any(axis=1)][:6]
    before_col, after_col = st.columns(2)
    before_col.write("**Before · records with missing categorical inputs**")
    before_col.dataframe(cat_before.loc[affected_rows], width="stretch")
    after_col.write("**After · filled using training modes**")
    after_col.dataframe(cat_after.loc[affected_rows], width="stretch")
    st.caption("Numeric inputs have no missing values in this file. A training-median imputer remains in the pipeline as a defensive step; it does not change these complete numeric inputs.")

    st.subheader("2 / Categories → one-hot encoded inputs")
    st.write(
        "A tree model requires numeric inputs. One-hot encoding creates a separate 0/1 column "
        "for each training category without imposing a false order on jobs or contact channels. "
        "The encoder uses handle_unknown='ignore': a previously unseen category produces "
        "zeros for that field's known categories, without refitting."
    )
    before_col, after_col = st.columns(2)
    before_col.write("**Before · filled contact channel**")
    before_col.dataframe(cat_after[["contact"]].head(6), width="stretch")
    encoded_preview = pd.DataFrame(encoder.transform(cat_after.head(6).to_numpy()),
                                   columns=encoder.get_feature_names_out(CATEGORICAL_FEATURES))
    after_col.write("**After · contact indicator columns**")
    after_col.dataframe(encoded_preview.filter(regex="^contact_"), width="stretch")
    st.caption(f"The {len(FEATURES)} raw model inputs become {len(preprocessor.get_feature_names_out())} numeric columns. This preview uses the actual fitted encoder.")

    st.subheader("Scale check / Does this model need standardization?")
    ranges = X_train[NUMERIC_FEATURES].agg(["min", "max", "mean", "std"]).T
    st.dataframe(ranges.style.format("{:.3f}"), width="stretch")
    st.success(
        "Decision: do not standardize. Random Forest splits one feature at a time using "
        "thresholds and is not distance based. These different numeric ranges do not require "
        "a scaler. A kNN alternative would need a scaler fitted inside the training pipeline."
    )
    with st.expander("Additional exploration / Numeric correlations"):
        corr = data[NUMERIC_FEATURES].corr()
        fig, ax = plt.subplots(figsize=(6, 3.8))
        sns.heatmap(corr, annot=True, fmt=".2f", center=0, vmin=-1, vmax=1,
                    cmap="RdBu_r", ax=ax)
        ax.set_title("Predictor correlations (exploration only)")
        show_figure(fig)
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
        pair = upper.abs().idxmax()
        st.write(
            f"The strongest absolute pairwise linear correlation among the selected numeric "
            f"inputs is {pair[0]} vs {pair[1]} (r={upper.loc[pair]:.2f}). "
            "Correlation describes linear association, not causation or complete redundancy. "
            "This exploratory heatmap does not select or remove model inputs."
        )

with tabs[3]:
    st.header("Which inputs does the forest use most?")
    st.write(
        "Random Forest mean-decrease-in-impurity importance is appropriate for a model with "
        "numeric and one-hot encoded categorical inputs. All importances come from trees fitted "
        "on the training set only. Contributions from a variable's dummy columns are summed "
        "back to its original name."
    )
    ranking = results["importance"]
    chart_col, table_col = st.columns([1.4, 1])
    with chart_col:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ordered = ranking.iloc[::-1]
        ax.barh(ordered.feature, ordered.importance, color=COLORS["yes"])
        ax.set(title="Feature importance · training set only", xlabel="Share of total impurity reduction", ylabel="Input")
        show_figure(fig)
    with table_col:
        st.dataframe(ranking.style.format({"importance": "{:.2%}"}), hide_index=True, width="stretch")
    st.write(
        f"The three highest-ranked inputs are **{', '.join(ranking.feature.head(3))}**. "
        f"The least-used input is **{ranking.feature.iloc[-1]}**. "
        "A high rank means that the fitted forest often uses the input to reduce impurity; "
        "it does not mean that changing it will cause a customer to subscribe."
    )
    euribor_rank = int(ranking.index[ranking.feature.eq("euribor3m")][0]) + 1
    euribor_medians = data.groupby("y").euribor3m.median()
    st.write(
        f"For example, euribor3m ranks {euribor_rank} of {len(FEATURES)}. The chart in step 02 "
        f"shows class medians of {euribor_medians['no']:.2f}% (no) and "
        f"{euribor_medians['yes']:.2f}% (yes), linking the ranking to observed rate context. "
        "Previous campaign results also have a plausible business interpretation as past engagement."
    )
    st.info(
        "Impurity importance can favour continuous inputs or variables with many categories, "
        "and correlated inputs can share importance. All 12 inputs are retained: no top-k "
        "selection or PCA is applied, and no test scores were used to choose the ranking."
    )
    with st.expander("Inspect individual encoded-column importances"):
        st.dataframe(results["encoded_importance"], hide_index=True, width="stretch")
    st.download_button(
        "Download feature importance (CSV)",
        ranking.to_csv(index=False).encode("utf-8"),
        file_name="bank-campaign-feature-importance.csv", mime="text/csv", on_click="ignore",
    )

with tabs[4]:
    st.header("Train once. Evaluate on held-out records.")
    st.write(
        "Random Forest combines many trees and can capture nonlinear patterns and interactions "
        "without scaling. The fixed model uses 160 trees, maximum depth 12 and at least 4 training "
        "samples per leaf. Balanced subsample weights give the minority class more influence "
        "during training; they do not resample or change the test set."
    )
    st.code("12 raw inputs → train/test split → training-only imputation + encoding → Random Forest", language=None)
    st.write(
        f"The stratified split assigns {len(X_train):,} rows to training and {len(X_test):,} "
        f"to testing with random_state={SEED}. The pipeline is fitted only on training rows. "
        "The same fitted pipeline transforms test records and form inputs; the test set is "
        "not used to learn categories, fill values, tree splits or feature importances."
    )
    show_performance(metrics)
    secondary = st.columns(4)
    for col, key, title in zip(secondary,
        ["precision_yes", "recall_yes", "f1_yes", "roc_auc"],
        ["Precision · yes", "Recall · yes", "F1 · yes", "ROC AUC"]):
        col.metric(title, f"{metrics[key]:.3f}")
    st.warning(
        f"Always predicting 'no' gives {metrics['baseline_accuracy']:.1%} accuracy on this "
        f"test set. Compare that with the forest's {metrics['accuracy']:.1%}; accuracy alone "
        "can hide missed subscribers. Recall counts how many actual subscribers were found, "
        "and precision counts how many predicted subscribers actually subscribed. "
        f"The always-no baseline has 0% subscriber recall and 50% balanced accuracy; "
        f"the forest's balanced accuracy is {metrics['balanced_accuracy']:.1%}."
    )
    st.subheader("Compare with the majority baseline")
    metric_names = {
        "accuracy": "Accuracy", "error_rate": "Error rate",
        "recall_yes": "Subscriber recall", "precision_yes": "Subscriber precision",
        "f1_yes": "Subscriber F1", "balanced_accuracy": "Balanced accuracy",
    }
    comparison = pd.DataFrame([
        {"Metric": title, "Random Forest": metrics[key],
         "Always-no baseline": results["baseline_metrics"][key]}
        for key, title in metric_names.items()
    ])
    st.dataframe(comparison.style.format({"Random Forest": "{:.1%}", "Always-no baseline": "{:.1%}"}),
                 hide_index=True, width="stretch")
    chart_col, report_col = st.columns([1, 1.2])
    with chart_col:
        fig, ax = plt.subplots(figsize=(4.7, 3.7))
        sns.heatmap(results["confusion_matrix"], annot=True, fmt="d", cmap="Reds", cbar=False,
                    xticklabels=["No", "Yes"], yticklabels=["No", "Yes"], ax=ax)
        ax.set(title="Confusion matrix · test set", xlabel="Predicted class", ylabel="Actual class")
        show_figure(fig)
    with report_col:
        st.subheader("Classification report")
        st.dataframe(results["report"].round(3), width="stretch")
        st.caption("Positive class: yes. Default probability decision threshold: 0.50. No threshold tuning is performed on the test set.")
    tn, fp, fn, tp = (int(value) for value in results["confusion_matrix"].ravel())
    st.write(
        f"Out of {tp + fn:,} actual subscribers in the test set, the forest finds {tp:,} "
        f"and misses {fn:,}. It also predicts 'yes' for {fp:,} clients who do not subscribe. "
        "Missed subscribers represent lost opportunities; false positives represent calls "
        "that may not convert. No cost estimate is made because campaign costs are not provided."
    )
    st.download_button(
        "Download evaluation report (JSON)",
        json.dumps(evaluation_report(results, data), indent=2, ensure_ascii=False, allow_nan=False),
        file_name="bank-campaign-evaluation.json", mime="application/json", on_click="ignore",
    )
    st.caption("Includes the data checksum, fixed split, model settings, real test metrics, baseline, confusion matrix and training feature ranking. It contains no individual client records.")
    st.subheader("What this evaluation can and cannot tell us")
    st.write(
        "This is a random-split benchmark on historical records, not a forecast of future campaign "
        "performance. The source file is date ordered; a time-based holdout would better test a "
        "future deployment. Repeated-client overlap cannot be ruled out without client IDs. "
        "The data is from one Portuguese bank in 2008–2010; its economic context and customer "
        "mix may not transfer to another bank or to today."
    )

with tabs[5]:
    st.header("Try a campaign scenario")
    st.write("Enter a hypothetical client's known details and the planned contact context. The saved training pipeline will return a subscription prediction.")
    form_col, result_col = st.columns([1.65, 1])
    with form_col:
        with st.form("prediction_form"):
            a, b = st.columns(2)
            inputs = {}
            with a:
                inputs["age"] = st.number_input(LABELS["age"], min_value=17, max_value=98, value=38, step=1)
                inputs["campaign"] = st.number_input(LABELS["campaign"], min_value=1, max_value=56, value=1, step=1,
                    help="Include the current planned call. Do not enter future calls.")
                inputs["previous"] = st.number_input(LABELS["previous"], min_value=0, max_value=7, value=0, step=1)
                inputs["euribor3m"] = st.number_input(LABELS["euribor3m"], min_value=0.0, max_value=10.0, value=4.857, step=0.001, format="%.3f",
                    help="A historical scenario input; this app does not fetch today's Euribor.")
            category_defaults = dict(zip(CATEGORICAL_FEATURES, categorical_imputer.statistics_))
            category_defaults.update({"housing": "no", "loan": "no", "poutcome": "nonexistent"})
            for i, feature in enumerate(CATEGORICAL_FEATURES):
                options = sorted(data[feature].unique().tolist())
                default = category_defaults[feature]
                parent = a if i % 2 == 0 else b
                inputs[feature] = parent.selectbox(LABELS[feature], options,
                    index=options.index(default) if default in options else 0,
                    help=DESCRIPTIONS[feature])
            submitted = st.form_submit_button("Predict subscription", type="primary", width="stretch")
        if submitted:
            invalid_history = (
                (inputs["previous"] == 0 and inputs["poutcome"] != "nonexistent")
                or (inputs["previous"] > 0 and inputs["poutcome"] == "nonexistent")
            )
            if invalid_history:
                st.session_state.pop("prediction", None)
                st.error("Check the previous campaign history: zero previous contacts requires 'nonexistent'; past contacts require 'failure' or 'success'.")
            else:
                row = make_features(pd.DataFrame([inputs]))
                positive = list(model.classes_).index(1)
                probability = float(model.predict_proba(row)[0, positive])
                predicted = int(model.predict(row)[0])
                st.session_state["prediction"] = {"class": predicted, "probability": probability, "inputs": inputs.copy()}
    with result_col:
        st.subheader("Scenario result")
        if "prediction" in st.session_state:
            prediction = st.session_state["prediction"]
            if prediction["class"] == 1:
                st.success("Predicted class: YES · subscribes")
            else:
                st.info("Predicted class: NO · does not subscribe")
            st.metric("Estimated subscription probability", f"{prediction['probability']:.1%}")
            st.progress(prediction["probability"])
            st.caption("The probability is the forest's estimate and has not been calibrated. It is not a guarantee for this client.")
            with st.expander("Inputs used in this result"):
                st.json(prediction["inputs"])
            outside = [
                LABELS[feature] for feature in NUMERIC_FEATURES
                if not X_train[feature].min() <= prediction["inputs"][feature] <= X_train[feature].max()
            ]
            if outside:
                st.warning("Outside the training range: " + ", ".join(outside) + ". This scenario is less well supported by the historical data.")
            st.caption("Changing form values takes effect after pressing Predict subscription again.")
        else:
            st.info("Complete the form and press Predict subscription.")
        st.divider()
        show_performance(metrics)
        st.write(f"Recall for subscribers: **{metrics['recall_yes']:.1%}**")
        st.caption("These are overall held-out test results, not a confidence score for this one prediction.")
        st.caption("Inputs outside the historical distribution can be unreliable. Demographic associations may reflect bias; use hypothetical scenarios for this educational demo.")

st.divider()
st.caption("Source: Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing. UCI Machine Learning Repository. CC BY 4.0 · DOI: 10.24432/C5K306.")
st.markdown(f"[Dataset]({SOURCE_URL}) · [Licence](https://creativecommons.org/licenses/by/4.0/) · [Streamlit](https://docs.streamlit.io/)")
