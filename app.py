from pathlib import Path
import joblib
import numpy as np
import pandas as pd
pd.options.future.infer_string = False
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="CrediLens | Credit Risk", page_icon="◈", layout="wide")

ROOT = Path(__file__).parent
ART = ROOT / "artifacts"

FEATURES = [
    "person_age", "person_income", "person_home_ownership",
    "person_emp_length", "loan_intent", "loan_grade", "loan_amnt",
    "loan_int_rate", "loan_percent_income",
    "cb_person_default_on_file", "cb_person_cred_hist_length"
]
HOME = ["RENT", "OWN", "MORTGAGE", "OTHER"]
INTENT = ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"]
GRADE = list("ABCDEFG")

FEATURE_DESCRIPTIONS = {
    "person_age": "Applicant age",
    "person_income": "Annual income",
    "person_home_ownership": "Home ownership",
    "person_emp_length": "Employment length",
    "loan_intent": "Loan purpose",
    "loan_grade": "Loan grade",
    "loan_amnt": "Loan amount",
    "loan_int_rate": "Interest rate",
    "loan_percent_income": "Loan-to-income ratio",
    "cb_person_default_on_file": "Previous default on file",
    "cb_person_cred_hist_length": "Credit history length",
}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:radial-gradient(circle at 85% 0%,rgba(35,104,91,.10),transparent 28%),#f5f7f8}
[data-testid="stSidebar"]{background:#102b2b}
[data-testid="stSidebar"] *{color:#edf6f3}
.brand{font:800 1.45rem Manrope;color:white;letter-spacing:-.04em}
.subbrand{color:#a8c2ba;font-size:.72rem;letter-spacing:.13em;margin-bottom:24px}
.eyebrow{color:#287b69;font-size:.72rem;font-weight:700;letter-spacing:.13em}
.hero{font:800 clamp(2rem,4vw,3rem) Manrope;color:#142d2c;letter-spacing:-.055em;line-height:1.1;margin:.35rem 0}
.copy{color:#637471;max-width:760px;line-height:1.65}
.panel,.metric{background:white;border:1px solid #e3ebe8;border-radius:17px;padding:20px;box-shadow:0 5px 20px rgba(20,45,44,.035)}
.metric-label{color:#71817e;font-size:.76rem;font-weight:600}
.metric-value{font:800 1.45rem Manrope;color:#173c37;margin-top:6px}
.section{font:800 1.15rem Manrope;color:#183735;margin:.4rem 0}
.good{background:#eaf5ef;border:1px solid #cde8d8;color:#185c3c;border-radius:15px;padding:18px}
.risk{background:#fff1ed;border:1px solid #f4d2c8;color:#923e2b;border-radius:15px;padding:18px}
.small{font-size:.78rem;color:#788783;line-height:1.5}
div.stButton>button{background:#176b59;color:white;border:0;border-radius:10px;font-weight:700}
div.stButton>button:hover{background:#105544;color:white}
.footer{text-align:center;color:#8a9995;font-size:.75rem;padding:2rem 0 .5rem}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_artifact():
    bundle = ART / "credit_risk_model_artifact.pkl"
    model_file = ART / "credit_risk_model.pkl"
    threshold_file = ART / "best_threshold.pkl"

    if bundle.exists():
        obj = joblib.load(bundle)
        return (
            obj["model"],
            float(obj.get("threshold", 0.5)),
            obj.get("feature_columns", FEATURES),
            str(bundle),
        )

    if model_file.exists():
        loaded_model = joblib.load(model_file)
        saved_threshold = float(joblib.load(threshold_file)) if threshold_file.exists() else 0.5
        return loaded_model, saved_threshold, FEATURES, str(model_file)

    return None, 0.5, FEATURES, None


model, threshold, feature_cols, model_path = load_artifact()


def predict(df):
    missing = [column for column in feature_cols if column not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    return model.predict_proba(df.loc[:, feature_cols])[:, 1]


def header(kicker, title, desc):
    st.markdown(
        f'<div class="eyebrow">{kicker}</div><div class="hero">{title}</div><div class="copy">{desc}</div>',
        unsafe_allow_html=True,
    )


def metric(label, value, note):
    st.markdown(
        f'<div class="metric"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="small">{note}</div></div>',
        unsafe_allow_html=True,
    )


def _extract_shap_vector(shap_result):
    """Normalize SHAP output to a one-dimensional vector for one applicant."""
    values = getattr(shap_result, "values", shap_result)
    values = np.asarray(values)

    # Older SHAP versions can return a list for class-wise outputs.
    if isinstance(shap_result, list):
        values = np.asarray(shap_result[-1])

    # Binary classifiers may return (rows, features, classes).
    if values.ndim == 3:
        values = values[0, :, -1]
    elif values.ndim == 2:
        values = values[0]
    elif values.ndim != 1:
        raise ValueError(f"Unexpected SHAP output shape: {values.shape}")

    return values.astype(float)


def _source_feature(transformed_name, original_features):
    """Map a transformed one-hot/numeric feature back to its source column."""
    name = str(transformed_name).split("__", 1)[-1]

    # Match the longest source-column name first to avoid partial collisions.
    for source in sorted(original_features, key=len, reverse=True):
        if name == source or name.startswith(source + "_"):
            return source

    return None


@st.cache_data(show_spinner=False)
def explain_applicant(row_dict, model_signature):
    """
    Average per-feature SHAP contributions across the five fitted estimators
    inside CalibratedClassifierCV. Contributions explain the underlying
    XGBoost raw score, not the final sigmoid-calibrated probability.
    """
    import shap

    input_row = pd.DataFrame([row_dict]).loc[:, feature_cols]
    calibrated_estimators = getattr(model, "calibrated_classifiers_", None)

    if not calibrated_estimators:
        raise ValueError(
            "The loaded model does not expose fitted calibrated estimators. "
            "Applicant-level SHAP is unavailable for this artifact."
        )

    contribution_totals = {feature: 0.0 for feature in feature_cols}
    estimator_count = 0

    for calibrated_estimator in calibrated_estimators:
        fitted_pipeline = getattr(calibrated_estimator, "estimator", None)
        if fitted_pipeline is None or not hasattr(fitted_pipeline, "named_steps"):
            continue

        preprocessor = fitted_pipeline.named_steps.get("preprocessor")
        classifier = fitted_pipeline.named_steps.get("classifier")
        if preprocessor is None or classifier is None:
            continue

        transformed_row = preprocessor.transform(input_row)
        if hasattr(transformed_row, "toarray"):
            transformed_row = transformed_row.toarray()
        transformed_row = np.asarray(transformed_row)

        transformed_names = preprocessor.get_feature_names_out()
        explainer = shap.TreeExplainer(classifier)
        shap_result = explainer.shap_values(transformed_row)
        shap_vector = _extract_shap_vector(shap_result)

        if len(shap_vector) != len(transformed_names):
            raise ValueError(
                "SHAP feature count does not match the fitted preprocessor output."
            )

        for transformed_name, contribution in zip(transformed_names, shap_vector):
            source_feature = _source_feature(transformed_name, feature_cols)
            if source_feature is not None:
                contribution_totals[source_feature] += float(contribution)

        estimator_count += 1

    if estimator_count == 0:
        raise ValueError("Could not find a usable fitted XGBoost estimator for SHAP.")

    averaged = {
        feature: contribution_totals[feature] / estimator_count
        for feature in feature_cols
    }

    explanation = pd.DataFrame({
        "Feature": [FEATURE_DESCRIPTIONS.get(f, f) for f in feature_cols],
        "Contribution": [averaged[f] for f in feature_cols],
        "Input value": [row_dict.get(f) for f in feature_cols],
    })
    explanation["Absolute contribution"] = explanation["Contribution"].abs()
    explanation = explanation.sort_values("Absolute contribution", ascending=True)

    return explanation, estimator_count


with st.sidebar:
    st.markdown(
        '<div class="brand">◈ CrediLens</div>'
        '<div class="subbrand">EXPLAINABLE CREDIT RISK</div>',
        unsafe_allow_html=True,
    )
    page = st.radio("WORKSPACE", ["Overview", "Single assessment", "Model & methodology"])
    st.divider()
    st.markdown("**MODEL STATUS**")
    st.markdown("🟢 Connected" if model is not None else "🟠 Model not loaded")
    st.caption(f"Threshold: {threshold:.3f}")


if page == "Overview":
    header(
        "CREDIT INTELLIGENCE WORKSPACE",
        "Understand risk.<br>Make informed assessments.",
        "A clean interface for estimating loan-default risk using your calibrated XGBoost model.",
    )

    if model is None:
        st.warning("Model not loaded. Add the trained artifact to the artifacts folder. See README.md.")
    else:
        st.success("")

    a, b, c = st.columns(3)
    with a:
        metric("MODEL", "Calibrated XGBoost", "Trained credit-risk classifier")
    with b:
        metric("DECISION THRESHOLD", f"{threshold:.3f}", "Loaded from saved artifact")
    with c:
        metric("INPUT FEATURES", str(len(feature_cols)), "Applicant and loan attributes")

    st.write("")
    x, y = st.columns(2)
    with x:
        st.markdown(
            '<div class="panel"><div class="section">What you can do</div>'
            '• Assess one applicant<br>• Review model workflow and limitations</div>',
            unsafe_allow_html=True,
        )
    with y:
        st.markdown(
            f'<div class="panel"><div class="section">Prediction rule</div>'
            f'Probability ≥ <b>{threshold:.3f}</b> → predicted default.<br>'
            'Probability below threshold → predicted non-default.</div>',
            unsafe_allow_html=True,
        )


elif page == "Single assessment":
    header(
        "INDIVIDUAL APPLICANT",
        "Single risk assessment",
        "Enter applicant and loan details. The saved preprocessing pipeline transforms inputs before scoring.",
    )

    if model is None:
        st.warning("Add your trained model files to artifacts/ before running predictions.")

    with st.form("applicant_form"):
        st.markdown('<div class="section">Applicant profile</div>', unsafe_allow_html=True)
        a, b, c = st.columns(3)

        with a:
            age = st.number_input("Applicant age", 18, 100, 28)
            income = st.number_input(
                "Annual income", min_value=1, value=60000, step=1000,
                help="Use the units in the training dataset.",
            )
            home = st.selectbox("Home ownership", HOME)

        with b:
            emp = st.number_input("Employment length (years)", 0.0, 60.0, 3.0, 0.5)
            history = st.number_input("Credit history length (years)", 0, 80, 5)
            prior = st.selectbox("Previous default on file", ["N", "Y"])

        with c:
            intent = st.selectbox("Loan purpose", INTENT)
            grade = st.selectbox("Loan grade", GRADE, index=2)

        st.markdown("---")
        st.markdown('<div class="section">Loan details</div>', unsafe_allow_html=True)
        d, e, f = st.columns(3)

        with d:
            amount = st.number_input("Loan amount", min_value=1, value=10000, step=500)
        with e:
            rate = st.number_input(
                "Interest rate (%)", min_value=0.0, max_value=100.0,
                value=11.0, step=0.1,
            )
        with f:
            ratio = st.number_input(
                "Loan-to-income ratio", min_value=0.0, max_value=10.0,
                value=round(10000 / 60000, 4), step=0.01, format="%.4f",
            )

        submitted = st.form_submit_button("Assess default risk", use_container_width=True)

    if submitted:
        if model is None:
            st.error("Model file not found.")
        else:
            row = pd.DataFrame([{
                "person_age": age,
                "person_income": income,
                "person_home_ownership": home,
                "person_emp_length": emp,
                "loan_intent": intent,
                "loan_grade": grade,
                "loan_amnt": amount,
                "loan_int_rate": rate,
                "loan_percent_income": ratio,
                "cb_person_default_on_file": prior,
                "cb_person_cred_hist_length": history,
            }])

            try:
                p = float(predict(row)[0])
                pred = int(p >= threshold)

                left, right = st.columns([1, 1])
                with left:
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=p * 100,
                        number={"suffix": "%"},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": "#176b59"},
                            "steps": [
                                {"range": [0, threshold * 100], "color": "#dcefe5"},
                                {"range": [threshold * 100, 100], "color": "#f9e5de"},
                            ],
                            "threshold": {
                                "line": {"color": "#a84c37", "width": 3},
                                "value": threshold * 100,
                            },
                        },
                    ))
                    fig.update_layout(
                        height=250,
                        margin=dict(l=20, r=20, t=25, b=5),
                        paper_bgcolor="rgba(0,0,0,0)",
                    )
                    st.plotly_chart(fig, use_container_width=True)

                with right:
                    if pred:
                        st.markdown(
                            f'<div class="risk"><b>MODEL CLASSIFICATION</b>'
                            f'<h2>Higher predicted default risk</h2>'
                            f'Estimated probability: <b>{p:.1%}</b></div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f'<div class="good"><b>MODEL CLASSIFICATION</b>'
                            f'<h2>Lower predicted default risk</h2>'
                            f'Estimated probability: <b>{p:.1%}</b></div>',
                            unsafe_allow_html=True,
                        )

                    st.caption(
                        "The predicted class is determined by comparing probability "
                        "with the saved threshold. It is not a guarantee of repayment behaviour."
                    )

                st.markdown("---")
                st.markdown('<div class="section">Why did the model make this prediction?</div>',
                            unsafe_allow_html=True)
                st.caption(
                    "SHAP contributions show how the applicant's features influence the "
                    "underlying XGBoost model score. They do not directly decompose the "
                    "sigmoid-calibrated probability shown above."
                )

                row_dict = row.iloc[0].to_dict()
                try:
                    with st.spinner("Calculating SHAP feature contributions..."):
                        shap_df, explained_estimators = explain_applicant(
                            row_dict,
                            "calibrated-xgboost-shap-v1",
                        )

                    st.caption(
                        f"Explanation averaged across {explained_estimators} fitted "
                        "XGBoost estimators in the calibrated ensemble."
                    )

                    plot_df = shap_df.copy()
                    plot_df["Direction"] = np.where(
                        plot_df["Contribution"] >= 0,
                        "Increases model score",
                        "Decreases model score",
                    )
                    fig_shap = px.bar(
                        plot_df,
                        x="Contribution",
                        y="Feature",
                        color="Direction",
                        orientation="h",
                        color_discrete_map={
                            "Increases model score": "#c46b52",
                            "Decreases model score": "#27856e",
                        },
                        hover_data={
                            "Input value": True,
                            "Contribution": ":.4f",
                            "Absolute contribution": False,
                            "Direction": True,
                        },
                    )
                    fig_shap.update_layout(
                        height=440,
                        margin=dict(l=10, r=20, t=20, b=20),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        xaxis_title="Mean SHAP contribution (raw model score)",
                        yaxis_title="",
                        legend_title="Contribution direction",
                    )
                    st.plotly_chart(fig_shap, use_container_width=True)

                    st.markdown("**Feature contribution details**")
                    display_df = shap_df[["Feature", "Input value", "Contribution"]].copy()
                    display_df["Contribution"] = display_df["Contribution"].map(
                        lambda value: f"{value:+.4f}"
                    )
                    st.dataframe(
                        display_df.sort_values(
                            "Feature"
                        ),
                        hide_index=True,
                        use_container_width=True,
                    )

                    st.info(
                        "Positive SHAP values push the underlying XGBoost score higher; "
                        "negative values push it lower. These are model contributions, "
                        "not causal effects or proof that a feature caused a default."
                    )

                except Exception as shap_error:
                    st.warning(
                        "The risk prediction succeeded, but the SHAP explanation could "
                        f"not be generated: {shap_error}"
                    )

                result = row.copy()
                result["predicted_default_probability"] = p
                result["predicted_default"] = pred
                st.download_button(
                    "Download assessment CSV",
                    result.to_csv(index=False).encode(),
                    "single_assessment.csv",
                    "text/csv",
                )

            except Exception as ex:
                st.error(f"Prediction failed: {ex}")


else:
    header(
        "MODEL TRANSPARENCY",
        "Model & methodology",
        "How the trained model transforms applicant information into a risk estimate.",
    )

    left, right = st.columns(2)
    with left:
        st.markdown(
            '<div class="panel"><div class="section">Pipeline</div>'
            '1. Applicant and loan inputs<br>'
            '2. Saved preprocessing pipeline<br>'
            '3. Calibrated XGBoost probability<br>'
            '4. Saved threshold comparison<br>'
            '5. Prediction and probability display<br>'
            '6. SHAP feature contribution explanation</div>',
            unsafe_allow_html=True,
        )

    with right:
        st.markdown(
            f'<div class="panel"><div class="section">Configuration</div>'
            f'<b>Estimator:</b> Calibrated XGBoost<br>'
            f'<b>Threshold:</b> {threshold:.4f}<br>'
            f'<b>Features:</b> {len(feature_cols)}<br>'
            f'<b>Calibration:</b> Sigmoid<br>'
            '',
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown('<div class="section">Input feature schema</div>', unsafe_allow_html=True)
    descriptions = [FEATURE_DESCRIPTIONS.get(feature, feature) for feature in feature_cols]
    st.dataframe(
        pd.DataFrame({"Feature": feature_cols, "Description": descriptions}),
        hide_index=True,
        use_container_width=True,
    )

    st.info(
        "SHAP explanations summarize how input features contribute to the underlying "
        "XGBoost model score."
    )


st.markdown(
    '<div class="footer">CrediLens · Explainable Credit Risk Prediction · Academic project prototype</div>',
    unsafe_allow_html=True,
)
