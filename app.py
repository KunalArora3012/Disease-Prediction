from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from backend import DiagnosisEngine, Patient, DISCLAIMER

BASE_DIR = Path(__file__).resolve().parent
logging.basicConfig(level=logging.INFO)

st.set_page_config(
    page_title="CareLens | Symptom Assessment",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- Styling -----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #f4f7fb; color: #17263b; }
.block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1450px; }
.hero { background: linear-gradient(120deg,#10263f 0%,#155e75 58%,#0e7490 100%); padding: 2rem 2.2rem; border-radius: 22px; color: white; margin-bottom: 1.2rem; box-shadow: 0 12px 30px rgba(16,38,63,.14); }
.hero h1 { color: white; font-family: Manrope,sans-serif; font-size: 2.1rem; margin: 0 0 .35rem 0; }
.hero p { color: #d8edf3; margin: 0; font-size: 1rem; }
.eyebrow { color:#9de5e5; text-transform:uppercase; letter-spacing: .14em; font-size:.72rem; font-weight:700; margin-bottom:.45rem; }
.panel { background:white; border:1px solid #e5ebf2; border-radius:16px; padding:1.1rem 1.25rem; margin:.4rem 0 1rem 0; box-shadow:0 4px 16px rgba(18,38,63,.035); }
.metric-card { background:white; border:1px solid #e5ebf2; border-radius:14px; padding:1rem 1.1rem; }
.metric-label { color:#65758b; font-size:.78rem; font-weight:600; }
.metric-value { color:#10263f; font-family:Manrope,sans-serif; font-size:1.55rem; font-weight:800; }
.small-muted { color:#65758b; font-size:.86rem; }
.stButton>button[kind="primary"] { background:#0e7490; border:0; border-radius:10px; font-weight:700; }
.stButton>button { border-radius:10px; }
div[data-testid="stExpander"] { background:white; border:1px solid #e5ebf2; border-radius:12px; }
div[data-testid="stAlert"] { border-radius:12px; }
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_engine():
    return DiagnosisEngine.load()


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def render_prediction_cards(assessment):
    preds = assessment.predictions
    for i, pred in enumerate(preds, start=1):
        with st.container(border=True):
            left, right = st.columns([5, 1])
            with left:
                st.markdown(f"**{i}. {pred.disease}**")
                st.caption(f"Suggested specialist: {pred.specialist} · Category: {pred.group or 'Not specified'}")
            with right:
                st.metric("Model score", pct(pred.probability))
            st.progress(float(max(0, min(1, pred.probability))))
            st.write(pred.description)
            if pred.matched:
                st.markdown("**Reported symptoms associated with this profile:** " + ", ".join(pred.matched))
            if pred.precautions:
                st.markdown("**General precautions from the knowledge base**")
                for item in pred.precautions:
                    st.write(f"- {item}")
            if pred.missing_typical:
                with st.expander("Typical symptoms not reported"):
                    st.write(", ".join(f"{label} ({prob:.0%})" for label, prob in pred.missing_typical))


# ----------------------------- Header -----------------------------
st.markdown("""
<div class="hero">
  <div class="eyebrow">CareLens · Educational decision support</div>
  <h1>Symptom Assessment</h1>
  <p>Explore possible condition matches, urgency indicators and useful follow-up questions.</p>
</div>
""", unsafe_allow_html=True)

st.warning(DISCLAIMER, icon="⚕️")

# ----------------------------- Load model -----------------------------
try:
    with st.spinner("Loading the prediction engine. First-time setup may take a few minutes..."):
        engine = get_engine()
except Exception as exc:
    st.error("The prediction engine could not be loaded.")
    st.exception(exc)
    st.stop()

health = engine.health()
with st.sidebar:
    st.markdown("### CareLens")
    st.caption("Symptom assessment workspace")
    st.success(f"Model ready · {health['model']}")
    st.caption(f"Knowledge base: {health['diseases']} conditions · {health['symptoms']} symptoms")
    st.divider()
    prior_mode_label = st.radio(
        "Prediction prior",
        ["Population prevalence", "Neutral (equal prior)"],
        help="Population mode uses the model's learned class priors. Neutral mode gives each condition an equal prior.",
    )
    prior_mode = "population" if prior_mode_label.startswith("Population") else "neutral"
    st.caption("No patient data is saved by this demo. Avoid entering personally identifying information.")

# ----------------------------- Patient details -----------------------------
st.markdown("## 1. Patient information")
with st.container(border=True):
    c1, c2, c3, c4 = st.columns([1, 1.2, 1.1, 1.2])
    with c1:
        age = st.number_input("Age", min_value=0, max_value=120, value=30, step=1)
    with c2:
        sex = st.selectbox("Sex", ["Unspecified", "Female", "Male"])
    with c3:
        severity = st.selectbox("Overall severity", ["Mild", "Moderate", "Severe"], index=1)
    with c4:
        duration_days = st.number_input("Duration (days)", min_value=1, max_value=3650, value=2, step=1)

patient = Patient(age=int(age), sex=sex, severity=severity, duration_days=int(duration_days))

# ----------------------------- Symptoms -----------------------------
st.markdown("## 2. Describe symptoms")
symptom_options = engine.symptom_options()
label_to_key = {item["label"]: item["key"] for item in symptom_options}
key_to_label = {item["key"]: item["label"] for item in symptom_options}

with st.container(border=True):
    free_text = st.text_area(
        "Describe what the patient is experiencing",
        placeholder="Example: I have had a fever, dry cough and headache for three days. I do not have chest pain.",
        height=105,
    )
    extracted_keys = []
    if free_text.strip():
        extraction = engine.extract(free_text)
        extracted_keys = [match.key for match in extraction.found]
        if extracted_keys:
            st.info("Detected symptoms: " + ", ".join(key_to_label.get(k, k) for k in extracted_keys))
        if extraction.negated:
            st.caption("Symptoms identified as absent: " + ", ".join(m.label for m in extraction.negated))
        if extraction.hints:
            st.caption("Details detected in text: " + ", ".join(f"{k}: {v}" for k, v in extraction.hints.items()))

    grouped = {}
    for item in symptom_options:
        grouped.setdefault(item["system"], []).append(item["label"])
    selected_labels = []
    st.markdown("**Or select symptoms by body system**")
    cols = st.columns(2)
    for idx, (system, labels) in enumerate(sorted(grouped.items())):
        with cols[idx % 2]:
            with st.expander(f"{system} ({len(labels)})", expanded=(idx < 2)):
                chosen = st.multiselect(
                    f"Select {system.lower()} symptoms",
                    options=labels,
                    key=f"symptom_group_{idx}",
                    label_visibility="collapsed",
                    placeholder="Search and select symptoms...",
                )
                selected_labels.extend(chosen)

    selected_keys = list(dict.fromkeys(extracted_keys + [label_to_key[x] for x in selected_labels]))
    st.caption(f"{len(selected_keys)} symptom(s) selected")

# ----------------------------- Run assessment -----------------------------
run = st.button("Run symptom assessment", type="primary", use_container_width=True, disabled=not selected_keys)
if run:
    try:
        with st.spinner("Analysing the selected symptoms..."):
            assessment = engine.assess(selected_keys, patient, top_k=5, prior_mode=prior_mode)
        st.session_state["assessment"] = assessment
        st.session_state["assessment_symptoms"] = selected_keys
        st.session_state.pop("followup_answers", None)
    except Exception as exc:
        st.error(f"Assessment could not be completed: {exc}")

assessment = st.session_state.get("assessment")
if assessment is not None:
    st.divider()
    st.markdown("## 3. Assessment overview")
    if assessment.triage["level"] >= 3:
        st.error(f"**Urgency: {assessment.triage['label']}** — {assessment.triage['advice']}")
    elif assessment.triage["level"] == 2:
        st.warning(f"**Urgency: {assessment.triage['label']}** — {assessment.triage['advice']}")
    elif assessment.triage["level"] == 1:
        st.info(f"**Urgency: {assessment.triage['label']}** — {assessment.triage['advice']}")
    else:
        st.success(f"**Urgency: {assessment.triage['label']}** — {assessment.triage['advice']}")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Confidence label", assessment.confidence["label"])
    m2.metric("Top model score", pct(assessment.confidence["top1"]))
    m3.metric("Selected symptoms", len(assessment.symptoms))
    m4.metric("Assessment time", assessment.generated_at.split(" ")[-1])
    st.caption(assessment.confidence["note"] + " These are model scores, not calibrated clinical probabilities.")

    if assessment.triage["red_flags"]:
        st.markdown("### Red-flag indicators")
        for flag in assessment.triage["red_flags"]:
            st.error(f"**{flag['name']}** — {flag['message']}")
    with st.expander("Why this urgency level was suggested"):
        for reason in assessment.triage["reasons"]:
            st.write(f"- {reason}")

    st.markdown("### Possible condition matches")
    st.caption("Ranked outputs from the supplied model and knowledge base. They are not confirmed diagnoses.")
    render_prediction_cards(assessment)

    chart_df = pd.DataFrame({"Condition": [p.disease for p in assessment.predictions],
                             "Model score (%)": [p.probability * 100 for p in assessment.predictions]})
    fig = px.bar(chart_df, x="Model score (%)", y="Condition", orientation="h", text="Model score (%)",
                 color="Model score (%)", color_continuous_scale=["#b8dce5", "#0e7490"])
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside", cliponaxis=False)
    fig.update_layout(template="plotly_white", height=330, margin=dict(l=10, r=55, t=20, b=20),
                      coloraxis_showscale=False, xaxis_title="Model score", yaxis_title="",
                      font=dict(color="#17263b"))
    st.plotly_chart(fig, use_container_width=True)

    if assessment.notes:
        for note in assessment.notes:
            st.info(note)
    if assessment.cant_miss:
        with st.expander("Other higher-urgency conditions flagged for awareness"):
            for disease, probability, urgency in assessment.cant_miss:
                st.write(f"- **{disease}** — model score {pct(probability)} · {urgency}")

    # Follow-up questions
    st.markdown("## 4. Useful follow-up questions")
    st.caption("These questions are selected by expected information gain from the model. They are not a substitute for a clinician's history-taking.")
    followups = engine.follow_up_questions(
        assessment.symptoms, assessment.patient, exclude=[], k=5, prior_mode=assessment.prior_mode
    )
    if followups:
        with st.form("followup_form"):
            followup_yes = []
            for item in followups:
                answer = st.radio(item["label"], ["Not answered", "Yes", "No"], horizontal=True,
                                  key=f"follow_{item['key']}")
                if answer == "Yes":
                    followup_yes.append(item["key"])
            submitted = st.form_submit_button("Update assessment with yes answers", use_container_width=True)
        if submitted:
            updated_keys = list(dict.fromkeys(assessment.symptoms + followup_yes))
            if len(updated_keys) == len(assessment.symptoms):
                st.info("No additional symptoms were marked Yes. The assessment has not changed.")
            else:
                st.session_state["assessment"] = engine.assess(updated_keys, assessment.patient, top_k=5,
                                                                prior_mode=assessment.prior_mode)
                st.session_state["assessment_symptoms"] = updated_keys
                st.rerun()

    # Explain selected prediction
    st.markdown("## 5. Model explanation")
    disease_names = [p.disease for p in assessment.predictions]
    chosen_disease = st.selectbox("Choose a condition to inspect", disease_names, key="explain_disease")
    explanation = engine.explain(assessment.symptoms, assessment.patient, chosen_disease, assessment.prior_mode)
    explain_df = pd.DataFrame(explanation)
    if not explain_df.empty:
        explain_df["Effect on model score"] = explain_df["delta"].map(lambda x: f"{x * 100:+.2f} percentage points")
        st.dataframe(explain_df[["label", "Effect on model score"]].rename(columns={"label": "Reported symptom"}),
                     use_container_width=True, hide_index=True)
        st.caption("Leave-one-out comparison: the change in this condition's model score when each reported symptom is removed.")

    # PDF report
    st.markdown("## 6. Export report")
    try:
        pdf = engine.build_pdf(assessment)
        st.download_button("Download assessment report (PDF)", data=pdf,
                           file_name="carelens_symptom_assessment.pdf", mime="application/pdf",
                           use_container_width=True)
    except Exception as exc:
        st.error(f"Could not build PDF report: {exc}")

    with st.expander("Assessment metadata"):
        st.write({"Model": assessment.model_name, "Generated": assessment.generated_at,
                  "Prior mode": assessment.prior_mode, "Symptoms": assessment.symptom_labels})

st.divider()
st.caption("CareLens is an educational demonstration based on a synthetic dataset and approximate disease profiles. It has not been clinically validated. Do not use it to diagnose, rule out, or treat a condition. Seek urgent medical help for emergency symptoms.")
