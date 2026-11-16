# CareLens — Streamlit Symptom Assessment App

A native Streamlit application built around the supplied `backend.py`, `model.py`, `knowledge_base.py`, `symptom_disease_dataset.csv`, and model metrics. Flask has been removed from the application entry point.

> **Important safety notice:** This is an educational decision-support demonstration only. It is not a medical device, has not been clinically validated, and must not be used to diagnose, rule out, or treat a condition. The supplied dataset is synthetic and the disease profiles are approximations. Consult a qualified healthcare professional. For emergencies, seek emergency care immediately.

## Features

- Patient details: age, sex, severity, and symptom duration
- Symptom selection grouped by body system with search
- Free-text symptom extraction with synonyms, typo tolerance, negation handling, and supported hints
- Ranked top-five possible condition matches
- Urgency guidance and red-flag indicators from the supplied knowledge base
- Confidence label and model-score visualization
- Follow-up questions based on expected information gain; yes answers can update the assessment
- Leave-one-out explanation of reported symptom contribution
- Downloadable PDF assessment report
- Responsive Streamlit interface with a navy / teal visual theme

## Project structure

```text
disease_prediction_app/
├── app.py                         # Streamlit UI
├── backend.py                     # Diagnosis engine and PDF generation
├── model.py                       # Training and model loading
├── knowledge_base.py              # Disease/symptom profiles and red flags
├── requirements.txt
├── metrics.json
├── data/
│   └── symptom_disease_dataset.csv
└── artifacts/                     # Compatible model bundle generated here
```

The original uploaded model artifact is retained as `disease_model_uploaded.joblib`. The model loader checks the scikit-learn version and knowledge-base hash. If the artifact is incompatible or missing, it trains a compatible model from the included CSV when its schema is valid, then saves it under `artifacts/`.

## Run on Windows

Use Python 3.11 or 3.12.

```bash
cd disease_prediction_app
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
```

Or double-click `run_windows.bat` after installing the requirements.

## Run on macOS / Linux

```bash
cd disease_prediction_app
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
```

Or run `./run_mac_linux.sh`.

Streamlit will print a local URL, usually `http://localhost:8501`.

## First startup

The first startup may take longer because the model bundle is checked and, if necessary, retrained from the included CSV. The training code compares Bernoulli Naive Bayes, Logistic Regression, and calibrated Random Forest, then selects a model using validation log-loss. It also evaluates held-out synthetic test data and stress tests.

Metrics measured on synthetic data are **not evidence of clinical accuracy**. Model scores shown in the UI are not clinical probabilities.

## Notes

- The app runs directly in Streamlit; no Flask server, Flask routes, HTML templates, or separate frontend process is required.
- To reset the model cache after changing model files, restart the Streamlit app.
- Do not store personally identifiable health information in this demo. A production system would require privacy/security controls, monitoring, and clinical and regulatory review.
# Boston-House-Price-Prediction
