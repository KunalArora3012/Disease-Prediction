"""
model.py  -  MODEL layer
========================
Everything about data and machine learning. No UI code, no request handling.

  1. generate_dataset()  builds a realistic symptom -> disease dataset (~19k patient cases,
                         50 diseases, 120+ symptoms) from the curated knowledge base, with
                         age/sex patterns, prevalence, partial reporting and noise symptoms.
  2. train()             compares Naive Bayes, Logistic Regression and a calibrated Random
                         Forest, picks the best by validation log-loss, evaluates it on a held-out
                         test set plus two harder "stress" sets, and saves one artifact bundle.
  3. load_or_train()     used by the backend: loads the bundle, retraining if it is missing/stale.

Run:   python model.py            (train and save)      python model.py --force --scale 300

Data note: the training data is SYNTHETIC (generated from expert-style profiles). Accuracy
numbers therefore measure how well the model learned those profiles, not clinical accuracy.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, log_loss, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB

from knowledge_base import DISEASES, SYMPTOMS

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACT_DIR = BASE_DIR / "artifacts"
DATASET_PATH = DATA_DIR / "symptom_disease_dataset.csv"
BUNDLE_PATH = ARTIFACT_DIR / "disease_model.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"
BUNDLE_VERSION = 2
SEED = 42

SYMPTOM_KEYS = list(SYMPTOMS)
AGE_EDGES = [0, 13, 18, 30, 45, 60, 200]
AGE_LABELS = ["0-12", "13-17", "18-29", "30-44", "45-59", "60+"]
FEATURE_NAMES = SYMPTOM_KEYS + ["sex_female"] + [f"age_{a}" for a in AGE_LABELS]

# how often a symptom shows up as an unrelated complaint (background noise)
_NOISE_COMMON = {"fatigue": 6, "headache": 6, "fever": 5, "nausea": 4, "cough": 4, "muscle_pain": 4,
                 "abdominal_pain": 4, "dizziness": 4, "malaise": 3, "back_pain": 3, "sore_throat": 3,
                 "loss_of_appetite": 3, "vomiting": 3, "joint_pain": 3, "itching": 3, "chills": 2,
                 "diarrhoea": 2, "anxiety": 2, "sweating": 2, "skin_rash": 2, "runny_nose": 2, "insomnia": 2}
_NOISE_W = np.array([_NOISE_COMMON.get(k, 0.5) for k in SYMPTOM_KEYS], float)
_NOISE_W /= _NOISE_W.sum()


# ------------------------------------------------------------------
# 1. Synthetic data generation
# ------------------------------------------------------------------
def age_bin(age: float) -> int:
    for i in range(len(AGE_LABELS)):
        if AGE_EDGES[i] <= age < AGE_EDGES[i + 1]:
            return i
    return len(AGE_LABELS) - 1


def _sample_case(rng, info, noise_rate, dropout, max_symptoms=17):
    prof = info["profile"]
    mu, sd, p_female = info["demo"]
    sex = "Female" if rng.random() < p_female else "Male"
    age = int(np.clip(rng.normal(mu, sd), 1, 95))

    severity = rng.beta(6, 2)                     # how typical/complete this patient's presentation is
    scale = 0.65 + 0.45 * severity
    present = [s for s, p in prof.items() if rng.random() < min(p * scale, 0.97) * (1 - dropout)]

    n_noise = rng.poisson(noise_rate)
    if n_noise:
        for idx in rng.choice(len(SYMPTOM_KEYS), size=n_noise, replace=False, p=_NOISE_W):
            key = SYMPTOM_KEYS[idx]
            if key not in present:
                present.append(key)
    if sex == "Male":
        present = [s for s in present if s != "abnormal_menstruation"]
    if len(present) < 2:                          # patients rarely seek help with a single symptom
        extra = sorted((s for s in prof if s not in present), key=lambda s: -prof[s])
        present += extra[: 2 - len(present)]
    if len(present) > max_symptoms:
        present = list(rng.choice(present, max_symptoms, replace=False))
    return age, sex, present


def generate_dataset(scale: int = 240, seed: int = SEED, noise_rate: float = 0.7,
                     dropout: float = 0.0, prevalence_weighted: bool = True) -> pd.DataFrame:
    """Return a compact dataframe: Disease, Age, Sex, Symptoms ("a;b;c")."""
    rng = np.random.default_rng(seed)
    rows = []
    for name, info in DISEASES.items():
        n = int(round(scale * (info["prevalence"] if prevalence_weighted else 1.0)))
        for _ in range(max(n, 20)):
            age, sex, present = _sample_case(rng, info, noise_rate, dropout)
            rows.append((name, age, sex, ";".join(sorted(present))))
    return pd.DataFrame(rows, columns=["Disease", "Age", "Sex", "Symptoms"]).sample(frac=1, random_state=seed).reset_index(drop=True)


# ------------------------------------------------------------------
# 2. Feature encoding (shared with the backend)
# ------------------------------------------------------------------
def encode_one(symptoms, age: float, sex_female: float) -> np.ndarray:
    x = np.zeros(len(FEATURE_NAMES), np.float32)
    index = {k: i for i, k in enumerate(SYMPTOM_KEYS)}
    for s in symptoms:
        if s in index:
            x[index[s]] = 1.0
    x[len(SYMPTOM_KEYS)] = sex_female
    x[len(SYMPTOM_KEYS) + 1 + age_bin(age)] = 1.0
    return x


def encode_frame(df: pd.DataFrame) -> np.ndarray:
    return np.vstack([
        encode_one([s for s in str(sym).split(";") if s], float(age), 1.0 if sex == "Female" else 0.0)
        for sym, age, sex in zip(df["Symptoms"], df["Age"], df["Sex"])
    ])


# ------------------------------------------------------------------
# 3. Evaluation helpers
# ------------------------------------------------------------------
def top_k_accuracy(proba: np.ndarray, y_idx: np.ndarray, k: int) -> float:
    top = np.argsort(-proba, axis=1)[:, :k]
    return float(np.mean([y in row for y, row in zip(y_idx, top)]))


def calibration_table(proba: np.ndarray, y_idx: np.ndarray, bins: int = 10) -> list:
    conf, pred = proba.max(1), proba.argmax(1)
    correct = (pred == y_idx).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum():
            out.append({"bin": f"{lo:.1f}-{hi:.1f}", "confidence": float(conf[m].mean()),
                        "accuracy": float(correct[m].mean()), "count": int(m.sum())})
    return out


def expected_calibration_error(table: list) -> float:
    n = sum(r["count"] for r in table)
    return float(sum(abs(r["confidence"] - r["accuracy"]) * r["count"] for r in table) / n) if n else float("nan")


def evaluate(model, X, y_idx, classes) -> dict:
    p = model.predict_proba(X)
    pred = p.argmax(1)
    cal = calibration_table(p, y_idx)
    return {
        "top1": float(np.mean(pred == y_idx)), "top3": top_k_accuracy(p, y_idx, 3), "top5": top_k_accuracy(p, y_idx, 5),
        "macro_f1": float(f1_score(y_idx, pred, average="macro")),
        "log_loss": float(log_loss(y_idx, np.clip(p, 1e-9, 1), labels=list(range(len(classes))))),
        "ece": expected_calibration_error(cal),
    }, p, cal


def _candidates(seed):
    return {
        "Naive Bayes": BernoulliNB(alpha=0.5),
        "Logistic Regression": LogisticRegression(C=2.0, max_iter=800),
        "Random Forest (calibrated)": CalibratedClassifierCV(
            RandomForestClassifier(n_estimators=150, min_samples_leaf=2, n_jobs=-1, random_state=seed),
            method="sigmoid", cv=3),
    }


def _kb_hash() -> str:
    return hashlib.md5((BASE_DIR / "knowledge_base.py").read_bytes()).hexdigest()


# ------------------------------------------------------------------
# 4. Training
# ------------------------------------------------------------------
def train(scale: int = 240, seed: int = SEED, save: bool = True, progress=None) -> dict:
    t0 = time.time()
    log = progress or (lambda m: None)

    # Prefer the supplied, schema-compatible dataset when present. It contains
    # synthetic educational cases generated for this project's knowledge base.
    log("Loading supplied symptom-disease dataset when available")
    if DATASET_PATH.exists():
        try:
            candidate = pd.read_csv(DATASET_PATH)
            required = {"Disease", "Age", "Sex", "Symptoms"}
            valid_diseases = set(DISEASES)
            valid_symptoms = set(SYMPTOM_KEYS)
            rows_ok = (
                required.issubset(candidate.columns)
                and candidate["Disease"].isin(valid_diseases).all()
                and candidate["Sex"].isin(["Female", "Male"]).all()
                and candidate["Age"].between(0, 120).all()
            )
            if rows_ok:
                for value in candidate["Symptoms"].fillna("").astype(str):
                    if not set(filter(None, value.split(";"))).issubset(valid_symptoms):
                        rows_ok = False
                        break
            if rows_ok and len(candidate) >= 100:
                df = candidate[["Disease", "Age", "Sex", "Symptoms"]].copy()
                log(f"Using supplied dataset: {len(df):,} rows")
            else:
                log("Supplied dataset did not pass schema checks; generating training cases")
                df = generate_dataset(scale, seed)
        except Exception as exc:
            log(f"Could not read supplied dataset ({exc}); generating training cases")
            df = generate_dataset(scale, seed)
    else:
        log("No supplied dataset found; generating training cases")
        df = generate_dataset(scale, seed)

    classes = sorted(df["Disease"].unique())
    cls_idx = {c: i for i, c in enumerate(classes)}
    y = df["Disease"].map(cls_idx).to_numpy()
    X = encode_frame(df)

    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, random_state=seed, stratify=y)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=seed, stratify=y_tmp)

    # model selection on the validation split
    rows, fitted = [], {}
    for name, est in _candidates(seed).items():
        log(f"Training {name}")
        t = time.time()
        est.fit(X_tr, y_tr)
        m, _, _ = evaluate(est, X_val, y_val, classes)
        rows.append({"model": name, **{f"val_{k}": v for k, v in m.items()}, "fit_seconds": round(time.time() - t, 1)})
        fitted[name] = est
    leaderboard = pd.DataFrame(rows).sort_values("val_log_loss").reset_index(drop=True)
    champion = leaderboard.loc[0, "model"]

    # honest test score: refit the winner on train+val, score on untouched test split
    log(f"Evaluating {champion} on the held-out test set")
    eval_model = _candidates(seed)[champion].fit(np.vstack([X_tr, X_val]), np.concatenate([y_tr, y_val]))
    test_metrics, p_te, cal = evaluate(eval_model, X_te, y_te, classes)
    for name in leaderboard["model"]:                       # test scores for every candidate (for the table)
        if name == champion:
            continue
        est = _candidates(seed)[name].fit(np.vstack([X_tr, X_val]), np.concatenate([y_tr, y_val]))
        mm, _, _ = evaluate(est, X_te, y_te, classes)
        leaderboard.loc[leaderboard["model"] == name, ["test_top1", "test_top3", "test_macro_f1"]] = [mm["top1"], mm["top3"], mm["macro_f1"]]
    leaderboard.loc[leaderboard["model"] == champion, ["test_top1", "test_top3", "test_macro_f1"]] = [
        test_metrics["top1"], test_metrics["top3"], test_metrics["macro_f1"]]

    # stress tests on freshly generated data from harder distributions
    log("Running stress tests")
    stress = {}
    for label, kw in {"Typical presentation": dict(noise_rate=0.7, dropout=0.0),
                      "Noisy reporting": dict(noise_rate=1.8, dropout=0.20),
                      "Sparse reporting": dict(noise_rate=0.7, dropout=0.50)}.items():
        sdf = generate_dataset(max(scale // 3, 60), seed + 7, **kw)
        sy = sdf["Disease"].map(cls_idx).to_numpy()
        sm, _, _ = evaluate(eval_model, encode_frame(sdf), sy, classes)
        stress[label] = sm

    # per-disease report + confusion
    pred_te = p_te.argmax(1)
    prec, rec, f1, sup = precision_recall_fscore_support(y_te, pred_te, labels=list(range(len(classes))), zero_division=0)
    per_disease = pd.DataFrame({"disease": classes, "precision": prec, "recall": rec, "f1": f1, "support": sup})
    cm = confusion_matrix(y_te, pred_te, labels=list(range(len(classes))))
    conf_pairs = [(classes[i], classes[j], int(cm[i, j])) for i in range(len(classes)) for j in range(len(classes)) if i != j and cm[i, j] > 0]
    top_conf = sorted(conf_pairs, key=lambda r: -r[2])[:12]

    # production model: refit on ALL generated data
    log("Fitting final model on all data")
    final = _candidates(seed)[champion].fit(X, y)

    # statistics used by the backend (follow-up questions, prior adjustment)
    counts = np.bincount(y, minlength=len(classes)).astype(float)
    sym_X = X[:, : len(SYMPTOM_KEYS)]
    freq = np.vstack([(sym_X[y == c].sum(0) + 0.5) / (counts[c] + 1.0) for c in range(len(classes))])

    sizes = df["Symptoms"].map(lambda s: len([t for t in s.split(";") if t]))
    bundle = {
        "version": BUNDLE_VERSION, "sklearn": sklearn.__version__, "kb_hash": _kb_hash(),
        "trained_at": dt.datetime.now().isoformat(timespec="seconds"), "seed": seed,
        "model": final, "model_name": champion, "classes": classes,
        "symptom_keys": SYMPTOM_KEYS, "feature_names": FEATURE_NAMES,
        "class_prior": counts / counts.sum(), "symptom_freq": freq,
        "leaderboard": leaderboard, "test_metrics": test_metrics, "stress": stress,
        "per_disease": per_disease, "confusion": {"labels": classes, "matrix": cm}, "top_confusions": top_conf,
        "calibration": cal,
        "dataset": {"rows": int(len(df)), "diseases": len(classes), "symptoms": len(SYMPTOM_KEYS),
                    "avg_symptoms_per_case": float(sizes.mean()), "train_rows": int(len(y_tr)),
                    "val_rows": int(len(y_val)), "test_rows": int(len(y_te)),
                    "cases_per_disease": {c: int(n) for c, n in zip(classes, counts)}},
        "train_seconds": round(time.time() - t0, 1),
    }
    if save:
        DATA_DIR.mkdir(exist_ok=True)
        ARTIFACT_DIR.mkdir(exist_ok=True)
        df.to_csv(DATASET_PATH, index=False)
        joblib.dump(bundle, BUNDLE_PATH, compress=3)
        METRICS_PATH.write_text(json.dumps({
            "trained_at": bundle["trained_at"], "model": champion, "test": test_metrics, "stress": stress,
            "dataset": bundle["dataset"], "leaderboard": leaderboard.round(4).to_dict("records")}, indent=2))
    return bundle


def load_or_train(force: bool = False, progress=None) -> dict:
    """Load the saved bundle; retrain if missing, from another scikit-learn version, or the KB changed."""
    if not force and BUNDLE_PATH.exists():
        try:
            b = joblib.load(BUNDLE_PATH)
            if (b.get("version") == BUNDLE_VERSION and b.get("sklearn") == sklearn.__version__
                    and b.get("kb_hash") == _kb_hash()):
                return b
        except Exception:
            pass
    return train(progress=progress)


# ------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the symptom -> disease model")
    ap.add_argument("--scale", type=int, default=240, help="base cases per disease (multiplied by prevalence)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--force", action="store_true", help="retrain even if a valid bundle exists")
    a = ap.parse_args()
    b = train(a.scale, a.seed, progress=lambda m: print("  ->", m)) if a.force or not BUNDLE_PATH.exists() else load_or_train()
    print(f"\nChampion: {b['model_name']}   rows: {b['dataset']['rows']}   trained in {b['train_seconds']} s")
    print(b["leaderboard"].round(3).to_string(index=False))
    print("\nHeld-out test:", {k: round(v, 3) for k, v in b["test_metrics"].items()})
    for k, v in b["stress"].items():
        print(f"  stress/{k}: top1={v['top1']:.3f} top3={v['top3']:.3f}")
    print(f"\nSaved: {BUNDLE_PATH}\n       {DATASET_PATH}")
