"""
backend.py  -  BACKEND layer
============================
The service that sits between the model and the UI. No Streamlit code in here.

  DiagnosisEngine.load()                 load (or train) the model bundle
  .extract(text)                         free text -> symptoms (synonyms, typos, negation, age/sex/duration hints)
  .assess(symptoms, patient)             ranked diseases + triage + confidence + can't-miss conditions
  .follow_up_questions(...)              which extra question would narrow the diagnosis the most (information gain)
  .explain(...)                          which reported symptoms support / weaken a disease (leave-one-out)
  .build_pdf(assessment)                 printable report
  .catalog() / .symptom_options() ...    knowledge-base lookups for the UI

This is educational decision-support software, not a medical device.
"""
from __future__ import annotations

import datetime as dt
import difflib
import logging
import re
from dataclasses import asdict, dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Optional
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

import model as ml
from knowledge_base import (CSV_NAME_FIXES, DISEASES, EXTRA_DESCRIPTIONS, RED_FLAGS, SYMPTOMS, URGENCY_LEVELS)

log = logging.getLogger("symptom_checker")
BASE_DIR = Path(__file__).resolve().parent

DISCLAIMER = ("This tool provides general educational information based on a statistical model trained on synthetic "
              "data. It is not a medical diagnosis, does not replace a clinician, and must not be used for "
              "emergencies. If you think you may have a medical emergency, call your local emergency number.")


# ------------------------------------------------------------------
# Data classes (the API contract used by the frontend)
# ------------------------------------------------------------------
@dataclass
class Patient:
    age: int = 30
    sex: str = "Unspecified"            # "Female" | "Male" | "Unspecified"
    severity: str = "Moderate"          # "Mild" | "Moderate" | "Severe"
    duration_days: int = 2


@dataclass
class Match:
    key: str
    label: str
    phrase: str
    fuzzy: bool = False


@dataclass
class Extraction:
    found: list = field(default_factory=list)       # list[Match]
    negated: list = field(default_factory=list)     # list[Match]
    hints: dict = field(default_factory=dict)       # age, sex, duration_days, severity


@dataclass
class Prediction:
    disease: str
    probability: float
    specialist: str
    urgency: int
    urgency_label: str
    description: str
    matched: list                       # labels of reported symptoms typical for this disease
    missing_typical: list               # [(label, likelihood)] typical symptoms not reported
    precautions: list
    group: Optional[str] = None


@dataclass
class Assessment:
    patient: Patient
    symptoms: list                      # keys
    symptom_labels: list
    predictions: list                   # list[Prediction]
    triage: dict                        # level, label, advice, reasons, red_flags
    confidence: dict                    # label, top1, margin, entropy, note
    cant_miss: list                     # [(disease, probability, urgency_label)]
    notes: list
    prior_mode: str
    generated_at: str
    model_name: str

    def to_dict(self):
        return asdict(self)


# ------------------------------------------------------------------
# Text helpers
# ------------------------------------------------------------------
_CONTRACTIONS = [(r"\bcan'?t\b", "cannot"), (r"\bwon'?t\b", "will not"), (r"\bdon'?t\b", "do not"),
                 (r"\bdoesn'?t\b", "does not"), (r"\bdidn'?t\b", "did not"), (r"\bhaven'?t\b", "have not"),
                 (r"\bhasn'?t\b", "has not"), (r"\bisn'?t\b", "is not"), (r"\bwasn'?t\b", "was not"),
                 (r"\baren'?t\b", "are not"), (r"\bi'm\b", "i am"), (r"\bit's\b", "it is")]
_NEG_CUES = {"no", "not", "without", "never", "denies", "deny", "denied", "none", "nor", "negative"}
_BREAKS = {"but", "however", "although", "though", "except", "<s>"}
_STOP = {"the", "and", "have", "having", "feel", "feeling", "with", "very", "some", "also", "been", "from", "that",
         "this", "there", "about", "since", "after", "before", "which", "while", "little", "bit", "really", "pain"}


def _stem(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss") and not tok.endswith("us"):
        return tok[:-1]
    return tok


def _tokens(text: str) -> list:
    t = text.lower()
    for pat, rep in _CONTRACTIONS:
        t = re.sub(pat, rep, t)
    t = re.sub(r"[.;!?\n]+", " <s> ", t)
    t = re.sub(r"[^a-z0-9<>\s,]", " ", t)
    t = t.replace(",", " , ")
    return [_stem(w) if w not in ("<s>", ",") else w for w in t.split()]


def _phrase_tokens(phrase: str) -> tuple:
    return tuple(_stem(w) for w in re.sub(r"[^a-z0-9\s]", " ", phrase.lower()).split())


_FEMALE = {"woman", "women", "female", "girl", "lady", "mother", "daughter", "wife", "she", "pregnant", "mom"}
_MALE = {"man", "men", "male", "boy", "gentleman", "father", "son", "husband", "he", "dad"}


# ------------------------------------------------------------------
# Engine
# ------------------------------------------------------------------
class DiagnosisEngine:
    def __init__(self, bundle: dict):
        self.b = bundle
        self.model = bundle["model"]
        self.classes = list(bundle["classes"])
        self.keys = list(bundle["symptom_keys"])
        self.key_index = {k: i for i, k in enumerate(self.keys)}
        self.prior = np.asarray(bundle["class_prior"], float)
        self.freq = np.asarray(bundle["symptom_freq"], float)
        self.descriptions = self._load_descriptions()
        self._build_phrase_index()
        log.info("Engine ready: %s, %d diseases, %d symptoms", bundle["model_name"], len(self.classes), len(self.keys))

    # ---------- construction ----------
    @classmethod
    def load(cls, force_retrain: bool = False, progress=None) -> "DiagnosisEngine":
        return cls(ml.load_or_train(force=force_retrain, progress=progress))

    def health(self) -> dict:
        return {"status": "ok", "model": self.b["model_name"], "diseases": len(self.classes),
                "symptoms": len(self.keys), "trained_at": self.b["trained_at"], "version": self.b["version"]}

    def _load_descriptions(self) -> dict:
        """Clean symptom_Description.csv: fix typos, merge duplicate names, keep the defining first sentence block."""
        lower_map = {k.lower(): k for k in DISEASES}
        out = {}
        for p in [BASE_DIR / "data" / "symptom_Description.csv", BASE_DIR / "symptom_Description.csv",
                  BASE_DIR.parent / "symptom_Description.csv"]:
            if p.exists():
                try:
                    df = pd.read_csv(p, encoding="latin1")
                except Exception:
                    continue
                for name, text in zip(df["Disease"].astype(str), df["Description"].astype(str)):
                    norm = re.sub(r"\s+", " ", name.strip().lower())
                    norm = CSV_NAME_FIXES.get(norm, norm)
                    canon = lower_map.get(norm.lower()) or (norm if norm in DISEASES else None)
                    if canon and canon not in out and len(text.strip()) > 40:
                        out[canon] = re.sub(r"\s+", " ", text).strip()
                break
        for k, v in EXTRA_DESCRIPTIONS.items():
            out.setdefault(k, v)
        return out

    def _build_phrase_index(self):
        self.phrase_map = {}
        for key, info in SYMPTOMS.items():
            for ph in set(info["synonyms"] + [info["label"], key.replace("_", " ")]):
                toks = _phrase_tokens(ph)
                if toks and toks not in self.phrase_map:
                    self.phrase_map[toks] = key
        self.max_len = max(len(t) for t in self.phrase_map)
        self.by_len = {}
        for toks in self.phrase_map:
            self.by_len.setdefault(len(toks), []).append(" ".join(toks))

    # ---------- knowledge base lookups ----------
    def symptom_options(self) -> list:
        return sorted(({"key": k, "label": v["label"], "system": v["system"]} for k, v in SYMPTOMS.items()),
                      key=lambda r: (r["system"], r["label"]))

    def label(self, key: str) -> str:
        return SYMPTOMS[key]["label"]

    def common_symptoms(self) -> list:
        return ["fever", "cough", "headache", "fatigue", "sore_throat", "nausea", "vomiting", "diarrhoea",
                "abdominal_pain", "skin_rash", "itching", "breathlessness", "chest_pain", "joint_pain", "dizziness",
                "runny_nose", "muscle_pain", "back_pain"]

    def catalog(self) -> list:
        rows = []
        for name, info in sorted(DISEASES.items()):
            prof = sorted(info["profile"].items(), key=lambda kv: -kv[1])
            rows.append({"disease": name, "specialist": info["specialist"], "urgency": info["urgency"],
                         "urgency_label": URGENCY_LEVELS[info["urgency"]][0], "group": info["group"],
                         "description": self.descriptions.get(name, "No description available."),
                         "symptoms": [(SYMPTOMS[s]["label"], p) for s, p in prof], "precautions": info["precautions"]})
        return rows

    def diseases_for_symptom(self, key: str) -> list:
        rows = [(d, info["profile"][key]) for d, info in DISEASES.items() if key in info["profile"]]
        return sorted(rows, key=lambda r: -r[1])

    # ---------- free-text extraction ----------
    def extract(self, text: str) -> Extraction:
        ex = Extraction()
        toks = _tokens(text or "")
        used = [False] * len(toks)
        matches = []                                           # (start, end, key, phrase, fuzzy)

        for n in range(min(self.max_len, 6), 0, -1):          # longest phrase first
            for i in range(len(toks) - n + 1):
                if any(used[i:i + n]):
                    continue
                gram = tuple(toks[i:i + n])
                key = self.phrase_map.get(gram)
                if key:
                    matches.append((i, i + n, key, " ".join(gram), False))
                    for j in range(i, i + n):
                        used[j] = True

        # typo-tolerant pass
        for n in (1, 2, 3):
            pool = self.by_len.get(n, [])
            for i in range(len(toks) - n + 1):
                if any(used[i:i + n]):
                    continue
                gram = toks[i:i + n]
                if any(g in _STOP or g in (",", "<s>") or g in _NEG_CUES or g.isdigit() for g in gram):
                    continue
                joined = " ".join(gram)
                if len(joined) < 6:
                    continue
                best = difflib.get_close_matches(joined, pool, n=1, cutoff=0.86 if n == 1 else 0.9)
                if best:
                    key = self.phrase_map[tuple(best[0].split())]
                    matches.append((i, i + n, key, joined, True))
                    for j in range(i, i + n):
                        used[j] = True

        matches.sort()
        neg_left, last_end, seen = 0, 0, set()
        pos = 0
        for start, end, key, phrase, fuzzy in matches:
            # walk tokens between matches to update the negation window
            for t in toks[pos:start]:
                if t in _BREAKS:
                    neg_left = 0
                elif t in _NEG_CUES:
                    neg_left = 7
                elif neg_left:
                    neg_left -= 1
            pos = start
            negated = neg_left > 0
            m = Match(key, SYMPTOMS[key]["label"], phrase, fuzzy)
            if key in seen:
                continue
            seen.add(key)
            (ex.negated if negated else ex.found).append(m)
            if neg_left:
                neg_left -= (end - start)
            pos = end
        ex.hints = self._hints(text or "", toks)
        return ex

    @staticmethod
    def _hints(text: str, toks: list) -> dict:
        t = text.lower()
        h = {}
        m = re.search(r"\b(\d{1,3})\s*[- ]?\s*(?:years?|yrs?|y/o|yo)\b(?:\s*old)?", t) or re.search(r"\baged?\s+(\d{1,3})\b", t)
        if m and 0 < int(m.group(1)) < 120:
            h["age"] = int(m.group(1))
        elif re.search(r"\b(\d{1,2})\s*months?\s*old\b", t):
            h["age"] = 1
        words = set(re.findall(r"[a-z]+", t))
        f, mm = len(words & _FEMALE), len(words & _MALE)
        if f and not mm:
            h["sex"] = "Female"
        elif mm and not f:
            h["sex"] = "Male"
        d = re.search(r"\b(\d+)\s*(day|week|month)s?\b", t)
        if d:
            h["duration_days"] = int(d.group(1)) * {"day": 1, "week": 7, "month": 30}[d.group(2)]
        elif re.search(r"\bsince yesterday\b|\bfor a day\b|\bone day\b", t):
            h["duration_days"] = 1
        elif re.search(r"\b(a|one) week\b", t):
            h["duration_days"] = 7
        elif re.search(r"\b(few|couple of|two|three) days\b", t):
            h["duration_days"] = 3
        if re.search(r"\b(severe|unbearable|excruciating|terrible|worst|intense|agony)\b", t):
            h["severity"] = "Severe"
        elif re.search(r"\b(mild|slight|minor)\b", t):
            h["severity"] = "Mild"
        return h

    # ---------- core prediction ----------
    def _proba(self, symptoms: list, patient: Patient, prior_mode: str = "population") -> np.ndarray:
        sexes = {"Female": [1.0], "Male": [0.0]}.get(patient.sex, [1.0, 0.0])
        ps = [self.model.predict_proba(ml.encode_one(symptoms, patient.age, s)[None])[0] for s in sexes]
        p = np.mean(ps, axis=0)
        if prior_mode == "neutral":
            p = p / self.prior
            p = p / p.sum()
        return p

    def assess(self, symptoms: list, patient: Patient, top_k: int = 5, prior_mode: str = "population") -> Assessment:
        symptoms = [s for s in dict.fromkeys(symptoms) if s in self.key_index]
        if not symptoms:
            raise ValueError("Select at least one symptom.")
        p = self._proba(symptoms, patient, prior_mode)
        order = np.argsort(-p)

        preds = []
        for idx in order[:top_k]:
            name = self.classes[idx]
            info = DISEASES[name]
            prof = info["profile"]
            matched = [SYMPTOMS[s]["label"] for s in symptoms if s in prof]
            missing = [(SYMPTOMS[s]["label"], q) for s, q in sorted(prof.items(), key=lambda kv: -kv[1])
                       if s not in symptoms][:5]
            preds.append(Prediction(
                disease=name, probability=float(p[idx]), specialist=info["specialist"], urgency=info["urgency"],
                urgency_label=URGENCY_LEVELS[info["urgency"]][0],
                description=self.descriptions.get(name, "No description available."), matched=matched,
                missing_typical=missing, precautions=info["precautions"], group=info["group"]))

        triage = self._triage(symptoms, patient, p)
        confidence = self._confidence(p, len(symptoms))

        cant_miss = [(self.classes[i], float(p[i]), URGENCY_LEVELS[3][0]) for i in order
                     if DISEASES[self.classes[i]]["urgency"] == 3 and p[i] >= 0.03
                     and self.classes[i] != preds[0].disease][:3]

        notes = []
        hep = sum(float(p[i]) for i, c in enumerate(self.classes) if DISEASES[c]["group"] == "Viral hepatitis")
        if hep >= 0.5:
            notes.append(f"Viral hepatitis types (A-E) together account for {hep * 100:.0f}% of the probability. "
                         "They cause very similar symptoms; only blood tests can tell them apart.")
        if len(symptoms) < 3:
            notes.append("Only a few symptoms were provided, so these results are preliminary. Adding more symptoms improves accuracy.")
        if prior_mode == "neutral":
            notes.append("Neutral-prior mode: every disease is treated as equally common, so rare conditions rank higher than usual.")

        return Assessment(
            patient=patient, symptoms=symptoms, symptom_labels=[SYMPTOMS[s]["label"] for s in symptoms],
            predictions=preds, triage=triage, confidence=confidence, cant_miss=cant_miss, notes=notes,
            prior_mode=prior_mode, generated_at=dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
            model_name=self.b["model_name"])

    # ---------- triage ----------
    def _triage(self, symptoms: list, patient: Patient, p: np.ndarray) -> dict:
        reasons, flags = [], []
        plausible = [i for i in np.argsort(-p) if p[i] >= 0.15] or [int(np.argmax(p))]
        level = max(DISEASES[self.classes[i]]["urgency"] for i in plausible)
        worst = max(plausible, key=lambda i: (DISEASES[self.classes[i]]["urgency"], p[i]))
        if level > 0:
            reasons.append(f"Plausible condition with higher urgency: {self.classes[worst]} ({p[worst] * 100:.0f}%).")
        else:
            reasons.append("The most likely conditions are usually manageable at home.")

        sset = set(symptoms)
        for rule in RED_FLAGS:
            ok_all = all(s in sset for s in rule.get("all", []))
            ok_any = (not rule.get("any")) or any(s in sset for s in rule["any"])
            if ok_all and ok_any:
                flags.append({"name": rule["name"], "level": rule["level"], "message": rule["message"]})
                level = max(level, rule["level"])
        if patient.severity == "Severe" and level < 2:
            level = 2
            reasons.append("You described your symptoms as severe.")
        if patient.duration_days > 14 and level < 1:
            level = 1
            reasons.append("Symptoms lasting more than two weeks should be reviewed by a doctor.")
        if (patient.age < 2 or patient.age >= 75) and ({"fever", "high_fever"} & sset) and level < 2:
            level = 2
            reasons.append("Fever in infants and older adults can progress quickly.")
        flags.sort(key=lambda f: -f["level"])
        label, advice = URGENCY_LEVELS[level]
        return {"level": level, "label": label, "advice": advice, "reasons": reasons, "red_flags": flags}

    @staticmethod
    def _entropy(p: np.ndarray) -> float:
        q = p[p > 1e-12]
        return float(-(q * np.log2(q)).sum())

    def _confidence(self, p: np.ndarray, n_symptoms: int) -> dict:
        s = np.sort(p)[::-1]
        top1, margin = float(s[0]), float(s[0] - s[1])
        ent = self._entropy(p) / np.log2(len(p))
        if n_symptoms < 3:
            label, note = "Low", "Too few symptoms for a reliable result."
        elif top1 >= 0.65 and margin >= 0.25:
            label, note = "High", "One condition clearly stands out."
        elif top1 >= 0.40:
            label, note = "Moderate", "A leading condition, but others remain possible."
        else:
            label, note = "Low", "Several conditions are similarly likely. More information is needed."
        return {"label": label, "top1": top1, "margin": margin, "entropy": float(ent), "note": note}

    # ---------- follow-up questions (expected information gain) ----------
    def follow_up_questions(self, symptoms: list, patient: Patient, exclude: list = (), k: int = 5,
                            prior_mode: str = "population") -> list:
        p = self._proba(symptoms, patient, prior_mode)
        h0 = self._entropy(p)
        skip = set(symptoms) | set(exclude)
        out = []
        for j, key in enumerate(self.keys):
            if key in skip or (patient.sex == "Male" and key == "abnormal_menstruation"):
                continue
            f = self.freq[:, j]
            p1 = float((p * f).sum())
            if p1 < 0.02 or p1 > 0.98:
                continue
            post1 = p * f / p1
            post0 = p * (1 - f) / (1 - p1)
            gain = h0 - p1 * self._entropy(post1) - (1 - p1) * self._entropy(post0)
            boosted = [self.classes[i] for i in np.argsort(-post1)[:2]]
            out.append({"key": key, "label": SYMPTOMS[key]["label"], "gain": float(gain), "p_yes": p1, "if_yes": boosted})
        return sorted(out, key=lambda r: -r["gain"])[:k]

    # ---------- explanation ----------
    def explain(self, symptoms: list, patient: Patient, disease: str, prior_mode: str = "population") -> list:
        """Leave-one-out: how much does each reported symptom change the probability of `disease`?"""
        idx = self.classes.index(disease)
        base = self._proba(symptoms, patient, prior_mode)[idx]
        rows = []
        for s in symptoms:
            rest = [x for x in symptoms if x != s]
            alt = self._proba(rest, patient, prior_mode)[idx] if rest else self.prior[idx]
            rows.append({"key": s, "label": SYMPTOMS[s]["label"], "delta": float(base - alt)})
        return sorted(rows, key=lambda r: -r["delta"])

    # ---------- model card for the UI ----------
    def model_card(self) -> dict:
        return {k: self.b[k] for k in ("model_name", "trained_at", "leaderboard", "test_metrics", "stress", "per_disease",
                                       "confusion", "top_confusions", "calibration", "dataset", "train_seconds")}

    # ---------- PDF report ----------
    def build_pdf(self, a: Assessment) -> bytes:
        from reportlab.graphics.shapes import Drawing, Rect
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

        ink, accent, muted = colors.HexColor("#0f1b2d"), colors.HexColor("#0e7490"), colors.HexColor("#5b6b80")
        level_col = {0: "#1f9d55", 1: "#2563eb", 2: "#d97706", 3: "#dc2626"}[a.triage["level"]]
        ss = getSampleStyleSheet()
        H = ParagraphStyle("H", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=20, textColor=ink, alignment=0, spaceAfter=2)
        H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12, textColor=accent, spaceBefore=12, spaceAfter=4)
        B = ParagraphStyle("B", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.5, leading=13.5, textColor=ink)
        S = ParagraphStyle("S", parent=B, fontSize=8.5, textColor=muted, leading=12)
        buf = BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                                bottomMargin=16 * mm, title="Symptom assessment report")
        e = []
        e += [Paragraph("Symptom Assessment Report", H),
              Paragraph(f"Generated {a.generated_at} - model: {escape(a.model_name)} - for educational use only", S), Spacer(1, 6)]

        triage = Table([[Paragraph(f"<font color='white'><b>{escape(a.triage['label'])}</b></font>", B),
                         Paragraph(escape(a.triage["advice"]), B)]], colWidths=[52 * mm, 122 * mm])
        triage.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, 0), colors.HexColor(level_col)),
                                    ("BACKGROUND", (1, 0), (1, 0), colors.HexColor("#f3f6fa")),
                                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 8),
                                    ("BOTTOMPADDING", (0, 0), (-1, -1), 8), ("LEFTPADDING", (0, 0), (-1, -1), 9)]))
        e += [triage]
        for f in a.triage["red_flags"]:
            e.append(Paragraph(f"<b>Warning - {escape(f['name'])}:</b> {escape(f['message'])}", B))

        e.append(Paragraph("Patient and reported symptoms", H2))
        e.append(Paragraph(f"Age {a.patient.age} - Sex: {a.patient.sex} - Severity: {a.patient.severity} - "
                           f"Duration: {a.patient.duration_days} day(s)", B))
        e.append(Paragraph("Symptoms: " + escape(", ".join(a.symptom_labels)), B))

        e.append(Paragraph("Most likely conditions", H2))
        rows = [["Condition", "Probability", "", "Specialist"]]
        for pr in a.predictions:
            d = Drawing(80, 9)
            d.add(Rect(0, 1, 80, 7, fillColor=colors.HexColor("#e3eaf4"), strokeColor=None))
            d.add(Rect(0, 1, 80 * pr.probability, 7, fillColor=accent, strokeColor=None))
            rows.append([Paragraph(f"<b>{escape(pr.disease)}</b>", B), f"{pr.probability * 100:.0f}%", d, Paragraph(escape(pr.specialist), B)])
        t = Table(rows, colWidths=[62 * mm, 20 * mm, 32 * mm, 60 * mm], repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), ink), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                               ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 9),
                               ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f8fb")]),
                               ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#dde4ee")),
                               ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
        e.append(t)
        e.append(Paragraph(f"Confidence: <b>{a.confidence['label']}</b> - {escape(a.confidence['note'])}", B))
        for cm in a.cant_miss:
            e.append(Paragraph(f"<b>Serious condition to rule out:</b> {escape(cm[0])} ({cm[1] * 100:.0f}%)", B))
        for n in a.notes:
            e.append(Paragraph(escape(n), S))

        top = a.predictions[0]
        e.append(Paragraph(f"About {escape(top.disease)}", H2))
        e.append(Paragraph(escape(top.description), B))
        e.append(Paragraph("Suggested precautions", H2))
        for tip in top.precautions:
            e.append(Paragraph("- " + escape(tip), B))

        e += [Spacer(1, 14), Paragraph("<b>Important:</b> " + escape(DISCLAIMER), S)]
        doc.build(e)
        return buf.getvalue()
