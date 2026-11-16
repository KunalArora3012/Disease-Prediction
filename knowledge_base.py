"""
knowledge_base.py
=================
Pure data module (no logic) shared by model.py, backend.py and frontend.py.

  SYMPTOMS      key -> label, body system, severity weight (1-5), plain-English synonyms
  DISEASES      name -> symptom profile (probability a patient reports each symptom),
                specialist, base urgency, age/sex pattern, prevalence, precautions
  RED_FLAGS     rules that override the model and escalate urgency

IMPORTANT
  The disease-symptom profiles are expert-style approximations written for an educational
  project. They are NOT clinically validated and must not be used for real diagnosis.
"""
from __future__ import annotations

# probability a patient with the disease reports a symptom, by tier
TIER_P = {"core": 0.88, "common": 0.60, "occasional": 0.30, "rare": 0.12}

URGENCY_LEVELS = {
    0: ("Self-care", "Likely manageable at home. Monitor your symptoms."),
    1: ("See a doctor soon", "Book a routine appointment in the next few days."),
    2: ("See a doctor within 24 hours", "Arrange a prompt medical review today or tomorrow."),
    3: ("Emergency", "Seek emergency care now. Call your local emergency number."),
}

# ------------------------------------------------------------------
# Symptoms: key, label, system, severity weight, synonyms
# ------------------------------------------------------------------
_S = [
    # ---- General
    ("fever", "Fever", "General", 2, ["fever", "temperature", "feverish", "mild fever", "low grade fever", "running a temperature", "raised temperature", "febrile"]),
    ("high_fever", "High fever", "General", 4, ["high fever", "very high temperature", "burning up", "fever above 39", "fever over 102", "high temperature"]),
    ("chills", "Chills", "General", 2, ["chills", "cold chills", "feeling cold and shaky"]),
    ("rigors", "Shaking chills (rigors)", "General", 3, ["shivering", "shaking chills", "rigors", "teeth chattering", "shivers"]),
    ("fatigue", "Fatigue", "General", 2, ["fatigue", "tired", "tiredness", "exhausted", "exhaustion", "no energy", "worn out", "always tired"]),
    ("malaise", "General discomfort (malaise)", "General", 1, ["malaise", "feeling unwell", "general discomfort", "unwell", "not feeling well", "feel ill"]),
    ("weight_loss", "Weight loss", "General", 3, ["weight loss", "losing weight", "lost weight", "unintentional weight loss", "getting thinner"]),
    ("weight_gain", "Weight gain", "General", 2, ["weight gain", "gaining weight", "gained weight", "putting on weight"]),
    ("sweating", "Excessive sweating", "General", 2, ["sweating", "excessive sweating", "sweaty", "cold sweat", "perspiring", "breaking out in a sweat"]),
    ("night_sweats", "Night sweats", "General", 3, ["night sweats", "sweating at night", "drenching sweats"]),
    ("loss_of_appetite", "Loss of appetite", "General", 2, ["loss of appetite", "no appetite", "not hungry", "poor appetite", "reduced appetite", "do not feel like eating", "off my food"]),
    ("excessive_hunger", "Excessive hunger", "General", 2, ["excessive hunger", "always hungry", "extreme hunger", "increased hunger", "increased appetite", "very hungry"]),
    ("excessive_thirst", "Excessive thirst", "General", 2, ["excessive thirst", "very thirsty", "always thirsty", "increased thirst", "thirsty all the time"]),
    ("dehydration", "Dehydration", "General", 3, ["dehydration", "dehydrated", "dry mouth", "very dry mouth"]),
    ("lethargy", "Lethargy / sluggishness", "General", 2, ["lethargy", "lethargic", "sluggish", "drowsy", "sleepy all the time", "low energy"]),
    ("restlessness", "Restlessness", "General", 1, ["restlessness", "restless", "cannot sit still", "unable to settle"]),
    ("mood_swings", "Mood swings", "General", 1, ["mood swings", "moody", "changes in mood"]),
    ("anxiety", "Anxiety / nervousness", "General", 2, ["anxiety", "anxious", "nervous", "nervousness", "panic", "feeling on edge"]),
    ("depression", "Low mood", "General", 2, ["depression", "depressed", "low mood", "feeling down", "sad all the time"]),
    ("irritability", "Irritability", "General", 1, ["irritability", "irritable", "short tempered", "easily annoyed"]),
    ("insomnia", "Trouble sleeping", "General", 2, ["insomnia", "trouble sleeping", "cannot sleep", "sleeplessness", "difficulty sleeping"]),
    ("heat_intolerance", "Heat intolerance", "General", 2, ["heat intolerance", "cannot tolerate heat", "always feeling hot", "feel too hot", "intolerance to heat"]),
    ("cold_intolerance", "Cold intolerance / cold hands and feet", "General", 2, ["cold intolerance", "always cold", "feeling cold all the time", "cold hands", "cold feet", "cold hands and feet", "sensitive to cold"]),
    ("history_of_alcohol_consumption", "History of heavy alcohol use", "General", 3, ["heavy drinking", "alcohol use", "drink alcohol heavily", "alcohol abuse", "history of alcohol", "drinks a lot of alcohol", "alcoholic"]),
    ("pale_skin", "Pale skin", "General", 2, ["pale skin", "looking pale", "pallor", "pale face", "pale lips"]),
    ("swollen_lymph_nodes", "Swollen lymph nodes", "General", 2, ["swollen lymph nodes", "swollen glands", "enlarged lymph nodes", "lumps in neck", "swollen glands in neck", "tender lumps under jaw"]),
    # ---- Skin
    ("itching", "Itching", "Skin", 1, ["itching", "itchy", "itch", "itchy skin", "scratching", "pruritus"]),
    ("skin_rash", "Skin rash", "Skin", 2, ["rash", "skin rash", "red rash", "rashes", "skin eruption", "skin irritation"]),
    ("nodal_skin_eruptions", "Raised skin bumps (nodules)", "Skin", 1, ["skin nodules", "skin bumps", "raised bumps", "nodular eruptions", "small bumps on skin"]),
    ("skin_peeling", "Skin peeling / scaling", "Skin", 1, ["skin peeling", "peeling skin", "scaly skin", "flaky skin", "skin flaking", "scales on skin"]),
    ("silver_like_dusting", "Silvery scales on skin", "Skin", 1, ["silvery scales", "silver scales", "silver like dusting", "silvery patches", "white scaly patches"]),
    ("small_dents_in_nails", "Pitted nails", "Skin", 1, ["pitted nails", "dents in nails", "small dents in nails", "nail pitting"]),
    ("inflammatory_nails", "Inflamed or brittle nails", "Skin", 1, ["inflamed nails", "brittle nails", "nail inflammation", "nails breaking", "crumbly nails"]),
    ("blister", "Blisters", "Skin", 2, ["blister", "blisters", "fluid filled blisters", "vesicles", "fluid filled spots"]),
    ("red_sore_around_nose", "Red sores around nose or mouth", "Skin", 2, ["sores around nose", "red sore around nose", "sores around mouth", "red sores on face"]),
    ("yellow_crust_ooze", "Yellow crusting or oozing", "Skin", 2, ["yellow crust", "honey colored crust", "oozing sores", "crusting", "yellow crusts", "oozing"]),
    ("pus_filled_pimples", "Pus-filled pimples", "Skin", 1, ["pimples", "pus filled pimples", "zits", "acne", "whiteheads", "spots on face"]),
    ("blackheads", "Blackheads", "Skin", 1, ["blackheads", "black heads", "clogged pores"]),
    ("scarring", "Skin scarring", "Skin", 1, ["scarring", "acne scars", "scars on skin", "scars"]),
    ("oily_skin", "Oily skin", "Skin", 1, ["oily skin", "greasy skin", "oily face"]),
    ("skin_discoloration", "Skin discoloration / patches", "Skin", 1, ["skin discoloration", "discolored patches", "dark patches", "patches on skin", "skin patches", "discoloured skin"]),
    ("yellowish_skin", "Yellowish skin", "Skin", 3, ["yellow skin", "yellowish skin", "skin turning yellow", "jaundiced skin"]),
    ("red_spots_over_body", "Red spots over body", "Skin", 2, ["red spots", "red spots over body", "spots on body", "petechiae", "small red dots"]),
    ("bruising", "Easy bruising", "Skin", 2, ["bruising", "easy bruising", "bruises easily", "bruise"]),
    ("bleeding_gums_nose", "Bleeding from gums or nose", "Skin", 3, ["bleeding gums", "nosebleed", "nose bleed", "bleeding from nose", "gum bleeding", "bleeding easily"]),
    ("hair_loss", "Hair loss", "Skin", 1, ["hair loss", "hair falling out", "losing hair", "thinning hair"]),
    ("puffy_face_and_eyes", "Puffy face and eyes", "Skin", 2, ["puffy face", "puffy eyes", "puffiness around eyes", "facial puffiness"]),
    ("facial_swelling", "Swelling of lips or face", "Skin", 4, ["swollen lips", "lip swelling", "swelling of face", "face swelling", "swollen tongue"]),
    ("slow_healing_wounds", "Slow-healing wounds", "Skin", 2, ["slow healing wounds", "wounds not healing", "cuts take long to heal", "slow healing sores", "sores that do not heal"]),
    # ---- Respiratory / ENT
    ("cough", "Cough", "Respiratory", 2, ["cough", "coughing", "dry cough", "persistent cough", "hacking cough", "cough that will not go away"]),
    ("continuous_sneezing", "Frequent sneezing", "Respiratory", 1, ["sneezing", "frequent sneezing", "continuous sneezing", "keep sneezing", "sneeze a lot"]),
    ("runny_nose", "Runny nose", "Respiratory", 1, ["runny nose", "nose running", "dripping nose", "nasal discharge", "snot"]),
    ("congestion", "Nasal congestion", "Respiratory", 1, ["congestion", "stuffy nose", "blocked nose", "nasal congestion", "nose blocked", "stuffed up"]),
    ("sinus_pressure", "Sinus pressure / facial pain", "Respiratory", 2, ["sinus pressure", "sinus pain", "facial pain", "pressure in face", "pain around cheeks", "pain above eyes", "sinus headache"]),
    ("sore_throat", "Sore throat", "Respiratory", 2, ["sore throat", "throat pain", "throat irritation", "scratchy throat", "painful throat", "throat hurts", "irritation in throat"]),
    ("difficulty_swallowing", "Painful or difficult swallowing", "Respiratory", 3, ["difficulty swallowing", "painful swallowing", "hard to swallow", "pain when swallowing", "trouble swallowing"]),
    ("breathlessness", "Shortness of breath", "Respiratory", 4, ["shortness of breath", "breathlessness", "difficulty breathing", "cannot breathe", "short of breath", "trouble breathing", "breathing difficulty", "hard to breathe", "out of breath", "gasping"]),
    ("wheezing", "Wheezing", "Respiratory", 3, ["wheezing", "wheeze", "whistling sound when breathing", "whistling breath"]),
    ("chest_tightness", "Chest tightness", "Respiratory", 3, ["chest tightness", "tight chest", "tightness in chest", "chest feels tight"]),
    ("phlegm", "Phlegm / mucus", "Respiratory", 2, ["phlegm", "mucus", "sputum", "productive cough", "coughing up mucus", "coughing up phlegm"]),
    ("rusty_sputum", "Rust-coloured sputum", "Respiratory", 3, ["rusty sputum", "rust coloured sputum", "rust colored phlegm", "brown phlegm"]),
    ("blood_in_sputum", "Coughing up blood", "Respiratory", 5, ["coughing up blood", "blood in sputum", "blood in phlegm", "bloody cough", "coughing blood", "hemoptysis"]),
    ("loss_of_smell", "Loss of smell or taste", "Respiratory", 2, ["loss of smell", "cannot smell", "loss of taste", "cannot taste", "lost sense of smell", "anosmia", "no sense of taste"]),
    # ---- Eye
    ("watering_from_eyes", "Watery eyes", "Eye", 1, ["watery eyes", "watering eyes", "tearing", "eyes watering", "teary eyes"]),
    ("redness_of_eyes", "Red eyes", "Eye", 2, ["red eyes", "redness of eyes", "bloodshot eyes", "pink eye", "eye redness"]),
    ("eye_discharge", "Eye discharge or crusting", "Eye", 2, ["eye discharge", "sticky eyes", "gritty eyes", "eyes stuck together", "pus in eyes", "eye crusting", "gunk in eyes"]),
    ("pain_behind_the_eyes", "Pain behind the eyes", "Eye", 3, ["pain behind eyes", "pain behind the eyes", "retro orbital pain", "eye socket pain", "pain behind my eyes"]),
    ("sensitivity_to_light", "Sensitivity to light", "Eye", 2, ["sensitivity to light", "light sensitivity", "photophobia", "bright light hurts", "light hurts my eyes"]),
    ("sensitivity_to_sound", "Sensitivity to sound", "Neurological", 1, ["sensitivity to sound", "noise sensitivity", "sounds bother me", "phonophobia", "loud noise hurts"]),
    ("blurred_vision", "Blurred vision", "Eye", 3, ["blurred vision", "blurry vision", "vision problems", "unclear vision", "distorted vision", "cannot see clearly"]),
    ("visual_disturbances", "Visual disturbances / aura", "Eye", 3, ["visual disturbances", "seeing flashing lights", "aura", "zigzag lines", "flashing lights", "seeing spots", "blind spots"]),
    ("yellowing_of_eyes", "Yellowing of eyes", "Eye", 3, ["yellow eyes", "yellowing of eyes", "yellow whites of eyes", "eyes turning yellow", "yellow sclera"]),
    ("sunken_eyes", "Sunken eyes", "Eye", 2, ["sunken eyes", "eyes sunken", "hollow eyes"]),
    # ---- Cardiovascular
    ("chest_pain", "Chest pain", "Cardiovascular", 5, ["chest pain", "pain in chest", "chest hurts", "chest discomfort", "pressure in chest", "burning chest", "heaviness in chest", "crushing chest pain"]),
    ("fast_heart_rate", "Fast or irregular heartbeat", "Cardiovascular", 3, ["palpitations", "fast heart rate", "racing heart", "heart racing", "rapid heartbeat", "pounding heart", "irregular heartbeat", "fast heartbeat"]),
    ("pain_radiating_to_arm_jaw", "Pain spreading to arm, jaw or back", "Cardiovascular", 5, ["pain in left arm", "arm pain spreading", "pain spreading to jaw", "jaw pain", "pain radiating to arm", "pain down my arm", "pain in arm and jaw"]),
    ("swelling_legs", "Swollen legs / ankles", "Cardiovascular", 2, ["swollen legs", "leg swelling", "swollen ankles", "swelling in legs", "swollen feet", "edema", "puffy ankles"]),
    ("visible_swollen_veins", "Visible swollen or twisted veins", "Cardiovascular", 1, ["varicose veins", "swollen veins", "bulging veins", "twisted veins", "visible veins", "prominent veins", "veins on legs"]),
    ("leg_pain", "Leg pain or heaviness", "Cardiovascular", 2, ["leg pain", "aching legs", "heavy legs", "pain in calf", "calf pain", "legs feel heavy", "tired legs"]),
    ("cramps", "Muscle cramps", "Musculoskeletal", 1, ["cramps", "muscle cramps", "leg cramps", "cramping", "night cramps"]),
    # ---- Digestive
    ("nausea", "Nausea", "Digestive", 2, ["nausea", "nauseous", "feeling sick", "queasy", "feel like vomiting", "sick to my stomach"]),
    ("vomiting", "Vomiting", "Digestive", 3, ["vomiting", "throwing up", "puking", "vomit", "being sick", "threw up"]),
    ("abdominal_pain", "Abdominal pain", "Digestive", 3, ["abdominal pain", "stomach pain", "stomach ache", "belly pain", "tummy ache", "pain in abdomen", "stomach cramps", "abdominal cramps", "tummy pain", "pain in stomach", "belly ache"]),
    ("right_lower_abdominal_pain", "Pain in lower right abdomen", "Digestive", 5, ["pain in lower right abdomen", "right lower abdominal pain", "pain in right side of belly", "right sided abdominal pain", "appendix pain", "pain moving to lower right"]),
    ("acidity", "Acidity / heartburn", "Digestive", 2, ["acidity", "heartburn", "acid reflux", "burning in chest after eating", "acid indigestion", "burning sensation in stomach", "sour stomach"]),
    ("acid_regurgitation", "Sour regurgitation", "Digestive", 2, ["regurgitation", "sour taste", "food coming back up", "acid coming up", "bitter taste in mouth", "reflux"]),
    ("indigestion", "Indigestion", "Digestive", 2, ["indigestion", "upset stomach", "dyspepsia", "bloated after eating", "feeling full quickly", "stomach upset"]),
    ("bloating", "Bloating / swollen abdomen", "Digestive", 2, ["bloating", "bloated", "swollen stomach", "swollen belly", "distended abdomen", "abdominal swelling", "fluid in belly"]),
    ("passage_of_gases", "Excess gas", "Digestive", 1, ["gas", "flatulence", "passing gas", "excess gas", "farting a lot"]),
    ("diarrhoea", "Diarrhoea", "Digestive", 3, ["diarrhea", "diarrhoea", "loose stools", "loose motions", "watery stools", "runny stools", "frequent loose stools"]),
    ("constipation", "Constipation", "Digestive", 2, ["constipation", "constipated", "hard stools", "difficulty passing stool", "not able to pass stool"]),
    ("bloody_stool", "Blood in stool / black stools", "Digestive", 4, ["blood in stool", "bloody stool", "black stools", "tarry stools", "blood in feces", "rectal bleeding", "blood when passing stool", "bleeding from rectum"]),
    ("pale_stools", "Pale or clay-coloured stools", "Digestive", 3, ["pale stools", "clay colored stools", "light colored stool", "white stools"]),
    ("pain_in_anal_region", "Pain in anal region", "Digestive", 2, ["anal pain", "pain in anus", "pain in anal region", "pain while passing stool", "pain during bowel movements", "pain in rectum"]),
    ("irritation_in_anus", "Anal irritation / swelling", "Digestive", 2, ["anal itching", "irritation in anus", "anal irritation", "swelling near anus", "lump near anus", "itching around anus", "anal swelling"]),
    ("dark_urine", "Dark-coloured urine", "Digestive", 3, ["dark urine", "tea colored urine", "brown urine", "dark colored urine", "cola colored urine"]),
    # ---- Urinary
    ("burning_micturition", "Burning while urinating", "Urinary", 2, ["burning urination", "burning while urinating", "pain when urinating", "painful urination", "burning micturition", "stinging when peeing", "dysuria", "burning when i pee"]),
    ("continuous_feel_of_urine", "Frequent urge to urinate", "Urinary", 2, ["frequent urination", "urge to urinate", "need to pee often", "constant urge to urinate", "passing urine frequently", "urinating often", "frequent urge to pee"]),
    ("polyuria", "Passing large amounts of urine", "Urinary", 2, ["polyuria", "passing a lot of urine", "excessive urination", "urinating a lot", "large volume of urine", "peeing a lot at night"]),
    ("bladder_discomfort", "Bladder discomfort / lower abdominal pressure", "Urinary", 2, ["bladder discomfort", "bladder pain", "lower abdominal pressure", "pressure in lower belly", "suprapubic pain", "pelvic discomfort"]),
    ("foul_smell_of_urine", "Foul-smelling or cloudy urine", "Urinary", 2, ["foul smelling urine", "smelly urine", "cloudy urine", "strong smelling urine", "urine smells bad"]),
    ("blood_in_urine", "Blood in urine", "Urinary", 4, ["blood in urine", "bloody urine", "red urine", "pink urine", "hematuria"]),
    ("flank_pain", "Severe pain in side / back (flank)", "Urinary", 4, ["flank pain", "pain in side and back", "severe pain in side", "kidney pain", "pain radiating to groin", "loin pain", "colicky pain in side"]),
    # ---- Neurological
    ("headache", "Headache", "Neurological", 2, ["headache", "head pain", "head hurts", "head ache", "pounding headache", "throbbing headache", "severe headache"]),
    ("dizziness", "Dizziness", "Neurological", 2, ["dizziness", "dizzy", "lightheaded", "light headed", "feeling faint", "giddy"]),
    ("spinning_movements", "Spinning sensation (vertigo)", "Neurological", 3, ["vertigo", "spinning sensation", "room spinning", "everything is spinning", "spinning movements", "world is spinning"]),
    ("loss_of_balance", "Loss of balance", "Neurological", 3, ["loss of balance", "off balance", "losing balance", "unsteady", "unsteadiness", "trouble balancing", "stumbling"]),
    ("stiff_neck", "Stiff neck", "Neurological", 3, ["stiff neck", "neck stiffness", "cannot move neck", "neck is stiff", "tight neck"]),
    ("neck_pain", "Neck pain", "Musculoskeletal", 2, ["neck pain", "pain in neck", "sore neck", "neck ache", "pain in the neck"]),
    ("weakness_in_limbs", "Weakness in arms or legs", "Neurological", 3, ["weakness in limbs", "weak arms", "weak legs", "weakness in arms", "weakness in legs", "limb weakness", "arms feel weak", "legs feel weak"]),
    ("weakness_of_one_body_side", "Weakness or numbness on one side of body", "Neurological", 5, ["weakness on one side", "one sided weakness", "half of body weak", "paralysis", "cannot move one side", "face drooping", "facial droop", "one side numb"]),
    ("slurred_speech", "Slurred or difficult speech", "Neurological", 5, ["slurred speech", "difficulty speaking", "trouble speaking", "speech problems", "cannot speak properly", "garbled speech"]),
    ("altered_sensorium", "Confusion / altered consciousness", "Neurological", 5, ["confusion", "confused", "disoriented", "altered consciousness", "not making sense", "unconscious", "fainted", "passed out", "blackout"]),
    ("seizures", "Seizures / convulsions", "Neurological", 5, ["seizure", "seizures", "convulsions", "fits", "convulsing", "epileptic fit"]),
    ("numbness_tingling", "Numbness or tingling", "Neurological", 2, ["numbness", "tingling", "pins and needles", "numb hands", "numb feet", "tingling in hands", "tingling in feet"]),
    ("tremor", "Tremor / shaking hands", "Neurological", 2, ["tremor", "shaky hands", "trembling", "hands shaking", "shaking hands", "tremors"]),
    ("lack_of_concentration", "Poor concentration", "Neurological", 1, ["poor concentration", "cannot concentrate", "difficulty concentrating", "brain fog", "trouble focusing", "lack of concentration", "forgetful"]),
    # ---- Musculoskeletal
    ("joint_pain", "Joint pain", "Musculoskeletal", 2, ["joint pain", "painful joints", "aching joints", "joints hurt", "arthralgia", "pain in joints"]),
    ("knee_pain", "Knee pain", "Musculoskeletal", 2, ["knee pain", "knees hurt", "painful knee", "pain in knee", "sore knees"]),
    ("hip_joint_pain", "Hip pain", "Musculoskeletal", 2, ["hip pain", "pain in hip", "hip joint pain", "hips hurt", "sore hips"]),
    ("swelling_joints", "Swollen joints", "Musculoskeletal", 2, ["swollen joints", "joint swelling", "swelling in joints", "puffy joints", "swollen knee", "swollen finger joints"]),
    ("movement_stiffness", "Joint stiffness", "Musculoskeletal", 2, ["joint stiffness", "stiff joints", "morning stiffness", "stiffness", "stiff in the morning", "difficulty moving joints"]),
    ("painful_walking", "Pain or difficulty walking", "Musculoskeletal", 2, ["painful walking", "pain when walking", "difficulty walking", "limping", "trouble walking", "hurts to walk"]),
    ("muscle_pain", "Muscle pain / body aches", "Musculoskeletal", 2, ["muscle pain", "body aches", "body ache", "muscle aches", "myalgia", "aching muscles", "sore muscles", "aches all over", "body pain"]),
    ("muscle_weakness", "Muscle weakness", "Musculoskeletal", 2, ["muscle weakness", "weak muscles", "feeling weak", "weakness", "generalized weakness"]),
    ("muscle_wasting", "Muscle wasting", "Musculoskeletal", 3, ["muscle wasting", "losing muscle", "muscle loss", "muscles shrinking", "wasting of muscles"]),
    ("back_pain", "Back pain", "Musculoskeletal", 2, ["back pain", "backache", "pain in back", "lower back pain", "sore back", "upper back pain"]),
    ("joint_redness_warmth", "Red, hot, painful joint", "Musculoskeletal", 3, ["red hot joint", "joint redness", "warm swollen joint", "hot joint", "big toe pain", "painful big toe", "swollen red toe", "sudden severe joint pain"]),
    # ---- Endocrine
    ("enlarged_thyroid", "Swelling in neck (goitre)", "Endocrine", 2, ["goitre", "goiter", "swelling in neck", "enlarged thyroid", "lump in neck", "thyroid swelling", "swollen thyroid"]),
    ("abnormal_menstruation", "Irregular periods", "Endocrine", 2, ["irregular periods", "abnormal menstruation", "missed periods", "heavy periods", "light periods", "irregular menstruation", "menstrual changes"]),
    ("irregular_sugar_level", "High blood sugar reading", "Endocrine", 3, ["high blood sugar", "irregular sugar level", "raised glucose", "sugar level high", "high sugar", "blood sugar fluctuations"]),
    ("white_patches_in_mouth", "White patches in mouth or throat", "Respiratory", 2, ["white patches in mouth", "oral thrush", "white patches on tongue", "white coating in mouth", "patches in throat", "white spots on tonsils"]),
]
SYMPTOMS = {k: dict(label=l, system=s, severity=sev, synonyms=syn) for k, l, s, sev, syn in _S}


# ------------------------------------------------------------------
# Diseases
# ------------------------------------------------------------------
def _p(core=(), common=(), occasional=(), rare=()):
    prof = {}
    for tier, items in (("rare", rare), ("occasional", occasional), ("common", common), ("core", core)):
        for s in items:
            prof[s] = TIER_P[tier]
    return prof


def _d(profile, specialist, urgency, demo, prev, precautions, group=None):
    return dict(profile=profile, specialist=specialist, urgency=urgency, demo=demo, prevalence=prev,
                precautions=precautions, group=group)


DISEASES = {
    "Fungal infection": _d(
        _p(core=["itching", "skin_rash"], common=["skin_discoloration", "skin_peeling"], occasional=["nodal_skin_eruptions", "blister"]),
        "Dermatologist", 1, (32, 15, .5), 2.0,
        ["Keep the affected skin clean and dry", "Avoid sharing towels, clothes and footwear", "Wear loose, breathable cotton clothing", "See a doctor for antifungal treatment if it spreads or persists"]),
    "Allergy": _d(
        _p(core=["continuous_sneezing", "watering_from_eyes", "itching"], common=["runny_nose", "sore_throat", "skin_rash", "redness_of_eyes"], occasional=["congestion", "headache", "cough", "wheezing"], rare=["facial_swelling"]),
        "Allergist / Immunologist", 1, (28, 16, .55), 3.0,
        ["Identify and avoid known triggers (pollen, dust, foods, pets)", "Keep windows closed on high-pollen days and wash bedding often", "Antihistamines may help - ask a pharmacist or doctor", "Seek emergency care for swelling of the face or throat, or trouble breathing"]),
    "GERD": _d(
        _p(core=["acidity", "indigestion", "chest_pain"], common=["acid_regurgitation", "sore_throat", "cough"], occasional=["vomiting", "abdominal_pain", "nausea", "bloating"]),
        "Gastroenterologist", 1, (46, 14, .5), 3.0,
        ["Eat smaller meals and avoid lying down for 2-3 hours after eating", "Limit spicy or fatty food, caffeine, alcohol and smoking", "Raise the head of the bed", "See a doctor if symptoms are frequent or chest pain is unexplained"]),
    "Chronic cholestasis": _d(
        _p(core=["itching", "yellowing_of_eyes", "yellowish_skin", "dark_urine", "abdominal_pain"], common=["nausea", "loss_of_appetite", "vomiting", "pale_stools"], occasional=["fatigue", "weight_loss"]),
        "Hepatologist", 2, (48, 14, .5), 0.8,
        ["See a doctor soon: blood tests and liver imaging are needed", "Avoid alcohol and unnecessary medicines", "Eat a light, low-fat diet", "Do not self-treat persistent itching or yellowing"]),
    "Drug Reaction": _d(
        _p(core=["skin_rash", "itching"], common=["nausea", "vomiting", "fever", "diarrhoea"], occasional=["facial_swelling", "breathlessness", "abdominal_pain", "dizziness"]),
        "General physician", 2, (40, 18, .55), 1.3,
        ["Contact a doctor promptly and do not restart the suspected medicine without advice", "Note the drug name, dose and when symptoms began", "Seek emergency care for swelling, breathing trouble or widespread blistering", "Tell every clinician about the reaction in future"]),
    "Peptic ulcer disease": _d(
        _p(core=["abdominal_pain"], common=["indigestion", "nausea", "vomiting", "loss_of_appetite", "acidity", "bloating"], occasional=["passage_of_gases", "bloody_stool", "weight_loss"], rare=["fatigue"]),
        "Gastroenterologist", 2, (46, 14, .4), 1.3,
        ["Avoid NSAID painkillers (ibuprofen, aspirin) unless prescribed", "Avoid alcohol, smoking and very spicy food", "Eat regular, smaller meals", "See a doctor; seek urgent care for black stools or vomiting blood"]),
    "AIDS": _d(
        _p(core=["fatigue", "weight_loss", "muscle_wasting"], common=["high_fever", "diarrhoea", "swollen_lymph_nodes", "night_sweats", "white_patches_in_mouth"], occasional=["skin_rash", "cough", "headache"]),
        "Infectious disease specialist", 2, (36, 10, .4), 0.5,
        ["Get tested and see an infectious-disease specialist promptly", "Antiretroviral therapy is highly effective - do not delay care", "Practise safe sex and never share needles", "Maintain nutrition, rest and recommended vaccinations"]),
    "Diabetes": _d(
        _p(core=["polyuria", "excessive_thirst", "fatigue"], common=["weight_loss", "blurred_vision", "excessive_hunger", "irregular_sugar_level"], occasional=["slow_healing_wounds", "numbness_tingling", "lethargy", "restlessness"]),
        "Endocrinologist", 2, (52, 14, .48), 2.0,
        ["See a doctor for blood glucose and HbA1c testing", "Choose a balanced diet low in refined sugar", "Stay physically active and maintain a healthy weight", "Seek urgent care for vomiting, confusion or fruity-smelling breath"]),
    "Gastroenteritis": _d(
        _p(core=["diarrhoea", "vomiting", "nausea"], common=["abdominal_pain", "dehydration", "fever", "sunken_eyes"], occasional=["loss_of_appetite", "headache", "muscle_pain", "chills"]),
        "General physician", 1, (28, 22, .5), 3.0,
        ["Drink plenty of fluids; use oral rehydration solution", "Eat bland foods once vomiting settles", "Wash hands thoroughly and avoid preparing food for others", "See a doctor for blood in stool, high fever or signs of dehydration"]),
    "Bronchial Asthma": _d(
        _p(core=["breathlessness", "wheezing", "cough"], common=["chest_tightness", "fatigue"], occasional=["phlegm", "continuous_sneezing", "sweating"]),
        "Pulmonologist", 2, (30, 20, .5), 2.0,
        ["Avoid known triggers (smoke, dust, cold air, allergens)", "Use prescribed inhalers as directed and keep a reliever inhaler handy", "Make an asthma action plan with your doctor", "Seek emergency care if breathless at rest or the reliever is not helping"]),
    "Hypertension": _d(
        _p(core=["headache", "dizziness"], common=["chest_pain", "fast_heart_rate", "lack_of_concentration", "blurred_vision"], occasional=["bleeding_gums_nose", "fatigue", "anxiety", "breathlessness", "visual_disturbances"]),
        "Cardiologist", 2, (56, 12, .5), 2.0,
        ["Have your blood pressure measured regularly", "Reduce salt, stay active and limit alcohol", "Do not stop prescribed medicines without advice", "Seek urgent care for severe headache with chest pain, confusion or vision loss"]),
    "Migraine": _d(
        _p(core=["headache", "sensitivity_to_light"], common=["nausea", "vomiting", "visual_disturbances", "sensitivity_to_sound", "irritability"], occasional=["dizziness", "mood_swings", "acidity", "anxiety"]),
        "Neurologist", 1, (33, 10, .75), 3.0,
        ["Rest in a quiet, dark room", "Stay hydrated and keep regular sleep and meal times", "Track and avoid personal triggers", "See a doctor for frequent migraines; seek urgent care for a sudden 'worst ever' headache"]),
    "Cervical spondylosis": _d(
        _p(core=["neck_pain", "stiff_neck"], common=["back_pain", "weakness_in_limbs", "dizziness", "loss_of_balance", "headache"], occasional=["numbness_tingling", "muscle_weakness"]),
        "Orthopedist", 1, (50, 12, .5), 1.3,
        ["Maintain good posture and an ergonomic workstation", "Gentle neck stretching and physiotherapy as advised", "Avoid heavy lifting and long periods looking down at a phone", "See a doctor if you develop arm weakness, numbness or balance problems"]),
    "Paralysis (brain hemorrhage)": _d(
        _p(core=["weakness_of_one_body_side", "headache", "altered_sensorium", "vomiting"], common=["slurred_speech", "loss_of_balance", "blurred_vision"], occasional=["numbness_tingling", "dizziness", "seizures"]),
        "Neurologist", 3, (63, 12, .45), 0.5,
        ["Call emergency services immediately (FAST: Face, Arm, Speech, Time)", "Do not give food, drink or medicines", "Note the time symptoms started", "Keep the person calm and lying safely until help arrives"]),
    "Jaundice": _d(
        _p(core=["yellowish_skin", "yellowing_of_eyes", "dark_urine"], common=["fatigue", "itching", "abdominal_pain", "nausea", "vomiting", "loss_of_appetite", "weight_loss"], occasional=["high_fever", "pale_stools"]),
        "Hepatologist", 2, (35, 20, .45), 1.3,
        ["See a doctor promptly for liver function tests", "Avoid alcohol and unnecessary medicines", "Drink plenty of clean fluids and eat light meals", "Seek care urgently if confused, vomiting blood or very drowsy"]),
    "Malaria": _d(
        _p(core=["high_fever", "chills", "rigors"], common=["sweating", "headache", "nausea", "vomiting", "muscle_pain"], occasional=["diarrhoea", "fatigue", "abdominal_pain", "yellowish_skin"]),
        "Infectious disease specialist", 2, (30, 16, .45), 1.3,
        ["Seek medical care promptly for a blood test", "Complete the full prescribed antimalarial course", "Use mosquito nets, repellents and long sleeves", "Seek emergency care for confusion, severe weakness or breathing trouble"]),
    "Chicken pox": _d(
        _p(core=["skin_rash", "itching", "blister"], common=["fever", "fatigue", "loss_of_appetite", "headache"], occasional=["muscle_pain", "malaise", "red_spots_over_body"]),
        "General physician", 1, (9, 8, .5), 1.3,
        ["Rest, stay hydrated and avoid scratching (trim nails)", "Stay home until all blisters have crusted over", "Avoid contact with pregnant women, newborns and people with weak immunity", "See a doctor, especially for adults, infants or a very red or painful rash"]),
    "Dengue": _d(
        _p(core=["high_fever", "headache", "joint_pain", "muscle_pain", "pain_behind_the_eyes"], common=["skin_rash", "nausea", "vomiting", "fatigue", "loss_of_appetite"], occasional=["red_spots_over_body", "abdominal_pain", "bleeding_gums_nose", "chills", "diarrhoea"]),
        "Infectious disease specialist", 2, (28, 16, .45), 1.3,
        ["See a doctor promptly for a blood test", "Rest and drink plenty of fluids", "Avoid aspirin and ibuprofen; use paracetamol only as advised", "Seek emergency care for severe abdominal pain, persistent vomiting, bleeding or drowsiness"]),
    "Typhoid": _d(
        _p(core=["high_fever", "headache", "abdominal_pain", "fatigue"], common=["constipation", "diarrhoea", "nausea", "vomiting", "loss_of_appetite", "chills", "malaise"], occasional=["skin_rash", "bloating", "cough", "dehydration"]),
        "Infectious disease specialist", 2, (24, 14, .5), 1.3,
        ["See a doctor for testing and antibiotics", "Drink only boiled or bottled water; eat well-cooked food", "Wash hands carefully after using the toilet", "Rest and keep up fluids; seek care for severe abdominal pain or confusion"]),
    "Hepatitis A": _d(
        _p(core=["fatigue", "nausea", "vomiting", "abdominal_pain", "yellowing_of_eyes", "dark_urine"], common=["loss_of_appetite", "yellowish_skin", "fever", "diarrhoea"], occasional=["itching", "joint_pain", "pale_stools", "muscle_pain"]),
        "Hepatologist", 2, (26, 16, .5), 0.8,
        ["See a doctor for blood tests", "Rest and drink plenty of fluids", "Avoid alcohol and unnecessary medicines", "Wash hands often; vaccination protects contacts"], group="Viral hepatitis"),
    "Hepatitis B": _d(
        _p(core=["fatigue", "yellowing_of_eyes", "dark_urine", "abdominal_pain"], common=["nausea", "vomiting", "loss_of_appetite", "yellowish_skin", "joint_pain"], occasional=["fever", "itching", "pale_stools", "malaise"]),
        "Hepatologist", 2, (38, 12, .4), 0.8,
        ["See a doctor or liver specialist for confirmatory blood tests", "Avoid alcohol and unnecessary medicines", "Practise safe sex; never share needles or razors", "Vaccination protects household and sexual contacts"], group="Viral hepatitis"),
    "Hepatitis C": _d(
        _p(core=["fatigue", "loss_of_appetite", "nausea"], common=["yellowing_of_eyes", "abdominal_pain", "dark_urine", "muscle_pain", "joint_pain"], occasional=["itching", "weight_loss", "bruising", "fever"]),
        "Hepatologist", 2, (46, 11, .4), 0.8,
        ["See a liver specialist: effective antiviral treatment exists", "Avoid alcohol", "Do not share needles, razors or toothbrushes", "Ask your doctor about testing household contacts"], group="Viral hepatitis"),
    "Hepatitis D": _d(
        _p(core=["fatigue", "abdominal_pain", "yellowing_of_eyes", "dark_urine", "joint_pain"], common=["nausea", "vomiting", "loss_of_appetite", "yellowish_skin"], occasional=["fever", "itching", "pale_stools"]),
        "Hepatologist", 2, (38, 12, .4), 0.5,
        ["See a liver specialist for testing (it occurs together with hepatitis B)", "Avoid alcohol and unnecessary medicines", "Hepatitis B vaccination helps prevent hepatitis D", "Practise safe sex and never share needles"], group="Viral hepatitis"),
    "Hepatitis E": _d(
        _p(core=["fatigue", "nausea", "vomiting", "abdominal_pain", "yellowing_of_eyes", "dark_urine"], common=["fever", "loss_of_appetite", "yellowish_skin"], occasional=["itching", "diarrhoea", "joint_pain", "pale_stools"]),
        "Hepatologist", 2, (32, 14, .45), 0.8,
        ["See a doctor for confirmation", "Rest and keep well hydrated", "Drink safe water and avoid undercooked pork or shellfish", "Pregnant women should seek care promptly"], group="Viral hepatitis"),
    "Alcoholic hepatitis": _d(
        _p(core=["history_of_alcohol_consumption", "abdominal_pain", "yellowish_skin", "yellowing_of_eyes"], common=["vomiting", "fatigue", "nausea", "loss_of_appetite", "fever", "bloating", "weight_loss"], occasional=["diarrhoea", "dark_urine", "swelling_legs"]),
        "Hepatologist", 2, (46, 10, .2), 0.8,
        ["Stop alcohol completely and seek medical help", "Get liver function tests", "Eat a nutritious diet; seek support for alcohol use", "Seek emergency care for vomiting blood, confusion or black stools"]),
    "Tuberculosis": _d(
        _p(core=["cough", "weight_loss", "night_sweats", "fever"], common=["fatigue", "loss_of_appetite", "chest_pain", "blood_in_sputum", "phlegm", "breathlessness"], occasional=["chills", "high_fever", "swollen_lymph_nodes"]),
        "Pulmonologist", 2, (38, 16, .4), 0.8,
        ["See a doctor promptly for a chest X-ray and sputum tests", "Cover your mouth when coughing and ventilate rooms", "Complete the full course of treatment if diagnosed", "Household contacts may need screening"]),
    "Common Cold": _d(
        _p(core=["runny_nose", "continuous_sneezing", "cough", "sore_throat"], common=["congestion", "headache", "fever", "fatigue", "malaise"], occasional=["muscle_pain", "watering_from_eyes", "sinus_pressure", "loss_of_smell"]),
        "General physician", 0, (28, 20, .52), 3.0,
        ["Rest and drink plenty of fluids", "Warm drinks, saline nasal rinses and steam may ease symptoms", "Wash hands often and avoid close contact with others", "See a doctor if symptoms worsen or last more than 10 days"]),
    "Pneumonia": _d(
        _p(core=["cough", "high_fever", "breathlessness"], common=["chest_pain", "phlegm", "rusty_sputum", "fast_heart_rate", "fatigue", "chills", "sweating"], occasional=["nausea", "vomiting", "diarrhoea", "loss_of_appetite", "altered_sensorium", "headache"]),
        "Pulmonologist", 2, (54, 24, .46), 1.3,
        ["See a doctor promptly: a chest X-ray and antibiotics may be needed", "Rest and drink plenty of fluids", "Do not smoke; avoid cough suppressants unless advised", "Seek emergency care for severe breathlessness, blue lips or confusion"]),
    "Hemorrhoids (piles)": _d(
        _p(core=["pain_in_anal_region", "bloody_stool", "irritation_in_anus"], common=["constipation"], occasional=["itching", "abdominal_pain"]),
        "Proctologist / Colorectal surgeon", 1, (46, 12, .5), 1.3,
        ["Increase fibre and fluids to soften stools", "Avoid straining and sitting for long on the toilet", "Warm sitz baths can relieve discomfort", "See a doctor for any rectal bleeding to rule out other causes"]),
    "Heart attack": _d(
        _p(core=["chest_pain", "breathlessness", "sweating"], common=["nausea", "vomiting", "fast_heart_rate", "dizziness", "pain_radiating_to_arm_jaw"], occasional=["fatigue", "indigestion", "anxiety", "back_pain"]),
        "Cardiologist", 3, (62, 11, .3), 0.5,
        ["Call emergency services immediately", "Chew an aspirin only if emergency services advise it and you are not allergic", "Stay calm and sit or lie down", "Do not drive yourself to hospital"]),
    "Varicose veins": _d(
        _p(core=["visible_swollen_veins", "leg_pain"], common=["swelling_legs", "cramps", "fatigue", "painful_walking"], occasional=["bruising", "skin_discoloration", "itching"]),
        "Vascular surgeon", 1, (52, 12, .68), 1.3,
        ["Elevate your legs when resting", "Walk regularly and avoid standing for long periods", "Compression stockings may help", "See a doctor for sudden swelling, pain or skin sores (possible clot)"]),
    "Hypothyroidism": _d(
        _p(core=["fatigue", "weight_gain", "cold_intolerance", "lethargy"], common=["constipation", "hair_loss", "depression", "muscle_pain", "puffy_face_and_eyes", "enlarged_thyroid", "abnormal_menstruation"], occasional=["inflammatory_nails", "joint_pain", "mood_swings"]),
        "Endocrinologist", 1, (46, 14, .82), 1.3,
        ["See a doctor for thyroid blood tests (TSH)", "Thyroid hormone replacement is effective once diagnosed", "Take medicines consistently as prescribed", "Eat a balanced diet and keep regular follow-ups"]),
    "Hyperthyroidism": _d(
        _p(core=["weight_loss", "fast_heart_rate", "heat_intolerance", "anxiety"], common=["tremor", "excessive_hunger", "diarrhoea", "fatigue", "muscle_weakness", "irritability", "enlarged_thyroid", "sweating"], occasional=["abnormal_menstruation", "insomnia", "mood_swings"]),
        "Endocrinologist", 2, (40, 14, .78), 0.8,
        ["See a doctor for thyroid blood tests", "Avoid excess caffeine and stimulants", "Do not self-medicate with iodine supplements", "Seek urgent care for a very fast heartbeat, fever and confusion"]),
    "Hypoglycemia": _d(
        _p(core=["sweating", "tremor", "fast_heart_rate", "anxiety", "excessive_hunger"], common=["dizziness", "headache", "irritability", "blurred_vision", "lack_of_concentration", "fatigue", "nausea"], occasional=["slurred_speech", "altered_sensorium", "seizures", "numbness_tingling"]),
        "Endocrinologist", 2, (44, 18, .5), 0.8,
        ["Take 15 g fast-acting sugar (glucose tablets or juice) and recheck in 15 minutes", "Eat a snack once you feel better", "Seek emergency help if the person is confused or unconscious", "Discuss recurring episodes with a doctor"]),
    "Osteoarthritis": _d(
        _p(core=["joint_pain", "knee_pain", "movement_stiffness"], common=["hip_joint_pain", "swelling_joints", "painful_walking", "muscle_weakness"], occasional=["back_pain", "neck_pain"]),
        "Orthopedist", 1, (64, 10, .58), 2.0,
        ["Stay active with low-impact exercise (walking, swimming)", "Maintain a healthy weight", "Physiotherapy, heat or cold packs and pain relief as advised", "See a doctor if pain limits daily activities"]),
    "Arthritis": _d(
        _p(core=["joint_pain", "swelling_joints", "movement_stiffness"], common=["fatigue", "muscle_weakness", "painful_walking", "fever", "malaise"], occasional=["muscle_pain", "weight_loss", "skin_rash"]),
        "Rheumatologist", 1, (50, 13, .72), 2.0,
        ["See a doctor or rheumatologist for blood tests", "Early treatment helps prevent joint damage", "Gentle exercise and warm compresses can help", "Avoid long periods of inactivity"]),
    "Vertigo (BPPV)": _d(
        _p(core=["spinning_movements", "dizziness", "loss_of_balance"], common=["nausea", "vomiting", "headache"], occasional=["visual_disturbances", "sweating", "lack_of_concentration"]),
        "ENT specialist", 1, (56, 14, .62), 1.3,
        ["Move your head slowly and sit down when dizzy", "Avoid driving and climbing ladders during episodes", "A clinician can perform repositioning manoeuvres (Epley)", "See a doctor urgently if vertigo comes with weakness, speech or vision problems"]),
    "Acne": _d(
        _p(core=["pus_filled_pimples", "blackheads"], common=["scarring", "oily_skin"], occasional=["skin_rash", "itching"]),
        "Dermatologist", 0, (19, 5, .55), 3.0,
        ["Wash your face gently twice daily", "Avoid picking or squeezing pimples", "Use non-comedogenic skin products", "See a doctor or dermatologist for severe or scarring acne"]),
    "Urinary tract infection": _d(
        _p(core=["burning_micturition", "continuous_feel_of_urine", "bladder_discomfort"], common=["foul_smell_of_urine", "blood_in_urine", "abdominal_pain", "fever"], occasional=["back_pain", "nausea", "chills"]),
        "Urologist", 1, (36, 18, .85), 3.0,
        ["Drink plenty of water", "See a doctor for a urine test and treatment", "Do not hold your urine; urinate after intercourse", "Seek urgent care for fever, back pain or vomiting"]),
    "Psoriasis": _d(
        _p(core=["skin_rash", "skin_peeling", "silver_like_dusting"], common=["small_dents_in_nails", "inflammatory_nails", "joint_pain", "itching"], occasional=["red_spots_over_body", "swelling_joints"]),
        "Dermatologist", 1, (42, 15, .48), 1.3,
        ["Keep your skin moisturised", "Avoid skin injury, stress, smoking and alcohol triggers", "See a dermatologist for treatment options", "Report joint pain or swelling to your doctor"]),
    "Impetigo": _d(
        _p(core=["blister", "red_sore_around_nose", "yellow_crust_ooze"], common=["skin_rash", "itching"], occasional=["fever", "swollen_lymph_nodes"]),
        "Dermatologist", 1, (8, 10, .5), 1.3,
        ["See a doctor: topical or oral antibiotics are often needed", "Keep sores clean and covered; avoid scratching", "Wash hands, towels and bedding separately", "Stay away from school or work until treated, as advised"]),
    # ---- extra common conditions added for realism
    "Influenza": _d(
        _p(core=["high_fever", "muscle_pain", "fatigue", "cough"], common=["headache", "chills", "sore_throat", "runny_nose", "loss_of_appetite"], occasional=["sweating", "congestion", "nausea", "continuous_sneezing"]),
        "General physician", 0, (32, 22, .5), 3.0,
        ["Rest, hydrate and use fever reducers such as paracetamol if suitable", "Stay home to avoid spreading the infection", "Annual flu vaccination reduces risk", "Seek care for breathing difficulty, chest pain, or if you are in a high-risk group"]),
    "COVID-19": _d(
        _p(core=["fever", "cough", "fatigue"], common=["loss_of_smell", "sore_throat", "headache", "muscle_pain", "breathlessness", "congestion"], occasional=["diarrhoea", "nausea", "chills", "chest_pain", "runny_nose"]),
        "General physician", 1, (40, 19, .5), 2.0,
        ["Test if possible and isolate from others", "Rest and drink plenty of fluids", "Monitor your breathing; seek care if you become breathless", "High-risk people should contact a doctor early"]),
    "Sinusitis": _d(
        _p(core=["sinus_pressure", "congestion", "headache"], common=["runny_nose", "cough", "sore_throat", "fever", "loss_of_smell"], occasional=["fatigue", "pain_behind_the_eyes"]),
        "ENT specialist", 1, (38, 14, .58), 2.0,
        ["Steam inhalation and saline nasal rinses", "Rest and fluids; a warm compress on the face may help", "Avoid smoke and allergens", "See a doctor if symptoms last more than 10 days or worsen"]),
    "Tonsillitis": _d(
        _p(core=["sore_throat", "difficulty_swallowing", "fever"], common=["swollen_lymph_nodes", "headache", "white_patches_in_mouth", "chills"], occasional=["nausea", "abdominal_pain", "loss_of_appetite", "skin_rash"]),
        "ENT specialist", 1, (16, 12, .52), 2.0,
        ["Warm salt-water gargles and plenty of fluids", "Rest; paracetamol for pain if suitable", "See a doctor for a throat swab - strep throat needs antibiotics", "Seek care for difficulty breathing, drooling or being unable to swallow"]),
    "Anemia": _d(
        _p(core=["fatigue", "pale_skin", "muscle_weakness"], common=["dizziness", "fast_heart_rate", "breathlessness", "headache", "cold_intolerance"], occasional=["hair_loss", "inflammatory_nails", "chest_pain", "restlessness"]),
        "Hematologist", 1, (36, 16, .72), 2.0,
        ["See a doctor for blood tests (haemoglobin, ferritin)", "Eat iron-rich foods together with vitamin C", "Do not take iron long-term without testing", "Seek care for breathlessness, chest pain or fainting"]),
    "Appendicitis": _d(
        _p(core=["abdominal_pain", "right_lower_abdominal_pain", "nausea"], common=["vomiting", "loss_of_appetite", "fever", "constipation", "diarrhoea"], occasional=["bloating", "passage_of_gases", "chills"]),
        "General surgeon", 3, (22, 10, .45), 1.3,
        ["Seek emergency care: this may need urgent surgery", "Do not eat, drink or take painkillers or laxatives until assessed", "Do not apply heat to the abdomen", "Go to hospital at once if pain worsens or settles in the lower right"]),
    "Kidney stones": _d(
        _p(core=["flank_pain", "blood_in_urine", "nausea"], common=["vomiting", "burning_micturition", "continuous_feel_of_urine", "abdominal_pain", "restlessness"], occasional=["fever", "chills", "foul_smell_of_urine"]),
        "Urologist", 2, (42, 12, .36), 1.3,
        ["See a doctor promptly: imaging and urine tests are needed", "Drink plenty of water", "Take pain relief only as advised by a clinician", "Seek emergency care for fever with pain, repeated vomiting or being unable to urinate"]),
    "Conjunctivitis": _d(
        _p(core=["redness_of_eyes", "eye_discharge", "watering_from_eyes"], common=["itching", "sensitivity_to_light", "blurred_vision"], occasional=["runny_nose", "sore_throat", "fever"]),
        "Ophthalmologist", 0, (20, 18, .52), 2.0,
        ["Avoid touching or rubbing your eyes and wash hands often", "Clean eyelids gently with a clean damp cotton pad", "Do not share towels; avoid contact lenses until better", "See a doctor for severe pain, light sensitivity or vision changes"]),
    "Gout": _d(
        _p(core=["joint_pain", "joint_redness_warmth", "swelling_joints"], common=["painful_walking", "movement_stiffness"], occasional=["fever", "fatigue", "chills"]),
        "Rheumatologist", 1, (56, 12, .12), 1.3,
        ["Rest and elevate the joint; apply cold packs", "Limit alcohol, red meat and sugary drinks", "Drink plenty of water", "See a doctor for diagnosis and long-term prevention"]),
}

# short descriptions for conditions that are not in symptom_Description.csv
EXTRA_DESCRIPTIONS = {
    "Influenza": "Influenza (flu) is a contagious respiratory illness caused by influenza viruses. It typically causes sudden fever, body aches, tiredness and cough, and is usually self-limiting but can be serious in older adults, young children and people with chronic illness.",
    "COVID-19": "COVID-19 is an infectious respiratory illness caused by the SARS-CoV-2 virus. Symptoms range from none to severe pneumonia and commonly include fever, cough, tiredness and loss of smell or taste.",
    "Sinusitis": "Sinusitis is inflammation of the air-filled spaces in the face (sinuses), usually after a cold or allergy. It causes facial pressure, a blocked or runny nose and headache.",
    "Tonsillitis": "Tonsillitis is inflammation of the tonsils, caused by viruses or bacteria such as group A Streptococcus. It causes a sore throat, painful swallowing and fever.",
    "Anemia": "Anemia means the blood has too few healthy red blood cells or too little haemoglobin to carry oxygen, most often from iron deficiency. It causes tiredness, pale skin and breathlessness on exertion.",
    "Appendicitis": "Appendicitis is inflammation of the appendix, a small pouch attached to the large intestine. It usually causes pain that moves to the lower right abdomen with nausea and fever, and often needs urgent surgery.",
    "Kidney stones": "Kidney stones are hard mineral deposits that form in the kidneys and can block the urinary tract, causing severe colicky pain in the side or back, nausea and blood in the urine.",
    "Conjunctivitis": "Conjunctivitis (pink eye) is inflammation of the thin membrane covering the white of the eye and inner eyelid, caused by viruses, bacteria or allergies. It causes red, watery or sticky eyes.",
    "Gout": "Gout is a form of inflammatory arthritis caused by uric-acid crystals in a joint, typically the big toe. It causes sudden severe pain, redness, warmth and swelling.",
}

# names used in symptom_Description.csv -> canonical names
CSV_NAME_FIXES = {
    "osteoarthristis": "Osteoarthritis",
    "peptic ulcer diseae": "Peptic ulcer disease",
    "(vertigo) paroymsal positional vertigo": "Vertigo (BPPV)",
    "dimorphic hemorrhoids(piles)": "Hemorrhoids (piles)",
    "hepatitis a": "Hepatitis A",
}

# ------------------------------------------------------------------
# Red-flag rules: override the model and escalate urgency
#   all = every listed symptom present;  any = at least one of these present
# ------------------------------------------------------------------
RED_FLAGS = [
    dict(name="Possible heart attack", all=["chest_pain"], any=["breathlessness", "sweating", "pain_radiating_to_arm_jaw", "fast_heart_rate"], level=3,
         message="Chest pain together with breathlessness, sweating or pain spreading to the arm or jaw can signal a heart attack."),
    dict(name="Possible stroke", any=["weakness_of_one_body_side", "slurred_speech"], level=3,
         message="Sudden one-sided weakness, facial drooping or slurred speech can signal a stroke. Think FAST: Face, Arm, Speech, Time."),
    dict(name="Seizure or altered consciousness", any=["seizures", "altered_sensorium"], level=3,
         message="Seizures, confusion or loss of consciousness need urgent assessment."),
    dict(name="Possible meningitis", all=["stiff_neck", "headache"], any=["high_fever", "fever", "sensitivity_to_light"], level=3,
         message="Fever with severe headache and a stiff neck can signal meningitis."),
    dict(name="Possible appendicitis", all=["right_lower_abdominal_pain"], any=["nausea", "vomiting", "fever", "high_fever", "loss_of_appetite"], level=3,
         message="Pain in the lower right abdomen with nausea or fever can signal appendicitis."),
    dict(name="Severe breathing difficulty", all=["breathlessness"], any=["chest_tightness", "wheezing", "blood_in_sputum"], level=3,
         message="Shortness of breath with chest tightness, wheezing or coughing blood needs urgent care."),
    dict(name="Swelling of face or lips", all=["facial_swelling"], any=["breathlessness", "difficulty_swallowing", "skin_rash"], level=3,
         message="Swelling of the lips or face with breathing or swallowing trouble can be a severe allergic reaction."),
    dict(name="Coughing up blood", any=["blood_in_sputum"], level=2,
         message="Coughing up blood should always be checked by a doctor promptly."),
    dict(name="Blood in stool or black stools", any=["bloody_stool"], level=2,
         message="Blood in the stool or black, tarry stools should be checked by a doctor promptly."),
    dict(name="Fever with bleeding", all=["high_fever"], any=["bleeding_gums_nose", "bruising", "red_spots_over_body"], level=2,
         message="High fever with bleeding or bruising can be a warning sign of dengue or another serious infection."),
    dict(name="Signs of dehydration", all=["dehydration"], any=["sunken_eyes", "altered_sensorium"], level=2,
         message="Dehydration with sunken eyes or drowsiness needs prompt treatment."),
    dict(name="Shortness of breath", any=["breathlessness"], level=2,
         message="Unexplained shortness of breath should be assessed by a doctor promptly."),
    dict(name="Severe flank pain", all=["flank_pain"], any=["fever", "high_fever", "vomiting", "blood_in_urine"], level=2,
         message="Severe side or back pain with fever, vomiting or blood in the urine can mean a kidney stone or infection."),
]

# ------------------------------------------------------------------
# Validation (runs at import so mistakes surface immediately)
# ------------------------------------------------------------------
def _validate():
    for d, info in DISEASES.items():
        bad = [s for s in info["profile"] if s not in SYMPTOMS]
        assert not bad, f"{d}: unknown symptoms {bad}"
        assert len(info["precautions"]) == 4, f"{d}: expected 4 precautions"
    for r in RED_FLAGS:
        for s in r.get("all", []) + r.get("any", []):
            assert s in SYMPTOMS, f"red flag {r['name']}: unknown symptom {s}"


_validate()
