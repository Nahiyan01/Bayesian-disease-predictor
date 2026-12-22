"""
Naive Bayes disease model (the maths from step 2).
No Streamlit in here, so the notebook can import it too.
"""
import pandas as pd

DISEASES = ["Dengue", "Malaria", "Typhoid", "Common Cold", "Allergy"]
LOW, HIGH = 0.01, 0.99
SYMPTOM_COLUMNS = [f"Symptom_{i}" for i in range(1, 18)]


# ---------------------------------------------------------------
# The model: same code as step 2 in the notebook
# ---------------------------------------------------------------

def clean_symptom(text):
    if pd.isna(text):
        return text
    text = text.strip()
    text = text.replace(" ", "_")
    while "__" in text:
        text = text.replace("__", "_")
    return text


def clean_disease(text):
    return " ".join(text.split())


def learn_model():
    # Load and clean (steps 2.1 - 2.5)
    df = pd.read_csv("dataset.csv")
    df["Disease"] = df["Disease"].map(clean_disease)
    for col in SYMPTOM_COLUMNS:
        df[col] = df[col].map(clean_symptom)
    df = df.drop_duplicates()
    df = df[df["Disease"].isin(DISEASES)]

    # Patient records (step 2.6)
    records = []
    for _, row in df.iterrows():
        records.append((row["Disease"], set(row[SYMPTOM_COLUMNS].dropna())))
    all_symptoms = sorted(set().union(*[symptoms for _, symptoms in records]))

    # Equal priors (step 2.8)
    prior = {disease: 1 / len(DISEASES) for disease in DISEASES}

    # Likelihoods, limited to 0.01 - 0.99 (step 2.9)
    likelihood = {}
    for disease in DISEASES:
        patients = [symptoms for d, symptoms in records if d == disease]
        likelihood[disease] = {}
        for symptom in all_symptoms:
            count = sum(1 for symptoms in patients if symptom in symptoms)
            likelihood[disease][symptom] = min(max(count / len(patients), LOW), HIGH)

    return {"symptoms": all_symptoms, "prior": prior, "likelihood": likelihood}


def predict(patient_symptoms, model):
    # Same as step 2.10: prior x likelihoods, then normalise.
    scores = {}
    for disease in DISEASES:
        score = model["prior"][disease]
        for symptom in patient_symptoms:
            score = score * model["likelihood"][disease][symptom]
        scores[disease] = score
    total = sum(scores.values())
    return {disease: scores[disease] / total for disease in DISEASES}
