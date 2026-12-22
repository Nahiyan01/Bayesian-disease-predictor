# Probabilistic Reasoning Using Bayesian Models

An AI lab project that shows how computers can reason under uncertainty using **Bayes' rule**.
It has three parts:

1. **A hand-made Bayesian network:** inference by enumeration and the "explaining away" effect
2. **A Naive Bayes disease predictor** learned from a symptom dataset
3. **A Streamlit web page:** tick your symptoms and see a bar chart of disease probabilities

All the Bayesian maths is written in **plain Python**, without a probability library, so every step can be read and checked by hand.
`pandas` is used only to load and clean the data, and `matplotlib` only to draw charts.

> ⚠️ This is a student project about Bayesian reasoning. It is **not** a medical tool and must not be used for diagnosis.

---

## Project files

| File | What it is |
|---|---|
| `bayesian_project.ipynb` | The main notebook: all 3 steps, explained cell by cell |
| `dataset.csv` | Disease–symptom dataset (4,920 rows: `Disease`, `Symptom_1` … `Symptom_17`) |
| `bayes_model.py` | The Naive Bayes maths (cleaning, learning, predicting), used by the web page |
| `app.py` | The Streamlit web page |
| `requirements.txt` | The Python packages needed |

`bayes_model.py` and `app.py` are created by the notebook (step 3.2), and are also included here so the app can be run directly.

---

## How to run it

**1. Install the packages** (Python 3.10 or newer):

```bash
pip install -r requirements.txt
```

**2. Open the notebook** and run the cells from top to bottom (`Shift + Enter`):

```bash
jupyter notebook bayesian_project.ipynb
```

You can also open it in VS Code with the Jupyter extension.

**3. Start the web page** from a terminal in the project folder:

```bash
streamlit run app.py
```

Your browser opens at `http://localhost:8501`. Press `Ctrl + C` in the terminal to stop it.

---

## How it works

### Step 1: Hand-made Bayesian network

A small network with four True/False variables:

```
 Flu      Allergy
  |  \      /
  v   v    v
Fever  Cough
```

- Each variable has a **probability table** given its parents, for example P(Cough | Flu, Allergy).
- The probability of one complete "world" is the product of these tables (the **chain rule** for Bayesian networks):

  `P(F, A, C, Fe) = P(F) · P(A) · P(C | F, A) · P(Fe | F)`

- **Inference by enumeration:** to answer a question such as P(Flu | Cough), the code goes through all 2⁴ = 16 worlds,
  keeps the ones that match the evidence, adds up their probabilities, and normalises the result.

**Explaining away.** Flu and Allergy are independent at first. Once we see their common effect (Cough), they **compete** to explain it:

| Query | Probability |
|---|---|
| P(Flu) | 0.100 |
| P(Flu \| Cough) | 0.339 — a cough makes flu more likely |
| P(Flu \| Cough, Allergy) | **0.131** — the allergy already explains the cough |
| P(Allergy \| Cough) | 0.592 |
| P(Allergy \| Cough, Fever) | **0.285** — fever points to flu instead |

### Step 2: Naive Bayes disease predictor

Predicts five diseases: **Dengue, Malaria, Typhoid, Common Cold, Allergy**.

**Preprocessing**

| Problem | Fix |
|---|---|
| Spaces around names (`" skin_rash"`) | Strip spaces from every cell |
| Spaces inside names (`"foul_smell_of urine"`) | Replace them with `_` |
| Many exact duplicate rows | Remove duplicates: 4,920 → **304** rows |
| 41 diseases in the data | Keep only the 5 target diseases: **41 patients, 33 symptoms** |

**The model**

- **Priors:** equal, P(Disease) = 1/5 for every disease.
- **Likelihoods:** counted from the data, then limited to the range **0.01–0.99**:

  `P(symptom | disease) = (patients with the disease who have the symptom) / (patients with the disease)`

  The limits stop a single unseen symptom from making a disease's probability exactly 0 (or 1). This matters
  because there are only 5–10 patients per disease.
- **Prediction** (the "naive" assumption: symptoms are independent once the disease is known):

  `P(Disease | symptoms) ∝ P(Disease) × Π P(symptom | Disease)`

  The scores are then normalised so they add up to 1. Only the symptoms the patient **has** are used.

**Example:** `high_fever + chills + sweating` → **Malaria 96%**, Typhoid 1%, Dengue 1%, Common Cold 1%, Allergy 0%.

**Accuracy:** 41 / 41 on the training patients. This is **too optimistic**, because the model is tested on the same patients it learned from.
The dataset is too small to keep a separate test set.

### Step 3: Streamlit web page

- 33 symptom checkboxes in 3 columns
- The most likely disease and a bar chart of all 5 probabilities
- The model is learned once and cached (`st.cache_data`), so the page stays fast when you click
- It uses exactly the same maths as the notebook; notebook step 3.4 checks that both give identical answers

---

## Limitations

- **Small data:** only 5–10 unique patients per disease, so the probabilities are rough.
- **Naive assumption:** real symptoms are often linked (fever and chills appear together), but Naive Bayes treats them as independent.
- **Optimistic accuracy:** measured on the training data, not on new patients.
- **Step 1 numbers are made up** to illustrate the idea; they are not learned from data.

## Dataset

`dataset.csv` comes from the **Disease Symptom Prediction** dataset on Kaggle:
<https://www.kaggle.com/datasets/itachi9604/disease-symptom-description-dataset>

## Built with

Python · Jupyter · pandas · matplotlib · Streamlit
