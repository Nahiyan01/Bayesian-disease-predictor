"""
Step 3: Disease predictor web page.
Start it from a terminal with:   streamlit run app.py
"""
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from bayes_model import learn_model, predict

# Learning the model reads the CSV. @st.cache_data makes Streamlit do it only once,
# not on every click.
learn_model = st.cache_data(learn_model)


# ---------------------------------------------------------------
# The web page
# ---------------------------------------------------------------

st.set_page_config(page_title="Bayesian Disease Predictor")

st.title("Bayesian Disease Predictor")
st.write(
    "Tick your symptoms. A **Naive Bayes** model, learned from `dataset.csv`, "
    "works out how likely each of 5 diseases is."
)

model = learn_model()

# One checkbox per symptom, spread over 3 columns.
st.subheader("1. Choose your symptoms")
columns = st.columns(3)
ticked = []
for i, symptom in enumerate(model["symptoms"]):
    label = symptom.replace("_", " ")                  # "high_fever" -> "high fever"
    with columns[i % 3]:                               # 0,1,2,0,1,2,... -> fill the columns in turn
        if st.checkbox(label, key=symptom):
            ticked.append(symptom)

st.subheader("2. Result")

if not ticked:
    st.info("Tick at least one symptom to see a prediction.")
else:
    result = predict(ticked, model)
    best = max(result, key=result.get)
    st.success(f"Most likely: **{best}** ({result[best]:.0%})")

    # Bar chart, most likely disease at the top.
    ranked = sorted(result.items(), key=lambda item: item[1])
    names = [disease for disease, _ in ranked]
    probs = [p for _, p in ranked]

    fig, ax = plt.subplots(figsize=(7, 3))
    bars = ax.barh(names, probs, color="steelblue")
    ax.bar_label(bars, labels=[f"{p:.0%}" for p in probs], padding=3)
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("Probability")
    fig.tight_layout()
    st.pyplot(fig)

    with st.expander("Show the numbers"):
        st.table(pd.DataFrame({"Probability": result}).sort_values("Probability", ascending=False)
                 .style.format("{:.3f}"))

st.caption("A student project about Bayesian reasoning, not medical advice.")
