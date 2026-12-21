import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Sarcasm Headline Checker",
    page_icon="📰",
    layout="centered",
)

@st.cache_resource
def load_artifact():
    return joblib.load("/content/sarcasm_model.joblib")

artifact = load_artifact()
vectorizer = artifact["vectorizer"]
model = artifact["model"]

def home_page():
    st.title("📰 Sarcasm Headline Checker")
    st.write(
        "Enter a news headline to see whether a TF-IDF and Logistic Regression "
        "model classifies it as sarcastic."
    )

    st.subheader("What you can do")
    st.markdown("""
    - **Predict:** View the predicted class, confidence, and both class probabilities.
    - **Explain:** Explore words and phrases that influenced the prediction.
    - **About:** Learn about the dataset and model.
    """)

    st.info("This is an educational tool. Sarcasm depends on context, so predictions may be wrong.")

def predict_page():
    st.title("🔎 Predict a headline")

    with st.form("prediction_form"):
        headline = st.text_area(
            "Enter a headline",
            placeholder="Type or paste a news headline here",
            height=110,
        )
        submitted = st.form_submit_button("Check headline", type="primary")

    if submitted:
        if not headline.strip():
            st.warning("Please enter a headline first.")
            return

        features = vectorizer.transform([headline.strip()])
        prediction = int(model.predict(features)[0])
        probabilities = model.predict_proba(features)[0]
        class_probabilities = dict(zip(model.classes_, probabilities))

        p_not_sarcastic = float(class_probabilities[0])
        p_sarcastic = float(class_probabilities[1])
        label = "Sarcastic" if prediction == 1 else "Not sarcastic"

        st.subheader(f"Prediction: {label}")
        st.metric("Confidence", f"{max(p_not_sarcastic, p_sarcastic):.1%}")

        left, right = st.columns(2)
        left.metric("Not sarcastic", f"{p_not_sarcastic:.1%}")
        right.metric("Sarcastic", f"{p_sarcastic:.1%}")

        st.caption("Confidence is the model's estimated probability, not a guarantee.")

def explain_page():
    st.title("💡 What influenced the prediction?")

    with st.form("explanation_form"):
        headline = st.text_area(
            "Enter a headline",
            placeholder="Type or paste a headline to explain",
            height=110,
        )
        submitted = st.form_submit_button("Show influential words", type="primary")

    if not submitted:
        return
    if not headline.strip():
        st.warning("Please enter a headline first.")
        return
    if not hasattr(model, "coef_") or list(model.classes_) != [0, 1]:
        st.error("Explanation requires the binary Logistic Regression model with labels 0 and 1.")
        return

    features = vectorizer.transform([headline.strip()])
    prediction = int(model.predict(features)[0])

    # Coefficient contributions indicate which active features support the prediction.
    direction = 1 if prediction == 1 else -1
    contributions = features.multiply(model.coef_[0]).toarray().ravel() * direction
    active_indices = np.flatnonzero(contributions > 0)

    st.write(f"Predicted class: **{'Sarcastic' if prediction == 1 else 'Not sarcastic'}**")

    if len(active_indices) == 0:
        st.info("No recognized words or phrases contributed strongly to this prediction.")
        return

    top_indices = active_indices[
        np.argsort(contributions[active_indices])[-10:][::-1]
    ]
    feature_names = vectorizer.get_feature_names_out()
    terms = feature_names[top_indices]
    strengths = contributions[top_indices]

    st.caption(
        "These TF-IDF features supported the prediction. They show model associations, "
        "not proof that a word makes a headline sarcastic."
    )
    st.bar_chart(pd.DataFrame({"Influence": strengths}, index=terms))
    st.dataframe(
        pd.DataFrame({
            "Word or phrase": terms,
            "Relative influence": strengths.round(4),
        }),
        hide_index=True,
        use_container_width=True,
    )

def about_page():
    st.title("ℹ️ About")

    st.subheader("Dataset")
    st.write("News headlines labeled 0 (not sarcastic) or 1 (sarcastic).")
    st.write(f"Rows in sample: {artifact.get('dataset_rows', 'Not recorded')}")
    st.write(f"Rows used for training: {artifact.get('training_rows', 'Not recorded')}")

    st.subheader("Model")
    st.write(artifact.get("model_name", "Logistic Regression with TF-IDF"))
    st.write(
        "TF-IDF converts words and phrases into numeric features. "
        "Logistic Regression uses these features to estimate the probability of each class."
    )
    st.caption("Predictions can be incorrect, especially when a headline needs broader context.")

pages = {
    "Home": home_page,
    "Predict": predict_page,
    "Explain": explain_page,
    "About": about_page,
}

selected_page = st.sidebar.radio("Navigate", list(pages.keys()))
pages[selected_page]()
