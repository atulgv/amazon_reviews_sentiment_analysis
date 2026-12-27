import streamlit as st
import joblib
import numpy as np

# ----------------------------------
# Page Configuration
# ----------------------------------

st.set_page_config(
    page_title="Rating Prediction",
    page_icon="⭐",
    layout="centered"
)

# ----------------------------------
# Load Model and Vectorizer
# ----------------------------------

@st.cache_resource
def load_model():
    model = joblib.load("rating_model.pkl")
    tfidf = joblib.load("tfidf_vectorizer.pkl")
    return model, tfidf


try:
    model, tfidf = load_model()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()


# ----------------------------------
# Header
# ----------------------------------

st.title("⭐ Rating Prediction System")

st.write(
    """
    Predict a rating between **1 and 5**

    Enter tags, keywords, or descriptive text below.
    """
)

st.divider()


# ----------------------------------
# User Input
# ----------------------------------

tags = st.text_area(
    "Enter Tags or Description",
    placeholder="Example: action adventure superhero science fiction",
    height=150
)


# ----------------------------------
# Prediction
# ----------------------------------

if st.button("Predict Rating", type="primary"):

    if not tags.strip():
        st.warning("Please enter some tags or descriptive text.")

    else:

        # Transform input using trained TF-IDF
        input_tfidf = tfidf.transform([tags])

        # Predict rating
        prediction = model.predict(input_tfidf)[0]

        rating = int(prediction)

        st.divider()

        st.subheader("Prediction Result")

        st.metric(
            label="Predicted Rating",
            value=f"{rating}/5"
        )

        st.write("### Predicted Rating")

        st.write("⭐" * rating)

        # ----------------------------------
        # Prediction Probabilities
        # ----------------------------------

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_tfidf)[0]

            classes = model.classes_

            st.write("### Prediction Probabilities")

            for cls, prob in zip(classes, probabilities):

                st.write(f"Rating {cls}: {prob * 100:.2f}%")

                st.progress(float(prob))
