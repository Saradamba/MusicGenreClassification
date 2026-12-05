
import streamlit as st
import joblib
import tempfile
import os
import numpy as np

from feature_extraction import extract_features

# Load trained model
model = joblib.load("music_genre_model.pkl")

# Page settings
st.set_page_config(
    page_title="Music Genre Classification",
    page_icon="🎵",
    layout="centered"
)

st.title("🎵 Music Genre Classification")
st.write("Upload a music file and let Machine Learning predict its genre.")

# Upload audio
uploaded_file = st.file_uploader(
    "Upload a music file",
    type=["wav", "mp3", "ogg"]
)

if uploaded_file is not None:

    st.audio(uploaded_file)

    if st.button("Predict Genre"):

        with st.spinner("Analyzing music..."):

            # Save uploaded file temporarily
            suffix = os.path.splitext(uploaded_file.name)[1]

            with tempfile.NamedTemporaryFile(
                delete=False, suffix=suffix
            ) as temp_file:

                temp_file.write(uploaded_file.getvalue())
                temp_path = temp_file.name

            try:
                # Extract audio features
                features = extract_features(temp_path)

                # Prepare input for prediction
                features = features.reshape(1, -1)

                # Predict genre
                prediction = model.predict(features)[0]

                st.success(f"Predicted Genre: {prediction.title()}")

                # Display probabilities if available
                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(features)[0]

                    st.subheader("Genre Confidence")

                    class_names = model.classes_

                    results = sorted(
                        zip(class_names, probabilities),
                        key=lambda x: x[1],
                        reverse=True
                    )

                    for genre, probability in results:
                        st.write(f"{genre.title()}: {probability * 100:.2f}%")
                        st.progress(float(probability))

            except Exception as e:
                st.error(f"Prediction failed: {e}")

            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
