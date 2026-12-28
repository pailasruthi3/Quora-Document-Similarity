
import streamlit as st
import joblib
import numpy as np
import re
import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize

# Page configuration
st.set_page_config(
    page_title="Question Similarity Detector",
    page_icon="",
    layout="centered"
)

# Load models
@st.cache_resource
def load_models():
    classifier = joblib.load("models/duplicate_classifier.pkl")
    tfidf = joblib.load("models/tfidf_vectorizer.pkl")
    transformer = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )
    return classifier, tfidf, transformer

model, tfidf, transformer_model = load_models()


# Prediction function
def predict_questions(question1, question2):

    q1 = re.sub(r'[^a-z0-9\s]', '', question1.lower()).strip()
    q2 = re.sub(r'[^a-z0-9\s]', '', question2.lower()).strip()

    words1 = q1.split()
    words2 = q2.split()

    set1 = set(words1)
    set2 = set(words2)

    common = set1.intersection(set2)
    total = len(set1) + len(set2)

    common_ratio = 2 * len(common) / total if total else 0

    # TF-IDF similarity
    v1 = tfidf.transform([q1])
    v2 = tfidf.transform([q2])

    tfidf_sim = normalize(v1).multiply(normalize(v2)).sum()

    # Transformer similarity
    embeddings = transformer_model.encode(
        [question1, question2],
        convert_to_numpy=True
    )

    semantic_sim = np.dot(embeddings[0], embeddings[1]) / (
        np.linalg.norm(embeddings[0]) *
        np.linalg.norm(embeddings[1])
    )

    # Feature creation
    features = pd.DataFrame([{
        "q1_word_count": len(words1),
        "q2_word_count": len(words2),
        "common_word_count": len(common),
        "common_word_ratio": common_ratio,
        "word_count_difference": abs(len(words1) - len(words2)),
        "character_count_difference": abs(len(question1) - len(question2)),
        "first_word_same": int(bool(words1 and words2 and words1[0] == words2[0])),
        "last_word_same": int(bool(words1 and words2 and words1[-1] == words2[-1])),
        "tfidf_similarity": float(tfidf_sim),
        "semantic_similarity": float(semantic_sim)
    }])

    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1]

    return prediction, probability, tfidf_sim, semantic_sim


# Application UI
st.title("Document Similarity Detector")

st.write(
    "Compare two questions using Natural Language Processing "
    "and Transformer-based semantic similarity."
)

st.divider()

question1 = st.text_area(
    "Enter First Question",
    placeholder="Example: How can I improve my programming skills?"
)

question2 = st.text_area(
    "Enter Second Question",
    placeholder="Example: How do I become better at coding?"
)

if st.button("Check Similarity", use_container_width=True):

    if not question1.strip() or not question2.strip():
        st.warning("Please enter both questions.")

    else:
        with st.spinner("Analyzing questions..."):

            prediction, probability, tfidf_sim, semantic_sim = (
                predict_questions(question1, question2)
            )

        st.divider()

        if prediction == 1:
            st.success("Result: Duplicate Questions")
        else:
            st.info("Result: Not Duplicate Questions")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Duplicate Probability",
                f"{probability * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Semantic Similarity",
                f"{semantic_sim * 100:.2f}%"
            )

        st.metric(
            "TF-IDF Similarity",
            f"{float(tfidf_sim) * 100:.2f}%"
        )

st.divider()

st.caption(
    "Built using Python, NLP, TF-IDF, Sentence Transformers "
    "and Logistic Regression."
)
