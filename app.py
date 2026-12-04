import streamlit as st
import pandas as pd
import joblib
import re
import numpy as np
from pypdf import PdfReader

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="AI Document Risk Classifier",
    page_icon="🛡️",
    layout="wide"
)

# ---------------- LOAD TRAINED MODEL ----------------

@st.cache_resource
def load_model():
    return joblib.load("document_risk_model.pkl")

project_data = load_model()
model = project_data["model"]
tfidf = project_data["tfidf"]

# ---------------- TEXT CLEANING ----------------

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# ---------------- EXTRACT DOCUMENT TEXT ----------------

def extract_text(uploaded_file):
    if uploaded_file.name.lower().endswith(".txt"):
        return uploaded_file.getvalue().decode("utf-8", errors="ignore")

    if uploaded_file.name.lower().endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    return ""

# ---------------- DOCUMENT ANALYSIS ----------------

def analyze_document(document):
    cleaned = clean_text(document)
    vector = tfidf.transform([cleaned])

    prediction = model.predict(vector)[0]
    probabilities = model.predict_proba(vector)[0]
    confidence = float(max(probabilities) * 100)

    feature_names = np.array(tfidf.get_feature_names_out())
    class_index = list(model.classes_).index(prediction)
    vector_values = vector.toarray()[0]

    contributions = (
        vector_values * model.feature_log_prob_[class_index]
    )
    top_indices = np.argsort(contributions)[::-1]

    important_words = [
        feature_names[i]
        for i in top_indices
        if vector_values[i] > 0
    ][:5]

    # High-risk and low-confidence predictions are flagged.
    human_review = confidence < 70 or prediction == "High"

    return {
        "risk": prediction,
        "confidence": round(confidence, 2),
        "important_words": important_words,
        "human_review": human_review
    }

# ---------------- SESSION STATE ----------------

if "results" not in st.session_state:
    st.session_state.results = []

# ---------------- MAIN WEBSITE ----------------

st.title("🛡️ AI Document Risk & Compliance Classifier")

st.write(
    "An AI-based system that classifies business documents into "
    "risk categories and identifies documents that may require "
    "manual review."
)

st.divider()

# ---------------- SIDEBAR ----------------

st.sidebar.title("About the Project")
st.sidebar.write(
    "This system uses Machine Learning and TF-IDF to classify "
    "business documents."
)
st.sidebar.info(
    "High-risk and low-confidence predictions are flagged "
    "for human review."
)

# ---------------- DOCUMENT UPLOAD ----------------

st.subheader("📄 Upload Your Document")

uploaded_file = st.file_uploader(
    "Choose a PDF or TXT document",
    type=["pdf", "txt"]
)

if uploaded_file is not None:
    if st.button("Analyze Document", type="primary"):
        try:
            document_text = extract_text(uploaded_file)

            if not document_text.strip():
                st.error("No readable text found in this document.")
            else:
                result = analyze_document(document_text)

                st.success("Document analysis completed!")

                st.session_state.results.append({
                    "Document": uploaded_file.name,
                    "Risk Level": result["risk"],
                    "Confidence": result["confidence"],
                    "Important Words": ", ".join(result["important_words"]),
                    "Manual Review": (
                        "Required" if result["human_review"] else "Not flagged"
                    )
                })

                st.subheader("📊 Analysis Results")

                col1, col2, col3 = st.columns(3)
                col1.metric("Predicted Risk", result["risk"])
                col2.metric("Confidence", f'{result["confidence"]}%')
                col3.metric(
                    "Manual Review",
                    "Required" if result["human_review"] else "Not flagged"
                )

                st.write("### Important Words")
                if result["important_words"]:
                    st.write(", ".join(result["important_words"]))
                else:
                    st.write("No matching terms found.")

                if result["human_review"]:
                    st.warning("⚠️ Human review is required.")
                else:
                    st.success("No automatic review flag was triggered.")

                st.info(
                    "AI predictions are preliminary indicators, not legal "
                    "or compliance decisions. Human verification is recommended."
                )

        except Exception as error:
            st.error(f"Error analyzing document: {error}")

# ---------------- DOCUMENT DASHBOARD ----------------

st.divider()
st.subheader("📋 Document Risk Dashboard")

if st.session_state.results:
    results_df = pd.DataFrame(st.session_state.results)

    total = len(results_df)
    flagged = int((results_df["Manual Review"] == "Required").sum())
    not_flagged = total - flagged

    col1, col2, col3 = st.columns(3)
    col1.metric("Documents Analyzed", total)
    col2.metric("Documents Flagged", flagged)
    col3.metric("Not Flagged", not_flagged)

    st.write("### All Analyzed Documents")
    st.dataframe(results_df, use_container_width=True)

    st.write("### Documents Requiring Manual Review")
    flagged_df = results_df[
        results_df["Manual Review"] == "Required"
    ]

    if not flagged_df.empty:
        st.dataframe(flagged_df, use_container_width=True)
    else:
        st.success("No documents are currently flagged.")

    csv_data = results_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download Analysis Report",
        data=csv_data,
        file_name="document_risk_report.csv",
        mime="text/csv"
    )
else:
    st.info("Upload a document to begin your analysis.")

st.divider()
st.caption(
    "AI Document Risk & Compliance Classifier | InternsForge AI Project"
)
