import streamlit as st
import joblib
import os

# =========================
# Load model & vectorizer
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
vectorizer = joblib.load(os.path.join(BASE_DIR, "vectorize.pkl"))

# =========================
# Page config
# =========================
st.set_page_config(page_title="Spam Classifier", layout="centered")

st.title("📩 Spam Message Classifier")
st.write("Enter a message to check whether it is **Spam** or **Not Spam**")

# =========================
# User Input
# =========================
message = st.text_area("Enter your message here")

# =========================
# Prediction
# =========================
if st.button("Predict"):
    if message.strip() == "":
        st.warning("Please enter a message.")
    else:
        transformed_text = vectorizer.transform([message])
        prediction = model.predict(transformed_text)

        if prediction[0] == 1:
            st.error("🚨 This message is **SPAM**")
        else:
            st.success("✅ This message is **NOT SPAM**")