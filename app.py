import streamlit as st
import joblib

# Load model and vectorizer
model = joblib.load("fake_news_svm_model.pkl")
vectorizer = joblib.load("fake_news_tfidf.pkl")

# Streamlit Page Settings
st.set_page_config(page_title="Fake News Detector", page_icon="📰")

# Title
st.title("📰 Fake News Detection App")
st.write("Enter a news article below and I will predict if it's FAKE or REAL.")

# Text input box
input_text = st.text_area("Paste the news content here:", height=300)

# Prediction Logic
if st.button("Predict"):
    if input_text.strip() == "":
        st.warning("⚠️ Please enter some text.")
    else:
        # Transform input
        transformed_text = vectorizer.transform([input_text])
        prediction = model.predict(transformed_text)[0]

        # Show result
        if prediction == 1:
            st.error("🚨 This news appears to be **FAKE**.")
        else:
            st.success("🟢 This news appears to be **REAL**.")
