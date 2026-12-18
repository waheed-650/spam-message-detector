import streamlit as st
import pickle
from trainedmodel import predict_spam

# Load trained files
with open("spam_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

st.title("Spam Message Detector")
st.write("Type a message and check if it is Spam or Not Spam.")

message = st.text_area(
    "Enter your message here:",
    "Congratulations! You won a free iPhone. Click here to claim your prize now."
)

if st.button("Check Message"):
    if message.strip() == "":
        st.warning("Please type a message first.")
    else:
        pred, proba = predict_spam(model, vectorizer, message)

        if pred == 1:
            st.error(f"SPAM - Confidence: {proba[1]*100:.1f}%")
        else:
            st.success(f"NOT SPAM - Confidence: {proba[0]*100:.1f}%")

st.markdown("---")
st.caption("Model: Multinomial Naive Bayes + CountVectorizer | Accuracy: 98.3%")