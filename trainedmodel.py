from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import string

def build_model():
    vectorizer = CountVectorizer()
    model = MultinomialNB()
    return vectorizer, model

def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

def predict_spam(model, vectorizer, message):
    message = clean_text(message)
    vec_message = vectorizer.transform([message])
    pred = model.predict(vec_message)[0]
    proba = model.predict_proba(vec_message)[0]
    return pred, proba