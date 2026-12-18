# Spam Message Detector

My First ML Project - Classify SMS as Spam or Not Spam.

## How it works
1. Clean text (lowercase + remove punctuation)
2. CountVectorizer converts text to numbers
3. Multinomial Naive Bayes predicts Spam / Ham
4. Accuracy: 98.3%

## Run Locally
python train.py
streamlit run app.py

## Files
- trainedmodel.py - Model definition
- train.py - Training script
- app.py - Streamlit App
- spam_model.pkl - Trained model
- vectorizer.pkl - Trained vectorizer
- spam.csv - Dataset