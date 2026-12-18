# Spam Message Detector

My First ML Project - Classify SMS as Spam or Not Spam.

Accuracy: **98.3%**

## How It Works
1. Clean text (lowercase + remove punctuation)
2. CountVectorizer converts text to numbers
3. Multinomial Naive Bayes predicts Spam / Ham
4. Trained on SMS Spam Collection Dataset (5,572 messages)

## How to Run From GitHub

### 1. Download Project
Click green **Code** button > **Download ZIP**, then Extract it.

OR use Git:

    git clone https://github.com/waheedhanfy-sudo/spam-message-detector.git
    cd spam-message-detector

### 2. Open in VS Code
Open the downloaded folder in VS Code.

### 3. Install Libraries
Open Terminal in VS Code and run:

    pip install -r requirements.txt

### 4. Run App

    streamlit run app.py

Browser will open automatically. Type a message and click Check Message.

### 5. Optional - Train Model Again

    python train.py
    streamlit run app.py

## Files
- trainedmodel.py - Model definition
- train.py - Training script
- app.py - Streamlit App
- spam_model.pkl - Trained model
- vectorizer.pkl - Trained vectorizer
- spam.csv - Dataset
- requirements.txt - Libraries list

## Tech Stack
Python, Pandas, Scikit-learn, Streamlit