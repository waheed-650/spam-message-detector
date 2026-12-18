import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from trainedmodel import build_model, clean_text

# 1. Load Data
df = pd.read_csv("spam.csv", encoding="latin-1")

# If CSV has v1, v2 columns, fix names
if 'v1' in df.columns:
    df = df.rename(columns={'v1': 'label', 'v2': 'message'})
    df = df[['label', 'message']]

print("Original:", df.shape)
print(df['label'].value_counts())

# 2. Clean Data
df['message'] = df['message'].astype(str).apply(clean_text)
df = df.drop_duplicates()
print("After cleaning:", df.shape)

# 3. Split Data
X = df['message']
y = df['label'].map({"ham": 0, "spam": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("Train:", len(X_train), "Test:", len(X_test))

# 4. Build + Train
vectorizer, model = build_model()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model.fit(X_train_vec, y_train)

# 5. Check Accuracy
pred = model.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, pred))

# 6. Save Model Files
with open("spam_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("Saved: spam_model.pkl + vectorizer.pkl")