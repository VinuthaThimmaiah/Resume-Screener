# train.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib
import re

# ---- 1. Load dataset ----
df = pd.read_csv("resume_dataset.csv")
print("Dataset loaded:", df.shape)
print(df['Category'].value_counts())

# ---- 2. Clean text ----
def clean_text(text):
    text = re.sub(r'http\S+', '', text)        # remove URLs
    text = re.sub(r'[^a-zA-Z\s]', '', text)   # remove special chars
    text = text.lower().strip()
    return text

df['cleaned'] = df['Resume'].apply(clean_text)

# ---- 3. Split data ----
X = df['cleaned']
y = df['Category']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---- 4. TF-IDF Vectorizer ----
vectorizer = TfidfVectorizer(max_features=1500, stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)

# ---- 5. Train model ----
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# ---- 6. Evaluate ----
y_pred = model.predict(X_test_vec)
print("\nAccuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ---- 7. Save model + vectorizer ----
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
print("\nmodel.pkl and vectorizer.pkl saved!")
