# ============================================
# PROJECT: Spam classification using Naive Bayes
# ============================================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ---------- STEP 1: Load data ----------
df = pd.read_csv('data/SMSSpamCollection', sep='\t', header=None, names=['label', 'message'])
print("Total messages:", len(df))
print(df['label'].value_counts())
print()

# ---------- STEP 2: Divide BEFORE vectorizing ----------
X = df['message']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Training:", len(X_train), "| Test:", len(X_test))
print()

# ---------- STEP 3: Vectorize using TF-IDF ----------
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)   # fit SOLO en train
X_test_vec  = vectorizer.transform(X_test)        # transform en test
print("Words in the vocabulary:", len(vectorizer.vocabulary_))
print()

# ---------- STEP 4: Train Naive Bayes ----------
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# ---------- STEP 5: Evaluate ----------
y_pred = model.predict(X_test_vec)

print("=== ACCURACY ===")
print(accuracy_score(y_test, y_pred))
print()
print("=== CONFUSION MATRIX ===")
print(confusion_matrix(y_test, y_pred))
print()
print("=== CLASSIFICATION REPORT ===")
print(classification_report(y_test, y_pred))

# ---------- STEP 6: Test with new messages ----------
print("=== TEST WITH NEW MESSAGES ===")
new_messages = [
    "Congratulations! You won a free iPhone. Click here to claim your prize.",
    "Hey, are we still meeting for lunch tomorrow?",
    "URGENT: Your account has been suspended. Verify your details now.",
    "Ok, I'll call you when I get home."
]
predictions = model.predict(vectorizer.transform(new_messages))

for msg, pred in zip(new_messages, predictions):
    print(f"[{pred.upper()}] {msg}")