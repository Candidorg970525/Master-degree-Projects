# ============================================
# PROJECT: Spam classification (Naive Bayes vs Logistic Regression vs Random Forest)
# ============================================

import pandas as pd
import numpy as np
import time
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score, recall_score, confusion_matrix

# NEW IMPORTS FOR STATISTICAL ANALYSIS
from sklearn.model_selection import cross_val_score
from scipy.stats import friedmanchisquare
import matplotlib.pyplot as plt
import seaborn as sns

# ---------- STEP 1: Load data ----------
df = pd.read_csv('Machine-Learning/Data/SMSSpamCollection', sep='\t', header=None, names=['label', 'message'])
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
vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)
print("Words in the vocabulary:", len(vectorizer.vocabulary_))
print()

# ---------- STEP 4: Train 3 models ----------
print("--- TRAINING MODELS ---")
start_time = time.time()

# Model 1: Naive Bayes
model_nb = MultinomialNB()
model_nb.fit(X_train_vec, y_train)
y_pred_nb = model_nb.predict(X_test_vec)

# Model 2: Logistic Regression
model_lr = LogisticRegression(max_iter=1000)
model_lr.fit(X_train_vec, y_train)
y_pred_lr = model_lr.predict(X_test_vec)

# Model 3: Random Forest
model_rf = RandomForestClassifier(random_state=42, n_estimators=100)
model_rf.fit(X_train_vec, y_train)
y_pred_rf = model_rf.predict(X_test_vec)

print(f"Training completed in {time.time() - start_time:.2f} seconds.\n")

# ---------- STEP 5: Evaluate and Compare ----------
print("\n" + "="*60)
print("       DETAILED EVALUATION PER MODEL")
print("="*60)

# --- 1. Naive Bayes ---
print("\n[1] NAIVE BAYES")
print("-" * 20)
print("Accuracy:", round(accuracy_score(y_test, y_pred_nb) * 100, 2), "%")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_nb))
print("Classification Report:")
print(classification_report(y_test, y_pred_nb))

# --- 2. Logistic Regression ---
print("\n[2] LOGISTIC REGRESSION")
print("-" * 20)
print("Accuracy:", round(accuracy_score(y_test, y_pred_lr) * 100, 2), "%")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_lr))
print("Classification Report:")
print(classification_report(y_test, y_pred_lr))

# --- 3. Random Forest ---
print("\n[3] RANDOM FOREST")
print("-" * 20)
print("Accuracy:", round(accuracy_score(y_test, y_pred_rf) * 100, 2), "%")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf))
print("Classification Report:")
print(classification_report(y_test, y_pred_rf))

# --- COMPARATIVE SUMMARY ---
print("\n" + "="*60)
print("           COMPARATIVE SUMMARY")
print("="*60)
acc_nb = accuracy_score(y_test, y_pred_nb)
acc_lr = accuracy_score(y_test, y_pred_lr)
acc_rf = accuracy_score(y_test, y_pred_rf)

print(f"Naive Bayes      -> Accuracy: {acc_nb*100:.2f}%")
print(f"Logistic Reg.    -> Accuracy: {acc_lr*100:.2f}%")
print(f"Random Forest    -> Accuracy: {acc_rf*100:.2f}%")
print("="*60 + "\n")

# ---------- STEP 6: Test with new messages ----------
print("=== TEST WITH NEW MESSAGES ===")
new_messages = [
    "Congratulations! You won a free iPhone. Click here to claim your prize.",
    "Hey, are we still meeting for lunch tomorrow?",
    "URGENT: Your account has been suspended. Verify your details now.",
    "Ok, I'll call you when I get home."
]

new_messages_vec = vectorizer.transform(new_messages)

pred_nb = model_nb.predict(new_messages_vec)
pred_lr = model_lr.predict(new_messages_vec)
pred_rf = model_rf.predict(new_messages_vec)

# Print table in terminal
print(f"{'MESSAGE':<40} | {'NAIVE BAYES':<12} | {'LOGISTIC REG.':<12} | {'RANDOM FOREST':<12}")
print("-" * 85)
for msg, p_nb, p_lr, p_rf in zip(new_messages, pred_nb, pred_lr, pred_rf):
    msg_short = (msg[:37] + '...') if len(msg) > 40 else msg
    print(f"{msg_short:<40} | {p_nb.upper():<12} | {p_lr.upper():<12} | {p_rf.upper():<12}")

# ---------- STEP 7: Generate Text Report ----------
print("\nGenerating report file...")

# Create folder inside Machine-Learning if it doesn't exist
os.makedirs("Machine-Learning/ModelsReport", exist_ok=True)

# Logic to find the next available number (01, 02, 03...)
counter = 1
while True:
    # Format number with two digits (e.g., 01, 02)
    file_name = f"Models_Report{counter:02d}.txt"
    file_path = os.path.join("Machine-Learning", "ModelsReport", file_name)
    
    # If file does NOT exist, use it and break loop
    if not os.path.exists(file_path):
        break
    # If it exists, add 1 to counter and try again
    counter += 1

print(f"Generating: {file_name}...")

with open(file_path, "w", encoding="utf-8") as f:
    f.write("==================================================\n")
    f.write("       SPAM CLASSIFICATION - MODEL REPORT\n")
    f.write(f"       Version: {counter:02d}\n")
    f.write("==================================================\n\n")
    
    f.write(f"Total messages: {len(df)}\n")
    f.write(f"Training size: {len(X_train)}\n")
    f.write(f"Test size: {len(X_test)}\n")
    f.write(f"Vocabulary size (TF-IDF): {len(vectorizer.vocabulary_)}\n\n")

    # --- 1. Naive Bayes ---
    f.write("--------------------------------------------------\n")
    f.write("[1] NAIVE BAYES\n")
    f.write("--------------------------------------------------\n")
    f.write(f"Accuracy: {accuracy_score(y_test, y_pred_nb) * 100:.2f}%\n")
    f.write("Confusion Matrix:\n")
    f.write(np.array2string(confusion_matrix(y_test, y_pred_nb)) + "\n")
    f.write("Classification Report:\n")
    f.write(classification_report(y_test, y_pred_nb) + "\n\n")

    # --- 2. Logistic Regression ---
    f.write("--------------------------------------------------\n")
    f.write("[2] LOGISTIC REGRESSION\n")
    f.write("--------------------------------------------------\n")
    f.write(f"Accuracy: {accuracy_score(y_test, y_pred_lr) * 100:.2f}%\n")
    f.write("Confusion Matrix:\n")
    f.write(np.array2string(confusion_matrix(y_test, y_pred_lr)) + "\n")
    f.write("Classification Report:\n")
    f.write(classification_report(y_test, y_pred_lr) + "\n\n")

    # --- 3. Random Forest ---
    f.write("--------------------------------------------------\n")
    f.write("[3] RANDOM FOREST\n")
    f.write("--------------------------------------------------\n")
    f.write(f"Accuracy: {accuracy_score(y_test, y_pred_rf) * 100:.2f}%\n")
    f.write("Confusion Matrix:\n")
    f.write(np.array2string(confusion_matrix(y_test, y_pred_rf)) + "\n")
    f.write("Classification Report:\n")
    f.write(classification_report(y_test, y_pred_rf) + "\n\n")

    # --- 4. Test with new messages ---
    f.write("--------------------------------------------------\n")
    f.write("[4] TEST WITH NEW MESSAGES\n")
    f.write("--------------------------------------------------\n")
    f.write(f"{'MESSAGE':<40} | {'NAIVE BAYES':<12} | {'LOGISTIC REG.':<12} | {'RANDOM FOREST':<12}\n")
    f.write("-" * 85 + "\n")
    for msg, p_nb, p_lr, p_rf in zip(new_messages, pred_nb, pred_lr, pred_rf):
        msg_short = (msg[:37] + '...') if len(msg) > 40 else msg
        f.write(f"{msg_short:<40} | {p_nb.upper():<12} | {p_lr.upper():<12} | {p_rf.upper():<12}\n")

print(f"Report successfully generated at: {file_name}!")

# ==========================================
# STEP 8: INFERENTIAL STATISTICAL ANALYSIS
# ==========================================
print("\n" + "="*60)
print("       INFERENTIAL STATISTICAL ANALYSIS")
print("="*60)

print("\n--- 1. CROSS-VALIDATION (5-FOLD) ---")
# We use the training set for validation
cv_nb = cross_val_score(model_nb, X_train_vec, y_train, cv=5, scoring='accuracy')
cv_lr = cross_val_score(model_lr, X_train_vec, y_train, cv=5, scoring='accuracy')
cv_rf = cross_val_score(model_rf, X_train_vec, y_train, cv=5, scoring='accuracy')

print(f"Naive Bayes CV Accuracy: {cv_nb.mean():.4f} (+/- {cv_nb.std():.4f})")
print(f"Logistic Reg. CV Accuracy: {cv_lr.mean():.4f} (+/- {cv_lr.std():.4f})")
print(f"Random Forest CV Accuracy: {cv_rf.mean():.4f} (+/- {cv_rf.std():.4f})")

print("\n--- 2. FRIEDMAN TEST (STATISTICAL COMPARISON) ---")
stat, p_value = friedmanchisquare(cv_nb, cv_lr, cv_rf)
print(f"Friedman Statistic: {stat:.4f}")
print(f"P-value: {p_value:.4f}")

if p_value < 0.05:
    print("Statistical Conclusion: Since p < 0.05, we REJECT the Null Hypothesis.")
    print("There are significant differences between the models' performance.")
else:
    print("Statistical Conclusion: Since p >= 0.05, we FAIL TO REJECT the Null Hypothesis.")
    print("There is not enough evidence of differences between the models.")

print("\n--- 3. BOXPLOT GENERATION ---")
plt.figure(figsize=(10, 6))
sns.boxplot(data=[cv_nb, cv_lr, cv_rf], palette="Set2")
plt.xticks([0, 1, 2], ['Naive Bayes', 'Logistic Regression', 'Random Forest'])
plt.title('Accuracy Distribution in Cross-Validation (5-Fold)', fontsize=14)
plt.ylabel('Accuracy', fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Save the image automatically to the project folder
os.makedirs("Machine-Learning/Plots", exist_ok=True)
plt.savefig('Machine-Learning/Plots/boxplot_cross_validation.png', dpi=300, bbox_inches='tight')
print("Plot saved at: Machine-Learning/Plots/boxplot_cross_validation.png")
plt.show() # Display plot on screen

print("\nStatistical analysis and report successfully completed!")