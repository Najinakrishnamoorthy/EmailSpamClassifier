import pandas as pd
import numpy as np
import pickle
import re
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import nltk
from nltk.corpus import stopwords
nltk.download('stopwords', quiet=True)

import os
os.makedirs("screenshots", exist_ok=True)
print("Loading dataset...")
df = pd.read_csv("dataset.csv", encoding="latin-1")[["v1", "v2"]]
df.columns = ["label", "text"]
df["label_num"] = df["label"].map({"ham": 0, "spam": 1})
print(f"  Total samples: {len(df)}  |  Spam: {df.label_num.sum()}  |  Ham: {(df.label_num==0).sum()}")

stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()                                    # lowercase
    text = re.sub(r"[^a-z\s]", "", text)                  # remove punctuation/numbers
    tokens = text.split()                                  # tokenize
    tokens = [w for w in tokens if w not in stop_words]   # remove stopwords
    return " ".join(tokens)

print("Cleaning text...")
df["clean"] = df["text"].apply(clean_text)

print("Vectorizing with TF-IDF...")
vectorizer = TfidfVectorizer(max_features=3000)
X = vectorizer.fit_transform(df["clean"])
y = df["label_num"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "Naive Bayes":         MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVM":                 LinearSVC()
}

results = {}
print("\n── Model Accuracies ─────────────────────────────")
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc   = accuracy_score(y_test, preds)
    results[name] = {"model": model, "accuracy": acc, "preds": preds}
    print(f"  {name:<25} Accuracy: {acc*100:.2f}%")

best_name = max(results, key=lambda n: results[n]["accuracy"])
best_model = results[best_name]["model"]
print(f"\n  Best model: {best_name}  ({results[best_name]['accuracy']*100:.2f}%)")

pickle.dump(best_model, open("model.pkl", "wb"))
pickle.dump(vectorizer,  open("vectorizer.pkl", "wb"))
print("  Saved model.pkl and vectorizer.pkl")

cm = confusion_matrix(y_test, results[best_name]["preds"])
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"])
plt.title(f"Confusion Matrix – {best_name}")
plt.ylabel("Actual"); plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("screenshots/confusion_matrix.png", dpi=120)
plt.close()
print("  Saved screenshots/confusion_matrix.png")

names = list(results.keys())
accs  = [results[n]["accuracy"] * 100 for n in names]
colors = ["#4C72B0", "#55A868", "#C44E52"]
plt.figure(figsize=(7, 4))
bars = plt.bar(names, accs, color=colors, width=0.5, edgecolor="white")
for bar, acc in zip(bars, accs):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() - 2,
             f"{acc:.2f}%", ha="center", va="top", color="white", fontweight="bold")
plt.ylim(90, 100); plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy (%)"); plt.tight_layout()
plt.savefig("screenshots/accuracy_comparison.png", dpi=120)
plt.close()
print("  Saved screenshots/accuracy_comparison.png")

spam_text = " ".join(df[df.label_num == 1]["clean"])
word_freq  = pd.Series(spam_text.split()).value_counts().head(15)
plt.figure(figsize=(8, 5))
word_freq.plot(kind="barh", color="#C44E52")
plt.title("Top 15 Spam-Indicating Keywords")
plt.xlabel("Frequency"); plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("screenshots/spam_keywords.png", dpi=120)
plt.close()
print("  Saved screenshots/spam_keywords.png")

print("\n✅ Training complete! Run: python app.py")
