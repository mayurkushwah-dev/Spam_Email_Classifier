import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix


# 1. LOAD DATASET
df = pd.read_csv("spam.csv", encoding='latin-1')

df = df[['v1', 'v2']]
df.columns = ['label', 'text']

df['label'] = df['label'].map({'ham': 0, 'spam': 1})


# 2. SPLIT DATA
X = df['text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# 3. TEXT VECTORIZATION
vectorizer = CountVectorizer()

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 4. SPAM VS HAM BAR CHART
label_counts = df['label'].value_counts()

plt.bar(['Ham (0)', 'Spam (1)'], label_counts)

plt.title("Spam vs Ham Message Count")
plt.xlabel("Category")
plt.ylabel("Number of Messages")

plt.savefig("graphs/spam_vs_ham.png")
plt.show()


# 5. MODEL TRAINING
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# 6. PREDICTION + ACCURACY
y_pred = model.predict(X_test_vec)

print("\n===== MODEL PERFORMANCE =====")
print("Accuracy:", accuracy_score(y_test, y_pred))


# 7. CONFUSION MATRIX
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# 8. CUSTOM INPUT TESTING
print("\n===== SPAM CHECKER READY =====")

while True:
    msg = input("\nEnter message (or type 'exit'): ")

    if msg.lower() == "exit":
        print("Exiting...")
        break

    msg_vec = vectorizer.transform([msg])
    result = model.predict(msg_vec)

    if result[0] == 1:
        print("🚨 SPAM")
    else:
        print("✅ NOT SPAM")

import joblib

joblib.dump(model, "models/spam_model.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")