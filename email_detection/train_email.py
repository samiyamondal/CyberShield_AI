from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

DATA = Path("datasets/email/email.csv")
OUT = Path("artifacts")
OUT.mkdir(exist_ok=True, parents=True)

df = pd.read_csv(DATA)
# Required CSV columns: text,label. Labels should be spam/ham or 1/0.
df = df.dropna(subset=["text", "label"])
X = df["text"].astype(str)
y = df["label"].astype(str).str.lower().replace({"1":"spam", "0":"ham", "0.0":"ham", "1.0":"spam"})
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1,2), max_features=50000)),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))
])
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))
joblib.dump(model, OUT / "email_model.joblib")
print("Saved artifacts/email_model.joblib")
