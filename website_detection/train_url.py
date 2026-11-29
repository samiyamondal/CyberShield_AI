from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from urllib.parse import urlparse
import re

DATA = Path("datasets/website/urls.csv")
OUT = Path("artifacts")
OUT.mkdir(exist_ok=True, parents=True)

def features(raw):
    value = str(raw).strip()
    if not re.match(r"^https?://", value, re.I):
        value = "http://" + value
    p = urlparse(value)
    host = p.netloc.lower().split("@")[-1].split(":")[0]
    full = value.lower()
    return {
        "url_length": len(value), "hostname_length": len(host), "path_length": len(p.path),
        "count_dots": full.count("."), "count_hyphens": full.count("-"),
        "count_at": full.count("@"), "count_question": full.count("?"),
        "count_equal": full.count("="), "count_percent": full.count("%"),
        "count_digits": sum(c.isdigit() for c in full),
        "count_subdomains": max(host.count(".")-1, 0),
        "has_ip": int(bool(re.fullmatch(r"(?:\d{1,3}\.){3}\d{1,3}", host))),
        "https": int(p.scheme == "https"),
        "suspicious_words": sum(w in full for w in ["login","verify","update","secure","account","bank","password"])
    }

df = pd.read_csv(DATA)
# Required CSV columns: url,label. Label values: phishing/legitimate (or 1/0).
df = df.dropna(subset=["url", "label"])
X = pd.DataFrame([features(u) for u in df["url"]])
y = df["label"].astype(str).str.lower().replace({
    "1":"phishing", "1.0":"phishing", "-1":"phishing",
    "0":"legitimate", "0.0":"legitimate", "-1.0":"phishing"
})
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model = make_pipeline(
    SimpleImputer(strategy="median"),
    RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1)
)
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))
joblib.dump(model, OUT / "url_model.joblib")
print("Saved artifacts/url_model.joblib")
