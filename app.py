import streamlit as st
import joblib
import pandas as pd
from PIL import Image
from pathlib import Path
import torch
from torchvision import models, transforms
import torch.nn as nn
import re
from urllib.parse import urlparse

st.set_page_config(page_title="CyberShield AI", page_icon="🛡️", layout="wide")
st.title("🛡️ CyberShield AI")
st.caption("AI-powered screening for synthetic images, spam emails, and phishing URLs")
ART = Path("artifacts")

@st.cache_resource
def load_email():
    return joblib.load(ART / "email_model.joblib")

@st.cache_resource
def load_url():
    return joblib.load(ART / "url_model.joblib")

@st.cache_resource
def load_image_model():
    path = ART / "image_model.pth"
    if not path.exists():
        return None
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model

def url_features(raw_url):
    value = raw_url.strip()
    if not re.match(r"^https?://", value, re.I):
        value = "http://" + value
    p = urlparse(value)
    host = p.netloc.lower().split("@")[-1].split(":")[0]
    path = p.path or ""
    full = value.lower()
    try:
        import socket
        ip_like = bool(re.fullmatch(r"(?:\d{1,3}\.){3}\d{1,3}", host))
    except Exception:
        ip_like = False
    return pd.DataFrame([{
        "url_length": len(value),
        "hostname_length": len(host),
        "path_length": len(path),
        "count_dots": full.count("."),
        "count_hyphens": full.count("-"),
        "count_at": full.count("@"),
        "count_question": full.count("?"),
        "count_equal": full.count("="),
        "count_percent": full.count("%"),
        "count_digits": sum(c.isdigit() for c in full),
        "count_subdomains": max(host.count(".") - 1, 0),
        "has_ip": int(ip_like),
        "https": int(p.scheme == "https"),
        "suspicious_words": sum(w in full for w in ["login", "verify", "update", "secure", "account", "bank", "password"]),
    }])

tab1, tab2, tab3 = st.tabs(["🖼️ AI Image", "✉️ Spam Email", "🌐 Phishing Website"])

with tab1:
    st.subheader("AI-generated image screening")
    img_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "webp"], key="img")
    if img_file:
        image = Image.open(img_file).convert("RGB")
        st.image(image, width=320)
        model = load_image_model()
        if model is None:
            st.warning("Image model is not trained yet. Run: python image_detection/train_image.py")
        elif st.button("Analyze image"):
            tfm = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(),
                transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
            with torch.no_grad():
                probs = torch.softmax(model(tfm(image).unsqueeze(0)), dim=1)[0]
            labels = ["AI-generated / fake", "Real"]
            idx = int(torch.argmax(probs))
            st.metric("Prediction", labels[idx], f"{probs[idx].item()*100:.1f}% model confidence")

with tab2:
    st.subheader("Spam email screening")
    email = st.text_area("Paste the email subject and body", height=180)
    if st.button("Check email"):
        if not email.strip():
            st.info("Enter email text first.")
        else:
            try:
                model = load_email()
                pred = model.predict([email])[0]
                score = max(model.predict_proba([email])[0])
                st.metric("Prediction", str(pred).upper(), f"{score*100:.1f}% model confidence")
            except FileNotFoundError:
                st.error("Email model missing. Run: python email_detection/train_email.py")

with tab3:
    st.subheader("Phishing URL screening")
    url = st.text_input("Enter a website URL", placeholder="https://example.com")
    if st.button("Check website"):
        if not url.strip():
            st.info("Enter a URL first.")
        else:
            try:
                model = load_url()
                features = url_features(url)
                pred = model.predict(features)[0]
                score = max(model.predict_proba(features)[0])
                st.metric("Prediction", str(pred).upper(), f"{score*100:.1f}% model confidence")
                st.caption("This checks URL patterns only; it does not safely browse or inspect the website.")
            except FileNotFoundError:
                st.error("URL model missing. Run: python website_detection/train_url.py")

st.divider()
st.caption("Educational screening tool only. Predictions can be wrong; do not treat them as proof of authenticity or safety.")
