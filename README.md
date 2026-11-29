<<<<<<< HEAD
# CyberShield AI — Streamlit starter

This starter has three independent models:
1. Image classifier: EfficientNet-B0 transfer learning
2. Email classifier: TF-IDF + Logistic Regression
3. URL classifier: lexical URL features + Random Forest

## 1. Create environment and install
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Put datasets in the expected format

### Email
`datasets/email/email.csv` with columns:
```csv
text,label
"Congratulations, claim your prize",spam
"Can we meet tomorrow at 10?",ham
```
Labels: `spam` and `ham`.

### Website URLs
`datasets/website/urls.csv` with columns:
```csv
url,label
"http://secure-login-example.test",phishing
"https://www.example.com",legitimate
```
Labels: `phishing` and `legitimate`. Do not visit suspicious URLs to collect data.

### Images
Use a dataset with class folders. Example:
```
datasets/images/
  train/
    FAKE/
    REAL/
  val/
    FAKE/
    REAL/
```
For CIFAKE, map its `FAKE` and `REAL` folders into this structure. Keep the original test set untouched for final evaluation.

## 3. Train each model
Run from the project root:
```bash
python email_detection/train_email.py
python website_detection/train_url.py
python image_detection/train_image.py
```
The first image-model run downloads pretrained EfficientNet weights and may need internet access. GPU is recommended.

## 4. Launch Streamlit
```bash
streamlit run app.py
```

## Important evaluation notes
- Keep a separate test set that is not used for training or model selection.
- Report precision, recall, F1-score, confusion matrix, and ROC-AUC where appropriate; accuracy alone can hide poor phishing/spam recall.
- Avoid data leakage: remove duplicates and split by source/domain where possible.
- URL lexical models do not inspect webpage content, redirects, certificates, or live reputation.
- Image models can fail on new image generators, compression, resizing, or screenshots. Treat outputs as risk indicators, not proof.
- Check each dataset's license and permitted use before redistribution or deployment.
=======
# CyberShield_AI
>>>>>>> bd218ec8e62b5d26b68e0e6e410794b44a74253d
