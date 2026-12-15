# PhishAware – AI Phishing Message Checker

**Community Service Project (CSP), Course Code 2514AM5001**
**Title:** AI-Based Phishing Message Detection and Cyber Safety Awareness for Local Communities
**Department:** Artificial Intelligence and Machine Learning, School of Computing,
Vel Tech Rangarajan Dr. Sagunthala R&D Institute of Science and Technology, Avadi, Chennai
**Domain:** Artificial Intelligence and Machine Learning – Cybersecurity · **Batch:** 37 · **Academic Year:** 2026–2027

| Name | VTU No. | Register No. |
|---|---|---|
| THARUN.S | VTU31115 | 25UEAM0060 |
| MITHISH.D | VTU30774 | 25UEAM0042 |

PhishAware is a simple Streamlit website. A user pastes a suspicious SMS or chat message, and a
**machine learning model (TF-IDF + Multinomial Naive Bayes)** trained on the public UCI SMS Spam
Collection decides whether it looks *Potentially Safe* or *Suspicious / Potential Phishing*. The site
also highlights risky words, explains the result, and teaches cyber safety (UPI scams, OTP fraud,
fake bank messages, fake jobs, lottery scams and impersonation).

---

## 1. Project structure

```
PhishAware_CSP_Website/
├── app.py                     Streamlit website (5 pages)
├── train_model.py             Trains, evaluates and saves the ML model
├── phish_utils.py             Shared code: text cleaning, warning-sign rules, prediction, highlighting
├── requirements.txt           Python packages
├── run_app.bat                One-click launcher for Windows
├── .streamlit/config.toml     Dark navy / cyan theme
├── data/
│   ├── SMSSpamCollection      UCI SMS Spam Collection (CC BY 4.0)
│   ├── DATASET_INFO.md        Source, licence and citation
│   └── ORIGINAL_README.txt    Readme shipped with the dataset
├── model/                     Created by train_model.py
│   ├── phish_model.joblib     Trained model used by the website
│   ├── metrics.json           All evaluation numbers
│   ├── classification_report.txt
│   ├── confusion_matrix.png, metrics_chart.png, roc_curve.png,
│   ├── reliability_diagram.png, class_distribution.png, top_spam_words.png
│   └── sample_test_results.csv  Output of tests/test_model.py
├── tests/
│   ├── sample_messages.csv    20 hand-written test messages (10 scam-style, 10 normal)
│   └── test_model.py          Functional test of the full prediction logic
├── survey/
│   ├── survey_questionnaire.md      Community survey and feedback questions
│   ├── survey_responses_template.csv Blank sheet for paper responses
│   └── analyze_survey.py            Makes charts from your REAL survey responses
└── screenshots/               Screenshots of the working website (used in the report)
```

## 2. Installation (Windows, macOS or Linux)

You need **Python 3.10 or newer** (tested with Python 3.14). Check with `python --version`.

Open a terminal **inside the `PhishAware_CSP_Website` folder**, then:

```bash
# 1. create and activate a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 2. install the packages
pip install -r requirements.txt
```

**Windows shortcut:** double-click `run_app.bat`. It does steps 1–4 automatically.

## 3. Train the model

The trained model is already included in `model/`. To rebuild it (recommended if you use a
different scikit-learn version), run:

```bash
python train_model.py
```

It takes about 20–70 seconds and prints the accuracy, precision, recall, F1-score, ROC-AUC and the
confusion matrix, then saves the model and charts to `model/`.

## 4. Run the website

```bash
streamlit run app.py
```

The browser opens at **http://localhost:8501**. To open it on a phone on the same Wi-Fi network,
use the "Network URL" that Streamlit prints (for demonstrations in the community).

## 5. Testing

| Test | How | Expected |
|---|---|---|
| Automated functional test | `python tests/test_model.py` | Prints a table for 20 messages; "Safety checks passed" at the end |
| Quick model check | `python phish_utils.py` | Prints `suspicious` for a fake KYC message |
| Suspicious message | Check page → Try an example → *Fake KYC message* → Check Message | Red "Suspicious / Potential Phishing" card, orange highlights |
| Safe message | Example → *Normal message* → Check Message | Green "Potentially Safe" card |
| Rules-based detection | Example → *OTP request* → Check Message | Suspicious, "Final result decided by: Safety rules" |
| Empty input | Clear → Check Message | "Please paste a message first." |
| Clear button | Click Clear | Text box and result are emptied |
| Navigation | Click every menu item and the "Check a Message Now" button | Correct page opens |
| Mobile layout | Open on a phone or a narrow browser window | Cards stack vertically and stay readable |
| HTML safety | Paste `<script>alert(1)</script> win prize` | Text is shown as plain text and no script runs |

## 6. How the machine learning model works

1. **Dataset:** UCI SMS Spam Collection: 5,574 English SMS (4,827 ham, 747 spam). After removing
   414 duplicates, 5,160 messages remain (4,518 ham, 642 spam).
2. **Pre-processing (`clean_text`)**: lower-case; links → `urltoken`; money amounts → `moneytoken`;
   phone numbers → `phonetoken`; other numbers → `numtoken`; punctuation removed.
3. **TF-IDF features:** each message becomes a vector of word and two-word-phrase (bigram) weights.
   A word gets a high weight if it is frequent in this message but rare in the whole dataset.
   Sub-linear TF scaling is used. Vocabulary: 40,689 terms.
4. **Multinomial Naive Bayes:** uses Bayes' theorem to compute
   P(spam | words) ∝ P(spam) × Π P(word | spam). Laplace/Lidstone smoothing α = 0.05.
5. **Model selection:** 80/20 stratified split (random_state = 42). The settings (n-gram range,
   min_df, α) were chosen with 5-fold cross-validated grid search on the training set only.
6. **Confidence score:** the website shows the model's spam probability. On the test set its
   Brier score is 0.0109 and its expected calibration error is 0.0075, which means the probabilities
   match observed spam rates closely. A sigmoid-calibrated version was tested and was **worse**
   (Brier 0.0170, recall 84%), so it was not used.
7. **Warning-sign rules:** 13 simple regular-expression rules flag OTP/PIN requests, KYC or
   account-block threats, short links, screen-sharing apps, electricity/courier/police threats,
   urgency, prizes, payment requests, fake jobs and similar signs. Final decision:
   *Suspicious* if the model probability ≥ 0.5, **or** a "critical" sign (a request to share or
   enter an OTP/PIN) is present, **or** a high-risk sign plus at least two signs in total.
   Otherwise *Potentially Safe*.
8. **Explanation:** words are highlighted in yellow when log P(word|spam) − log P(word|ham) ≥ 1.5
   in the Naive Bayes model, and in orange when they match a warning-sign rule.

### Results on the unseen test set (1,032 messages: 904 ham, 128 spam)

| Metric | Value |
|---|---|
| Accuracy | 98.55 % |
| Precision (spam) | 95.93 % |
| Recall (spam) | 92.19 % |
| F1-score (spam) | 0.9402 |
| ROC-AUC | 0.9919 |
| Confusion matrix | TN 899 · FP 5 · FN 10 · TP 118 |
| 5-fold CV accuracy (training set) | 98.84 % ± 0.46 |

The full website logic (model + rules) gives the same confusion matrix on this test set, so the
rules add **no extra false alarms** on the UCI data. On the 20 hand-written Indian-style test
messages, the model alone was correct for 16/20 and the full system for 19/20. These 20 messages
were written by the team and used while developing the rules, so they are a demonstration, not an
unbiased evaluation.

## 7. Limitations (please read)
- The dataset labels **spam vs. legitimate**, not confirmed phishing. The tool detects spam-like and
  phishing-like text; it does not confirm fraud and cannot detect every scam.
- The data is English SMS from around 2011 (mostly UK/Singapore). Tamil, Hindi and code-mixed
  messages, and new scam styles, may be misclassified.
- The website does **not** open or scan links; it only reads the text.
- A genuine bank alert can sometimes be flagged (see test T17).
- Messages are processed in memory and are not saved by the app.

## 8. Credits
Dataset: T. A. Almeida and J. M. Gómez Hidalgo, UCI Machine Learning Repository, CC BY 4.0.
Libraries: Streamlit, scikit-learn, pandas, NumPy, Matplotlib, joblib.
