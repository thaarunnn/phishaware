"""
train_model.py
--------------
Trains the spam / phishing-style message classifier used by the website.

Pipeline:  raw SMS  ->  clean_text()  ->  TF-IDF features  ->  Multinomial Naive Bayes

Steps
  1. Load the UCI SMS Spam Collection (data/SMSSpamCollection)
  2. Remove duplicate messages and empty rows
  3. Split 80 % training / 20 % testing (stratified, random_state = 42)
  4. Choose the best TF-IDF + Naive Bayes settings with 5-fold GridSearchCV
  5. Check how reliable the model's probabilities are (Brier score and
     expected calibration error) and compare with a sigmoid-calibrated
     version - the better of the two is kept for the website
  6. Evaluate on the unseen test set (accuracy, precision, recall, F1,
     ROC-AUC, confusion matrix)
  7. Save the model and all evaluation outputs into the  model/  folder

Run:   python train_model.py
"""

import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # draw charts without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from phish_utils import clean_text

BASE = Path(__file__).resolve().parent
DATA_FILE = BASE / "data" / "SMSSpamCollection"
MODEL_DIR = BASE / "model"
RANDOM_STATE = 42


# ---------------------------------------------------------------- 1. load
def load_dataset() -> pd.DataFrame:
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_FILE}.\n"
            "Download it from https://archive.ics.uci.edu/dataset/228/sms+spam+collection\n"
            "and place the file 'SMSSpamCollection' inside the data/ folder."
        )
    df = pd.read_csv(
        DATA_FILE, sep="\t", header=None, names=["label", "message"],
        quoting=3, encoding="latin-1",   # quoting=3 -> treat quotes as normal text
    )
    return df


def expected_calibration_error(y_true, prob, n_bins=10):
    """Average gap between predicted probability and observed spam rate."""
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(prob, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(prob[mask].mean() - y_true[mask].mean())
    return float(ece)


def reliability_table(y_true, prob):
    """How often messages in each confidence band really were spam."""
    bands = [(0.0, 0.1), (0.1, 0.35), (0.35, 0.65), (0.65, 0.9), (0.9, 1.0001)]
    rows = []
    for lo, hi in bands:
        mask = (prob >= lo) & (prob < hi)
        rows.append({
            "band": f"{lo:.2f}-{min(hi, 1):.2f}",
            "messages": int(mask.sum()),
            "mean_predicted_spam_prob": float(prob[mask].mean()) if mask.any() else None,
            "actual_spam_rate": float(y_true[mask].mean()) if mask.any() else None,
        })
    return rows


def main():
    t0 = time.time()
    MODEL_DIR.mkdir(exist_ok=True)

    df = load_dataset()
    raw_counts = df["label"].value_counts().to_dict()
    print(f"[1] Loaded {len(df)} messages: {raw_counts}")

    # ------------------------------------------------------------ 2. clean
    df = df.dropna()
    df["message"] = df["message"].astype(str).str.strip()
    df = df[df["message"] != ""]
    n_before = len(df)
    df = df.drop_duplicates(subset="message").reset_index(drop=True)
    print(f"[2] Removed {n_before - len(df)} duplicate messages -> {len(df)} unique")
    df["y"] = (df["label"] == "spam").astype(int)      # spam = 1, ham = 0
    clean_counts = df["label"].value_counts().to_dict()

    # ------------------------------------------------------------ 3. split
    X_train, X_test, y_train, y_test = train_test_split(
        df["message"], df["y"], test_size=0.20, stratify=df["y"], random_state=RANDOM_STATE
    )
    print(f"[3] Train: {len(X_train)}  Test: {len(X_test)}")

    # ------------------------------------------------- 4. hyper-parameter search
    base_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(preprocessor=clean_text, sublinear_tf=True)),
            ("nb", MultinomialNB()),
        ]
    )
    param_grid = {
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__min_df": [1, 2],
        "nb__alpha": [0.01, 0.05, 0.1, 0.5, 1.0],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(base_pipe, param_grid, scoring="f1", cv=cv, n_jobs=-1)
    search.fit(X_train, y_train)
    best = search.best_params_
    print(f"[4] Best settings (5-fold CV F1 = {search.best_score_:.4f}): {best}")

    # GridSearchCV refits the best pipeline on the whole training set
    nb_model = search.best_estimator_

    # ------------------------------------------ 5. calibration comparison
    calibrated_model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=clean_text,
                    sublinear_tf=True,
                    ngram_range=best["tfidf__ngram_range"],
                    min_df=best["tfidf__min_df"],
                ),
            ),
            (
                "nb",
                CalibratedClassifierCV(
                    MultinomialNB(alpha=best["nb__alpha"]), method="sigmoid", cv=5
                ),
            ),
        ]
    )
    calibrated_model.fit(X_train, y_train)
    print("[5] Sigmoid-calibrated comparison model trained")

    # -------------------------------------------------------- 6. evaluation
    def evaluate(model, name):
        prob = model.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)
        m = {
            "model": name,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
            "roc_auc": roc_auc_score(y_test, prob),
            "brier": brier_score_loss(y_test, prob),
            "ece": expected_calibration_error(y_test.to_numpy(), prob),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        }
        return m, prob, pred

    nb_m, nb_prob, nb_pred = evaluate(nb_model, "TF-IDF + Multinomial NB")
    cal_m, cal_prob, cal_pred = evaluate(calibrated_model, "TF-IDF + Multinomial NB + sigmoid calibration")

    # keep the model with the lower Brier score (more trustworthy probabilities)
    if cal_m["brier"] < nb_m["brier"]:
        final_model, fin_m, fin_prob, fin_pred = calibrated_model, cal_m, cal_prob, cal_pred
    else:
        final_model, fin_m, fin_prob, fin_pred = nb_model, nb_m, nb_prob, nb_pred
    print(f"    -> model used in the website: {fin_m['model']}")

    for m in (nb_m, cal_m):
        print(
            f"    {m['model']}\n"
            f"      accuracy={m['accuracy']:.4f} precision={m['precision']:.4f} "
            f"recall={m['recall']:.4f} f1={m['f1']:.4f} roc_auc={m['roc_auc']:.4f} "
            f"brier={m['brier']:.4f} ece={m['ece']:.4f} cm={m['confusion_matrix']}"
        )
    report_txt = classification_report(y_test, fin_pred, target_names=["ham (legitimate)", "spam"], digits=4)
    print(report_txt)

    # 5-fold cross-validation accuracy of the final configuration on the training data
    from sklearn.model_selection import cross_val_score

    cv_acc = cross_val_score(final_model, X_train, y_train, cv=cv, scoring="accuracy")
    cv_f1 = cross_val_score(final_model, X_train, y_train, cv=cv, scoring="f1")
    print(f"[6] 5-fold CV on training set: accuracy {cv_acc.mean():.4f} +/- {cv_acc.std():.4f}, "
          f"F1 {cv_f1.mean():.4f} +/- {cv_f1.std():.4f}")

    # ------------------------------------- word scores used for highlighting
    # Plain NB (same settings) on the full training set -> log-probability ratio per word
    vec = TfidfVectorizer(preprocessor=clean_text, sublinear_tf=True,
                          ngram_range=(1, 1), min_df=best["tfidf__min_df"])
    Xw = vec.fit_transform(X_train)
    nb_words = MultinomialNB(alpha=best["nb__alpha"]).fit(Xw, y_train)
    log_ratio = nb_words.feature_log_prob_[1] - nb_words.feature_log_prob_[0]
    word_spam_scores = {w: float(s) for w, s in zip(vec.get_feature_names_out(), log_ratio)}
    top_words = sorted(word_spam_scores.items(), key=lambda x: -x[1])
    top_words = [(w, round(s, 3)) for w, s in top_words if not w.endswith("token")][:25]

    # ------------------------------------------------------------- 7. save
    metadata = {
        "project": "AI-Based Phishing Message Detection and Cyber Safety Awareness for Local Communities",
        "dataset": "UCI SMS Spam Collection v.1 (Almeida & Gomez Hidalgo, 2011)",
        "raw_counts": raw_counts,
        "after_dedup_counts": clean_counts,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "best_params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in best.items()},
        "cv_best_f1_gridsearch": float(search.best_score_),
        "cv_accuracy_mean": float(cv_acc.mean()),
        "cv_accuracy_std": float(cv_acc.std()),
        "cv_f1_mean": float(cv_f1.mean()),
        "cv_f1_std": float(cv_f1.std()),
        "selected_model": fin_m["model"],
        "test_metrics": fin_m,
        "comparison_naive_bayes": nb_m,
        "comparison_sigmoid_calibrated": cal_m,
        "reliability_table": reliability_table(y_test.to_numpy(), fin_prob),
        "vocabulary_size": int(len(final_model.named_steps["tfidf"].vocabulary_)),
        "top_spam_words": top_words,
        "risky_word_min_score": 1.5,
        "threshold": 0.5,
        "random_state": RANDOM_STATE,
        "training_time_seconds": round(time.time() - t0, 2),
    }
    bundle = {"pipeline": final_model, "word_spam_scores": word_spam_scores, "metadata": metadata}
    joblib.dump(bundle, MODEL_DIR / "phish_model.joblib", compress=3)
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metadata, indent=2))
    (MODEL_DIR / "classification_report.txt").write_text(report_txt)

    # --- charts for the report -------------------------------------------
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})

    # (a) confusion matrix
    cm = np.array(fin_m["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(cm, cmap="Blues")
    labels = ["Ham (legitimate)", "Spam"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=16,
                    color="white" if cm[i, j] > cm.max() / 2 else "#0b1f3a", fontweight="bold")
    ax.set_title("Confusion Matrix (test set)")
    fig.tight_layout()
    fig.savefig(MODEL_DIR / "confusion_matrix.png", dpi=200)
    plt.close(fig)

    # (b) class distribution
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    names = ["Ham (legitimate)", "Spam"]
    vals = [clean_counts.get("ham", 0), clean_counts.get("spam", 0)]
    bars = ax.bar(names, vals, color=["#2a6f97", "#e07a1f"], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 40, str(v), ha="center", fontweight="bold")
    ax.set_ylabel("Number of messages")
    ax.set_title("Class Distribution after Removing Duplicates")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(0, max(vals) * 1.15)
    fig.tight_layout()
    fig.savefig(MODEL_DIR / "class_distribution.png", dpi=200)
    plt.close(fig)

    # (c) metrics bar chart
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    nice = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    vals = [fin_m[k] * 100 for k in keys]
    bars = ax.bar(nice, vals, color="#1f6feb", width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.2f}%", ha="center", fontsize=10)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Score (%)")
    ax.set_title("Evaluation Metrics on the Test Set (spam = positive class)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(MODEL_DIR / "metrics_chart.png", dpi=200)
    plt.close(fig)

    # (d) ROC curve
    fpr, tpr, _ = roc_curve(y_test, fin_prob)
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.plot(fpr, tpr, color="#1f6feb", lw=2, label=f"TF-IDF + NB (AUC = {fin_m['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="Random guess")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC Curve (test set)")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(MODEL_DIR / "roc_curve.png", dpi=200)
    plt.close(fig)

    # (e) reliability diagram
    rt = reliability_table(y_test.to_numpy(), fin_prob)
    xs = [r["mean_predicted_spam_prob"] for r in rt if r["messages"]]
    ys = [r["actual_spam_rate"] for r in rt if r["messages"]]
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="Perfectly reliable")
    ax.plot(xs, ys, "o-", color="#e07a1f", lw=2, label=f"Model (ECE = {fin_m['ece']:.3f})")
    ax.set_xlabel("Mean predicted spam probability")
    ax.set_ylabel("Actual fraction of spam")
    ax.set_title("Reliability of the Confidence Score")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(MODEL_DIR / "reliability_diagram.png", dpi=200)
    plt.close(fig)

    # (f) top spam words
    tw = top_words[:15][::-1]
    fig, ax = plt.subplots(figsize=(6, 4.6))
    ax.barh([w for w, _ in tw], [s for _, s in tw], color="#e07a1f")
    ax.set_xlabel("log P(word | spam) − log P(word | ham)")
    ax.set_title("Words the Model Most Strongly Links to Spam")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(MODEL_DIR / "top_spam_words.png", dpi=200)
    plt.close(fig)

    # --------------------------- 8. full website logic (model + rules) on the test set
    from phish_utils import analyse_message

    hyb_pred = np.array([1 if analyse_message(m, bundle)["verdict"] == "suspicious" else 0 for m in X_test])
    hybrid = {
        "model": "Website decision (ML model + warning-sign rules)",
        "accuracy": accuracy_score(y_test, hyb_pred),
        "precision": precision_score(y_test, hyb_pred),
        "recall": recall_score(y_test, hyb_pred),
        "f1": f1_score(y_test, hyb_pred),
        "confusion_matrix": confusion_matrix(y_test, hyb_pred).tolist(),
    }
    metadata["test_metrics_website_hybrid"] = hybrid
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metadata, indent=2))
    print(f"[7] Website logic on test set: accuracy={hybrid['accuracy']:.4f} precision={hybrid['precision']:.4f} "
          f"recall={hybrid['recall']:.4f} f1={hybrid['f1']:.4f} cm={hybrid['confusion_matrix']}")

    print(f"[8] Saved model and charts to {MODEL_DIR}  ({metadata['training_time_seconds']} s)")


if __name__ == "__main__":
    main()
