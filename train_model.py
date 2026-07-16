"""
Trains fraud-detection models on a highly imbalanced synthetic transaction
dataset, comparing a plain baseline against SMOTE-resampled and class-weighted
approaches -- the central challenge in real-world fraud detection.
"""

import json
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    PrecisionRecallDisplay,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from generate_data import generate_transaction_data

OUT = "outputs"
os.makedirs(OUT, exist_ok=True)


def main():
    print("Generating synthetic transaction data...")
    df = generate_transaction_data()
    X, y = df.drop(columns="Class"), df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=7, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    results = {}

    # --- Baseline: Random Forest, no imbalance handling ---
    rf_plain = RandomForestClassifier(n_estimators=200, random_state=7, n_jobs=-1)
    rf_plain.fit(X_train_s, y_train)
    proba_plain = rf_plain.predict_proba(X_test_s)[:, 1]
    pred_plain = rf_plain.predict(X_test_s)
    results["baseline"] = {
        "roc_auc": roc_auc_score(y_test, proba_plain),
        "pr_auc": average_precision_score(y_test, proba_plain),
        "f1": f1_score(y_test, pred_plain),
        "recall": classification_report(y_test, pred_plain, output_dict=True)["1"]["recall"],
        "precision": classification_report(y_test, pred_plain, output_dict=True)["1"]["precision"],
    }

    # --- Class-weighted Random Forest ---
    rf_weighted = RandomForestClassifier(
        n_estimators=200, random_state=7, n_jobs=-1, class_weight="balanced"
    )
    rf_weighted.fit(X_train_s, y_train)
    proba_weighted = rf_weighted.predict_proba(X_test_s)[:, 1]
    pred_weighted = rf_weighted.predict(X_test_s)
    results["class_weighted"] = {
        "roc_auc": roc_auc_score(y_test, proba_weighted),
        "pr_auc": average_precision_score(y_test, proba_weighted),
        "f1": f1_score(y_test, pred_weighted),
        "recall": classification_report(y_test, pred_weighted, output_dict=True)["1"]["recall"],
        "precision": classification_report(y_test, pred_weighted, output_dict=True)["1"]["precision"],
    }

    # --- SMOTE-resampled Random Forest ---
    print("Applying SMOTE to training data...")
    smote = SMOTE(random_state=7)
    X_train_sm, y_train_sm = smote.fit_resample(X_train_s, y_train)
    print(f"  Before SMOTE: {dict(y_train.value_counts())}")
    print(f"  After SMOTE:  {dict(y_train_sm.value_counts())}")

    rf_smote = RandomForestClassifier(n_estimators=200, random_state=7, n_jobs=-1)
    rf_smote.fit(X_train_sm, y_train_sm)
    proba_smote = rf_smote.predict_proba(X_test_s)[:, 1]
    pred_smote = rf_smote.predict(X_test_s)
    results["smote"] = {
        "roc_auc": roc_auc_score(y_test, proba_smote),
        "pr_auc": average_precision_score(y_test, proba_smote),
        "f1": f1_score(y_test, pred_smote),
        "recall": classification_report(y_test, pred_smote, output_dict=True)["1"]["recall"],
        "precision": classification_report(y_test, pred_smote, output_dict=True)["1"]["precision"],
    }

    print("\n=== Comparison across strategies ===")
    for name, r in results.items():
        print(f"{name:15s} ROC-AUC={r['roc_auc']:.3f}  PR-AUC={r['pr_auc']:.3f}  "
              f"F1={r['f1']:.3f}  Recall={r['recall']:.2f}  Precision={r['precision']:.2f}")

    # Pick SMOTE model as the "final" one for the demo app
    best_model = rf_smote
    best_proba = proba_smote
    best_pred = pred_smote

    # --- Confusion matrix ---
    cm = confusion_matrix(y_test, best_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Reds")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Legit", "Fraud"])
    ax.set_yticklabels(["Legit", "Fraud"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix - SMOTE + Random Forest")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14)
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(f"{OUT}/confusion_matrix.png", dpi=150)
    plt.close()

    # --- Precision-Recall curves (better than ROC for imbalanced data) ---
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    PrecisionRecallDisplay.from_predictions(y_test, proba_plain, name="No handling", ax=ax)
    PrecisionRecallDisplay.from_predictions(y_test, proba_weighted, name="Class-weighted", ax=ax)
    PrecisionRecallDisplay.from_predictions(y_test, proba_smote, name="SMOTE", ax=ax)
    ax.set_title("Precision-Recall Curve by Strategy")
    plt.tight_layout()
    plt.savefig(f"{OUT}/pr_curve_comparison.png", dpi=150)
    plt.close()

    # --- Feature importance ---
    importances = best_model.feature_importances_
    feat_names = X.columns
    order = np.argsort(importances)[::-1][:10]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(np.array(feat_names)[order][::-1], importances[order][::-1], color="firebrick")
    ax.set_title("Top 10 Feature Importances (SMOTE model)")
    plt.tight_layout()
    plt.savefig(f"{OUT}/feature_importance.png", dpi=150)
    plt.close()

    # --- Save artifacts ---
    joblib.dump(scaler, f"{OUT}/scaler.joblib")
    joblib.dump(best_model, f"{OUT}/model.joblib")

    metrics = {name: {k: round(float(v), 4) for k, v in r.items()} for name, r in results.items()}
    metrics["fraud_rate"] = round(float(y.mean()), 5)
    metrics["n_samples"] = len(df)
    with open(f"{OUT}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved model, scaler, plots, and metrics to ./{OUT}/")


if __name__ == "__main__":
    main()
