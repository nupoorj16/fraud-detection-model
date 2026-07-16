# Credit Card Fraud Detection (Imbalanced Data)

**Status: Work in progress / prototype**

A fraud detection model built on synthetic, seeded transaction data with a
realistic ~1.25% fraud rate, comparing three strategies for handling severe
class imbalance.

## What it does
- Generates a synthetic transaction dataset modeled after the structure of
  the classic Kaggle credit card fraud dataset (anonymized PCA-style
  features, Amount, Time, rare Fraud label) with realistic class overlap
- Trains and compares three approaches on the same Random Forest:
  1. No imbalance handling (baseline)
  2. Class-weighted training
  3. SMOTE (Synthetic Minority Over-sampling)
- Evaluates with metrics that actually matter for imbalanced data
  (Precision-Recall AUC, F1, recall on the fraud class) rather than plain
  accuracy, which is misleading here
- Ships an interactive Streamlit demo to score sample or custom transactions

## Results (synthetic test set, ~1.25% fraud rate)
| Strategy | Recall (catches fraud) | Precision | F1 |
|---|---|---|---|
| No handling | 57% | 92% | 0.71 |
| Class-weighted | 17% | 100% | 0.30 |
| **SMOTE (deployed)** | **71%** | 55% | 0.62 |

SMOTE catches meaningfully more real fraud cases at the cost of more false
positives — a trade-off that's worth discussing explicitly rather than
optimizing for accuracy alone (which would look great while missing almost
all the fraud).

## Run it
```bash
pip install -r requirements.txt
python train_model.py      # generates data, trains + compares 3 strategies
streamlit run app.py       # interactive demo
```

## Stack
Python, scikit-learn, imbalanced-learn (SMOTE), Streamlit, pandas/numpy

## Roadmap / next steps
- Swap in the real Kaggle credit card fraud dataset
- Add XGBoost/LightGBM comparison
- Add a cost-sensitive threshold tuning step (false positive vs. false
  negative cost isn't symmetric in real fraud ops)
