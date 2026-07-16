"""
Generates a synthetic, HIGHLY IMBALANCED credit card transaction dataset
modeled after the structure of the classic Kaggle credit card fraud dataset:
anonymized PCA-style features (V1..V14), Amount, Time, and a rare Fraud label.
"""

import numpy as np
import pandas as pd

RANDOM_SEED = 7
N_SAMPLES = 20000
FRAUD_RATE = 0.0125  # ~1.25% fraud, deliberately imbalanced like real data


def generate_transaction_data(n_samples=N_SAMPLES, fraud_rate=FRAUD_RATE, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    n_fraud = int(n_samples * fraud_rate)
    n_legit = n_samples - n_fraud

    n_pca_features = 14

    # Legit transactions: features centered near 0 (like real PCA components)
    legit = rng.normal(0, 1, size=(n_legit, n_pca_features))
    # Fraudulent transactions: only weakly/partially separated from legit on a
    # few latent components, with heavy overlap -- like real fraud data where
    # no single feature cleanly separates the classes
    fraud = rng.normal(0, 1.3, size=(n_fraud, n_pca_features))
    fraud[:, [1, 3, 7, 10]] += rng.normal(1.1, 1.3, size=(n_fraud, 4))
    fraud[:, [2, 5]] -= rng.normal(0.9, 1.2, size=(n_fraud, 2))

    X = np.vstack([legit, fraud])
    y = np.concatenate([np.zeros(n_legit), np.ones(n_fraud)])

    # Transaction amount: fraud skews toward small "testing" charges and
    # occasional large ones -- bimodal
    legit_amount = rng.gamma(shape=2.0, scale=45, size=n_legit).clip(0.5, 5000)
    fraud_amount = np.where(
        rng.random(n_fraud) < 0.7,
        rng.gamma(shape=1.0, scale=8, size=n_fraud),       # many small test charges
        rng.gamma(shape=2.0, scale=350, size=n_fraud),      # some large charges
    ).clip(0.5, 20000)
    amount = np.concatenate([legit_amount, fraud_amount])

    time_seconds = rng.integers(0, 172800, size=n_samples)  # 2-day window

    df = pd.DataFrame(X, columns=[f"V{i+1}" for i in range(n_pca_features)])
    df["Amount"] = amount.round(2)
    df["Time"] = time_seconds
    df["Class"] = y.astype(int)

    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = generate_transaction_data()
    df.to_csv("transactions.csv", index=False)
    print(f"Generated {len(df)} rows -> transactions.csv")
    print(f"Fraud rate: {df['Class'].mean():.3%}")
    print(df.head())
