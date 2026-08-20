import pandas as pd
import numpy as np
import os

def generate_fraud_dataset():
    os.makedirs("data", exist_ok=True)
    np.random.seed(42)
    records = 4000

    df = pd.DataFrame({
        "transaction_id": [f"TX_{10000 + i}" for i in range(records)],
        "account_id": [f"ACC_{np.random.randint(100, 600)}" for _ in range(records)],
        "amount": np.round(np.random.exponential(140, size=records), 2),
        "merchant_risk_score": np.round(np.random.uniform(0.1, 1.0, size=records), 2),
        "tx_velocity_1h": np.random.poisson(lam=2, size=records),
        "location_risk": np.random.choice([0, 1], size=records, p=[0.85, 0.15]),
        "is_fraud": np.random.choice([0, 1], size=records, p=[0.95, 0.05])
    })

    output_path = "data/credit_card_transactions.csv"
    df.to_csv(output_path, index=False)
    print(f"[Dataset Generated]: Successfully saved {len(df)} rows to {output_path}")

if __name__ == "__main__":
    generate_fraud_dataset()