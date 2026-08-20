import pandas as pd
import numpy as np
import os

def run_fraud_etl():
    os.makedirs("data", exist_ok=True)
    df = pd.read_csv("data/credit_card_transactions.csv")

    # Feature Engineering
    df["high_velocity_flag"] = np.where(df["tx_velocity_1h"] > 4, 1, 0)
    df["risk_multiplier"] = np.round(df["amount"] * df["merchant_risk_score"], 2)

    # Save to Parquet format
    df.to_parquet("data/processed_transactions.parquet", index=False)
    print("[ETL Completed]: Saved data/processed_transactions.parquet")

if __name__ == "__main__":
    run_fraud_etl()