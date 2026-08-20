from fastapi import FastAPI
from pydantic import BaseModel
import torch
import torch.nn as nn
import os
from .train_mlops import FraudAutoencoder
from .rag_fraud_cases import FraudCaseRAG

app = FastAPI(title="Financial Fraud Detection & Risk Analytics Platform")

# Initialize Autoencoder
model = FraudAutoencoder(input_dim=5)
model_path = "data/fraud_autoencoder.pth"
if os.path.exists(model_path):
    model.load_state_dict(torch.load(model_path, weights_only=True))
model.eval()

# Initialize RAG
rag = FraudCaseRAG()

class TransactionPayload(BaseModel):
    amount: float
    merchant_risk_score: float
    tx_velocity_1h: int
    location_risk: int
    high_velocity_flag: int
    tx_description: str

@app.post("/assess_transaction")
def assess_transaction(tx: TransactionPayload):
    inputs = torch.tensor([[
        float(tx.amount),
        float(tx.merchant_risk_score),
        float(tx.tx_velocity_1h),
        float(tx.location_risk),
        float(tx.high_velocity_flag)
    ]], dtype=torch.float32)

    with torch.no_grad():
        reconstructed = model(inputs)
        reconstruction_error = float(nn.functional.mse_loss(reconstructed, inputs).item())

    matched_pattern = rag.match_fraud_pattern(tx.tx_description)
    is_anomaly = reconstruction_error > 0.5 or tx.amount > 1000 or tx.high_velocity_flag == 1

    return {
        "anomaly_reconstruction_error": round(reconstruction_error, 4),
        "fraud_risk_level": "CRITICAL" if is_anomaly else "NORMAL",
        "recommended_action": "BLOCK_AND_FLAG" if is_anomaly else "APPROVE",
        "matched_threat_pattern": matched_pattern
    }