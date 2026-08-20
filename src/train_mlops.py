import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import mlflow
import mlflow.xgboost
import mlflow.pytorch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

class FraudAutoencoder(nn.Module):
    def __init__(self, input_dim=5):
        super(FraudAutoencoder, self).__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU()
        )
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

def train_and_track():
    mlflow.set_experiment("Financial_Fraud_Risk_MLOps")

    df = pd.read_parquet("data/processed_transactions.parquet")
    features = ["amount", "merchant_risk_score", "tx_velocity_1h", "location_risk", "high_velocity_flag"]
    X = df[features].values
    y = df["is_fraud"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    # 1. Log XGBoost Classifier
    with mlflow.start_run(run_name="XGBoost_Fraud_Classifier"):
        xgb_model = XGBClassifier(n_estimators=120, max_depth=5, learning_rate=0.03, eval_metric="logloss")
        xgb_model.fit(X_train, y_train)
        acc = float(xgb_model.score(X_test, y_test))

        mlflow.log_param("model_type", "XGBoost")
        mlflow.log_metric("accuracy", acc)
        mlflow.xgboost.log_model(xgb_model, name="xgb_fraud_model", input_example=X_train[:2])
        print(f"[MLflow] XGBoost Accuracy Logged: {acc:.4f}")

    # 2. Log PyTorch Autoencoder
    with mlflow.start_run(run_name="PyTorch_Autoencoder_Anomaly"):
        model = FraudAutoencoder(input_dim=5)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.005)

        X_train_t = torch.tensor(X_train, dtype=torch.float32)

        model.train()
        for epoch in range(15):
            optimizer.zero_grad()
            outputs = model(X_train_t)
            loss = criterion(outputs, X_train_t)
            loss.backward()
            optimizer.step()

        model.eval()
        mlflow.log_param("model_type", "PyTorch_Autoencoder")
        mlflow.log_metric("reconstruction_loss", float(loss.item()))
        mlflow.pytorch.log_model(model, name="pytorch_autoencoder", input_example=X_train_t[:2].numpy())
        torch.save(model.state_dict(), "data/fraud_autoencoder.pth")
        print(f"[MLflow] PyTorch Autoencoder Saved. Loss: {loss.item():.4f}")

if __name__ == "__main__":
    train_and_track()