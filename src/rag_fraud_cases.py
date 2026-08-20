from sentence_transformers import SentenceTransformer
import numpy as np

class FraudCaseRAG:
    def __init__(self):
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self.cases = [
            "Pattern 101: Rapid micro-transactions followed by high-value international transfer within 1 hour.",
            "Pattern 202: High-velocity purchases at merchants flagged with high risk scores (> 0.85).",
            "Pattern 303: Abrupt geographical location jump with abnormal transaction amounts (> $1000)."
        ]
        self.case_embeddings = self.embedder.encode(self.cases)

    def match_fraud_pattern(self, query: str) -> str:
        q_emb = self.embedder.encode([query])
        scores = np.dot(self.case_embeddings, q_emb.T).flatten()
        idx = int(np.argmax(scores))
        return self.cases[idx]

if __name__ == "__main__":
    rag = FraudCaseRAG()
    print("Matched Case Pattern:", rag.match_fraud_pattern("rapid transactions high merchant risk"))