# Financial Fraud Detection & Risk Analytics Platform

An end-to-end financial transaction monitoring and anomaly detection platform incorporating **PyTorch Deep Autoencoders**, **XGBoost classification**, **MLflow tracking**, **RAG Threat Pattern Matching**, **Agentic AI (FastMCP)**, **FastAPI**, and **Power BI DAX KPIs**.

---

## Key Capabilities & Technical Highlights

* **Data Engineering & Feature Store:** High-velocity transaction processing pipeline building risk multipliers, velocity aggregations, and persisting compressed Parquet data.
* **Predictive ML & Deep Learning:**
  * **PyTorch Autoencoder:** Unsupervised reconstruction architecture computing real-time anomaly loss metrics to catch novel fraud vectors.
  * **XGBoost Classifier:** Supervised baseline model tracking ROC-AUC and precision-recall metrics in **MLflow**.
* **Generative & Agentic AI:**
  * **RAG Threat Pattern Matching:** Vector similarity search using `SentenceTransformers` (`all-MiniLM-L6-v2`) to match suspicious transaction narratives against known historical fraud typologies.
  * **FastMCP Agent Integration:** Model Context Protocol tools enabling autonomous AI agents to evaluate real-time transaction risks and execute automated card locks.
* **Production Deployment:** REST microservices served via **FastAPI** with structured Pydantic payload validation and **Docker** containerization.
* **Business Intelligence:** Pre-built Power BI and Tableau DAX measures for executive fraud volume tracking and loss prevention analysis.

---

## Architecture Overview
