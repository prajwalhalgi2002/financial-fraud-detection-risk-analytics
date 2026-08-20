IF NOT EXISTS (SELECT name FROM sys.databases WHERE name = 'financial_db')
BEGIN
    CREATE DATABASE financial_db;
END;
GO

USE financial_db;
GO

IF NOT EXISTS (SELECT * FROM sys.tables WHERE name = 'financial_transactions')
BEGIN
    CREATE TABLE financial_transactions (
        transaction_id VARCHAR(50) PRIMARY KEY,
        account_id VARCHAR(50),
        amount FLOAT,
        merchant_risk_score FLOAT,
        tx_velocity_1h INT,
        location_risk INT,
        is_fraud INT,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
    );
END;
GO