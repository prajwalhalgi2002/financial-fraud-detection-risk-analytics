from fastmcp import FastMCP

mcp = FastMCP("Financial-Fraud-MCP-Server")

@mcp.tool()
def evaluate_transaction_risk(amount: float, velocity_1h: int, merchant_score: float) -> dict:
    """Tool for AI Agents to evaluate real-time transaction risk."""
    is_suspicious = amount > 1000 or (velocity_1h > 4 and merchant_score > 0.8)
    return {
        "amount": amount,
        "velocity_1h": velocity_1h,
        "merchant_score": merchant_score,
        "is_suspicious": is_suspicious,
        "action": "BLOCK_TRANSACTION" if is_suspicious else "APPROVE"
    }

if __name__ == "__main__":
    mcp.run()