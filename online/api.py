import os
import sys
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("api")

# Ensure project root is in sys.path
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from online.online_inference import OnlineAMLSystem

# Global placeholder for the AML system
aml_system = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global aml_system
    logger.info("Loading models and initializing Online AML System...")
    try:
        aml_system = OnlineAMLSystem()
        logger.info("Online AML System loaded successfully!")
    except Exception as e:
        logger.error(f"Error loading Online AML System: {e}")
        raise e
    yield
    logger.info("Shutting down and clearing memory...")


app = FastAPI(
    title="VigilNet Money Mule Detection API",
    description="Real-time inference API for predicting money mule associations using behavior sequences and graph neural networks.",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS for front-end integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TransactionPayload(BaseModel):
    sender: str = Field(
        ...,
        description="The account ID of the sender (e.g. '121_8123FB9B0')",
        example="121_8123FB9B0",
    )
    receiver: str = Field(
        ...,
        description="The account ID of the receiver (e.g. '25170_8095AF7C0')",
        example="25170_8095AF7C0",
    )
    amount: float = Field(
        ..., description="The transaction value/amount paid", example=2500000.0
    )
    timestamp: int = Field(
        ...,
        description="The timestamp of the transaction (e.g. 202209010021 or Unix epoch)",
        example=202209010021,
    )
    payment_format: str = Field(
        ...,
        description="The medium/format of transaction (e.g. 'Wire', 'Cheque', 'SWIFT')",
        example="Wire",
    )
    currency: str = Field(
        ...,
        description="The currency of the transaction (e.g. 'US Dollar', 'USD')",
        example="US Dollar",
    )
    time_gap: Optional[float] = Field(
        3600.0,
        description="Time gap in seconds since the last transaction for the account",
        example=3600.0,
    )
    in_degree: Optional[int] = Field(
        0, description="Optional node in-degree for transaction attributes", example=14
    )
    out_degree: Optional[int] = Field(
        0, description="Optional node out-degree for transaction attributes", example=9
    )


class PredictionResponse(BaseModel):
    sender_probability: float = Field(
        ..., description="Probability of the sender being a money mule"
    )
    receiver_probability: float = Field(
        ..., description="Probability of the receiver being a money mule"
    )
    transaction_probability: float = Field(
        ...,
        description="Combined transaction risk probability (max of sender and receiver probabilities)",
    )
    prediction: int = Field(
        ...,
        description="Binary classification prediction: 1 for money mule / laundering transaction, 0 otherwise (Threshold: 0.93)",
    )


@app.get("/health")
def health_check():
    """Health check endpoint."""
    if aml_system is None:
        return {"status": "loading"}
    return {"status": "healthy"}


class AnalyzePayload(BaseModel):
    sender: str
    receiver: str
    amount: float
    currency: str
    paymentMethod: str
    txTime: str
    txType: Optional[str] = "Transfer"
    narration: Optional[str] = ""


class AnalyzeResponse(BaseModel):
    case_id: str
    risk_probability: float
    risk_level: str
    status: str


MOCK_TO_REAL_ACCOUNTS = {
    'ACC-884291': '11_8001FD490',    # Mule account
    'ACC-774821': '70_1004286A8',    # Mule account
    'ACC-110294': '121_8123FB9B0',   # Clean account
    'ACC-552840': '20_80012E0B0',    # Mule/high-risk
    'ACC-992144': '21749_800AEBD70', # Mule/high-risk
    'ACC-441829': '25170_8095AF7C0', # Clean account
}


@app.post("/api/analyze", response_model=AnalyzeResponse)
def analyze_transaction(payload: AnalyzePayload):
    """
    Execute the complete VigilNet online inference pipeline and return a case-oriented response.
    """
    import random
    from datetime import datetime

    if aml_system is None:
        raise HTTPException(
            status_code=503,
            detail="VigilNet AML System is still initializing or failed to load. Please try again.",
        )

    # Map mock UI accounts to real dataset accounts
    real_sender = MOCK_TO_REAL_ACCOUNTS.get(payload.sender, payload.sender)
    real_receiver = MOCK_TO_REAL_ACCOUNTS.get(payload.receiver, payload.receiver)

    # Format payment format and currency to model terms
    payment_format = payload.paymentMethod
    if payment_format == "SWIFT":
        payment_format = "Wire"
    
    currency = payload.currency
    if currency == "USD":
        currency = "US Dollar"
    elif currency == "EUR":
        currency = "Euro"

    # Parse and format timestamp to YYYYMMDDHHMM
    try:
        dt = datetime.fromisoformat(payload.txTime.replace("Z", ""))
        timestamp_int = int(dt.strftime("%Y%m%d%H%M"))
    except Exception:
        timestamp_int = int(datetime.utcnow().strftime("%Y%m%d%H%M"))

    transaction_dict = {
        "amount": payload.amount,
        "timestamp": timestamp_int,
        "payment_format": payment_format,
        "currency": currency,
        "time_gap": 3600.0,
        "in_degree": 14,
        "out_degree": 9
    }

    try:
        # Run inference
        result = aml_system.predict(
            sender=real_sender,
            receiver=real_receiver,
            transaction=transaction_dict,
        )

        prob = result["transaction_probability"]
        pred = result["prediction"]

        # Determine risk level
        if pred == 1 or prob >= 0.8:
            risk_level = "Critical"
            status = "Case Created"
        elif prob >= 0.3:
            risk_level = "Warning"
            status = "Case Created"
        else:
            risk_level = "Low"
            status = "Cleared"

        # Generate a mock Case ID
        case_id = f"AML-2026-{random.randint(100000, 999999)}"

        return {
            "case_id": case_id,
            "risk_probability": round(prob, 4),
            "risk_level": risk_level,
            "status": status
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error executing online inference pipeline: {str(e)}"
        )


@app.post("/predict", response_model=PredictionResponse)
def predict_money_mule(payload: TransactionPayload):
    """
    Predict money mule / money laundering association for the sender, receiver, and transaction.
    """
    if aml_system is None:
        raise HTTPException(
            status_code=503,
            detail="Model is still initializing or failed to load. Please try again in a few seconds.",
        )

    # Format the input payload for the AML system
    transaction_dict = {
        "amount": payload.amount,
        "timestamp": payload.timestamp,
        "payment_format": payload.payment_format,
        "currency": payload.currency,
        "time_gap": payload.time_gap,
        "in_degree": payload.in_degree,
        "out_degree": payload.out_degree,
    }

    try:
        result = aml_system.predict(
            sender=payload.sender,
            receiver=payload.receiver,
            transaction=transaction_dict,
        )
        return result
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error executing inference pipeline: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8005"))
    uvicorn.run("api:app", host=host, port=port, reload=False)


