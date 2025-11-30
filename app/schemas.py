from pydantic import BaseModel, Field
from typing import List, Dict, Optional

class PredictItem(BaseModel):
    text: str = Field(..., min_length=1)

class PredictRequest(BaseModel):
    inputs: List[PredictItem]

class PredictResponseRow(BaseModel):
    model: str
    pred_label: str
    probs: Optional[Dict[str, float]] = None

class PredictResponse(BaseModel):
    results: List[PredictResponseRow]
