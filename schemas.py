from pydantic import BaseModel
from typing import List

class StockFeatures(BaseModel):
    features: List[float]

