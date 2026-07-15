from pydantic import BaseModel, Field
from typing import List

class TumorFeatures(BaseModel):
    # 12 χαρακτηριστικά, όπως στα cleaned features του training
    data: List[float] = Field(..., min_length=12, max_length=12)
