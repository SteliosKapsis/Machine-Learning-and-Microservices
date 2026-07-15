import os
import json
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .logic import preprocess_like_old

DATA_DIR = os.getenv("DATA_DIR", "/data")
MODELS_DIR = os.getenv("MODELS_DIR", "/models")
TARGET = os.getenv("TARGET_COLUMN", "diagnosis")

app = FastAPI(
    title="Preprocessor Service",
    description="Καθαρισμός/προεπεξεργασία δεδομένων σε 12 features + diagnosis με σταθερά ονόματα.",
    version="1.0"
)

class CleanRequest(BaseModel):
    input_csv: Optional[str] = Field(
        default=None, description="Μονοπάτι raw CSV (μέσα στο /data). Αν λείπει, χρησιμοποιεί /data/data.csv"
    )
    output_csv: Optional[str] = Field(
        default=None, description="Όνομα output CSV (μέσα στο /data). Default: cleaned_data.csv"
    )

@app.get("/health")
def health():
    return {"status": "ok", "data_dir": DATA_DIR, "models_dir": MODELS_DIR, "target": TARGET}

@app.post("/preprocess/clean")
def preprocess(req: CleanRequest):
    in_path = Path(DATA_DIR, req.input_csv) if req.input_csv else Path(DATA_DIR, "data.csv")
    out_csv = req.output_csv or "cleaned_data.csv"
    out_path = Path(DATA_DIR, out_csv)
    fo_path = Path(MODELS_DIR, "feature_order.json")

    if not in_path.exists():
        raise HTTPException(status_code=404, detail=f"Raw dataset not found at {in_path}")

    try:
        df = pd.read_csv(in_path)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot read CSV: {e}")

    try:
        cleaned, feature_order = preprocess_like_old(df, target_col=TARGET)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cleaning failed: {e}")

    try:
        # γράψε cleaned + feature_order.json
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(out_path, index=False)
        fo_path.parent.mkdir(parents=True, exist_ok=True)
        fo_path.write_text(json.dumps(feature_order, indent=2), encoding="utf-8")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Persist failed: {e}")

    return {
        "message": "Preprocessing completed",
        "input": str(in_path),
        "output": str(out_path),
        "feature_order_path": str(fo_path),
        "rows": len(cleaned),
        "columns": list(cleaned.columns)
    }
