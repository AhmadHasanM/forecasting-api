import json
import os
import uvicorn
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel, Field
from prophet.serialize import model_from_json
import pandas as pd
from io import StringIO

app = FastAPI(title="Prophet Forecasting API")

# Path model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "prophet_model_total.json")

# Load model saat startup
with open(MODEL_PATH, "r") as f:
    model_json = json.load(f)
m_total = model_from_json(model_json)

# Ambil last date langsung dari model
_model_history = m_total.history["ds"]
LAST_HISTORICAL_DATE = pd.to_datetime(_model_history.max())

# Default regressors
DEFAULT_REGRESSORS = {
    "is_event": 0
}


class ForecastRequest(BaseModel):
    days: int = Field(default=30, ge=1, le=365)


@app.get("/")
def root():
    return {
        "message": "Prophet Forecasting API is running",
        "model_last_date": str(LAST_HISTORICAL_DATE.date()),
        "endpoints": ["/forecast", "/upload_data", "/health"]
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload_data")
async def upload_data(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        df = pd.read_csv(StringIO(contents.decode("utf-8")))

        if "date" not in df.columns:
            return {"error": "CSV harus memiliki kolom 'date'"}

        df["date"] = pd.to_datetime(df["date"])

        return {
            "message": "Data berhasil diupload",
            "uploaded_date_range": {
                "first": str(df["date"].min().date()),
                "last": str(df["date"].max().date())
            },
            "uploaded_rows": len(df),
            "uploaded_columns": list(df.columns),
            "model_last_date": str(LAST_HISTORICAL_DATE.date()),
            "note": "Forecast dimulai setelah model_last_date, bukan uploaded last date"
        }

    except Exception as e:
        return {"error": str(e)}


@app.post("/forecast")
def forecast(request: ForecastRequest):
    try:
        days = request.days

        future = m_total.make_future_dataframe(periods=days)

        for reg, val in DEFAULT_REGRESSORS.items():
            future[reg] = val

        forecast_df = m_total.predict(future)

        future_only = forecast_df[
            forecast_df["ds"] > LAST_HISTORICAL_DATE
        ][["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()

        future_only["yhat"] = future_only["yhat"].round(2)
        future_only["yhat_lower"] = future_only["yhat_lower"].round(2)
        future_only["yhat_upper"] = future_only["yhat_upper"].round(2)
        future_only["ds"] = future_only["ds"].dt.strftime("%Y-%m-%d")

        result = future_only.to_dict(orient="records")

        return {
            "forecast": result,
            "based_on_last_date": str(LAST_HISTORICAL_DATE.date()),
            "total_predictions": len(result)
        }

    except Exception as e:
        return {"error": str(e)}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)