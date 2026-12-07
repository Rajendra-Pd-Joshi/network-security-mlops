import os

import pandas as pd
import uvicorn
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.templating import Jinja2Templates

from networksecurity.constant.training_pipeline import FINAL_MODEL_DIR_NAME, TARGET_COLUMN
from networksecurity.logging.logger import logging
from networksecurity.pipeline.training_pipeline import TrainingPipeline
from networksecurity.utils.main_utils.utils import load_object

app = FastAPI(title="Network Security")
templates = Jinja2Templates(directory="templates")

MODEL_FILE_PATH = os.path.join(FINAL_MODEL_DIR_NAME, "model.pkl")
PREDICTION_OUTPUT_DIR = "prediction_output"
PREDICTION_OUTPUT_PATH = os.path.join(PREDICTION_OUTPUT_DIR, "output.csv")


def render(request: Request, message=None, error=None, table=None):
    """Show the page, optionally with a message, an error or a results table"""
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"message": message, "error": error, "table": table},
    )


@app.get("/")
def home(request: Request):
    return render(request)


@app.post("/train")
def train(request: Request):
    try:
        logging.info("Training started from the web app")
        model_trainer_artifact = TrainingPipeline().run_pipeline()

        metric = model_trainer_artifact.test_metric_artifact
        message = (
            f"Training completed. Test F1: {metric.f1_score:.4f}, "
            f"precision: {metric.precision_score:.4f}, recall: {metric.recall_score:.4f}"
        )
        return render(request, message=message)
    except Exception as e:
        logging.error(f"Training failed: {e}")
        return render(request, error=f"Training failed: {e}")


@app.post("/predict")
def predict(request: Request, file: UploadFile = File(...)):
    try:
        if not os.path.exists(MODEL_FILE_PATH):
            return render(request, error="No trained model found. Click 'Train model' first.")

        df = pd.read_csv(file.file)

        # the target column is not an input, drop it if the file has it
        if TARGET_COLUMN in df.columns:
            df = df.drop(columns=[TARGET_COLUMN])

        model = load_object(MODEL_FILE_PATH)
        df["predicted_column"] = model.predict(df)

        os.makedirs(PREDICTION_OUTPUT_DIR, exist_ok=True)
        df.to_csv(PREDICTION_OUTPUT_PATH, index=False)
        logging.info(f"Predicted {len(df)} rows from the web app")

        table = df.head(50).to_html(classes="table", index=False, border=0)
        message = (
            f"Predicted {len(df)} rows. Showing the first 50. "
            f"Full file saved to {PREDICTION_OUTPUT_PATH}"
        )
        return render(request, message=message, table=table)
    except Exception as e:
        logging.error(f"Prediction failed: {e}")
        return render(request, error=f"Prediction failed: {e}")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)