# Network Security System — End-to-End MLOps with ETL Pipelines

> **Problem:** Phishing websites mimic legitimate sites to steal credentials and financial data. Rule-based blocklists miss new variants, so detection has to be learned from website features and re-trained as phishing tactics change.
>
> **Solution:** An end-to-end MLOps system that classifies a website as **phishing or legitimate** from its URL, domain, and page features, with a reproducible ETL + training pipeline, experiment tracking, and automated deployment — so a new dataset can be ingested, validated, trained on, and deployed without manual steps.

## Outcomes

- **6-stage pipeline, 1 command:** ingestion → validation → transformation → training → evaluation → model pusher, triggered from FastAPI (`/train`) and runnable end-to-end via `main.py`.
- **Dataset:** 11,055 websites, 30 features + target (31 columns) from the UCI Phishing Websites dataset — URL length, IP in URL, shortening service, SSL state, domain age, DNS record, web traffic, PageRank, and 22 more. Verify the row count on your run with `wc -l Network_Data/phisingData.csv`.
- **ETL:** CSV → JSON → MongoDB Atlas (M0 free cluster), then MongoDB → feature store → `train.csv` / `test.csv`. Ingestion, validation, and transformation are separate, testable components under `networksecurity/components/`.
- **Data quality enforced in code:** fixed 31-column schema, column-count / data-type checks, and a data-drift report using a two-sample KS test. Drifted / invalid data fails validation instead of silently training a bad model.
- **Preprocessing:** KNN imputation + scaling in a saved `preprocessor.pkl`, so training and batch prediction use the exact same transform.
- **Model selection, not a single model:** multiple classifiers trained and compared on F1, precision, and recall, with GridSearchCV hyperparameter tuning. Every run, parameter, metric, and artifact is logged to MLflow (local + DagsHub remote).
- **Deployment:** best model + preprocessor pushed to `final_model/`, artifacts synced to versioned AWS S3, Docker image built and pushed to AWS ECR, deployed to EC2 via GitHub Actions CI/CD with a self-hosted runner.
- **Serving:** FastAPI + Jinja2 batch prediction — upload a test CSV, get `output.csv` with predictions.

## Results

Fill this table from your MLflow run after `python main.py` — it is the table a resume scanner and an interviewer will both read first.

| Model | F1 | Precision | Recall | ROC-AUC |
| --- | --- | --- | --- | --- |
| Best model | — | — | — | — |
| 2nd best | — | — | — | — |
| Baseline | — | — | — | — |

How to fill it in 2 minutes: open MLflow / DagsHub, sort runs by F1, copy the top run's F1, precision, recall, and ROC-AUC, and paste the best-model name here. Do not copy a score from another repo — this table must match your own `model.pkl`.

## How it is built

```
Network_Data/phisingData.csv
        │  push_data.py — CSV → JSON → MongoDB Atlas
        ▼
networksecurity/
  ├── components/
  │   ├── data_ingestion.py      # MongoDB → feature store → train/test split
  │   ├── data_validation.py     # schema checks + KS-test drift report (YAML)
  │   ├── data_transformation.py # KNN imputation, scaling, .npy + preprocessor.pkl
  │   └── model_trainer.py       # multi-model training, GridSearchCV, MLflow logging
  ├── pipeline/
  │   └── training_pipeline.py   # orchestrates all stages
  ├── cloud/s3_syncer.py         # artifacts → AWS S3
  ├── logging/logger.py          # structured logging
  └── exception/exception.py     # custom exception handling
main.py        # run the full training pipeline
app.py         # FastAPI app — /train, batch prediction, Jinja2 UI
Dockerfile     # containerise the app
.github/workflows/  # build → push to ECR → deploy to EC2
```

### Pipeline stages

| Stage | What it does | Output |
| --- | --- | --- |
| 1. Data ingestion | Reads from MongoDB, writes raw data to feature store, splits train/test | `ingested/train.csv`, `ingested/test.csv` |
| 2. Data validation | Schema validation, column-count/type checks, KS-test drift detection | `drift_report.yaml`, `validated/` |
| 3. Data transformation | Drops target, KNN imputation, preprocessing pipeline | transformed `.npy`, `preprocessor.pkl` |
| 4. Model trainer | Trains multiple models, GridSearchCV, F1 / precision / recall | `model.pkl`, MLflow runs |
| 5. Model pusher | Copies best model + preprocessor to final location | `final_model/model.pkl` |
| 6. Batch prediction | FastAPI reads a test CSV, returns predictions | `output.csv` |

## Tech stack

**Language / packaging:** Python 3.11, uv, `setup.py` + `requirements.txt`, setuptools `find_packages`
**Data / ETL:** Pandas, NumPy, MongoDB Atlas, JSON
**ML:** Scikit-learn, KNN imputer, GridSearchCV
**MLOps:** MLflow, DagsHub, custom logging, custom exceptions
**Serving:** FastAPI, Jinja2
**Cloud / DevOps:** AWS S3, AWS ECR, AWS EC2, Docker, GitHub Actions (self-hosted runner), VS Code

## Run it

```bash
# 1. Environment
uv venv
uv pip install -r requirements.txt

# 2. Load data to MongoDB Atlas (set MONGO_DB_URL in .env)
python push_data.py

# 3. Train end-to-end
python main.py

# 4. Serve batch predictions
python app.py
# open http://localhost:8080 — upload a CSV, download output.csv
```

## Project structure

```
.
├── .github/workflows/      # CI/CD — Docker → ECR → EC2
├── Network_Data/           # phisingData.csv
├── data_schema/schema.yaml # 31-column fixed schema
├── networksecurity/        # package: components, pipeline, cloud, logging, exception
├── main.py
├── app.py
├── push_data.py
├── setup.py
├── requirements.txt
└── Dockerfile
```

## Why this matters

Most ML projects stop at a notebook. This one is built to be re-run: same data in, same validation, same preprocessing, tracked experiments, versioned artifacts, and a deployed API out. That is the whole point of MLOps — a model you can retrain, compare, and ship again next week, not just train once.
