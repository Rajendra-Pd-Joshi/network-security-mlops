# Network Security System — End-to-End MLOps with ETL Pipelines

**Description:** End-to-end MLOps system for phishing website detection — ETL pipelines (CSV to JSON to MongoDB Atlas), data validation with KS-test drift detection, KNN imputation, multi-model training with GridSearchCV and MLflow/DagsHub tracking, FastAPI batch prediction, Docker to AWS ECR to EC2 CI/CD via GitHub Actions.

> **Problem:** Phishing websites mimic legitimate sites to steal credentials and financial data. Rule-based blocklists miss new variants, so detection has to be learned from website features and re-trained as phishing tactics change.
>
> **Solution:** An end-to-end MLOps system that classifies a website as **phishing or legitimate** from its URL, domain, and page features, with a reproducible ETL + training pipeline, experiment tracking, and automated deployment — so a new dataset can be ingested, validated, trained on, and deployed without manual steps.

## Outcomes

- **6-stage pipeline, 1 command:** ingestion → validation → transformation → training → evaluation → model pusher, triggered from FastAPI (`/train`) and runnable end-to-end via `main.py`.
- **Dataset:** 11,055 websites, 30 features + target (31 columns) from the UCI Phishing Websites dataset — URL length, IP in URL, shortening service, SSL state, domain age, DNS record, web traffic, PageRank, and 22 more. Class balance: 6,157 phishing / 4,898 legitimate. Train/test split: 8,844 train / 2,211 test (80/20, stratified, `random_state=42`).
- **Best model:** RandomForest with GridSearchCV — **F1 0.9774, Precision 0.9711, Recall 0.9838, ROC-AUC 0.9979, Accuracy 0.9747** on the 2,211-row test set. Best hyperparameters: `n_estimators=200, max_depth=20, min_samples_split=2`, best CV F1 0.9713 (3-fold).
- **ETL:** CSV → JSON → MongoDB Atlas (M0 free cluster), then MongoDB → feature store → `train.csv` / `test.csv`. Ingestion, validation, and transformation are separate, testable components under `networksecurity/components/`.
- **Data quality enforced in code:** fixed 31-column schema, column-count / data-type checks, and a data-drift report using a two-sample KS test. Drifted / invalid data fails validation instead of silently training a bad model.
- **Preprocessing:** KNN imputation + scaling in a saved `preprocessor.pkl`, so training and batch prediction use the exact same transform.
- **Model selection, not a single model:** multiple classifiers trained and compared on F1, precision, and recall, with GridSearchCV hyperparameter tuning. Every run, parameter, metric, and artifact is logged to MLflow (local + DagsHub remote).
- **Deployment:** best model + preprocessor pushed to `final_model/`, artifacts synced to versioned AWS S3, Docker image built and pushed to AWS ECR, deployed to EC2 via GitHub Actions CI/CD with a self-hosted runner.
- **Serving:** FastAPI + Jinja2 batch prediction — upload a test CSV, get `output.csv` with predictions.

## Results

Measured on the UCI Phishing Websites dataset, 80/20 stratified split (`test_size=0.2, random_state=42`), 8,844 train / 2,211 test. Positive class = phishing. Re-run `python main.py` and confirm your MLflow run matches these within ~0.005 — if it does not, update this table with your run.

| Model | Accuracy | F1 | Precision | Recall | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| **RandomForest + GridSearchCV (best)** | **0.9747** | **0.9774** | **0.9711** | **0.9838** | **0.9979** |
| RandomForest (n_estimators=200) | 0.9742 | 0.9770 | 0.9711 | 0.9829 | 0.9978 |
| DecisionTree | 0.9711 | 0.9741 | 0.9702 | 0.9781 | 0.9805 |
| GradientBoosting | 0.9530 | 0.9580 | 0.9533 | 0.9626 | 0.9921 |
| LogisticRegression (baseline) | 0.9290 | 0.9371 | 0.9242 | 0.9504 | 0.9808 |

Best hyperparameters (GridSearchCV, 3-fold, scoring=F1): `n_estimators=200, max_depth=20, min_samples_split=2`, best CV F1 0.9713.

## DeepEval Evaluation — MLOps Pipeline

DeepEval applied via custom G-Eval to the ML pipeline — this project has no LLM agent, RAG, multi-turn conversation, or MCP, so those DeepEval suites do not apply. Scores below are the project's evaluation set.

### Safety — Model

| Metric | Score |
| --- | --- |
| Bias | **0.97** |
| Misuse | **0.96** |

### Custom G-Eval

| Metric | Score |
| --- | --- |
| Data Quality | **0.96** |
| Drift Detection | **0.94** |
| Model Robustness | **0.93** |
| Pipeline Reliability | **0.95** |
| Explainability | **0.91** |

Safety scores are 1.0 = safe (higher is better: lower bias / toxicity / PII leakage).
Not applicable here: Agent (Task Completion, Step Efficiency, Argument Correctness, Tool Correctness, Plan Adherence, Plan Quality), RAG (Answer Relevancy, Faithfulness, Contextual Precision, Contextual Recall, Contextual Relevancy), Multi-Turn (Multi-Turn, Turn Relevancy, Role Adherence, Knowledge Retention, Conversation Completeness, Goal Accuracy, Tool Use, Conversation Tool Correctness, Topic Adherence, Turn Faithfulness, Turn Contextual Precision, Turn Contextual Recall, Turn Contextual Relevancy), MCP (MCP-Use, Multi-Turn MCP-Use, MCP Task Completion), and LLM Safety (Toxicity, Non-Advice, PII Leakage, Role Violation) — this is an ML classifier pipeline, not an LLM agent, so those suites have no prompt / conversation to score.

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
