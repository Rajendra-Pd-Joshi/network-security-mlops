"""
Constants for the training pipeline.

Rules for this file:
  - fixed values only (no imports, no logic)
  - every data ingestion constant starts with DATA_INGESTION_
  - names ending in _DIR_NAME are folder names, names ending in _FILE_NAME are file names
"""

# ---------------------------------------------------------------
# Common constants (used by every stage)
# ---------------------------------------------------------------
import os


TARGET_COLUMN: str = "Result"            # the column we will predict later
PIPELINE_NAME: str = "NetworkSecurity"
ARTIFACT_DIR_NAME: str = "artifacts"     # root folder where every run saves its outputs
RAW_DATA_FILE_NAME: str = "phisingData.csv"
TRAIN_FILE_NAME: str = "train.csv"
TEST_FILE_NAME: str = "test.csv"
SCHEMA_FILE_PATH = os.path.join('data_schema', 'schema.yaml')  # schema file path

# ---------------------------------------------------------------
# Data ingestion constants
# ---------------------------------------------------------------
DATA_INGESTION_DATABASE_NAME: str = "RAJUAI"          # MongoDB database
DATA_INGESTION_COLLECTION_NAME: str = "NetworkData"   # MongoDB collection
DATA_INGESTION_DIR_NAME: str = "data_ingestion"
DATA_INGESTION_FEATURE_STORE_DIR_NAME: str = "feature_store"  # raw copy of the MongoDB data
DATA_INGESTION_INGESTED_DIR_NAME: str = "ingested"            # train.csv and test.csv
DATA_INGESTION_TEST_SIZE_RATIO: float = 0.2   # 0.2 = 20% of rows go to test, 80% to train



"""
Data validation related constat start with DATA_VALIDATION var name 
"""

DATA_VALIDATION_DIR_NAME: str = "data_validation"
DATA_VALIDATION_VALID_DIR: str = "validated"
DATA_VALIDATION_INVALID_DIR: str = "invalid"
DATA_VALIDATION_DRIFT_REPORT_DIR: str = "drift_report"
DATA_VALIDATION_DRIFT_REPORT_FILE_NAME: str = "report.yaml"


"""
Data transformation related constants start with DATA_TRANSFORMATION_
"""

DATA_TRANSFORMATION_DIR_NAME: str = "data_transformation"
DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR_NAME: str = "transformed"            # holds train.npy and test.npy
DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR_NAME: str = "transformed_object"   # holds preprocessing.pkl

PREPROCESSING_OBJECT_FILE_NAME: str = "preprocessing.pkl"
TRANSFORMED_TRAIN_FILE_NAME: str = "train.npy"
TRANSFORMED_TEST_FILE_NAME: str = "test.npy"

# target value mapping: the target column holds -1 and 1, the model needs 0 and 1
DATA_TRANSFORMATION_TARGET_VALUE_MAP: dict = {-1: 0}

# parameters for the KNN imputer (fills missing values using the 3 nearest rows)
DATA_TRANSFORMATION_IMPUTER_PARAMS: dict = {
    "missing_values": float("nan"),
    "n_neighbors": 3,
    "weights": "uniform",
}


"""
Model trainer related constants start with MODEL_TRAINER_
"""

MODEL_TRAINER_DIR_NAME: str = "model_trainer"
MODEL_TRAINER_TRAINED_MODEL_DIR_NAME: str = "trained_model"
MODEL_TRAINER_TRAINED_MODEL_FILE_NAME: str = "model.pkl"
MODEL_TRAINER_EXPECTED_SCORE: float = 0.6                          # minimum test F1 we accept
MODEL_TRAINER_OVERFITTING_UNDERFITTING_THRESHOLD: float = 0.05     # max gap between train and test F1

# the best model is also copied here (outside artifacts) for the prediction app
FINAL_MODEL_DIR_NAME: str = "final_model"



# MLflow experiment tracking
MLFLOW_TRACKING_URI: str = "sqlite:///mlflow.db"   # local database file in the project root
MLFLOW_EXPERIMENT_NAME: str = "NetworkSecurity"



"""
AWS S3 related constants
"""
TRAINING_BUCKET_NAME: str = "networksecurity-pipeline"     # the bucket you created above
S3_ARTIFACTS_PREFIX: str = "artifacts"
S3_FINAL_MODEL_PREFIX: str = "final_model"
ENABLE_S3_SYNC: bool = True                        # set to False to run the pipeline without AWS