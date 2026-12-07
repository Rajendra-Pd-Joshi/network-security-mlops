"""
Config classes. They only build names and paths, they do not create folders
or read data. The components create the folders later when they run.

Folder tree created by one pipeline run:

artifacts/
└── 12_03_2026_14_30_05/                  <- one folder per run (timestamp)
    └── data_ingestion/
        ├── feature_store/
        │   └── phisingData.csv           <- raw data exported from MongoDB
        └── ingested/
            ├── train.csv                 <- 80% of the rows
            └── test.csv                  <- 20% of the rows
"""

import os
from datetime import datetime

from networksecurity.constant import training_pipeline


class TrainingPipelineConfig:
    """Creates the run folder name. Every stage saves its output inside it."""

    def __init__(self, timestamp=None):
        # take the time when the object is created, not when the file is imported
        if timestamp is None:
            timestamp = datetime.now()

        self.timestamp: str = timestamp.strftime("%m_%d_%Y_%H_%M_%S")
        self.pipeline_name: str = training_pipeline.PIPELINE_NAME
        self.artifact_root_dir: str = training_pipeline.ARTIFACT_DIR_NAME

        # artifacts/12_03_2026_14_30_05
        self.artifact_dir: str = os.path.join(self.artifact_root_dir, self.timestamp)


class DataIngestionConfig:
    """Folders, file paths and settings for the data ingestion stage."""

    def __init__(self, training_pipeline_config: TrainingPipelineConfig):
        # artifacts/<timestamp>/data_ingestion
        self.data_ingestion_dir: str = os.path.join(
            training_pipeline_config.artifact_dir,
            training_pipeline.DATA_INGESTION_DIR_NAME,
        )

        # artifacts/<timestamp>/data_ingestion/feature_store
        self.feature_store_dir: str = os.path.join(
            self.data_ingestion_dir,
            training_pipeline.DATA_INGESTION_FEATURE_STORE_DIR_NAME,
        )

        # artifacts/<timestamp>/data_ingestion/ingested
        self.ingested_dir: str = os.path.join(
            self.data_ingestion_dir,
            training_pipeline.DATA_INGESTION_INGESTED_DIR_NAME,
        )

        # full file paths
        self.feature_store_file_path: str = os.path.join(
            self.feature_store_dir, training_pipeline.RAW_DATA_FILE_NAME
        )
        self.training_file_path: str = os.path.join(
            self.ingested_dir, training_pipeline.TRAIN_FILE_NAME
        )
        self.testing_file_path: str = os.path.join(
            self.ingested_dir, training_pipeline.TEST_FILE_NAME
        )

        # settings
        self.test_size_ratio: float = training_pipeline.DATA_INGESTION_TEST_SIZE_RATIO
        self.database_name: str = training_pipeline.DATA_INGESTION_DATABASE_NAME
        self.collection_name: str = training_pipeline.DATA_INGESTION_COLLECTION_NAME


class DataValidationConfig:
    def __init__(self, training_pipeline_config: TrainingPipelineConfig):
        # artifacts/<timestamp>/data_validation
        self.data_validation_dir: str = os.path.join(
            training_pipeline_config.artifact_dir,
            training_pipeline.DATA_VALIDATION_DIR_NAME,
        )

        # artifacts/<timestamp>/data_validation/validated
        self.validated_dir: str = os.path.join(
            self.data_validation_dir, training_pipeline.DATA_VALIDATION_VALID_DIR
        )

        # artifacts/<timestamp>/data_validation/invalid
        self.invalid_dir: str = os.path.join(
            self.data_validation_dir, training_pipeline.DATA_VALIDATION_INVALID_DIR
        )

        # artifacts/<timestamp>/data_validation/validated/train.csv and test.csv
        self.valid_train_file_path: str = os.path.join(
            self.validated_dir, training_pipeline.TRAIN_FILE_NAME
        )
        self.valid_test_file_path: str = os.path.join(
            self.validated_dir, training_pipeline.TEST_FILE_NAME
        )

        # artifacts/<timestamp>/data_validation/invalid/train.csv and test.csv
        self.invalid_train_file_path: str = os.path.join(
            self.invalid_dir, training_pipeline.TRAIN_FILE_NAME
        )
        self.invalid_test_file_path: str = os.path.join(
            self.invalid_dir, training_pipeline.TEST_FILE_NAME
        )

        # artifacts/<timestamp>/data_validation/drift_report
        self.drift_report_dir: str = os.path.join(
            self.data_validation_dir, training_pipeline.DATA_VALIDATION_DRIFT_REPORT_DIR
        )

        # artifacts/<timestamp>/data_validation/drift_report/report.yaml
        self.drift_report_file_path: str = os.path.join(
            self.drift_report_dir, training_pipeline.DATA_VALIDATION_DRIFT_REPORT_FILE_NAME
        )


class DataTransformationConfig:
    """Folders and file paths for the data transformation stage."""

    def __init__(self, training_pipeline_config: TrainingPipelineConfig):
        # artifacts/<timestamp>/data_transformation
        self.data_transformation_dir: str = os.path.join(
            training_pipeline_config.artifact_dir,
            training_pipeline.DATA_TRANSFORMATION_DIR_NAME,
        )

        # .../data_transformation/transformed
        self.transformed_data_dir: str = os.path.join(
            self.data_transformation_dir,
            training_pipeline.DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR_NAME,
        )

        # .../data_transformation/transformed_object
        self.transformed_object_dir: str = os.path.join(
            self.data_transformation_dir,
            training_pipeline.DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR_NAME,
        )

        # full file paths
        self.transformed_train_file_path: str = os.path.join(
            self.transformed_data_dir, training_pipeline.TRANSFORMED_TRAIN_FILE_NAME
        )
        self.transformed_test_file_path: str = os.path.join(
            self.transformed_data_dir, training_pipeline.TRANSFORMED_TEST_FILE_NAME
        )
        self.transformed_object_file_path: str = os.path.join(
            self.transformed_object_dir, training_pipeline.PREPROCESSING_OBJECT_FILE_NAME
        )


class ModelTrainerConfig:
    """Folders, file paths and quality limits for the model trainer stage."""

    def __init__(self, training_pipeline_config: TrainingPipelineConfig):
        # artifacts/<timestamp>/model_trainer
        self.model_trainer_dir: str = os.path.join(
            training_pipeline_config.artifact_dir,
            training_pipeline.MODEL_TRAINER_DIR_NAME,
        )

        # .../model_trainer/trained_model
        self.trained_model_dir: str = os.path.join(
            self.model_trainer_dir,
            training_pipeline.MODEL_TRAINER_TRAINED_MODEL_DIR_NAME,
        )

        # .../model_trainer/trained_model/model.pkl
        self.trained_model_file_path: str = os.path.join(
            self.trained_model_dir,
            training_pipeline.MODEL_TRAINER_TRAINED_MODEL_FILE_NAME,
        )

        # quality limits
        self.expected_score: float = training_pipeline.MODEL_TRAINER_EXPECTED_SCORE
        self.overfitting_underfitting_threshold: float = (
            training_pipeline.MODEL_TRAINER_OVERFITTING_UNDERFITTING_THRESHOLD
        )