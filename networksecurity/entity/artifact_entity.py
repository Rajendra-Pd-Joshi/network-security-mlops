"""
Artifact classes. An artifact is the output of one stage, handed to the next stage.
It only holds file paths, no logic.
"""

from dataclasses import dataclass


@dataclass
class DataIngestionArtifact:
    training_file_path: str   # ingested/train.csv
    testing_file_path: str    # ingested/test.csv

from dataclasses import dataclass
from typing import Optional


@dataclass
class DataValidationArtifact:
    validation_status: bool
    valid_train_file_path: Optional[str]
    valid_test_file_path: Optional[str]
    invalid_train_file_path: Optional[str]
    invalid_test_file_path: Optional[str]
    drift_report_file_path: Optional[str]


@dataclass
class DataTransformationArtifact:
    transformed_object_file_path: str   # preprocessing.pkl
    transformed_train_file_path: str    # train.npy
    transformed_test_file_path: str     # test.npy


@dataclass
class ClassificationMetricArtifact:
    f1_score: float
    precision_score: float
    recall_score: float


@dataclass
class ModelTrainerArtifact:
    trained_model_file_path: str
    train_metric_artifact: ClassificationMetricArtifact
    test_metric_artifact: ClassificationMetricArtifact