"""
Artifact classes. An artifact is the output of one stage, handed to the next stage.
It only holds file paths, no logic.
"""

from dataclasses import dataclass


@dataclass
class DataIngestionArtifact:
    training_file_path: str   # ingested/train.csv
    testing_file_path: str    # ingested/test.csv

@dataclass
class DataValidationArtifact:
    validation_status: bool
    valid_train_file_path: str
    valid_test_file_path: str
    invalid_train_file_path: str
    invalid_test_file_path: str
    drift_report_file_path: str