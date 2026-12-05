import os
import sys

import pandas as pd
from scipy.stats import ks_2samp

from networksecurity.constant.training_pipeline import SCHEMA_FILE_PATH
from networksecurity.entity.artifact_entity import (
    DataIngestionArtifact,
    DataValidationArtifact,
)
from networksecurity.entity.config_entity import DataValidationConfig
from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging
from networksecurity.utils.main_utils.utils import read_yaml_file, write_yaml_file


class DataValidation:
    def __init__(
        self,
        data_validation_config: DataValidationConfig,
        data_ingestion_artifact: DataIngestionArtifact,
    ):
        try:
            logging.info(f"{'>>' * 20} Data Validation {'<<' * 20}")
            self.data_validation_config = data_validation_config
            self.data_ingestion_artifact = data_ingestion_artifact
            self._schema_config = read_yaml_file(SCHEMA_FILE_PATH)
        except Exception as e:
            raise NetworkSecurityException(e, sys)

    @staticmethod
    def read_data(file_path) -> pd.DataFrame:
        try:
            return pd.read_csv(file_path)
        except Exception as e:
            raise NetworkSecurityException(e, sys)

    def validate_number_of_columns(self, dataframe: pd.DataFrame) -> bool:
        """Check 1: the dataframe has the same number of columns as the schema"""
        try:
            required_columns = len(self._schema_config["columns"])
            actual_columns = len(dataframe.columns)
            logging.info(f"Required columns: {required_columns}, dataframe has: {actual_columns}")
            return actual_columns == required_columns
        except Exception as e:
            raise NetworkSecurityException(e, sys)

    def is_numerical_column_exist(self, dataframe: pd.DataFrame) -> bool:
        """Check 2: every numerical column in the schema exists and holds numbers"""
        try:
            bad_columns = []
            for column in self._schema_config["numerical_columns"]:
                if column not in dataframe.columns:
                    bad_columns.append(column)
                elif not pd.api.types.is_numeric_dtype(dataframe[column]):
                    bad_columns.append(column)

            if bad_columns:
                logging.error(f"Numerical columns missing or not numeric: {bad_columns}")
                return False
            return True
        except Exception as e:
            raise NetworkSecurityException(e, sys)

    def detect_dataset_drift(self, base_df, current_df, threshold=0.05) -> bool:
        """Compare every column of the two dataframes, save a report.
        Returns True if NO drift was found, False if any column drifted."""
        try:
            no_drift = True
            report = {}

            for column in base_df.columns:
                result = ks_2samp(base_df[column], current_df[column])

                if result.pvalue >= threshold:
                    drift_found = False   # same distribution
                else:
                    drift_found = True    # distribution changed
                    no_drift = False

                report[column] = {
                    "p_value": float(result.pvalue),
                    "drift_found": drift_found,
                }

            # write_yaml_file creates the folder itself
            write_yaml_file(
                file_path=self.data_validation_config.drift_report_file_path,
                content=report,
            )
            return no_drift
        except Exception as e:
            raise NetworkSecurityException(e, sys)

    def initiate_data_validation(self) -> DataValidationArtifact:
        try:
            train_file_path = self.data_ingestion_artifact.training_file_path
            test_file_path = self.data_ingestion_artifact.testing_file_path

            # read the data
            train_dataframe = self.read_data(train_file_path)
            test_dataframe = self.read_data(test_file_path)

            # run the checks
            train_columns_ok = self.validate_number_of_columns(train_dataframe)
            test_columns_ok = self.validate_number_of_columns(test_dataframe)
            train_numeric_ok = self.is_numerical_column_exist(train_dataframe)
            test_numeric_ok = self.is_numerical_column_exist(test_dataframe)

            if not train_columns_ok:
                logging.error("Train dataframe does not have all columns")
            if not test_columns_ok:
                logging.error("Test dataframe does not have all columns")
            if not train_numeric_ok:
                logging.error("Train dataframe has missing or non-numeric numerical columns")
            if not test_numeric_ok:
                logging.error("Test dataframe has missing or non-numeric numerical columns")

            validation_status = all(
                [train_columns_ok, test_columns_ok, train_numeric_ok, test_numeric_ok]
            )

            if validation_status:
                # drift runs only when the column checks passed
                no_drift = self.detect_dataset_drift(
                    base_df=train_dataframe, current_df=test_dataframe
                )
                if not no_drift:
                    logging.warning("Data drift found, see the drift report")

                os.makedirs(self.data_validation_config.validated_dir, exist_ok=True)
                train_dataframe.to_csv(
                    self.data_validation_config.valid_train_file_path, index=False, header=True
                )
                test_dataframe.to_csv(
                    self.data_validation_config.valid_test_file_path, index=False, header=True
                )

                data_validation_artifact = DataValidationArtifact(
                    validation_status=True,
                    valid_train_file_path=self.data_validation_config.valid_train_file_path,
                    valid_test_file_path=self.data_validation_config.valid_test_file_path,
                    invalid_train_file_path=None,
                    invalid_test_file_path=None,
                    drift_report_file_path=self.data_validation_config.drift_report_file_path,
                )
            else:
                # failed: keep the files in the invalid folder, no drift report
                os.makedirs(self.data_validation_config.invalid_dir, exist_ok=True)
                train_dataframe.to_csv(
                    self.data_validation_config.invalid_train_file_path, index=False, header=True
                )
                test_dataframe.to_csv(
                    self.data_validation_config.invalid_test_file_path, index=False, header=True
                )

                data_validation_artifact = DataValidationArtifact(
                    validation_status=False,
                    valid_train_file_path=None,
                    valid_test_file_path=None,
                    invalid_train_file_path=self.data_validation_config.invalid_train_file_path,
                    invalid_test_file_path=self.data_validation_config.invalid_test_file_path,
                    drift_report_file_path=None,
                )

            logging.info(f"Data validation artifact: {data_validation_artifact}")
            return data_validation_artifact
        except Exception as e:
            raise NetworkSecurityException(e, sys)