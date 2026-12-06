import sys

import numpy as np
import pandas as pd
from imblearn.combine import SMOTETomek
from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from networksecurity.constant.training_pipeline import (
    DATA_TRANSFORMATION_IMPUTER_PARAMS,
    DATA_TRANSFORMATION_TARGET_VALUE_MAP,
    TARGET_COLUMN,
)
from networksecurity.entity.artifact_entity import (
    DataTransformationArtifact,
    DataValidationArtifact,
)
from networksecurity.entity.config_entity import DataTransformationConfig
from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging
from networksecurity.utils.main_utils.utils import save_numpy_array_data, save_object


class DataTransformation:
    def __init__(
        self,
        data_validation_artifact: DataValidationArtifact,
        data_transformation_config: DataTransformationConfig,
    ):
        try:
            logging.info(f"{'>>' * 20} Data Transformation {'<<' * 20}")
            self.data_validation_artifact = data_validation_artifact
            self.data_transformation_config = data_transformation_config
        except Exception as e:
            raise NetworkSecurityException(e, sys)

    @staticmethod
    def read_data(file_path) -> pd.DataFrame:
        try:
            return pd.read_csv(file_path)
        except Exception as e:
            raise NetworkSecurityException(e, sys)

    def get_data_transformer_object(self) -> Pipeline:
        """Build the preprocessing pipeline: KNN imputer, then robust scaler.
        It is only built here, not fitted. Fitting happens in initiate_data_transformation."""
        logging.info("Entered get_data_transformer_object")
        try:
            imputer = KNNImputer(**DATA_TRANSFORMATION_IMPUTER_PARAMS)
            logging.info(f"KNNImputer created with params: {DATA_TRANSFORMATION_IMPUTER_PARAMS}")

            processor = Pipeline(
                steps=[
                    ("imputer", imputer),         # 1. fill missing values
                    ("scaler", RobustScaler()),   # 2. scale using median and IQR (robust to outliers)
                ]
            )
            return processor
        except Exception as e:
            raise NetworkSecurityException(e, sys)

    def initiate_data_transformation(self) -> DataTransformationArtifact:
        logging.info("Entered initiate_data_transformation")
        try:
            # ---------- 1. read the validated data ----------
            train_df = self.read_data(self.data_validation_artifact.valid_train_file_path)
            test_df = self.read_data(self.data_validation_artifact.valid_test_file_path)
            logging.info(f"Read train {train_df.shape} and test {test_df.shape}")

            # ---------- 2. split into input features and target ----------
            input_feature_train_df = train_df.drop(columns=[TARGET_COLUMN])
            target_feature_train_df = train_df[TARGET_COLUMN]

            input_feature_test_df = test_df.drop(columns=[TARGET_COLUMN])
            target_feature_test_df = test_df[TARGET_COLUMN]

            # ---------- 3. target value mapping (-1 becomes 0) ----------
            target_feature_train_df = target_feature_train_df.replace(DATA_TRANSFORMATION_TARGET_VALUE_MAP)
            target_feature_test_df = target_feature_test_df.replace(DATA_TRANSFORMATION_TARGET_VALUE_MAP)
            logging.info(f"Train target values after mapping: {sorted(target_feature_train_df.unique())}")

            # ---------- 4. preprocessing: fit on train only ----------
            preprocessor = self.get_data_transformer_object()
            preprocessor_object = preprocessor.fit(input_feature_train_df)

            transformed_input_train_feature = preprocessor_object.transform(input_feature_train_df)
            transformed_input_test_feature = preprocessor_object.transform(input_feature_test_df)
            logging.info("Preprocessor fitted on train and applied to train and test")

            # ---------- 5. balance the classes: SMOTETomek on train only ----------
            smt = SMOTETomek(random_state=42)
            before = len(target_feature_train_df)
            transformed_input_train_feature, target_feature_train_df = smt.fit_resample(
                transformed_input_train_feature, target_feature_train_df
            )
            logging.info(f"SMOTETomek on train: {before} rows became {len(target_feature_train_df)} rows")

            # ---------- 6. join input features and target into one array per split ----------
            train_arr = np.c_[transformed_input_train_feature, np.array(target_feature_train_df)]
            test_arr = np.c_[transformed_input_test_feature, np.array(target_feature_test_df)]
            logging.info(f"Final arrays: train {train_arr.shape}, test {test_arr.shape}")

            # ---------- 7. save arrays and the fitted preprocessor ----------
            save_numpy_array_data(self.data_transformation_config.transformed_train_file_path, train_arr)
            save_numpy_array_data(self.data_transformation_config.transformed_test_file_path, test_arr)
            save_object(self.data_transformation_config.transformed_object_file_path, preprocessor_object)
            logging.info("Saved train.npy, test.npy and preprocessing.pkl")

            # ---------- 8. return the artifact ----------
            data_transformation_artifact = DataTransformationArtifact(
                transformed_object_file_path=self.data_transformation_config.transformed_object_file_path,
                transformed_train_file_path=self.data_transformation_config.transformed_train_file_path,
                transformed_test_file_path=self.data_transformation_config.transformed_test_file_path,
            )
            logging.info(f"Data transformation artifact: {data_transformation_artifact}")
            return data_transformation_artifact
        except Exception as e:
            raise NetworkSecurityException(e, sys)