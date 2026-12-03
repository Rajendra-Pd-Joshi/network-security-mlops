import os
import sys

import certifi
import numpy as np
import pandas as pd
import pymongo
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

from networksecurity.entity.artifact_entity import DataIngestionArtifact
from networksecurity.entity.config_entity import DataIngestionConfig
from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging

load_dotenv()

MONGO_DB_URL = os.getenv("MONGO_DB_URL")
ca = certifi.where()


class DataIngestion:
    def __init__(self, data_ingestion_config: DataIngestionConfig):
        try:
            self.data_ingestion_config = data_ingestion_config
        except Exception as e:
            raise NetworkSecurityException(e, sys)

    def export_collection_as_dataframe(self):
        """Step 1: read the data from MongoDB and return it as a DataFrame"""
        try:
            database_name = self.data_ingestion_config.database_name
            collection_name = self.data_ingestion_config.collection_name

            self.mongo_client = pymongo.MongoClient(MONGO_DB_URL, tlsCAFile=ca)
            collection = self.mongo_client[database_name][collection_name]

            df = pd.DataFrame(list(collection.find()))
            self.mongo_client.close()
            logging.info(f"Read {len(df)} rows from {database_name}.{collection_name}")

            # MongoDB adds _id to every document, it is not part of our data
            if "_id" in df.columns.to_list():
                df = df.drop(columns=["_id"])

            # replace the text 'na' with a real missing value
            df = df.replace({"na": np.nan})
            return df
        except Exception as e:
            raise NetworkSecurityException(e, sys)

    def export_data_into_feature_store(self, dataframe: pd.DataFrame):
        """Step 2: save the raw data as a CSV in the feature store folder"""
        try:
            feature_store_file_path = self.data_ingestion_config.feature_store_file_path

            # create the folder only (not the file path itself)
            os.makedirs(self.data_ingestion_config.feature_store_dir, exist_ok=True)

            dataframe.to_csv(feature_store_file_path, index=False, header=True)
            logging.info(f"Saved raw data to {feature_store_file_path}")
            return dataframe
        except Exception as e:
            raise NetworkSecurityException(e, sys)

    def split_data_as_train_test(self, dataframe: pd.DataFrame):
        """Steps 3 and 4: split into train and test, save both in the ingested folder"""
        try:
            train_set, test_set = train_test_split(
                dataframe,
                test_size=self.data_ingestion_config.test_size_ratio,
                random_state=42,  # same split every run
            )
            logging.info("Performed train test split on the dataframe")

            os.makedirs(self.data_ingestion_config.ingested_dir, exist_ok=True)

            train_set.to_csv(
                self.data_ingestion_config.training_file_path, index=False, header=True
            )
            test_set.to_csv(
                self.data_ingestion_config.testing_file_path, index=False, header=True
            )
            logging.info(
                f"Saved train ({len(train_set)} rows) and test ({len(test_set)} rows) files"
            )
        except Exception as e:
            raise NetworkSecurityException(e, sys)

    def initiate_data_ingestion(self):
        """Runs the three steps in order and returns the artifact"""
        try:
            dataframe = self.export_collection_as_dataframe()
            dataframe = self.export_data_into_feature_store(dataframe)
            self.split_data_as_train_test(dataframe)

            data_ingestion_artifact = DataIngestionArtifact(
                training_file_path=self.data_ingestion_config.training_file_path,
                testing_file_path=self.data_ingestion_config.testing_file_path,
            )
            return data_ingestion_artifact
        except Exception as e:
            raise NetworkSecurityException(e, sys)