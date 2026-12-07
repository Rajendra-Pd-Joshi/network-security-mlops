import os
import pickle
import sys

import numpy as np
import yaml

from networksecurity.exception.exception import NetworkSecurityException
from sklearn.model_selection import GridSearchCV
from networksecurity.logging.logger import logging

def read_yaml_file(file_path: str) -> dict:
    """Read a YAML file and return its content as a dictionary"""
    try:
        with open(file_path, "r") as yaml_file:
            return yaml.safe_load(yaml_file)
    except Exception as e:
        raise NetworkSecurityException(e, sys)


def write_yaml_file(file_path: str, content: object, replace: bool = False) -> None:
    """Save a Python object as a YAML file, creating the folder if needed"""
    try:
        if replace and os.path.exists(file_path):
            os.remove(file_path)

        folder_path = os.path.dirname(file_path)
        if folder_path:
            os.makedirs(folder_path, exist_ok=True)

        with open(file_path, "w") as yaml_file:
            yaml.dump(content, yaml_file)
    except Exception as e:
        raise NetworkSecurityException(e, sys)


def save_numpy_array_data(file_path: str, array: np.ndarray) -> None:
    """Save a numpy array to a .npy file"""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "wb") as file_obj:
            np.save(file_obj, array)
    except Exception as e:
        raise NetworkSecurityException(e, sys)


def load_numpy_array_data(file_path: str) -> np.ndarray:
    """Load a numpy array from a .npy file"""
    try:
        with open(file_path, "rb") as file_obj:
            return np.load(file_obj)
    except Exception as e:
        raise NetworkSecurityException(e, sys)


def save_object(file_path: str, obj: object) -> None:
    """Save any Python object (for example a fitted preprocessor) as a pickle file"""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "wb") as file_obj:
            pickle.dump(obj, file_obj)
    except Exception as e:
        raise NetworkSecurityException(e, sys)


def load_object(file_path: str) -> object:
    """Load a Python object from a pickle file"""
    try:
        if not os.path.exists(file_path):
            raise Exception(f"The file {file_path} does not exist")
        with open(file_path, "rb") as file_obj:
            return pickle.load(file_obj)
    except Exception as e:
        raise NetworkSecurityException(e, sys)



def evaluate_models(X_train, y_train, models: dict, params: dict):
    """Tune every model with grid search.
    Returns two dictionaries: the cross-validated F1 score of each model, and each tuned model."""
    try:
        report = {}
        fitted_models = {}

        for model_name, model in models.items():
            grid_search = GridSearchCV(model, params[model_name], cv=3, scoring="f1")
            grid_search.fit(X_train, y_train)

            report[model_name] = grid_search.best_score_
            fitted_models[model_name] = grid_search.best_estimator_
            logging.info(
                f"{model_name}: cross-validated F1 = {grid_search.best_score_:.4f}, "
                f"best params = {grid_search.best_params_}"
            )

        return report, fitted_models
    except Exception as e:
        raise NetworkSecurityException(e, sys)