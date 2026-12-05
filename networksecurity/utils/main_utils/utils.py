import os
import sys

import yaml

from networksecurity.exception.exception import NetworkSecurityException


def read_yaml_file(file_path: str) -> dict:
    """Read a YAML file and return its content as a dictionary"""
    try:
        with open(file_path, "r") as yaml_file:
            return yaml.safe_load(yaml_file)
    except Exception as e:
        raise NetworkSecurityException(e, sys)


def write_yaml_file(file_path: str, content: object, replace: bool = False) -> None:
    """Save a Python object (usually a dictionary) as a YAML file.
    Creates the folder if it does not exist.
    If replace is True, an existing file is deleted first."""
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