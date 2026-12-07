import sys

from networksecurity.exception.exception import NetworkSecurityException


class NetworkModel:
    """Holds the preprocessor and the trained model together.
    Raw data goes in, the preprocessor transforms it, the model predicts."""

    def __init__(self, preprocessor, model):
        try:
            self.preprocessor = preprocessor
            self.model = model
        except Exception as e:
            raise NetworkSecurityException(e, sys)

    def predict(self, x):
        try:
            x_transformed = self.preprocessor.transform(x)
            return self.model.predict(x_transformed)
        except Exception as e:
            raise NetworkSecurityException(e, sys)