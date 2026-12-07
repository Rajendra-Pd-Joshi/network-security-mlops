import os
import sys
import mlflow

from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from networksecurity.constant.training_pipeline import FINAL_MODEL_DIR_NAME
from networksecurity.entity.artifact_entity import (
    DataTransformationArtifact,
    ModelTrainerArtifact,
)
from networksecurity.entity.config_entity import ModelTrainerConfig
from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging
from networksecurity.utils.main_utils.utils import (
    evaluate_models,
    load_numpy_array_data,
    load_object,
    save_object,
)
from networksecurity.utils.ml_utils.metric.classification_metric import get_classification_score
from networksecurity.utils.ml_utils.model.estimator import NetworkModel


import mlflow
import mlflow.sklearn

from networksecurity.constant.training_pipeline import (
    FINAL_MODEL_DIR_NAME,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
)

class ModelTrainer:
    def __init__(
        self,
        model_trainer_config: ModelTrainerConfig,
        data_transformation_artifact: DataTransformationArtifact,
    ):
        try:
            logging.info(f"{'>>' * 20} Model Trainer {'<<' * 20}")
            self.model_trainer_config = model_trainer_config
            self.data_transformation_artifact = data_transformation_artifact
        except Exception as e:
            raise NetworkSecurityException(e, sys)

    def track_experiment(self, best_model_name, best_model, model_report, train_metric, test_metric):
        """Log the best model, its settings and all scores to MLflow. A tracking problem only logs a warning, so it never stops the pipeline."""
        try:
            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
            mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

            with mlflow.start_run(run_name=best_model_name):
                # which model won and with what settings
                mlflow.log_param("best_model_name", best_model_name)
                mlflow.log_params(best_model.get_params())

                # cross-validated F1 of every model we tried
                for model_name, score in model_report.items():
                    mlflow.log_metric(f"cv_f1_{model_name.replace(' ', '_')}", score)

                # metrics of the best model on train and test
                mlflow.log_metric("train_f1_score", train_metric.f1_score)
                mlflow.log_metric("train_precision", train_metric.precision_score)
                mlflow.log_metric("train_recall", train_metric.recall_score)
                mlflow.log_metric("test_f1_score", test_metric.f1_score)
                mlflow.log_metric("test_precision", test_metric.precision_score)
                mlflow.log_metric("test_recall", test_metric.recall_score)

                # the trained model itself
                mlflow.sklearn.log_model(best_model, name="model")

            logging.info("Logged the run to MLflow")
        except Exception as e:
            logging.warning(f"MLflow tracking failed, continuing without it: {e}")

        

    def train_model(self, X_train, y_train, X_test, y_test) -> ModelTrainerArtifact:
        try:
            # ---------- 1. the models to try and the settings to search ----------
            models = {
                "Logistic Regression": LogisticRegression(max_iter=1000),
                "K-Neighbors": KNeighborsClassifier(),
                "Decision Tree": DecisionTreeClassifier(random_state=42),
                "Random Forest": RandomForestClassifier(random_state=42),
                "AdaBoost": AdaBoostClassifier(random_state=42),
                "Gradient Boosting": GradientBoostingClassifier(random_state=42),
            }
            params = {
                "Logistic Regression": {"C": [0.1, 1, 10]},
                "K-Neighbors": {"n_neighbors": [3, 5, 7]},
                "Decision Tree": {"criterion": ["gini", "entropy"], "max_depth": [5, 10, None]},
                "Random Forest": {"n_estimators": [50, 100, 200]},
                "AdaBoost": {"learning_rate": [0.1, 0.5, 1.0], "n_estimators": [50, 100]},
                "Gradient Boosting": {
                    "learning_rate": [0.1, 0.05],
                    "n_estimators": [50, 100],
                    "subsample": [0.7, 0.85],
                },
            }

            # ---------- 2. tune every model, get its cross-validated F1 on the train data ----------
            model_report, fitted_models = evaluate_models(X_train, y_train, models, params)
            logging.info(f"Model report (cross-validated F1): {model_report}")

            # ---------- 3. pick the best model ----------
            best_model_name = max(model_report, key=model_report.get)
            best_model = fitted_models[best_model_name]
            logging.info(f"Best model: {best_model_name} with F1 {model_report[best_model_name]:.4f}")

            # ---------- 4. measure it on train and on the untouched test data ----------
            y_train_pred = best_model.predict(X_train)
            train_metric = get_classification_score(y_train, y_train_pred)

            y_test_pred = best_model.predict(X_test)
            test_metric = get_classification_score(y_test, y_test_pred)

            logging.info(f"Train metrics: {train_metric}")
            logging.info(f"Test metrics: {test_metric}")

            # ---------- 4b. track the experiment in MLflow ----------
            self.track_experiment(best_model_name, best_model, model_report, train_metric, test_metric)

            # ---------- 5. quality checks ----------
            if test_metric.f1_score < self.model_trainer_config.expected_score:
                raise Exception(
                    f"No best model found with score more than base score "
                    f"(test F1 {test_metric.f1_score:.4f} < expected {self.model_trainer_config.expected_score})"
                )

            gap = abs(train_metric.f1_score - test_metric.f1_score)
            if gap > self.model_trainer_config.overfitting_underfitting_threshold:
                logging.warning(f"Train and test F1 differ by {gap:.4f}, the model may be overfitting")

            # ---------- 6. wrap preprocessor + model and save ----------
            preprocessor = load_object(self.data_transformation_artifact.transformed_object_file_path)
            network_model = NetworkModel(preprocessor=preprocessor, model=best_model)

            save_object(self.model_trainer_config.trained_model_file_path, network_model)
            save_object(os.path.join(FINAL_MODEL_DIR_NAME, "model.pkl"), network_model)
            logging.info("Saved the network model in the artifacts folder and in final_model/")

            # ---------- 7. return the artifact ----------
            model_trainer_artifact = ModelTrainerArtifact(
                trained_model_file_path=self.model_trainer_config.trained_model_file_path,
                train_metric_artifact=train_metric,
                test_metric_artifact=test_metric,
            )
            logging.info(f"Model trainer artifact: {model_trainer_artifact}")
            return model_trainer_artifact
        except Exception as e:
            raise NetworkSecurityException(e, sys)

    def initiate_model_trainer(self) -> ModelTrainerArtifact:
        try:
            # load the arrays saved by data transformation
            train_arr = load_numpy_array_data(self.data_transformation_artifact.transformed_train_file_path)
            test_arr = load_numpy_array_data(self.data_transformation_artifact.transformed_test_file_path)
            logging.info(f"Loaded train {train_arr.shape} and test {test_arr.shape}")

            # last column is the target, the rest are the features
            X_train, y_train = train_arr[:, :-1], train_arr[:, -1].astype(int)
            X_test, y_test = test_arr[:, :-1], test_arr[:, -1].astype(int)

            return self.train_model(X_train, y_train, X_test, y_test)
        except Exception as e:
            raise NetworkSecurityException(e, sys)