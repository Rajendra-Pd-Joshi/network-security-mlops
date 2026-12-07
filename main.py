from networksecurity.pipeline.training_pipeline import TrainingPipeline

if __name__ == "__main__":
    model_trainer_artifact = TrainingPipeline().run_pipeline()
    print(model_trainer_artifact)