from networksecurity.entity.config_entity import TrainingPipelineConfig, DataIngestionConfig

pipeline_config = TrainingPipelineConfig()
ingestion_config = DataIngestionConfig(pipeline_config)
print(ingestion_config.__dict__)