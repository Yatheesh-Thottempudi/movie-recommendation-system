from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer


class TrainingPipeline:

    def run_pipeline(self):
        """
        Runs the complete training pipeline:
        Ingestion -> Transformation -> Model Training
        """

        print("🚀 Training pipeline started")

        # 1️⃣ Data Ingestion
        ingestion = DataIngestion()
        ingestion.initiate_data_ingestion()

        # 2️⃣ Data Transformation
        transformation = DataTransformation()
        X_train, _ = transformation.initiate_data_transformation(
            train_path="artifacts/train.csv",
            test_path="artifacts/test.csv"
        )

        # 3️⃣ Model Training
        trainer = ModelTrainer()
        trainer.train_model(X_train)

        print("🎉 Training pipeline completed successfully")


# ▶️ Run pipeline
if __name__ == "__main__":
    pipeline = TrainingPipeline()
    pipeline.run_pipeline()
