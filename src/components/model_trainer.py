import os
import pickle
from sklearn.metrics.pairwise import cosine_similarity


class ModelTrainer:

    def train_model(self, X_train):

        similarity_matrix = cosine_similarity(X_train)

        os.makedirs("artifacts", exist_ok=True)
        with open("artifacts/model.pkl", "wb") as f:
            pickle.dump(similarity_matrix, f)

        print("✅ Model trained and saved successfully")
        return similarity_matrix


if __name__ == "__main__":

    from src.components.data_transformation import DataTransformation

    transformer = DataTransformation()
    X_train, _ = transformer.initiate_data_transformation(
        "artifacts/train.csv",
        "artifacts/test.csv"
    )

    trainer = ModelTrainer()
    trainer.train_model(X_train)
