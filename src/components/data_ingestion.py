import os
import pandas as pd
from sklearn.model_selection import train_test_split

class DataIngestion:
    def initiate_data_ingestion(self):

        # 1️⃣ Read raw data
        df = pd.read_csv("data/raw/dataset.csv")

        # 2️⃣ Create artifacts folder if not exists
        os.makedirs("artifacts", exist_ok=True)

        # 3️⃣ Split data
        train_df, test_df = train_test_split(
            df,
            test_size=0.2,
            random_state=42
        )

        # 4️⃣ Save to artifacts
        train_path = "artifacts/train.csv"
        test_path = "artifacts/test.csv"

        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)

        return train_path, test_path
if __name__ == "__main__":
    ingestion = DataIngestion()
    ingestion.initiate_data_ingestion()
