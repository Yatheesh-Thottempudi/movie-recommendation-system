import pandas as pd
import ast
import os
import pickle
from sklearn.feature_extraction.text import CountVectorizer


class DataTransformation:

    def initiate_data_transformation(self, train_path, test_path):
        """
        This method:
        1. Loads train and test data
        2. Extracts cast and director
        3. Creates tags feature
        4. Fits CountVectorizer
        5. Saves ONLY the preprocessor
        """

        # 1️⃣ Load train and test CSV files
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)

        # 2️⃣ Function to extract cast names
        def extract_cast(text):
            cast_names = []
            for item in ast.literal_eval(text):
                cast_names.append(item["name"].replace(" ", ""))
            return cast_names

        # 3️⃣ Function to extract director name
        def extract_director(text):
            for item in ast.literal_eval(text):
                if item["job"] == "Director":
                    return item["name"].replace(" ", "")
            return ""

        # 4️⃣ Apply cast extraction
        train_df["cast"] = train_df["cast"].apply(extract_cast)
        test_df["cast"] = test_df["cast"].apply(extract_cast)

        # 5️⃣ Apply director extraction
        train_df["director"] = train_df["crew"].apply(extract_director)
        test_df["director"] = test_df["crew"].apply(extract_director)

        # 6️⃣ Create tags column (cast + director)
        train_df["tags"] = train_df["cast"] + train_df["director"].apply(lambda x: [x])
        test_df["tags"] = test_df["cast"] + test_df["director"].apply(lambda x: [x])

        # 7️⃣ Convert list of words to lowercase sentence
        train_df["tags"] = train_df["tags"].apply(lambda x: " ".join(x).lower())
        test_df["tags"] = test_df["tags"].apply(lambda x: " ".join(x).lower())

        # 8️⃣ Create and fit preprocessor
        vectorizer = CountVectorizer(max_features=5000, stop_words="english")
        X_train = vectorizer.fit_transform(train_df["tags"])
        X_test = vectorizer.transform(test_df["tags"])

        # 9️⃣ Save ONLY the preprocessor
        os.makedirs("artifacts", exist_ok=True)
        with open("artifacts/preprocessor.pkl", "wb") as f:
            pickle.dump(vectorizer, f)

        print("✅ Data transformation completed")
        print("✅ Preprocessor saved at artifacts/preprocessor.pkl")

        return X_train, X_test


# 🔽 THIS PART MAKES THE FILE EXECUTABLE
if __name__ == "__main__":

    # Paths from data_ingestion output
    train_path = "artifacts/train.csv"
    test_path = "artifacts/test.csv"

    transformer = DataTransformation()
    X_train, X_test = transformer.initiate_data_transformation(
        train_path=train_path,
        test_path=test_path
    )

    print("Train feature shape:", X_train.shape)
    print("Test feature shape:", X_test.shape)
