import pickle
import pandas as pd
import numpy as np


class PredictPipeline:

    def __init__(self):
        # Load trained similarity model
        with open("artifacts/model.pkl", "rb") as f:
            self.similarity = pickle.load(f)

        # Load movie data (used for titles & indexing)
        self.movies = pd.read_csv("artifacts/train.csv")

    def recommend(self, movie_title, top_n=5):
        """
        Recommend top N similar movies for a given movie title
        """

        # Check if movie exists
        if movie_title not in self.movies["title"].values:
            return f"❌ Movie '{movie_title}' not found in dataset"

        # Get index of the movie
        index = self.movies[self.movies["title"] == movie_title].index[0]

        # Get similarity scores
        distances = self.similarity[index]

        # Sort movies by similarity score
        movie_list = sorted(
            list(enumerate(distances)),
            key=lambda x: x[1],
            reverse=True
        )[1:top_n + 1]

        # Fetch recommended movie titles
        recommendations = [
            self.movies.iloc[i[0]].title for i in movie_list
        ]

        return recommendations


# ▶️ Run prediction pipeline directly
if __name__ == "__main__":

    predictor = PredictPipeline()

    movie_name = "Avatar"   # change this to test
    result = predictor.recommend(movie_name, top_n=5)

    print(f"\n🎬 Recommendations for '{movie_name}':")
    for movie in result:
        print(movie)
