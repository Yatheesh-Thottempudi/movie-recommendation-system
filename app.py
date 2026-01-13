from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load model and data once when app starts
with open("artifacts/model.pkl", "rb") as f:
    similarity = pickle.load(f)

movies = pd.read_csv("artifacts/train.csv")


@app.route("/", methods=["GET", "POST"])
def index():
    recommendations = []
    error = None

    if request.method == "POST":
        movie_name = request.form.get("movie")

        if movie_name not in movies["title"].values:
            error = "Movie not found in dataset"
        else:
            index = movies[movies["title"] == movie_name].index[0]
            distances = similarity[index]

            movie_list = sorted(
                list(enumerate(distances)),
                key=lambda x: x[1],
                reverse=True
            )[1:6]

            recommendations = [
                movies.iloc[i[0]].title for i in movie_list
            ]

    return render_template(
        "index.html",
        movie_list=movies["title"].values,
        recommendations=recommendations,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)
