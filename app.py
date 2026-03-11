import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from recommender import MovieRecommender


BASE_DIR = Path(__file__).resolve().parent
ARCHIVE_DATASET = BASE_DIR / "data" / "archive" / "movies_metadata.csv"
DEFAULT_DATASET = ARCHIVE_DATASET if ARCHIVE_DATASET.exists() else BASE_DIR / "data" / "movies.csv"

app = Flask(__name__, template_folder="templates", static_folder="static")
recommender = MovieRecommender(DEFAULT_DATASET)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/movies")
def movies():
    query = request.args.get("q", "").strip()
    if query:
        return jsonify({"movies": recommender.search_titles(query)})
    return jsonify({"movies": recommender.get_all_titles()[:20]})


@app.route("/api/recommendations")
def recommendations():
    title = request.args.get("title", "").strip()
    limit = request.args.get("limit", default=5, type=int)
    model = request.args.get("model", default="kmeans").strip().lower()

    if not title:
        return jsonify({"error": "Query parameter 'title' is required."}), 400

    try:
        results = recommender.get_recommendations(title, limit, model=model)
        movie = recommender.get_movie_details(title)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 404

    return jsonify({"title": title, "movie": movie, "model": model, "recommendations": results})


@app.route("/api/dashboard")
def dashboard():
    return jsonify(recommender.get_dashboard_summary())


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
