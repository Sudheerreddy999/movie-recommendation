from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler


@dataclass
class MovieRecommender:
    dataset_path: Path

    def __post_init__(self) -> None:
        self.dataset_path = Path(self.dataset_path)
        self.df = self._load_dataset()
        self._prepare_features()

    def _load_dataset(self) -> pd.DataFrame:
        df = pd.read_csv(self.dataset_path, low_memory=False)
        columns = {column.lower(): column for column in df.columns}

        title_col = self._find_column(columns, ["title", "movie_title", "name"])
        genres_col = self._find_column(columns, ["genres", "genre", "genres_list"])
        rating_col = self._find_column(columns, ["rating", "vote_average", "score"])
        popularity_col = self._find_column(columns, ["popularity", "vote_count", "views"])

        normalized = df.rename(
            columns={
                title_col: "title",
                genres_col: "genres",
                rating_col: "rating",
                popularity_col: "popularity",
            }
        ).copy()

        normalized["title"] = normalized["title"].astype(str).str.strip()
        normalized["genres"] = normalized["genres"].fillna("").astype(str)
        normalized["rating"] = pd.to_numeric(normalized["rating"], errors="coerce").fillna(0.0)
        normalized["popularity"] = pd.to_numeric(normalized["popularity"], errors="coerce").fillna(0.0)
        normalized = normalized[normalized["title"] != ""].drop_duplicates(subset=["title"]).reset_index(drop=True)
        normalized = normalized[(normalized["rating"] > 0) & (normalized["popularity"] > 0)].reset_index(drop=True)
        return normalized

    def _prepare_features(self) -> None:
        self.df["genre_tokens"] = self.df["genres"].apply(self._split_genres)
        self.df["genres"] = self.df["genre_tokens"].apply(lambda values: " | ".join(values))

        mlb = MultiLabelBinarizer()
        genre_matrix = mlb.fit_transform(self.df["genre_tokens"])
        genre_df = pd.DataFrame(genre_matrix, columns=mlb.classes_, index=self.df.index)

        scaler = StandardScaler()
        numeric = scaler.fit_transform(self.df[["rating", "popularity"]])
        numeric_df = pd.DataFrame(numeric, columns=["rating", "popularity"], index=self.df.index)

        self.features = pd.concat([genre_df, numeric_df], axis=1)
        n_clusters = max(2, min(6, len(self.df) // 4))
        if len(self.df) < 4:
            n_clusters = max(1, len(self.df))

        kmeans_model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        hierarchical_model = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")

        self.df["kmeans_cluster"] = kmeans_model.fit_predict(self.features)
        self.df["hierarchical_cluster"] = hierarchical_model.fit_predict(self.features)

        self.dataset_summary = self._build_dataset_summary()
        self.model_summaries = {
            "kmeans": self._build_cluster_summary("kmeans_cluster"),
            "hierarchical": self._build_cluster_summary("hierarchical_cluster"),
        }
        self.visualizations = {
            "pca": self._build_projection("pca"),
            "tsne": self._build_projection("tsne"),
        }

    def get_all_titles(self) -> list[str]:
        return sorted(self.df["title"].tolist())

    def search_titles(self, query: str, limit: int = 10) -> list[str]:
        if not query.strip():
            return []
        matches = self.df[self.df["title"].str.contains(query.strip(), case=False, na=False)]
        matches = matches.sort_values(["popularity", "rating"], ascending=[False, False])
        return matches["title"].head(limit).tolist()

    def get_recommendations(self, movie_title: str, limit: int = 5, model: str = "kmeans") -> list[dict]:
        model_column = self._model_column(model)
        title_lookup = self.df["title"].str.casefold()
        movie_title_clean = movie_title.strip().casefold()

        if movie_title_clean not in title_lookup.values:
            raise ValueError(f"'{movie_title}' is not available in the dataset.")

        target = self.df.loc[title_lookup == movie_title_clean].iloc[0]
        cluster_movies = self.df[self.df[model_column] == target[model_column]].copy()
        cluster_movies = cluster_movies[cluster_movies["title"].str.casefold() != movie_title_clean]
        if cluster_movies.empty and target["genre_tokens"]:
            primary_genres = set(target["genre_tokens"])
            cluster_movies = self.df[
                self.df["genre_tokens"].apply(lambda genres: bool(primary_genres.intersection(genres)))
            ].copy()
            cluster_movies = cluster_movies[cluster_movies["title"].str.casefold() != movie_title_clean]
        cluster_movies = cluster_movies.sort_values(["rating", "popularity"], ascending=[False, False])

        return (
            cluster_movies[
                ["title", "genres", "rating", "popularity", "kmeans_cluster", "hierarchical_cluster"]
            ]
            .head(max(1, limit))
            .rename(
                columns={
                    "kmeans_cluster": "kmeansCluster",
                    "hierarchical_cluster": "hierarchicalCluster",
                }
            )
            .assign(
                rating=lambda frame: frame["rating"].round(1),
                popularity=lambda frame: frame["popularity"].round(2),
            )
            .to_dict(orient="records")
        )

    def get_movie_details(self, movie_title: str) -> dict:
        title_lookup = self.df["title"].str.casefold()
        movie_title_clean = movie_title.strip().casefold()

        if movie_title_clean not in title_lookup.values:
            raise ValueError(f"'{movie_title}' is not available in the dataset.")

        target = self.df.loc[title_lookup == movie_title_clean].iloc[0]
        return {
            "title": target["title"],
            "genres": target["genres"],
            "rating": round(float(target["rating"]), 1),
            "popularity": round(float(target["popularity"]), 2),
            "kmeansCluster": int(target["kmeans_cluster"]),
            "hierarchicalCluster": int(target["hierarchical_cluster"]),
        }

    def get_dashboard_summary(self) -> dict:
        return {
            "dataset": self.dataset_summary,
            "models": self.model_summaries,
            "visualizations": self.visualizations,
        }

    def _build_dataset_summary(self) -> dict:
        top_genres = (
            pd.Series([genre for genres in self.df["genre_tokens"] for genre in genres])
            .value_counts()
            .head(5)
            .reset_index()
        )
        top_genres.columns = ["genre", "count"]

        return {
            "movie_count": int(len(self.df)),
            "cluster_count": int(self.df["kmeans_cluster"].nunique()),
            "avg_rating": round(float(self.df["rating"].mean()), 2),
            "avg_popularity": round(float(self.df["popularity"].mean()), 2),
            "features_used": ["Genre Encoding", "Rating", "Popularity"],
            "models_used": ["KMeans", "Hierarchical Clustering"],
            "visualizations_used": ["PCA", "t-SNE"],
            "top_genres": top_genres.to_dict(orient="records"),
            "top_movies": (
                self.df.sort_values(["rating", "popularity"], ascending=[False, False])[["title", "rating", "popularity"]]
                .head(5)
                .assign(
                    rating=lambda frame: frame["rating"].round(1),
                    popularity=lambda frame: frame["popularity"].round(2),
                )
                .to_dict(orient="records")
            ),
        }

    def _build_cluster_summary(self, cluster_column: str) -> list[dict]:
        grouped = (
            self.df.groupby(cluster_column)
            .agg(
                movie_count=("title", "count"),
                avg_rating=("rating", "mean"),
                avg_popularity=("popularity", "mean"),
            )
            .reset_index()
            .sort_values("movie_count", ascending=False)
        )

        summaries = []
        for row in grouped.itertuples(index=False):
            cluster_id = getattr(row, cluster_column)
            cluster_movies = self.df[self.df[cluster_column] == cluster_id]
            genre_counts = pd.Series([genre for genres in cluster_movies["genre_tokens"] for genre in genres]).value_counts()
            summaries.append(
                {
                    "cluster": int(cluster_id),
                    "movie_count": int(row.movie_count),
                    "avg_rating": round(float(row.avg_rating), 2),
                    "avg_popularity": round(float(row.avg_popularity), 2),
                    "top_genres": genre_counts.head(3).index.tolist(),
                    "sample_titles": (
                        cluster_movies.sort_values(["rating", "popularity"], ascending=[False, False])["title"]
                        .head(3)
                        .tolist()
                    ),
                }
            )
        return summaries

    def _build_projection(self, method: str) -> list[dict]:
        sample_size = min(450, len(self.df))
        sampled = self.df.sample(n=sample_size, random_state=42).copy() if len(self.df) > sample_size else self.df.copy()
        sampled_features = self.features.loc[sampled.index]

        if method == "pca":
            reducer = PCA(n_components=2, random_state=42)
            coords = reducer.fit_transform(sampled_features)
        else:
            perplexity = max(5, min(30, sample_size - 1))
            reducer = TSNE(n_components=2, perplexity=perplexity, learning_rate="auto", init="pca", random_state=42)
            coords = reducer.fit_transform(sampled_features)

        plot_df = pd.DataFrame(coords, columns=["x", "y"], index=sampled.index)
        plot_df["title"] = sampled["title"]
        plot_df["rating"] = sampled["rating"].round(1)
        plot_df["kmeansCluster"] = sampled["kmeans_cluster"].astype(int)
        plot_df["hierarchicalCluster"] = sampled["hierarchical_cluster"].astype(int)

        plot_df["x"] = self._normalize_series(plot_df["x"])
        plot_df["y"] = self._normalize_series(plot_df["y"])

        return plot_df.to_dict(orient="records")

    @staticmethod
    def _normalize_series(series: pd.Series) -> pd.Series:
        min_value = float(series.min())
        max_value = float(series.max())
        if max_value == min_value:
            return pd.Series([50.0] * len(series), index=series.index)
        return ((series - min_value) / (max_value - min_value) * 100).round(2)

    @staticmethod
    def _split_genres(value: str) -> list[str]:
        value = value.strip()
        if value.startswith("[") and "name" in value:
            try:
                parsed = ast.literal_eval(value)
                names = [item["name"].strip() for item in parsed if isinstance(item, dict) and item.get("name")]
                if names:
                    return names
            except (ValueError, SyntaxError):
                pass

        separators = ["|", ",", "/"]
        tokens = [value]
        for separator in separators:
            if any(separator in token for token in tokens):
                expanded = []
                for token in tokens:
                    expanded.extend(token.split(separator))
                tokens = expanded
        return [token.strip() for token in tokens if token.strip()]

    @staticmethod
    def _find_column(columns: dict[str, str], candidates: list[str]) -> str:
        for candidate in candidates:
            if candidate in columns:
                return columns[candidate]
        raise ValueError(f"Dataset must contain one of these columns: {', '.join(candidates)}")

    @staticmethod
    def _model_column(model: str) -> str:
        mapping = {
            "kmeans": "kmeans_cluster",
            "hierarchical": "hierarchical_cluster",
        }
        if model not in mapping:
            raise ValueError("Model must be 'kmeans' or 'hierarchical'.")
        return mapping[model]
