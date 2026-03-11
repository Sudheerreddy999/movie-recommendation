const form = document.getElementById("recommendation-form");
const titleInput = document.getElementById("movie-title");
const modelSelect = document.getElementById("model-select");
const movieOptions = document.getElementById("movie-options");
const resultsGrid = document.getElementById("results-grid");
const statusText = document.getElementById("status-text");
const heroStats = document.getElementById("hero-stats");
const selectedMovie = document.getElementById("selected-movie");
const clusterChart = document.getElementById("cluster-chart");
const clusterCaption = document.getElementById("cluster-caption");
const genreList = document.getElementById("genre-list");
const topMovies = document.getElementById("top-movies");
const modelSummary = document.getElementById("model-summary");
const projectionPlot = document.getElementById("projection-plot");
const vizButtons = [...document.querySelectorAll("[data-viz]")];
const modelButtons = [...document.querySelectorAll("[data-model]")];

const state = {
    dashboard: null,
    selectedViz: "pca",
    selectedProjectionModel: "kmeans",
};

const palette = ["#c2512f", "#2f7f6f", "#d2a142", "#7552cc", "#2e5fa7", "#b34c84", "#5d8b2f", "#8a5a36"];

async function loadMovies() {
    const response = await fetch("/api/movies");
    const data = await response.json();
    renderOptions(data.movies);
}

function renderOptions(titles) {
    movieOptions.innerHTML = "";
    titles.forEach((title) => {
        const option = document.createElement("option");
        option.value = title;
        movieOptions.appendChild(option);
    });
}

let suggestionTimer;
titleInput.addEventListener("input", () => {
    clearTimeout(suggestionTimer);
    suggestionTimer = setTimeout(async () => {
        const query = titleInput.value.trim();
        if (query.length < 2) {
            return;
        }
        try {
            const response = await fetch(`/api/movies?q=${encodeURIComponent(query)}`);
            const data = await response.json();
            renderOptions(data.movies);
        } catch {
            // Keep the existing options if suggestion fetch fails.
        }
    }, 180);
});

function renderRecommendations(title, recommendations, model) {
    resultsGrid.innerHTML = "";

    if (!recommendations.length) {
        resultsGrid.innerHTML = `<div class="empty-state">No other movies were found for "${title}" using ${labelForModel(model)}.</div>`;
        return;
    }

    recommendations.forEach((movie) => {
        const clusterValue = model === "hierarchical" ? movie.hierarchicalCluster : movie.kmeansCluster;
        const card = document.createElement("article");
        card.className = "movie-card";
        card.innerHTML = `
            <span class="pill">${labelForModel(model)} Cluster ${clusterValue}</span>
            <h3>${movie.title}</h3>
            <div class="meta">
                <div><strong>Genres:</strong> ${movie.genres}</div>
                <div><strong>Rating:</strong> ${movie.rating}</div>
                <div><strong>Popularity:</strong> ${movie.popularity}</div>
                <div><strong>KMeans:</strong> ${movie.kmeansCluster} | <strong>Hierarchical:</strong> ${movie.hierarchicalCluster}</div>
            </div>
        `;
        resultsGrid.appendChild(card);
    });
}

function renderSelectedMovie(movie) {
    selectedMovie.className = "selected-movie";
    selectedMovie.innerHTML = `
        <div class="movie-highlight">
            <span class="pill">Feature Profile</span>
            <h3>${movie.title}</h3>
            <div class="movie-stats">
                <div><span>Genres</span><strong>${movie.genres}</strong></div>
                <div><span>Rating</span><strong>${movie.rating}</strong></div>
                <div><span>Popularity</span><strong>${movie.popularity}</strong></div>
                <div><span>KMeans Cluster</span><strong>${movie.kmeansCluster}</strong></div>
                <div><span>Hierarchical Cluster</span><strong>${movie.hierarchicalCluster}</strong></div>
            </div>
        </div>
    `;
}

function renderDashboard(data) {
    state.dashboard = data;

    heroStats.innerHTML = `
        <div class="stat-card"><span>Movies</span><strong>${data.dataset.movie_count.toLocaleString()}</strong></div>
        <div class="stat-card"><span>Clusters</span><strong>${data.dataset.cluster_count}</strong></div>
        <div class="stat-card"><span>Avg Rating</span><strong>${data.dataset.avg_rating}</strong></div>
        <div class="stat-card"><span>Avg Popularity</span><strong>${data.dataset.avg_popularity}</strong></div>
    `;

    genreList.innerHTML = data.dataset.top_genres
        .map(
            (genre) => `
                <div class="metric-item">
                    <strong>${genre.genre}</strong>
                    <span>${genre.count} movies</span>
                </div>
            `
        )
        .join("");

    topMovies.innerHTML = data.dataset.top_movies
        .map(
            (movie) => `
                <div class="metric-item">
                    <strong>${movie.title}</strong>
                    <span>Rating ${movie.rating} | Popularity ${movie.popularity}</span>
                </div>
            `
        )
        .join("");

    modelSummary.innerHTML = `
        <div class="metric-item"><strong>Features</strong><span>${data.dataset.features_used.join(", ")}</span></div>
        <div class="metric-item"><strong>Models</strong><span>${data.dataset.models_used.join(", ")}</span></div>
        <div class="metric-item"><strong>Visualization</strong><span>${data.dataset.visualizations_used.join(", ")}</span></div>
    `;

    renderClusterSummary(modelSelect.value);
    renderProjection();
}

function renderClusterSummary(model) {
    if (!state.dashboard) {
        return;
    }

    const clusters = state.dashboard.models[model];
    const maxClusterSize = Math.max(...clusters.map((cluster) => cluster.movie_count), 1);
    clusterCaption.textContent = `How ${labelForModel(model)} split the catalog.`;
    clusterChart.innerHTML = clusters
        .map(
            (cluster) => `
                <article class="cluster-row">
                    <div class="cluster-row-head">
                        <strong>Cluster ${cluster.cluster}</strong>
                        <span>${cluster.movie_count} movies</span>
                    </div>
                    <div class="bar-track">
                        <div class="bar-fill" style="width: ${(cluster.movie_count / maxClusterSize) * 100}%"></div>
                    </div>
                    <p>${cluster.top_genres.join(" | ")}</p>
                    <small>${cluster.sample_titles.join(", ")}</small>
                </article>
            `
        )
        .join("");
}

function renderProjection() {
    if (!state.dashboard) {
        return;
    }

    const points = state.dashboard.visualizations[state.selectedViz];
    const clusterKey = state.selectedProjectionModel === "hierarchical" ? "hierarchicalCluster" : "kmeansCluster";

    const circles = points
        .map((point) => {
            const cluster = point[clusterKey];
            const color = palette[cluster % palette.length];
            const cx = 20 + (point.x / 100) * 560;
            const cy = 20 + ((100 - point.y) / 100) * 300;
            return `<circle cx="${cx}" cy="${cy}" r="4.5" fill="${color}" opacity="0.8">
                <title>${point.title} | ${labelForModel(state.selectedProjectionModel)} cluster ${cluster} | Rating ${point.rating}</title>
            </circle>`;
        })
        .join("");

    projectionPlot.innerHTML = `
        <svg viewBox="0 0 600 340" class="projection-svg" role="img" aria-label="${state.selectedViz} projection of clustered movies">
            <rect x="20" y="20" width="560" height="300" rx="18" fill="rgba(255,255,255,0.64)"></rect>
            <line x1="20" y1="320" x2="580" y2="320" stroke="rgba(31,29,26,0.18)" />
            <line x1="20" y1="20" x2="20" y2="320" stroke="rgba(31,29,26,0.18)" />
            ${circles}
        </svg>
    `;
}

function labelForModel(model) {
    return model === "hierarchical" ? "Hierarchical" : "KMeans";
}

form.addEventListener("submit", async (event) => {
    event.preventDefault();

    const title = titleInput.value.trim();
    const model = modelSelect.value;
    if (!title) {
        return;
    }

    statusText.textContent = `Loading ${labelForModel(model)} recommendations for "${title}"...`;
    resultsGrid.innerHTML = "";

    try {
        const response = await fetch(`/api/recommendations?title=${encodeURIComponent(title)}&limit=5&model=${encodeURIComponent(model)}`);
        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Unable to fetch recommendations.");
        }

        statusText.textContent = `${labelForModel(model)} recommendations for "${title}"`;
        renderSelectedMovie(data.movie);
        renderRecommendations(title, data.recommendations, model);
        renderClusterSummary(model);
    } catch (error) {
        statusText.textContent = "Request failed";
        selectedMovie.className = "selected-movie empty-state";
        selectedMovie.textContent = error.message;
        resultsGrid.innerHTML = `<div class="empty-state">${error.message}</div>`;
    }
});

modelSelect.addEventListener("change", () => {
    renderClusterSummary(modelSelect.value);
});

vizButtons.forEach((button) => {
    button.addEventListener("click", () => {
        state.selectedViz = button.dataset.viz;
        vizButtons.forEach((item) => item.classList.toggle("is-active", item === button));
        renderProjection();
    });
});

modelButtons.forEach((button) => {
    button.addEventListener("click", () => {
        state.selectedProjectionModel = button.dataset.model;
        modelButtons.forEach((item) => item.classList.toggle("is-active", item === button));
        renderProjection();
    });
});

Promise.all([
    loadMovies(),
    fetch("/api/dashboard").then((response) => response.json()).then(renderDashboard),
]).catch(() => {
    statusText.textContent = "Dashboard data could not be loaded.";
});
