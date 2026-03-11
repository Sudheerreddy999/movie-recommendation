# Movie Recommendation System

This project clusters movies using `KMeans` based on:

- encoded genres
- rating
- popularity

It includes:

- a Flask backend API
- a browser frontend
- a bundled sample dataset and support for the TMDB archive dataset
- PowerShell setup scripts for Python dependencies and VS Code extensions

## Project Structure

```text
movie_recommendation_system/
  app.py
  recommender.py
  requirements.txt
  data/movies.csv
  templates/index.html
  static/styles.css
  static/app.js
  scripts/setup.ps1
  scripts/install_extensions.ps1
```

## Run

```powershell
cd c:\Users\gsudh\.vscode\movie_recommendation_system
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000`.

If `data/archive/movies_metadata.csv` exists, the app uses it automatically. Otherwise it falls back to `data/movies.csv`.

## Dataset Format

If you replace the sample CSV, keep these columns or compatible aliases:

- `title`
- `genres`
- `rating` or `vote_average`
- `popularity`

Genres can be separated with `|`, `,`, or `/`.
