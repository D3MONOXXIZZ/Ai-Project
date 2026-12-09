"""Configuration constants for the Hybrid Movie Recommendation System."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
MOVIELENS_DIR = RAW_DATA_DIR / "ml-100k"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

MODEL_BUNDLE_PATH = ARTIFACTS_DIR / "model_bundle.joblib"
EVAL_RESULTS_PATH = ARTIFACTS_DIR / "evaluation_results.json"

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"

GENRE_COLUMNS = [
    "unknown",
    "Action",
    "Adventure",
    "Animation",
    "Children's",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]

# Evaluation and modeling defaults
RANDOM_SEED = 42
TEST_RATIO = 0.20
VAL_RATIO = 0.20
TOP_K = 10
RELEVANCE_THRESHOLD = 4.0
MIN_RATING = 1.0
MAX_RATING = 5.0
COLD_START_RAMP_RATINGS = 5
BAYESIAN_PRIOR_WEIGHT = 25.0
ITEM_CF_NEIGHBORS = 30
ITEM_CF_SHRINKAGE = 10.0
SVD_DEFAULT_FACTORS = 20
ALPHA_GRID = [round(i * 0.1, 1) for i in range(11)]
