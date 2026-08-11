"""
Central configuration for PlantCare AI application.
Contains model hyperparameter defaults, file paths, image constraints, and UI constants.
"""

from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "dataset"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODEL_PATH = MODELS_DIR / "plant_disease_model.pkl"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"

# Ensure essential directories exist
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Image Preprocessing Constraints
IMAGE_SIZE = (32, 32)  # 32x32 pixels
IMAGE_CHANNELS = 3    # RGB
INPUT_DIM = IMAGE_SIZE[0] * IMAGE_SIZE[1] * IMAGE_CHANNELS  # 3072 features
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_FILE_SIZE_MB = 10.0

# MLP Model Architecture Defaults
DEFAULT_HIDDEN_1 = 128
DEFAULT_HIDDEN_2 = 64
DEFAULT_LEARNING_RATE = 0.01
DEFAULT_EPOCHS = 40
DEFAULT_BATCH_SIZE = 32
DEFAULT_RANDOM_SEED = 42

# Confidence Thresholds
CONFIDENCE_HIGH = 0.80      # >= 80%
CONFIDENCE_MODERATE = 0.50  # 50% - 79%
# < 50% is Low Confidence

CONFIDENCE_SAFEGUARD_THRESHOLD = 0.40  # Out-of-domain safeguard trigger

# Default Supported Plant Classes (auto-discovered dynamically if data/dataset is present)
DEFAULT_CLASSES = [
    "Corn_Common_Rust",
    "Healthy_Leaf",
    "Potato_Early_Blight",
    "Potato_Late_Blight",
    "Tomato_Early_Blight",
]

# Application Info
APP_TITLE = "PlantCare AI — Plant Disease Detection"
APP_TAGLINE = "Understand your plant. Detect disease earlier."
APP_VERSION = "1.0.0"
