"""
Configuration file for Hand Gesture Recognition project.
Centralized settings to avoid hardcoding values throughout the codebase.
"""

import os
from pathlib import Path

# =====================================================================
# PROJECT PATHS
# =====================================================================
PROJECT_ROOT = Path(__file__).parent.absolute()
DATA_DIR = PROJECT_ROOT / "dataset" / "archive" / "leapGestRecog"
PROCESSED_DATA_DIR = PROJECT_ROOT / "processed_dataset"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

# Create necessary directories
MODELS_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

# =====================================================================
# MODEL FILES
# =====================================================================
MODEL_PATH = MODELS_DIR / "gesture_model.pth"
BEST_MODEL_PATH = MODELS_DIR / "gesture_model_best.pth"
MODEL_CHECKPOINT_PATH = MODELS_DIR / "gesture_model_checkpoint.pth"

# =====================================================================
# TRAINING HYPERPARAMETERS
# =====================================================================
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 20  # Increased from 10 for better convergence
EARLY_STOPPING_PATIENCE = 5  # Stop if val loss doesn't improve for 5 epochs
LR_SCHEDULER_FACTOR = 0.1  # Reduce LR by this factor
LR_SCHEDULER_PATIENCE = 3  # Patience before reducing LR

# =====================================================================
# DATA SPLIT
# =====================================================================
TRAIN_SPLIT = 0.6  # 60% training
VAL_SPLIT = 0.2    # 20% validation
TEST_SPLIT = 0.2   # 20% testing

# =====================================================================
# IMAGE PREPROCESSING
# =====================================================================
IMAGE_SIZE = 64
NUM_CHANNELS = 1  # Grayscale
IMAGE_MEAN = 0.5
IMAGE_STD = 0.5

# =====================================================================
# DATA AUGMENTATION (for training only)
# =====================================================================
ENABLE_AUGMENTATION = True
AUGMENTATION_SETTINGS = {
    "rotation_degrees": 15,
    "affine_degrees": 10,
    "color_jitter_brightness": 0.2,
    "color_jitter_contrast": 0.2,
    "color_jitter_saturation": 0.2,
}

# =====================================================================
# MODEL ARCHITECTURE
# =====================================================================
NUM_CLASSES = 10
DROPOUT_RATE = 0.3  # Regularization to prevent overfitting
USE_BATCH_NORM = True  # Batch normalization for stable training

# =====================================================================
# GESTURE CLASS NAMES
# =====================================================================
CLASS_NAMES = [
    "01_palm",
    "02_l",
    "03_fist",
    "04_fist_moved",
    "05_thumb",
    "06_index",
    "07_ok",
    "08_palm_moved",
    "09_c",
    "10_down",
]

CLASS_LABELS = {
    "Palm": 0,
    "L": 1,
    "Fist": 2,
    "Fist Moved": 3,
    "Thumb": 4,
    "Index": 5,
    "OK": 6,
    "Palm Moved": 7,
    "C": 8,
    "Down": 9,
}

CLASS_DISPLAY_NAMES = {
    0: "Palm",
    1: "L",
    2: "Fist",
    3: "Fist Moved",
    4: "Thumb",
    5: "Index",
    6: "OK",
    7: "Palm Moved",
    8: "C",
    9: "Down",
}

# =====================================================================
# DEVICE SETTINGS
# =====================================================================
# "auto" = use GPU if available, else CPU
# "cuda" = force GPU
# "cpu" = force CPU
DEVICE = "auto"

# =====================================================================
# INFERENCE SETTINGS
# =====================================================================
CONFIDENCE_THRESHOLD = 0.5  # Predictions below this are considered uncertain
ENABLE_WEBCAM_CONFIDENCE_DISPLAY = True

# =====================================================================
# LOGGING
# =====================================================================
LOG_LEVEL = "INFO"  # DEBUG, INFO, WARNING, ERROR
LOG_FILE = LOGS_DIR / "training.log"

# =====================================================================
# RANDOM SEEDS (for reproducibility)
# =====================================================================
RANDOM_SEED = 42

print(f"Config loaded from: {__file__}")
