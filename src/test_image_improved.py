"""
Improved single image testing script for hand gesture recognition.

Features:
- Configurable image path (no hardcoding)
- GPU support with automatic CPU fallback
- Robust error handling
- Detailed output with confidence scores
- Works with any image in the dataset
"""

import sys
import logging
import argparse
from pathlib import Path

import torch
from PIL import Image

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from config import *
from utils import load_model, get_device, get_transforms, get_class_name

# =====================================================================
# SETUP LOGGING
# =====================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def test_single_image(image_path: Path) -> None:
    """
    Test the model on a single image.
    
    Args:
        image_path (Path): Path to the image file
    """
    # =====================================================================
    # 1. SETUP
    # =====================================================================
    logger.info("=" * 70)
    logger.info("HAND GESTURE RECOGNITION - SINGLE IMAGE TEST")
    logger.info("=" * 70)

    logger.info("Loading model...")
    try:
        device = get_device(DEVICE)
        model = load_model(
            BEST_MODEL_PATH if BEST_MODEL_PATH.exists() else MODEL_PATH,
            num_classes=NUM_CLASSES,
            dropout_rate=DROPOUT_RATE,
            device=device,
        )
    except FileNotFoundError as e:
        logger.error(str(e))
        logger.error("Please train a model first using: python src/train_improved.py")
        return
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        return

    # =====================================================================
    # 2. LOAD IMAGE
    # =====================================================================
    logger.info(f"\nLoading image from: {image_path}")

    if not image_path.exists():
        logger.error(f"Image file not found: {image_path}")
        return

    try:
        image = Image.open(image_path)
        logger.info(f"Image loaded successfully!")
        logger.info(f"Original image size: {image.size}")
    except Exception as e:
        logger.error(f"Failed to load image: {str(e)}")
        return

    # =====================================================================
    # 3. PREPROCESS IMAGE
    # =====================================================================
    logger.info("\nPreprocessing image...")

    try:
        _, val_transforms = get_transforms(image_size=IMAGE_SIZE)
        image_tensor = val_transforms(image).unsqueeze(0).to(device)
        logger.info(f"Image preprocessed to tensor shape: {image_tensor.shape}")
    except Exception as e:
        logger.error(f"Failed to preprocess image: {str(e)}")
        return

    # =====================================================================
    # 4. RUN INFERENCE
    # =====================================================================
    logger.info("\nRunning inference...")

    try:
        with torch.no_grad():
            logits = model(image_tensor)
            probabilities = torch.softmax(logits, dim=1)

        # Get top-k predictions
        top_k = 3
        top_probs, top_indices = torch.topk(probabilities, top_k, dim=1)

        logger.info("=" * 70)
        logger.info("PREDICTION RESULTS")
        logger.info("=" * 70)

        for rank, (idx, prob) in enumerate(zip(top_indices[0], top_probs[0]), 1):
            class_name = get_class_name(idx.item())
            confidence = prob.item() * 100
            logger.info(f"#{rank}: {class_name:20s} - Confidence: {confidence:6.2f}%")

        logger.info("=" * 70)

        # Primary prediction
        primary_idx = top_indices[0, 0].item()
        primary_confidence = top_probs[0, 0].item()
        primary_gesture = get_class_name(primary_idx)

        logger.info(f"\n✓ PRIMARY PREDICTION: {primary_gesture}")
        logger.info(f"  Confidence: {primary_confidence*100:.2f}%")

        if primary_confidence < CONFIDENCE_THRESHOLD:
            logger.warning("⚠ Low confidence - prediction may be unreliable")

    except Exception as e:
        logger.error(f"Inference failed: {str(e)}", exc_info=True)
        return

    logger.info("\n" + "=" * 70)
    logger.info("Test completed successfully!")


def main():
    """Main function with command-line argument parsing."""
    parser = argparse.ArgumentParser(
        description="Test hand gesture recognition model on a single image"
    )
    parser.add_argument(
        "image_path",
        nargs="?",
        type=Path,
        help="Path to the image file (optional)",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Use a sample image from the dataset",
    )

    args = parser.parse_args()

    # Determine which image to test
    if args.sample:
        # Find first image in processed dataset
        sample_dir = PROCESSED_DATA_DIR / CLASS_NAMES[0] if CLASS_NAMES else PROCESSED_DATA_DIR / "01_palm"
        if sample_dir.exists():
            sample_images = list(sample_dir.glob("*.png"))
            if sample_images:
                image_path = sample_images[0]
                logger.info(f"Using sample image: {sample_images[0].name}")
            else:
                logger.error(f"No images found in {sample_dir}")
                return
        else:
            logger.error(f"Sample directory not found: {sample_dir}")
            return
    elif args.image_path:
        image_path = args.image_path
    else:
        # Default to first image in processed dataset
        sample_dir = PROCESSED_DATA_DIR / "01_palm"
        if sample_dir.exists():
            sample_images = list(sample_dir.glob("*.png"))
            if sample_images:
                image_path = sample_images[0]
                logger.info(f"Using first image from dataset: {image_path.name}")
            else:
                logger.error("No sample images found. Please provide an image path.")
                parser.print_help()
                return
        else:
            logger.error("No image provided and dataset not found.")
            parser.print_help()
            return

    test_single_image(image_path)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("\nTest interrupted by user")
    except Exception as e:
        logger.error(f"Test failed with error: {str(e)}", exc_info=True)
        sys.exit(1)
