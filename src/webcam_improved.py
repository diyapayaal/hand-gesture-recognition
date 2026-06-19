"""
Improved webcam inference script for real-time hand gesture recognition.

Features:
- GPU support with automatic fallback to CPU
- Robust error handling
- Configuration-based settings
- Efficient inference
- Clear visual feedback
"""

import sys
import logging
from pathlib import Path

import cv2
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

logger.info("Hand Gesture Recognition - Webcam Inference")
logger.info("=" * 60)


def run_webcam_inference():
    """Run real-time gesture recognition from webcam."""

    # =====================================================================
    # 1. SETUP
    # =====================================================================
    logger.info("Loading model and initializing device...")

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

    # Get transforms
    _, val_transforms = get_transforms(image_size=IMAGE_SIZE)

    # =====================================================================
    # 2. INITIALIZE WEBCAM
    # =====================================================================
    logger.info("Initializing webcam...")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logger.error("Failed to open webcam. Check if camera is connected.")
        return

    # Set camera resolution for better performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    logger.info("Webcam initialized successfully!")
    logger.info("Instructions:")
    logger.info("- Position your hand in the blue ROI box")
    logger.info("- Press 'q' to quit")
    logger.info("=" * 60)

    # =====================================================================
    # 3. INFERENCE LOOP
    # =====================================================================
    frame_count = 0
    fps = 0
    prev_frame_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            logger.error("Failed to read frame from webcam")
            break

        # Calculate FPS
        import time
        curr_frame_time = time.time()
        fps = 1 / (curr_frame_time - prev_frame_time + 1e-6)
        prev_frame_time = curr_frame_time

        # Define ROI (Region of Interest) for hand capture
        # Position: center-ish, size: 250x250
        h, w = frame.shape[:2]
        roi_size = 250
        x1 = (w - roi_size) // 2
        y1 = (h - roi_size) // 2
        x2 = x1 + roi_size
        y2 = y1 + roi_size

        # Ensure ROI is within frame bounds
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)

        # Extract ROI
        roi = frame[y1:y2, x1:x2]

        # Draw ROI rectangle on frame
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (255, 0, 0),  # Blue
            2,
        )

        # Run inference
        if roi.size > 0:  # Make sure ROI is not empty
            try:
                # Convert OpenCV BGR to PIL RGB
                image_pil = Image.fromarray(
                    cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                )

                # Apply transforms
                image_tensor = val_transforms(image_pil).unsqueeze(0).to(device)

                # Inference
                with torch.no_grad():
                    logits = model(image_tensor)
                    probabilities = torch.softmax(logits, dim=1)
                    confidence, predicted_idx = torch.max(probabilities, 1)

                gesture_name = get_class_name(predicted_idx.item())
                confidence_pct = confidence.item() * 100

                # Display prediction
                text = f"{gesture_name} ({confidence_pct:.1f}%)"
                color = (0, 255, 0) if confidence.item() > CONFIDENCE_THRESHOLD else (0, 0, 255)

                cv2.putText(
                    frame,
                    text,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    color,
                    2,
                )

                # Display FPS
                cv2.putText(
                    frame,
                    f"FPS: {fps:.1f}",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

            except Exception as e:
                logger.warning(f"Inference error: {str(e)}")
                cv2.putText(
                    frame,
                    "Error: Could not process ROI",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2,
                )

        # Display frame
        cv2.imshow("Hand Gesture Recognition - Real-time Inference", frame)

        frame_count += 1

        # Check for exit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            logger.info(f"User requested exit after {frame_count} frames")
            break

    # =====================================================================
    # 4. CLEANUP
    # =====================================================================
    logger.info("Cleaning up...")
    cap.release()
    cv2.destroyAllWindows()
    logger.info("Webcam closed successfully!")


if __name__ == "__main__":
    try:
        run_webcam_inference()
    except KeyboardInterrupt:
        logger.info("\nWebcam inference interrupted by user")
    except Exception as e:
        logger.error(f"Webcam inference failed: {str(e)}", exc_info=True)
        sys.exit(1)
