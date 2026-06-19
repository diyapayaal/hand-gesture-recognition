"""
Improved training script for Hand Gesture Recognition model.

This script implements best practices:
- Proper train/val/test split (60/20/20)
- Data augmentation
- Validation during training
- Early stopping
- Learning rate scheduling
- Model checkpointing
- Comprehensive logging
- Error handling
"""

import sys
import logging
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from config import *
from utils import GestureCNN, get_device, get_transforms, save_model, log_model_summary

# =====================================================================
# SETUP LOGGING
# =====================================================================
log_file = LOGS_DIR / f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

logger.info("=" * 70)
logger.info("HAND GESTURE RECOGNITION - TRAINING PIPELINE")
logger.info("=" * 70)


def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """
    Validate the model on validation set.
    
    Args:
        model: Neural network model
        val_loader: Validation data loader
        criterion: Loss function
        device: Device to run on
        
    Returns:
        Tuple of (average_loss, accuracy)
    """
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    avg_loss = val_loss / len(val_loader)
    accuracy = 100 * correct / total

    return avg_loss, accuracy


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> float:
    """
    Train the model for one epoch.
    
    Args:
        model: Neural network model
        train_loader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to run on
        
    Returns:
        Average training loss for the epoch
    """
    model.train()
    train_loss = 0.0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    avg_loss = train_loss / len(train_loader)
    return avg_loss


def main():
    """Main training pipeline."""
    
    # =====================================================================
    # 1. SETUP
    # =====================================================================
    logger.info("Step 1: Loading configuration and setting up device...")
    
    if not PROCESSED_DATA_DIR.exists():
        logger.error(f"Dataset not found at {PROCESSED_DATA_DIR}")
        logger.error("Please run prepare_dataset.py first")
        return

    device = get_device(DEVICE)
    torch.manual_seed(RANDOM_SEED)
    
    logger.info(f"Batch Size: {BATCH_SIZE}")
    logger.info(f"Learning Rate: {LEARNING_RATE}")
    logger.info(f"Epochs: {EPOCHS}")
    logger.info(f"Data split: {TRAIN_SPLIT*100:.0f}% train, {VAL_SPLIT*100:.0f}% val, {TEST_SPLIT*100:.0f}% test")

    # =====================================================================
    # 2. LOAD DATA
    # =====================================================================
    logger.info("\nStep 2: Loading dataset...")
    
    train_transforms, val_transforms = get_transforms(
        image_size=IMAGE_SIZE,
        augment=ENABLE_AUGMENTATION,
        augmentation_settings=AUGMENTATION_SETTINGS,
    )

    # Load full dataset
    full_dataset = datasets.ImageFolder(
        root=PROCESSED_DATA_DIR,
        transform=train_transforms,  # Will be overridden for val/test
    )

    logger.info(f"Total dataset size: {len(full_dataset)} images")
    logger.info(f"Classes: {full_dataset.classes}")

    # Calculate split sizes
    train_size = int(TRAIN_SPLIT * len(full_dataset))
    val_size = int(VAL_SPLIT * len(full_dataset))
    test_size = len(full_dataset) - train_size - val_size

    logger.info(f"Split sizes: train={train_size}, val={val_size}, test={test_size}")

    # Split dataset
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(RANDOM_SEED),
    )

    # Override transforms for val and test (no augmentation)
    train_dataset.dataset.transform = train_transforms
    val_dataset.dataset.transform = val_transforms
    test_dataset.dataset.transform = val_transforms

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,  # Set to 2-4 on powerful machines
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    # =====================================================================
    # 3. BUILD MODEL
    # =====================================================================
    logger.info("\nStep 3: Building model...")
    
    model = GestureCNN(
        num_classes=NUM_CLASSES,
        dropout_rate=DROPOUT_RATE,
    ).to(device)

    log_model_summary(model)

    # =====================================================================
    # 4. SETUP TRAINING
    # =====================================================================
    logger.info("\nStep 4: Setting up training components...")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=LR_SCHEDULER_FACTOR,
        patience=LR_SCHEDULER_PATIENCE,
        verbose=True,
    )

    logger.info(f"Loss Function: {criterion.__class__.__name__}")
    logger.info(f"Optimizer: {optimizer.__class__.__name__}")
    logger.info(f"LR Scheduler: ReduceLROnPlateau")
    logger.info(f"Early Stopping Patience: {EARLY_STOPPING_PATIENCE} epochs")

    # =====================================================================
    # 5. TRAINING LOOP
    # =====================================================================
    logger.info("\nStep 5: Starting training...")
    logger.info("=" * 70)

    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(EPOCHS):
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)

        # Validate
        val_loss, val_accuracy = validate(model, val_loader, criterion, device)

        logger.info(
            f"Epoch [{epoch + 1}/{EPOCHS}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.2f}%"
        )

        # Learning rate scheduling
        scheduler.step(val_loss)

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            save_model(model, BEST_MODEL_PATH, is_best=True)
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= EARLY_STOPPING_PATIENCE:
            logger.info(
                f"\nEarly stopping triggered after {epoch + 1} epochs. "
                f"No improvement for {EARLY_STOPPING_PATIENCE} epochs."
            )
            break

    logger.info("=" * 70)
    logger.info("Training completed!")

    # =====================================================================
    # 6. EVALUATE ON TEST SET
    # =====================================================================
    logger.info("\nStep 6: Evaluating on test set...")
    
    # Load best model
    best_state = torch.load(BEST_MODEL_PATH, map_location=device)
    model.load_state_dict(best_state)

    test_loss, test_accuracy = validate(model, test_loader, criterion, device)

    logger.info("=" * 70)
    logger.info("FINAL RESULTS")
    logger.info("=" * 70)
    logger.info(f"Best Validation Loss: {best_val_loss:.4f}")
    logger.info(f"Test Loss: {test_loss:.4f}")
    logger.info(f"Test Accuracy: {test_accuracy:.2f}%")
    logger.info("=" * 70)

    # Save final model
    save_model(model, MODEL_PATH, is_best=False)

    logger.info(f"\nLog saved to: {log_file}")
    logger.info("Training pipeline complete!")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.warning("\nTraining interrupted by user")
    except Exception as e:
        logger.error(f"Training failed with error: {str(e)}", exc_info=True)
        sys.exit(1)
