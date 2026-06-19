"""
Shared utilities and model definition for Hand Gesture Recognition.
This module centralizes code that would otherwise be duplicated.
"""

import torch
import torch.nn as nn
from torchvision import transforms
from pathlib import Path
from typing import Tuple, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GestureCNN(nn.Module):
    """
    Convolutional Neural Network for hand gesture recognition.
    
    Architecture:
    - 3 convolutional blocks with batch normalization and max pooling
    - 2 fully connected layers with dropout for regularization
    - Input: 1-channel grayscale images (64x64)
    - Output: 10 gesture classes
    
    This architecture provides:
    - BatchNorm for training stability
    - Dropout for overfitting prevention
    - Moderate complexity for balanced performance
    """

    def __init__(self, num_classes: int = 10, dropout_rate: float = 0.3):
        """
        Initialize the gesture recognition CNN.
        
        Args:
            num_classes (int): Number of gesture classes (default: 10)
            dropout_rate (float): Dropout probability (default: 0.3)
        """
        super().__init__()
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate

        # Convolutional layers with BatchNorm
        self.conv_layers = nn.Sequential(
            # Conv Block 1: 1 -> 32 channels
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 64x64 -> 32x32

            # Conv Block 2: 32 -> 64 channels
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32x32 -> 16x16

            # Conv Block 3: 64 -> 128 channels
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16 -> 8x8
        )

        # Fully connected layers with dropout
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, 1, 64, 64)
            
        Returns:
            torch.Tensor: Logits of shape (batch_size, num_classes)
        """
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x


def get_transforms(
    image_size: int = 64,
    augment: bool = False,
    augmentation_settings: Optional[dict] = None,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Get image transformation pipelines.
    
    Args:
        image_size (int): Target image size (square)
        augment (bool): Whether to apply augmentation
        augmentation_settings (dict): Augmentation parameters
        
    Returns:
        Tuple[transforms.Compose, transforms.Compose]: (train_transforms, val_transforms)
    """
    # Base transformations (always applied)
    base_transforms = [
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((image_size, image_size)),
    ]

    # Augmentation transforms (only for training)
    augment_transforms = []
    if augment and augmentation_settings:
        augment_transforms.extend([
            transforms.RandomRotation(
                augmentation_settings.get("rotation_degrees", 15)
            ),
            transforms.RandomAffine(
                degrees=augmentation_settings.get("affine_degrees", 10),
            ),
            transforms.RandomHorizontalFlip(p=0.5),
        ])

    # Final conversion
    final_transforms = [transforms.ToTensor()]

    # Combine pipelines
    train_transforms = transforms.Compose(base_transforms + augment_transforms + final_transforms)
    val_transforms = transforms.Compose(base_transforms + final_transforms)

    return train_transforms, val_transforms


def get_device(device_preference: str = "auto") -> torch.device:
    """
    Get the device (GPU or CPU) to use for training/inference.
    
    Args:
        device_preference (str): "auto" (GPU if available), "cuda", or "cpu"
        
    Returns:
        torch.device: The selected device
    """
    if device_preference == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_preference)

    device_type = "GPU (CUDA)" if device.type == "cuda" else "CPU"
    logger.info(f"Using device: {device_type} ({device})")
    
    if device.type == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    return device


def load_model(
    model_path: Path,
    num_classes: int = 10,
    dropout_rate: float = 0.3,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """
    Load a trained gesture recognition model.
    
    Args:
        model_path (Path): Path to the saved model file (.pth)
        num_classes (int): Number of gesture classes
        dropout_rate (float): Dropout rate used in model
        device (torch.device): Device to load model on
        
    Returns:
        nn.Module: Loaded model on specified device
        
    Raises:
        FileNotFoundError: If model file doesn't exist
        RuntimeError: If model loading fails
    """
    if device is None:
        device = get_device()

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            f"Please train a model first using train.py"
        )

    try:
        model = GestureCNN(num_classes=num_classes, dropout_rate=dropout_rate)
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
        model = model.to(device)
        model.eval()
        logger.info(f"Model loaded successfully from: {model_path}")
        return model
    except Exception as e:
        raise RuntimeError(f"Failed to load model from {model_path}: {str(e)}")


def save_model(
    model: nn.Module,
    model_path: Path,
    is_best: bool = False,
) -> None:
    """
    Save a model to disk.
    
    Args:
        model (nn.Module): The model to save
        model_path (Path): Path where to save the model
        is_best (bool): Whether this is the best model found
    """
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    
    tag = " (BEST)" if is_best else ""
    logger.info(f"Model saved{tag} to: {model_path}")


def get_class_name(class_idx: int) -> str:
    """
    Get human-readable class name from index.
    
    Args:
        class_idx (int): Class index (0-9)
        
    Returns:
        str: Human-readable class name
    """
    class_names_display = {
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
    return class_names_display.get(class_idx, f"Unknown (Class {class_idx})")


def log_model_summary(model: nn.Module) -> None:
    """
    Log a summary of the model architecture.
    
    Args:
        model (nn.Module): Model to summarize
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    logger.info("=" * 60)
    logger.info("MODEL ARCHITECTURE SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Total Parameters: {total_params:,}")
    logger.info(f"Trainable Parameters: {trainable_params:,}")
    logger.info(f"Model Size: ~{total_params * 4 / 1e6:.2f} MB (FP32)")
    logger.info("=" * 60)
