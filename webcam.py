import cv2
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

# -------------------------
# Model Architecture
# -------------------------
class GestureCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x


# -------------------------
# Class Names
# -------------------------
classes = [
    "Palm",
    "L",
    "Fist",
    "Fist Moved",
    "Thumb",
    "Index",
    "OK",
    "Palm Moved",
    "C",
    "Down"
]

# -------------------------
# Load Model
# -------------------------
device = torch.device("cpu")

model = GestureCNN().to(device)

model.load_state_dict(
    torch.load("models/gesture_model.pth", map_location=device)
)

model.eval()

# -------------------------
# Image Transform
# -------------------------
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

# -------------------------
# Webcam
# -------------------------
cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()
    x1, y1 = 200, 100
    x2, y2 = 450, 350

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (255, 0, 0),
        2
    )

    roi = frame[y1:y2, x1:x2]
    if not ret:
        break

    # Convert OpenCV image to PIL
    image = Image.fromarray(
        cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    )

    image = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(image)

        probs = torch.softmax(output, dim=1)

        confidence, predicted = torch.max(
            probs,
            1
        )

    gesture = classes[predicted.item()]
    conf = confidence.item() * 100

    cv2.putText(
        frame,
        f"{gesture} ({conf:.1f}%)",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow(
        "Hand Gesture Recognition",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()