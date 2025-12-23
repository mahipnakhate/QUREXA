import cv2
import torch
import timm
from torchvision import transforms

# ---------------- CONFIG ----------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EMOTIONS = [
    "angry", "disgust", "fear",
    "happy", "sad", "surprise", "neutral"
]

NUM_CLASSES = len(EMOTIONS)

# ---------------- LOAD FACE DETECTOR ----------------
face_cascade = cv2.CascadeClassifier(
    "vision/haarcascade_frontalface_default.xml"
)

# ---------------- LOAD MODEL ----------------
model = timm.create_model(
    "vit_tiny_patch16_224",
    pretrained=False,
    num_classes=NUM_CLASSES
)

model.load_state_dict(
    torch.load("models/vit_emotion.pth", map_location=DEVICE)
)

model.to(DEVICE)
model.eval()

# ---------------- TRANSFORM ----------------
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# --------------------------------------------------
# 🔹 FACE EMOTION FUNCTION (FOR FUSION)
# --------------------------------------------------
def get_face_emotion(face_img):
    img = transform(face_img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(img)
        pred = torch.argmax(outputs, dim=1).item()

    return EMOTIONS[pred]

# --------------------------------------------------
# 🔹 MAIN FUNCTION
# --------------------------------------------------
def detect_face_emotion_from_frame(frame):
    """
    Detects face from a single frame and returns emotion
    (used for continuous fusion)
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60)
    )

    if len(faces) == 0:
        return "neutral"

    # Take first detected face
    (x, y, w, h) = faces[0]
    face_roi = frame[y:y+h, x:x+w]

    emotion = get_face_emotion(face_roi)
    return emotion



