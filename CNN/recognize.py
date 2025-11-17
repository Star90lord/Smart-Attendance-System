import cv2
import numpy as np
import os
import joblib

# ======== CONFIGURATION ======== #
MODEL_DIR = r"F:\Smart-Attendance-System\models"
FACE_SIZE = (100, 100)

# Haarcascade for face detection
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_detector = cv2.CascadeClassifier(CASCADE_PATH)

# ======== LOAD MODELS ======== #

# Load PCA model
pca_path = os.path.join(MODEL_DIR, "pca_model.pkl")
label_map_path = os.path.join(MODEL_DIR, "label_map.pkl")
lbph_path = os.path.join(MODEL_DIR, "lbph_model.yml")

if not os.path.exists(pca_path):
    print("❌ PCA model not found!")
    exit()

if not os.path.exists(label_map_path):
    print("❌ Label map not found!")
    exit()

if not os.path.exists(lbph_path):
    print("❌ LBPH model not found!")
    exit()

pca = joblib.load(pca_path)
label_map = joblib.load(label_map_path)

# Reverse mapping: id → name
reverse_map = {v: k for k, v in label_map.items()}

# Load LBPH recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(lbph_path)

print("✅ All models loaded successfully!")
print("👥 Trained persons:", list(label_map.keys()))

# ======== FACE RECOGNITION ======== #

def recognize_face():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Cannot access camera")
        return

    print("\n🎥 Camera started. Press 'q' to exit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to capture frame")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_detector.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face_img = gray[y:y + h, x:x + w]
            face_img = cv2.resize(face_img, FACE_SIZE)

            # LBPH prediction
            label_id, confidence = recognizer.predict(face_img)

            # Confidence interpretation
            if confidence < 80:  # lower = better
                name = reverse_map.get(label_id, "Unknown")
            else:
                name = "Unknown"

            # Draw box + label
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"{name} ({int(confidence)})",
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2)

        cv2.imshow("Face Recognition - Smart Attendance", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    recognize_face()
