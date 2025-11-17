import cv2
import os
import numpy as np

# ===================== USER PATHS =====================
DATA_DIR = r"F:\Smart-Attendance-System\data"      # raw images folder
OUTPUT_DIR = r"F:\Smart-Attendance-System\faces"   # cropped faces
NPY_OUTPUT = r"F:\Smart-Attendance-System\faces"   # where faces.npy, labels.npy are saved
FACE_SIZE = (200, 200)
# ======================================================

print("\n📌 Starting Face Extraction...")
print("Reading images from:", DATA_DIR)

os.makedirs(OUTPUT_DIR, exist_ok=True)

cascades = [
    cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml"),
    cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt.xml"),
    cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml")
]

def detect_strong_faces(gray):
    for cascade in cascades:
        faces = cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)
        if len(faces) > 0:
            return faces
    return []


faces_list = []
labels_list = []
label_map = {}
label_id = 0
total_faces = 0


for person_name in os.listdir(DATA_DIR):

    person_path = os.path.join(DATA_DIR, person_name)
    if not os.path.isdir(person_path):
        continue

    print(f"\n➡ Extracting faces for: {person_name}")

    person_output = os.path.join(OUTPUT_DIR, person_name)
    os.makedirs(person_output, exist_ok=True)

    if person_name not in label_map:
        label_map[person_name] = label_id
        label_id += 1

    images = os.listdir(person_path)
    count = 0

    for img_name in images:

        if img_name.startswith('.'):
            continue

        img_path = os.path.join(person_path, img_name)
        img = cv2.imread(img_path)

        if img is None:
            print(f"⚠ Skipped unreadable image: {img_name}")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = detect_strong_faces(gray)

        if len(faces) == 0:
            print(f"❌ No face in {img_name}")
            continue

        for (x, y, w, h) in faces:

            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, FACE_SIZE)
            face = cv2.equalizeHist(face)

            # save cropped image
            save_path = os.path.join(person_output, f"{person_name}_{count}.jpg")
            cv2.imwrite(save_path, face)

            # add to training arrays
            faces_list.append(face)
            labels_list.append(label_map[person_name])

            count += 1
            total_faces += 1

    if count == 0:
        print(f"⚠ No valid faces for {person_name}")
    else:
        print(f"✅ Saved {count} faces for {person_name}")

print(f"\n📥 Saving training data...")

faces_array = np.array(faces_list)
labels_array = np.array(labels_list)

np.save(os.path.join(NPY_OUTPUT, "faces.npy"), faces_array)
np.save(os.path.join(NPY_OUTPUT, "labels.npy"), labels_array)
np.save(os.path.join(NPY_OUTPUT, "labelmap.npy"), label_map)

print("\n🎉 Extraction Complete!")
print(f"📦 Total faces saved: {total_faces}")
print(f"📝 faces.npy, labels.npy, labelmap.npy created in: {NPY_OUTPUT}")
