import os
import cv2
import glob
import joblib
import numpy as np
import pandas as pd
import mediapipe as mp
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

DATASET_DIR = r"C:\Users\asus\Desktop\mini project\Bharatanatyam-Mudra-Dataset-master"
CSV_PATH = './dataset_landmarks.csv'
MODEL_PATH = './mudra_model.pkl'

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5
)

def extract_landmarks(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if not results.multi_hand_landmarks:
        return None

    landmarks = results.multi_hand_landmarks[0]
    wrist_x, wrist_y, wrist_z = landmarks.landmark[0].x, landmarks.landmark[0].y, landmarks.landmark[0].z
    
    mid_mcp = landmarks.landmark[9]
    scale = np.sqrt((mid_mcp.x - wrist_x)**2 + (mid_mcp.y - wrist_y)**2 + (mid_mcp.z - wrist_z)**2)
    if scale == 0:
        scale = 1.0

    features = []
    for lm in landmarks.landmark:
        features.extend([
            (lm.x - wrist_x) / scale,
            (lm.y - wrist_y) / scale,
            (lm.z - wrist_z) / scale
        ])

    return features

def main():
    if not os.path.exists(DATASET_DIR):
        print(f"Error: Folder path '{DATASET_DIR}' does not exist. Please check the path.")
        return

    print(f"\nScanning images in: {DATASET_DIR}")
    image_paths = []
    for ext in ('*.jpg', '*.jpeg', '*.png', '*.JPG', '*.PNG'):
        image_paths.extend(glob.glob(os.path.join(DATASET_DIR, '**', ext), recursive=True))

    total = len(image_paths)
    print(f"Found {total} total images. Starting landmark extraction...\n")

    records = []
    processed = 0

    for i, path in enumerate(image_paths, 1):
        folder_name = os.path.basename(os.path.dirname(path))
        
        landmarks = extract_landmarks(path)
        if landmarks:
            records.append([folder_name] + landmarks)
            processed += 1

        if i % 500 == 0 or i == total:
            print(f"[{i}/{total}] Processed... Found hands in {processed} images.")

    if not records:
        print("\nNo hands detected in any images!")
        return

    print("\nSaving extracted features to dataset_landmarks.csv...")
    columns = ['label'] + [f'f_{idx}' for idx in range(63)]
    df = pd.DataFrame(records, columns=columns)
    df.to_csv(CSV_PATH, index=False)
    print(f"Saved {processed} feature rows to CSV.")

    print("\n--- Training Random Forest Model ---")
    X = df.drop(columns=['label'])
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    acc = clf.score(X_test, y_test)
    joblib.dump(clf, MODEL_PATH)

    print(f"\nSUCCESS! Model trained with {round(acc * 100, 2)}% accuracy.")
    print(f"Model saved to {MODEL_PATH}")

if __name__ == '__main__':
    main()