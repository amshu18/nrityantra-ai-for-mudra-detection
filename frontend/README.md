# Nrityanta AI 🎭

**Nrityanta AI** is a real-time Classical Indian Dance Hand Gesture (*Bharatanatyam Mudra*) classification platform. It leverages **MediaPipe Hands** for 3D landmark extraction and a **Random Forest Classifier** to accurately evaluate single-hand gestures in real time.

---

## 🌟 Key Features

- **Real-Time Webcam Evaluation:** Live hand gesture classification operating at ~6 FPS.
- **Image File Analyzer:** Instant analysis and prediction from uploaded high-resolution images.
- **Normalized Landmark Extraction:** Extracts 63 3D coordinates from 21 MediaPipe hand keypoints for robust spatial recognition.
- **Interactive UI:** Glassmorphic navigation, real-time performance metrics, and dynamic status banners (*e.g., "No Hand Detected"*).
- **Mudra Library:** Includes definitions and traditional rules for classical *Bharatanatyam Asamyuta Hastas* (*Pataka, Tripataka, Ardhapataka, Katakamukha, Alapadma*, etc.).

---

## 🛠️ Tech Stack

### **Frontend**
- **Framework:** React + Vite
- **Icons:** Lucide Icons
- **Rendering:** HTML5 Canvas API

### **Backend**
- **Framework:** Flask + Flask-CORS
- **Computer Vision & ML:** OpenCV, MediaPipe Hands, Scikit-Learn
- **Data & Model Utilities:** Joblib, Pandas, NumPy

---

## 📁 Repository Structure

```text
nrityanta-ai/
├── backend/
│   ├── app.py                 # Flask server & inference endpoints
│   ├── requirements.txt       # Python dependencies
│   └── mudra_model.pkl        # Trained Random Forest model (local execution)
├── frontend/
│   ├── src/                   # React source code & components
│   ├── package.json           # Frontend dependencies
│   └── vite.config.js         # Vite configuration
└── README.md                  # Project documentation
