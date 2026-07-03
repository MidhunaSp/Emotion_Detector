"""
realtime_app.py
Real-time webcam emotion detection.

  1. Grabs frames from the webcam
  2. Detects faces with OpenCV's Haar cascade
  3. Crops + preprocesses each face to 48x48 grayscale
  4. Runs it through the trained CNN
  5. Draws a bounding box, predicted label, confidence score, and a
     live per-class probability bar chart

Usage:
    python src/realtime_app.py --model models/emotion_model.h5

Press 'q' to quit.
"""

import argparse
import sys
import os

import cv2
import numpy as np
from tensorflow.keras.models import load_model

sys.path.append(os.path.dirname(__file__))
from data_loader import EMOTIONS

FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# BGR colors per emotion, purely cosmetic
COLORS = {
    "Angry": (0, 0, 220),
    "Disgust": (0, 140, 0),
    "Fear": (128, 0, 128),
    "Happy": (0, 200, 255),
    "Sad": (200, 100, 0),
    "Surprise": (0, 255, 255),
    "Neutral": (180, 180, 180),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/emotion_model.h5")
    p.add_argument("--camera", type=int, default=0, help="webcam device index")
    p.add_argument("--min_face_size", type=int, default=60)
    return p.parse_args()


def preprocess_face(gray_frame, x, y, w, h):
    face = gray_frame[y:y + h, x:x + w]
    face = cv2.resize(face, (48, 48), interpolation=cv2.INTER_AREA)
    face = face.astype("float32") / 255.0
    face = np.expand_dims(face, axis=(0, -1))  # shape (1, 48, 48, 1)
    return face


def draw_probability_bars(frame, probs, origin=(10, 10), bar_w=150, bar_h=14, gap=4):
    x0, y0 = origin
    for i, (label, p) in enumerate(zip(EMOTIONS.values(), probs)):
        y = y0 + i * (bar_h + gap)
        color = COLORS[label]
        cv2.rectangle(frame, (x0 + 80, y), (x0 + 80 + bar_w, y + bar_h), (50, 50, 50), 1)
        filled = int(bar_w * p)
        cv2.rectangle(frame, (x0 + 80, y), (x0 + 80 + filled, y + bar_h), color, -1)
        cv2.putText(frame, f"{label}", (x0, y + bar_h - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, f"{p*100:4.1f}%", (x0 + 80 + bar_w + 5, y + bar_h - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    args = parse_args()

    if not os.path.exists(args.model):
        print(f"Model not found at {args.model}. Train one first with src/train.py, "
              f"or point --model at your .h5 file.")
        return

    print("Loading model...")
    model = load_model(args.model)

    face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)
    if face_cascade.empty():
        print("Failed to load Haar cascade for face detection.")
        return

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Could not open camera index {args.camera}.")
        return

    print("Running. Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(args.min_face_size, args.min_face_size),
        )

        last_probs = None
        for (x, y, w, h) in faces:
            face_input = preprocess_face(gray, x, y, w, h)
            probs = model.predict(face_input, verbose=0)[0]
            last_probs = probs
            idx = int(np.argmax(probs))
            label = EMOTIONS[idx]
            confidence = probs[idx]
            color = COLORS[label]

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            text = f"{label} {confidence*100:.1f}%"
            cv2.putText(frame, text, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

        if last_probs is not None:
            draw_probability_bars(frame, last_probs)

        cv2.imshow("Real-Time Emotion Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
