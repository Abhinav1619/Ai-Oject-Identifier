# object_recognizer.py
from ultralytics import YOLO
import cv2
import time
import pyttsx3  # optional: remove if you don't want voice

# Optionally initialize voice engine
use_voice = False
engine = None
if use_voice:
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)

def speak(text):
    if engine:
        engine.say(text)
        engine.runAndWait()

def main():
    # Load YOLOv8 model (yolov8n = nano model, fast on CPU)
    model = YOLO('yolov8n.pt')  # will auto-download first time

    # Open default webcam (0). If your laptop uses different index, change to 1,2...
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # Windows: cv2.CAP_DSHOW helps sometimes
    if not cap.isOpened():
        print("Could not open webcam. Try changing the camera index (0 -> 1).")
        return

    prev_time = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Optional: resize to speed up (preserve aspect ratio)
        # frame = cv2.resize(frame, (640, 360))

        # Run inference (returns results list)
        results = model(frame, imgsz=640)[0]  # imgsz adjusts speed/accuracy

        # results.boxes.xyxy, .conf, .cls, .names are available
        annotated = results.plot()  # ultralytics helper returns annotated image

        # Compute FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time else 0
        prev_time = curr_time
        cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow("AI Object Identifier", annotated)

        # Example voice: speak top detected label (only once every 2s)
        if use_voice and len(results.boxes) > 0:
            label = results.names[int(results.boxes.cls[0])]
            # speak(label)  # comment/uncomment to enable

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        # press 's' to save a snapshot
        if key == ord('s'):
            cv2.imwrite("snapshot.jpg", annotated)
            print("Snapshot saved to snapshot.jpg")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
