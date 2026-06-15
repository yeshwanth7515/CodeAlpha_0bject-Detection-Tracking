from flask import Flask, render_template, Response
import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from datetime import datetime
import csv
import os

app = Flask(__name__)

# Load YOLO model
model = YOLO("yolov8n.pt")

# Initialize tracker
tracker = DeepSort(max_age=30)

# Open webcam
camera = cv2.VideoCapture(0)

# Create logs folder if not exists
os.makedirs("logs", exist_ok=True)

csv_file = "logs/detections.csv"

# Create CSV file if not exists
if not os.path.exists(csv_file):
    with open(csv_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Time", "Object", "ID"])

logged_ids = set()

def generate_frames():

    while True:
        success, frame = camera.read()

        if not success:
            break

        results = model(frame)[0]

        detections = []

        for box in results.boxes:

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            conf = float(box.conf[0])
            cls = int(box.cls[0])

            if conf > 0.5:
                class_name = model.names[cls]

                detections.append(
                    ([x1, y1, x2 - x1, y2 - y1],
                     conf,
                     class_name)
                )

        tracks = tracker.update_tracks(detections, frame=frame)

        total_objects = 0

        for track in tracks:

            if not track.is_confirmed():
                continue

            total_objects += 1

            track_id = track.track_id

            ltrb = track.to_ltrb()

            x1, y1, x2, y2 = map(int, ltrb)

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            label = f"ID: {track_id}"

            cv2.putText(
                frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Save detection to CSV once per ID
            if track_id not in logged_ids:

                logged_ids.add(track_id)

                with open(csv_file, "a", newline="") as f:
                    writer = csv.writer(f)

                    writer.writerow([
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "Object",
                        track_id
                    ])

        # Show total objects count
        cv2.putText(
            frame,
            f"Objects: {total_objects}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 0, 0),
            2
        )

        ret, buffer = cv2.imencode('.jpg', frame)

        frame = buffer.tobytes()

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' +
            frame +
            b'\r\n'
        )


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video')
def video():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


if __name__ == "__main__":
    app.run(debug=True)