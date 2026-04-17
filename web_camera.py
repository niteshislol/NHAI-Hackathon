from flask import Flask, Response, render_template_string
import cv2
from ultralytics import YOLO

app = Flask(__name__)

# Load YOLO model
detector = YOLO("./model/traffic_sign_detector.pt", task="detect")

def generate_frames():
    # Use index 1 (or change to 0 if 1 fails)
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) # fallback to 0

    while True:
        success, frame = cap.read()
        if not success:
            break
        else:
            # Run YOLO detection
            detections = detector(frame, verbose=False)
            
            for detection in detections:
                for bbox in detection.boxes:
                    x1, y1, x2, y2 = [int(i) for i in bbox.xyxy[0]]
                    class_id = int(bbox.cls)
                    class_name = detection.names[class_id]
                    confidence = float(bbox.conf)
                    
                    # Draw bounding box and label
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"{class_name} {confidence:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            # Convert frame to JPEG format
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()

            # Yield frame for MJPEG stream
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    # A simple HTML page that displays our video stream
    return render_template_string('''
        <html>
            <head>
                <title>Real-Time Traffic Sign Detection</title>
                <style>
                    body { display: flex; flex-direction: column; align-items: center; background-color: #222; color: #fff; font-family: sans-serif; margin-top: 50px; }
                    img { border: 5px solid #444; border-radius: 10px; max-width: 100%; height: auto; }
                </style>
            </head>
            <body>
                <h1>YOLOv11 Traffic Sign Live Stream</h1>
                <img src="/video_feed" width="800" height="600" />
            </body>
        </html>
    ''')

@app.route('/video_feed')
def video_feed():
    # Return the response generated along with the specific media type (mime type)
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    print("\n\n>>> SERVER STARTED 🎉 <<<")
    print(">>> Open your browser and go to: http://127.0.0.1:5000 <<<\n\n")
    app.run(host='0.0.0.0', port=5000)
